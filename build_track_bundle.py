#!/usr/bin/env python3
"""
Build a simminy track bundle (track.json / track.csv / turns.json) from a set
of Telemetry .track layer files, or their binary .tb equivalents (decoded via
tb_parser; see TB_FORMAT.md).

Inputs are the per-layer folders produced by the extraction pipeline, e.g.

    tracks/paul_ricard_2020_racingline/paul_ricard_2020_racingline.track
    tracks/paul_ricard_2020_outerlimit/paul_ricard_2020_outerlimit.track
    ...

Outputs (matching data/tracks/montreal):

    track.json  {layer: [[pos_x, pos_z], ...]}          - raw geometry
    track.csv   x,y,z,type,name,nickname                - annotated features
                (x = pos_z, y = pos_y, z = pos_x, as in the montreal bundle)
    turns.json  circuit metadata + corner list

Corners, sectors and DRS zones are derived from the racing line itself:
sector/drs come straight from the .track columns, corners from the signed
heading rate along an arc-length-resampled racing line.

Usage:
    python build_track_bundle.py tracks --prefix paul_ricard_2020 \\
        -o ../simminy/data/tracks/paul_ricard_lp --meta meta/paul_ricard.json
"""

import argparse
import csv
import json
import math
import re
from io import StringIO
from pathlib import Path

from tb_parser import parse_tb

# ── Corner detection tunables ─────────────────────────────────────────────
RESAMPLE_STEP = 2.0     # metres between resampled racing-line points
CURV_WINDOW = 6         # +/- samples used for the heading-rate estimate
STRAIGHT_EPS = 0.0008   # rad/m below which the line counts as straight
MIN_SWEEP_DEG = 8.0     # a run must turn this much to count as a corner

# ── CSV block shape (mirrors the montreal bundle) ─────────────────────────
TURN_SAMPLES = 4        # intermediate "turn" rows per corner
BRAKE_SAMPLES = 8       # intermediate "braking_zone" rows per zone
STRAIGHT_EVERY = 30.0   # target metres between "straight" rows
STRAIGHT_MIN, STRAIGHT_MAX = 8, 23
MIN_STRAIGHT_LEN = 80.0   # shorter gaps between corners are not named straights
MIN_BRAKE_GAP = 150.0     # a braking zone needs at least this much run-up
MAX_BRAKE_LEN = 120.0


# ── .track / .tb parsing ──────────────────────────────────────────────────
def parse_track(path: Path):
    """Parse a .track or .tb file into [{dist, x, y, z, drs, sector}, ...]."""
    if path.suffix.lower() == ".tb":
        return [
            {"x": p.x, "z": p.z, "y": p.y, "dist": p.lap_distance,
             "drs": int(p.drs), "sector": p.sector}
            for p in parse_tb(path).points
        ]

    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    hdr = None
    for i, line in enumerate(lines):
        low = line.lower()
        if "pos_x" in low and "pos_z" in low:
            hdr = i
            break
    if hdr is None:
        raise ValueError(f"No column header in {path}")

    cols = [c.strip().lower() for c in next(csv.reader(StringIO(lines[hdr])))]
    idx = {c: i for i, c in enumerate(cols)}
    ix, iz = idx["pos_x"], idx["pos_z"]
    iy = idx.get("pos_y")
    idist = idx.get("dist")
    idrs = idx.get("drs")
    isec = idx.get("sector")

    out = []
    for line in lines[hdr + 1:]:
        line = line.strip()
        if not line:
            continue
        try:
            v = next(csv.reader(StringIO(line)))
            out.append({
                "x": float(v[ix]),
                "z": float(v[iz]),
                "y": float(v[iy]) if iy is not None else 0.0,
                "dist": float(v[idist]) if idist is not None else float(len(out)),
                "drs": int(float(v[idrs])) if idrs is not None else 0,
                "sector": int(float(v[isec])) if isec is not None else 0,
            })
        except (ValueError, IndexError, StopIteration):
            continue
    return out


# ── Geometry helpers ──────────────────────────────────────────────────────
def resample(pts, step=RESAMPLE_STEP):
    """Uniform arc-length resample, so curvature is comparable everywhere."""
    out = [dict(pts[0])]
    target = pts[0]["dist"] + step
    for a, b in zip(pts, pts[1:]):
        span = b["dist"] - a["dist"]
        while span > 0 and b["dist"] >= target:
            t = (target - a["dist"]) / span
            out.append({k: a[k] + t * (b[k] - a[k])
                        for k in ("dist", "x", "y", "z")})
            target += step
    return out


def heading_rate(rs, win=CURV_WINDOW):
    """Signed rad/m. Positive = left turn, negative = right turn."""
    n = len(rs)
    out = [0.0] * n
    for i in range(n):
        a, b, c = rs[(i - win) % n], rs[i], rs[(i + win) % n]
        h1 = math.atan2(b["z"] - a["z"], b["x"] - a["x"])
        h2 = math.atan2(c["z"] - b["z"], c["x"] - b["x"])
        d = (h2 - h1 + math.pi) % (2 * math.pi) - math.pi
        arc = math.hypot(c["x"] - a["x"], c["z"] - a["z"])
        out[i] = d / max(arc, 1e-9)
    return out


SPLIT_VALLEY_RATIO = 0.6   # a dip below this fraction of the smaller adjacent
                           # peak separates one corner from the next


def split_run(seg, valley_ratio=SPLIT_VALLEY_RATIO):
    """Split one same-direction curvature run into individual corners.

    A double-apex right, or a sequence of same-way corners like the Suzuka
    esses, arrives as a single run. Where |curvature| rises, dips clearly,
    then rises again, that dip is the boundary between two corners. Returns
    a list of (start, end) index pairs local to `seg`."""
    a = [abs(k) for k in seg]
    n = len(a)
    if n < 5:
        return [(0, n - 1)]

    peaks = [i for i in range(1, n - 1) if a[i] >= a[i - 1] and a[i] > a[i + 1]]
    if len(peaks) < 2:
        return [(0, n - 1)]

    # keep only peaks separated by a deep enough valley
    kept = [peaks[0]]
    cuts = []
    for p in peaks[1:]:
        prev = kept[-1]
        v = min(range(prev, p + 1), key=lambda i: a[i])
        if a[v] < valley_ratio * min(a[prev], a[p]):
            cuts.append(v)
            kept.append(p)
        elif a[p] > a[prev]:
            kept[-1] = p          # same corner, this is the better apex
    if not cuts:
        return [(0, n - 1)]

    bounds, start = [], 0
    for c in cuts:
        bounds.append((start, c))
        start = c
    bounds.append((start, n - 1))
    return bounds


DRS_KINK_MAX_DEG = 15.0    # a bend this gentle inside a DRS zone is a kink


def detect_corners(rs, kap, min_sweep_deg=MIN_SWEEP_DEG,
                   valley_ratio=SPLIT_VALLEY_RATIO, drs_spans=None):
    """Same-sign curvature runs, split at apex boundaries, filtered by sweep.

    `drs_spans` is a list of (start_m, end_m) where DRS is enabled. A DRS zone
    is by definition a flat-out stretch, so a gentle bend inside one is a kink
    in a straight, not a corner. Montreal's start/finish straight has a 7 deg,
    690 m-radius kink that would otherwise be counted and shift every curated
    corner name one slot early."""
    n = len(rs)
    sign = [1 if k > STRAIGHT_EPS else (-1 if k < -STRAIGHT_EPS else 0)
            for k in kap]
    corners = []
    i = 0
    while i < n:
        s = sign[i]
        j = i
        while j + 1 < n and sign[j + 1] == s:
            j += 1
        if s:
            seg = kap[i:j + 1]
            for lo, hi in split_run(seg, valley_ratio):
                sub = seg[lo:hi + 1]
                swept = sum(sub) * RESAMPLE_STEP
                if abs(math.degrees(swept)) < min_sweep_deg:
                    continue
                peak = max(sub, key=abs)
                apex_m = rs[i + lo + sub.index(peak)]["dist"]
                if (drs_spans and abs(math.degrees(swept)) < DRS_KINK_MAX_DEG
                        and any(a <= apex_m <= b for a, b in drs_spans)):
                    continue
                corners.append({
                    "start_m": rs[i + lo]["dist"],
                    "end_m": rs[i + hi]["dist"],
                    "apex_m": apex_m,
                    "swept_deg": math.degrees(swept),
                    "radius_m": 1.0 / abs(peak) if peak else float("inf"),
                    "direction": "left" if s > 0 else "right",
                })
        i = j + 1
    return corners


VALLEY_RATIOS = (0.45, 0.6, 0.75, 0.85, 0.95)


def detect_corners_targeting(rs, kap, target, lo=2.0, hi=30.0, step=0.25,
                             drs_spans=None):
    """Tune detection to the circuit's known corner count.

    No single setting fits every layout - Monaco's 19 corners and Monza's 11
    sit at very different curvatures, and how eagerly a double-apex should
    split varies too. Where the curated metadata says how many corners a
    circuit officially has, search the sweep threshold and the split
    sensitivity for a setting that reproduces it, preferring the least
    aggressive split and the most central threshold. Returns (corners,
    threshold, valley_ratio)."""
    best = None
    for vr in VALLEY_RATIOS:
        hits = []
        t = lo
        while t <= hi + 1e-9:
            c = detect_corners(rs, kap, t, vr, drs_spans)
            d = abs(len(c) - target)
            if d == 0:
                hits.append((t, c))
            if best is None or d < best[0]:
                best = (d, t, c, vr)
            t += step
        if hits:                       # exact match at the mildest split wins
            t, c = hits[len(hits) // 2]
            return c, t, vr
    return best[2], best[1], best[3]


def transitions(pts, key):
    """[(dist, value), ...] wherever `key` changes along the lap."""
    out, prev = [], object()
    for p in pts:
        if p[key] != prev:
            out.append((p["dist"], p[key]))
            prev = p[key]
    return out


def corner_type(radius):
    if radius < 80:
        return "slow"
    if radius < 200:
        return "medium_speed"
    return "high_speed"


# ── Sampling along the racing line ────────────────────────────────────────
class Line:
    def __init__(self, rs):
        self.rs = rs
        self.lap = rs[-1]["dist"]

    def at(self, d):
        """Interpolated point at along-track distance d (wraps)."""
        d = d % self.lap
        rs = self.rs
        lo, hi = 0, len(rs) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if rs[mid]["dist"] < d:
                lo = mid + 1
            else:
                hi = mid
        i = max(lo - 1, 0)
        a, b = rs[i], rs[min(i + 1, len(rs) - 1)]
        span = b["dist"] - a["dist"]
        t = (d - a["dist"]) / span if span > 0 else 0.0
        return {k: a[k] + t * (b[k] - a[k]) for k in ("x", "y", "z")}

    def span(self, d0, d1, n):
        """n points inclusive of both ends."""
        if n < 2:
            return [self.at(d0)]
        return [self.at(d0 + (d1 - d0) * i / (n - 1)) for i in range(n)]


def row(p, kind, name, nick):
    """CSV row: x = pos_z, y = pos_y, z = pos_x (montreal convention)."""
    return [f"{p['z']:.1f}", f"{p['y']:.1f}", f"{p['x']:.1f}", kind, name, nick]


# ── track.csv construction ────────────────────────────────────────────────
def build_csv_rows(line, corners, sectors, drs_zones, straights, landmarks):
    blocks = []   # (sort_dist, [rows])

    # Straights
    for s in straights:
        n = max(STRAIGHT_MIN,
                min(STRAIGHT_MAX, round((s["end_m"] - s["start_m"]) / STRAIGHT_EVERY)))
        pts = line.span(s["start_m"], s["end_m"], n + 2)
        rows = [row(pts[0], "straight_start", s["name"], s["nickname"])]
        rows += [row(p, "straight", s["name"], s["nickname"]) for p in pts[1:-1]]
        rows.append(row(pts[-1], "straight_end", s["name"], s["nickname"]))

        # DRS markers for this straight trail it, as in montreal
        for z in drs_zones:
            if s["start_m"] <= z["activation_m"] <= s["end_m"]:
                rows.append(row(line.at(z["zone_m"]), "drs_zone",
                                f"DRS Zone {z['n']}", f"DRS {z['n']}"))
                rows.append(row(line.at(z["detection_m"]), "drs_detection",
                                f"DRS Zone {z['n']} Detection", f"DRS {z['n']} Detect"))
                rows.append(row(line.at(z["activation_m"]), "drs_start",
                                f"DRS Zone {z['n']} Activation", f"DRS {z['n']} Start"))
        blocks.append((s["start_m"], rows))

    for lm in landmarks:
        blocks.append((lm["distance_m"],
                       [row(line.at(lm["distance_m"]), "landmark",
                            lm["name"], lm["nickname"])]))

    # Braking zones + corners
    for c in corners:
        if c.get("brake_start_m") is not None:
            pts = line.span(c["brake_start_m"], c["start_m"], BRAKE_SAMPLES + 2)
            nm, nk = f"{c['name']} Braking Zone", f"{c['short']} Brake"
            rows = [row(pts[0], "braking_zone_start", nm, nk)]
            rows += [row(p, "braking_zone", nm, nk) for p in pts[1:-1]]
            rows.append(row(pts[-1], "braking_zone_end", nm, nk))
            blocks.append((c["brake_start_m"], rows))

        pts = line.span(c["start_m"], c["end_m"], TURN_SAMPLES + 2)
        nick = f"{c['short']} {'L' if c['direction'] == 'left' else 'R'}"
        rows = [row(pts[0], "turn_start", c["name"], nick)]
        rows += [row(p, "turn", c["name"], nick) for p in pts[1:-1]]
        rows.append(row(pts[-1], "turn_end", c["name"], nick))
        rows.append(row(line.at(c["apex_m"]), "apex",
                        f"{c['name']} Apex", f"{c['short']} Apex"))
        blocks.append((c["start_m"], rows))

    # Sector starts
    for s in sectors:
        blocks.append((s["start_m"] - 1e-6,
                       [row(line.at(s["start_m"]), "sector_start",
                            f"Sector {s['sector']}", f"S{s['sector']}")]))

    blocks.sort(key=lambda b: b[0])
    out = [r for _, rows in blocks for r in rows]
    out.append(row(line.at(0.0), "finish_line", "Start/Finish Line", "S/F Line"))
    return out


# ── Naming ────────────────────────────────────────────────────────────────
ANCHOR_TOLERANCE_M = 120.0


def apply_names(corners, names, anchors=None):
    """Name each detected corner.

    `names` maps corner ordinal -> (full_name, short_label). Ordinal mapping is
    fragile: one spurious or merged corner shifts every name after it, which is
    how "Hairpin" ended up on Montreal's Turn 6.

    `anchors` is the reliable form - a list of {at_m, name, short} pinned to a
    position on the lap. Each is snapped to the nearest detected apex within
    ANCHOR_TOLERANCE_M, so it survives the detector finding one corner more or
    fewer than expected. Anchors win over ordinal names; anything left over
    falls back to its ordinal "Turn N". Returns (corners, unmatched_anchors)."""
    for i, c in enumerate(corners, 1):
        full, short = names.get(i, (f"Turn {i}", f"T{i}"))
        c["number"] = i
        c["name"] = full
        c["short"] = short

    unmatched = []
    if anchors:
        taken = set()
        # nearest-first so a close anchor is not stolen by a distant one
        pairs = sorted(
            ((abs(c["apex_m"] - a["at_m"]), ai, ci)
             for ai, a in enumerate(anchors)
             for ci, c in enumerate(corners)),
            key=lambda p: p[0])
        placed = {}
        for dist, ai, ci in pairs:
            if dist > ANCHOR_TOLERANCE_M or ai in placed or ci in taken:
                continue
            placed[ai] = ci
            taken.add(ci)
        for ai, a in enumerate(anchors):
            if ai not in placed:
                unmatched.append(a)
                continue
            c = corners[placed[ai]]
            c["name"] = a["name"]
            c["short"] = a.get("short") or f"T{c['number']}"
    return corners, unmatched


def assign_braking(corners, lap):
    """A corner gets a braking zone when it follows a decent run-up."""
    for i, c in enumerate(corners):
        prev_end = corners[i - 1]["end_m"] if i else corners[-1]["end_m"] - lap
        gap = c["start_m"] - prev_end
        c["brake_start_m"] = (c["start_m"] - min(gap * 0.5, MAX_BRAKE_LEN)
                              if gap >= MIN_BRAKE_GAP else None)
    return corners


def build_straights(corners, lap, names):
    """Named straights sit between a corner exit and the next braking point.

    The run that crosses the start/finish line is split in two, so the bundle
    carries a "Pit Straight" up to the line and a "Start/Finish Straight" after
    it, exactly as the montreal bundle does."""
    default_wrap = {"name": "Pit Straight", "nickname": "Pit Straight"}
    default_start = {"name": "Start/Finish Straight", "nickname": "Start Finish"}
    out = []
    for i, c in enumerate(corners):
        nxt = corners[(i + 1) % len(corners)]
        end = nxt.get("brake_start_m") or nxt["start_m"]
        start = c["end_m"]
        if end < start:                                   # crosses the line
            out.append({"start_m": start, "end_m": lap,
                        **names.get("wrap", default_wrap)})
            if end >= MIN_STRAIGHT_LEN:
                out.append({"start_m": 0.0, "end_m": end,
                            **names.get("start", default_start)})
            continue
        if end - start < MIN_STRAIGHT_LEN:
            continue
        meta = names.get(c["number"],
                         {"name": f"Turn {c['number']} to Turn {nxt['number']} Straight",
                          "nickname": f"{c['short']}-{nxt['short']}"})
        out.append({"start_m": start, "end_m": end, **meta})
    return out


DRS_MERGE_GAP = 60.0     # metres - close a hole this small inside a zone
DRS_MIN_LEN = 120.0      # metres - anything shorter is sampling noise


def build_drs(points, lap, detection_lead=150.0):
    """Derive DRS zones from the drs column of the racing line.

    Some maps carry a clean 0/1 block per zone, others dither the flag every
    couple of metres (miami_2022 toggles 297 times), so work in runs: collect
    the drs=1 stretches, close small holes, drop the short ones, and join a
    run that ends at the line with one that starts at it."""
    runs = []
    start = None
    for p in points:
        if p["drs"] == 1 and start is None:
            start = p["dist"]
        elif p["drs"] != 1 and start is not None:
            runs.append([start, p["dist"]])
            start = None
    if start is not None:
        runs.append([start, points[-1]["dist"]])
    if not runs:
        return []

    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= DRS_MERGE_GAP:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    # a zone straddling the start/finish line arrives as two runs
    if len(merged) > 1 and merged[0][0] <= DRS_MERGE_GAP \
            and lap - merged[-1][1] <= DRS_MERGE_GAP:
        first = merged.pop(0)
        merged[-1][1] = first[1] + lap

    zones = []
    for a, b in merged:
        if b - a < DRS_MIN_LEN:
            continue
        zones.append({
            "activation_m": a,
            "end_m": b,
            "detection_m": (a - detection_lead) % lap,
            # keep the marker on the pre-line half when the zone wraps
            "zone_m": (a + lap) / 2 if b > lap else (a + b) / 2,
        })
    zones.sort(key=lambda z: z["activation_m"])
    for i, z in enumerate(zones, 1):
        z["n"] = i
    return zones


# ── Layer discovery ───────────────────────────────────────────────────────
ROLE_SUFFIXES = [
    "inner_boundaries", "outer_boundaries", "left_boundaries", "right_boundaries",
    "innerlimit", "outerlimit", "racingline", "centerline", "boundaries", "pitlane",
]
_ROLE_RE = re.compile(r"_(" + "|".join(ROLE_SUFFIXES) + r")$", re.IGNORECASE)


def map_key_for(stem):
    """('paul_ricard_2020_racingline') -> ('paul_ricard_2020', 'racingline')."""
    m = _ROLE_RE.search(stem)
    return (stem[:m.start()], m.group(1).lower()) if m else (stem, "")


def discover(root: Path):
    """Group every .track/.tb under `root` by map key: {key: {layer: path}}.

    Works whether the layers live in per-layer folders (tracks/<key>_<layer>/)
    or all together in one folder (tracks/montreal/), since the grouping keys
    off the file stem rather than the directory name. When the same layer
    exists in both formats, the .track file wins."""
    groups = {}
    for pattern in ("*.tb", "*.track"):    # .track second so it wins collisions
        for f in sorted(root.rglob(pattern)):
            key, layer = map_key_for(f.stem)
            if not layer:
                continue
            groups.setdefault(key, {})[layer] = f
    return groups


# ── Bundle build ──────────────────────────────────────────────────────────
def build_bundle(layer_files: dict, meta: dict, out_dir: Path, verbose=True,
                 target_corners=None):
    """Write track.json / track.csv / turns.json. Returns a summary dict.

    `target_corners` is the circuit's official corner count, when known; the
    detection threshold is tuned to hit it instead of using a fixed value."""
    if "racingline" not in layer_files:
        raise ValueError("no racingline layer")
    out_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)

    # ── track.json: every layer, [pos_x, pos_z] ──
    layers = {}
    for name in sorted(layer_files):
        pts = parse_track(layer_files[name])
        if not pts:
            log(f"  {name}: empty, skipped")
            continue
        layers[name] = [[p["x"], p["z"]] for p in pts]
        log(f"  {name}: {len(pts)} points")
    (out_dir / "track.json").write_text(
        json.dumps(layers, separators=(",", ":")), encoding="utf-8")

    # ── geometry ──
    rl = parse_track(layer_files["racingline"])
    if not rl:
        raise ValueError("racingline layer is empty")
    rs = resample(rl)
    line = Line(rs)
    lap = line.lap
    kap = heading_rate(rs)
    drs_zones = build_drs(rl, lap)
    drs_spans = []
    for z in drs_zones:
        a, b = z["activation_m"], z["end_m"]
        drs_spans.append((a, b))
        if b > lap:                      # zone wraps the line - also match the
            drs_spans.append((a - lap, b - lap))   # stretch after it
    if target_corners:
        corners, sweep, vratio = detect_corners_targeting(
            rs, kap, target_corners, drs_spans=drs_spans)
    else:
        corners, sweep, vratio = (detect_corners(rs, kap, drs_spans=drs_spans),
                                  MIN_SWEEP_DEG, SPLIT_VALLEY_RATIO)
    log(f"\n  lap {lap:.1f} m, {len(corners)} corners detected "
        f"(sweep {sweep:.2f} deg, split {vratio:.2f})")
    if not corners:
        raise ValueError("no corners detected")

    names = {int(k): tuple(v) for k, v in meta.get("corner_names", {}).items()}
    anchors = meta.get("corner_anchors")
    corners, unmatched = apply_names(corners, names, anchors)
    for a in unmatched:
        log(f"   !! anchor '{a['name']}' at {a['at_m']} m matched no detected "
            f"corner within {ANCHOR_TOLERANCE_M:.0f} m")
    corners = assign_braking(corners, lap)

    straight_names = {(int(k) if k.isdigit() else k): v
                      for k, v in meta.get("straights", {}).items()}
    straights = build_straights(corners, lap, straight_names)

    sectors = [{"sector": v + 1, "start_m": d}
               for d, v in transitions(rl, "sector")]
    landmarks = meta.get("landmarks", [])

    for c in corners:
        log(f"   T{c['number']:<3}{c['name']:<26}{c['apex_m']:7.1f} m  "
            f"{c['direction']:<5} R{c['radius_m']:5.0f}  {c['swept_deg']:6.1f} deg"
            + ("  [brake]" if c["brake_start_m"] else ""))
    for s in straights:
        log(f"   straight {s['name']:<34}{s['start_m']:7.1f} -> {s['end_m']:7.1f}")
    for z in drs_zones:
        log(f"   DRS {z['n']}: detect {z['detection_m']:.0f} "
            f"activate {z['activation_m']:.0f} end {z['end_m']:.0f}")

    # ── track.csv ──
    rows = build_csv_rows(line, corners, sectors, drs_zones, straights, landmarks)
    with open(out_dir / "track.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y", "z", "type", "name", "nickname"])
        w.writerows(rows)

    # ── turns.json ──
    turns = {k: v for k, v in meta.items()
             if k not in ("corner_names", "corner_anchors", "straights",
                          "landmarks")}
    turns["number_of_corners"] = len(corners)
    turns["drs_zones"] = len(drs_zones)
    turns["sector_boundaries_m"] = [
        {"sector": s["sector"],
         "start_m": round(s["start_m"]),
         "end_m": round(sectors[i + 1]["start_m"]) if i + 1 < len(sectors)
                  else turns.get("length_m", round(lap))}
        for i, s in enumerate(sectors)
    ]
    turns["corners"] = [
        {"number": c["number"], "name": c["name"],
         "distance_m": round(c["apex_m"]),
         "type": corner_type(c["radius_m"]),
         "direction": c["direction"]}
        for c in corners
    ]
    (out_dir / "turns.json").write_text(
        json.dumps(turns, indent=2) + "\n", encoding="utf-8")

    log(f"\n-> {out_dir / 'track.json'} ({len(layers)} layers)")
    log(f"-> {out_dir / 'track.csv'} ({len(rows)} rows)")
    log(f"-> {out_dir / 'turns.json'} ({len(corners)} corners)")

    return {
        "layers": sorted(layers),
        "points": {k: len(v) for k, v in layers.items()},
        "lap_m": round(lap, 1),
        "corners": len(corners),
        "sweep_threshold_deg": round(sweep, 2),
        "split_valley_ratio": vratio,
        "drs_zones": len(drs_zones),
        "sectors": len(sectors),
        "straights": len(straights),
        "csv_rows": len(rows),
        "unmatched_anchors": [a["name"] for a in unmatched],
    }


# ── Single-track CLI ──────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks_root", help="Folder holding the .track files")
    ap.add_argument("--prefix", required=True, help="Map key, e.g. paul_ricard_2020")
    ap.add_argument("-o", "--output", required=True, help="Bundle output folder")
    ap.add_argument("--meta", required=True, help="JSON file of curated circuit metadata")
    args = ap.parse_args()

    groups = discover(Path(args.tracks_root).resolve())
    if args.prefix not in groups:
        raise SystemExit(f"No .track files for map key '{args.prefix}'")
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    build_bundle(groups[args.prefix], meta, Path(args.output).resolve())


if __name__ == "__main__":
    main()
