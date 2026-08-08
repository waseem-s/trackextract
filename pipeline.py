#!/usr/bin/env python3
"""
Run the full track-extraction pipeline, per map.

Steps per map:
  1. decrypt .trackz -> .track          (e.py, skip with --skip-decrypt)
  2. group .track files by map prefix   (imola_2025, monza_2020, ...)
  3. build merged.json                  (all layers; racingline carries y +
                                         is_elevation_change flag)
  4. per-track SVGs                     (svg.py)
  5. combined overlay SVG               (rendered inline, with elevation
                                         segments overlaid in orange)

Elevation detection (racingline only):
  |dy / d_dist| >= ELEV_GRADE sustained over >= ELEV_MIN_LEN meters.

Output tree:
    <output>/<map_key>/
        merged.json
        svg/*.svg
        combined/<map_key>.svg

Usage:
    python pipeline.py tracks -o pipeline_out --skip-decrypt
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from io import StringIO
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent

# ── Elevation detection tunables ──────────────────────────────────────────
ELEV_GRADE = 0.03        # 3% grade
ELEV_MIN_LEN = 20.0      # metres — minimum run length to count

# ── Map-key grouping ──────────────────────────────────────────────────────
ROLE_SUFFIXES = [
    "inner_boundaries", "outer_boundaries",
    "innerlimit", "outerlimit",
    "racingline", "centerline",
    "boundaries", "pitlane",
]
_ROLE_RE = re.compile(r"_(" + "|".join(ROLE_SUFFIXES) + r")$", re.IGNORECASE)


def map_key_for(track_path: Path):
    stem = track_path.stem
    m = _ROLE_RE.search(stem)
    if m:
        return stem[: m.start()], m.group(1).lower()
    return stem, ""


# ── .track parsing ────────────────────────────────────────────────────────
def parse_track_full(filepath: Path):
    """Return list of dicts: {dist, x, y, z}."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    col_idx = None
    for i, line in enumerate(lines):
        s = line.strip().lower().replace('"', '')
        if "pos_x" in s and "pos_z" in s:
            col_idx = i
            break
    if col_idx is None:
        raise ValueError(f"No column header in {filepath}")

    cols = [c.strip().lower() for c in next(csv.reader(StringIO(lines[col_idx].strip())))]
    ix = cols.index("pos_x")
    iz = cols.index("pos_z")
    iy = cols.index("pos_y") if "pos_y" in cols else None
    id_ = cols.index("dist") if "dist" in cols else None

    out = []
    for line in lines[col_idx + 1:]:
        line = line.strip()
        if not line:
            continue
        try:
            vals = next(csv.reader(StringIO(line)))
            out.append({
                "x": float(vals[ix]),
                "z": float(vals[iz]),
                "y": float(vals[iy]) if iy is not None else 0.0,
                "dist": float(vals[id_]) if id_ is not None else float(len(out)),
            })
        except (ValueError, IndexError, StopIteration):
            continue
    return out


# ── Elevation-change detection ────────────────────────────────────────────
def detect_elevation_flags(points):
    """Given parsed racingline points, return (flags: list[0|1], zones: list[dict]).

    A point is flagged if it lies in a contiguous run where the instantaneous
    grade |dy/d_dist| >= ELEV_GRADE AND the run's total along-track length is
    >= ELEV_MIN_LEN metres."""
    n = len(points)
    flags = [0] * n
    if n < 2:
        return flags, []

    # per-segment grade (between point i and i+1)
    seg_grade = [0.0] * (n - 1)
    seg_len = [0.0] * (n - 1)
    for i in range(n - 1):
        dd = points[i + 1]["dist"] - points[i]["dist"]
        if dd <= 0:
            # fall back to euclidean if dist stalls / wraps
            dx = points[i + 1]["x"] - points[i]["x"]
            dz = points[i + 1]["z"] - points[i]["z"]
            dd = (dx * dx + dz * dz) ** 0.5
        seg_len[i] = dd
        if dd > 0:
            seg_grade[i] = (points[i + 1]["y"] - points[i]["y"]) / dd

    # find contiguous runs of |grade| >= threshold
    zones = []
    i = 0
    while i < n - 1:
        if abs(seg_grade[i]) >= ELEV_GRADE:
            j = i
            total_len = 0.0
            while j < n - 1 and abs(seg_grade[j]) >= ELEV_GRADE:
                total_len += seg_len[j]
                j += 1
            if total_len >= ELEV_MIN_LEN:
                # flag points i..j (inclusive)
                for k in range(i, j + 1):
                    flags[k] = 1
                # average grade over the run (signed)
                dy = points[j]["y"] - points[i]["y"]
                avg_grade = dy / total_len if total_len > 0 else 0.0
                zones.append({
                    "start": i,
                    "end": j,
                    "length_m": round(total_len, 2),
                    "delta_y_m": round(dy, 2),
                    "avg_grade": round(avg_grade, 4),
                })
            i = j + 1
        else:
            i += 1
    return flags, zones


# ── Combined SVG renderer (reads merged dict, overlays elevation) ─────────
LAYER_COLORS = {
    "racingline": "#a020f0",        # purple
    "centerline": "#2ecc40",        # green
    "innerlimit": "#444444",        # dark grey
    "outerlimit": "#444444",        # dark grey
    "boundaries": "#ffffff",        # white
    "inner_boundaries": "#ffffff",  # white (treat as boundary)
    "outer_boundaries": "#e53935",  # red
    "pitlane": "#1e90ff",           # blue
}
ELEV_UP_COLOR = "#ffd500"    # yellow — climbs
ELEV_DOWN_COLOR = "#ff4ad2"  # pink  — descents

CLIMB_NAMES = [
    "Dragon's Back", "Thunder Rise", "Sky Ladder", "Summit Charge",
    "Eagle's Perch", "Titan's Climb", "Ascendant", "Olympus Run",
    "The Reach", "Stormcrest", "Phoenix Rise", "Skyward Sprint",
]
DESCENT_NAMES = [
    "Devil's Drop", "The Plunge", "Valley Fall", "The Abyss",
    "Gravity Well", "Terminal Velocity", "The Swoop", "Freefall",
    "Widowmaker", "Inferno Dive", "The Cascade", "Banshee Dive",
]


def name_zone(zone, climb_i, desc_i):
    """Pick a dramatic name based on direction of the zone."""
    if zone["avg_grade"] >= 0:
        return CLIMB_NAMES[climb_i % len(CLIMB_NAMES)], climb_i + 1, desc_i
    return DESCENT_NAMES[desc_i % len(DESCENT_NAMES)], climb_i, desc_i + 1


def render_combined_svg(merged, map_key, out_path, width=1200, pad=20, stroke=2.0,
                        include_elevation=True):
    # Gather all xz points across layers for bounds
    pts = []
    for k, v in merged.items():
        if k == "elevation_zones":
            continue
        for p in v:
            pts.append((p[0], p[1]))
    if not pts:
        return

    xs = [p[0] for p in pts]
    zs = [p[1] for p in pts]
    minx, maxx = min(xs), max(xs)
    minz, maxz = min(zs), max(zs)
    rw, rh = maxx - minx, maxz - minz
    scale = (width - 2 * pad) / max(rw, rh)
    height = int(rh * scale + 2 * pad)

    def sx(x): return pad + (x - minx) * scale
    def sy(z): return pad + (maxz - z) * scale

    def path_from(points_xz):
        d = []
        for i, (x, z) in enumerate(points_xz):
            d.append(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(z):.1f}")
        return "".join(d)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#111"/>',
        f'<g><title>{map_key}</title>',
    ]

    # Non-racingline layers first (racingline on top)
    order = [k for k in merged if k not in ("racingline", "elevation_zones")]
    if "racingline" in merged:
        order.append("racingline")

    for layer in order:
        data = merged[layer]
        if layer == "racingline":
            xz = [(p[0], p[1]) for p in data]
            color = LAYER_COLORS[layer]
            parts.append(
                f'<path d="{path_from(xz)}" fill="none" stroke="{color}" '
                f'stroke-width="{stroke * 1.3:.2f}" stroke-linejoin="round"/>'
            )
            if include_elevation:
                for z in merged.get("elevation_zones", []):
                    seg = [(data[i][0], data[i][1])
                           for i in range(z["start"], z["end"] + 1)]
                    if len(seg) < 2:
                        continue
                    c = ELEV_UP_COLOR if z["avg_grade"] >= 0 else ELEV_DOWN_COLOR
                    parts.append(
                        f'<path d="{path_from(seg)}" fill="none" stroke="{c}" '
                        f'stroke-width="{stroke * 2.2:.2f}" stroke-linecap="round" '
                        f'stroke-linejoin="round" opacity="0.9"/>'
                    )
        else:
            xz = [(p[0], p[1]) for p in data]
            color = LAYER_COLORS.get(layer, "#888")
            parts.append(
                f'<path d="{path_from(xz)}" fill="none" stroke="{color}" '
                f'stroke-width="{stroke:.2f}" stroke-linejoin="round"/>'
            )

    # Elevation zone markers + labels (drawn on top of everything)
    zones = merged.get("elevation_zones", [])
    racing = merged.get("racingline", [])
    # Choose outward-direction reference: prefer outerlimit, then outer_boundaries,
    # then boundaries. We push labels past the nearest point on that layer so
    # they don't overlap the track.
    outer_pts = None
    for k in ("outerlimit", "outer_boundaries", "boundaries"):
        if k in merged and len(merged[k]) > 1:
            outer_pts = merged[k]
            break
    # Centroid (world coords) as fallback direction
    cx_world = (minx + maxx) / 2
    cz_world = (minz + maxz) / 2
    # Offset beyond the outer layer in world units — scales with map size
    offset_world = max(rw, rh) * 0.02

    def nearest_on(layer_pts, x, z):
        best = layer_pts[0]
        best_d = (best[0] - x) ** 2 + (best[1] - z) ** 2
        for p in layer_pts[1:]:
            d = (p[0] - x) ** 2 + (p[1] - z) ** 2
            if d < best_d:
                best_d = d
                best = p
        return best

    if include_elevation and zones and racing:
        climb_i = desc_i = 0
        placed_boxes = []  # (x1, y1, x2, y2) in SVG coords for collision
        elev_parts = ['<g font-family="sans-serif" font-size="13" font-weight="bold">']
        for z in zones:
            s = racing[z["start"]]
            e = racing[z["end"]]
            name, climb_i, desc_i = name_zone(z, climb_i, desc_i)
            up = z["avg_grade"] >= 0
            arrow = "\u2191" if up else "\u2193"
            sign = "+" if up else ""
            label = f'{name} {arrow} {sign}{z["delta_y_m"]:.1f}m ({abs(z["avg_grade"])*100:.1f}%)'

            # Markers
            sxs, sys_ = sx(s[0]), sy(s[1])
            sxe, sye = sx(e[0]), sy(e[1])
            elev_parts.append(
                f'<circle cx="{sxs:.1f}" cy="{sys_:.1f}" r="5" fill="#22ee22" '
                f'stroke="#000" stroke-width="1"/>'
                f'<circle cx="{sxe:.1f}" cy="{sye:.1f}" r="5" fill="#ee2222" '
                f'stroke="#000" stroke-width="1"/>'
            )

            # Compute outward anchor point beyond the outer layer
            if outer_pts is not None:
                np_ = nearest_on(outer_pts, s[0], s[1])
                ox, oz = np_[0], np_[1]
                # Direction from start (on racing line) through outer point
                dx, dz = ox - s[0], oz - s[1]
                mag = (dx * dx + dz * dz) ** 0.5 or 1.0
                dx, dz = dx / mag, dz / mag
                anchor_x = ox + dx * offset_world
                anchor_z = oz + dz * offset_world
                leader_from = (ox, oz)
            else:
                # Fallback: push away from map centroid
                dx, dz = s[0] - cx_world, s[1] - cz_world
                mag = (dx * dx + dz * dz) ** 0.5 or 1.0
                dx, dz = dx / mag, dz / mag
                anchor_x = s[0] + dx * offset_world * 3
                anchor_z = s[1] + dz * offset_world * 3
                leader_from = (s[0], s[1])

            ax = sx(anchor_x)
            ay = sy(anchor_z)

            # Decide left/right anchoring based on direction
            anchor_right = ax >= sxs  # text extends to the right from anchor
            text_anchor = "start" if anchor_right else "end"
            text_w = len(label) * 7 + 8
            text_h = 18

            # Build box candidate; nudge vertically if colliding with existing labels
            def box_for(x, y):
                if anchor_right:
                    return (x, y - text_h + 4, x + text_w, y + 4)
                return (x - text_w, y - text_h + 4, x, y + 4)

            tx, ty = ax + (4 if anchor_right else -4), ay
            for _ in range(8):
                bx1, by1, bx2, by2 = box_for(tx, ty)
                overlap = any(
                    not (bx2 <= q[0] or bx1 >= q[2] or by2 <= q[1] or by1 >= q[3])
                    for q in placed_boxes
                )
                if not overlap:
                    break
                ty -= (text_h + 2)  # shove upward
            placed_boxes.append(box_for(tx, ty))

            label_color = ELEV_UP_COLOR if up else ELEV_DOWN_COLOR

            # Leader line from edge of outer layer to label
            lfx = sx(leader_from[0])
            lfy = sy(leader_from[1])
            elev_parts.append(
                f'<line x1="{lfx:.1f}" y1="{lfy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" '
                f'stroke="{label_color}" stroke-width="1" opacity="0.7"/>'
            )

            # Label bg + text
            bx1, by1, bx2, by2 = box_for(tx, ty)
            elev_parts.append(
                f'<rect x="{bx1:.1f}" y="{by1:.1f}" width="{bx2 - bx1:.1f}" '
                f'height="{by2 - by1:.1f}" fill="#000" fill-opacity="0.75" rx="2"/>'
                f'<text x="{tx:.1f}" y="{ty:.1f}" fill="{label_color}" '
                f'text-anchor="{text_anchor}">{label}</text>'
            )
        elev_parts.append("</g>")
        parts.extend(elev_parts)

    # Legend: all layers + elevation markers (only when included)
    legend_items = [(layer, LAYER_COLORS.get(layer, "#888"))
                    for layer in order]
    if include_elevation:
        legend_items.append(("climb \u2191 (\u22653%)", ELEV_UP_COLOR))
        legend_items.append(("descent \u2193 (\u22653%)", ELEV_DOWN_COLOR))
    row_h = 16
    lw = 210
    lh = row_h * len(legend_items) + 10
    lx, ly = pad, height - pad - lh
    parts.append(
        f'<g font-family="monospace" font-size="12" fill="#ddd">'
        f'<rect x="{lx - 4}" y="{ly - 4}" width="{lw}" height="{lh}" '
        f'fill="#000" fill-opacity="0.6" rx="3"/>'
    )
    for i, (name, color) in enumerate(legend_items):
        cy = ly + 10 + i * row_h
        parts.append(
            f'<line x1="{lx + 4}" y1="{cy}" x2="{lx + 26}" y2="{cy}" '
            f'stroke="{color}" stroke-width="3"/>'
            f'<text x="{lx + 32}" y="{cy + 4}">{name}</text>'
        )
    parts.append('</g>')

    parts.append("</g></svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


# ── Driver ────────────────────────────────────────────────────────────────
def run(label, cmd):
    print(f"  $ {label}")
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"  !! {label} failed (exit {r.returncode})", file=sys.stderr)
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("input_dir", help="Root directory (.trackz or .track tree)")
    ap.add_argument("-o", "--output", default="pipeline_out", help="Output directory")
    ap.add_argument("--skip-decrypt", action="store_true",
                    help="Input already contains .track files (skip e.py)")
    args = ap.parse_args()

    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if args.skip_decrypt:
        track_root = input_dir
    else:
        track_root = out_dir / "decrypted"
        track_root.mkdir(parents=True, exist_ok=True)
        print("\n=== Step 1: decrypt (e.py) ===")
        run("e.py", [py, str(HERE / "e.py"), str(input_dir), str(track_root)])

    all_tracks = sorted(track_root.rglob("*.track"))
    if not all_tracks:
        print(f"No .track files found under {track_root}", file=sys.stderr)
        sys.exit(1)

    groups: dict[str, list[Path]] = defaultdict(list)
    for p in all_tracks:
        key, _role = map_key_for(p)
        groups[key].append(p)

    print(f"\n=== Step 2: grouped {len(all_tracks)} file(s) into {len(groups)} map(s) ===")
    for key, files in sorted(groups.items()):
        print(f"  {key}: {len(files)} layer(s)")

    for map_key, files in sorted(groups.items()):
        print(f"\n--- {map_key} ---")
        map_out = out_dir / map_key
        map_out.mkdir(parents=True, exist_ok=True)

        merged = {}
        prefix = map_key + "_"
        elevation_zones = []

        for f in files:
            stem = f.stem
            layer = stem[len(prefix):] if stem.startswith(prefix) else stem
            try:
                full = parse_track_full(f)
            except Exception as e:
                print(f"    {layer}: ERROR - {e}", file=sys.stderr)
                continue

            if layer == "racingline":
                flags, zones = detect_elevation_flags(full)
                merged[layer] = [
                    [round(p["x"], 3), round(p["z"], 3), round(p["y"], 3), flags[i]]
                    for i, p in enumerate(full)
                ]
                elevation_zones = zones
                flagged = sum(flags)
                print(f"    {layer}: {len(full)} pts, {flagged} flagged, {len(zones)} zone(s)")
            else:
                merged[layer] = [
                    [round(p["x"], 3), round(p["z"], 3), round(p["y"], 3)]
                    for p in full
                ]
                print(f"    {layer}: {len(full)} pts")

        if elevation_zones:
            merged["elevation_zones"] = elevation_zones

        merged_path = map_out / "merged.json"
        with open(merged_path, "w", encoding="utf-8") as fh:
            json.dump(merged, fh, separators=(",", ":"))
        print(f"    -> {merged_path}")

        # Per-track SVGs via svg.py (unchanged)
        svg_dir = map_out / "svg"
        svg_dir.mkdir(exist_ok=True)
        run("svg.py",
            [py, str(HERE / "svg.py"), *map(str, files), "-o", str(svg_dir)])

        # Two combined SVGs: plain + elevation-annotated
        combined_dir = map_out / "combined"
        combined_dir.mkdir(exist_ok=True)
        plain_path = combined_dir / f"{map_key}.svg"
        elev_path = combined_dir / f"{map_key}_elevation.svg"
        render_combined_svg(merged, map_key, plain_path, include_elevation=False)
        render_combined_svg(merged, map_key, elev_path, include_elevation=True)
        print(f"    -> {plain_path}")
        print(f"    -> {elev_path}")

    print("\nPipeline complete.")
    print(f"  output: {out_dir}")


if __name__ == "__main__":
    main()
