#!/usr/bin/env python3
"""
Build a simminy track bundle for EVERY track found under a directory.

Point it at the root holding all the extracted .track folders. It groups the
files into maps, resolves circuit metadata for each, then writes

    <output>/<map_key>/track.json     all layers as [[pos_x, pos_z], ...]
    <output>/<map_key>/track.csv      x,y,z,type,name,nickname
    <output>/<map_key>/turns.json     circuit metadata + derived corner list

plus an <output>/index.json listing every track that was built.

Metadata resolution, first hit wins:
  1. --meta-dir/<map_key>.json          exact override (paul_ricard_2020.json)
  2. --meta-dir/<base>.json             year/variant stripped (paul_ricard.json)
  3. --curated-dir/<base>/track.json    harvested from an existing simminy tree
  4. auto stub                          name + measured length only, no invented
                                        lap records; curated fields left null

Corner NAMES from a curated source are carried over when its corner count
matches what the geometry detects; otherwise corners fall back to "Turn N"
and the track is reported as a name mismatch.

Usage:
    python build_all_bundles.py tracks -o out/bundles
    python build_all_bundles.py tracks -o ../simminy/data/tracks \\
        --meta-dir meta --curated-dir ../simminy/data/tracks
    python build_all_bundles.py tracks -o out --only paul_ricard_2020 monza_2020
    python build_all_bundles.py tracks -o out --dry-run
"""

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

from build_track_bundle import discover, build_bundle

HERE = Path(__file__).resolve().parent

# Map keys use F1 country names in places, the curated metadata uses circuit
# names. Bridge the two so harvested metadata actually lands.
ALIASES = {
    "australia": "melbourne",
    "austria": "austria",
    "azerbaijan": "baku",
    "bahrain": "sakhir",
    "bahrain_short": "sakhir_short",
    "belgium": "spa",
    "britain": "silverstone",
    "britain_short": "silverstone_short",
    "canada": "montreal",
    "china": "shanghai",
    "emilia_romagna": "imola",
    "france": "paul_ricard",
    "germany": "hockenheim",
    "hungary": "hungaroring",
    "italy": "monza",
    "japan": "suzuka",
    "japan_short": "suzuka_short",
    "netherlands": "zandvoort",
    "portugal": "portimao",
    "qatar": "losail",
    "russia": "sochi",
    "saudi_arabia": "jeddah",
    "spain": "catalunya",
    "usa": "texas",
    "usa_short": "texas_short",
    "vietnam": "hanoi",
}

_YEAR_RE = re.compile(r"_(19|20)\d{2}")


def base_key(map_key):
    """paul_ricard_2020 -> paul_ricard;  sakhir_2020_short -> sakhir_short."""
    return _YEAR_RE.sub("", map_key).strip("_")


def candidate_names(map_key):
    """Progressively looser lookup names for a map key."""
    base = base_key(map_key)
    seen, out = set(), []
    for n in (map_key, base, ALIASES.get(base), ALIASES.get(map_key),
              base.replace("_reverse", ""), base.replace("_short", "")):
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    # a stripped name may itself need aliasing (japan_short -> suzuka_short)
    for n in list(out):
        a = ALIASES.get(n)
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def looks_like_metadata(obj):
    return isinstance(obj, dict) and "corners" in obj and "name" in obj


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def title_from_key(map_key):
    return " ".join(w.capitalize() for w in map_key.split("_"))


def auto_stub(map_key):
    """Metadata with nothing invented - curated-only fields stay null."""
    return {
        "id": None,
        "name": title_from_key(base_key(map_key)),
        "full_name": None,
        "country": None,
        "city": None,
        "length_m": None,          # filled from the measured racing line
        "lap_record": None,
        "lap_record_holder": None,
        "lap_record_year": None,
        "number_of_corners": 0,
        "drs_zones": 0,
        "pit_speed_limit_kph": None,
        "first_grand_prix": None,
        "timezone": None,
    }


def resolve_meta(map_key, meta_dir, curated_dir):
    """Return (meta, source_label)."""
    names = candidate_names(map_key)

    if meta_dir:
        for n in names:
            p = Path(meta_dir) / f"{n}.json"
            if p.is_file():
                m = load_json(p)
                if isinstance(m, dict):
                    # an override's own corner list fixes the expected count too
                    count = len(m.get("corner_anchors")
                                or m.get("corner_names")
                                or m.get("corners") or ())
                    if count:
                        m["_curated_corner_count"] = count
                    return m, f"meta:{p.name}"

    if curated_dir:
        # a bundle folder keeps metadata in turns.json and geometry in
        # track.json; a metadata-only folder puts it in track.json
        for n in names:
            for fname in ("turns.json", "track.json"):
                p = Path(curated_dir) / n / fname
                if not p.is_file():
                    continue
                m = load_json(p)
                if looks_like_metadata(m):
                    return curated_to_meta(m), f"curated:{n}/{fname}"

    return auto_stub(map_key), "auto"


def curated_to_meta(curated):
    """Strip the derived fields, keep the curated ones, lift corner names."""
    meta = {k: v for k, v in curated.items()
            if k not in ("sector_boundaries_m", "corners")}
    meta.setdefault("number_of_corners", 0)
    meta.setdefault("drs_zones", 0)
    names = {}
    for c in curated.get("corners", []):
        n = c.get("number")
        nm = c.get("name")
        if isinstance(n, int) and nm:
            names[str(n)] = [nm, f"T{n}"]
    if names:
        meta["corner_names"] = names
        meta["_curated_corner_count"] = len(names)
    return meta


def prepare(meta, map_key, detected_hint=None):
    """Order keys like the montreal bundle and drop private fields."""
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks_root", help="Root holding every .track file/folder")
    ap.add_argument("-o", "--output", required=True, help="Output root")
    ap.add_argument("--meta-dir", default=str(HERE / "meta"),
                    help="Per-track curated metadata overrides (default: ./meta)")
    ap.add_argument("--curated-dir", default=None,
                    help="Existing simminy data/tracks tree to harvest metadata from")
    ap.add_argument("--only", nargs="*", default=None,
                    help="Build just these map keys")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Leave map folders that already have a track.csv alone")
    ap.add_argument("--dry-run", action="store_true",
                    help="List what would be built, write nothing")
    ap.add_argument("--no-tune", action="store_true",
                    help="Use the fixed corner threshold instead of tuning it "
                         "to each circuit's known corner count")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Print the full per-corner breakdown for each track")
    args = ap.parse_args()

    root = Path(args.tracks_root).resolve()
    out_root = Path(args.output).resolve()
    meta_dir = Path(args.meta_dir) if args.meta_dir and Path(args.meta_dir).is_dir() else None
    curated_dir = Path(args.curated_dir).resolve() if args.curated_dir else None

    groups = discover(root)
    if args.only:
        missing = [k for k in args.only if k not in groups]
        for k in missing:
            print(f"!! unknown map key: {k}", file=sys.stderr)
        groups = {k: v for k, v in groups.items() if k in args.only}

    buildable = {k: v for k, v in groups.items() if "racingline" in v}
    skipped_no_rl = sorted(set(groups) - set(buildable))

    print(f"{len(groups)} map(s) found under {root}")
    if skipped_no_rl:
        print(f"  {len(skipped_no_rl)} without a racing line, will be skipped: "
              f"{', '.join(skipped_no_rl)}")

    if args.dry_run:
        print(f"\n{'map key':<30} {'layers':>6}  metadata source")
        for k in sorted(buildable):
            meta, src = resolve_meta(k, meta_dir, curated_dir)
            print(f"  {k:<28} {len(buildable[k]):>6}  {src}")
        return

    index, failures, warnings = [], [], []

    for i, key in enumerate(sorted(buildable), 1):
        out_dir = out_root / key
        if args.skip_existing and (out_dir / "track.csv").is_file():
            print(f"[{i}/{len(buildable)}] {key}: exists, skipped")
            continue

        meta, src = resolve_meta(key, meta_dir, curated_dir)
        curated_n = meta.pop("_curated_corner_count", None)
        curated_drs = meta.get("drs_zones") or 0
        print(f"[{i}/{len(buildable)}] {key}  ({len(buildable[key])} layers, {src})")

        try:
            summary = build_bundle(buildable[key], prepare(meta, key),
                                   out_dir, verbose=args.verbose,
                                   target_corners=None if args.no_tune else curated_n)
        except Exception as e:
            failures.append((key, str(e)))
            print(f"    !! FAILED: {e}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()
            continue

        # A curated name list only applies if it lines up with the geometry.
        if curated_n and curated_n != summary["corners"]:
            msg = (f"corner-name mismatch: curated {curated_n} vs detected "
                   f"{summary['corners']} - corners fell back to 'Turn N'")
            warnings.append((key, msg))
            print(f"    ~~ {msg}")

        turns_path = out_dir / "turns.json"
        turns = load_json(turns_path)
        if turns is not None:
            # length_m is null on an auto stub; fall back to the measured lap
            if turns.get("length_m") is None:
                turns["length_m"] = round(summary["lap_m"])
                for s in turns.get("sector_boundaries_m", []):
                    if s.get("end_m") is None:
                        s["end_m"] = turns["length_m"]
            # some maps ship an all-zero drs column - keep the circuit fact
            # rather than claiming the circuit has no DRS
            if summary["drs_zones"] == 0 and curated_drs:
                turns["drs_zones"] = curated_drs
                msg = (f"source .track has no DRS data - turns.json keeps the "
                       f"curated {curated_drs} zone(s), track.csv has no DRS rows")
                warnings.append((key, msg))
                print(f"    ~~ {msg}")
            turns_path.write_text(json.dumps(turns, indent=2) + "\n",
                                  encoding="utf-8")

        index.append({
            "key": key, "name": (turns or {}).get("name"),
            "metadata_source": src, "curated": src != "auto",
            "corners_match_curated": (curated_n == summary["corners"]
                                      if curated_n else None),
            **{k: summary[k] for k in
               ("lap_m", "corners", "sweep_threshold_deg", "split_valley_ratio",
                "drs_zones", "sectors", "straights", "csv_rows", "layers")},
        })
        if not args.verbose:
            print(f"    lap {summary['lap_m']:.0f} m, {summary['corners']} corners, "
                  f"{summary['drs_zones']} DRS, {summary['csv_rows']} csv rows")

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "index.json").write_text(
        json.dumps({"count": len(index), "tracks": index}, indent=2) + "\n",
        encoding="utf-8")

    print(f"\n{'='*66}")
    print(f"built {len(index)} bundle(s) -> {out_root}")
    print(f"index -> {out_root / 'index.json'}")
    auto = [t["key"] for t in index if not t["curated"]]
    if auto:
        print(f"\n{len(auto)} track(s) used an auto stub (name + length only, "
              f"no lap record / country):")
        print("  " + ", ".join(auto))
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for k, m in warnings:
            print(f"  {k}: {m}")
    if failures:
        print(f"\n{len(failures)} failure(s):", file=sys.stderr)
        for k, m in failures:
            print(f"  {k}: {m}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
