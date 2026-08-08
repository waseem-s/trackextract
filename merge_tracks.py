#!/usr/bin/env python3
"""
Merge all .track files in a directory into a single JSON file.

Each file becomes a key (filename without extension) containing
a sequential list of [x, z] coordinate pairs.

Usage:
    python merge_tracks.py tracks/montreal
    python merge_tracks.py tracks/montreal -o montreal_track.json
"""

import argparse
import csv
import json
import os
import sys
from io import StringIO


def parse_track_file(filepath):
    """Parse a .track file into [[x, z], ...]."""
    points = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    col_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip().lower().replace('"', '')
        if "dist" in stripped and "pos_x" in stripped:
            col_idx = i
            break

    if col_idx is None:
        raise ValueError(f"No column headers in {filepath}")

    col_line = lines[col_idx].strip()
    reader = csv.reader(StringIO(col_line))
    columns = [c.strip().lower() for c in next(reader)]
    ix = columns.index("pos_x")
    iz = columns.index("pos_z")

    for line in lines[col_idx + 1:]:
        line = line.strip()
        if not line:
            continue
        try:
            reader = csv.reader(StringIO(line))
            vals = next(reader)
            points.append([float(vals[ix]), float(vals[iz])])
        except (ValueError, IndexError, StopIteration):
            continue
    return points


def main():
    parser = argparse.ArgumentParser(
        description="Merge .track files from a folder into one JSON."
    )
    parser.add_argument("folder", help="Directory containing .track files")
    parser.add_argument("-o", "--output", default=None,
                        help="Output JSON path (default: <folder_name>.json)")
    parser.add_argument("--strip", default=None,
                        help="Remove this prefix from filenames in keys "
                             "(e.g. --strip montreal_2020_ turns "
                             "montreal_2020_pitlane into pitlane)")
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: '{args.folder}' is not a directory.")
        sys.exit(1)

    result = {}
    files = sorted(f for f in os.listdir(args.folder)
                   if f.lower().endswith(".track"))

    if not files:
        print(f"No .track files found in {args.folder}")
        sys.exit(1)

    for fname in files:
        filepath = os.path.join(args.folder, fname)
        key = os.path.splitext(fname)[0]
        if args.strip and key.startswith(args.strip):
            key = key[len(args.strip):]

        try:
            points = parse_track_file(filepath)
            result[key] = points
            print(f"  {key}: {len(points)} points")
        except Exception as e:
            print(f"  {key}: ERROR - {e}")

    out_path = args.output or os.path.basename(args.folder.rstrip("/\\")) + ".json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"))

    size_kb = os.path.getsize(out_path) / 1024
    print(f"\n-> {out_path} ({size_kb:.1f} KB, {len(result)} layers)")


if __name__ == "__main__":
    main()