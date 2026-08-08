#!/usr/bin/env python3
"""
Render SVG track maps from Telemetry .track / .trackz data files.

Each input file follows the format produced by the Telemetry app:

    "Trackfile for <Game> <TrackName>","<date>",0.000,<n>,1,"v3"
    "dist","pos_z","pos_x","pos_y","drs","sector"
    0.34766,366.97879,1133.56262,87.65102,1,0
    ...

The script reads one or more files, extracts the (pos_x, pos_z)
coordinates, and writes one SVG per track.

Usage:
    python track_to_svg.py track1.track [track2.track ...] [-o output_dir]
    python track_to_svg.py *.track

Options:
    -o DIR    Output directory (default: current directory)
    --width   SVG width in pixels (default: 1000)
    --stroke  Track line width in pixels (default: 3)
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
from dataclasses import dataclass, field
from io import StringIO


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class TrackData:
    name: str = ""
    game: str = ""
    date: str = ""
    points: list = field(default_factory=list)   # [(x, z), ...]
    sectors: list = field(default_factory=list)   # [(index, sector_num), ...]


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_track_file(filepath: str) -> TrackData:
    """Parse a single Telemetry track data file."""
    track = TrackData()

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"Empty file: {filepath}")

    # ── Header line ──────────────────────────────────────────────────────
    # "Trackfile for F1 2020 Montreal","2020-07-07 12:02:33",0.000,6,1,"v3"
    header = lines[0].strip()
    m = re.match(r'"Trackfile for\s+(.+?)"', header)
    if m:
        full = m.group(1).strip()
        track.name = full
        # Try to split "Game TrackName"
        track.game = full
    else:
        track.name = os.path.splitext(os.path.basename(filepath))[0]

    # Extract date if present
    dm = re.search(r'"(\d{4}-\d{2}-\d{2}[^"]*)"', header)
    if dm:
        track.date = dm.group(1)

    # ── Find the column header line ──────────────────────────────────────
    col_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip().lower().replace('"', '')
        if "dist" in stripped and "pos_x" in stripped:
            col_idx = i
            break

    if col_idx is None:
        raise ValueError(f"Could not find column headers in {filepath}")

    # Parse column names
    col_line = lines[col_idx].strip()
    reader = csv.reader(StringIO(col_line))
    columns = [c.strip().lower() for c in next(reader)]

    try:
        ix = columns.index("pos_x")
        iz = columns.index("pos_z")
    except ValueError:
        raise ValueError(f"Missing pos_x/pos_z columns in {filepath}")

    i_sector = columns.index("sector") if "sector" in columns else None
    i_dist = columns.index("dist") if "dist" in columns else None

    # ── Data rows ────────────────────────────────────────────────────────
    prev_sector = None
    for line in lines[col_idx + 1:]:
        line = line.strip()
        if not line:
            continue
        try:
            reader = csv.reader(StringIO(line))
            vals = next(reader)
            x = float(vals[ix])
            z = float(vals[iz])
            track.points.append((x, z))

            if i_sector is not None:
                sec = int(float(vals[i_sector]))
                if prev_sector is not None and sec != prev_sector:
                    track.sectors.append((len(track.points) - 1, sec))
                prev_sector = sec
        except (ValueError, IndexError, StopIteration):
            continue

    if len(track.points) < 2:
        raise ValueError(f"Not enough points in {filepath} ({len(track.points)})")

    return track


# ── Geometry helpers ─────────────────────────────────────────────────────────

def smooth_points(points, window=5):
    """Simple moving-average smoothing to reduce GPS jitter."""
    if len(points) <= window:
        return points
    half = window // 2
    smoothed = []
    for i in range(len(points)):
        lo = max(0, i - half)
        hi = min(len(points), i + half + 1)
        avg_x = sum(p[0] for p in points[lo:hi]) / (hi - lo)
        avg_z = sum(p[1] for p in points[lo:hi]) / (hi - lo)
        smoothed.append((avg_x, avg_z))
    return smoothed


def deduplicate(points, min_dist=0.01):
    """Remove consecutive duplicate / near-duplicate points."""
    if not points:
        return points
    result = [points[0]]
    for p in points[1:]:
        dx = p[0] - result[-1][0]
        dz = p[1] - result[-1][1]
        if math.hypot(dx, dz) >= min_dist:
            result.append(p)
    return result


# ── SVG rendering ────────────────────────────────────────────────────────────

SECTOR_COLORS = [
    "#e63946",  # sector 1 — red
    "#457b9d",  # sector 2 — blue
    "#2a9d8f",  # sector 3 — teal
    "#e9c46a",  # sector 4 — gold
    "#f4a261",  # sector 5+
    "#264653",
]

BG_COLOR = "#1a1a2e"
TRACK_COLOR = "#e0e0e0"
START_COLOR = "#00ff88"


def render_svg(track: TrackData, width: int = 1000, stroke: float = 3.0) -> str:
    """Render a TrackData object to an SVG string."""

    points = deduplicate(track.points)
    points = smooth_points(points, window=7)

    if len(points) < 2:
        raise ValueError("Too few points after processing")

    # ── Bounding box ─────────────────────────────────────────────────────
    xs = [p[0] for p in points]
    zs = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)

    range_x = max_x - min_x or 1.0
    range_z = max_z - min_z or 1.0

    padding = 60
    aspect = range_z / range_x
    height = int(width * aspect)
    # Enforce a minimum height
    height = max(height, int(width * 0.4))
    # Recalculate to keep aspect ratio within the padded area
    draw_w = width - 2 * padding
    draw_h = height - 2 * padding

    scale = min(draw_w / range_x, draw_h / range_z)

    def tx(x, z):
        """Transform track coords to SVG coords."""
        sx = padding + (x - min_x) * scale + (draw_w - range_x * scale) / 2
        sy = padding + (max_z - z) * scale + (draw_h - range_z * scale) / 2
        return sx, sy

    # ── Build path segments ──────────────────────────────────────────────
    # If we have sector boundaries, draw each sector in its own color
    sector_segments = []
    if track.sectors:
        boundaries = [0] + [s[0] for s in track.sectors] + [len(points)]
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]
            seg_points = points[start : end + 1] if end < len(points) else points[start:]
            color = SECTOR_COLORS[i % len(SECTOR_COLORS)]
            sector_segments.append((seg_points, color))
    else:
        sector_segments.append((points, TRACK_COLOR))

    # ── SVG assembly ─────────────────────────────────────────────────────
    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">')

    # Background
    parts.append(f'<rect width="100%" height="100%" fill="{BG_COLOR}"/>')

    # Track outline (slightly wider, dark, for contrast)
    all_svg = []
    for p in points:
        sx, sy = tx(*p)
        all_svg.append(f"{sx:.2f},{sy:.2f}")
    outline_d = "M " + " L ".join(all_svg)
    # Close the path if the track loops
    first = points[0]
    last = points[-1]
    if math.hypot(first[0] - last[0], first[1] - last[1]) < range_x * 0.05:
        outline_d += " Z"
    parts.append(f'<path d="{outline_d}" fill="none" '
                 f'stroke="#000000" stroke-width="{stroke + 3:.1f}" '
                 f'stroke-linecap="round" stroke-linejoin="round" opacity="0.6"/>')

    # Sector-colored segments
    for seg_points, color in sector_segments:
        if len(seg_points) < 2:
            continue
        svg_pts = []
        for p in seg_points:
            sx, sy = tx(*p)
            svg_pts.append(f"{sx:.2f},{sy:.2f}")
        d = "M " + " L ".join(svg_pts)
        parts.append(f'<path d="{d}" fill="none" '
                     f'stroke="{color}" stroke-width="{stroke:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round"/>')

    # Start/finish marker
    sx, sy = tx(*points[0])
    parts.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="{stroke + 3:.1f}" '
                 f'fill="{START_COLOR}" stroke="#000" stroke-width="1.5"/>')

    # Sector boundary markers
    for idx, sec_num in track.sectors:
        if 0 <= idx < len(points):
            mx, my = tx(*points[idx])
            parts.append(f'<circle cx="{mx:.2f}" cy="{my:.2f}" r="{stroke + 1:.1f}" '
                         f'fill="#ffffff" stroke="#000" stroke-width="1" opacity="0.8"/>')
            parts.append(f'<text x="{mx + stroke + 4:.1f}" y="{my + 4:.1f}" '
                         f'font-family="Arial, sans-serif" font-size="11" '
                         f'fill="#ffffff" opacity="0.7">S{sec_num}</text>')

    # Title
    title = track.name
    if track.date:
        title += f"  ({track.date})"
    parts.append(f'<text x="{width // 2}" y="28" text-anchor="middle" '
                 f'font-family="Arial, sans-serif" font-size="18" '
                 f'font-weight="bold" fill="#ffffff">{_escape(title)}</text>')

    # Legend: green dot = start/finish
    parts.append(f'<circle cx="20" cy="{height - 18}" r="5" fill="{START_COLOR}"/>')
    parts.append(f'<text x="32" y="{height - 13}" font-family="Arial, sans-serif" '
                 f'font-size="11" fill="#aaaaaa">Start / Finish</text>')

    # Point count
    parts.append(f'<text x="{width - 10}" y="{height - 13}" text-anchor="end" '
                 f'font-family="Arial, sans-serif" font-size="10" '
                 f'fill="#666666">{len(track.points)} pts</text>')

    parts.append('</svg>')
    return "\n".join(parts)


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Render SVG track maps from Telemetry .track data files."
    )
    parser.add_argument("files", nargs="+", help="One or more .track / .trackz data files")
    parser.add_argument("-o", "--output", default=".", help="Output directory (default: .)")
    parser.add_argument("--width", type=int, default=1000, help="SVG width in pixels")
    parser.add_argument("--stroke", type=float, default=3.0, help="Track line width")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Expand glob patterns (Windows doesn't expand wildcards automatically)
    expanded = []
    for pattern in args.files:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            expanded.extend(sorted(matches))
        else:
            expanded.append(pattern)  # keep as-is so we get a clear error

    for filepath in expanded:
        resolved = os.path.abspath(filepath)
        basename = os.path.splitext(os.path.basename(filepath))[0]
        print(f"Processing: {filepath}")
        print(f"  Resolved: {resolved}")

        if not os.path.isfile(resolved):
            print(f"  ERROR: file not found")
            continue

        # Show first 3 lines for debugging
        with open(resolved, "r", encoding="utf-8", errors="replace") as peek:
            for i, line in enumerate(peek):
                if i >= 3:
                    break
                print(f"  line {i+1}: {line.rstrip()}")

        try:
            track = parse_track_file(filepath)
            print(f"  Track : {track.name}")
            print(f"  Points: {len(track.points)}")
            print(f"  Sectors: {len(track.sectors)} boundaries")

            svg = render_svg(track, width=args.width, stroke=args.stroke)

            out_name = re.sub(r'[^\w\-.]', '_', basename) + ".svg"
            out_path = os.path.join(args.output, out_name)
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(svg)

            print(f"  -> {out_path}")
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\nDone.")


if __name__ == "__main__":
    main()