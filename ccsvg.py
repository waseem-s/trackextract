#!/usr/bin/env python3
"""
Render a combined SVG track map from multiple Telemetry .track data files.

All input files are overlaid onto a single SVG. Files whose names contain
"racingline" are drawn with sector colors; all other layers (boundaries,
innerlimit, outerlimit, pitlane, centerline, etc.) are drawn in distinct
shades of grey.

Usage:
    python track_to_svg.py montreal_2020_*.track
    python track_to_svg.py "tracks\\montreal\\*.track" -o output
    python track_to_svg.py *.track --width 1200 --stroke 3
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
    filepath: str = ""
    points: list = field(default_factory=list)   # [(x, z), ...]
    sectors: list = field(default_factory=list)   # [(index, sector_num), ...]


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_track_file(filepath: str) -> TrackData:
    """Parse a single Telemetry track data file."""
    track = TrackData(filepath=filepath)

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    if not lines:
        raise ValueError(f"Empty file: {filepath}")

    header = lines[0].strip()
    m = re.match(r'"Trackfile for\s+(.+?)"', header)
    if m:
        track.name = m.group(1).strip()
        track.game = track.name
    else:
        track.name = os.path.splitext(os.path.basename(filepath))[0]

    dm = re.search(r'"(\d{4}-\d{2}-\d{2}[^"]*)"', header)
    if dm:
        track.date = dm.group(1)

    col_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip().lower().replace('"', '')
        if "dist" in stripped and "pos_x" in stripped:
            col_idx = i
            break

    if col_idx is None:
        raise ValueError(f"Could not find column headers in {filepath}")

    col_line = lines[col_idx].strip()
    reader = csv.reader(StringIO(col_line))
    columns = [c.strip().lower() for c in next(reader)]

    try:
        ix = columns.index("pos_x")
        iz = columns.index("pos_z")
    except ValueError:
        raise ValueError(f"Missing pos_x/pos_z columns in {filepath}")

    i_sector = columns.index("sector") if "sector" in columns else None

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
    if not points:
        return points
    result = [points[0]]
    for p in points[1:]:
        dx = p[0] - result[-1][0]
        dz = p[1] - result[-1][1]
        if math.hypot(dx, dz) >= min_dist:
            result.append(p)
    return result


# ── Layer classification ─────────────────────────────────────────────────────

def classify_layer(filepath: str) -> str:
    """Return a layer type based on the filename."""
    name = os.path.splitext(os.path.basename(filepath))[0].lower()
    if "racingline" in name:
        return "racingline"
    if "centerline" in name:
        return "centerline"
    if "inner" in name and "bound" in name:
        return "inner_boundaries"
    if "outer" in name and "bound" in name:
        return "outer_boundaries"
    if "innerlimit" in name:
        return "innerlimit"
    if "outerlimit" in name:
        return "outerlimit"
    if "pitlane" in name or "pit" in name:
        return "pitlane"
    if "bound" in name:
        return "boundaries"
    return "other"


def friendly_name(layer_type: str) -> str:
    return layer_type.replace("_", " ").title()


# Grey palette — distinct shades, tastefully restrained
GREY_STYLES = {
    "centerline":       {"color": "#888888", "width_mult": 1.0,  "dash": ""},
    "boundaries":       {"color": "#606060", "width_mult": 1.2,  "dash": ""},
    "inner_boundaries": {"color": "#707070", "width_mult": 1.0,  "dash": ""},
    "outer_boundaries": {"color": "#555555", "width_mult": 1.0,  "dash": ""},
    "innerlimit":       {"color": "#9a9a9a", "width_mult": 0.8,  "dash": "6,3"},
    "outerlimit":       {"color": "#4a4a4a", "width_mult": 0.8,  "dash": "6,3"},
    "pitlane":          {"color": "#b0b0b0", "width_mult": 0.7,  "dash": "4,4"},
    "other":            {"color": "#787878", "width_mult": 0.8,  "dash": ""},
}

# Colored palette — faded/muted tones that won't clash with the racing line
COLOR_STYLES = {
    "centerline":       {"color": "#8a8a44", "width_mult": 1.0,  "dash": ""},       # muted olive
    "boundaries":       {"color": "#5c7a3a", "width_mult": 1.2,  "dash": ""},       # faded green
    "inner_boundaries": {"color": "#4a7a9a", "width_mult": 1.0,  "dash": ""},       # dusty blue
    "outer_boundaries": {"color": "#9a6a4a", "width_mult": 1.0,  "dash": ""},       # faded brown
    "innerlimit":       {"color": "#7a9a5a", "width_mult": 0.8,  "dash": "6,3"},    # sage green
    "outerlimit":       {"color": "#9a5a5a", "width_mult": 0.8,  "dash": "6,3"},    # dusty red
    "pitlane":          {"color": "#b0a060", "width_mult": 0.7,  "dash": "4,4"},    # faded gold
    "other":            {"color": "#6a7a8a", "width_mult": 0.8,  "dash": ""},       # slate
}

SECTOR_COLORS = [
    "#e63946",  # red
    "#457b9d",  # blue
    "#2a9d8f",  # teal
    "#e9c46a",  # gold
    "#f4a261",  # orange
    "#264653",  # dark teal
]

BG_COLOR = "#1a1a2e"
START_COLOR = "#00ff88"


# ── SVG rendering ────────────────────────────────────────────────────────────

def render_combined_svg(
    tracks: list,           # [(TrackData, layer_type), ...]
    width: int = 1000,
    stroke: float = 3.0,
    use_color: bool = False,
) -> str:
    """Render all tracks into a single combined SVG."""

    layer_styles = COLOR_STYLES if use_color else GREY_STYLES

    # Prepare all point sets
    processed = []
    for track, layer_type in tracks:
        pts = deduplicate(track.points)
        pts = smooth_points(pts, window=7)
        if len(pts) >= 2:
            processed.append((track, layer_type, pts))

    if not processed:
        raise ValueError("No valid track data to render")

    # Global bounding box across all layers
    all_x = [p[0] for _, _, pts in processed for p in pts]
    all_z = [p[1] for _, _, pts in processed for p in pts]
    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    range_x = max_x - min_x or 1.0
    range_z = max_z - min_z or 1.0

    padding = 60
    aspect = range_z / range_x
    height = int(width * aspect)
    height = max(height, int(width * 0.4))
    draw_w = width - 2 * padding
    draw_h = height - 2 * padding
    scale = min(draw_w / range_x, draw_h / range_z)

    def tx(x, z):
        sx = padding + (x - min_x) * scale + (draw_w - range_x * scale) / 2
        sy = padding + (max_z - z) * scale + (draw_h - range_z * scale) / 2
        return sx, sy

    def make_path_d(pts):
        svg_pts = [f"{tx(*p)[0]:.2f},{tx(*p)[1]:.2f}" for p in pts]
        d = "M " + " L ".join(svg_pts)
        first, last = pts[0], pts[-1]
        if math.hypot(first[0] - last[0], first[1] - last[1]) < range_x * 0.05:
            d += " Z"
        return d

    # Separate layers
    grey_layers = [(t, lt, pts) for t, lt, pts in processed if lt != "racingline"]
    racing_layers = [(t, lt, pts) for t, lt, pts in processed if lt == "racingline"]

    # Build SVG
    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">')
    parts.append(f'<rect width="100%" height="100%" fill="{BG_COLOR}"/>')

    # Grey layers (drawn first, underneath)
    for track, layer_type, pts in grey_layers:
        style = layer_styles.get(layer_type, layer_styles["other"])
        color = style["color"]
        w = stroke * style["width_mult"]
        dash = style["dash"]
        d = make_path_d(pts)

        parts.append(f'<path d="{d}" fill="none" '
                     f'stroke="#000000" stroke-width="{w + 2:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round" opacity="0.3"/>')

        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d}" fill="none" '
                     f'stroke="{color}" stroke-width="{w:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round"'
                     f'{dash_attr}/>')

    # Racing line (drawn on top, with sector colors)
    for track, layer_type, pts in racing_layers:
        d = make_path_d(pts)
        parts.append(f'<path d="{d}" fill="none" '
                     f'stroke="#000000" stroke-width="{stroke + 3:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round" opacity="0.5"/>')

        if track.sectors:
            boundaries = [0] + [s[0] for s in track.sectors] + [len(pts)]
            for i in range(len(boundaries) - 1):
                start = boundaries[i]
                end = min(boundaries[i + 1] + 1, len(pts))
                seg = pts[start:end]
                if len(seg) < 2:
                    continue
                color = SECTOR_COLORS[i % len(SECTOR_COLORS)]
                seg_d = "M " + " L ".join(
                    f"{tx(*p)[0]:.2f},{tx(*p)[1]:.2f}" for p in seg
                )
                parts.append(f'<path d="{seg_d}" fill="none" '
                             f'stroke="{color}" stroke-width="{stroke:.1f}" '
                             f'stroke-linecap="round" stroke-linejoin="round"/>')
        else:
            parts.append(f'<path d="{d}" fill="none" '
                         f'stroke="#e0e0e0" stroke-width="{stroke:.1f}" '
                         f'stroke-linecap="round" stroke-linejoin="round"/>')

        # Start/finish marker
        sx, sy = tx(*pts[0])
        parts.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="{stroke + 3:.1f}" '
                     f'fill="{START_COLOR}" stroke="#000" stroke-width="1.5"/>')

        # Sector boundary markers
        for idx, sec_num in track.sectors:
            if 0 <= idx < len(pts):
                mx, my = tx(*pts[idx])
                parts.append(f'<circle cx="{mx:.2f}" cy="{my:.2f}" '
                             f'r="{stroke + 1:.1f}" '
                             f'fill="#ffffff" stroke="#000" stroke-width="1" '
                             f'opacity="0.8"/>')
                parts.append(f'<text x="{mx + stroke + 4:.1f}" '
                             f'y="{my + 4:.1f}" '
                             f'font-family="Arial, sans-serif" font-size="11" '
                             f'fill="#ffffff" opacity="0.7">S{sec_num}</text>')

    # Title
    title_track = racing_layers[0][0] if racing_layers else processed[0][0]
    title = title_track.name
    if title_track.date:
        title += f"  ({title_track.date})"
    parts.append(f'<text x="{width // 2}" y="28" text-anchor="middle" '
                 f'font-family="Arial, sans-serif" font-size="18" '
                 f'font-weight="bold" fill="#ffffff">{_escape(title)}</text>')

    # Legend
    legend_y = height - 16
    legend_x = 16

    parts.append(f'<circle cx="{legend_x}" cy="{legend_y}" r="5" '
                 f'fill="{START_COLOR}"/>')
    parts.append(f'<text x="{legend_x + 12}" y="{legend_y + 4}" '
                 f'font-family="Arial, sans-serif" font-size="10" '
                 f'fill="#aaaaaa">Start/Finish</text>')
    legend_x += 100

    seen = {}
    for _, lt, _ in grey_layers:
        if lt not in seen:
            seen[lt] = layer_styles.get(lt, layer_styles["other"])
    for lt, style in seen.items():
        color = style["color"]
        parts.append(f'<line x1="{legend_x}" y1="{legend_y}" '
                     f'x2="{legend_x + 16}" y2="{legend_y}" '
                     f'stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{legend_x + 22}" y="{legend_y + 4}" '
                     f'font-family="Arial, sans-serif" font-size="10" '
                     f'fill="#aaaaaa">{friendly_name(lt)}</text>')
        legend_x += 22 + len(friendly_name(lt)) * 6 + 12

    if racing_layers:
        parts.append(f'<line x1="{legend_x}" y1="{legend_y}" '
                     f'x2="{legend_x + 16}" y2="{legend_y}" '
                     f'stroke="{SECTOR_COLORS[0]}" stroke-width="2"/>')
        parts.append(f'<text x="{legend_x + 22}" y="{legend_y + 4}" '
                     f'font-family="Arial, sans-serif" font-size="10" '
                     f'fill="#aaaaaa">Racing Line</text>')

    parts.append('</svg>')
    return "\n".join(parts)


def _escape(s: str) -> str:
    return (s.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Render a combined SVG track map from Telemetry .track files."
    )
    parser.add_argument("files", nargs="+", help=".track files (globs work on Windows)")
    parser.add_argument("-o", "--output", default=".", help="Output directory")
    parser.add_argument("--width", type=int, default=1000, help="SVG width (px)")
    parser.add_argument("--stroke", type=float, default=3.0, help="Track line width")
    parser.add_argument("--name", default=None,
                        help="Override output filename (without .svg)")
    parser.add_argument("--color", action="store_true",
                        help="Use faded colors instead of grey for non-racing layers")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Expand globs (Windows doesn't do this automatically)
    expanded = []
    for pattern in args.files:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            expanded.extend(sorted(matches))
        else:
            expanded.append(pattern)

    # Parse all files
    tracks = []
    for filepath in expanded:
        resolved = os.path.abspath(filepath)
        print(f"Loading: {filepath}")
        print(f"  Path: {resolved}")

        if not os.path.isfile(resolved):
            print(f"  SKIP: file not found")
            continue

        try:
            track = parse_track_file(filepath)
            layer = classify_layer(filepath)
            print(f"  Name  : {track.name}")
            print(f"  Layer : {layer}")
            print(f"  Points: {len(track.points)}")
            tracks.append((track, layer))
        except Exception as e:
            print(f"  ERROR: {e}")

    if not tracks:
        print("\nNo valid track files found.")
        sys.exit(1)

    # Render combined SVG
    print(f"\nRendering {len(tracks)} layers into one SVG...")
    svg = render_combined_svg(tracks, width=args.width, stroke=args.stroke,
                              use_color=args.color)

    # Output filename
    if args.name:
        out_stem = args.name
    else:
        racing = [t for t, lt in tracks if lt == "racingline"]
        base_track = racing[0] if racing else tracks[0][0]
        out_stem = re.sub(r'[^\w\-.]', '_', base_track.name)

    out_path = os.path.join(args.output, out_stem + ".svg")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg)

    print(f"-> {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()