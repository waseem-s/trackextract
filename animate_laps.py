#!/usr/bin/env python3
"""
Animate lap telemetry over a track map.

Features:
  - Track boundaries in faint dark color
  - Racing line as dim reference
  - Driven line colored by sector
  - Two HUD styles: line graphs (default) or dashboard bars
  - Brake/throttle indicators above the car dot (on by default)
  - Optional dynamic zoom on braking points

Usage:
    python animate_laps.py session.csv --racing-line racingline.track --lap 1

    python animate_laps.py session.csv \\
        --racing-line racingline.track \\
        --boundaries innerlimit.track outerlimit.track \\
        --style dashboard --no-car-indicators --zoom
"""

import argparse
import csv
import glob
import math
import os
import re
import sys
from collections import deque
from io import StringIO

import cv2
import numpy as np


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_session_csv(filepath):
    laps = {}
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                lap = int(row["lap"])
                x = float(row["pos_x"])
                z = float(row["pos_z"])
                speed = float(row["speed_kph"])
                brake = float(row.get("brake", 0))
                throttle = float(row.get("throttle", 0))
                steer = float(row.get("steer", 0))
                sector = int(row["sector"])
                lap_time_ms = int(row.get("current_lap_time_ms", 0))
                gear = int(row.get("gear", 0))
            except (ValueError, KeyError):
                continue
            if lap not in laps:
                laps[lap] = []
            laps[lap].append({
                "x": z, "z": x,   # CSV axes swapped vs .track files
                "speed": speed,
                "brake": brake,
                "throttle": throttle,
                "steer": steer,
                "sector": sector,
                "lap_time_ms": lap_time_ms,
                "gear": gear,
            })
    return laps


def parse_track_file(filepath):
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
    ix, iz = columns.index("pos_x"), columns.index("pos_z")
    for line in lines[col_idx + 1:]:
        line = line.strip()
        if not line:
            continue
        try:
            reader = csv.reader(StringIO(line))
            vals = next(reader)
            points.append((float(vals[ix]), float(vals[iz])))
        except (ValueError, IndexError, StopIteration):
            continue
    return points


# ── Geometry ─────────────────────────────────────────────────────────────────

def distance_to_racing_line(x, z, rl_arr):
    pt = np.array([x, z], dtype=np.float64)
    a, b = rl_arr[:-1], rl_arr[1:]
    ab = b - a
    ab_sq = np.sum(ab * ab, axis=1)
    ab_sq = np.where(ab_sq < 1e-12, 1e-12, ab_sq)
    t = np.clip(np.sum((pt - a) * ab, axis=1) / ab_sq, 0.0, 1.0)
    closest = a + t[:, np.newaxis] * ab
    return float(np.min(np.sqrt(np.sum((pt - closest) ** 2, axis=1))))


def deduplicate_points(points, min_dist=0.5):
    if not points:
        return points
    result = [points[0]]
    for p in points[1:]:
        if math.hypot(p["x"] - result[-1]["x"], p["z"] - result[-1]["z"]) >= min_dist:
            result.append(p)
    return result


# ── Zoom ─────────────────────────────────────────────────────────────────────

def compute_smooth_zoom(points, zoom_in=2.8, zoom_out=1.0,
                        brake_threshold=0.1, attack=0.03, release=0.015):
    smoothed = [zoom_out]
    for i in range(1, len(points)):
        target = zoom_in if points[i]["brake"] > brake_threshold else zoom_out
        prev = smoothed[-1]
        rate = attack if target > prev else release
        smoothed.append(prev + (target - prev) * rate)
    return smoothed


# ── Colors ───────────────────────────────────────────────────────────────────

SECTOR_COLORS = [
    (70, 57, 230),    # red (BGR)
    (157, 123, 69),   # blue
    (143, 157, 42),   # teal
]
BG_COLOR = (46, 26, 26)
RACING_LINE_COLOR = (100, 100, 100)
BOUNDARY_COLOR = (55, 45, 45)

THROTTLE_COLOR_BGR = (0, 200, 80)
BRAKE_COLOR_BGR = (0, 50, 230)
STEER_COLOR_BGR = (0, 160, 255)
SPEED_COLOR_BGR = (230, 180, 50)


# ── HUD: Dashboard style (bars) ─────────────────────────────────────────────

def draw_bar(frame, x, y, w, h, value, color, label,
             bg=(30, 30, 30), border=(80, 80, 80)):
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    fill_w = max(0, min(int(w * abs(value)), w))
    cv2.rectangle(frame, (x, y), (x + fill_w, y + h), color, -1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), border, 1)
    cv2.putText(frame, label, (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1, cv2.LINE_AA)


def draw_steer_bar(frame, x, y, w, h, value, color,
                   bg=(30, 30, 30), border=(80, 80, 80)):
    cv2.rectangle(frame, (x, y), (x + w, y + h), bg, -1)
    center = x + w // 2
    fill_w = int((w / 2) * min(abs(value), 1.0))
    if value > 0:
        cv2.rectangle(frame, (center, y), (center + fill_w, y + h), color, -1)
    elif value < 0:
        cv2.rectangle(frame, (center - fill_w, y), (center, y + h), color, -1)
    cv2.line(frame, (center, y), (center, y + h), (120, 120, 120), 1)
    cv2.rectangle(frame, (x, y), (x + w, y + h), border, 1)
    cv2.putText(frame, "STEER", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1, cv2.LINE_AA)


def draw_hud_dashboard(frame, frame_w, hud_top, p, lap_num, dist, dist_color):
    bar_w, bar_h, bar_gap = 200, 16, 28
    bar_x = frame_w // 2 - bar_w // 2

    draw_bar(frame, bar_x, hud_top + 18, bar_w, bar_h,
             p["throttle"], THROTTLE_COLOR_BGR, "THROTTLE")
    draw_bar(frame, bar_x, hud_top + 18 + bar_gap, bar_w, bar_h,
             p["brake"], BRAKE_COLOR_BGR, "BRAKE")
    draw_steer_bar(frame, bar_x, hud_top + 18 + bar_gap * 2, bar_w, bar_h,
                   p["steer"], STEER_COLOR_BGR)


# ── HUD: Graph style (line traces) ──────────────────────────────────────────

GRAPH_WINDOW = 120  # number of samples to show in the rolling graph


def draw_hud_graph(frame, frame_w, hud_top, hud_h, history_idx, lap_points):
    """Draw rolling line graphs for throttle, brake, steer."""
    graph_w = 340
    graph_h = hud_h - 20
    graph_x = frame_w // 2 - graph_w // 2
    graph_y = hud_top + 10

    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (graph_x - 4, graph_y - 4),
                  (graph_x + graph_w + 4, graph_y + graph_h + 4),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Border
    cv2.rectangle(frame, (graph_x - 1, graph_y - 1),
                  (graph_x + graph_w + 1, graph_y + graph_h + 1),
                  (60, 60, 60), 1)

    # Gridlines
    for frac in [0.25, 0.5, 0.75]:
        gy = graph_y + int(graph_h * (1 - frac))
        cv2.line(frame, (graph_x, gy), (graph_x + graph_w, gy),
                 (40, 40, 40), 1)

    # Center line for steering
    cy = graph_y + graph_h // 2
    cv2.line(frame, (graph_x, cy), (graph_x + graph_w, cy),
             (50, 50, 50), 1)

    # Build the window of data
    start = max(0, history_idx - GRAPH_WINDOW + 1)
    end = history_idx + 1
    window = lap_points[start:end]
    n = len(window)
    if n < 2:
        return

    # X positions for each sample
    x_positions = np.linspace(graph_x, graph_x + graph_w, n, dtype=np.int32)

    def draw_trace(values, color, thickness=1):
        pts = []
        for i, v in enumerate(values):
            # Map 0..1 to graph_y+graph_h .. graph_y (bottom to top)
            py = int(graph_y + graph_h * (1.0 - max(0.0, min(1.0, v))))
            pts.append((int(x_positions[i]), py))
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32)
            cv2.polylines(frame, [arr], False, color, thickness, cv2.LINE_AA)

    # Steer needs remapping from [-1,1] to [0,1]
    steer_vals = [(w["steer"] + 1.0) / 2.0 for w in window]

    draw_trace([w["throttle"] for w in window], THROTTLE_COLOR_BGR, 2)
    draw_trace([w["brake"] for w in window], BRAKE_COLOR_BGR, 2)
    draw_trace(steer_vals, STEER_COLOR_BGR, 1)

    # Labels
    label_x = graph_x + graph_w + 8
    last = window[-1]
    labels = [
        ("THR", THROTTLE_COLOR_BGR, f"{last['throttle']*100:.0f}%"),
        ("BRK", BRAKE_COLOR_BGR, f"{last['brake']*100:.0f}%"),
        ("STR", STEER_COLOR_BGR, f"{last['steer']:+.2f}"),
    ]
    for i, (lbl, col, val) in enumerate(labels):
        ly = graph_y + 12 + i * 28
        cv2.putText(frame, lbl, (label_x, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)
        cv2.putText(frame, val, (label_x, ly + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)


# ── Car indicators ───────────────────────────────────────────────────────────

def draw_car_indicators(frame, cx, cy, throttle, brake):
    """Draw small brake/throttle bars above the car dot."""
    bar_w, bar_h = 40, 5
    gap = 14

    # Brake (red, above car)
    if brake > 0.05:
        bx = cx - bar_w // 2
        by = cy - gap - bar_h
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (30, 30, 30), -1)
        fill = max(1, int(bar_w * min(brake, 1.0)))
        cv2.rectangle(frame, (bx, by), (bx + fill, by + bar_h), (0, 0, 220), -1)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (80, 80, 80), 1)

    # Throttle (green, above brake or above car if no brake)
    if throttle > 0.05:
        tx_bar = cx - bar_w // 2
        ty = cy - gap - bar_h
        if brake > 0.05:
            ty -= (bar_h + 3)
        cv2.rectangle(frame, (tx_bar, ty), (tx_bar + bar_w, ty + bar_h),
                      (30, 30, 30), -1)
        fill = max(1, int(bar_w * min(throttle, 1.0)))
        cv2.rectangle(frame, (tx_bar, ty), (tx_bar + fill, ty + bar_h),
                      (0, 180, 60), -1)
        cv2.rectangle(frame, (tx_bar, ty), (tx_bar + bar_w, ty + bar_h),
                      (80, 80, 80), 1)


# ── Main render ──────────────────────────────────────────────────────────────

HUD_H = 110


def render_frame(
    frame_w, frame_h,
    lap_points, current_idx,
    racing_line_pts, rl_arr,
    boundary_layers,
    lap_num, dist_from_rl, track_name,
    zoom_level,
    base_cx, base_cy, base_half_w, base_half_h,
    style, car_indicators,
):
    p = lap_points[current_idx]
    frame = np.full((frame_h, frame_w, 3), BG_COLOR, dtype=np.uint8)

    draw_h = frame_h - HUD_H
    car_x, car_z = p["x"], p["z"]

    # View transform
    zoom_t = max(0.0, min(1.0, (zoom_level - 1.0) / 1.8))
    view_cx = base_cx + (car_x - base_cx) * zoom_t
    view_cz = base_cy + (car_z - base_cy) * zoom_t
    half_w = base_half_w / zoom_level
    half_h = base_half_h / zoom_level

    def tx(x, z):
        sx = int((x - (view_cx - half_w)) / (2 * half_w) * frame_w)
        sy = int(((view_cz + half_h) - z) / (2 * half_h) * draw_h)
        return sx, sy

    # Boundaries
    for boundary in boundary_layers:
        if len(boundary) >= 2:
            pts = np.array([tx(bp[0], bp[1]) for bp in boundary], dtype=np.int32)
            cv2.polylines(frame, [pts], True, BOUNDARY_COLOR, 2, cv2.LINE_AA)

    # Racing line
    if racing_line_pts and len(racing_line_pts) > 1:
        rl_screen = np.array([tx(rp[0], rp[1]) for rp in racing_line_pts],
                             dtype=np.int32)
        cv2.polylines(frame, [rl_screen], True, RACING_LINE_COLOR, 2, cv2.LINE_AA)

    # Driven path by sector
    if current_idx >= 1:
        seg_start = 0
        prev_sector = lap_points[0]["sector"]
        for i in range(1, current_idx + 1):
            cur_sector = lap_points[i]["sector"] if i < len(lap_points) else prev_sector
            if cur_sector != prev_sector or i == current_idx:
                seg = [(lap_points[j]["x"], lap_points[j]["z"])
                       for j in range(seg_start, min(i + 1, len(lap_points)))]
                if len(seg) >= 2:
                    sp = np.array([tx(s[0], s[1]) for s in seg], dtype=np.int32)
                    color = SECTOR_COLORS[(prev_sector - 1) % len(SECTOR_COLORS)]
                    cv2.polylines(frame, [sp], False, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.polylines(frame, [sp], False, color, 3, cv2.LINE_AA)
                seg_start = i
                prev_sector = cur_sector

    # Car dot
    cx, cy = tx(car_x, car_z)
    cv2.circle(frame, (cx, cy), 7, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 7, (0, 0, 0), 2, cv2.LINE_AA)

    # Car indicators (brake/throttle above dot)
    if car_indicators:
        draw_car_indicators(frame, cx, cy, p["throttle"], p["brake"])

    # Title
    cv2.putText(frame, track_name, (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    if zoom_level > 1.05:
        cv2.putText(frame, f"{zoom_level:.1f}x", (frame_w - 70, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)

    # ── HUD panel ────────────────────────────────────────────────────────
    hud_top = frame_h - HUD_H

    # Dark BG
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, hud_top), (frame_w, frame_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.line(frame, (0, hud_top), (frame_w, hud_top), (60, 60, 60), 1)

    # Left: lap info
    lx, ly = 15, hud_top + 8
    cv2.putText(frame, f"Lap {lap_num}", (lx, ly + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
    secs = p["lap_time_ms"] / 1000.0
    mins = int(secs // 60)
    cv2.putText(frame, f"{mins}:{secs - mins * 60:06.3f}", (lx, ly + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    gear_text = f"G{p['gear']}" if p["gear"] > 0 else "N"
    cv2.putText(frame, gear_text, (lx, ly + 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    # Center: telemetry (style-dependent)
    dist_color = ((0, 255, 100) if dist_from_rl < 2.0
                  else (0, 220, 255) if dist_from_rl < 5.0
                  else (60, 60, 255))

    if style == "dashboard":
        draw_hud_dashboard(frame, frame_w, hud_top, p, lap_num,
                           dist_from_rl, dist_color)
    else:
        draw_hud_graph(frame, frame_w, hud_top, HUD_H,
                       current_idx, lap_points)

    # Right: speed + distance
    rx = frame_w - 220
    ry = hud_top + 8
    cv2.putText(frame, f"{p['speed']:.0f}", (rx, ry + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "km/h", (rx + 85, ry + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)
    cv2.putText(frame, "Line dist", (rx, ry + 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{dist_from_rl:.1f}m", (rx, ry + 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, dist_color, 2, cv2.LINE_AA)

    return frame


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Animate lap telemetry with HUD overlay."
    )
    parser.add_argument("csv_file", help="Session CSV")
    parser.add_argument("--racing-line", default=None, help="Racing line .track file")
    parser.add_argument("--boundaries", nargs="*", default=[],
                        help="Boundary .track files (globs OK)")
    parser.add_argument("-o", "--output", default=".", help="Output directory")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--lap", type=int, default=None)
    parser.add_argument("--zoom", action="store_true",
                        help="Enable dynamic zoom on braking")
    parser.add_argument("--zoom-in", type=float, default=2.8)
    parser.add_argument("--style", choices=["graph", "dashboard"], default="graph",
                        help="Telemetry HUD style (default: graph)")
    parser.add_argument("--car-indicators", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Show brake/throttle indicators above car (default: on)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print(f"Parsing: {args.csv_file}")
    laps = parse_session_csv(args.csv_file)
    print(f"  Found {len(laps)} lap(s): {sorted(laps.keys())}")
    print(f"  Style: {args.style}, Car indicators: {args.car_indicators}")

    # Racing line
    racing_line_pts, rl_arr = None, None
    if args.racing_line:
        rl_files = glob.glob(args.racing_line)
        rl_file = rl_files[0] if rl_files else args.racing_line
        print(f"Loading racing line: {rl_file}")
        racing_line_pts = parse_track_file(rl_file)
        print(f"  Points: {len(racing_line_pts)}")
        rl_arr = np.array(racing_line_pts, dtype=np.float64)

    # Boundaries
    boundary_layers = []
    for pattern in args.boundaries:
        for fpath in sorted(glob.glob(pattern)):
            print(f"Loading boundary: {fpath}")
            try:
                pts = parse_track_file(fpath)
                print(f"  Points: {len(pts)}")
                boundary_layers.append(pts)
            except Exception as e:
                print(f"  ERROR: {e}")

    # Bounds
    all_x, all_z = [], []
    for _, points in laps.items():
        for p in points:
            all_x.append(p["x"]); all_z.append(p["z"])
    if racing_line_pts:
        for p in racing_line_pts:
            all_x.append(p[0]); all_z.append(p[1])
    for bl in boundary_layers:
        for p in bl:
            all_x.append(p[0]); all_z.append(p[1])

    min_x, max_x = min(all_x), max(all_x)
    min_z, max_z = min(all_z), max(all_z)
    range_x = max_x - min_x or 1.0
    range_z = max_z - min_z or 1.0

    margin = 1.1
    base_cx = (min_x + max_x) / 2
    base_cy = (min_z + max_z) / 2
    draw_h = args.height - HUD_H
    aspect = args.width / draw_h
    if range_x / range_z > aspect:
        base_half_w = range_x / 2 * margin
        base_half_h = base_half_w / aspect
    else:
        base_half_h = range_z / 2 * margin
        base_half_w = base_half_h * aspect

    # Track name
    with open(args.csv_file, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        first = next(reader)
        track_name = first.get("track", "Unknown").strip().strip('"')

    laps_to_render = [args.lap] if args.lap else sorted(laps.keys())

    for lap_num in laps_to_render:
        if lap_num not in laps:
            print(f"Lap {lap_num} not found, skipping")
            continue

        raw_points = laps[lap_num]
        points = deduplicate_points(raw_points, min_dist=1.0)
        print(f"\nLap {lap_num}: {len(raw_points)} raw -> {len(points)} deduped")

        if len(points) < 10:
            print(f"  Too few points, skipping"); continue

        local_rl_arr = rl_arr if rl_arr is not None else np.array(
            [(p["x"], p["z"]) for p in points], dtype=np.float64)

        zoom_curve = (compute_smooth_zoom(points, zoom_in=args.zoom_in)
                      if args.zoom else [1.0] * len(points))

        total = len(points)
        target_dur = min(total / args.fps, 90)
        step = max(1, int(total / (target_dur * args.fps)))
        frames = list(range(0, total, step))
        if frames[-1] != total - 1:
            frames.append(total - 1)

        out_path = os.path.join(args.output, f"{track_name}_lap{lap_num}.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, (args.width, args.height))

        print(f"  Rendering {len(frames)} frames @ {args.fps}fps -> {out_path}")

        for fn, idx in enumerate(frames):
            pt = points[idx]
            dist = distance_to_racing_line(pt["x"], pt["z"], local_rl_arr)

            f = render_frame(
                args.width, args.height,
                points, idx,
                racing_line_pts, local_rl_arr, boundary_layers,
                lap_num, dist, track_name, zoom_curve[idx],
                base_cx, base_cy, base_half_w, base_half_h,
                args.style, args.car_indicators,
            )
            writer.write(f)

            if fn % 100 == 0:
                print(f"    {fn / len(frames) * 100:.0f}%  frame {fn}/{len(frames)}")

        for _ in range(args.fps):
            writer.write(f)

        writer.release()
        print(f"  Done: {out_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()