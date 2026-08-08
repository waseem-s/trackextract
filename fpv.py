#!/usr/bin/env python3
"""
First-Person View lap animation.

Reads a merged.json produced by pipeline.py and renders an MP4 of a lap
from the driver's seat, following the racing line.

Scene:
    - grass everywhere (green)
    - asphalt (black) bounded by outerlimit / innerlimit
    - track boundaries drawn as thin white lines
    - simple sky above the horizon

Usage:
    python fpv.py pipeline_out/imola_2025/merged.json -o imola_fpv.mp4
    python fpv.py ... --duration 60 --fps 30 --width 1280 --height 720
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


class FPV:
    NEAR = 0.5                 # near-plane (metres)
    GRASS = (50, 140, 50)      # BGR
    ASPHALT = (25, 25, 25)
    SKY = (210, 170, 110)
    BOUNDARY = (240, 240, 240)
    KERB_A = (60, 60, 230)     # red
    KERB_B = (240, 240, 240)   # white

    # Layers that get drawn as outline lines (if present in merged.json)
    LINE_LAYERS = ("outerlimit", "innerlimit", "boundaries", "inner_boundaries")

    def __init__(
        self,
        merged: dict,
        width: int = 1280,
        height: int = 720,
        fov_deg: float = 80.0,
        cam_height: float = 1.1,
        fps: int = 30,
        lap_duration_s: float = 75.0,
        look_ahead_m: float = 8.0,
    ):
        self.merged = merged
        self.W, self.H = width, height
        self.fov = math.radians(fov_deg)
        self.focal = (width / 2) / math.tan(self.fov / 2)
        self.cam_h = cam_height
        self.fps = fps
        self.lap_s = lap_duration_s
        self.look_ahead = look_ahead_m

        if "racingline" not in merged:
            raise ValueError("merged.json has no racingline — cannot drive an FPV lap")
        self.racing = merged["racingline"]        # [x, z, y, flag]

        # Prefer innermost/outermost asphalt limits; fall back to boundaries
        self.outer = merged.get("outerlimit") or merged.get("boundaries")
        self.inner = merged.get("innerlimit") or merged.get("inner_boundaries")

        # Cumulative distance along racing line for smooth look-ahead
        self._cum = [0.0]
        for i in range(1, len(self.racing)):
            a, b = self.racing[i - 1], self.racing[i]
            self._cum.append(self._cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        self.track_len = self._cum[-1] or 1.0

    # ── camera ────────────────────────────────────────────────────────────
    def _sample(self, dist: float):
        """Point on racing line at given cumulative distance (wraps)."""
        d = dist % self.track_len
        # binary search
        lo, hi = 0, len(self._cum) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if self._cum[mid] <= d:
                lo = mid
            else:
                hi = mid
        a = self.racing[lo]
        b = self.racing[(lo + 1) % len(self.racing)]
        seg = self._cum[hi] - self._cum[lo] or 1.0
        t = (d - self._cum[lo]) / seg
        return (
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        )

    def _camera(self, progress: float):
        """Return (pos, fwd, right, up). Y is up. X/Z are world ground plane."""
        d = progress * self.track_len
        cx, cz, cy = self._sample(d)
        ax, az, _ = self._sample(d + self.look_ahead)
        fx, fz = ax - cx, az - cz
        mag = math.hypot(fx, fz) or 1.0
        fx, fz = fx / mag, fz / mag
        fwd = (fx, 0.0, fz)
        # right = fwd × up, with up = +Y
        right = (-fz, 0.0, fx)
        up = (0.0, 1.0, 0.0)
        pos = (cx, cy + self.cam_h, cz)
        return pos, fwd, right, up

    # ── projection ────────────────────────────────────────────────────────
    def _to_cam(self, px, py, pz, cam):
        pos, fwd, right, up = cam
        dx, dy, dz = px - pos[0], py - pos[1], pz - pos[2]
        lx = right[0] * dx + right[1] * dy + right[2] * dz
        ly = up[0] * dx + up[1] * dy + up[2] * dz
        lz = fwd[0] * dx + fwd[1] * dy + fwd[2] * dz
        return lx, ly, lz

    def _project(self, px, py, pz, cam):
        lx, ly, lz = self._to_cam(px, py, pz, cam)
        if lz < self.NEAR:
            return None
        sx = self.W / 2 + self.focal * lx / lz
        sy = self.H / 2 - self.focal * ly / lz
        return sx, sy, lz

    def _project_polygon(self, pts_xyz, cam):
        """Sutherland-Hodgman clip against near plane. pts_xyz: iterable of (x, z, y)."""
        pts = [(p[0], p[1], p[2] if len(p) > 2 else 0.0) for p in pts_xyz]
        n = len(pts)
        if n < 2:
            return []
        depths = [self._to_cam(x, y, z, cam)[2] for (x, z, y) in pts]

        out = []
        for i in range(n):
            j = (i + 1) % n
            xa, za, ya = pts[i]
            xb, zb, yb = pts[j]
            da, db = depths[i], depths[j]
            a_in = da >= self.NEAR
            b_in = db >= self.NEAR
            if a_in:
                p = self._project(xa, ya, za, cam)
                if p:
                    out.append((p[0], p[1]))
            if a_in != b_in:
                denom = db - da
                if denom != 0:
                    s = (self.NEAR - da) / denom
                    xi = xa + s * (xb - xa)
                    zi = za + s * (zb - za)
                    yi = ya + s * (yb - ya)
                    p = self._project(xi, yi, zi, cam)
                    if p:
                        out.append((p[0], p[1]))
        return out

    # ── frame rendering ───────────────────────────────────────────────────
    def render_frame(self, progress: float):
        cam = self._camera(progress)
        frame = np.empty((self.H, self.W, 3), dtype=np.uint8)
        # Sky + ground split at horizon (roughly middle, since pitch=0)
        horizon = self.H // 2
        frame[:horizon] = self.SKY
        frame[horizon:] = self.GRASS

        # Asphalt fill
        if self.outer:
            poly = self._project_polygon(self.outer, cam)
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(frame, [pts], self.ASPHALT)

        # Infield grass hole
        if self.inner:
            poly = self._project_polygon(self.inner, cam)
            if len(poly) >= 3:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(frame, [pts], self.GRASS)

        # Draw boundary / limit lines on top
        for layer in self.LINE_LAYERS:
            data = self.merged.get(layer)
            if not data:
                continue
            prev = None
            for pt in data:
                x, z = pt[0], pt[1]
                y = pt[2] if len(pt) > 2 else 0.0
                p = self._project(x, y, z, cam)
                if p and prev:
                    cv2.line(
                        frame,
                        (int(prev[0]), int(prev[1])),
                        (int(p[0]), int(p[1])),
                        self.BOUNDARY, 1, cv2.LINE_AA,
                    )
                prev = p

        # Minimal HUD
        speed_kmh = (self.track_len / self.lap_s) * 3.6
        cv2.putText(
            frame, f"{speed_kmh:5.0f} km/h",
            (20, self.H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (230, 230, 230), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"lap {progress * 100:5.1f}%",
            (self.W - 180, self.H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
            (230, 230, 230), 2, cv2.LINE_AA,
        )
        return frame

    # ── video ─────────────────────────────────────────────────────────────
    def render_video(self, out_path: Path):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n_frames = int(round(self.lap_s * self.fps))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, self.fps, (self.W, self.H))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        try:
            for i in range(n_frames):
                t = i / n_frames
                writer.write(self.render_frame(t))
                if i % max(1, n_frames // 20) == 0:
                    pct = i * 100 // n_frames
                    print(f"  {pct:3d}%  frame {i}/{n_frames}")
        finally:
            writer.release()
        print(f"  -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("merged_json", help="Path to a merged.json produced by pipeline.py")
    ap.add_argument("-o", "--output", default=None,
                    help="Output .mp4 path (default: <map>_fpv.mp4 next to the json)")
    ap.add_argument("--duration", type=float, default=75.0, help="Lap duration in seconds")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fov", type=float, default=80.0, help="Horizontal FOV degrees")
    ap.add_argument("--cam-height", type=float, default=1.1, help="Camera height above ground (m)")
    ap.add_argument("--look-ahead", type=float, default=8.0,
                    help="Metres ahead on racing line to aim camera (smooths heading)")
    args = ap.parse_args()

    src = Path(args.merged_json).resolve()
    with open(src, "r", encoding="utf-8") as f:
        merged = json.load(f)

    out = Path(args.output) if args.output else src.parent / f"{src.parent.name}_fpv.mp4"

    fpv = FPV(
        merged,
        width=args.width, height=args.height,
        fov_deg=args.fov, cam_height=args.cam_height,
        fps=args.fps, lap_duration_s=args.duration,
        look_ahead_m=args.look_ahead,
    )
    fpv.render_video(out)


if __name__ == "__main__":
    main()
