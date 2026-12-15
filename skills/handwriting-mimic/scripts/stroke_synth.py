"""Procedural organic vector stroke synthesizer for digits, letters, math & punctuation.

Synthesizes smooth, slightly slanted, tapered Apple-Pencil-like vector strokes
(no original copy-pasting, no printed fallback font) using Catmull-Rom splines
with natural per-variant control-point jitter and pressure taper.
"""

from __future__ import annotations

import math
import random
from typing import Any


INK_COLOR = [0.1176, 0.1059, 0.1059]


def _catmull_rom_chain(pts: list[tuple[float, float]], samples_per_seg: int = 6) -> list[tuple[float, float]]:
    """Sample a smooth Catmull-Rom spline passing through all control points."""
    if len(pts) <= 2:
        return list(pts)
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out: list[tuple[float, float]] = [pts[0]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(1, samples_per_seg + 1):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    return out


def _polyline_to_stroke(
    pts: list[tuple[float, float]],
    thickness: float,
    rng: random.Random,
    taper: bool = True,
    smooth: bool = False,
) -> dict[str, Any]:
    """Convert control points into a slightly tapered, organic-edged filled polygon vector stroke."""
    if len(pts) < 2:
        pts = [(pts[0][0], pts[0][1]), (pts[0][0] + 0.5, pts[0][1] + 0.5)]

    base_pts = _catmull_rom_chain(pts, samples_per_seg=5) if smooth and len(pts) >= 3 else list(pts)

    dense: list[tuple[float, float]] = [base_pts[0]]
    for i in range(len(base_pts) - 1):
        x0, y0 = base_pts[i]
        x1, y1 = base_pts[i + 1]
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(dist / 1.8))
        for k in range(1, steps + 1):
            t = k / steps
            jit = rng.uniform(-0.07, 0.07) if 0 < k < steps else 0.0
            dense.append((x0 + (x1 - x0) * t + jit, y0 + (y1 - y0) * t + jit))

    left_pts: list[tuple[float, float]] = []
    right_pts: list[tuple[float, float]] = []
    n = len(dense)
    for idx, (px, py) in enumerate(dense):
        if idx == 0:
            dx, dy = dense[1][0] - px, dense[1][1] - py
        elif idx == n - 1:
            dx, dy = px - dense[-2][0], py - dense[-2][1]
        else:
            dx, dy = dense[idx + 1][0] - dense[idx - 1][0], dense[idx + 1][1] - dense[idx - 1][1]
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        u = idx / max(1, n - 1)
        scale = (0.70 + 0.34 * math.sin(math.pi * u)) if taper else 1.0
        half = 0.5 * thickness * scale
        left_pts.append((px + nx * half, py + ny * half))
        right_pts.append((px - nx * half, py - ny * half))

    poly = left_pts + list(reversed(right_pts))
    items: list[list[Any]] = []
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    for i in range(len(poly)):
        p1 = poly[i]
        p2 = poly[(i + 1) % len(poly)]
        items.append(["l", round(p1[0], 3), round(p1[1], 3), round(p2[0], 3), round(p2[1], 3)])

    return {
        "rect": [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)],
        "fill": INK_COLOR,
        "color": None,
        "width": None,
        "items": items,
    }


def _dot_stroke(cx: float, cy: float, r: float, rng: random.Random) -> dict[str, Any]:
    pts = []
    steps = 10
    for i in range(steps):
        ang = 2.0 * math.pi * i / steps
        rad = r * rng.uniform(0.88, 1.12)
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    items = [
        ["l", round(pts[i][0], 3), round(pts[i][1], 3), round(pts[(i + 1) % steps][0], 3), round(pts[(i + 1) % steps][1], 3)]
        for i in range(steps)
    ]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {
        "rect": [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)],
        "fill": INK_COLOR,
        "color": None,
        "width": None,
        "items": items,
    }


def _normalize_variant(strokes: list[dict[str, Any]]) -> dict[str, Any]:
    x0 = min(s["rect"][0] for s in strokes)
    y0 = min(s["rect"][1] for s in strokes)
    x1 = max(s["rect"][2] for s in strokes)
    y1 = max(s["rect"][3] for s in strokes)
    out_strokes = []
    for s in strokes:
        items = [
            ["l", round(it[1] - x0, 3), round(it[2] - y0, 3), round(it[3] - x0, 3), round(it[4] - y0, 3)]
            for it in s["items"]
        ]
        out_strokes.append({
            "rect": [round(s["rect"][0] - x0, 3), round(s["rect"][1] - y0, 3), round(s["rect"][2] - x0, 3), round(s["rect"][3] - y0, 3)],
            "fill": s["fill"],
            "color": None,
            "width": None,
            "items": items,
        })
    return {
        "kind": "vector",
        "width": round(x1 - x0, 3),
        "height": round(y1 - y0, 3),
        "strokes": out_strokes,
    }


def _wave(x0: float, x1: float, y: float, amp: float, rng: random.Random) -> list[tuple[float, float]]:
    pts = []
    for i in range(9):
        t = i / 8.0
        px = x0 + (x1 - x0) * t
        py = y - amp * math.sin(2.0 * math.pi * t) + rng.uniform(-0.12, 0.12)
        pts.append((px, py))
    return pts


def _jitter_ctrl(pts: list[tuple[float, float]], rng: random.Random, slant: float, h: float, j: float = 0.28) -> list[tuple[float, float]]:
    """Apply subtle organic control-point perturbation and handwriting slant."""
    out = []
    for px, py in pts:
        sx = px + (h - py) * slant + rng.uniform(-j, j)
        sy = py + rng.uniform(-j, j)
        out.append((sx, sy))
    return out


# Handcrafted stroke paths in normalized ~[0..7] x [0..10] coordinate box (y down)
# Tuple format: list of strokes; each stroke is list of (x, y) control points, or ("dot", x, y)
ALNUM_PATHS: dict[str, list[Any]] = {
    # Digits
    "0": [[(3.4, 0.4), (1.3, 1.5), (0.6, 5.2), (1.4, 8.7), (3.4, 9.6), (5.2, 8.3), (5.6, 4.6), (4.7, 1.2), (3.2, 0.5)]],
    "1": [[(1.2, 2.0), (2.8, 0.4), (2.7, 9.6)]],
    "2": [[(0.9, 2.3), (2.5, 0.5), (4.8, 1.0), (5.3, 3.2), (3.2, 6.2), (0.6, 9.4), (5.8, 9.2)]],
    "3": [[(0.8, 1.6), (3.0, 0.3), (5.0, 1.5), (4.5, 3.8), (2.1, 4.7), (4.9, 5.6), (5.3, 8.0), (3.2, 9.6), (0.8, 8.6)]],
    "4": [[(4.4, 0.4), (0.5, 6.4), (6.2, 6.2)], [(4.5, 0.4), (4.3, 9.6)]],
    "5": [[(5.2, 0.6), (1.5, 0.7), (1.0, 4.5), (3.6, 4.1), (5.5, 5.7), (5.1, 8.3), (2.8, 9.6), (0.8, 8.5)]],
    "6": [[(4.6, 0.6), (2.2, 2.4), (0.8, 6.2), (1.5, 9.2), (3.8, 9.6), (5.3, 7.6), (4.6, 5.3), (2.1, 5.2), (0.9, 6.7)]],
    "7": [[(0.6, 0.8), (5.8, 0.6), (3.8, 5.0), (2.3, 9.6)]],
    "8": [[(3.4, 0.4), (1.3, 1.4), (1.4, 3.5), (3.4, 4.8), (5.2, 6.4), (5.0, 8.8), (2.8, 9.6), (0.8, 8.3), (1.3, 6.0), (3.4, 4.8), (5.0, 3.2), (4.8, 1.1), (3.3, 0.4)]],
    "9": [[(5.2, 2.2), (3.6, 0.5), (1.3, 1.3), (0.8, 3.6), (2.2, 5.2), (4.5, 4.6), (5.3, 2.3)], [(5.2, 2.4), (3.9, 9.6)]],

    # Uppercase letters
    "A": [[(0.5, 9.6), (3.4, 0.4), (6.3, 9.6)], [(1.5, 6.1), (5.3, 5.9)]],
    "B": [[(1.0, 0.4), (0.9, 9.6)], [(1.0, 0.6), (4.4, 0.7), (5.3, 2.4), (4.3, 4.4), (1.0, 4.8), (4.9, 5.3), (5.7, 7.5), (4.4, 9.4), (0.9, 9.5)]],
    "C": [[(5.6, 1.9), (3.8, 0.4), (1.4, 1.5), (0.5, 5.0), (1.4, 8.6), (3.8, 9.6), (5.7, 8.2)]],
    "D": [[(0.9, 0.4), (0.8, 9.6)], [(0.9, 0.6), (4.1, 0.8), (5.9, 3.2), (5.8, 6.8), (4.0, 9.2), (0.8, 9.5)]],
    "E": [[(5.4, 0.6), (1.0, 0.7), (0.9, 9.4), (5.6, 9.2)], [(1.0, 4.8), (4.5, 4.6)]],
    "F": [[(5.4, 0.6), (1.0, 0.7), (0.9, 9.6)], [(1.0, 4.8), (4.5, 4.6)]],
    "G": [[(5.5, 1.8), (3.6, 0.4), (1.3, 1.6), (0.5, 5.1), (1.4, 8.7), (3.9, 9.6), (5.7, 8.1), (5.6, 5.4), (3.5, 5.5)]],
    "H": [[(0.9, 0.4), (0.8, 9.6)], [(5.6, 0.4), (5.5, 9.6)], [(0.9, 4.8), (5.5, 4.7)]],
    "I": [[(1.2, 0.6), (4.8, 0.5)], [(3.0, 0.6), (2.9, 9.4)], [(1.1, 9.5), (4.9, 9.4)]],
    "J": [[(1.8, 0.6), (5.6, 0.5)], [(4.5, 0.6), (4.3, 7.2), (2.9, 9.5), (1.0, 8.8), (0.6, 7.2)]],
    "K": [[(1.0, 0.4), (0.9, 9.6)], [(5.6, 0.6), (1.1, 5.0), (5.8, 9.5)]],
    "L": [[(1.1, 0.4), (0.9, 9.4), (5.6, 9.2)]],
    "M": [[(0.7, 9.6), (1.2, 0.4), (3.8, 6.2), (6.3, 0.4), (6.8, 9.6)]],
    "N": [[(0.9, 9.6), (1.0, 0.4), (5.6, 9.5), (5.8, 0.4)]],
    "O": [[(3.4, 0.4), (1.1, 1.8), (0.6, 5.1), (1.4, 8.5), (3.5, 9.6), (5.6, 8.2), (6.0, 4.8), (5.2, 1.5), (3.3, 0.4)]],
    "P": [[(1.0, 0.4), (0.9, 9.6)], [(1.0, 0.6), (4.6, 0.7), (5.6, 2.6), (4.6, 4.8), (1.0, 5.0)]],
    "Q": [[(3.4, 0.4), (1.1, 1.8), (0.6, 5.1), (1.4, 8.5), (3.5, 9.5), (5.6, 8.2), (6.0, 4.8), (5.2, 1.5), (3.3, 0.4)], [(3.9, 6.8), (6.2, 9.8)]],
    "R": [[(1.0, 0.4), (0.9, 9.6)], [(1.0, 0.6), (4.6, 0.7), (5.5, 2.5), (4.4, 4.6), (1.1, 4.9)], [(2.7, 4.8), (5.9, 9.6)]],
    "S": [[(5.2, 1.5), (3.5, 0.4), (1.2, 1.3), (1.1, 3.4), (3.4, 4.8), (5.4, 6.4), (5.1, 8.8), (2.7, 9.6), (0.7, 8.3)]],
    "T": [[(0.4, 0.7), (6.4, 0.5)], [(3.4, 0.6), (3.3, 9.6)]],
    "U": [[(0.8, 0.4), (0.9, 6.9), (2.3, 9.5), (4.3, 9.3), (5.5, 6.8), (5.7, 0.4)]],
    "V": [[(0.6, 0.4), (3.2, 9.6), (6.0, 0.4)]],
    "W": [[(0.5, 0.4), (2.0, 9.6), (3.8, 3.2), (5.4, 9.6), (7.2, 0.4)]],
    "X": [[(0.7, 0.5), (5.8, 9.5)], [(5.8, 0.5), (0.6, 9.5)]],
    "Y": [[(0.7, 0.5), (3.3, 4.9), (6.0, 0.5)], [(3.3, 4.9), (3.2, 9.6)]],
    "Z": [[(0.8, 0.7), (5.6, 0.6), (0.7, 9.4), (5.9, 9.3)]],

    # Lowercase letters
    "a": [[(4.6, 3.8), (2.7, 3.1), (1.0, 4.4), (0.7, 7.1), (1.8, 9.4), (3.8, 9.1), (4.8, 6.7), (4.9, 3.4), (5.0, 9.4), (5.8, 9.6)]],
    "b": [[(1.0, 0.3), (0.9, 9.5)], [(1.0, 5.4), (2.9, 3.5), (4.9, 4.4), (5.2, 7.3), (3.4, 9.5), (1.0, 8.8)]],
    "c": [[(4.9, 4.2), (3.3, 3.2), (1.2, 4.3), (0.7, 6.8), (1.6, 9.2), (3.8, 9.5), (5.2, 8.2)]],
    "d": [[(4.8, 4.4), (2.9, 3.3), (1.0, 4.6), (0.8, 7.4), (2.2, 9.5), (4.2, 8.8), (4.9, 6.2)], [(5.0, 0.3), (4.8, 9.5), (5.6, 9.6)]],
    "e": [[(0.9, 6.2), (4.7, 5.8), (4.6, 3.9), (2.8, 3.1), (0.9, 4.4), (0.7, 7.2), (1.9, 9.4), (4.4, 9.2), (5.3, 8.1)]],
    "f": [[(4.6, 0.8), (3.4, 0.3), (2.3, 1.5), (2.1, 9.8)], [(0.7, 4.1), (4.3, 3.9)]],
    "g": [[(4.8, 4.1), (3.0, 3.2), (1.1, 4.3), (0.8, 6.8), (2.1, 8.4), (4.1, 7.7), (4.9, 5.4)], [(5.0, 3.5), (4.8, 9.2), (3.8, 11.4), (1.8, 11.5), (0.8, 10.3)]],
    "h": [[(0.9, 0.3), (0.8, 9.5)], [(0.9, 5.5), (2.6, 3.5), (4.3, 3.8), (4.8, 6.4), (4.7, 9.5)]],
    "i": [("dot", 1.5, 1.3), [(1.4, 3.6), (1.4, 9.4), (2.1, 9.6)]],
    "j": [("dot", 3.3, 1.2), [(3.2, 3.5), (3.0, 9.5), (1.9, 11.6), (0.6, 10.9)]],
    "k": [[(0.9, 0.3), (0.8, 9.6)], [(4.7, 3.6), (1.0, 6.6), (4.9, 9.5)]],
    "l": [[(1.3, 0.3), (1.2, 8.9), (2.2, 9.6)]],
    "m": [[(0.7, 3.6), (0.7, 9.5)], [(0.8, 5.2), (2.1, 3.4), (3.3, 4.4), (3.4, 9.5)], [(3.4, 5.2), (4.7, 3.4), (6.0, 4.4), (6.1, 9.5)]],
    "n": [[(0.8, 3.6), (0.8, 9.5)], [(0.9, 5.3), (2.6, 3.4), (4.4, 4.2), (4.6, 9.5)]],
    "o": [[(2.9, 3.2), (1.1, 4.3), (0.7, 6.7), (1.5, 9.1), (3.3, 9.5), (4.9, 8.2), (5.0, 5.3), (3.8, 3.4), (2.7, 3.2)]],
    "p": [[(1.0, 3.4), (0.8, 11.6)], [(1.0, 4.7), (2.9, 3.3), (4.8, 4.4), (4.9, 7.1), (3.2, 8.9), (1.0, 8.2)]],
    "q": [[(4.9, 4.3), (3.0, 3.2), (1.0, 4.4), (0.8, 7.0), (2.1, 8.8), (4.2, 8.0), (4.9, 5.5)], [(5.0, 3.5), (4.8, 11.5)]],
    "r": [[(0.9, 3.6), (0.8, 9.5)], [(0.9, 5.4), (2.3, 3.5), (4.2, 3.6)]],
    "s": [[(4.4, 4.1), (2.9, 3.2), (1.1, 3.9), (1.1, 5.4), (3.0, 6.4), (4.6, 7.6), (4.1, 9.2), (2.1, 9.6), (0.7, 8.7)]],
    "t": [[(2.2, 1.0), (2.0, 8.6), (3.2, 9.5), (4.4, 8.9)], [(0.6, 3.8), (4.1, 3.6)]],
    "u": [[(0.8, 3.6), (0.9, 7.6), (2.0, 9.4), (3.8, 8.8), (4.8, 6.5), (5.0, 3.5), (5.0, 9.5)]],
    "v": [[(0.6, 3.6), (2.6, 9.5), (4.9, 3.6)]],
    "w": [[(0.5, 3.6), (1.8, 9.5), (3.3, 4.8), (4.8, 9.5), (6.4, 3.6)]],
    "x": [[(0.7, 3.6), (4.8, 9.5)], [(4.7, 3.6), (0.7, 9.5)]],
    "y": [[(0.8, 3.6), (2.7, 8.8)], [(4.9, 3.6), (2.4, 10.6), (1.3, 11.7), (0.5, 11.4)]],
    "z": [[(0.8, 3.7), (4.7, 3.6), (0.7, 9.4), (5.0, 9.3)]],
}


def _make_symbol_variant(sym: str, rng: random.Random) -> dict[str, Any] | None:
    t = rng.uniform(0.92, 1.12)
    strokes: list[dict[str, Any]] = []

    if sym in ALNUM_PATHS:
        slant = rng.uniform(0.05, 0.13)
        h_ref = 10.0
        for item in ALNUM_PATHS[sym]:
            if isinstance(item, tuple) and item[0] == "dot":
                _, dx, dy = item
                sx = dx + (h_ref - dy) * slant + rng.uniform(-0.2, 0.2)
                sy = dy + rng.uniform(-0.2, 0.2)
                strokes.append(_dot_stroke(sx, sy, rng.uniform(0.68, 0.88), rng))
            else:
                pts = _jitter_ctrl(item, rng, slant=slant, h=h_ref, j=0.24)
                strokes.append(_polyline_to_stroke(pts, t * 0.96, rng, taper=True, smooth=(len(pts) >= 3)))
        return _normalize_variant(strokes)

    if sym == "一":
        w = rng.uniform(10.5, 11.8)
        dy = rng.uniform(-0.85, -0.45)  # Slight upward tilt rightwards, authentic Chinese handwriting
        pts = [(0.0, 1.0), (w * 0.45, 0.9 + dy * 0.45 + rng.uniform(-0.12, 0.12)), (w, 0.9 + dy)]
        strokes.append(_polyline_to_stroke(pts, t * 1.02, rng, taper=True, smooth=True))
    elif sym == "-":
        strokes.append(_polyline_to_stroke([(0, rng.uniform(0, 0.4)), (rng.uniform(5.8, 7.2), rng.uniform(-0.3, 0.2))], t, rng))
    elif sym == "+":
        w = rng.uniform(6.4, 7.6)
        h = rng.uniform(6.6, 7.8)
        strokes.append(_polyline_to_stroke([(w * 0.5 + rng.uniform(-0.3, 0.3), 0), (w * 0.48, h)], t, rng))
        strokes.append(_polyline_to_stroke([(0, h * 0.5 + rng.uniform(-0.2, 0.2)), (w, h * 0.47)], t, rng))
    elif sym == "=":
        w = rng.uniform(6.5, 7.8)
        dy = rng.uniform(2.5, 3.3)
        strokes.append(_polyline_to_stroke([(0, rng.uniform(0, 0.3)), (w, rng.uniform(-0.3, 0.2))], t, rng))
        strokes.append(_polyline_to_stroke([(rng.uniform(-0.2, 0.3), dy), (w, dy + rng.uniform(-0.3, 0.2))], t, rng))
    elif sym == "≈":
        w = rng.uniform(7.5, 8.8)
        strokes.append(_polyline_to_stroke(_wave(0, w, 1.6, 1.1, rng), t, rng))
        strokes.append(_polyline_to_stroke(_wave(0.2, w, 5.2, 1.1, rng), t, rng))
    elif sym == "~":
        w = rng.uniform(7.2, 8.6)
        strokes.append(_polyline_to_stroke(_wave(0, w, 1.8, 1.2, rng), t, rng))
    elif sym == "×":
        w = rng.uniform(5.8, 7.0)
        h = rng.uniform(6.0, 7.2)
        strokes.append(_polyline_to_stroke([(0, 0), (w, h)], t, rng))
        strokes.append(_polyline_to_stroke([(w, 0), (0, h)], t, rng))
    elif sym == "±":
        w = rng.uniform(6.4, 7.4)
        strokes.append(_polyline_to_stroke([(w * 0.5, 0), (w * 0.48, 6.2)], t, rng))
        strokes.append(_polyline_to_stroke([(0, 3.1), (w, 2.9)], t, rng))
        strokes.append(_polyline_to_stroke([(0.2, 8.2), (w, 8.0)], t, rng))
    elif sym == "|":
        h = rng.uniform(10.5, 11.8)
        strokes.append(_polyline_to_stroke([(rng.uniform(0, 0.5), 0), (0.2, h)], t, rng))
    elif sym in ("(", "（"):
        h = rng.uniform(10.5, 11.8)
        pts = [(2.8 * (2.0 * (i / 8.0) - 1.0) ** 2, h * (i / 8.0)) for i in range(9)]
        strokes.append(_polyline_to_stroke(pts, t, rng))
    elif sym in (")", "）"):
        h = rng.uniform(10.5, 11.8)
        pts = [(2.8 * (1.0 - (2.0 * (i / 8.0) - 1.0) ** 2), h * (i / 8.0)) for i in range(9)]
        strokes.append(_polyline_to_stroke(pts, t, rng))
    elif sym == "[":
        h = rng.uniform(10.5, 11.8)
        strokes.append(_polyline_to_stroke([(3.0, 0), (0.2, 0.1), (0.1, h), (3.1, h - 0.1)], t, rng))
    elif sym == "]":
        h = rng.uniform(10.5, 11.8)
        strokes.append(_polyline_to_stroke([(0, 0), (2.9, 0.1), (2.8, h), (0, h - 0.1)], t, rng))
    elif sym == ".":
        strokes.append(_dot_stroke(1.0, 1.0, rng.uniform(0.7, 0.95), rng))
    elif sym == "·":
        strokes.append(_dot_stroke(1.0, 1.0, rng.uniform(0.75, 0.95), rng))
    elif sym in (",", "，", "、"):
        dx = -0.9 if sym != "、" else 1.1
        strokes.append(_polyline_to_stroke([(1.4, 0.2), (1.4 + dx * 0.4, 1.5), (1.4 + dx, 2.8)], t * 0.95, rng))
    elif sym in (":", "："):
        strokes.append(_dot_stroke(1.2, 1.2, 0.78, rng))
        strokes.append(_dot_stroke(1.0, 5.6, 0.82, rng))
    elif sym in (";", "；"):
        strokes.append(_dot_stroke(1.4, 1.2, 0.78, rng))
        strokes.append(_polyline_to_stroke([(1.4, 4.8), (1.0, 6.2), (0.4, 7.4)], t * 0.9, rng))
    elif sym == "。":
        pts = [(1.8 + 1.5 * math.cos(2 * math.pi * i / 12), 1.8 + 1.5 * math.sin(2 * math.pi * i / 12)) for i in range(13)]
        strokes.append(_polyline_to_stroke(pts, t * 0.82, rng, taper=False))
    elif sym in ("!", "！"):
        strokes.append(_polyline_to_stroke([(1.2, 0), (1.0, 6.8)], t, rng))
        strokes.append(_dot_stroke(1.0, 9.2, 0.78, rng))
    elif sym in ("?", "？"):
        pts = [(0.6, 1.8), (1.6, 0.4), (3.8, 0.5), (4.6, 2.1), (3.8, 3.8), (2.3, 5.2), (2.3, 6.8)]
        strokes.append(_polyline_to_stroke(pts, t, rng, smooth=True))
        strokes.append(_dot_stroke(2.3, 9.1, 0.8, rng))
    elif sym == "∴":
        strokes.append(_dot_stroke(3.6, 0.8, 0.85, rng))
        strokes.append(_dot_stroke(0.8, 5.8, 0.85, rng))
        strokes.append(_dot_stroke(6.4, 5.9, 0.85, rng))
    elif sym == "/":
        strokes.append(_polyline_to_stroke([(4.8, 0), (0.2, 10.8)], t, rng))
    elif sym == "%":
        pts1 = [(1.6 + 1.3 * math.cos(2 * math.pi * i / 10), 1.8 + 1.3 * math.sin(2 * math.pi * i / 10)) for i in range(11)]
        pts2 = [(6.8 + 1.3 * math.cos(2 * math.pi * i / 10), 8.2 + 1.3 * math.sin(2 * math.pi * i / 10)) for i in range(11)]
        strokes.append(_polyline_to_stroke(pts1, t * 0.8, rng, taper=False))
        strokes.append(_polyline_to_stroke([(7.8, 0.4), (1.2, 9.6)], t * 0.9, rng))
        strokes.append(_polyline_to_stroke(pts2, t * 0.8, rng, taper=False))
    elif sym == "Ω":
        arc = []
        for i in range(13):
            ang = math.radians(220 - i * (260.0 / 12.0))
            arc.append((4.8 + 3.4 * math.cos(ang), 4.0 - 3.6 * math.sin(ang)))
        pts = [(0.5, 7.6), (3.0, 7.5)] + arc + [(6.6, 7.5), (9.4, 7.6)]
        strokes.append(_polyline_to_stroke(pts, t * 0.95, rng))
    elif sym == "→":
        strokes.append(_polyline_to_stroke([(0, 3.2), (10.5, 3.1)], t, rng))
        strokes.append(_polyline_to_stroke([(7.6, 1.0), (10.6, 3.1), (7.5, 5.4)], t * 0.92, rng))
    elif sym in ("≤", "≥", "<", ">", "≠"):
        if sym in ("<", "≤"):
            strokes.append(_polyline_to_stroke([(6.4, 0.5), (0.4, 3.2), (6.4, 6.0)], t, rng))
            if sym == "≤":
                strokes.append(_polyline_to_stroke([(0.5, 7.6), (6.5, 7.5)], t, rng))
        elif sym in (">", "≥"):
            strokes.append(_polyline_to_stroke([(0.4, 0.5), (6.4, 3.2), (0.4, 6.0)], t, rng))
            if sym == "≥":
                strokes.append(_polyline_to_stroke([(0.5, 7.6), (6.5, 7.5)], t, rng))
        else:
            strokes.append(_polyline_to_stroke([(0, 2.2), (7.2, 2.0)], t, rng))
            strokes.append(_polyline_to_stroke([(0, 5.0), (7.2, 4.9)], t, rng))
            strokes.append(_polyline_to_stroke([(5.6, 0.2), (1.8, 7.0)], t, rng))
    else:
        return None

    return _normalize_variant(strokes)


SYNTH_SUPPORTED = set(ALNUM_PATHS.keys()) | {
    "一", "-", "+", "=", "≈", "~", "×", "±", "|", "(", ")", "（", "）", "[", "]",
    ".", "·", ",", "，", "、", ":", "：", ";", "；", "。", "!", "！", "?", "？",
    "∴", "/", "%", "Ω", "→", "<", ">", "≤", "≥", "≠",
}


def synthesize_symbols(symbols: set[str] | list[str], variants: int = 4, seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Generate procedural organic vector stroke variants for digits, letters, math & punctuation."""
    rng = random.Random(seed)
    out: dict[str, list[dict[str, Any]]] = {}
    for sym in sorted(set(symbols)):
        if sym not in SYNTH_SUPPORTED:
            continue
        vs: list[dict[str, Any]] = []
        for _ in range(max(1, variants)):
            v = _make_symbol_variant(sym, rng)
            if v is not None:
                vs.append(v)
        if vs:
            out[sym] = vs
    return out
