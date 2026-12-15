"""Unified Handwritten Math & Text Renderer across configurable paper templates.

Supports:
  - Both vector glyph banks (Apple Pencil / GoodNotes polygons) and raster RGBA glyphs
  - Paper backgrounds from `paper_templates.py` (A4/B5/A5/Letter/GoodNotes × blank/lined/grid/dot/cornell/gaozi/exam)
  - Multi-page pagination, tall-fraction row spacing, line wrapping, and heading/indent layout
  - Hand-drawn organic fraction bars and square-root radicals
  - macOS CJK font fallback with subtle per-character jitter for unseen Chinese characters
"""

from __future__ import annotations

import base64
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pymupdf

from paper_templates import PAPER_TONES, PaperSpec, draw_paper_background


INK_COLOR = (0.1176, 0.1059, 0.1059)

CJK_FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]


def _find_cjk_fontfile() -> str | None:
    for p in CJK_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


TARGET_HEIGHTS: dict[str, float] = {
    "0": 9.2, "1": 9.6, "2": 9.2, "3": 10.2, "4": 10.4,
    "5": 9.6, "6": 10.2, "7": 10.0, "8": 10.2, "9": 12.2,
    "A": 10.5, "B": 9.5, "C": 9.2, "D": 10.2, "E": 9.5,
    "I": 11.0, "L": 9.5, "O": 8.6, "P": 11.0, "R": 10.4,
    "S": 9.8, "T": 10.5, "U": 10.0, "V": 10.0, "W": 10.2,
    "X": 9.6, "Z": 9.4, "Ω": 8.8,
    "a": 7.2, "b": 11.2, "c": 6.8, "d": 10.6, "e": 6.8, "f": 12.0, "g": 10.0, "h": 10.6,
    "i": 9.5, "j": 11.4, "k": 10.4, "l": 10.6, "m": 6.8, "n": 6.8, "o": 6.8, "p": 9.8,
    "q": 9.8, "r": 6.8, "s": 6.8, "t": 9.8, "u": 7.2, "v": 6.8, "w": 6.8, "x": 7.2,
    "y": 9.8, "z": 7.2,
    "(": 11.0, ")": 11.0, "|": 11.5,
    "=": 4.0, "-": 1.3, "+": 7.5, "≈": 7.8, "×": 7.0, "~": 3.5, "%": 10.5,
    ".": 2.0, ",": 3.2, ":": 6.5, "∴": 7.2, ";": 7.4, "!": 10.0, "?": 10.0,
    "±": 8.6, "≤": 8.0, "≥": 8.0, "<": 6.5, ">": 6.5, "≠": 7.2, "→": 5.5, "·": 2.0, "/": 10.5, "[": 11.0, "]": 11.0,
    "，": 3.4, "、": 3.2, "。": 3.6, "：": 6.8, "；": 7.4, "！": 10.0, "？": 10.0, "（": 11.2, "）": 11.2,
    "max": 5.5, "min": 5.5, "U_CES": 11.2, "U_BE": 12.2,
    "U_I": 11.2, "U_o": 11.2, "R_L": 11.2, "(b)": 11.5,
    "50": 10.0, "20": 10.0,
    "由": 12.5, "电": 13.0, "为": 12.5, "是": 12.5, "设": 12.5, "一": 1.8,
}

DESCENDERS: dict[str, float] = {
    "9": 2.0, "f": 2.2, "g": 2.4, "j": 2.4, "p": 2.4, "q": 2.4, "y": 2.4,
    ",": 1.2, "(": 1.2, ")": 1.2, "|": 1.2, "[": 1.2, "]": 1.2,
    ";": 1.4, "，": 1.2, "、": 0.9, "；": 1.4, "（": 1.2, "）": 1.2,
    "U_CES": 1.8, "U_BE": 2.2, "U_I": 1.8, "U_o": 1.8, "R_L": 1.8, "(b)": 1.2,
}

CENTERED_OPS = {"=", "-", "+", "≈", "×", "~", ":", "：", "∴", "±", "≤", "≥", "<", ">", "≠", "→", "·"}
MIDLINE_HANZI = {"一"}


# --- Expression AST ---

class Expr:
    pass


@dataclass
class Token(Expr):
    text: str
    scale: float = 1.0


@dataclass
class Text(Expr):
    text: str
    scale: float = 1.0


@dataclass
class Space(Expr):
    width: float = 4.0


@dataclass
class Seq(Expr):
    items: Sequence[Expr]


@dataclass
class Sub(Expr):
    base: Expr
    sub: Expr
    sub_scale: float = 0.68
    y_drop: float = 2.6


@dataclass
class Sup(Expr):
    base: Expr
    sup: Expr
    sup_scale: float = 0.65
    y_lift: float = 5.5


@dataclass
class SubSup(Expr):
    base: Expr
    sub: Expr
    sup: Expr
    script_scale: float = 0.65


@dataclass
class Frac(Expr):
    num: Expr
    den: Expr
    inner_scale: float = 0.86
    pad_x: float = 3.5


@dataclass
class Sqrt(Expr):
    inner: Expr
    inner_scale: float = 0.92


@dataclass
class LineBlock:
    """A single document line produced by the Markdown+LaTeX parser."""
    kind: str  # "heading" | "line" | "blank" | "pagebreak"
    expr: Expr | None = None
    indent_spaces: int = 0
    level: int = 1


class HandwritingRenderer:
    def __init__(self, bank: dict[str, list[dict[str, Any]]], spec: PaperSpec, seed: int = 42) -> None:
        self.bank = bank
        self.spec = spec
        self.rng = random.Random(seed)
        self._last_variant: dict[str, int] = {}
        self.doc = pymupdf.open()
        self.pages: list[pymupdf.Page] = []
        self.shapes: list[pymupdf.Shape] = []
        self._finalized_pages: set[int] = set()
        self._pending_images: list[list[tuple[pymupdf.Rect, bytes]]] = []
        self._pending_fallback_text: list[tuple[int, float, float, str, float]] = []
        self.cjk_fontfile = _find_cjk_fontfile()
        self._cjk_font = pymupdf.Font(fontfile=self.cjk_fontfile) if self.cjk_fontfile else None

    def _finalize_page(self, page_idx: int) -> None:
        if page_idx in self._finalized_pages:
            return
        self.shapes[page_idx].commit()
        page = self.doc[page_idx]
        for rect, raw in self._pending_images[page_idx]:
            page.insert_image(rect, stream=raw)
        for pidx, x, y, text, fs in self._pending_fallback_text:
            if pidx != page_idx:
                continue
            if self.cjk_fontfile:
                page.insert_text(
                    (x, y),
                    text,
                    fontsize=fs,
                    fontname="cjk",
                    fontfile=self.cjk_fontfile,
                    color=INK_COLOR,
                )
            else:
                page.insert_text(
                    (x, y),
                    text,
                    fontsize=fs,
                    fontname="china-s",
                    color=INK_COLOR,
                )
        self._finalized_pages.add(page_idx)

    def add_page(self) -> int:
        if self.pages:
            self._finalize_page(len(self.pages) - 1)
        page = self.doc.new_page(width=self.spec.width, height=self.spec.height)
        draw_paper_background(page, self.spec)
        shape = page.new_shape()
        self.pages.append(page)
        self.shapes.append(shape)
        self._pending_images.append([])
        return len(self.pages) - 1

    def line_y(self, line_num: int) -> float:
        return self.spec.first_line_y + (line_num - 1) * self.spec.line_spacing

    def _pick_variant(self, key: str) -> dict[str, Any] | None:
        variants = self.bank.get(key)
        if not variants:
            return None
        if len(variants) == 1:
            return variants[0]
        last = self._last_variant.get(key, -1)
        choices = [i for i in range(len(variants)) if i != last]
        idx = self.rng.choice(choices)
        self._last_variant[key] = idx
        return variants[idx]

    def _default_target_height(self, key: str, natural_h: float) -> float:
        if key in TARGET_HEIGHTS:
            return TARGET_HEIGHTS[key]
        if len(key) == 1 and 0x4E00 <= ord(key) <= 0x9FFF:
            return 12.6
        return natural_h

    def _default_descent(self, key: str) -> float:
        if key in DESCENDERS:
            return DESCENDERS[key]
        if len(key) == 1 and 0x4E00 <= ord(key) <= 0x9FFF:
            return 1.4
        return 0.0

    def _glyph_scale(self, key: str, variant: dict[str, Any], user_scale: float) -> float:
        natural_h = max(variant["height"], 0.5)
        target_h = self._default_target_height(key, natural_h)
        blended_h = 0.75 * target_h + 0.25 * natural_h
        s = (blended_h / natural_h) * user_scale
        if len(key) == 1 and 0x4E00 <= ord(key) <= 0x9FFF and key not in MIDLINE_HANZI:
            max_w_scale = (13.6 * user_scale) / max(float(variant["width"]), 0.5)
            s = min(s, max_w_scale)
        return max(0.45 * user_scale, min(1.85 * user_scale, s))

    def _fallback_text_width(self, text: str, fontsize: float) -> float:
        if self._cjk_font is not None:
            return self._cjk_font.text_length(text, fontsize=fontsize)
        return sum((fontsize * 0.96 if ord(ch) > 127 else fontsize * 0.55) for ch in text)

    def _draw_variant(
        self,
        page_idx: int,
        variant: dict[str, Any],
        x: float,
        y: float,
        scale: float,
        tilt_rad: float = 0.0,
    ) -> None:
        if variant.get("kind") == "raster" or "png_b64" in variant:
            w = max(variant["width"], 0.1) * scale
            h = max(variant["height"], 0.1) * scale
            rect = pymupdf.Rect(x, y, x + w, y + h)
            raw = base64.b64decode(variant["png_b64"])
            self._pending_images[page_idx].append((rect, raw))
            return

        shape = self.shapes[page_idx]
        vw = max(variant["width"], 0.1)
        vh = max(variant["height"], 0.1)
        cx = vw * scale * 0.5
        cy = vh * scale * 0.5
        cos_t = math.cos(tilt_rad)
        sin_t = math.sin(tilt_rad)
        # Subtle elastic organic perturbation so repeated authentic glyphs vary naturally without losing legibility
        sx_jit = self.rng.uniform(0.975, 1.025)
        sy_jit = self.rng.uniform(0.975, 1.025)
        shear = self.rng.uniform(-0.032, 0.032)
        bow = self.rng.uniform(-0.20, 0.20)

        def tx(px: float, py: float) -> pymupdf.Point:
            u = min(max(py / vh, 0.0), 1.0)
            lx = (px * scale * sx_jit - cx) + shear * (cy - py * scale) + bow * (4.0 * u * (1.0 - u))
            ly = py * scale * sy_jit - cy
            return pymupdf.Point(lx * cos_t - ly * sin_t + cx + x, lx * sin_t + ly * cos_t + cy + y)

        for s in variant["strokes"]:
            for item in s["items"]:
                op = item[0]
                if op == "l":
                    shape.draw_line(tx(item[1], item[2]), tx(item[3], item[4]))
                elif op == "c":
                    shape.draw_bezier(
                        tx(item[1], item[2]),
                        tx(item[3], item[4]),
                        tx(item[5], item[6]),
                        tx(item[7], item[8]),
                    )
                elif op == "re":
                    p1, p2 = tx(item[1], item[2]), tx(item[3], item[4])
                    shape.draw_rect(pymupdf.Rect(p1.x, p1.y, p2.x, p2.y))
                elif op == "qu":
                    shape.draw_quad(
                        pymupdf.Quad(tx(item[1], item[2]), tx(item[3], item[4]), tx(item[5], item[6]), tx(item[7], item[8]))
                    )
            fill = INK_COLOR if s.get("fill") else None
            color = INK_COLOR if s.get("color") else None
            width = (s["width"] * scale) if s.get("width") is not None else 0.0
            shape.finish(color=color, fill=fill, width=width)

    def _draw_hand_bar(self, shape: pymupdf.Shape, x0: float, x1: float, y: float, thickness: float = 1.05) -> None:
        length = max(x1 - x0, 4.0)
        steps = max(6, int(length / 6.0))
        slope = self.rng.uniform(-0.012, 0.012)
        bow = self.rng.uniform(-0.45, 0.45)

        top_pts: list[pymupdf.Point] = []
        bot_pts: list[pymupdf.Point] = []
        for i in range(steps + 1):
            t = i / steps
            px = x0 + t * length
            arch = 4.0 * t * (1.0 - t) * bow
            jitter = self.rng.uniform(-0.18, 0.18)
            py = y + (px - (x0 + x1) * 0.5) * slope + arch + jitter
            taper = 0.72 + 0.28 * math.sin(math.pi * t)
            half_t = 0.5 * thickness * taper
            top_pts.append(pymupdf.Point(px, py - half_t))
            bot_pts.append(pymupdf.Point(px, py + half_t))

        poly = top_pts + list(reversed(bot_pts))
        for i in range(len(poly)):
            shape.draw_line(poly[i], poly[(i + 1) % len(poly)])
        shape.finish(fill=INK_COLOR, color=None)

    def _draw_hand_sqrt(
        self,
        shape: pymupdf.Shape,
        x_left: float,
        x_right: float,
        y_top: float,
        y_bottom: float,
        scale: float,
    ) -> None:
        mid_y = y_top + (y_bottom - y_top) * 0.58
        pts = [
            pymupdf.Point(x_left, mid_y + self.rng.uniform(-0.4, 0.4)),
            pymupdf.Point(x_left + 2.2 * scale, mid_y - 0.8 * scale),
            pymupdf.Point(x_left + 4.8 * scale, y_bottom + self.rng.uniform(-0.3, 0.5)),
            pymupdf.Point(x_left + 8.8 * scale, y_top + self.rng.uniform(-0.3, 0.3)),
            pymupdf.Point(x_right, y_top + self.rng.uniform(-0.4, 0.4)),
        ]
        for i in range(len(pts) - 1):
            shape.draw_line(pts[i], pts[i + 1])
        shape.finish(color=INK_COLOR, fill=None, width=1.05 * scale, lineCap=1, lineJoin=1)

    def _advance_gap(self, key: str, scale: float) -> float:
        if key in CENTERED_OPS:
            return 3.2 * scale
        if key in {"(", ")", "|", ".", ",", ":", "，", "。", "：", "、", "；", "！", "？", "（", "）"}:
            return 1.3 * scale
        if len(key) == 1 and 0x4E00 <= ord(key) <= 0x9FFF:
            return 1.2 * scale
        return 1.5 * scale

    def _pre_gap(self, key: str, scale: float) -> float:
        if key in CENTERED_OPS:
            return 2.6 * scale
        return 0.0

    def measure(self, expr: Expr, scale: float = 1.0) -> tuple[float, float, float]:
        """Return (width, ascent_above_baseline, descent_below_baseline) in pt."""
        if isinstance(expr, Space):
            return (expr.width * scale, 0.0, 0.0)

        if isinstance(expr, Token):
            s = scale * expr.scale
            v = self.bank.get(expr.text, [None])[0]
            if v is None:
                fs = 11.8 * s
                w = self._fallback_text_width(expr.text, fs) + 1.0 * s
                return (w, 10.5 * s, 1.8 * s)
            gs = self._glyph_scale(expr.text, v, s)
            w = v["width"] * gs + self._pre_gap(expr.text, s) + self._advance_gap(expr.text, s)
            h = v["height"] * gs
            if expr.text in CENTERED_OPS:
                mid = 4.6 * s
                return (w, mid + h * 0.5, max(0.0, h * 0.5 - mid))
            if expr.text in MIDLINE_HANZI:
                mid = 5.4 * s
                return (w, mid + h * 0.5, max(0.0, h * 0.5 - mid))
            desc = self._default_descent(expr.text) * s
            return (w, max(0.0, h - desc), desc)

        if isinstance(expr, Text):
            s = scale * expr.scale
            total_w = 0.0
            max_asc = 0.0
            max_desc = 0.0
            for ch in expr.text:
                if ch == " ":
                    total_w += 4.2 * s
                    continue
                cw, ca, cd = self.measure(Token(ch), scale=s)
                total_w += cw
                max_asc = max(max_asc, ca)
                max_desc = max(max_desc, cd)
            return (total_w, max_asc, max_desc)

        if isinstance(expr, Seq):
            total_w = 0.0
            max_asc = 0.0
            max_desc = 0.0
            for item in expr.items:
                w, a, d = self.measure(item, scale=scale)
                total_w += w
                max_asc = max(max_asc, a)
                max_desc = max(max_desc, d)
            return (total_w, max_asc, max_desc)

        if isinstance(expr, Sub):
            bw, ba, bd = self.measure(expr.base, scale=scale)
            sw, sa, sd = self.measure(expr.sub, scale=scale * expr.sub_scale)
            drop = expr.y_drop * scale
            return (bw + sw - 0.8 * scale, max(ba, sa - drop), max(bd, sd + drop))

        if isinstance(expr, Sup):
            bw, ba, bd = self.measure(expr.base, scale=scale)
            sw, sa, _ = self.measure(expr.sup, scale=scale * expr.sup_scale)
            lift = expr.y_lift * scale
            return (bw + sw - 0.6 * scale, max(ba, sa + lift), bd)

        if isinstance(expr, SubSup):
            bw, ba, bd = self.measure(expr.base, scale=scale)
            subw, _, subd = self.measure(expr.sub, scale=scale * expr.script_scale)
            supw, supa, _ = self.measure(expr.sup, scale=scale * expr.script_scale)
            return (bw + max(subw, supw), max(ba, supa + 5.2 * scale), max(bd, subd + 2.4 * scale))

        if isinstance(expr, Frac):
            fs = scale * expr.inner_scale
            nw, na, nd = self.measure(expr.num, scale=fs)
            dw, da, dd = self.measure(expr.den, scale=fs)
            bar_w = max(nw, dw) + 2.0 * expr.pad_x * scale
            bar_y_above_base = 4.6 * scale
            asc = bar_y_above_base + 2.5 * scale + nd + na
            desc = max(0.0, (2.8 * scale + da + dd) - bar_y_above_base)
            return (bar_w + 3.4 * scale, asc, desc)

        if isinstance(expr, Sqrt):
            fs = scale * expr.inner_scale
            iw, ia, idesc = self.measure(expr.inner, scale=fs)
            return (iw + 11.5 * scale, ia + 3.2 * scale, idesc + 0.8 * scale)

        raise TypeError(f"Unsupported Expr: {type(expr)}")

    def render_expr(
        self,
        page_idx: int,
        expr: Expr,
        x: float,
        baseline_y: float,
        scale: float = 1.0,
    ) -> float:
        shape = self.shapes[page_idx]

        if isinstance(expr, Space):
            return x + expr.width * scale

        if isinstance(expr, Token):
            s = scale * expr.scale
            v = self._pick_variant(expr.text)
            if v is None:
                fs = 11.8 * s * self.rng.uniform(0.97, 1.03)
                y_jit = self.rng.uniform(-0.4, 0.4)
                x_jit = self.rng.uniform(-0.2, 0.25)
                self._pending_fallback_text.append((page_idx, x + x_jit, baseline_y - 1.5 * s + y_jit, expr.text, fs))
                w = self._fallback_text_width(expr.text, fs) + 1.0 * s
                return x + w

            x += self._pre_gap(expr.text, s)
            scale_jit = self.rng.uniform(0.96, 1.04)
            gs = self._glyph_scale(expr.text, v, s) * scale_jit
            tilt = self.rng.uniform(-0.045, 0.045)
            y_jit = self.rng.uniform(-0.45, 0.45)

            gw = v["width"] * gs
            gh = v["height"] * gs

            if expr.text in CENTERED_OPS:
                mid_y = baseline_y - 4.6 * s
                draw_y = mid_y - gh * 0.5 + y_jit
            elif expr.text in MIDLINE_HANZI:
                mid_y = baseline_y - 5.4 * s
                draw_y = mid_y - gh * 0.5 + y_jit
            elif expr.text == ".":
                draw_y = baseline_y - gh - 0.4 * s + y_jit
            else:
                desc = self._default_descent(expr.text) * s
                draw_y = baseline_y - gh + desc + y_jit

            self._draw_variant(page_idx, v, x, draw_y, gs, tilt_rad=tilt)
            return x + gw + self._advance_gap(expr.text, s) * self.rng.uniform(0.88, 1.12)

        if isinstance(expr, Text):
            s = scale * expr.scale
            cur_x = x
            for ch in expr.text:
                if ch == " ":
                    cur_x += 4.2 * s * self.rng.uniform(0.9, 1.15)
                    continue
                cur_x = self.render_expr(page_idx, Token(ch), cur_x, baseline_y, scale=s)
            return cur_x

        if isinstance(expr, Seq):
            cur_x = x
            for item in expr.items:
                cur_x = self.render_expr(page_idx, item, cur_x, baseline_y, scale=scale)
            return cur_x

        if isinstance(expr, Sub):
            bx = self.render_expr(page_idx, expr.base, x, baseline_y, scale=scale)
            return self.render_expr(
                page_idx,
                expr.sub,
                bx - 0.8 * scale,
                baseline_y + expr.y_drop * scale,
                scale=scale * expr.sub_scale,
            )

        if isinstance(expr, Sup):
            bx = self.render_expr(page_idx, expr.base, x, baseline_y, scale=scale)
            return self.render_expr(
                page_idx,
                expr.sup,
                bx - 0.6 * scale,
                baseline_y - expr.y_lift * scale,
                scale=scale * expr.sup_scale,
            )

        if isinstance(expr, SubSup):
            bx = self.render_expr(page_idx, expr.base, x, baseline_y, scale=scale)
            sx1 = self.render_expr(
                page_idx, expr.sub, bx - 0.8 * scale, baseline_y + 2.4 * scale, scale=scale * expr.script_scale
            )
            sx2 = self.render_expr(
                page_idx, expr.sup, bx - 0.6 * scale, baseline_y - 5.2 * scale, scale=scale * expr.script_scale
            )
            return max(sx1, sx2)

        if isinstance(expr, Frac):
            fs = scale * expr.inner_scale
            nw, _, nd = self.measure(expr.num, scale=fs)
            dw, da, _ = self.measure(expr.den, scale=fs)
            bar_w = max(nw, dw) + 2.0 * expr.pad_x * scale

            x_bar0 = x + 1.2 * scale
            x_bar1 = x_bar0 + bar_w
            bar_y = baseline_y - 4.6 * scale

            self._draw_hand_bar(shape, x_bar0, x_bar1, bar_y, thickness=1.05 * scale)

            num_x = x_bar0 + (bar_w - nw) * 0.5
            num_base_y = bar_y - 2.6 * scale - nd
            self.render_expr(page_idx, expr.num, num_x, num_base_y, scale=fs)

            den_x = x_bar0 + (bar_w - dw) * 0.5
            den_base_y = bar_y + 2.8 * scale + da
            self.render_expr(page_idx, expr.den, den_x, den_base_y, scale=fs)

            return x_bar1 + 2.2 * scale

        if isinstance(expr, Sqrt):
            fs = scale * expr.inner_scale
            iw, ia, idesc = self.measure(expr.inner, scale=fs)
            y_top = baseline_y - ia - 2.2 * scale
            y_bottom = baseline_y + idesc + 0.5 * scale
            x_inner = x + 9.2 * scale
            self._draw_hand_sqrt(shape, x, x_inner + iw + 1.5 * scale, y_top, y_bottom, scale)
            self.render_expr(page_idx, expr.inner, x_inner, baseline_y, scale=fs)
            return x_inner + iw + 2.5 * scale

        raise TypeError(f"Unsupported Expr: {type(expr)}")

    def _split_expr_to_fit(self, expr: Expr, max_width: float, scale: float) -> list[Expr]:
        """Split a top-level Seq expression across multiple lines if wider than `max_width`."""
        w, _, _ = self.measure(expr, scale=scale)
        if w <= max_width or not isinstance(expr, Seq) or len(expr.items) <= 1:
            return [expr]

        lines: list[Expr] = []
        buf: list[Expr] = []
        buf_w = 0.0
        for item in expr.items:
            iw, _, _ = self.measure(item, scale=scale)
            if buf and buf_w + iw > max_width:
                lines.append(Seq(buf))
                buf = [item]
                buf_w = iw
            else:
                buf.append(item)
                buf_w += iw
        if buf:
            lines.append(Seq(buf))
        return lines

    def render_document(self, blocks: list[LineBlock], base_scale: float = 1.0) -> None:
        """Lay out and paginate parsed `LineBlock` items across ruled/grid/blank pages."""
        page_idx = self.add_page()
        step = self.spec.line_spacing
        y_base = self.spec.first_line_y - 1.5
        max_y = self.spec.height - self.spec.bottom_margin
        content_right = self.spec.width - self.spec.right_margin

        def advance_to_next_page() -> None:
            nonlocal page_idx, y_base
            page_idx = self.add_page()
            y_base = self.spec.first_line_y - 1.5

        for blk in blocks:
            if blk.kind == "pagebreak":
                advance_to_next_page()
                continue

            if blk.kind == "blank":
                y_base += step * 0.85
                continue

            if blk.expr is None:
                continue

            line_scale = base_scale * (1.16 if blk.kind == "heading" else 1.0)
            indent_pt = 0.0 if blk.kind == "heading" else blk.indent_spaces * 4.5 * base_scale
            # For gaozi composition grid, align writing nicely inside boxes near baseline
            x_start = self.spec.left_margin + indent_pt
            if self.spec.bg == "gaozi":
                x_start = self.spec.left_margin + (4.0 if blk.kind == "heading" else indent_pt + 2.0)

            avail_w = max(80.0, content_right - x_start)
            sub_exprs = self._split_expr_to_fit(blk.expr, avail_w, line_scale)

            for sub in sub_exprs:
                _, asc, desc = self.measure(sub, scale=line_scale)
                # Ensure tall fractions don't collide with previous line
                extra_above = max(0.0, asc - step * 0.72)
                if extra_above > 3.0:
                    y_base += math.ceil(extra_above / step) * step * 0.5

                if y_base + desc > max_y:
                    advance_to_next_page()
                    if extra_above > 3.0:
                        y_base += math.ceil(extra_above / step) * step * 0.5

                y_snap = y_base
                if self.spec.bg == "gaozi" and self.spec.cell_pitch:
                    y_snap = y_base - 3.5

                self.render_expr(page_idx, sub, x=x_start, baseline_y=y_snap, scale=line_scale)

                # Step down cleanly to next ruled line (reserving space if descent is large)
                extra_below = max(0.0, desc - step * 0.28)
                lines_used = 1 + (math.ceil(extra_below / step) if extra_below > 3.0 else 0)
                y_base += step * lines_used

    def save(
        self,
        out_pdf: str | Path,
        preview_dir: str | Path | None = None,
        preview_prefix: str = "page",
        dpi: int = 180,
    ) -> list[Path]:
        for pidx in range(len(self.pages)):
            self._finalize_page(pidx)

        out_pdf = Path(out_pdf)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.doc.subset_fonts()
        except Exception:
            pass
        self.doc.save(str(out_pdf), garbage=4, deflate=True)

        saved_previews: list[Path] = []
        if preview_dir is not None:
            pdir = Path(preview_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            for idx in range(len(self.doc)):
                p_out = pdir / f"{preview_prefix}_page_{idx + 1}.png"
                self.doc[idx].get_pixmap(dpi=dpi).save(str(p_out))
                saved_previews.append(p_out)

        self.doc.close()
        return saved_previews


def collect_tokens_from_expr(expr: Expr | None, out: set[str]) -> None:
    """Recursively collect every character / token string referenced by an Expr."""
    if expr is None or isinstance(expr, Space):
        return
    if isinstance(expr, Token):
        out.add(expr.text)
    elif isinstance(expr, Text):
        for ch in expr.text:
            if ch != " ":
                out.add(ch)
    elif isinstance(expr, Seq):
        for item in expr.items:
            collect_tokens_from_expr(item, out)
    elif isinstance(expr, Sub):
        collect_tokens_from_expr(expr.base, out)
        collect_tokens_from_expr(expr.sub, out)
    elif isinstance(expr, Sup):
        collect_tokens_from_expr(expr.base, out)
        collect_tokens_from_expr(expr.sup, out)
    elif isinstance(expr, SubSup):
        collect_tokens_from_expr(expr.base, out)
        collect_tokens_from_expr(expr.sub, out)
        collect_tokens_from_expr(expr.sup, out)
    elif isinstance(expr, Frac):
        collect_tokens_from_expr(expr.num, out)
        collect_tokens_from_expr(expr.den, out)
    elif isinstance(expr, Sqrt):
        collect_tokens_from_expr(expr.inner, out)


def collect_tokens_from_blocks(blocks: list[LineBlock]) -> set[str]:
    """Collect every character / token string across parsed document blocks."""
    out: set[str] = set()
    for blk in blocks:
        collect_tokens_from_expr(blk.expr, out)
    return out
