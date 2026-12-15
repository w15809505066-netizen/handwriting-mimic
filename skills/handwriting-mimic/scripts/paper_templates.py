"""Paper templates, page sizes, tones, and vector background renderers.

Supports A4, A5, B5, US Letter, and GoodNotes/Notability sizes across
blank, lined, lined-margin, grid, dot, cornell, gaozi (composition grid),
and exam styles in white, cream, or yellow-pad paper tones.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import pymupdf


PAGE_SIZES: dict[str, tuple[float, float]] = {
    "a4": (595.28, 841.89),
    "a5": (419.53, 595.28),
    "b5": (498.90, 708.66),
    "letter": (612.00, 792.00),
    "goodnotes": (455.04, 588.45),
}

PAPER_TONES: dict[str, dict[str, tuple[float, float, float]]] = {
    "white": {
        "bg": (1.0, 1.0, 1.0),
        "line": (0.8202, 0.8281, 0.8317),
        "minor": (0.88, 0.885, 0.89),
        "margin": (0.90, 0.56, 0.56),
        "header": (0.35, 0.37, 0.42),
    },
    "cream": {
        "bg": (0.980, 0.973, 0.945),
        "line": (0.82, 0.80, 0.75),
        "minor": (0.88, 0.86, 0.82),
        "margin": (0.86, 0.52, 0.50),
        "header": (0.38, 0.36, 0.33),
    },
    "yellow_pad": {
        "bg": (0.992, 0.976, 0.875),
        "line": (0.68, 0.78, 0.88),
        "minor": (0.78, 0.85, 0.91),
        "margin": (0.86, 0.45, 0.45),
        "header": (0.30, 0.36, 0.44),
    },
}

BACKGROUND_STYLES = (
    "blank",
    "lined",
    "lined_margin",
    "grid",
    "dot",
    "cornell",
    "gaozi",
    "exam",
)


@dataclass
class PaperSpec:
    """Resolved layout and background geometry for rendered pages."""

    size_name: str
    width: float
    height: float
    bg: str
    tone: str
    first_line_y: float
    line_spacing: float
    left_margin: float
    right_margin: float
    top_margin: float
    bottom_margin: float
    margin_line: bool = False
    margin_line_x: float | None = None
    grid_step: float = 14.173  # 5 mm in pt
    header_title: str = ""
    header_meta: str = ""
    cell_pitch: float | None = None  # Populated dynamically for gaozi


def _default_spec_for(size_name: str, bg: str, tone: str) -> PaperSpec:
    if size_name not in PAGE_SIZES:
        raise ValueError(f"Unknown page size {size_name!r}. Choose from {list(PAGE_SIZES)}")
    if bg not in BACKGROUND_STYLES:
        raise ValueError(f"Unknown background {bg!r}. Choose from {BACKGROUND_STYLES}")
    if tone not in PAPER_TONES:
        raise ValueError(f"Unknown tone {tone!r}. Choose from {list(PAPER_TONES)}")

    w, h = PAGE_SIZES[size_name]
    is_compact = size_name in ("a5", "goodnotes")
    lr_margin = 24.0 if size_name == "goodnotes" else (34.0 if size_name == "a5" else 46.0)
    top_m = 44.0 if is_compact else 56.0
    bot_m = 36.0 if is_compact else 52.0

    if bg == "blank":
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=top_m + 18.0,
            line_spacing=26.0,
            left_margin=lr_margin,
            right_margin=lr_margin,
            top_margin=top_m,
            bottom_margin=bot_m,
        )

    if bg == "lined":
        first_y = 49.5 if size_name == "goodnotes" else (top_m + 16.0)
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=first_y,
            line_spacing=25.0,
            left_margin=22.0 if size_name == "goodnotes" else lr_margin,
            right_margin=20.0 if size_name == "goodnotes" else lr_margin,
            top_margin=first_y - 16.0,
            bottom_margin=28.0 if size_name == "goodnotes" else bot_m,
        )

    if bg == "lined_margin":
        margin_x = round(w * 0.125, 2)
        first_y = 68.0 if not is_compact else 58.0
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=first_y,
            line_spacing=25.0,
            left_margin=margin_x + 12.0,
            right_margin=lr_margin * 0.85,
            top_margin=first_y - 18.0,
            bottom_margin=bot_m,
            margin_line=True,
            margin_line_x=margin_x,
        )

    if bg in ("grid", "dot"):
        step = 14.173  # 5 mm
        # Align top of grid nicely near margin, writing on every 2 grid squares (10 mm = 28.346 pt)
        grid_top = 42.5 if not is_compact else 34.0
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=grid_top + step * 2.0,
            line_spacing=step * 2.0,
            left_margin=lr_margin,
            right_margin=lr_margin,
            top_margin=grid_top,
            bottom_margin=bot_m,
            grid_step=step,
        )

    if bg == "cornell":
        cue_x = round(w * 0.27, 2)
        top_bar = 74.0 if not is_compact else 60.0
        summary_h = 108.0 if not is_compact else 82.0
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=top_bar + 26.0,
            line_spacing=25.0,
            left_margin=cue_x + 14.0,
            right_margin=32.0,
            top_margin=top_bar,
            bottom_margin=summary_h + 14.0,
            margin_line=True,
            margin_line_x=cue_x,
        )

    if bg == "gaozi":
        cols = 20 if not is_compact else 16
        side_m = 38.0 if not is_compact else 26.0
        usable_w = w - 2.0 * side_m
        box_w = usable_w / cols
        row_gap = 6.5
        top_y = 58.0 if not is_compact else 44.0
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=top_y + box_w,
            line_spacing=box_w + row_gap,
            left_margin=side_m,
            right_margin=side_m,
            top_margin=top_y,
            bottom_margin=46.0 if not is_compact else 34.0,
            grid_step=box_w,
            cell_pitch=box_w,
        )

    if bg == "exam":
        top_bar = 76.0 if not is_compact else 62.0
        return PaperSpec(
            size_name=size_name,
            width=w,
            height=h,
            bg=bg,
            tone=tone,
            first_line_y=top_bar + 28.0,
            line_spacing=28.0,
            left_margin=lr_margin,
            right_margin=lr_margin,
            top_margin=top_bar,
            bottom_margin=bot_m,
        )

    raise AssertionError("Unreachable")


PRESETS: dict[str, dict[str, Any]] = {
    "goodnotes-lined": {"size": "goodnotes", "bg": "lined", "tone": "white", "label": "原笔记横线本 (455×588pt 1:1 复刻)"},
    "a4-blank": {"size": "a4", "bg": "blank", "tone": "white", "label": "A4 纯白空白纸"},
    "a4-lined": {"size": "a4", "bg": "lined", "tone": "white", "label": "A4 经典条纹横线纸 (25pt 行距)"},
    "a4-lined-margin": {"size": "a4", "bg": "lined_margin", "tone": "white", "label": "A4 红边装订条纹纸"},
    "a4-grid": {"size": "a4", "bg": "grid", "tone": "white", "label": "A4 5mm 方格/网格纸"},
    "a4-dot": {"size": "a4", "bg": "dot", "tone": "white", "label": "A4 5mm 点阵纸"},
    "a4-cornell": {"size": "a4", "bg": "cornell", "tone": "cream", "label": "A4 康奈尔笔记纸 (米白护眼)"},
    "a4-gaozi": {"size": "a4", "bg": "gaozi", "tone": "white", "label": "A4 20列方格作文稿纸"},
    "a4-exam": {"size": "a4", "bg": "exam", "tone": "white", "label": "A4 答题纸/试卷纸"},
    "b5-lined": {"size": "b5", "bg": "lined", "tone": "cream", "label": "B5 笔记本条纹横线纸"},
    "b5-grid": {"size": "b5", "bg": "grid", "tone": "cream", "label": "B5 5mm 方格纸"},
    "a5-dot": {"size": "a5", "bg": "dot", "tone": "cream", "label": "A5 手帐点阵纸"},
    "letter-lined": {"size": "letter", "bg": "lined_margin", "tone": "yellow_pad", "label": "US Letter 经典黄色拍纸簿 (Legal Pad)"},
}


def resolve_paper_spec(
    preset: str | None = None,
    size: str | None = None,
    bg: str | None = None,
    tone: str | None = None,
    line_spacing: float | None = None,
    margin_line: bool | None = None,
    header_title: str = "",
    header_meta: str = "",
) -> PaperSpec:
    """Build a PaperSpec from a named preset plus optional CLI overrides."""
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset {preset!r}. Choose from {list(PRESETS)}")
        p = PRESETS[preset]
        eff_size = size or p["size"]
        eff_bg = bg or p["bg"]
        eff_tone = tone or p["tone"]
    else:
        eff_size = size or "a4"
        eff_bg = bg or "lined"
        eff_tone = tone or "white"

    spec = _default_spec_for(eff_size, eff_bg, eff_tone)
    overrides: dict[str, Any] = {}
    if line_spacing is not None:
        overrides["line_spacing"] = float(line_spacing)
    if margin_line is not None:
        overrides["margin_line"] = bool(margin_line)
        if margin_line and spec.margin_line_x is None:
            mx = round(spec.width * 0.125, 2)
            overrides["margin_line_x"] = mx
            overrides["left_margin"] = max(spec.left_margin, mx + 12.0)
    if header_title:
        overrides["header_title"] = header_title
    if header_meta:
        overrides["header_meta"] = header_meta

    return replace(spec, **overrides) if overrides else spec


def draw_paper_background(page: pymupdf.Page, spec: PaperSpec) -> None:
    """Draw the crisp vector paper background and optional header labels onto `page`."""
    colors = PAPER_TONES[spec.tone]
    bg_col = colors["bg"]
    line_col = colors["line"]
    minor_col = colors["minor"]
    margin_col = colors["margin"]
    header_col = colors["header"]

    w, h = spec.width, spec.height
    shape = page.new_shape()

    # Base paper fill
    shape.draw_rect(pymupdf.Rect(0.0, 0.0, w, h))
    shape.finish(fill=bg_col, color=None)

    if spec.bg == "blank":
        shape.commit()
        return

    deferred_texts: list[tuple[tuple[float, float], str, float]] = []

    if spec.bg in ("lined", "lined_margin"):
        y = spec.first_line_y
        end_y = h - 10.0 if spec.size_name == "goodnotes" and not spec.margin_line else h - max(20.0, spec.bottom_margin * 0.65)
        while y <= end_y:
            shape.draw_rect(pymupdf.Rect(0.0, y, w, y + 0.5))
            shape.finish(fill=line_col, color=None)
            y += spec.line_spacing

        if spec.margin_line and spec.margin_line_x is not None:
            mx = spec.margin_line_x
            shape.draw_line(pymupdf.Point(mx, 0.0), pymupdf.Point(mx, h))
            shape.finish(color=margin_col, width=0.8)
            # Second hairline 2pt left for classic notebook margin feel
            shape.draw_line(pymupdf.Point(mx - 2.2, 0.0), pymupdf.Point(mx - 2.2, h))
            shape.finish(color=margin_col, width=0.45)

    elif spec.bg == "grid":
        step = spec.grid_step
        x0 = max(18.0, spec.left_margin * 0.5)
        y0 = max(18.0, spec.top_margin - step)
        cols = int((w - 2.0 * x0) / step)
        rows = int((h - y0 - max(18.0, spec.bottom_margin * 0.45)) / step)
        x1 = x0 + cols * step
        y1 = y0 + rows * step

        for c in range(cols + 1):
            x = x0 + c * step
            is_major = (c % 5 == 0)
            shape.draw_line(pymupdf.Point(x, y0), pymupdf.Point(x, y1))
            shape.finish(color=line_col if is_major else minor_col, width=0.65 if is_major else 0.35)

        for r in range(rows + 1):
            y = y0 + r * step
            is_major = (r % 5 == 0)
            shape.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x1, y))
            shape.finish(color=line_col if is_major else minor_col, width=0.65 if is_major else 0.35)

    elif spec.bg == "dot":
        step = spec.grid_step
        x0 = max(20.0, spec.left_margin * 0.55)
        y0 = max(20.0, spec.top_margin - step)
        cols = int((w - 2.0 * x0) / step)
        rows = int((h - y0 - max(20.0, spec.bottom_margin * 0.5)) / step)
        for r in range(rows + 1):
            y = y0 + r * step
            for c in range(cols + 1):
                x = x0 + c * step
                shape.draw_circle(pymupdf.Point(x, y), 0.72)
                shape.finish(fill=line_col, color=None)

    elif spec.bg == "cornell":
        cue_x = spec.margin_line_x or round(w * 0.27, 2)
        top_y = spec.top_margin
        sum_y = h - (spec.bottom_margin - 14.0)
        left_edge = 26.0
        right_edge = w - 26.0

        # Horizontal lines only in right note area (between top_y and sum_y)
        y = spec.first_line_y
        while y < sum_y - 8.0:
            shape.draw_line(pymupdf.Point(cue_x + 4.0, y), pymupdf.Point(right_edge, y))
            shape.finish(color=minor_col, width=0.5)
            y += spec.line_spacing

        # Structural Cornell dividers
        shape.draw_line(pymupdf.Point(left_edge, top_y), pymupdf.Point(right_edge, top_y))
        shape.finish(color=line_col, width=1.1)
        shape.draw_line(pymupdf.Point(left_edge, sum_y), pymupdf.Point(right_edge, sum_y))
        shape.finish(color=line_col, width=1.1)
        shape.draw_line(pymupdf.Point(cue_x, top_y), pymupdf.Point(cue_x, sum_y))
        shape.finish(color=margin_col, width=0.9)

        deferred_texts.extend([
            ((left_edge + 2.0, top_y - 12.0), spec.header_title or "Topic / Title:", 9.0),
            ((right_edge - 120.0, top_y - 12.0), spec.header_meta or "Date:", 8.5),
            ((left_edge + 4.0, top_y + 13.0), "Cues / Questions", 7.5),
            ((left_edge + 4.0, sum_y + 14.0), "Summary", 7.5),
        ])

    elif spec.bg == "gaozi":
        box = spec.cell_pitch or spec.grid_step
        x0 = spec.left_margin
        usable_w = w - spec.left_margin - spec.right_margin
        cols = max(10, round(usable_w / box))
        x1 = x0 + cols * box
        row_gap = spec.line_spacing - box
        gaozi_green = (0.58, 0.75, 0.62) if spec.tone != "yellow_pad" else line_col

        y = spec.top_margin
        max_y = h - spec.bottom_margin
        while y + box <= max_y:
            # Outer row rectangle
            shape.draw_rect(pymupdf.Rect(x0, y, x1, y + box))
            shape.finish(color=gaozi_green, fill=None, width=0.7)
            # Inner vertical column dividers
            for c in range(1, cols):
                cx = x0 + c * box
                shape.draw_line(pymupdf.Point(cx, y), pymupdf.Point(cx, y + box))
                shape.finish(color=gaozi_green, width=0.45)
            # Bottom gap separator line
            shape.draw_line(pymupdf.Point(x0, y + box + row_gap * 0.55), pymupdf.Point(x1, y + box + row_gap * 0.55))
            shape.finish(color=gaozi_green, width=0.45)
            y += spec.line_spacing

    elif spec.bg == "exam":
        top_y = spec.top_margin
        left_e = spec.left_margin
        right_e = w - spec.right_margin
        # Header divider
        shape.draw_line(pymupdf.Point(left_e, top_y), pymupdf.Point(right_e, top_y))
        shape.finish(color=header_col, width=0.9)
        shape.draw_line(pymupdf.Point(left_e, top_y + 2.5), pymupdf.Point(right_e, top_y + 2.5))
        shape.finish(color=line_col, width=0.45)
        y = spec.first_line_y
        while y <= h - spec.bottom_margin:
            shape.draw_line(pymupdf.Point(left_e, y), pymupdf.Point(right_e, y))
            shape.finish(color=line_col, width=0.5)
            y += spec.line_spacing

        meta_line = spec.header_meta or "Name: ______________   ID: ______________   Date: __________"
        if spec.header_title:
            deferred_texts.append(((left_e, top_y - 26.0), spec.header_title, 11.0))
        deferred_texts.append(((left_e, top_y - 10.0), meta_line, 8.5))

    shape.commit()

    cjk_font = None
    for candidate in (
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Songti.ttc",
    ):
        from pathlib import Path
        if Path(candidate).exists():
            cjk_font = candidate
            break

    for pos, txt, fs in deferred_texts:
        if any(ord(ch) > 127 for ch in txt) and cjk_font:
            page.insert_text(pos, txt, fontsize=fs, fontname="hdr_cjk", fontfile=cjk_font, color=header_col)
        else:
            page.insert_text(pos, txt, fontsize=fs, color=header_col)
