"""Extract representative 96x96 style reference images for FontDiffuser.

Selects well-formed, multi-stroke characters (preferring Chinese characters)
from uploaded handwriting PDFs or images, renders them onto pure white
96x96 canvases with crisp black ink at ~72% fill, and builds a preview strip.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage

from extract_strokes import draw_cluster_on_page, extract_from_inputs


def _render_cluster_96(cluster: dict[str, Any], target_size: int = 96, fill_ratio: float = 0.72) -> Image.Image:
    """Render a vector or raster cluster centered onto a pure white 96x96 RGB image."""
    cw = max(float(cluster["width"]), 0.1)
    ch = max(float(cluster["height"]), 0.1)
    inner = target_size * fill_ratio

    if cluster.get("kind") == "raster" or "png_b64" in cluster:
        im = Image.open(io.BytesIO(base64.b64decode(cluster["png_b64"]))).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32)
        alpha = arr[:, :, 3] / 255.0
        # Composite onto white background and boost contrast to pure black ink
        gray = 255.0 * (1.0 - alpha)
        gray = np.clip((gray - 40.0) * 1.35, 0.0, 255.0).astype(np.uint8)
        pil_g = Image.fromarray(gray, mode="L")
        scale = min(inner / im.width, inner / im.height)
        nw = max(1, round(im.width * scale))
        nh = max(1, round(im.height * scale))
        resized = pil_g.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (target_size, target_size), 255)
        ox = (target_size - nw) // 2
        oy = (target_size - nh) // 2
        canvas.paste(resized, (ox, oy))
        return canvas.convert("RGB")

    # Vector cluster: render crisp grayscale via PyMuPDF at high res then binarize cleanly
    doc = pymupdf.open()
    page = doc.new_page(width=target_size, height=target_size)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(0, 0, target_size, target_size))
    shape.finish(fill=(1, 1, 1), color=None)

    scale = min(inner / cw, inner / ch)
    dx = (target_size - cw * scale) * 0.5
    dy = (target_size - ch * scale) * 0.5
    draw_cluster_on_page(page, shape, cluster, dx=dx, dy=dy, scale=scale)
    shape.commit()

    pix = page.get_pixmap(dpi=144)  # 2x resolution -> 192x192
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
    doc.close()
    img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
    return img.convert("RGB")


def _score_style_candidate(cluster: dict[str, Any], rendered_96: Image.Image) -> float:
    """Score a glyph candidate for suitability as a FontDiffuser style reference."""
    w = float(cluster["width"])
    h = float(cluster["height"])
    if w < 7.5 or h < 7.5 or w > 18.5 or h > 18.5:
        return -1.0

    aspect = w / max(h, 0.1)
    if aspect < 0.68 or aspect > 1.32:
        return -1.0

    arr = np.asarray(rendered_96.convert("L"), dtype=np.float32)
    ink = arr < 175.0
    ink_ratio = float(ink.mean())
    if ink_ratio < 0.045 or ink_ratio > 0.34:
        return -1.0

    # Connected component complexity inside 96x96 frame
    _, n_comp = ndimage.label(ink, structure=np.ones((3, 3), dtype=int))
    # Count horizontal+vertical stroke crossings along midline bands to favor multi-stroke Hanzi
    h_cross = int(np.sum(np.abs(np.diff(ink[32:64, :].astype(np.int32), axis=1))))
    v_cross = int(np.sum(np.abs(np.diff(ink[:, 32:64].astype(np.int32), axis=0))))
    complexity = h_cross + v_cross

    stroke_bonus = 0.0
    if cluster.get("kind") == "vector" and "strokes" in cluster:
        n_strokes = len(cluster["strokes"])
        if n_strokes < 3:
            return -1.0
        stroke_bonus = min(n_strokes, 12) * 3.0
    elif n_comp < 2 and complexity < 220:
        return -1.0

    # Aspect ratio closeness to square (1.0)
    square_score = max(0.0, 20.0 - abs(aspect - 1.0) * 30.0)
    # Prefer crisp ~12%..22% ink ratio
    density_score = max(0.0, 18.0 - abs(ink_ratio - 0.14) * 90.0)
    # Complexity score (multi-stroke Hanzi typically have 240..700 crossings)
    comp_score = min(complexity / 12.0, 45.0)
    size_score = min(w, h) * 1.2

    return stroke_bonus + square_score + density_score + comp_score + size_score


def extract_style_refs(
    input_paths: list[Path],
    out_dir: Path,
    num_refs: int = 8,
    pages_filter: set[int] | None = None,
    dpi: int = 200,
) -> list[Path]:
    """Extract top `num_refs` distinct style reference images and save a preview strip."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean previous style_XX.png files so stale refs don't linger
    for old in out_dir.glob("style_*.png"):
        old.unlink()

    clusters = extract_from_inputs(input_paths, pages_filter=pages_filter, dpi=dpi)
    scored: list[tuple[float, Image.Image, dict[str, Any]]] = []
    for c in clusters:
        im96 = _render_cluster_96(c, target_size=96, fill_ratio=0.72)
        sc = _score_style_candidate(c, im96)
        if sc > 0:
            scored.append((sc, im96, c))

    scored.sort(key=lambda item: item[0], reverse=True)

    # Select diverse candidates (avoid duplicate identical glyphs by normalized L2 pixel distance)
    selected: list[tuple[Image.Image, float, dict[str, Any]]] = []
    selected_vecs: list[np.ndarray] = []

    for sc, im96, c in scored:
        vec = (255.0 - np.asarray(im96.resize((32, 32), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)) / 255.0
        vec_norm = vec / (np.linalg.norm(vec) + 1e-6)
        is_dup = any(float(np.dot(vec_norm.ravel(), prev.ravel())) > 0.86 for prev in selected_vecs)
        if is_dup:
            continue
        selected.append((im96, sc, c))
        selected_vecs.append(vec_norm)
        if len(selected) >= num_refs:
            break

    # Relax similarity check if fewer than num_refs found
    if len(selected) < num_refs:
        for sc, im96, c in scored:
            if any(c is s[2] for s in selected):
                continue
            selected.append((im96, sc, c))
            if len(selected) >= num_refs:
                break

    saved_paths: list[Path] = []
    for idx, (im96, _, _) in enumerate(selected):
        p = out_dir / f"style_{idx:02d}.png"
        im96.save(p)
        saved_paths.append(p)

    # Render horizontal preview strip
    if selected:
        cell = 112
        strip = Image.new("RGB", (cell * len(selected), cell + 18), (248, 248, 248))
        doc = pymupdf.open()
        page = doc.new_page(width=cell * len(selected), height=cell + 18)
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(0, 0, cell * len(selected), cell + 18))
        shape.finish(fill=(0.97, 0.97, 0.97), color=None)
        shape.commit()
        for idx, p in enumerate(saved_paths):
            x0 = idx * cell + 8
            page.insert_image(pymupdf.Rect(x0, 16, x0 + 96, 112), filename=str(p))
            page.insert_text((x0 + 2, 12), f"style_{idx:02d}", fontsize=8.5, color=(0.8, 0.1, 0.1))
        preview_path = out_dir.parent / "style_refs_preview.png"
        page.get_pixmap(dpi=150).save(str(preview_path))
        doc.close()

    return saved_paths
