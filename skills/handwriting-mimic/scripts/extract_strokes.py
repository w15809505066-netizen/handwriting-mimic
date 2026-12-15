"""Unified vector PDF + raster PDF/image handwriting stroke/glyph extractor.

Supports:
  1. Digital notebook vector PDFs (GoodNotes / Notability / Apple Pencil vector paths)
  2. Scanned/raster PDFs and photos/screenshots (.png, .jpg, .jpeg, .webp, .bmp)

Outputs normalized candidate clusters (`kind: "vector"` or `kind: "raster"`)
plus a numbered contact sheet PNG for visual verification and glyph labeling.
"""

from __future__ import annotations

import base64
import io
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from PIL import Image
from scipy import ndimage


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Stroke:
    rect: tuple[float, float, float, float]
    fill: tuple[float, float, float] | None
    color: tuple[float, float, float] | None
    width: float | None
    items: list[list[Any]] = field(default_factory=list)


def is_ink_drawing(d: dict[str, Any]) -> bool:
    rect = d["rect"]
    if rect.width > 350 and rect.height < 5:
        return False
    if rect.width > 400 and rect.height > 400:
        return False
    col = d.get("fill") or d.get("color")
    if col is None:
        return False
    lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
    return lum < 0.45


def serialize_items(items: list[tuple]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for item in items:
        op = item[0]
        if op == "l":
            p1, p2 = item[1], item[2]
            out.append(["l", round(p1.x, 3), round(p1.y, 3), round(p2.x, 3), round(p2.y, 3)])
        elif op == "c":
            p1, p2, p3, p4 = item[1], item[2], item[3], item[4]
            out.append([
                "c",
                round(p1.x, 3), round(p1.y, 3),
                round(p2.x, 3), round(p2.y, 3),
                round(p3.x, 3), round(p3.y, 3),
                round(p4.x, 3), round(p4.y, 3),
            ])
        elif op == "re":
            r = item[1]
            out.append(["re", round(r.x0, 3), round(r.y0, 3), round(r.x1, 3), round(r.y1, 3)])
        elif op == "qu":
            q = item[1]
            out.append([
                "qu",
                round(q.ul.x, 3), round(q.ul.y, 3),
                round(q.ur.x, 3), round(q.ur.y, 3),
                round(q.ll.x, 3), round(q.ll.y, 3),
                round(q.lr.x, 3), round(q.lr.y, 3),
            ])
    return out


def rects_close(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
    x_gap: float,
    y_gap: float,
) -> bool:
    return not (
        r1[2] + x_gap < r2[0]
        or r2[2] + x_gap < r1[0]
        or r1[3] + y_gap < r2[1]
        or r2[3] + y_gap < r1[1]
    )


def union_rect(rects: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def extract_vector_page_clusters(
    page: pymupdf.Page,
    x_gap: float = 0.75,
    y_gap: float = 1.6,
    max_width: float = 22.0,
    max_height: float = 22.0,
) -> list[dict[str, Any]]:
    """Extract vector glyph clusters from a digital notebook PDF page."""
    strokes: list[Stroke] = []
    for d in page.get_drawings():
        if not is_ink_drawing(d):
            continue
        items = serialize_items(d["items"])
        if not items:
            continue
        r = d["rect"]
        strokes.append(
            Stroke(
                rect=(round(r.x0, 3), round(r.y0, 3), round(r.x1, 3), round(r.y1, 3)),
                fill=tuple(round(c, 4) for c in d["fill"]) if d.get("fill") else None,
                color=tuple(round(c, 4) for c in d["color"]) if d.get("color") else None,
                width=round(d["width"], 3) if d.get("width") is not None else None,
                items=items,
            )
        )

    candidates = [
        s for s in strokes
        if (s.rect[2] - s.rect[0]) <= max_width and (s.rect[3] - s.rect[1]) <= max_height
    ]
    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        for j in range(i + 1, n):
            if rects_close(candidates[i].rect, candidates[j].rect, x_gap=x_gap, y_gap=y_gap):
                ur = union_rect([candidates[i].rect, candidates[j].rect])
                if (ur[2] - ur[0]) <= max_width and (ur[3] - ur[1]) <= max_height:
                    union(i, j)

    groups: dict[int, list[Stroke]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(candidates[i])

    clusters: list[dict[str, Any]] = []
    for g in groups.values():
        bbox = union_rect([s.rect for s in g])
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if (w < 0.8 and h < 0.8) or w > max_width or h > max_height:
            continue
        clusters.append({
            "kind": "vector",
            "bbox": [round(v, 3) for v in bbox],
            "width": round(w, 3),
            "height": round(h, 3),
            "strokes": [
                {
                    "rect": list(s.rect),
                    "fill": list(s.fill) if s.fill else None,
                    "color": list(s.color) if s.color else None,
                    "width": s.width,
                    "items": s.items,
                }
                for s in g
            ],
        })

    clusters.sort(key=lambda c: (int(c["bbox"][1] // 18), c["bbox"][0]))
    return clusters


def extract_raster_image_clusters(
    pil_img: Image.Image,
    dpi_scale: float | None = None,
) -> list[dict[str, Any]]:
    """Extract clean transparent PNG glyph clusters from a raster image or scanned PDF page."""
    rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    h_img, w_img = gray.shape

    # Estimate local paper background to neutralize lighting gradients and colored paper
    bg = ndimage.gaussian_filter(gray, sigma=18.0)
    diff = bg - gray  # positive where darker than surrounding paper

    # Remove faint/long horizontal or vertical ruled lines before thresholding
    dark_raw = diff > 22.0
    row_cov = dark_raw.mean(axis=1)
    col_cov = dark_raw.mean(axis=0)
    # Rows or columns where >55% is covered are very likely straight border/ruled lines, not handwriting
    line_rows = np.where((row_cov > 0.55) & (np.median(diff, axis=1) < 95.0))[0]
    line_cols = np.where((col_cov > 0.55) & (np.median(diff, axis=0) < 95.0))[0]

    ink_mask = (diff > 30.0) & (gray < 185.0)
    if len(line_rows) > 0:
        for r in line_rows:
            # Keep truly dark ink intersections, suppress faint ruled line pixels
            faint = diff[r, :] < 95.0
            ink_mask[r, faint] = False
    if len(line_cols) > 0:
        for c in line_cols:
            faint = diff[:, c] < 95.0
            ink_mask[faint, c] = False

    # Connected components
    labeled, num_feat = ndimage.label(ink_mask, structure=np.ones((3, 3), dtype=int))
    if num_feat == 0:
        return []

    slices = ndimage.find_objects(labeled)
    raw_boxes: list[tuple[int, int, int, int]] = []
    # Adaptive max box size based on image width
    max_comp_px = max(85, int(min(w_img, h_img) * 0.08))
    min_pixels = 6

    for label_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        y0, y1 = ys.start, ys.stop
        x0, x1 = xs.start, xs.stop
        bw, bh = x1 - x0, y1 - y0
        if bw > max_comp_px * 2.5 or bh > max_comp_px * 2.5:
            continue
        if bw < 2 and bh < 2:
            continue
        area = int((labeled[sl] == label_id).sum())
        if area < min_pixels:
            continue
        raw_boxes.append((x0, y0, x1, y1))

    if not raw_boxes:
        return []

    # Merge nearby disconnected strokes into single character boxes
    heights = [b[3] - b[1] for b in raw_boxes if (b[3] - b[1]) >= 8]
    med_h = statistics.median(heights) if heights else 24.0
    x_gap = max(2.0, med_h * 0.08)
    y_gap = max(3.5, med_h * 0.16)
    max_merge_w = max(48.0, med_h * 2.2)
    max_merge_h = max(48.0, med_h * 2.2)

    n = len(raw_boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(n):
        b1 = raw_boxes[i]
        for j in range(i + 1, n):
            b2 = raw_boxes[j]
            if rects_close(b1, b2, x_gap=x_gap, y_gap=y_gap):
                ur = union_rect([b1, b2])
                if (ur[2] - ur[0]) <= max_merge_w and (ur[3] - ur[1]) <= max_merge_h:
                    union(i, j)

    merged_groups: dict[int, list[tuple[int, int, int, int]]] = {}
    for i in range(n):
        merged_groups.setdefault(find(i), []).append(raw_boxes[i])

    # Convert merged height into normalized PDF points (~10 pt median height)
    pt_per_px = dpi_scale if dpi_scale is not None else (10.0 / max(med_h, 8.0))
    band_h = max(20, int(med_h * 1.4))

    clusters: list[dict[str, Any]] = []
    for boxes in merged_groups.values():
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
        y1 = max(b[3] for b in boxes)
        pw, ph = x1 - x0, y1 - y0
        if pw > max_merge_w or ph > max_merge_h:
            continue
        if pw < 3 and ph < 3:
            continue

        sub_mask = ink_mask[y0:y1, x0:x1]
        sub_diff = np.clip(diff[y0:y1, x0:x1], 0.0, 255.0)
        # Render clean transparent RGBA PNG tinted to ink color (30, 27, 27)
        alpha = np.where(sub_mask, np.clip(sub_diff * 2.4, 150, 255), 0).astype(np.uint8)
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        rgba[:, :, 0] = 30
        rgba[:, :, 1] = 27
        rgba[:, :, 2] = 27
        rgba[:, :, 3] = alpha

        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        w_pt = round(pw * pt_per_px, 3)
        h_pt = round(ph * pt_per_px, 3)
        clusters.append({
            "kind": "raster",
            "bbox": [round(x0 * pt_per_px, 3), round(y0 * pt_per_px, 3), round(x1 * pt_per_px, 3), round(y1 * pt_per_px, 3)],
            "px_bbox": [int(x0), int(y0), int(x1), int(y1)],
            "width": w_pt,
            "height": h_pt,
            "png_b64": png_b64,
        })

    clusters.sort(key=lambda c: (c["px_bbox"][1] // band_h, c["px_bbox"][0]))
    return clusters


def extract_from_inputs(
    input_paths: list[Path],
    pages_filter: set[int] | None = None,
    dpi: int = 200,
) -> list[dict[str, Any]]:
    """Extract clusters from PDFs (auto-detecting vector vs raster per page) and images."""
    all_clusters: list[dict[str, Any]] = []

    for path in input_paths:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            pil_img = Image.open(path)
            clusters = extract_raster_image_clusters(pil_img)
            for c in clusters:
                c["source_file"] = path.name
                c["page"] = 1
            all_clusters.extend(clusters)
            print(f"{path.name} (image): extracted {len(clusters)} raster glyph candidates")
            continue

        if suffix == ".pdf":
            doc = pymupdf.open(str(path))
            for pno in range(len(doc)):
                if pages_filter is not None and (pno + 1) not in pages_filter:
                    continue
                page = doc[pno]
                drawings = page.get_drawings()
                ink_count = sum(1 for d in drawings if is_ink_drawing(d))
                if ink_count >= 15:
                    clusters = extract_vector_page_clusters(page)
                    mode = "vector"
                else:
                    pix = page.get_pixmap(dpi=dpi)
                    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    clusters = extract_raster_image_clusters(pil_img, dpi_scale=72.0 / dpi)
                    mode = "raster"

                for c in clusters:
                    c["source_file"] = path.name
                    c["page"] = pno + 1
                all_clusters.extend(clusters)
                print(f"{path.name} p.{pno + 1} ({mode}): extracted {len(clusters)} glyph candidates")
            doc.close()
            continue

        raise ValueError(f"Unsupported input file type: {path}")

    return all_clusters


def draw_cluster_on_page(
    page: pymupdf.Page,
    shape: pymupdf.Shape,
    cluster: dict[str, Any],
    dx: float,
    dy: float,
    scale: float = 1.0,
    pending_images: list[tuple[pymupdf.Rect, bytes]] | None = None,
) -> None:
    """Draw a vector or raster cluster onto a PyMuPDF page/shape."""
    if cluster.get("kind") == "raster" or "png_b64" in cluster:
        w = max(cluster["width"], 0.1) * scale
        h = max(cluster["height"], 0.1) * scale
        rect = pymupdf.Rect(dx, dy, dx + w, dy + h)
        raw = base64.b64decode(cluster["png_b64"])
        if pending_images is not None:
            pending_images.append((rect, raw))
        else:
            page.insert_image(rect, stream=raw)
        return

    bx0, by0 = cluster["bbox"][0], cluster["bbox"][1]
    for s in cluster["strokes"]:
        for item in s["items"]:
            op = item[0]
            if op == "l":
                p1 = pymupdf.Point((item[1] - bx0) * scale + dx, (item[2] - by0) * scale + dy)
                p2 = pymupdf.Point((item[3] - bx0) * scale + dx, (item[4] - by0) * scale + dy)
                shape.draw_line(p1, p2)
            elif op == "c":
                p1 = pymupdf.Point((item[1] - bx0) * scale + dx, (item[2] - by0) * scale + dy)
                p2 = pymupdf.Point((item[3] - bx0) * scale + dx, (item[4] - by0) * scale + dy)
                p3 = pymupdf.Point((item[5] - bx0) * scale + dx, (item[6] - by0) * scale + dy)
                p4 = pymupdf.Point((item[7] - bx0) * scale + dx, (item[8] - by0) * scale + dy)
                shape.draw_bezier(p1, p2, p3, p4)
            elif op == "re":
                r = pymupdf.Rect(
                    (item[1] - bx0) * scale + dx,
                    (item[2] - by0) * scale + dy,
                    (item[3] - bx0) * scale + dx,
                    (item[4] - by0) * scale + dy,
                )
                shape.draw_rect(r)
            elif op == "qu":
                q = pymupdf.Quad(
                    pymupdf.Point((item[1] - bx0) * scale + dx, (item[2] - by0) * scale + dy),
                    pymupdf.Point((item[3] - bx0) * scale + dx, (item[4] - by0) * scale + dy),
                    pymupdf.Point((item[5] - bx0) * scale + dx, (item[6] - by0) * scale + dy),
                    pymupdf.Point((item[7] - bx0) * scale + dx, (item[8] - by0) * scale + dy),
                )
                shape.draw_quad(q)
        fill = tuple(s["fill"]) if s.get("fill") else None
        color = tuple(s["color"]) if s.get("color") else None
        width = (s["width"] * scale) if s.get("width") is not None else 0.0
        shape.finish(color=color, fill=fill, width=width)


def render_contact_sheet(
    clusters: list[dict[str, Any]],
    out_png: str | Path,
    cols: int = 18,
    cell_pt: float = 32.0,
    max_items: int = 600,
) -> None:
    """Render numbered glyph candidate cells to a crisp PNG for visual verification."""
    items = clusters[:max_items]
    n = max(1, len(items))
    rows = math.ceil(n / cols)
    width = cols * cell_pt
    height = rows * cell_pt

    doc = pymupdf.open()
    page = doc.new_page(width=width, height=height)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(0, 0, width, height))
    shape.finish(fill=(1, 1, 1), color=None)

    pending_imgs: list[tuple[pymupdf.Rect, bytes]] = []
    for idx, c in enumerate(items):
        r, col = idx // cols, idx % cols
        x0, y0 = col * cell_pt, r * cell_pt
        shape.draw_rect(pymupdf.Rect(x0, y0, x0 + cell_pt, y0 + cell_pt))
        shape.finish(color=(0.88, 0.88, 0.88), fill=None, width=0.4)

        cw, ch = max(c["width"], 0.1), max(c["height"], 0.1)
        scale = min((cell_pt - 8) / cw, (cell_pt - 12) / ch, 1.8)
        dx = x0 + (cell_pt - cw * scale) / 2.0
        dy = y0 + 10.0 + (cell_pt - 12.0 - ch * scale) / 2.0
        draw_cluster_on_page(page, shape, c, dx=dx, dy=dy, scale=scale, pending_images=pending_imgs)

    shape.commit()
    for rect, raw in pending_imgs:
        page.insert_image(rect, stream=raw)

    for idx in range(len(items)):
        r, col = idx // cols, idx % cols
        page.insert_text((col * cell_pt + 1.5, r * cell_pt + 7.5), str(idx), fontsize=6.5, color=(0.85, 0.1, 0.1))

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(dpi=200).save(str(out_png))
    doc.close()
