#!/usr/bin/env python3
"""Bounded greedy group-union extractor for dense handwritten vector PDFs.

Prevents tight adjacent characters in continuous prose lines from chaining into
one oversized merged cluster, and renders ruled-line-ordered contact sheets
plus full-page reference previews.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pymupdf

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SCRIPTS_DIR = REPO_ROOT / "skills" / "handwriting-mimic" / "scripts"
if str(PLUGIN_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_SCRIPTS_DIR))

from extract_strokes import (
    Stroke,
    draw_cluster_on_page,
    is_ink_drawing,
    serialize_items,
    union_rect,
)


def bbox_gap(
    r1: tuple[float, float, float, float],
    r2: tuple[float, float, float, float],
) -> tuple[float, float]:
    return (
        max(0.0, max(r1[0] - r2[2], r2[0] - r1[2])),
        max(0.0, max(r1[1] - r2[3], r2[1] - r1[3])),
    )


def extract_bounded_clusters(
    page: pymupdf.Page,
    x_gap: float = 0.7,
    y_gap: float = 1.6,
    max_width: float = 15.0,
    max_height: float = 18.5,
    line_spacing: float = 25.0,
    first_line_y: float = 49.5,
) -> list[dict]:
    """Merge nearby ink strokes in closest-edge order while bounding group size."""
    strokes: list[Stroke] = []
    for d in page.get_drawings():
        if not is_ink_drawing(d):
            continue
        items = serialize_items(d["items"])
        if not items:
            continue
        r = d["rect"]
        if r.width > max_width * 1.5 or r.height > max_height * 1.2:
            continue
        strokes.append(
            Stroke(
                rect=(round(r.x0, 3), round(r.y0, 3), round(r.x1, 3), round(r.y1, 3)),
                fill=tuple(round(c, 4) for c in d["fill"]) if d.get("fill") else None,
                color=tuple(round(c, 4) for c in d["color"]) if d.get("color") else None,
                width=round(d["width"], 3) if d.get("width") is not None else None,
                items=items,
            )
        )

    n = len(strokes)
    parent = list(range(n))
    group_bbox = [s.rect for s in strokes]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            gx, gy = bbox_gap(strokes[i].rect, strokes[j].rect)
            if gx <= x_gap and gy <= y_gap:
                edges.append((gx + 0.5 * gy, i, j))
    edges.sort()

    for _, i, j in edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        ur = union_rect([group_bbox[ri], group_bbox[rj]])
        if (ur[2] - ur[0]) <= max_width and (ur[3] - ur[1]) <= max_height:
            parent[ri] = rj
            group_bbox[rj] = ur

    groups: dict[int, list[Stroke]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(strokes[i])

    clusters: list[dict] = []
    for g in groups.values():
        bbox = union_rect([s.rect for s in g])
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w < 3.2 and h < 3.5:
            continue
        if w > max_width * 1.2 or h > max_height * 1.1:
            continue
        clusters.append(
            {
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
            }
        )

    top_offset = first_line_y - line_spacing
    clusters.sort(
        key=lambda c: (
            int(((c["bbox"][1] + c["bbox"][3]) * 0.5 - top_offset) // max(line_spacing, 1.0)),
            c["bbox"][0],
        )
    )
    return clusters


def render_sheet(
    clusters: list[dict],
    start_idx: int,
    out_png: Path,
    cols: int = 18,
    cell_pt: float = 34.0,
) -> None:
    rows = max(1, (len(clusters) + cols - 1) // cols)
    doc = pymupdf.open()
    page = doc.new_page(width=cols * cell_pt, height=rows * cell_pt)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(0, 0, cols * cell_pt, rows * cell_pt))
    shape.finish(fill=(1, 1, 1), color=None)

    for local_idx, c in enumerate(clusters):
        r, col = local_idx // cols, local_idx % cols
        x0, y0 = col * cell_pt, r * cell_pt
        shape.draw_rect(pymupdf.Rect(x0, y0, x0 + cell_pt, y0 + cell_pt))
        shape.finish(color=(0.88, 0.88, 0.88), fill=None, width=0.4)
        cw, ch = max(c["width"], 0.1), max(c["height"], 0.1)
        sc = min((cell_pt - 8) / cw, (cell_pt - 12) / ch, 1.8)
        dx = x0 + (cell_pt - cw * sc) / 2.0
        dy = y0 + 10.0 + (cell_pt - 12.0 - ch * sc) / 2.0
        draw_cluster_on_page(page, shape, c, dx=dx, dy=dy, scale=sc)
    shape.commit()

    for local_idx in range(len(clusters)):
        global_idx = start_idx + local_idx
        r, col = local_idx // cols, local_idx % cols
        page.insert_text((col * cell_pt + 1.5, r * cell_pt + 7.5), str(global_idx), fontsize=6.5, color=(0.85, 0.1, 0.1))

    page.get_pixmap(dpi=200).save(str(out_png))
    doc.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Extract bounded glyph clusters from dense handwritten vector PDFs")
    p.add_argument("--pdf", required=True, help="Input vector PDF path")
    p.add_argument("--pages", default=None, help="Comma-separated 1-indexed page numbers (default: all)")
    p.add_argument("--out-dir", required=True, help="Output directory for clusters.json and contact sheets")
    p.add_argument("--x-gap", type=float, default=0.7)
    p.add_argument("--y-gap", type=float, default=1.6)
    p.add_argument("--max-width", type=float, default=15.0)
    p.add_argument("--max-height", type=float, default=18.5)
    p.add_argument("--line-spacing", type=float, default=25.0)
    p.add_argument("--first-line-y", type=float, default=49.5)
    p.add_argument("--cols", type=int, default=18)
    p.add_argument("--per-sheet", type=int, default=216)
    p.add_argument("--save-previews", action="store_true", help="Also save 180-DPI page PNG previews")
    args = p.parse_args()

    pdf_path = Path(args.pdf)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(str(pdf_path))
    pages = (
        [int(x.strip()) for x in args.pages.split(",") if x.strip()]
        if args.pages
        else list(range(1, len(doc) + 1))
    )

    all_clusters: list[dict] = []
    for pno in pages:
        page = doc[pno - 1]
        if args.save_previews:
            prev = out_dir / f"page{pno}_preview.png"
            page.get_pixmap(dpi=180).save(str(prev))
            print(f"Saved preview -> {prev}")
        clusters = extract_bounded_clusters(
            page,
            x_gap=args.x_gap,
            y_gap=args.y_gap,
            max_width=args.max_width,
            max_height=args.max_height,
            line_spacing=args.line_spacing,
            first_line_y=args.first_line_y,
        )
        for c in clusters:
            c["source_file"] = pdf_path.name
            c["page"] = pno
        all_clusters.extend(clusters)
        print(f"Page {pno}: extracted {len(clusters)} bounded clusters")
    doc.close()

    clusters_json = out_dir / "clusters.json"
    clusters_json.write_text(json.dumps(all_clusters, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_clusters)} clusters -> {clusters_json}")

    for i in range(0, len(all_clusters), args.per_sheet):
        chunk = all_clusters[i : i + args.per_sheet]
        sheet_idx = i // args.per_sheet + 1
        out_png = out_dir / f"sheet_{sheet_idx}.png"
        render_sheet(chunk, i, out_png, cols=args.cols)
        print(f"Saved {out_png} (indices {i}..{i + len(chunk) - 1})")


if __name__ == "__main__":
    main()
