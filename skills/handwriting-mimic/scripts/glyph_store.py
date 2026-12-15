"""Handwriting profile management, normalization, glyph merging, and verification sheets."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image


PLUGIN_ROOT = Path(__file__).resolve().parents[3]
PROFILES_DIR = PLUGIN_ROOT / "profiles"


def profile_path(name: str, profiles_dir: Path = PROFILES_DIR) -> Path:
    return profiles_dir / name / "glyph_bank.json"


def list_profiles(profiles_dir: Path = PROFILES_DIR) -> list[dict[str, Any]]:
    if not profiles_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(profiles_dir.iterdir()):
        p = d / "glyph_bank.json"
        if d.is_dir() and p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            out.append({
                "name": d.name,
                "path": str(p),
                "symbols": len(data),
                "variants": sum(len(v) for v in data.values()),
            })
    return out


def load_profile(name_or_path: str, profiles_dir: Path = PROFILES_DIR) -> dict[str, list[dict[str, Any]]]:
    p = Path(name_or_path)
    if not p.exists():
        p = profile_path(name_or_path, profiles_dir)
    if not p.exists():
        raise FileNotFoundError(f"Profile not found: {name_or_path}")
    return json.loads(p.read_text(encoding="utf-8"))


def save_profile(name: str, bank: dict[str, list[dict[str, Any]]], profiles_dir: Path = PROFILES_DIR) -> Path:
    p = profile_path(name, profiles_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
    return p


def normalize_vector_strokes(strokes: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate vector strokes so their bounding box starts at (0, 0)."""
    x0 = min(s["rect"][0] for s in strokes)
    y0 = min(s["rect"][1] for s in strokes)
    x1 = max(s["rect"][2] for s in strokes)
    y1 = max(s["rect"][3] for s in strokes)

    norm_strokes = []
    for s in strokes:
        new_items = []
        for item in s["items"]:
            op = item[0]
            if op == "l":
                new_items.append([
                    "l",
                    round(item[1] - x0, 3), round(item[2] - y0, 3),
                    round(item[3] - x0, 3), round(item[4] - y0, 3),
                ])
            elif op == "c":
                new_items.append([
                    "c",
                    round(item[1] - x0, 3), round(item[2] - y0, 3),
                    round(item[3] - x0, 3), round(item[4] - y0, 3),
                    round(item[5] - x0, 3), round(item[6] - y0, 3),
                    round(item[7] - x0, 3), round(item[8] - y0, 3),
                ])
            elif op == "re":
                new_items.append([
                    "re",
                    round(item[1] - x0, 3), round(item[2] - y0, 3),
                    round(item[3] - x0, 3), round(item[4] - y0, 3),
                ])
            elif op == "qu":
                new_items.append([
                    "qu",
                    round(item[1] - x0, 3), round(item[2] - y0, 3),
                    round(item[3] - x0, 3), round(item[4] - y0, 3),
                    round(item[5] - x0, 3), round(item[6] - y0, 3),
                    round(item[7] - x0, 3), round(item[8] - y0, 3),
                ])
        norm_strokes.append({
            "rect": [
                round(s["rect"][0] - x0, 3),
                round(s["rect"][1] - y0, 3),
                round(s["rect"][2] - x0, 3),
                round(s["rect"][3] - y0, 3),
            ],
            "fill": s.get("fill"),
            "color": s.get("color"),
            "width": s.get("width"),
            "items": new_items,
        })

    return {
        "kind": "vector",
        "width": round(x1 - x0, 3),
        "height": round(y1 - y0, 3),
        "strokes": norm_strokes,
    }


def _cluster_to_variant(cluster: dict[str, Any]) -> dict[str, Any]:
    if cluster.get("kind") == "raster" or "png_b64" in cluster:
        return {
            "kind": "raster",
            "width": float(cluster["width"]),
            "height": float(cluster["height"]),
            "png_b64": cluster["png_b64"],
        }
    return normalize_vector_strokes(cluster["strokes"])


def _merge_raster_clusters(selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Composite multiple raster clusters by their relative bbox coordinates."""
    bx0 = min(c["bbox"][0] for c in selected)
    by0 = min(c["bbox"][1] for c in selected)
    bx1 = max(c["bbox"][2] for c in selected)
    by1 = max(c["bbox"][3] for c in selected)

    # Render into an RGBA canvas proportional to first item's pixel density
    first_img = Image.open(io.BytesIO(base64.b64decode(selected[0]["png_b64"])))
    px_per_pt = first_img.width / max(selected[0]["width"], 0.1)
    cw = max(1, round((bx1 - bx0) * px_per_pt))
    ch = max(1, round((by1 - by0) * px_per_pt))
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    for c in selected:
        im = Image.open(io.BytesIO(base64.b64decode(c["png_b64"]))).convert("RGBA")
        ox = round((c["bbox"][0] - bx0) * px_per_pt)
        oy = round((c["bbox"][1] - by0) * px_per_pt)
        canvas.alpha_composite(im, (ox, oy))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return {
        "kind": "raster",
        "width": round(bx1 - bx0, 3),
        "height": round(by1 - by0, 3),
        "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


def merge_mappings(
    bank: dict[str, list[dict[str, Any]]],
    clusters: list[dict[str, Any]],
    mapping: dict[str, list[Any]],
    replace: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Merge verified cluster-to-symbol mappings into a glyph bank.

    Each entry in `mapping[symbol]` can be:
      - int: single cluster index (e.g. `143`)
      - list[int]: merge multiple adjacent cluster indices into one glyph (e.g. `[1, 2]`)
      - dict: `{"index": 273, "strokes": [2]}` to extract specific vector stroke indices
    """
    for sym, specs in mapping.items():
        if replace or sym not in bank:
            bank[sym] = []
        for spec in specs:
            if isinstance(spec, int):
                bank[sym].append(_cluster_to_variant(clusters[spec]))
            elif isinstance(spec, list):
                selected = [clusters[i] for i in spec]
                if selected[0].get("kind") == "raster" or "png_b64" in selected[0]:
                    bank[sym].append(_merge_raster_clusters(selected))
                else:
                    strokes = []
                    for c in selected:
                        strokes.extend(c["strokes"])
                    bank[sym].append(normalize_vector_strokes(strokes))
            elif isinstance(spec, dict):
                c = clusters[int(spec["index"])]
                stroke_ids = spec.get("strokes")
                if stroke_ids is not None and "strokes" in c:
                    chosen = [c["strokes"][i] for i in stroke_ids]
                    bank[sym].append(normalize_vector_strokes(chosen))
                else:
                    bank[sym].append(_cluster_to_variant(c))
            else:
                raise ValueError(f"Unsupported mapping entry for {sym!r}: {spec!r}")
    return bank


def render_verification_sheet(
    bank: dict[str, list[dict[str, Any]]],
    out_png: str | Path,
    keys: list[str] | None = None,
    cols: int = 18,
    cell_pt: float = 30.0,
) -> int:
    """Render every glyph variant in `bank` with red `symbol:idx` labels."""
    selected_keys = keys or list(bank.keys())
    items: list[tuple[str, dict[str, Any]]] = []
    for k in selected_keys:
        for i, v in enumerate(bank.get(k, [])):
            items.append((f"{k}:{i}", v))

    rows = max(1, math.ceil(len(items) / cols))
    doc = pymupdf.open()
    page = doc.new_page(width=cols * cell_pt, height=rows * cell_pt)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(0, 0, cols * cell_pt, rows * cell_pt))
    shape.finish(fill=(1, 1, 1), color=None)

    pending_imgs: list[tuple[pymupdf.Rect, bytes]] = []
    for idx, (_, v) in enumerate(items):
        r, c = idx // cols, idx % cols
        x0, y0 = c * cell_pt, r * cell_pt
        shape.draw_rect(pymupdf.Rect(x0, y0, x0 + cell_pt, y0 + cell_pt))
        shape.finish(color=(0.88, 0.88, 0.88), fill=None, width=0.4)
        cw, ch = max(v["width"], 0.1), max(v["height"], 0.1)
        sc = min((cell_pt - 6) / cw, (cell_pt - 11) / ch, 1.6)
        dx = x0 + (cell_pt - cw * sc) / 2.0
        dy = y0 + 9.0 + (cell_pt - 11.0 - ch * sc) / 2.0

        if v.get("kind") == "raster" or "png_b64" in v:
            pending_imgs.append((pymupdf.Rect(dx, dy, dx + cw * sc, dy + ch * sc), base64.b64decode(v["png_b64"])))
        else:
            for s in v["strokes"]:
                for it in s["items"]:
                    if it[0] == "l":
                        shape.draw_line(pymupdf.Point(it[1] * sc + dx, it[2] * sc + dy), pymupdf.Point(it[3] * sc + dx, it[4] * sc + dy))
                    elif it[0] == "c":
                        shape.draw_bezier(
                            pymupdf.Point(it[1] * sc + dx, it[2] * sc + dy),
                            pymupdf.Point(it[3] * sc + dx, it[4] * sc + dy),
                            pymupdf.Point(it[5] * sc + dx, it[6] * sc + dy),
                            pymupdf.Point(it[7] * sc + dx, it[8] * sc + dy),
                        )
                    elif it[0] == "re":
                        shape.draw_rect(pymupdf.Rect(it[1] * sc + dx, it[2] * sc + dy, it[3] * sc + dx, it[4] * sc + dy))
                shape.finish(
                    fill=(0.12, 0.11, 0.11) if s.get("fill") else None,
                    color=(0.12, 0.11, 0.11) if s.get("color") else None,
                    width=((s["width"] or 0.0) * sc),
                )

    shape.commit()
    for rect, raw in pending_imgs:
        page.insert_image(rect, stream=raw)

    for idx, (label, _) in enumerate(items):
        r, c = idx // cols, idx % cols
        page.insert_text((c * cell_pt + 1.5, r * cell_pt + 7.0), label, fontsize=5.8, color=(0.85, 0.1, 0.1))

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(dpi=200).save(str(out_png))
    doc.close()
    return len(items)
