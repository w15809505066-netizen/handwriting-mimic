#!/usr/bin/env python3
"""Command-line interface for the Handwriting Mimic plugin."""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import sys
from pathlib import Path

# Ensure sibling scripts resolve regardless of cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from extract_strokes import extract_from_inputs, render_contact_sheet
from fontdiffuser_engine import FontDiffuserEngine
from glyph_store import (
    PROFILES_DIR,
    list_profiles,
    load_profile,
    merge_mappings,
    save_profile,
    render_verification_sheet,
)
from paper_templates import (
    BACKGROUND_STYLES,
    PAGE_SIZES,
    PAPER_TONES,
    PRESETS,
    resolve_paper_spec,
)
from parser import parse_document
from renderer import HandwritingRenderer, collect_tokens_from_blocks
from stroke_synth import SYNTH_SUPPORTED, synthesize_symbols
from style_extractor import extract_style_refs


def cmd_list_presets(_args: argparse.Namespace) -> None:
    print("=== Presets ===")
    for name, info in PRESETS.items():
        print(f"  {name:18s} -> {info['size']:9s} | {info['bg']:12s} | {info['tone']:10s} | {info['label']}")
    print("\n=== Custom Options ===")
    print("  Page sizes       :", ", ".join(f"{k} ({w:.0f}x{h:.0f}pt)" for k, (w, h) in PAGE_SIZES.items()))
    print("  Background styles:", ", ".join(BACKGROUND_STYLES))
    print("  Paper tones      :", ", ".join(PAPER_TONES.keys()))


def cmd_list_profiles(_args: argparse.Namespace) -> None:
    if not PROFILES_DIR.exists():
        print(f"No handwriting profiles found in {PROFILES_DIR}")
        return
    print(f"Profiles in {PROFILES_DIR}:")
    for d in sorted(PROFILES_DIR.iterdir()):
        if not d.is_dir():
            continue
        bank_p = d / "glyph_bank.json"
        style_dir = d / "style_refs"
        cache_dir = d / "diffuse_cache"
        n_refs = len(list(style_dir.glob("style_*.png"))) if style_dir.exists() else 0
        n_cached = len(list(cache_dir.glob("*.json"))) if cache_dir.exists() else 0
        ft_flag = "YES" if (d / "finetuned_ckpt" / "unet.pth").exists() else "no"
        if bank_p.exists():
            data = json.loads(bank_p.read_text(encoding="utf-8"))
            bank_info = f"{len(data)} symbols ({sum(len(v) for v in data.values())} variants)"
        else:
            bank_info = "no vector bank"
        print(f"  - {d.name}: finetuned={ft_flag}, style_refs={n_refs}, diffuse_cache={n_cached}, bank=[{bank_info}]")


def cmd_extract_style(args: argparse.Namespace) -> None:
    pages_filter = None
    if args.pages:
        pages_filter = {int(x.strip()) for x in args.pages.split(",") if x.strip()}
    out_dir = PROFILES_DIR / args.profile / "style_refs"
    refs = extract_style_refs(
        [Path(p) for p in args.input],
        out_dir=out_dir,
        num_refs=args.num_refs,
        pages_filter=pages_filter,
        dpi=args.dpi,
    )
    print(f"Extracted {len(refs)} style reference(s) for profile '{args.profile}' -> {out_dir}")
    print(f"Preview strip: {out_dir.parent / 'style_refs_preview.png'}")


def cmd_extract(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages_filter = None
    if args.pages:
        pages_filter = {int(x.strip()) for x in args.pages.split(",") if x.strip()}

    inputs = [Path(p) for p in args.input]
    clusters = extract_from_inputs(inputs, pages_filter=pages_filter, dpi=args.dpi)

    clusters_path = out_dir / "clusters.json"
    clusters_path.write_text(json.dumps(clusters, ensure_ascii=False), encoding="utf-8")

    sheet_path = out_dir / "contact_sheet.png"
    render_contact_sheet(clusters, sheet_path, cols=args.cols, cell_pt=32.0, max_items=args.max_items)
    print(f"Saved {len(clusters)} candidate clusters -> {clusters_path}")
    print(f"Saved numbered contact sheet       -> {sheet_path}")


def cmd_merge_glyphs(args: argparse.Namespace) -> None:
    clusters = json.loads(Path(args.clusters).read_text(encoding="utf-8"))
    mapping = json.loads(Path(args.map).read_text(encoding="utf-8"))

    if args.replace_profile:
        bank = {}
    else:
        try:
            bank = load_profile(args.profile)
        except FileNotFoundError:
            bank = {}

    bank = merge_mappings(bank, clusters, mapping, replace=args.replace_symbols)
    saved_path = save_profile(args.profile, bank)
    print(
        f"Updated profile '{args.profile}': {len(bank)} symbols, "
        f"{sum(len(v) for v in bank.values())} total variants -> {saved_path}"
    )


def cmd_verify_profile(args: argparse.Namespace) -> None:
    bank = load_profile(args.profile)
    keys = [k.strip() for k in args.keys.split(",")] if args.keys else None
    count = render_verification_sheet(bank, args.out, keys=keys)
    print(f"Saved verification sheet ({count} glyph variants) -> {args.out}")


def cmd_finetune(args: argparse.Namespace) -> None:
    from finetune_fontdiffuser import run_finetune

    run_finetune(
        profile=args.profile,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        eval_only=args.eval_only,
        resume=args.resume,
    )


def _read_input_text(args: argparse.Namespace) -> str:
    if args.input == "-":
        return sys.stdin.read()
    return Path(args.input).read_text(encoding="utf-8")


def _is_hanzi(ch: str) -> bool:
    return len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF


def _prepare_bank_for_document(
    profile: str,
    source: str,
    mode: str,
    variants: int,
    steps: int,
    guidance_scale: float,
    seed: int,
) -> tuple[dict[str, Any], list[Any]]:
    if mode == "bank":
        bank = load_profile(profile)
        return bank, parse_document(source, bank)

    if mode == "hybrid":
        bank = load_profile(profile)
    else:
        bank = {}

    blocks = parse_document(source, bank)
    tokens = collect_tokens_from_blocks(blocks)

    missing_synth = {t for t in tokens if t not in bank and t in SYNTH_SUPPORTED}
    if missing_synth:
        bank.update(synthesize_symbols(missing_synth, variants=max(3, variants), seed=seed))

    if mode == "hybrid":
        # Route A + Route B: use expanded authentic vector bank for all known symbols/Hanzi,
        # procedural synth for missing punctuation, and personally fine-tuned FontDiffuser for unseen Hanzi
        chars_for_fd = {t for t in tokens if t not in bank and len(t) == 1 and not t.isspace()}
    else:
        # Pure diffuse mode: route all CJK Hanzi (and any non-synth single char) to FontDiffuser
        chars_for_fd = {t for t in tokens if t not in bank and len(t) == 1 and not t.isspace()}

    if chars_for_fd:
        style_dir = PROFILES_DIR / profile / "style_refs"
        style_refs = sorted(style_dir.glob("style_*.png"))
        if not style_refs:
            raise FileNotFoundError(
                f"No style references found in {style_dir}. Run `extract-style` first."
            )
        cache_dir = PROFILES_DIR / profile / "diffuse_cache"
        ft_dir = PROFILES_DIR / profile / "finetuned_ckpt"
        engine = FontDiffuserEngine(ckpt_dir=ft_dir if (ft_dir / "unet.pth").exists() else None)
        synthesized = engine.synthesize_chars(
            chars=chars_for_fd,
            style_ref_paths=style_refs,
            cache_dir=cache_dir,
            variants=variants,
            steps=steps,
            guidance_scale=guidance_scale,
            base_seed=seed,
        )
        bank.update(synthesized)

    return bank, blocks


def cmd_render(args: argparse.Namespace) -> None:
    spec = resolve_paper_spec(
        preset=args.preset,
        size=args.size,
        bg=args.bg,
        tone=args.tone,
        line_spacing=args.line_spacing,
        margin_line=True if args.margin_line else None,
        header_title=args.header_title or "",
        header_meta=args.header_meta or "",
    )
    source = _read_input_text(args)
    bank, blocks = _prepare_bank_for_document(
        profile=args.profile,
        source=source,
        mode=args.mode,
        variants=args.variants,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )

    renderer = HandwritingRenderer(bank=bank, spec=spec, seed=args.seed)
    renderer.render_document(blocks, base_scale=args.scale)
    previews = renderer.save(
        out_pdf=args.output,
        preview_dir=args.preview_dir,
        preview_prefix=Path(args.output).stem,
        dpi=args.dpi,
    )
    print(
        f"Rendered {len(renderer.pages)} page(s) [mode={args.mode}] with preset={args.preset or 'custom'} "
        f"({spec.size_name}/{spec.bg}/{spec.tone}) -> {args.output}"
    )
    for p in previews:
        print(f"  Preview: {p}")


def cmd_demo_backgrounds(args: argparse.Namespace) -> None:
    source = _read_input_text(args)
    bank, blocks = _prepare_bank_for_document(
        profile=args.profile,
        source=source,
        mode=args.mode,
        variants=args.variants,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"

    presets = (
        [p.strip() for p in args.presets.split(",") if p.strip()]
        if args.presets
        else [
            "a4-lined",
            "a4-lined-margin",
            "a4-grid",
            "a4-dot",
            "a4-blank",
            "a4-cornell",
            "a4-gaozi",
            "goodnotes-lined",
        ]
    )

    for preset_name in presets:
        spec = resolve_paper_spec(
            preset=preset_name,
            header_title=args.header_title or "电路 / 模电手写解答",
            header_meta=args.header_meta or "Handwriting Mimic",
        )
        out_pdf = out_dir / f"{args.prefix}_{preset_name}.pdf"
        renderer = HandwritingRenderer(bank=bank, spec=spec, seed=args.seed)
        renderer.render_document(blocks, base_scale=args.scale)
        previews = renderer.save(
            out_pdf=out_pdf,
            preview_dir=preview_dir,
            preview_prefix=f"{args.prefix}_{preset_name}",
            dpi=args.dpi,
        )
        print(f"[{preset_name}] {len(renderer.pages)} page(s) -> {out_pdf} (preview: {previews[0] if previews else 'none'})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Handwriting Mimic plugin CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("list-presets", help="List available paper presets, sizes, backgrounds, and tones")
    sp.set_defaults(func=cmd_list_presets)

    sp = sub.add_parser("list-profiles", help="List installed handwriting glyph bank profiles")
    sp.set_defaults(func=cmd_list_profiles)

    sp = sub.add_parser("extract-style", help="Auto-extract 96x96 style references for FontDiffuser")
    sp.add_argument("--input", nargs="+", required=True, help="Input PDF(s) or image(s)")
    sp.add_argument("--profile", default="default", help="Target profile name")
    sp.add_argument("--num-refs", type=int, default=8, help="Number of style reference characters")
    sp.add_argument("--pages", default=None, help="Comma-separated 1-indexed PDF page numbers")
    sp.add_argument("--dpi", type=int, default=200, help="Rasterization DPI for scanned PDFs")
    sp.set_defaults(func=cmd_extract_style)

    sp = sub.add_parser("extract", help="Extract glyph candidates from uploaded PDFs or images")
    sp.add_argument("--input", nargs="+", required=True, help="Input PDF(s) or image(s)")
    sp.add_argument("--out-dir", required=True, help="Directory for clusters.json and contact_sheet.png")
    sp.add_argument("--pages", default=None, help="Comma-separated 1-indexed PDF page numbers (e.g. 1,2)")
    sp.add_argument("--dpi", type=int, default=200, help="Rasterization DPI for scanned PDFs (default 200)")
    sp.add_argument("--cols", type=int, default=18, help="Columns in contact sheet")
    sp.add_argument("--max-items", type=int, default=600, help="Max cells rendered in contact sheet")
    sp.set_defaults(func=cmd_extract)

    sp = sub.add_parser("merge-glyphs", help="Merge verified cluster->symbol mappings into a profile")
    sp.add_argument("--profile", required=True, help="Target profile name")
    sp.add_argument("--clusters", required=True, help="Path to clusters.json from extract")
    sp.add_argument("--map", required=True, help="Path to JSON dict mapping symbol -> [cluster_ids]")
    sp.add_argument("--replace-profile", action="store_true", help="Start with an empty profile before merging")
    sp.add_argument("--replace-symbols", action="store_true", help="Overwrite existing variants for listed symbols")
    sp.set_defaults(func=cmd_merge_glyphs)

    sp = sub.add_parser("verify-profile", help="Render a verification contact sheet for a profile")
    sp.add_argument("--profile", required=True, help="Profile name or path to glyph_bank.json")
    sp.add_argument("--out", required=True, help="Output PNG path")
    sp.add_argument("--keys", default=None, help="Optional comma-separated symbol keys to inspect")
    sp.set_defaults(func=cmd_verify_profile)

    sp = sub.add_parser("finetune", help="Fine-tune personal FontDiffuser weights on profile's real Hanzi")
    sp.add_argument("--profile", default="default", help="Profile name containing extracted Hanzi in glyph_bank.json")
    sp.add_argument("--steps", type=int, default=150, help="Training optimization steps (default 150)")
    sp.add_argument("--batch-size", type=int, default=4, help="Batch size (default 4)")
    sp.add_argument("--lr", type=float, default=3e-5, help="Learning rate (default 3e-5)")
    sp.add_argument("--seed", type=int, default=42, help="Random seed")
    sp.add_argument("--eval-only", action="store_true", help="Only render finetune_eval.png from saved checkpoint")
    sp.add_argument("--resume", action="store_true", help="Warm-start from profile's existing finetuned_ckpt instead of base weights")
    sp.set_defaults(func=cmd_finetune)

    sp = sub.add_parser("render", help="Render Markdown+LaTeX content into a handwritten PDF")
    sp.add_argument("--profile", default="default", help="Profile name or path to glyph_bank.json")
    sp.add_argument("--mode", default="hybrid", choices=["hybrid", "diffuse", "bank"], help="Generation mode: hybrid (Route A vector bank + Route B personal fine-tuned FontDiffuser, default), diffuse (100%% AI/procedural), bank (vector bank only)")
    sp.add_argument("--variants", type=int, default=2, help="Number of AI-synthesized variants per unique character")
    sp.add_argument("--steps", type=int, default=20, help="DPM-Solver++ diffusion steps")
    sp.add_argument("--guidance-scale", type=float, default=7.5, help="Classifier-free guidance scale")
    sp.add_argument("--input", required=True, help="Markdown+LaTeX file path (or '-' for stdin)")
    sp.add_argument("--output", required=True, help="Output PDF path")
    sp.add_argument("--preset", default=None, choices=list(PRESETS.keys()), help="Named paper background preset")
    sp.add_argument("--size", default=None, choices=list(PAGE_SIZES.keys()), help="Page size override")
    sp.add_argument("--bg", default=None, choices=list(BACKGROUND_STYLES), help="Background style override")
    sp.add_argument("--tone", default=None, choices=list(PAPER_TONES.keys()), help="Paper color tone override")
    sp.add_argument("--line-spacing", type=float, default=None, help="Line spacing in pt (e.g. 25.0)")
    sp.add_argument("--margin-line", action="store_true", help="Draw red left margin line")
    sp.add_argument("--header-title", default="", help="Optional header title (cornell/exam)")
    sp.add_argument("--header-meta", default="", help="Optional header metadata (cornell/exam)")
    sp.add_argument("--scale", type=float, default=1.0, help="Handwriting font scale multiplier")
    sp.add_argument("--seed", type=int, default=42, help="Random seed for variant rotation & jitter")
    sp.add_argument("--preview-dir", default=None, help="Optional directory to save page PNG previews")
    sp.add_argument("--dpi", type=int, default=180, help="Preview PNG DPI")
    sp.set_defaults(func=cmd_render)

    sp = sub.add_parser("demo-backgrounds", help="Render the same document across multiple background presets")
    sp.add_argument("--profile", default="default", help="Profile name or path to glyph_bank.json")
    sp.add_argument("--mode", default="hybrid", choices=["hybrid", "diffuse", "bank"], help="Generation mode")
    sp.add_argument("--variants", type=int, default=2, help="Number of AI-synthesized variants per unique character")
    sp.add_argument("--steps", type=int, default=20, help="DPM-Solver++ diffusion steps")
    sp.add_argument("--guidance-scale", type=float, default=7.5, help="Classifier-free guidance scale")
    sp.add_argument("--input", required=True, help="Markdown+LaTeX file path")
    sp.add_argument("--out-dir", required=True, help="Output directory for demo PDFs and PNG previews")
    sp.add_argument("--prefix", default="handwritten", help="Filename prefix")
    sp.add_argument("--presets", default=None, help="Comma-separated preset names")
    sp.add_argument("--header-title", default="", help="Header title for cornell/exam presets")
    sp.add_argument("--header-meta", default="", help="Header metadata for cornell/exam presets")
    sp.add_argument("--scale", type=float, default=1.0, help="Handwriting font scale")
    sp.add_argument("--seed", type=int, default=42, help="Random seed")
    sp.add_argument("--dpi", type=int, default=160, help="Preview PNG DPI")
    sp.set_defaults(func=cmd_demo_backgrounds)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
