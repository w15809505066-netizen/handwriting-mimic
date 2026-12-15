---
name: handwriting-mimic
description: >-
  Imitate personal handwriting via a dual Route-A + Route-B architecture:
  elastic-perturbed multi-variant authentic vector glyphs extracted from
  uploaded PDFs/images PLUS a personally fine-tuned local FontDiffuser model
  (Apple MPS) to synthesize unseen Chinese characters, composed into multi-page
  PDFs with selectable paper backgrounds (A4/B5/A5/Letter/GoodNotes; blank,
  lined, lined-margin, grid, dot, Cornell, gaozi, exam; white, cream,
  yellow-pad). Use whenever the user asks to mimic handwriting from uploaded
  files, fine-tune a personal handwriting model, generate handwritten solutions
  or notes, or switch paper backgrounds.
---

# Handwriting Mimic Workflow (Route A Authentic Vector Bank + Route B Fine-Tuned FontDiffuser)

This skill packages a dual personal handwriting pipeline in `./scripts/cli.py`:
- **Route A (`glyph_bank.json` + elastic perturbation)**: Uses authentic multi-variant vector strokes extracted from the user's own tablet PDFs/images for digits, letters, math/circuit symbols, and common Chinese characters, applying subtle organic shear/bow/scale micro-variations so repeated glyphs stay natural.
- **Route B (`finetuned_ckpt/` + `FontDiffuserEngine`)**: Uses personal `FontDiffuser` weights (`unet.pth` + `style_encoder.pth` fine-tuned locally on Apple MPS from the user's paired Hanzi) to synthesize unseen Chinese characters matching the user's true pen weight and style.
- **Default (`--mode hybrid`)**: Route A for all known authentic glyphs/math + Route B fine-tuned FontDiffuser for any unseen Chinese characters + `stroke_synth.py` for missing punctuation.

Always execute commands using `cli.py` (use the installed Antigravity plugin path, or `./scripts/cli.py` relative to this skill directory when used standalone or in Claude Code / Cursor / Codex):
```bash
CLI="${HANDWRITING_MIMIC_CLI:-~/.gemini/config/plugins/handwriting-mimic/skills/handwriting-mimic/scripts/cli.py}"
```

## 1. Inspect Profiles, Extract Glyphs, or Fine-Tune Personal Model

List installed profiles (`finetuned=YES/no`, `style_refs`, `diffuse_cache`, `bank`):
```bash
python3 "$CLI" list-profiles
```
- When adding a new handwriting profile or expanding an existing one:
  1. Extract glyph candidates (`extract`), inspect `contact_sheet.png` via `read_file`, map verified indices into `map.json`, merge (`merge-glyphs`), and verify (`verify-profile`).
  2. Auto-extract 96x96 style references (`extract-style`).
  3. Fine-tune personal `FontDiffuser` weights on Apple M5 MPS (`content_encoder` frozen):
     ```bash
     PYTORCH_ENABLE_MPS_FALLBACK=1 python3 "$CLI" finetune --profile <profile_name> --steps 150 --lr 3e-5 --batch-size 4
     ```
     Inspect `<profile_dir>/finetune_eval.png` via `read_file` to verify zero-shot vs fine-tuned improvement on held-out and unseen Hanzi.

## 2. Generation Modes (`--mode`)

- `hybrid` (**default**): Route A authentic elastic-varied vector bank for known math/ASCII/Hanzi + Route B personally fine-tuned `FontDiffuser` for any unseen Hanzi + procedural splines for missing punctuation.
- `diffuse`: 100% generative/procedural (Route B fine-tuned `FontDiffuser` for all Hanzi + `stroke_synth.py` for digits/letters/math/punctuation; 0% original glyphs).
- `bank`: Fast pure Route A vector bank only (no PyTorch startup).

## 3. Choose Paper Size, Background Format, and Tone

Run `python3 "$CLI" list-presets`. Presets include `goodnotes-lined`, `a4-lined`, `a4-lined-margin`, `a4-grid`, `a4-dot`, `a4-blank`, `a4-cornell`, `a4-gaozi`, `a4-exam`, `b5-lined`, `b5-grid`, `a5-dot`, `letter-lined`. Custom flags (`--size`, `--bg`, `--tone`, `--line-spacing`, `--margin-line`, `--header-title`, `--header-meta`) can override any preset.

## 4. Render & Visually Verify

```bash
python3 "$CLI" render \
  --profile default \
  --mode hybrid \
  --preset a4-lined \
  --input <solution.md> \
  --output <out/solution.pdf> \
  --preview-dir <out/previews>
```

Always inspect `<out/previews>/<stem>_page_1.png` via `read_file`. When running inside Antigravity with Doc Viewer installed, link `.pdf` files with `[filename.pdf](sidecar://doc-viewer/viewer/ui.html?file=<URL_ENCODED_ABSOLUTE_PATH>)`; in standalone CLI or other agents, open or link the output PDF path directly.
