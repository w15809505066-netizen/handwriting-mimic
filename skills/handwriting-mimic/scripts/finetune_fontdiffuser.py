"""Personal FontDiffuser fine-tuning on Apple M5 MPS (with CPU fallback for DeformConv backward).

Trains `unet` and `style_encoder` (keeping `content_encoder` frozen) on paired
user-handwriting Hanzi vs standard KaiXinSong content skeletons, holds out 5
real Hanzi for unseen validation, saves `profiles/<profile>/finetuned_ckpt/`,
and renders `profiles/<profile>/finetune_eval.png`.
"""

from __future__ import annotations

import os

# Must be set before importing torch so torchvision::_deform_conv2d_backward falls back cleanly on MPS
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageDraw

from extract_strokes import draw_cluster_on_page
from fontdiffuser_engine import CKPT_DIR, FontDiffuserEngine, _ensure_vendor_on_path
from glyph_store import PROFILES_DIR, load_profile


def _render_variant_96(
    variant: dict[str, Any],
    size: int = 96,
    fill_ratio: float = 0.72,
) -> Image.Image:
    """Render a vector or raster glyph variant centered onto a pure white 96x96 RGB canvas."""
    cw = max(float(variant["width"]), 0.1)
    ch = max(float(variant["height"]), 0.1)
    inner = size * fill_ratio

    if variant.get("kind") == "raster" or "png_b64" in variant:
        import base64, io
        im = Image.open(io.BytesIO(base64.b64decode(variant["png_b64"]))).convert("RGBA")
        arr = np.asarray(im, dtype=np.float32)
        alpha = arr[:, :, 3] / 255.0
        gray = np.clip((255.0 * (1.0 - alpha) - 40.0) * 1.35, 0.0, 255.0).astype(np.uint8)
        pil_g = Image.fromarray(gray, mode="L")
        scale = min(inner / max(im.width, 1), inner / max(im.height, 1))
        nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
        canvas = Image.new("L", (size, size), 255)
        canvas.paste(pil_g.resize((nw, nh), Image.Resampling.LANCZOS), ((size - nw) // 2, (size - nh) // 2))
        return canvas.convert("RGB")

    # Vector variant -> crisp PyMuPDF render on pure white
    cluster_proxy = {
        "kind": "vector",
        "bbox": [0.0, 0.0, cw, ch],
        "width": cw,
        "height": ch,
        "strokes": variant["strokes"],
    }
    doc = pymupdf.open()
    page = doc.new_page(width=size, height=size)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(0, 0, size, size))
    shape.finish(fill=(1, 1, 1), color=None)
    scale = min(inner / cw, inner / ch)
    dx = (size - cw * scale) * 0.5
    dy = (size - ch * scale) * 0.5
    draw_cluster_on_page(page, shape, cluster_proxy, dx=dx, dy=dy, scale=scale)
    shape.commit()
    pix = page.get_pixmap(dpi=144)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L")
    doc.close()
    # Slightly darken thin tablet pen lines so they stay crisp at 96x96
    arr = np.asarray(img, dtype=np.float32)
    arr = np.clip((arr - 35.0) * 1.18, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L").resize((size, size), Image.Resampling.LANCZOS).convert("RGB")


def _augment_pair(
    content_pil: Image.Image,
    target_pil: Image.Image,
    rng: random.Random,
) -> tuple[Image.Image, Image.Image]:
    """Apply consistent tiny translation/scale jitter to (content, target)."""
    dx = rng.randint(-2, 2)
    dy = rng.randint(-2, 2)
    sc = rng.uniform(0.95, 1.05)

    def _xform(im: Image.Image) -> Image.Image:
        sz = im.size[0]
        nw = max(16, round(sz * sc))
        resized = im.resize((nw, nw), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (sz, sz), (255, 255, 255))
        ox = (sz - nw) // 2 + dx
        oy = (sz - nw) // 2 + dy
        canvas.paste(resized, (ox, oy))
        return canvas

    return _xform(content_pil), _xform(target_pil)


def _is_hanzi(ch: str) -> bool:
    return len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF


def _build_eval_grid(
    eval_chars: list[str],
    real_targets: dict[str, Image.Image],
    style_ref_pil: Image.Image,
    engine: FontDiffuserEngine,
    finetuned_ckpt_dir: Path,
    out_png: Path,
) -> None:
    """Compare Content vs Zero-Shot Pretrained vs Fine-Tuned Personal vs Real User Truth."""
    from src import FontDiffuserDPMPipeline, FontDiffuserModelDPM, build_content_encoder, build_ddpm_scheduler, build_style_encoder, build_unet

    args = argparse.Namespace(
        resolution=96, unet_channels=(64, 128, 256, 512),
        style_image_size=(96, 96), content_image_size=(96, 96),
        content_encoder_downsample_size=3, channel_attn=True,
        content_start_channel=64, style_start_channel=64, beta_scheduler="scaled_linear",
    )
    tfm = transforms.Compose([
        transforms.Resize((96, 96), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    c_pils = [engine.render_content_image(ch, size=96, fill_ratio=0.72) for ch in eval_chars]
    c_batch = torch.stack([tfm(p) for p in c_pils], dim=0).to(engine.device)
    s_batch = torch.stack([tfm(style_ref_pil) for _ in eval_chars], dim=0).to(engine.device)
    sched = build_ddpm_scheduler(args)

    def _run_ckpt(ckpt_override: Path | None) -> list[Image.Image]:
        u_dir = ckpt_override if ckpt_override else CKPT_DIR
        unet = build_unet(args)
        unet.load_state_dict(torch.load(str(u_dir / "unet.pth"), map_location="cpu"))
        se = build_style_encoder(args)
        se.load_state_dict(torch.load(str(u_dir / "style_encoder.pth"), map_location="cpu"))
        ce = build_content_encoder(args)
        ce.load_state_dict(torch.load(str(CKPT_DIR / "content_encoder.pth"), map_location="cpu"))
        mdl = FontDiffuserModelDPM(unet=unet, style_encoder=se, content_encoder=ce).to(engine.device).eval()
        pipe = FontDiffuserDPMPipeline(model=mdl, ddpm_train_scheduler=sched, guidance_scale=7.5)
        outs: list[Image.Image] = []
        for start in range(0, len(eval_chars), 4):
            cb = c_batch[start : start + 4]
            sb = s_batch[start : start + 4]
            gen = torch.Generator(device="cpu").manual_seed(1234 + start)
            with torch.no_grad():
                outs.extend(
                    pipe.generate(
                        content_images=cb, style_images=sb, batch_size=len(cb),
                        order=2, num_inference_step=20, content_encoder_downsample_size=3,
                        dm_size=(96, 96), algorithm_type="dpmsolver++", skip_type="time_uniform",
                        method="multistep", generator=gen,
                    )
                )
        del mdl, pipe
        if engine.device == "mps":
            torch.mps.empty_cache()
        return outs

    print("Generating zero-shot vs fine-tuned evaluation comparison ...", flush=True)
    zero_outs = _run_ckpt(None)
    ft_outs = _run_ckpt(finetuned_ckpt_dir)

    cell = 96
    label_w = 108
    rows = 4
    w = label_w + len(eval_chars) * cell
    h = rows * cell
    grid = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(grid)
    row_names = ["1. Content", "2. Zero-Shot", "3. Fine-Tuned", "4. Real User"]
    for r, rname in enumerate(row_names):
        draw.text((8, r * cell + 40), rname, fill=(30, 30, 30))

    for i, ch in enumerate(eval_chars):
        x0 = label_w + i * cell
        grid.paste(c_pils[i], (x0, 0))
        grid.paste(zero_outs[i], (x0, cell))
        grid.paste(ft_outs[i], (x0, 2 * cell))
        if ch in real_targets:
            grid.paste(real_targets[ch], (x0, 3 * cell))
        else:
            blank = Image.new("RGB", (cell, cell), (245, 245, 245))
            ImageDraw.Draw(blank).text((24, 42), "(unseen)", fill=(130, 130, 130))
            grid.paste(blank, (x0, 3 * cell))

    grid.save(out_png)
    print(f"Saved fine-tuning evaluation grid -> {out_png}", flush=True)


def run_finetune(
    profile: str = "default",
    steps: int = 150,
    batch_size: int = 4,
    lr: float = 3e-5,
    seed: int = 42,
    eval_only: bool = False,
    resume: bool = False,
) -> Path:
    warnings.filterwarnings("ignore", category=FutureWarning)
    _ensure_vendor_on_path()
    from src import FontDiffuserModel, build_content_encoder, build_ddpm_scheduler, build_style_encoder, build_unet

    bank = load_profile(profile)
    hanzi_keys = sorted(k for k in bank.keys() if _is_hanzi(k) and bank[k])
    if len(hanzi_keys) < 15:
        raise ValueError(f"Profile '{profile}' only has {len(hanzi_keys)} Hanzi; need >= 15 for fine-tuning.")

    # Hold out diverse real characters as unseen validation set
    val_count = 8 if len(hanzi_keys) >= 120 else 5
    val_indices = sorted({int(i * (len(hanzi_keys) - 1) / val_count) for i in range(1, val_count + 1)})[:val_count]
    val_chars = [hanzi_keys[i] for i in val_indices]
    train_chars = [ch for ch in hanzi_keys if ch not in set(val_chars)]

    engine = FontDiffuserEngine()
    device = engine.device

    print(f"Preparing dataset for '{profile}': {len(train_chars)} train Hanzi, {len(val_chars)} held-out val Hanzi ({''.join(val_chars)})", flush=True)
    train_by_char: dict[str, list[tuple[Image.Image, Image.Image]]] = {}
    train_variant_total = 0
    style_pool: list[Image.Image] = []
    for ch in train_chars:
        c_img = engine.render_content_image(ch, size=96, fill_ratio=0.72)
        pairs_ch: list[tuple[Image.Image, Image.Image]] = []
        for v in bank[ch]:
            t_img = _render_variant_96(v, size=96, fill_ratio=0.72)
            pairs_ch.append((c_img, t_img))
            style_pool.append(t_img)
            train_variant_total += 1
        train_by_char[ch] = pairs_ch

    real_val_targets = {ch: _render_variant_96(bank[ch][0], size=96, fill_ratio=0.72) for ch in val_chars}

    out_ckpt_dir = PROFILES_DIR / profile / "finetuned_ckpt"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    resumed_from_ft = bool(
        resume and (out_ckpt_dir / "unet.pth").exists() and (out_ckpt_dir / "style_encoder.pth").exists()
    )

    if not eval_only:
        args = argparse.Namespace(
            resolution=96, unet_channels=(64, 128, 256, 512),
            style_image_size=(96, 96), content_image_size=(96, 96),
            content_encoder_downsample_size=3, channel_attn=True,
            content_start_channel=64, style_start_channel=64, beta_scheduler="scaled_linear",
        )
        src_u_dir = out_ckpt_dir if resumed_from_ft else CKPT_DIR
        print(f"Initializing UNet & style_encoder from: {src_u_dir} (resume={resumed_from_ft})", flush=True)
        unet = build_unet(args)
        unet.load_state_dict(torch.load(str(src_u_dir / "unet.pth"), map_location="cpu"))
        style_encoder = build_style_encoder(args)
        style_encoder.load_state_dict(torch.load(str(src_u_dir / "style_encoder.pth"), map_location="cpu"))
        content_encoder = build_content_encoder(args)
        content_encoder.load_state_dict(torch.load(str(CKPT_DIR / "content_encoder.pth"), map_location="cpu"))

        # Freeze content encoder so 20k+ Chinese glyph structure priors remain intact
        for p in content_encoder.parameters():
            p.requires_grad = False
        content_encoder.eval()

        model = FontDiffuserModel(unet=unet, style_encoder=style_encoder, content_encoder=content_encoder).to(device)
        noise_scheduler = build_ddpm_scheduler(args)

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
        warmup = min(15, max(1, steps // 10))

        def lr_lambda(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = (step_idx - warmup) / max(1, steps - warmup)
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * prog)))

        lr_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        tfm = transforms.Compose([
            transforms.Resize((96, 96), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        rng = random.Random(seed)
        torch.manual_seed(seed)
        t0 = time.time()
        ema_loss = None

        print(
            f"Fine-tuning on {device}: {len(train_chars)} unique Hanzi ({train_variant_total} variants), "
            f"steps={steps}, batch_size={batch_size}, lr={lr}",
            flush=True,
        )
        for step in range(1, steps + 1):
            model.train()
            model.content_encoder.eval()

            c_list, s_list, t_list = [], [], []
            for _ in range(batch_size):
                ch = rng.choice(train_chars)
                c_pil, t_pil = rng.choice(train_by_char[ch])
                c_aug, t_aug = _augment_pair(c_pil, t_pil, rng)
                # Pair with another random real user character as style reference
                s_ch = rng.choice(train_chars)
                if s_ch == ch and len(train_chars) > 1:
                    s_ch = rng.choice(train_chars)
                _, s_pil = rng.choice(train_by_char[s_ch])
                c_list.append(tfm(c_aug))
                t_list.append(tfm(t_aug))
                s_list.append(tfm(s_pil))

            content_images = torch.stack(c_list, dim=0).to(device)
            style_images = torch.stack(s_list, dim=0).to(device)
            target_images = torch.stack(t_list, dim=0).to(device)

            # Classifier-free dropout (10%)
            drop_mask = torch.bernoulli(torch.full((batch_size,), 0.1))
            for i in range(batch_size):
                if drop_mask[i] > 0.5:
                    content_images[i] = 1.0
                    style_images[i] = 1.0

            noise = torch.randn_like(target_images)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch_size,), device=device).long()
            noisy_target = noise_scheduler.add_noise(target_images, noise, timesteps)

            noise_pred, offset_out_sum = model(
                x_t=noisy_target,
                timesteps=timesteps,
                style_images=style_images,
                content_images=content_images,
                content_encoder_downsample_size=3,
            )
            diff_loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
            loss = diff_loss + 0.5 * (offset_out_sum / 2.0)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}: {loss.item()}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            lr_sched.step()

            l_val = float(loss.detach().item())
            ema_loss = l_val if ema_loss is None else 0.9 * ema_loss + 0.1 * l_val

            if step % 15 == 0 or step == 1 or step == steps:
                elapsed = time.time() - t0
                print(
                    f"  [step {step:3d}/{steps}] loss={l_val:.4f} ema={ema_loss:.4f} "
                    f"lr={lr_sched.get_last_lr()[0]:.2e} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                if device == "mps":
                    torch.mps.empty_cache()

        torch.save(model.unet.state_dict(), str(out_ckpt_dir / "unet.pth"))
        torch.save(model.style_encoder.state_dict(), str(out_ckpt_dir / "style_encoder.pth"))
        meta = {
            "profile": profile,
            "resumed": resumed_from_ft,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "total_hanzi_count": len(hanzi_keys),
            "train_hanzi_count": len(train_chars),
            "train_variants_count": train_variant_total,
            "val_chars": val_chars,
            "final_ema_loss": round(float(ema_loss or 0.0), 5),
        }
        (out_ckpt_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved personal fine-tuned checkpoint -> {out_ckpt_dir}", flush=True)

        del model, optimizer
        if device == "mps":
            torch.mps.empty_cache()

    # Build visual evaluation sheet (held-out val chars + 6 guaranteed-unseen chars)
    unseen_pool = ["今", "恒", "源", "解", "答", "风", "晨", "静", "笔", "电", "算", "路", "光", "写"]
    fresh_unseen = [c for c in unseen_pool if c not in set(hanzi_keys)][:6]
    eval_chars = val_chars + fresh_unseen
    eval_png = PROFILES_DIR / profile / "finetune_eval.png"
    ref0_path = PROFILES_DIR / profile / "style_refs" / "style_00.png"
    style_ref_pil = Image.open(ref0_path).convert("RGB") if ref0_path.exists() else style_pool[0]
    _build_eval_grid(
        eval_chars=eval_chars,
        real_targets=real_val_targets,
        style_ref_pil=style_ref_pil,
        engine=engine,
        finetuned_ckpt_dir=out_ckpt_dir,
        out_png=eval_png,
    )
    return out_ckpt_dir


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fine-tune personal FontDiffuser weights")
    p.add_argument("--profile", default="default")
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run_finetune(a.profile, a.steps, a.batch_size, a.lr, a.seed, a.eval_only, a.resume)
