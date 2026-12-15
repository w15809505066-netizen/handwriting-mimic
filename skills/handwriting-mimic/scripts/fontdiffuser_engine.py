"""Local FontDiffuser inference engine (Apple MPS / CPU) with disk glyph cache."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy import ndimage


PLUGIN_ROOT = Path(__file__).resolve().parents[3]
VENDOR_DIR = PLUGIN_ROOT / "vendor" / "fontdiffuser"
CKPT_DIR = VENDOR_DIR / "ckpt"
TTF_DIR = VENDOR_DIR / "ttf"

MACOS_FALLBACK_FONTS = [
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _ensure_vendor_on_path() -> None:
    v = str(VENDOR_DIR)
    if v not in sys.path:
        sys.path.insert(0, v)


def _font_has_char(font_path: str, ch: str) -> bool:
    from fontTools.ttLib import TTFont

    kwargs: dict[str, Any] = {}
    if font_path.lower().endswith(".ttc"):
        kwargs["fontNumber"] = 0
    tt = TTFont(font_path, **kwargs)
    cmap = tt["cmap"]
    code = ord(ch)
    has = any(code in table.cmap for table in cmap.tables)
    tt.close()
    return has


class FontDiffuserEngine:
    """Lazy-loading FontDiffuser DPM-Solver++ synthesis engine with disk caching."""

    def __init__(self, device: str | None = None, ckpt_dir: Path | None = None) -> None:
        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else None
        self._pipe = None
        self._model = None
        self._font_support_cache: dict[tuple[str, str], bool] = {}
        self._pil_fonts: dict[str, ImageFont.FreeTypeFont] = {}
        self._font_paths = self._discover_fonts()

        self._img_transform = transforms.Compose([
            transforms.Resize((96, 96), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def _effective_unet_dir(self) -> Path:
        if self.ckpt_dir is not None and (self.ckpt_dir / "unet.pth").exists():
            return self.ckpt_dir
        return CKPT_DIR

    def _ckpt_signature(self) -> str:
        u_path = self._effective_unet_dir() / "unet.pth"
        if u_path.exists():
            st = u_path.stat()
            return hashlib.sha1(f"{u_path}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")).hexdigest()[:10]
        return "base"

    def _discover_fonts(self) -> list[str]:
        candidates = [
            str(TTF_DIR / "KaiXinSongA.ttf"),
            str(TTF_DIR / "KaiXinSongB.ttf"),
            *MACOS_FALLBACK_FONTS,
        ]
        return [p for p in candidates if Path(p).exists()]

    def _pick_font_for_char(self, ch: str) -> str | None:
        # For ASCII letters & digits, KaiXinSongA renders crisp glyphs too; fallback cleanly if missing
        for fp in self._font_paths:
            key = (fp, ch)
            if key not in self._font_support_cache:
                try:
                    self._font_support_cache[key] = _font_has_char(fp, ch)
                except Exception:
                    self._font_support_cache[key] = False
            if self._font_support_cache[key]:
                return fp
        return self._font_paths[0] if self._font_paths else None

    def _get_pil_font(self, font_path: str, size: int = 160) -> ImageFont.FreeTypeFont:
        if font_path not in self._pil_fonts:
            self._pil_fonts[font_path] = ImageFont.truetype(font_path, size=size)
        return self._pil_fonts[font_path]

    def render_content_image(self, ch: str, size: int = 96, fill_ratio: float = 0.72) -> Image.Image:
        """Render a crisp centered 96x96 black-on-white reference glyph via PIL."""
        font_path = self._pick_font_for_char(ch)
        if font_path is None:
            return Image.new("RGB", (size, size), (255, 255, 255))

        font = self._get_pil_font(font_path, size=160)
        tmp = Image.new("L", (256, 256), 255)
        draw = ImageDraw.Draw(tmp)
        draw.text((128, 128), ch, fill=0, font=font, anchor="mm")

        inv = ImageOps.invert(tmp)
        bbox = inv.getbbox()
        if bbox is None:
            return Image.new("RGB", (size, size), (255, 255, 255))

        crop = tmp.crop(bbox)
        cw, ch_px = crop.size
        inner = size * fill_ratio
        scale = min(inner / max(cw, 1), inner / max(ch_px, 1))
        nw = max(1, round(cw * scale))
        nh = max(1, round(ch_px * scale))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

        canvas = Image.new("L", (size, size), 255)
        ox = (size - nw) // 2
        oy = (size - nh) // 2
        canvas.paste(resized, (ox, oy))
        return canvas.convert("RGB")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        warnings.filterwarnings("ignore", category=FutureWarning)
        _ensure_vendor_on_path()
        from src import (
            FontDiffuserDPMPipeline,
            FontDiffuserModelDPM,
            build_content_encoder,
            build_ddpm_scheduler,
            build_style_encoder,
            build_unet,
        )

        args = argparse.Namespace(
            resolution=96,
            unet_channels=(64, 128, 256, 512),
            style_image_size=(96, 96),
            content_image_size=(96, 96),
            content_encoder_downsample_size=3,
            channel_attn=True,
            content_start_channel=64,
            style_start_channel=64,
            beta_scheduler="scaled_linear",
        )
        u_dir = self._effective_unet_dir()
        se_dir = u_dir if (u_dir / "style_encoder.pth").exists() else CKPT_DIR
        unet = build_unet(args)
        unet.load_state_dict(torch.load(str(u_dir / "unet.pth"), map_location="cpu"))
        style_encoder = build_style_encoder(args)
        style_encoder.load_state_dict(torch.load(str(se_dir / "style_encoder.pth"), map_location="cpu"))
        content_encoder = build_content_encoder(args)
        content_encoder.load_state_dict(torch.load(str(CKPT_DIR / "content_encoder.pth"), map_location="cpu"))

        model = FontDiffuserModelDPM(
            unet=unet,
            style_encoder=style_encoder,
            content_encoder=content_encoder,
        )
        model.to(self.device).eval()
        self._model = model
        self._ddpm_scheduler = build_ddpm_scheduler(args)

    @staticmethod
    def postprocess_glyph(img_96: Image.Image) -> dict[str, Any]:
        """Convert 96x96 FontDiffuser RGB output to a clean transparent RGBA raster variant."""
        up = img_96.convert("RGB").resize((192, 192), Image.Resampling.LANCZOS)
        arr = np.asarray(up, dtype=np.float32)
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        # Strict white-background cutoff (>224 -> fully transparent) so grid/cream paper shows through
        darkness = np.clip((232.0 - lum) / 145.0, 0.0, 1.0) ** 1.15
        alpha = np.where(lum > 224.0, 0.0, np.round(darkness * 255.0)).astype(np.uint8)

        # Despeckle tiny isolated diffusion artifacts (< 8 px at 192x192)
        labeled, num_comp = ndimage.label(alpha > 20, structure=np.ones((3, 3), dtype=int))
        if num_comp > 1:
            sizes = np.bincount(labeled.ravel())
            keep_mask = sizes >= 8
            keep_mask[0] = False
            alpha = np.where(keep_mask[labeled], alpha, 0).astype(np.uint8)

        ys, xs = np.where(alpha > 15)
        if len(xs) == 0 or len(ys) == 0:
            # Blank fallback 2x2 transparent PNG
            rgba = np.zeros((4, 4, 4), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
            return {
                "kind": "raster",
                "width": 6.0,
                "height": 10.0,
                "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            }

        pad = 2
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(192, int(xs.max()) + pad + 1)
        y1 = min(192, int(ys.max()) + pad + 1)

        crop_a = alpha[y0:y1, x0:x1]
        ph, pw = crop_a.shape
        rgba = np.zeros((ph, pw, 4), dtype=np.uint8)
        rgba[:, :, 0] = 30
        rgba[:, :, 1] = 27
        rgba[:, :, 2] = 27
        rgba[:, :, 3] = crop_a

        buf = io.BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        px_to_pt = 16.0 / 192.0
        return {
            "kind": "raster",
            "width": round(pw * px_to_pt, 3),
            "height": round(ph * px_to_pt, 3),
            "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    def _cache_key_path(
        self,
        cache_dir: Path,
        ch: str,
        variant_idx: int,
        style_hash: str,
        steps: int,
        guidance_scale: float,
    ) -> Path:
        ckpt_sig = self._ckpt_signature()
        sig = hashlib.sha1(
            f"{ch}|v{variant_idx}|{style_hash}|{ckpt_sig}|s{steps}|g{guidance_scale:.2f}".encode("utf-8")
        ).hexdigest()[:16]
        return cache_dir / f"U{ord(ch):04X}_v{variant_idx}_{sig}.json"

    def synthesize_chars(
        self,
        chars: list[str] | set[str],
        style_ref_paths: list[Path],
        cache_dir: Path,
        variants: int = 2,
        steps: int = 20,
        guidance_scale: float = 7.5,
        batch_size: int = 4,
        base_seed: int = 42,
    ) -> dict[str, list[dict[str, Any]]]:
        """Generate multi-variant handwritten glyphs via FontDiffuser (with disk cache)."""
        if not style_ref_paths:
            raise ValueError("No style reference images provided for FontDiffuser synthesis.")

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        style_meta = []
        for p in sorted(style_ref_paths):
            st = p.stat()
            style_meta.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
        style_hash = hashlib.sha1("|".join(style_meta).encode("utf-8")).hexdigest()[:8]

        unique_chars = sorted(set(chars))
        result: dict[str, list[dict[str, Any]]] = {ch: [{} for _ in range(variants)] for ch in unique_chars}
        pending: list[tuple[str, int, Path]] = []

        for ch in unique_chars:
            for v_idx in range(variants):
                c_path = self._cache_key_path(cache_dir, ch, v_idx, style_hash, steps, guidance_scale)
                if c_path.exists():
                    result[ch][v_idx] = json.loads(c_path.read_text(encoding="utf-8"))
                else:
                    pending.append((ch, v_idx, c_path))

        if not pending:
            return result

        self._ensure_loaded()
        _ensure_vendor_on_path()
        from src import FontDiffuserDPMPipeline

        pipe = FontDiffuserDPMPipeline(
            model=self._model,
            ddpm_train_scheduler=self._ddpm_scheduler,
            model_type="noise",
            guidance_type="classifier-free",
            guidance_scale=guidance_scale,
        )

        # Preload style tensors once
        style_tensors = [
            self._img_transform(Image.open(p).convert("RGB"))
            for p in style_ref_paths
        ]

        n_refs = len(style_tensors)
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            c_tensors = []
            s_tensors = []
            for ch, v_idx, _ in chunk:
                c_pil = self.render_content_image(ch, size=96, fill_ratio=0.72)
                c_tensors.append(self._img_transform(c_pil))
                ref_idx = (ord(ch) * 31 + v_idx * 7) % n_refs
                s_tensors.append(style_tensors[ref_idx])

            c_batch = torch.stack(c_tensors, dim=0).to(self.device)
            s_batch = torch.stack(s_tensors, dim=0).to(self.device)

            gen = torch.Generator(device="cpu").manual_seed(base_seed + start * 13)
            with torch.no_grad():
                out_pils = pipe.generate(
                    content_images=c_batch,
                    style_images=s_batch,
                    batch_size=len(chunk),
                    order=2,
                    num_inference_step=steps,
                    content_encoder_downsample_size=3,
                    dm_size=(96, 96),
                    algorithm_type="dpmsolver++",
                    skip_type="time_uniform",
                    method="multistep",
                    generator=gen,
                )

            for (ch, v_idx, c_path), pil_96 in zip(chunk, out_pils):
                variant_dict = self.postprocess_glyph(pil_96)
                c_path.write_text(json.dumps(variant_dict, ensure_ascii=False), encoding="utf-8")
                result[ch][v_idx] = variant_dict

            if self.device == "mps":
                torch.mps.empty_cache()
            print(f"  [FontDiffuser] synthesized {min(start + len(chunk), len(pending))}/{len(pending)} glyphs ...", flush=True)

        return result
