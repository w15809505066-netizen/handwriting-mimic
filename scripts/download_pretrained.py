#!/usr/bin/env python3
"""Download official pretrained FontDiffuser checkpoints into vendor/fontdiffuser/ckpt/."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "vendor" / "fontdiffuser" / "ckpt"

BASE_URL = "https://huggingface.co/spaces/yeungchenwa/FontDiffuser-Gradio/resolve/main/ckpt"
FILES = [
    "content_encoder.pth",
    "style_encoder.pth",
    "unet.pth",
]


def download_file(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            mb_done = downloaded / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            print(f"\r  {dest.name}: {pct:5.1f}% ({mb_done:.1f}/{mb_tot:.1f} MB)", end="", flush=True)
        else:
            print(f"\r  {dest.name}: {downloaded / (1024 * 1024):.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, str(tmp), reporthook=_progress)
    print()
    tmp.replace(dest)


def main() -> None:
    p = argparse.ArgumentParser(description="Download pretrained FontDiffuser checkpoints")
    p.add_argument("--force", action="store_true", help="Re-download existing checkpoint files")
    p.add_argument("--base-url", default=BASE_URL, help="Base Hugging Face URL for ckpt/")
    args = p.parse_args()

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = CKPT_DIR / name
        if dest.exists() and not args.force:
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[skip] {dest} already exists ({size_mb:.1f} MB)")
            continue
        url = f"{args.base_url.rstrip('/')}/{name}"
        print(f"[download] {url} -> {dest}")
        try:
            download_file(url, dest)
        except Exception as exc:
            print(f"\nFailed to download {url}: {exc}", file=sys.stderr)
            sys.exit(1)

    print("All pretrained FontDiffuser checkpoints are ready in:", CKPT_DIR)


if __name__ == "__main__":
    main()
