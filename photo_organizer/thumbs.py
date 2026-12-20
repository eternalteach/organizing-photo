"""Thumbnails and previews (read-only on the original)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

from . import scanner  # noqa: F401  (registers HEIC opener if available)

THUMB_SIZE = 320


def cache_key(path: str, size: int, mtime: float) -> str:
    return hashlib.sha1(f"{path}|{size}|{int(mtime)}".encode("utf-8")).hexdigest()


def thumb_path(cache_dir: Path, path: str, size: int, mtime: float) -> Path:
    key = cache_key(path, size, mtime)
    return Path(cache_dir) / key[:2] / f"{key}.jpg"


# Refuse to decode more pixels than this (after JPEG's reduced-size decoding). A specially made PNG or
# TIFF can claim a huge size and use up all memory when decoded; real photos are far below this.
MAX_DECODE_PIXELS = 200_000_000


class TooLargeImage(Exception):
    pass


def open_oriented(path: str, max_side: Optional[int] = None) -> Image.Image:
    """Open an image rotated upright, decoded at reduced size when possible.

    The file is fully read and closed before returning, so Windows never sees it as "in use".
    """
    with Image.open(path) as src:
        if max_side and src.format == "JPEG":
            src.draft("RGB", (max_side, max_side))
        w, h = src.size
        if w * h > MAX_DECODE_PIXELS:
            raise TooLargeImage(f"{w}x{h}")
        src.load()
        im = ImageOps.exif_transpose(src)
        if im is src:
            im = src.copy()
    if im.mode not in ("RGB", "L"):
        if im.mode in ("RGBA", "LA", "P", "PA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
    if max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def make_thumb(cache_dir: Path, path: str, size: int, mtime: float) -> Optional[Path]:
    """Return the cached thumbnail file, creating it if needed. None if the image can't be read."""
    out = thumb_path(cache_dir, path, size, mtime)
    if out.exists():
        return out
    try:
        im = open_oriented(path, THUMB_SIZE)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        im.convert("RGB").save(tmp, "JPEG", quality=85)
        os.replace(tmp, out)
        return out
    except Exception:
        return None


def load_preview(path: str, max_side: int) -> Optional[Image.Image]:
    try:
        return open_oriented(path, max_side)
    except Exception:
        return None


def face_crop(path: str, box: tuple[float, float, float, float], side: int = 96) -> Optional[Image.Image]:
    """Crop a face given as 0..1 ratios of the upright image, with some margin."""
    try:
        im = open_oriented(path, 1600)
        W, H = im.size
        x, y, w, h = box
        cx, cy = (x + w / 2) * W, (y + h / 2) * H
        half = max(w * W, h * H) * 0.75
        crop = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
        crop = crop.resize((side, side), Image.LANCZOS)
        return crop
    except Exception:
        return None
