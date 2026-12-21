"""Folder scanning: find photos, read their taken date and size, compute a fingerprint.

Files are only ever opened for reading here.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, Optional

from PIL import Image

try:  # HEIC/HEIF (phone photos). Optional.
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover - depends on install
    HEIF_OK = False

# Opening a file only reads its header, so the size check at open time is turned off to keep reading
# metadata of very big panoramas. Decoding is limited instead in thumbs.open_oriented (MAX_DECODE_PIXELS),
# which every code path that decodes a user's photo goes through.
Image.MAX_IMAGE_PIXELS = None

PHOTO_EXTS = {".jpg", ".jpeg", ".jpe", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff"}
if HEIF_OK:
    PHOTO_EXTS |= {".heic", ".heif"}

SKIP_DIRS = {"$recycle.bin", "system volume information", ".thumbnails", "@eadir"}

EXIF_DATETIME_ORIGINAL = 36867
EXIF_DATETIME_DIGITIZED = 36868
EXIF_DATETIME = 306
EXIF_IFD = 0x8769
EXIF_ORIENTATION = 274
EXIF_MAKE = 271
EXIF_MODEL = 272
GPS_IFD = 0x8825


@dataclass
class PhotoInfo:
    path: str
    folder: str
    filename: str
    size: int
    mtime: float
    taken_at: str
    taken_source: str  # 'exif' or 'file'
    width: int
    height: int
    fingerprint: str
    camera: str = ""
    lat: Optional[float] = None
    lon: Optional[float] = None
    file_tags: tuple = ()


def is_photo(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in PHOTO_EXTS


def iter_photo_files(root: str | os.PathLike, skip: Iterable[str] = ()) -> Iterator[str]:
    """Yield photo paths under root, recursively, skipping hidden/system folders and the folders in skip
    (the 삭제함)."""
    skip_set = {os.path.normcase(os.path.abspath(s)) for s in skip if s}
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.normcase(os.path.abspath(dirpath)) in skip_set:
            dirnames[:] = []
            continue
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d.lower() not in SKIP_DIRS
            and os.path.normcase(os.path.abspath(os.path.join(dirpath, d))) not in skip_set
        )
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            if Path(name).suffix.lower() in PHOTO_EXTS:
                yield os.path.join(dirpath, name)


def fingerprint(path: str | os.PathLike, size: Optional[int] = None, chunk: int = 65536) -> str:
    """Cheap identity for a file: its size plus a hash of the first and last 64 KB."""
    if size is None:
        size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if size > chunk * 2:
            f.seek(-chunk, os.SEEK_END)
            h.update(f.read(chunk))
    return h.hexdigest()


def _parse_exif_date(value) -> Optional[str]:
    if not value:
        return None
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    value = str(value).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(value[:19], fmt)
        except ValueError:
            continue
        if dt.year < 1900:
            return None
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    return None


def _ratio(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            num, den = v
            return float(num) / float(den)
        except Exception:
            return float("nan")


def gps_to_decimal(gps: dict) -> tuple[Optional[float], Optional[float]]:
    """Convert an EXIF GPS IFD (tags 1-4) to signed decimal degrees."""
    try:
        lat_ref, lat, lon_ref, lon = gps.get(1), gps.get(2), gps.get(3), gps.get(4)
        if not lat or not lon:
            return None, None

        def dms(values) -> float:
            parts = [_ratio(x) for x in values]
            while len(parts) < 3:
                parts.append(0.0)
            return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0

        la, lo = dms(lat), dms(lon)
        if isinstance(lat_ref, bytes):
            lat_ref = lat_ref.decode("ascii", "ignore")
        if isinstance(lon_ref, bytes):
            lon_ref = lon_ref.decode("ascii", "ignore")
        if str(lat_ref or "N").strip().upper().startswith("S"):
            la = -la
        if str(lon_ref or "E").strip().upper().startswith("W"):
            lo = -lo
        if la != la or lo != lo or abs(la) > 90 or abs(lo) > 180 or (la == 0 and lo == 0):
            return None, None
        return round(la, 7), round(lo, 7)
    except Exception:
        return None, None


def _clean(v) -> str:
    if isinstance(v, bytes):
        v = v.decode("utf-8", "ignore")
    return str(v or "").strip().strip("\x00").strip()


def camera_name(make, model) -> str:
    make, model = _clean(make), _clean(model)
    if make and model.lower().startswith(make.lower().split()[0]):
        return model
    return " ".join(x for x in (make, model) if x)


@dataclass
class ImageMeta:
    taken_at: Optional[str] = None
    width: int = 0
    height: int = 0
    camera: str = ""
    lat: Optional[float] = None
    lon: Optional[float] = None


def read_meta(path: str | os.PathLike) -> ImageMeta:
    """Read EXIF date, size (respecting rotation), camera and GPS without decoding pixels."""
    meta = ImageMeta()
    try:
        with Image.open(path) as im:
            meta.width, meta.height = im.size
            try:
                exif = im.getexif()
            except Exception:
                exif = None
            if exif:
                try:
                    sub = exif.get_ifd(EXIF_IFD)
                except Exception:
                    sub = {}
                meta.taken_at = (
                    _parse_exif_date(sub.get(EXIF_DATETIME_ORIGINAL))
                    or _parse_exif_date(sub.get(EXIF_DATETIME_DIGITIZED))
                    or _parse_exif_date(exif.get(EXIF_DATETIME))
                )
                if exif.get(EXIF_ORIENTATION) in (5, 6, 7, 8):
                    meta.width, meta.height = meta.height, meta.width
                meta.camera = camera_name(exif.get(EXIF_MAKE), exif.get(EXIF_MODEL))
                try:
                    gps = exif.get_ifd(GPS_IFD)
                except Exception:
                    gps = {}
                if gps:
                    meta.lat, meta.lon = gps_to_decimal(gps)
    except Exception:
        pass
    return meta


def read_image_meta(path: str | os.PathLike) -> tuple[Optional[str], int, int]:
    m = read_meta(path)
    return m.taken_at, m.width, m.height


def scan_file(path: str | os.PathLike) -> PhotoInfo:
    from . import filetags  # local import keeps scanner usable on its own

    path = os.path.abspath(path)
    st = os.stat(path)
    m = read_meta(path)
    taken, source = m.taken_at, "exif"
    if not taken:
        taken = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        source = "file"
    try:
        tags = tuple(filetags.read_tags(path))
    except Exception:
        tags = ()
    return PhotoInfo(
        path=path,
        folder=os.path.dirname(path),
        filename=os.path.basename(path),
        size=st.st_size,
        mtime=st.st_mtime,
        taken_at=taken,
        taken_source=source,
        width=m.width,
        height=m.height,
        fingerprint=fingerprint(path, st.st_size),
        camera=m.camera,
        lat=m.lat,
        lon=m.lon,
        file_tags=tags,
    )
