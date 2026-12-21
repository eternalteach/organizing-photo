"""Download the food and object model once, from this project's own GitHub release, and check it.

The manifest (siglip.json) is pinned by its SHA-256 in this file, and the manifest pins every model file,
so a changed or broken file is never used. Downloads resume after an interruption (.part files) and can be
stopped. Only the model files are downloaded; nothing about the user's photos is sent.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from typing import Callable, Optional

from . import paths, vision_model

RELEASE_URL = "https://github.com/eternalteach/organizing-photo/releases/download/model-siglip-i18n-v1/"
# SHA-256 of siglip.json in that release; set when the model release is made (see .github/workflows/model.yml)
MANIFEST_SHA256 = "12901f9a5b94d97a249edf21b0f049366e9735ee574c4e2a7a8c8c7bed5dcb97"
FOLDER_NAME = "siglip-so400m-i18n-v1"
CHUNK = 1 << 20


class DownloadStopped(Exception):
    pass


def folder() -> str:
    return os.path.join(paths.models_dir(), FOLDER_NAME)


def installed(path: Optional[str] = None) -> bool:
    """The model is there and its manifest is the pinned one (file sizes checked, hashes checked when made)."""
    path = path or folder()
    try:
        cfg = vision_model.load_config(path)
    except Exception:
        return False
    if MANIFEST_SHA256 and _sha256(os.path.join(path, vision_model.CONFIG)) != MANIFEST_SHA256:
        return False
    for name, info in cfg.get("files", {}).items():
        full = os.path.join(path, name)
        if not os.path.exists(full) or os.path.getsize(full) != info["size"]:
            return False
    return bool(cfg.get("files"))


def download_size() -> Optional[int]:
    """Bytes still to download, or None when the manifest can't be read yet."""
    try:
        manifest = _manifest()
    except Exception:
        return None
    total = 0
    for name, info in manifest["files"].items():
        full = os.path.join(folder(), name)
        have = os.path.getsize(full) if os.path.exists(full) else (
            os.path.getsize(full + ".part") if os.path.exists(full + ".part") else 0)
        total += max(0, info["size"] - have)
    return total


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _get(url: str, timeout: float = 60, start: int = 0):
    req = urllib.request.Request(url, headers={"User-Agent": "OrganizingPhoto"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 (fixed https address)


def _manifest() -> dict:
    if not MANIFEST_SHA256:
        raise RuntimeError("이 버전에는 아직 음식·사물 모델 정보가 들어 있지 않아요. 다음 버전을 받아 주세요.")
    with _get(RELEASE_URL + vision_model.CONFIG) as r:
        data = r.read(1 << 20)
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise RuntimeError("받은 모델 정보가 프로그램이 알고 있는 것과 달라요. 받지 않았어요.")
    return json.loads(data.decode("utf-8")) | {"_raw": data}


def download(progress: Optional[Callable[[int, int], None]] = None,
             stop: Optional[Callable[[], bool]] = None) -> str:
    """Download what is missing, check every file, and return the model folder."""
    manifest = _manifest()
    dest = folder()
    os.makedirs(dest, exist_ok=True)
    files = manifest["files"]
    total = sum(f["size"] for f in files.values())
    done = 0
    for name, info in files.items():
        if "/" in name or "\\" in name or name.startswith("."):
            raise RuntimeError(f"잘못된 파일 이름: {name}")
        final = os.path.join(dest, name)
        if os.path.exists(final) and os.path.getsize(final) == info["size"]:
            done += info["size"]
            continue
        part = final + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > info["size"]:
            os.remove(part)
            have = 0
        if have < info["size"]:
            with _get(RELEASE_URL + name, start=have) as r, open(part, "ab" if have else "wb") as fh:
                if have and getattr(r, "status", 200) != 206:  # server ignored the range: start over
                    fh.seek(0)
                    fh.truncate()
                    have = 0
                while True:
                    if stop and stop():
                        raise DownloadStopped()
                    block = r.read(CHUNK)
                    if not block:
                        break
                    fh.write(block)
                    have += len(block)
                    if progress:
                        progress(done + have, total)
        if _sha256(part) != info["sha256"]:
            os.remove(part)
            raise RuntimeError(f"{name} 파일이 손상됐어요. 다시 받아 주세요.")
        os.replace(part, final)
        done += info["size"]
    with open(os.path.join(dest, vision_model.CONFIG), "wb") as fh:
        fh.write(manifest["_raw"])
    if progress:
        progress(total, total)
    return dest


def remove() -> None:
    shutil.rmtree(folder(), ignore_errors=True)
