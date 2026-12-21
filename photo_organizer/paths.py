"""Where the program keeps its own data (never inside the user's photo folders)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

APP_NAME = "OrganizingPhoto"


def _base(env_var: str, fallback: str) -> Path:
    override = os.environ.get("ORGANIZING_PHOTO_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32" and os.environ.get(env_var):
        return Path(os.environ[env_var]) / APP_NAME
    return Path.home() / fallback / APP_NAME


def data_dir() -> Path:
    d = _base("APPDATA", ".local/share")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    d = _base("LOCALAPPDATA", ".cache") / "thumbs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def db_path() -> Path:
    return data_dir() / "library.db"


def settings_path() -> Path:
    return data_dir() / "settings.json"


def load_settings() -> tuple[dict, bool]:
    """Return (settings, broken). A missing file is a fresh start; a file that can't be read is
    moved aside (settings.broken-<time>.json) and reported as broken, so the caller can choose the
    safe defaults instead of silently falling back to ones that change photo files."""
    path = settings_path()
    if not path.exists():
        return {}, False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("settings is not an object")
        return data, False
    except (OSError, ValueError):
        try:
            path.replace(path.with_name(f"settings.broken-{time.strftime('%Y%m%d-%H%M%S')}.json"))
        except OSError:
            pass
        return {}, True


def save_settings(settings: dict) -> bool:
    """Write settings atomically (temporary file, then replace), so a crash never leaves half a file."""
    path = settings_path()
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(settings, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def faces_dir() -> Path:
    """Cache of face crops shown in the people window."""
    d = _base("LOCALAPPDATA", ".cache") / "faces"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tile_dir() -> Path:
    """Cache for OpenStreetMap map tiles."""
    d = _base("LOCALAPPDATA", ".cache") / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    return d


def models_dir() -> Path:
    """Downloaded model files (food and objects): large, so in the local, not the roaming, profile."""
    d = _base("LOCALAPPDATA", ".cache") / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d
