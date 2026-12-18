"""Where the program keeps its own data (never inside the user's photo folders)."""
from __future__ import annotations

import json
import os
import sys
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


def load_settings() -> dict:
    try:
        return json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(settings: dict) -> None:
    try:
        settings_path().write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def tile_dir() -> Path:
    """Cache for OpenStreetMap map tiles."""
    d = _base("LOCALAPPDATA", ".cache") / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    return d
