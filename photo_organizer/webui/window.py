"""Opens the new main screen in a desktop window (no browser, no address bar).

Falls back to the classic screen when the window can't be made, for example on a PC without
Microsoft Edge WebView2 (built into Windows 11 and updated Windows 10).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from typing import Optional

from .. import paths
from ..library import Library, NewerDatabaseError
from .backend import Backend
from .server import UIServer

TITLE = "사진정리"


def webview2_ready() -> bool:
    """True when this PC can draw the new screen (Windows: WebView2 runtime is installed)."""
    try:
        import webview  # noqa: F401
    except Exception:
        return False
    if sys.platform != "win32":
        return True
    try:
        from webview.platforms import winforms
        return bool(winforms.is_chromium)
    except Exception:
        return False


def classic_command(where: str = "") -> list[str]:
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--classic"]
    else:
        cmd = [sys.executable, "-m", "photo_organizer", "--classic"]
    if where:
        cmd += ["--open", where]
    return cmd


def reveal(path: str) -> None:
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except OSError:
        pass


def run() -> bool:
    """Show the new screen until it is closed. False if it could not be shown (use the classic one)."""
    if not webview2_ready():
        return False
    import webview
    from webview.dom import DOMEventHandler

    settings, _ok = paths.load_settings()
    try:
        lib = Library(paths.db_path())
    except NewerDatabaseError:
        return False
    holder: dict = {}

    def pick_folder() -> Optional[str]:
        win = holder.get("win")
        if not win:
            return None
        try:
            kind = webview.FileDialog.FOLDER
        except AttributeError:
            kind = webview.FOLDER_DIALOG
        got = win.create_file_dialog(kind)
        if not got:
            return None
        return got[0] if isinstance(got, (list, tuple)) else str(got)

    def open_classic(where: str):
        subprocess.Popen(classic_command(where), close_fds=True)
        win = holder.get("win")
        if win:
            threading.Timer(0.3, win.destroy).start()

    backend = Backend(lib, settings, open_classic=open_classic, pick_folder=pick_folder, reveal=reveal)
    server = UIServer(backend).start()

    def on_drop(e):
        files = (e.get("dataTransfer") or {}).get("files") or []
        found = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        if found:
            backend.add_paths(found)

    def on_loaded():
        try:
            win.dom.document.events.drop += DOMEventHandler(on_drop, True, True)
        except Exception as ex:
            print("drop:", ex, file=sys.stderr)

    win = webview.create_window(TITLE, server.url, width=1440, height=920, min_size=(960, 640),
                                background_color="#FFFFFF", text_select=False)
    holder["win"] = win
    win.events.loaded += on_loaded
    shown = {"ok": False}
    win.events.shown += lambda: shown.__setitem__("ok", True)
    try:
        webview.start(gui="edgechromium" if sys.platform == "win32" else None, private_mode=False,
                      storage_path=str(paths.cache_dir() / "webview"))
    except Exception as ex:
        print("webview:", ex, file=sys.stderr)
        if not shown["ok"]:
            server.stop()
            lib.close()
            return False
    server.stop()
    lib.close()
    return True


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in ("--selftest", "--classic"):
        from ..app import main as classic_main
        classic_main(args)
        return
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
    if not run():
        from ..app import main as classic_main
        classic_main(["--classic"])
