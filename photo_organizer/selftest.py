"""Packaged-build smoke test: `OrganizingPhoto.exe --selftest <out.txt>`.

Checks that the bundled pieces load and work (OpenCV face models, Pillow,
SQLite, tag writing, Tk) without touching the user's data. Writes "OK" or the
error to <out.txt>, because a windowed exe has no console.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path


def run(out_file: str) -> int:
    lines = []
    ok = True
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            os.environ["ORGANIZING_PHOTO_HOME"] = str(tmp / "home")

            import numpy as np
            from PIL import Image

            from . import faces, filetags, mapview, scanner
            from .library import Library

            lines.append(f"python {sys.version.split()[0]}")
            z, lat, lon = mapview.fit_view([(37.56, 126.97), (35.18, 129.07)], 800, 600)
            if not (35 < lat < 38):
                raise RuntimeError("map fit failed")
            lines.append(f"map ok (zoom {z})")
            if not faces.models_available():
                raise RuntimeError(f"face models missing in {faces.models_dir()}")
            engine = faces.FaceEngine()
            found = engine.analyze_image(np.full((480, 640, 3), 128, dtype=np.uint8))
            lines.append(f"faces engine ok ({len(found)} faces in blank image)")

            photo = tmp / "사진" / "test.jpg"
            photo.parent.mkdir(parents=True)
            exif = Image.Exif()
            exif.get_ifd(0x8769)[36867] = "2024:05:01 10:00:00"
            Image.new("RGB", (320, 240), (200, 80, 40)).save(photo, "JPEG", exif=exif, quality=90)
            filetags.write_tags(photo, ["가족", "selftest"])
            tags = filetags.read_tags(photo)
            if sorted(tags) != ["selftest", "가족"]:
                raise RuntimeError(f"tag round trip failed: {tags}")
            lines.append("file tags ok")

            info = scanner.scan_file(photo)
            lib = Library(tmp / "db.sqlite")
            try:
                root = lib.add_root(str(photo.parent))
                pid, _ = lib.upsert_photo(info, root)
                got = sorted(lib.tags_of(pid))
                if got != ["selftest", "가족"]:
                    raise RuntimeError(f"library tags wrong: {got}")
            finally:
                lib.close()
            lines.append("library ok")

            try:
                import pillow_heif  # noqa: F401
                lines.append("heif ok")
            except ImportError:
                lines.append("heif not bundled")

            from . import analyzers, remote

            if remote.unprotect(remote.protect("토큰-selftest")) != "토큰-selftest":
                raise RuntimeError("token protection round trip failed")
            router = analyzers.Router(None)  # no server registered: analysis stays on this PC
            if router.where != analyzers.LOCAL:
                raise RuntimeError("router should run locally without a server")
            lines.append("analysis switch ok, token protection ok")

            import tkinter as tk
            r = tk.Tk()
            r.withdraw()
            from .app import enable_dnd
            lines.append("drag and drop ok" if enable_dnd(r) else "drag and drop NOT available")
            if getattr(sys, "frozen", False) and not enable_dnd(r):
                raise RuntimeError("tkdnd missing from the build")
            from . import ui_theme
            theme = ui_theme.apply(r, "light")
            lines.append(f"theme {theme}")
            if getattr(sys, "frozen", False) and not theme.startswith("sun-valley"):
                raise RuntimeError("sv-ttk theme missing from the build")
            r.update()
            r.destroy()
            lines.append("tk ok")
            from . import places
            if places.index().lookup(33.4996, 126.5312).name != "제주":
                raise RuntimeError("offline place names missing or wrong")
            lines.append("place names ok")
            import onnxruntime
            import sentencepiece  # noqa: F401
            from . import labels, model_store, objects  # noqa: F401
            lines.append(f"food and object tools ok (onnxruntime {onnxruntime.__version__}, "
                         f"{', '.join(onnxruntime.get_available_providers())})")
    except Exception as e:
        ok = False
        lines.append(traceback.format_exc())
        from .vision_model import error_text
        lines.append("message: " + error_text(e))  # readable even when Windows wrote it in Korean
    lines.append("OK" if ok else "FAILED")
    Path(out_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1
