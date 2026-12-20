"""Tests for the fixes from the 2026-12 security review."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import struct
import threading
import time
import zlib

import numpy as np
import pytest
from PIL import Image

from photo_organizer import filetags, mapview, organize, paths, scanner, tagsync, thumbs
from photo_organizer.library import Library

from test_core import make_jpeg


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("ORGANIZING_PHOTO_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def lib(tmp_path):
    l = Library(tmp_path / "db.sqlite")
    yield l
    l.close()


# ------------------------------------------------------------- settings (H1)
def test_settings_missing_is_fresh_start(home):
    assert paths.load_settings() == ({}, False)


def test_settings_roundtrip_is_atomic(home):
    assert paths.save_settings({"tag_storage": "db_only", "이름": "가족"})
    assert paths.load_settings() == ({"tag_storage": "db_only", "이름": "가족"}, False)
    assert not list(paths.data_dir().glob("*.tmp"))


@pytest.mark.parametrize("content", ["{ broken", "[1, 2]", ""])
def test_settings_broken_file_is_reported_and_kept(home, content):
    paths.settings_path().write_text(content, encoding="utf-8")
    settings, broken = paths.load_settings()
    assert settings == {} and broken
    assert not paths.settings_path().exists()
    kept = list(paths.data_dir().glob("settings.broken-*.json"))
    assert len(kept) == 1 and kept[0].read_text(encoding="utf-8") == content


# ------------------------------------------------------------- tag writing vs. moving (H2)
def test_write_refuses_when_file_changes_underneath(tmp_path):
    p = make_jpeg(tmp_path / "a.jpg")
    st = os.stat(p)
    filetags._check_unchanged(str(p), st)  # unchanged: fine
    time.sleep(0.01)
    with open(p, "ab") as f:
        f.write(b"\0")
    with pytest.raises(filetags.FileTagError):
        filetags._check_unchanged(str(p), st)
    os.remove(p)
    with pytest.raises(filetags.FileTagError):
        filetags._check_unchanged(str(p), st)


def test_tag_writer_uses_current_path_and_never_recreates_old_one(lib, tmp_path):
    root = lib.add_root(str(tmp_path / "src"))
    old = make_jpeg(tmp_path / "src" / "a.jpg")
    pid, _ = lib.upsert_photo(scanner.scan_file(old), root)
    lib.add_tags([pid], ["가족"])
    new = tmp_path / "dst" / "a.jpg"
    new.parent.mkdir()
    os.replace(old, new)  # moved by an organize after the tag write was queued
    st = os.stat(new)
    lib.update_file_state(pid, str(new), st.st_size, st.st_mtime, scanner.fingerprint(str(new), st.st_size))
    written, failed = tagsync.write_files(lib, [pid])
    assert (written, failed) == (1, [])
    assert not old.exists()
    assert filetags.read_tags(new) == ["가족"]


def test_tag_writer_waits_while_files_are_organized(lib, tmp_path):
    root = lib.add_root(str(tmp_path))
    p = make_jpeg(tmp_path / "a.jpg")
    pid, _ = lib.upsert_photo(scanner.scan_file(p), root)
    lib.add_tags([pid], ["바다"])
    held, release = threading.Event(), threading.Event()

    def organizer():
        with tagsync.FILE_LOCK:
            held.set()
            release.wait(5)

    t = threading.Thread(target=organizer)
    t.start()
    held.wait(5)
    result = []
    w = threading.Thread(target=lambda: result.append(tagsync.write_files(lib, [pid])))
    w.start()
    time.sleep(0.3)
    assert filetags.read_tags(p) == []  # still waiting for the organize to finish
    release.set()
    w.join(5)
    t.join(5)
    assert result == [(1, [])] and filetags.read_tags(p) == ["바다"]


# ------------------------------------------------------------- huge images (M4)
def _png_claiming(path, w, h):
    Image.new("RGB", (8, 8), (10, 20, 30)).save(path, "PNG")
    data = bytearray(path.read_bytes())
    ihdr = data.index(b"IHDR")
    data[ihdr + 4:ihdr + 12] = struct.pack(">II", w, h)
    crc = zlib.crc32(bytes(data[ihdr:ihdr + 17])) & 0xFFFFFFFF
    data[ihdr + 17:ihdr + 21] = struct.pack(">I", crc)
    path.write_bytes(bytes(data))


def test_huge_image_is_not_decoded(tmp_path):
    p = tmp_path / "bomb.png"
    _png_claiming(p, 40000, 40000)
    with pytest.raises(thumbs.TooLargeImage):
        thumbs.open_oriented(str(p), 320)
    assert thumbs.make_thumb(tmp_path / "cache", str(p), p.stat().st_size, p.stat().st_mtime) is None
    assert thumbs.load_preview(str(p), 640) is None
    info = scanner.scan_file(p)  # metadata is still read, the photo is listed
    assert (info.width, info.height) == (40000, 40000)


# ------------------------------------------------------------- organize (M5, L10, L11, L12)
def test_move_to_other_drive_checks_content_before_deleting(tmp_path, monkeypatch):
    src = make_jpeg(tmp_path / "s" / "a.jpg")
    before = src.read_bytes()
    monkeypatch.setattr(organize, "_same_device", lambda a, b: False)

    def bad_copy(a, b):  # same size, different bytes
        with open(b, "wb") as f:
            f.write(b"x" * os.path.getsize(a))

    monkeypatch.setattr(organize.shutil, "copy2", bad_copy)
    items = [organize.Item(1, str(src), str(tmp_path / "d" / "a.jpg"))]
    res = organize.execute(items, "move")
    assert len(res.failed) == 1 and src.read_bytes() == before
    assert not (tmp_path / "d" / "a.jpg").exists()
    assert not [n for n in os.listdir(tmp_path / "d") if n.endswith(".partial")]


def test_move_to_other_drive_works(tmp_path, monkeypatch):
    src = make_jpeg(tmp_path / "s" / "a.jpg")
    data = src.read_bytes()
    monkeypatch.setattr(organize, "_same_device", lambda a, b: False)
    res = organize.execute([organize.Item(1, str(src), str(tmp_path / "d" / "a.jpg"))], "move")
    assert len(res.done) == 1 and not src.exists()
    assert (tmp_path / "d" / "a.jpg").read_bytes() == data


def test_copy_never_touches_existing_partial_file(tmp_path):
    src = make_jpeg(tmp_path / "s" / "a.jpg")
    d = tmp_path / "d"
    d.mkdir()
    keep = d / "a.jpg.partial"
    keep.write_bytes(b"someone else's file")
    res = organize.execute([organize.Item(1, str(src), str(d / "a.jpg"))], "copy")
    assert len(res.done) == 1
    assert keep.read_bytes() == b"someone else's file"
    assert sorted(os.listdir(d)) == ["a.jpg", "a.jpg.partial"]


@pytest.mark.parametrize("name, expected", [
    ("con", "con_"), ("NUL", "NUL_"), ("Lpt1", "Lpt1_"), ("com9.txt", "com9.txt_"), ("aux ", "aux_"),
    ("Connie", "Connie"), ("엄마", "엄마"), ("a:b", "a_b"), ("...", "이름없음"),
])
def test_reserved_windows_names(name, expected):
    assert organize.safe_folder_name(name) == expected


def test_target_problem(tmp_path):
    root = str(tmp_path / "사진")
    assert organize.target_problem("정리", [root])[0] == "error"
    assert organize.target_problem("", [root])[0] == "error"
    assert organize.target_problem(str(tmp_path / "사진" / "2024"), [root])[0] == "warn"
    assert organize.target_problem(root, [root])[0] == "warn"
    assert organize.target_problem(str(tmp_path / "사진정리"), [root]) is None  # same prefix, other folder


# ------------------------------------------------------------- face data really gone (M6)
def test_clear_faces_leaves_nothing_in_the_file(tmp_path):
    db = tmp_path / "db.sqlite"
    lib = Library(db)
    root = lib.add_root(str(tmp_path))
    p = make_jpeg(tmp_path / "a.jpg")
    pid, _ = lib.upsert_photo(scanner.scan_file(p), root)
    marker = np.frombuffer(b"FACEMARKER" * 52 + b"FACEMARK", dtype=np.float32)[:128].tobytes()
    lib.save_faces(pid, [(0.1, 0.1, 0.2, 0.2, 0.99, marker)])
    lib.person_id("비밀이름")
    lib.close()
    assert b"FACEMARKER" in db.read_bytes()
    lib = Library(db)
    lib.clear_faces()
    lib.close()
    raw = db.read_bytes()
    assert b"FACEMARKER" not in raw and "비밀이름".encode() not in raw


# ------------------------------------------------------------- map tiles (M7, L14)
def test_tiles_off_requests_nothing(tmp_path):
    got = []
    src = mapview.TileSource(tmp_path, got.append, enabled=False)
    src.request((3, 1, 1))
    time.sleep(0.2)
    assert not src.pending and not got and src.q.empty()


def test_tile_cache_is_trimmed_oldest_first(tmp_path):
    src = mapview.TileSource(tmp_path, lambda k: None, enabled=False)
    now = time.time()
    for i in range(10):
        p = src.path((5, i, 0))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x89PNG" + b"0" * 996)
        os.utime(p, (now - 1000 + i, now - 1000 + i))
    assert src.prune(max_bytes=10_000, keep_bytes=5_000) == 0
    assert src.prune(max_bytes=6_000, keep_bytes=4_000) == 6
    left = sorted(int(p.parent.name) for p in tmp_path.rglob("*.png"))
    assert left == [6, 7, 8, 9]


# ------------------------------------------------------------- schema version (doc gap)
def test_schema_version_set_and_newer_db_refused(tmp_path):
    import sqlite3
    from photo_organizer.library import SCHEMA_VERSION, NewerDatabaseError
    db = tmp_path / "db.sqlite"
    Library(db).close()
    con = sqlite3.connect(db)
    assert con.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    con.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    con.commit()
    con.close()
    with pytest.raises(NewerDatabaseError):
        Library(db)


def test_clear_faces_leaves_nothing_while_open(tmp_path):
    db = tmp_path / "db.sqlite"
    lib = Library(db)
    root = lib.add_root(str(tmp_path))
    pid, _ = lib.upsert_photo(scanner.scan_file(make_jpeg(tmp_path / "a.jpg")), root)
    lib.save_faces(pid, [(0.1, 0.1, 0.2, 0.2, 0.99, b"OPENMARKER" * 51 + b"OP")])
    lib.clear_faces()
    files = [db, db.with_name(db.name + "-wal")]
    raw = b"".join(f.read_bytes() for f in files if f.exists())
    lib.close()
    assert b"OPENMARKER" not in raw
