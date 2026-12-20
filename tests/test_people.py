"""Hiding faces (someone unknown / not a face) and helpers of the people window."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest

from photo_organizer import faces, scanner
from photo_organizer.library import NOT_FACE, STRANGER, Library

from test_core import make_jpeg


def unit(v):
    v = np.asarray(v, np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32).tobytes()


@pytest.fixture
def lib(tmp_path):
    l = Library(tmp_path / "db.sqlite")
    root = l.add_root(str(tmp_path))
    for i in range(6):
        l.upsert_photo(scanner.scan_file(make_jpeg(tmp_path / f"{i}.jpg", color=(i * 30, 9, 9))), root)
    yield l
    l.close()


def base(i):
    v = np.zeros(128, np.float32)
    v[i] = 1.0
    return v


def test_hidden_faces_leave_candidates_and_similar_ones_follow(lib):
    ids = [p for p, in lib.q("SELECT id FROM photos ORDER BY id")]
    noise = np.random.default_rng(0).normal(0, 0.05, (6, 128))
    # photos 0-2: stranger A; 3: someone like A; 4: a poster (not a face); 5: a different person
    lib.save_faces(ids[0], [(0, 0, .1, .1, .9, unit(base(0) + noise[0]))])
    lib.save_faces(ids[1], [(0, 0, .1, .1, .9, unit(base(0) + noise[1]))])
    lib.save_faces(ids[2], [(0, 0, .1, .1, .9, unit(base(1) + noise[2]))])
    lib.save_faces(ids[3], [(0, 0, .1, .1, .9, unit(base(0) + noise[3]))])
    lib.save_faces(ids[4], [(0, 0, .1, .1, .9, unit(base(1) + noise[4]))])
    lib.save_faces(ids[5], [(0, 0, .1, .1, .9, unit(base(2) + noise[5]))])
    f = {r["photo_id"]: r["id"] for r in lib.face_rows()}
    lib.ignore_faces([f[ids[0]], f[ids[1]]], STRANGER)
    lib.ignore_faces([f[ids[2]]], NOT_FACE)
    faces.refresh_suggestions(lib)
    cand = {r["id"] for r in lib.face_rows("f.status='none'")}
    assert cand == {f[ids[5]]}  # the look-alikes were hidden automatically
    auto = {r["id"]: r["ignored"] for r in lib.ignored_rows(auto=True)}
    assert auto == {f[ids[3]]: STRANGER, f[ids[4]]: NOT_FACE}
    assert lib.ignored_counts() == {STRANGER: 3, NOT_FACE: 2}


def test_known_person_wins_over_hidden(lib):
    ids = [p for p, in lib.q("SELECT id FROM photos ORDER BY id")]
    lib.save_faces(ids[0], [(0, 0, .1, .1, .9, unit(base(0)))])
    lib.save_faces(ids[1], [(0, 0, .1, .1, .9, unit(base(0) + 0.3 * base(1)))])
    lib.save_faces(ids[2], [(0, 0, .1, .1, .9, unit(base(0) + 0.31 * base(1)))])
    f = {r["photo_id"]: r["id"] for r in lib.face_rows()}
    lib.set_face_person([f[ids[0]]], lib.person_id("엄마"), "confirmed")
    lib.ignore_faces([f[ids[1]]], STRANGER)
    faces.refresh_suggestions(lib)
    assert lib.face_rows("f.id=?", (f[ids[2]],))[0]["status"] == "suggested"


def test_restore_hidden_and_auto_hidden_recomputed(lib):
    ids = [p for p, in lib.q("SELECT id FROM photos ORDER BY id")]
    lib.save_faces(ids[0], [(0, 0, .1, .1, .9, unit(base(0)))])
    lib.save_faces(ids[1], [(0, 0, .1, .1, .9, unit(base(0) + 0.1 * base(3)))])
    f = {r["photo_id"]: r["id"] for r in lib.face_rows()}
    lib.ignore_faces([f[ids[0]]], STRANGER)
    faces.refresh_suggestions(lib)
    assert lib.face_rows("f.id=?", (f[ids[1]],))[0]["status"] == "ignored"
    lib.unignore_faces([f[ids[0]]])  # "I do know them after all"
    faces.refresh_suggestions(lib)
    assert {r["status"] for r in lib.face_rows()} == {"none"}


def test_ignore_kind_checked(lib):
    with pytest.raises(ValueError):
        lib.ignore_faces([1], "maybe")


def test_schema_upgrade_from_version_2(tmp_path):
    import sqlite3
    db = tmp_path / "old.sqlite"
    con = sqlite3.connect(db)
    from photo_organizer.library import SCHEMA
    con.executescript(SCHEMA)
    con.execute("ALTER TABLE faces ADD COLUMN model TEXT")
    con.execute("PRAGMA user_version=2")
    con.commit()
    con.close()
    lib = Library(db)
    cols = {r[1] for r in lib.q("PRAGMA table_info(faces)")}
    assert {"model", "ignored", "ignored_auto"} <= cols
    lib.close()


# ------------------------------------------------------------- window helpers (no display needed)
def test_parse_geometry():
    from photo_organizer.app import parse_geometry
    assert parse_geometry("980x720+-8+30") == (980, 720, -8, 30)
    assert parse_geometry("+120+44") == (None, None, 120, 44)
    assert parse_geometry("") is None and parse_geometry("abc") is None


def test_dropped_paths_with_spaces():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        from photo_organizer.app import dropped_paths
        got = dropped_paths(root, "{C:/My Photos/2024} C:/Other {D:/사진 모음}")
        assert [p.replace("\\", "/") for p in got] == ["C:/My Photos/2024", "C:/Other", "D:/사진 모음"]
    finally:
        root.destroy()
