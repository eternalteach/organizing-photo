"""삭제함: deleting moves photos to a folder, keeps their tags, and they can go back. Nothing is erased."""
import os

from PIL import Image

from photo_organizer import library as L
from photo_organizer import scanner, trash


def make_photo(path, color=(200, 30, 30)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (40, 30), color).save(path, "JPEG")
    return path


def scan(lib, root, trash_dir):
    rid = lib.root_for(root) or lib.add_root(root)
    known = lib.known_files(rid)
    present = list(scanner.iter_photo_files(root, skip=[trash_dir]))
    lib.mark_missing([v[0] for k, v in known.items() if k not in set(present)])
    for path in present:
        lib.upsert_photo(scanner.scan_file(path), rid)
    return rid


def setup(tmp_path, trash_inside_root=False):
    root = str(tmp_path / "photos")
    a = make_photo(os.path.join(root, "2024", "a.jpg"))
    b = make_photo(os.path.join(root, "2024", "b.jpg"), (10, 200, 10))
    folder = os.path.join(root, trash.FOLDER_NAME) if trash_inside_root else str(tmp_path / "trash")
    lib = L.Library(tmp_path / "lib.db")
    scan(lib, root, folder)
    ids = {p.filename: p.id for p in lib.get_photos(lib.search(""))}
    return lib, root, folder, a, b, ids


def test_delete_moves_to_trash_and_keeps_tags(tmp_path):
    lib, root, folder, a, b, ids = setup(tmp_path)
    lib.add_tags([ids["a.jpg"]], ["가족"])
    res = trash.delete(lib, lib.get_photos([ids["a.jpg"]]), folder)
    assert len(res.done) == 1 and not res.failed
    assert not os.path.exists(a)
    assert os.path.exists(os.path.join(folder, "a.jpg"))
    assert os.path.exists(b)
    # gone from the normal list and counts, listed in the 삭제함 with where it came from
    assert ids["a.jpg"] not in lib.search("")
    assert lib.count_photos() == 1 and lib.trash_count() == 1
    photo, original, when = lib.trashed()[0]
    assert photo.id == ids["a.jpg"] and original == os.path.abspath(a) and when
    assert lib.tags_of(ids["a.jpg"]) == ["가족"]


def test_rescan_keeps_trashed_photos_in_trash(tmp_path):
    for inside in (False, True):
        sub = tmp_path / ("in" if inside else "out")
        lib, root, folder, a, b, ids = setup(sub, trash_inside_root=inside)
        trash.delete(lib, lib.get_photos([ids["a.jpg"]]), folder)
        scan(lib, root, folder)
        assert lib.trash_count() == 1
        assert lib.count_photos() == 1
        assert ids["a.jpg"] not in lib.search("")
        # even if the 삭제함 folder is scanned (say it was moved into a photo folder), they stay deleted
        scan(lib, root, "")
        assert lib.trash_count() == 1 and ids["a.jpg"] not in lib.search("")


def test_restore_goes_back_and_never_overwrites(tmp_path):
    lib, root, folder, a, b, ids = setup(tmp_path)
    lib.add_tags([ids["a.jpg"]], ["가족"])
    trash.delete(lib, lib.get_photos([ids["a.jpg"], ids["b.jpg"]]), folder)
    assert lib.trash_count() == 2
    newer_b = make_photo(b, (0, 0, 255))  # a new file took b.jpg's place meanwhile
    res = trash.restore(lib, lib.trashed())
    assert len(res.done) == 2 and not res.failed
    assert os.path.exists(a)
    assert os.path.exists(os.path.join(root, "2024", "b_1.jpg"))
    with Image.open(newer_b) as im:
        assert im.getpixel((5, 5))[2] > 200  # the new b.jpg was not overwritten
    assert lib.trash_count() == 0
    back = lib.get_photo(ids["a.jpg"])
    assert back.path == os.path.abspath(a)
    assert ids["a.jpg"] in lib.search("") and lib.tags_of(ids["a.jpg"]) == ["가족"]


def test_restore_when_file_was_removed_from_trash(tmp_path):
    lib, root, folder, a, b, ids = setup(tmp_path)
    trash.delete(lib, lib.get_photos([ids["a.jpg"]]), folder)
    os.remove(os.path.join(folder, "a.jpg"))
    res = trash.restore(lib, lib.trashed())
    assert not res.done and len(res.skipped) == 1
    assert lib.trash_count() == 1
    lib.forget_photos([ids["a.jpg"]])
    assert lib.trash_count() == 0 and lib.get_photo(ids["a.jpg"]) is None


def test_same_name_in_trash_and_already_in_trash(tmp_path):
    lib, root, folder, a, b, ids = setup(tmp_path)
    other = make_photo(os.path.join(root, "2025", "a.jpg"), (1, 2, 3))
    scan(lib, root, folder)
    other_id = next(p.id for p in lib.get_photos(lib.search("")) if p.path == os.path.abspath(other))
    trash.delete(lib, lib.get_photos([ids["a.jpg"], other_id]), folder)
    assert sorted(os.listdir(folder)) == ["a.jpg", "a_1.jpg"]
    # deleting a photo that is already in the 삭제함 does nothing
    again = trash.delete(lib, lib.get_photos([other_id]), folder)
    assert not again.done and sorted(os.listdir(folder)) == ["a.jpg", "a_1.jpg"]


def test_trash_folder_rules(tmp_path):
    assert trash.folder_problem("") and trash.folder_problem("relative/path")
    assert trash.folder_problem(os.path.abspath(os.sep))
    f = tmp_path / "file"
    f.write_text("x")
    assert trash.folder_problem(str(f))
    assert trash.folder_problem(str(tmp_path / "ok")) is None
    assert trash.default_folder().endswith(trash.FOLDER_NAME)


def test_upgrade_from_v5_keeps_photos(tmp_path):
    import sqlite3
    fresh = tmp_path / "v5.db"
    con = sqlite3.connect(fresh)
    con.executescript(L.SCHEMA)
    for v in range(0, 5):
        if L.MIGRATIONS[v]:
            con.executescript(L.MIGRATIONS[v])
    con.execute("INSERT INTO photos(path, folder, filename, size, mtime) VALUES('/x/a.jpg','/x','a.jpg',1,0)")
    con.execute("PRAGMA user_version=5")
    con.commit()
    con.close()
    lib = L.Library(fresh)
    assert lib.count_photos() == 1 and lib.trash_count() == 0
    assert lib.q("PRAGMA user_version")[0][0] == L.SCHEMA_VERSION
