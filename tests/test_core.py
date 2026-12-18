import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from photo_organizer import filetags, mapview, organize, scanner, tagsync
from photo_organizer.library import Library
from photo_organizer.search import parse_query

DATA = Path(__file__).parent / "data"
# Face tests need two sample portraits (not shipped): tests/data/lena.jpg and tests/data/messi5.jpg
# from https://github.com/opencv/opencv/tree/4.x/samples/data
need_samples = pytest.mark.skipif(not (DATA / "lena.jpg").exists() or not (DATA / "messi5.jpg").exists(),
                                  reason="sample face photos not present")


def make_jpeg(path, date=None, gps=None, make="Samsung", model="SM-S921N", color=(200, 80, 40), size=(640, 480),
              xp_keywords=None, orientation=None):
    im = Image.new("RGB", size, color)
    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    if orientation:
        exif[274] = orientation
    if date:
        exif.get_ifd(0x8769)[36867] = date
    if gps:
        lat, lon = gps
        g = exif.get_ifd(0x8825)
        g[1] = "N" if lat >= 0 else "S"
        g[2] = (abs(lat), 0.0, 0.0)
        g[3] = "E" if lon >= 0 else "W"
        g[4] = (abs(lon), 0.0, 0.0)
    if xp_keywords is not None:
        exif[0x9C9E] = ";".join(xp_keywords).encode("utf-16-le") + b"\0\0"
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, "JPEG", exif=exif, quality=90)
    return path


@pytest.fixture
def lib(tmp_path):
    l = Library(tmp_path / "db.sqlite")
    yield l
    l.close()


# ----------------------------------------------------------------- search
def test_parse_query():
    q = parse_query('가족 -흔들림 @엄마 2024-5 "제주 여행" #바다 위치:있음')
    assert q.terms == ["가족", "제주 여행"]
    assert q.exclude == ["흔들림"]
    assert q.persons == ["엄마"]
    assert q.dates == ["2024-05"]
    assert q.tags == ["바다"]
    assert q.location is True
    assert parse_query('"unbalanced').terms == ["unbalanced"]


# ----------------------------------------------------------------- scanner
def test_scan_reads_exif_gps_camera(tmp_path):
    p = make_jpeg(tmp_path / "a.jpg", date="2024:05:17 14:03:00", gps=(33.5, -126.5))
    info = scanner.scan_file(p)
    assert info.taken_at == "2024-05-17 14:03:00" and info.taken_source == "exif"
    assert info.lat == pytest.approx(33.5) and info.lon == pytest.approx(-126.5)
    assert info.camera == "Samsung SM-S921N"
    assert (info.width, info.height) == (640, 480)


def test_scan_south_west_and_rotation(tmp_path):
    p = make_jpeg(tmp_path / "b.jpg", date="2023:01:02 03:04:05", gps=(-33.86, 151.2), orientation=6)
    info = scanner.scan_file(p)
    assert info.lat == pytest.approx(-33.86) and info.lon == pytest.approx(151.2)
    assert (info.width, info.height) == (480, 640)


def test_scan_without_exif_uses_file_date(tmp_path):
    p = tmp_path / "plain.png"
    Image.new("RGB", (10, 10)).save(p)
    info = scanner.scan_file(p)
    assert info.taken_source == "file" and info.lat is None


def test_iter_skips_hidden_and_non_photos(tmp_path):
    make_jpeg(tmp_path / "x" / "1.jpg")
    make_jpeg(tmp_path / ".hidden" / "2.jpg")
    (tmp_path / "notes.txt").write_text("hi")
    found = list(scanner.iter_photo_files(tmp_path))
    assert [os.path.basename(f) for f in found] == ["1.jpg"]


# ----------------------------------------------------------------- file tags
def test_write_tags_keeps_image_data_and_exif(tmp_path):
    p = make_jpeg(tmp_path / "t.jpg", date="2024:05:17 14:03:00", gps=(37.5, 127.0))
    before = p.read_bytes()
    mtime = os.stat(p).st_mtime_ns
    filetags.write_tags(p, ["가족", "바다", "제주 여행"])
    after = p.read_bytes()
    assert filetags.image_data(after) == filetags.image_data(before)
    assert filetags.read_tags(p) == ["가족", "바다", "제주 여행"]
    assert os.stat(p).st_mtime_ns == mtime
    info = scanner.scan_file(p)
    assert info.taken_at == "2024-05-17 14:03:00" and info.lat == pytest.approx(37.5)
    # windows-readable fields are there
    assert b"dc:subject" in after and b"MicrosoftPhoto:LastKeywordXMP" in after
    # rewrite and clear
    filetags.write_tags(p, ["가족"])
    assert filetags.read_tags(p) == ["가족"]
    assert after.count(b"http://ns.adobe.com/xap/1.0/") == 1
    filetags.write_tags(p, [])
    assert filetags.read_tags(p) == []
    assert filetags.image_data(p.read_bytes()) == filetags.image_data(before)
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".optag_")]


def test_xp_keywords_updated_in_place_when_present(tmp_path):
    p = make_jpeg(tmp_path / "xp.jpg", xp_keywords=["old"])
    assert filetags.read_tags(p) == ["old"]
    filetags.write_tags(p, ["새 태그", "a much longer keyword than before"])
    segs, _ = filetags.split_jpeg(p.read_bytes())
    exif = segs[filetags._exif_payload_index(segs)][1]
    assert filetags.tags_from_exif(exif) == ["새 태그", "a much longer keyword than before"]
    with Image.open(p) as im:  # EXIF still parses
        assert im.getexif()[271] == "Samsung"


def test_existing_xmp_properties_are_kept(tmp_path):
    p = make_jpeg(tmp_path / "x.jpg")
    xmp = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           b'<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4">'
           b'</rdf:Description></rdf:RDF></x:xmpmeta>')
    segs, rest = filetags.split_jpeg(p.read_bytes())
    segs.insert(1, (0xE1, filetags.XMP_HEADER + xmp))
    p.write_bytes(filetags.join_jpeg(segs, rest))
    filetags.write_tags(p, ["가족"])
    data = p.read_bytes()
    assert b'Rating="4"' in data
    assert filetags.read_tags(p) == ["가족"]


def test_write_refuses_non_jpeg_and_readonly(tmp_path):
    png = tmp_path / "a.png"
    Image.new("RGB", (5, 5)).save(png)
    with pytest.raises(filetags.FileTagError):
        filetags.write_tags(png, ["x"])
    if os.name != "nt" and os.geteuid() == 0:
        pytest.skip("root can write read-only files")
    j = make_jpeg(tmp_path / "ro.jpg")
    os.chmod(j, 0o444)
    with pytest.raises(filetags.FileTagError):
        filetags.write_tags(j, ["x"])


@need_samples
def test_real_world_jpeg_roundtrip(tmp_path):
    p = tmp_path / "lena.jpg"
    shutil.copy(DATA / "lena.jpg", p)
    before = p.read_bytes()
    filetags.write_tags(p, ["사람"])
    assert filetags.image_data(p.read_bytes()) == filetags.image_data(before)
    assert filetags.read_tags(p) == ["사람"]


# ----------------------------------------------------------------- library
def _scan_into(lib, root):
    rid = lib.add_root(str(root))
    for f in scanner.iter_photo_files(root):
        lib.upsert_photo(scanner.scan_file(f), rid)
    return rid


def test_library_tags_and_search(lib, tmp_path):
    root = tmp_path / "photos"
    make_jpeg(root / "IMG_0001.jpg", date="2024:05:17 10:00:00", gps=(33.4, 126.5))
    make_jpeg(root / "IMG_0002.jpg", date="2024:06:01 10:00:00", color=(1, 2, 3))
    make_jpeg(root / "sub" / "beach.jpg", date="2023:08:10 10:00:00", color=(9, 9, 9), xp_keywords=["바다"])
    _scan_into(lib, root)
    ids = lib.search("", sort="taken_asc")
    assert len(ids) == 3
    names = [p.filename for p in lib.get_photos(ids)]
    assert names == ["beach.jpg", "IMG_0001.jpg", "IMG_0002.jpg"]
    a, b, c = ids
    assert lib.tags_of(a) == ["바다"]  # imported from the file
    lib.add_tags([b, c], ["가족", "제주"])
    lib.add_tags([a], ["가족"])
    assert set(lib.search("가족")) == {a, b, c}
    assert set(lib.search("가족 제주")) == {b, c}
    assert set(lib.search("가족 -제주")) == {a}
    assert lib.search("2024-06") == [c]
    assert lib.search("0002") == [c]
    assert lib.search("위치:있음") == [b]
    lib.remove_tags([c], ["제주"])
    assert lib.search("제주") == [b]
    lib.rename_tag("제주", "가족")  # merge
    assert dict(lib.tag_counts()) == {"가족": 3, "바다": 1}
    assert lib.search(untagged=True) == []
    assert dict(lib.camera_counts()) == {"Samsung SM-S921N": 3}


def test_moved_file_keeps_tags(lib, tmp_path):
    root = tmp_path / "p"
    f = make_jpeg(root / "a.jpg", date="2024:01:01 00:00:00")
    rid = _scan_into(lib, root)
    pid = lib.search("")[0]
    lib.add_tags([pid], ["여행"])
    os.makedirs(root / "moved")
    shutil.move(f, root / "moved" / "renamed.jpg")
    known = lib.known_files(rid)
    present = set(scanner.iter_photo_files(root))
    lib.mark_missing([v[0] for k, v in known.items() if k not in present])
    for path in present:
        lib.upsert_photo(scanner.scan_file(path), rid)
    ids = lib.search("")
    assert ids == [pid]
    assert lib.get_photo(pid).filename == "renamed.jpg"
    assert lib.tags_of(pid) == ["여행"]


def test_tagsync_writes_files(lib, tmp_path):
    root = tmp_path / "p"
    make_jpeg(root / "a.jpg")
    Image.new("RGB", (8, 8)).save(root / "b.png")
    _scan_into(lib, root)
    ids = lib.search("", sort="name")
    lib.add_tags(ids, ["가족"])
    assert len(tagsync.jpeg_ids(lib)) == 1
    written, failed = tagsync.write_files(lib, ids)
    assert written == 1 and failed == []
    assert filetags.read_tags(root / "a.jpg") == ["가족"]


# ----------------------------------------------------------------- organize
def test_organize_copy_by_date(lib, tmp_path):
    root = tmp_path / "src"
    make_jpeg(root / "a.jpg", date="2024:05:17 10:00:00")
    make_jpeg(root / "x" / "a.jpg", date="2024:05:20 10:00:00", color=(0, 0, 0))
    make_jpeg(root / "b.jpg", date="2023:12:31 10:00:00", color=(5, 5, 5))
    _scan_into(lib, root)
    photos = lib.get_photos(lib.search(""))
    target = tmp_path / "out"
    os.makedirs(target / "2024" / "2024-05")
    (target / "2024" / "2024-05" / "a.jpg").write_bytes(b"existing")  # must not be overwritten
    plan = organize.plan_by_date(photos, str(target))
    res = organize.execute(plan, "copy")
    assert len(res.done) == 3 and not res.failed
    out = sorted(str(p.relative_to(target)).replace(os.sep, "/") for p in target.rglob("*.jpg"))
    assert out == ["2023/2023-12/b.jpg", "2024/2024-05/a.jpg", "2024/2024-05/a_1.jpg", "2024/2024-05/a_2.jpg"]
    assert (target / "2024" / "2024-05" / "a.jpg").read_bytes() == b"existing"
    assert (root / "a.jpg").exists() and (root / "x" / "a.jpg").exists()  # originals untouched
    # copies get registered with tags
    lib.add_tags([photos[0].id], ["원본태그"])
    nid = lib.clone_photo(photos[0].id, res.done[0].dst)
    assert lib.tags_of(nid) == ["원본태그"]


def test_organize_move(lib, tmp_path):
    root = tmp_path / "src"
    make_jpeg(root / "a.jpg", date="2022:02:02 10:00:00")
    _scan_into(lib, root)
    photos = lib.get_photos(lib.search(""))
    plan = organize.plan_by_date(photos, str(tmp_path / "out"), "month")
    res = organize.execute(plan, "move")
    assert not (root / "a.jpg").exists()
    assert (tmp_path / "out" / "2022-02" / "a.jpg").exists()
    assert res.done[0].dst.endswith("a.jpg")


def test_organize_by_person_folder_names(tmp_path):
    class P:
        def __init__(self, i, path):
            self.id, self.path, self.filename = i, path, os.path.basename(path)

    src = make_jpeg(tmp_path / "s" / "a.jpg")
    plan = organize.plan_by_person({"엄마": [P(1, str(src))], "아:빠?": [P(1, str(src))]}, str(tmp_path / "o"))
    assert [os.path.basename(os.path.dirname(i.dst)) for i in plan] == ["엄마", "아_빠_"]


# ----------------------------------------------------------------- map
def test_map_projection_roundtrip():
    for lat, lon in [(37.5665, 126.978), (-33.86, 151.21), (64.1, -21.9), (0, 0)]:
        for z in (3, 10, 17):
            back = mapview.to_latlon(*mapview.to_px(lat, lon, z), z)
            assert back == pytest.approx((lat, lon), abs=1e-9)
    assert mapview.to_px(0, 0, 0) == (128.0, 128.0)


def test_map_fit_view():
    seoul, busan = (37.5665, 126.978), (35.1796, 129.0756)
    z, lat, lon = mapview.fit_view([seoul, busan], 800, 600)
    assert 6 <= z <= 8 and 35 < lat < 38 and 126 < lon < 130
    for p in (seoul, busan):  # both inside the view
        x, y = mapview.to_px(*p, z)
        cx, cy = mapview.to_px(lat, lon, z)
        assert abs(x - cx) <= 400 and abs(y - cy) <= 300
    z1, *_ = mapview.fit_view([seoul], 800, 600)
    assert z1 == mapview.FIT_MAX_ZOOM


def test_map_clusters():
    pts = [(1, 33.45, 126.56), (2, 33.451, 126.561), (3, 33.452, 126.562), (4, 37.5665, 126.978)]
    far = mapview.cluster_points(pts, 6)
    assert sorted(len(c.ids) for c in far) == [1, 3]
    near = mapview.cluster_points(pts, 19)
    assert sorted(len(c.ids) for c in near) == [1, 1, 1, 1]
    same = mapview.cluster_points([(1, 33.0, 126.0), (2, 33.0, 126.0)], 19)
    assert len(same) == 1 and same[0].same_place
    assert sum(len(c.ids) for c in mapview.cluster_points(pts, 2)) == 4


def test_library_locations(lib, tmp_path):
    root = lib.add_root(str(tmp_path))
    a = make_jpeg(tmp_path / "a.jpg", gps=(33.5, 126.5))
    b = make_jpeg(tmp_path / "b.jpg")
    ia, _ = lib.upsert_photo(scanner.scan_file(a), root)
    ib, _ = lib.upsert_photo(scanner.scan_file(b), root)
    locs = lib.locations([ib, ia])
    assert [l[0] for l in locs] == [ia] and locs[0][1] == pytest.approx(33.5)


# ----------------------------------------------------------------- faces
faces = pytest.importorskip("photo_organizer.faces")


@pytest.fixture(scope="module")
def engine():
    if not faces.models_available():
        pytest.skip("face models not present")
    return faces.FaceEngine()


@need_samples
def test_face_detection_and_similarity(engine, tmp_path):
    lena = engine.analyze_file(str(DATA / "lena.jpg"))
    assert len(lena) == 1
    # same person, mirrored and smaller
    im = Image.open(DATA / "lena.jpg").transpose(Image.FLIP_LEFT_RIGHT).resize((400, 400))
    im.save(tmp_path / "lena2.jpg")
    lena2 = engine.analyze_file(str(tmp_path / "lena2.jpg"))
    messi = engine.analyze_file(str(DATA / "messi5.jpg"))
    assert len(lena2) == 1 and len(messi) >= 1
    e = lambda f: faces.emb(f[5])
    same = float(e(lena[0]) @ e(lena2[0]))
    diff = float(e(lena[0]) @ e(messi[0]))
    assert same > faces.DEFAULT_SUGGEST_THRESHOLD > diff
    x, y, w, h = lena[0][:4]
    assert 0 <= x < 1 and 0 <= y < 1 and 0 < w < 1 and 0 < h < 1


@need_samples
def test_face_grouping_naming_and_suggestions(engine, lib, tmp_path):
    root = tmp_path / "people"
    root.mkdir()
    base = Image.open(DATA / "lena.jpg")
    for i, s in enumerate((512, 450, 380)):
        base.resize((s, s)).save(root / f"lena_{i}.jpg")
    shutil.copy(DATA / "messi5.jpg", root / "messi.jpg")
    _scan_into(lib, root)
    n = faces.analyze_library(lib, engine)
    assert n == 4 and lib.face_progress() == (4, 4)
    groups = faces.group_faces(lib.face_rows("f.status='none'"))
    assert len(groups[0]) == 3  # three lena photos grouped together
    # name two of them; the third becomes a suggestion
    pid = lib.person_id("레나")
    lib.set_face_person(groups[0][:2], pid, "confirmed")
    assert faces.refresh_suggestions(lib) == 1
    sug = lib.face_rows("f.status='suggested'")
    assert sug[0]["id"] == groups[0][2] and sug[0]["person_id"] == pid
    # user says "not this person": never suggested again
    lib.reject_face(groups[0][2], pid)
    assert faces.refresh_suggestions(lib) == 0
    assert len(lib.search("@레나")) == 2
    assert lib.persons()[0][1:] == ("레나", 2)
