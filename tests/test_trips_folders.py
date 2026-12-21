"""Trips, offline place names, people folders and organizing photos with several people."""
import os
from types import SimpleNamespace as P

import pytest

from photo_organizer import library as L


def library_version():
    return L.SCHEMA_VERSION
from photo_organizer import organize, places, trips


def ph(i, when, lat=None, lon=None, path=""):
    return P(id=i, taken_at=when, lat=lat, lon=lon, path=path, filename=os.path.basename(path) or f"{i}.jpg")


SEOUL = (37.5665, 126.9780)
JEJU = (33.4996, 126.5312)
OSAKA = (34.6937, 135.5023)
KYOTO = (35.0116, 135.7681)


def daily_home(days, start_month="2024-04"):
    return [ph(1000 + d, f"{start_month}-{d:02d} 12:00:00", *SEOUL) for d in range(1, days + 1)]


def test_place_names_offline():
    idx = places.index()
    assert idx.lookup(*JEJU).name == "제주"
    assert idx.lookup(*SEOUL).name == "서울"
    osaka = idx.lookup(*OSAKA)
    assert osaka.name == "오사카" and osaka.country_name == "일본"
    ocean = idx.lookup(10.0, -140.0)  # middle of the Pacific
    assert ocean.name


def test_trips_found_and_named():
    photos = daily_home(28)
    photos += [ph(1, "2024-05-01 10:00:00", *JEJU), ph(2, "2024-05-01 15:00:00", *JEJU),
               ph(3, "2024-05-02 09:00:00"),  # camera photo without location, during the trip
               ph(4, "2024-05-02 18:00:00", *JEJU)]
    photos += [ph(10 + i, f"2024-06-1{i} 12:00:00", *(OSAKA if i < 3 else KYOTO)) for i in range(5)]
    photos += [ph(30, "2024-05-03 20:00:00", *SEOUL)]  # back home
    photos += [ph(31, "2024-05-03 21:00:00")]  # at home, no location: not part of the trip
    found = trips.find_trips(photos)
    assert [t.key for t in found] == ["2024-06-10", "2024-05-01"]
    jeju, japan = found[1], found[0]
    assert jeju.photo_ids == [1, 2, 3, 4] and jeju.auto_name == "제주" and not jeju.abroad
    assert japan.abroad and japan.auto_name == "일본 오사카·교토"
    assert japan.folder_name == "2024-06-10~06-14 일본 오사카·교토"
    named = trips.find_trips(photos, names={"2024-05-01": "가족 여행"})
    assert named[1].title == "가족 여행"


def test_long_gap_splits_trips_and_min_photos():
    photos = daily_home(20)
    photos += [ph(1, "2024-05-01 10:00:00", *JEJU), ph(2, "2024-05-01 11:00:00", *JEJU),
               ph(3, "2024-05-01 12:00:00", *JEJU),
               ph(4, "2024-05-10 12:00:00", *JEJU), ph(5, "2024-05-10 13:00:00", *JEJU)]  # 9 days later
    found = trips.find_trips(photos)
    assert [t.photo_ids for t in found] == [[1, 2, 3]]  # the second run has 2 photos: too few
    assert len(trips.find_trips(photos, min_photos=2)) == 2


def test_no_locations_no_trips():
    assert trips.find_trips([ph(1, "2024-01-01 10:00:00"), ph(2, "2024-01-02 10:00:00")]) == []


def test_person_folders(tmp_path):
    lib = L.Library(str(tmp_path / "x.db"))
    a, b, c = lib.person_id("엄마"), lib.person_id("김대리"), lib.person_id("이과장")
    lib.set_person_folder([a], "가족")
    lib.set_person_folder([b, c], " 회사 > 영업팀 ")
    assert lib.person_folders() == ["가족", "회사", "회사/영업팀"]
    lib.rename_person_folder("회사", "직장")
    assert {r[1]: r[3] for r in lib.person_rows()} == {"엄마": "가족", "김대리": "직장/영업팀", "이과장": "직장/영업팀"}
    lib.rename_person_folder("직장", "")  # ungroup one level: sub-folders stay
    assert {r[1]: r[3] for r in lib.person_rows()}["김대리"] == "영업팀"
    assert L.clean_folder("a\\\\b>c / ") == "a/b/c"
    lib.set_trip_name("2024-05-01", "  제주   여행 ")
    assert lib.trip_names() == {"2024-05-01": "제주 여행"}
    lib.set_trip_name("2024-05-01", "")
    assert lib.trip_names() == {}


def _files(tmp_path, names):
    src = tmp_path / "src"
    src.mkdir()
    out = []
    for i, n in enumerate(names, 1):
        f = src / n
        f.write_bytes(n.encode() * 50)
        out.append(ph(i, "2024-01-01", path=str(f)))
    return out


@pytest.mark.parametrize("mode", ["copy", "move"])
def test_person_plan_with_folders_and_shared_photo(tmp_path, mode):
    a, b, both = _files(tmp_path, ["a.jpg", "b.jpg", "both.jpg"])
    target = str(tmp_path / "out")
    plan = organize.plan_by_person({"엄마": [a, both], "아빠": [b, both]}, target, {"엄마": "가족", "아빠": "가족"})
    rel = sorted(os.path.relpath(it.dst, target) for it in plan)
    assert rel == sorted([os.path.join("가족", "엄마", "a.jpg"), os.path.join("가족", "엄마", "both.jpg"),
                          os.path.join("가족", "아빠", "b.jpg"), os.path.join("가족", "아빠", "both.jpg")])
    assert sum(it.is_extra_copy for it in plan) == 1
    res = organize.execute(plan, mode)
    assert len(res.done) == 4 and not res.skipped and not res.failed
    for it in plan:
        assert os.path.exists(it.dst)
    assert os.path.exists(both.path) == (mode == "copy")


def test_person_plan_together_folder(tmp_path):
    a, both = _files(tmp_path, ["a.jpg", "both.jpg"])
    target = str(tmp_path / "out")
    plan = organize.plan_by_person({"엄마": [a, both], "아빠": [both]}, target, shared=organize.SHARED_TOGETHER)
    rel = sorted(os.path.relpath(it.dst, target) for it in plan)
    assert rel == sorted([os.path.join("엄마", "a.jpg"), os.path.join(organize.TOGETHER_FOLDER, "both.jpg")])


def test_trip_plan(tmp_path):
    a, b = _files(tmp_path, ["a.jpg", "b.jpg"])
    trip = trips.Trip(key="2024-05-01", start="2024-05-01 10:00:00", end="2024-05-03 10:00:00",
                      photo_ids=[1, 2], auto_name="제주")
    plan = organize.plan_by_trip([trip], {1: a, 2: b}, str(tmp_path / "out"))
    assert {os.path.relpath(it.dst, str(tmp_path / "out")) for it in plan} == {
        os.path.join("2024-05-01~05-03 제주", "a.jpg"), os.path.join("2024-05-01~05-03 제주", "b.jpg")}


def test_schema_upgrade_from_v3(tmp_path):
    import sqlite3
    db = str(tmp_path / "old.db")
    lib = L.Library(db)
    lib.person_id("엄마")
    lib.close() if hasattr(lib, "close") else None
    con = sqlite3.connect(db)
    con.execute("PRAGMA user_version=3")
    con.execute("DROP TABLE trip_names")
    con.execute("ALTER TABLE persons DROP COLUMN folder")
    con.commit()
    con.close()
    lib = L.Library(db)
    assert lib.q("PRAGMA user_version")[0][0] == library_version()
    assert lib.person_rows()[0][3] == ""


def test_main_window_flow(tmp_path, monkeypatch):
    """Drop zone with no folders, status bar progress with a stop button, theme colors, trips in the list."""
    tk = pytest.importorskip("tkinter")
    monkeypatch.setenv("ORGANIZING_PHOTO_HOME", str(tmp_path / "home"))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        from photo_organizer import app as A
        from photo_organizer import ui_theme
        app = A.App(root, db_file=tmp_path / "lib.db")
        root.update()
        assert app.grid.empty_click is not None  # no folders yet: the photo area is a drop zone
        assert ui_theme.state["theme"]  # a theme was loaded (sun-valley when sv-ttk is installed)
        app.job_progress("scan", 3, 10)
        root.update()
        assert app.job_bar.winfo_ismapped() and app.stop_btn.winfo_ismapped()
        app.busy["scan"] = True
        app.stop_job()
        assert app.stop_flags["scan"] is True
        app.busy["scan"] = False
        app.job_done("scan")
        root.update()
        assert not app.job_bar.winfo_ismapped()
        app.add_tags([], ["바다"])
        assert app.settings["recent_tags"][0] == "바다"
        assert app.tree.exists("trips")
    finally:
        root.destroy()
