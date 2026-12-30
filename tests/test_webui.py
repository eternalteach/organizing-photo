"""The new main screen: backend answers, grouping into trips and days, tags, 삭제함, and the local server's
protections (token, Host check, POST-only API, no file outside the screen's folder)."""
import http.client
import json
import os
import time

import pytest
from PIL import Image

from photo_organizer.library import Library
from photo_organizer.webui import server as ui_server
from photo_organizer.webui.backend import Backend, day_title


def photo(path, when, color=(200, 40, 40), lat=None, lon=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0x9003] = when
    if lat is not None:
        g = ex.get_ifd(0x8825)
        def dms(v):
            v = abs(v); d = int(v); m = int((v - d) * 60); s = ((v - d) * 60 - m) * 60
            return (float(d), float(m), round(s, 2))
        g[1] = "N"; g[2] = dms(lat); g[3] = "E"; g[4] = dms(lon)
    Image.new("RGB", (64, 48), color).save(path, "JPEG", exif=ex)
    return path


SEOUL = (37.5665, 126.978)
JEJU = (33.4996, 126.5312)


@pytest.fixture
def lib_dir(tmp_path):
    root = tmp_path / "photos"
    for d in range(1, 15):  # home: Seoul, every day
        photo(str(root / f"home_{d:02d}.jpg"), f"2024:04:{d:02d} 12:00:00", (90, 110, 140), *SEOUL)
    for i, day in enumerate((1, 1, 2, 3)):
        photo(str(root / f"jeju_{i}.jpg"), f"2024:05:0{day} 1{i}:00:00", (40, 140, 120), *JEJU)
    return tmp_path


def make_backend(tmp_path):
    lib = Library(tmp_path / "lib.db")
    settings = {"tag_storage": "db_only", "trash_folder": str(tmp_path / "trash")}
    b = Backend(lib, settings, cache_dir=tmp_path / "thumbs")
    b.add_paths([str(tmp_path / "photos")])
    for _ in range(200):
        if not b.busy.get("scan"):
            break
        time.sleep(0.05)
    return b


def test_photos_grouped_by_trip_and_day(lib_dir):
    b = make_backend(lib_dir)
    res = b.photos([])
    assert len(res["ids"]) == 18
    titles = [g["title"] for g in res["groups"]]
    assert titles[0].startswith("2024년 5월 1일~3일") and "제주" in titles[0]
    assert res["groups"][0]["count"] == 4 and res["groups"][0]["trip"]
    assert titles[1] == day_title("2024-04-14")
    assert sum(g["count"] for g in res["groups"]) == 18
    # groups cover the list in order with no gaps
    pos = 0
    for g in res["groups"]:
        assert g["start"] == pos
        pos += g["count"]
    old_first = b.photos([], sort="taken_asc")["groups"][0]["title"]
    assert old_first == day_title("2024-04-01")


def test_search_chips(lib_dir):
    b = make_backend(lib_dir)
    ids = b.photos([])["ids"]
    b.add_tags(ids[:3], ["바다", "가족"])
    assert len(b.photos([{"kind": "tag", "value": "바다"}])["ids"]) == 3
    assert len(b.photos([{"kind": "date", "value": "2024-04"}])["ids"]) == 14
    trip = b.init()["trips"][0]
    assert len(b.photos([{"kind": "trip", "value": trip["key"]}])["ids"]) == 4
    assert len(b.photos([{"kind": "text", "value": "jeju"}])["ids"]) == 4
    kinds = {(h["kind"], h["value"]) for h in b.hints("바")}
    assert ("tag", "바다") in kinds and ("text", "바") in kinds
    assert b.hints("2024-5")[0] == {"kind": "date", "value": "2024-05", "label": "2024-05", "sub": "날짜"}
    assert any(h["kind"] == "trip" for h in b.hints("제주"))


def test_tags_info_and_recent(lib_dir):
    b = make_backend(lib_dir)
    ids = b.photos([])["ids"]
    rev = b.rev
    b.add_tags(ids[:2], ["가족"])
    assert b.rev > rev
    info = b.info(ids[0])
    assert info["tags"] == ["가족"] and info["trip"] and info["when"].startswith("2024년 5월")
    many = b.info_many(ids[:3])
    assert many["count"] == 3 and many["tags"] == [{"name": "가족", "count": 2}]
    assert b.tag_names("가") == ["가족"]
    b.remove_tags(ids[:2], ["가족"])
    assert b.info(ids[0])["tags"] == []
    assert b.recent_tags()[0] == "가족"


def test_delete_moves_to_trash_and_never_erases(lib_dir):
    b = make_backend(lib_dir)
    ids = b.photos([])["ids"]
    target = b.lib.get_photo(ids[0])
    res = b.delete([ids[0]], no_more_asking=True)
    assert res["ok"] and res["moved"] == [ids[0]]
    assert not os.path.exists(target.path)
    assert os.path.exists(os.path.join(lib_dir, "trash", target.filename))
    assert ids[0] not in b.photos([])["ids"]
    assert b.init()["counts"]["trash"] == 1
    assert b.settings["confirm_delete"] is False


def test_add_paths_takes_a_photos_folder_and_refuses_a_drive(lib_dir, tmp_path):
    b = Backend(Library(tmp_path / "x.db"), {"tag_storage": "db_only"}, cache_dir=tmp_path / "t")
    one = os.path.join(lib_dir, "photos", "jeju_0.jpg")
    res = b.add_paths([one, os.path.abspath(os.sep), str(tmp_path / "nope")])
    assert res["added"] == [os.path.dirname(one)]
    assert len(res["skipped"]) == 2


@pytest.fixture
def running(lib_dir):
    b = make_backend(lib_dir)
    srv = ui_server.UIServer(b).start()
    yield b, srv
    srv.stop()


def request(srv, method, path, body=None, headers=None, host=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{srv.port}"}
    h.update(headers or {})
    c.request(method, path, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, dict(r.getheaders()), data


def test_server_serves_page_api_and_thumbnails(running):
    b, srv = running
    tok = "/" + srv.token + "/"
    st, h, page = request(srv, "GET", tok)
    assert st == 200 and b"app.js" in page and "default-src 'self'" in h["Content-Security-Policy"]
    st, _, js = request(srv, "GET", tok + "static/app.js")
    assert st == 200 and b"api(" in js
    st, _, data = request(srv, "POST", tok + "api/photos", b'{"chips": []}', {"Content-Type": "application/json"})
    ids = json.loads(data)["ids"]
    assert st == 200 and len(ids) == 18
    st, h, img = request(srv, "GET", tok + f"t/{ids[0]}")
    assert st == 200 and img[:2] == b"\xff\xd8" and h["ETag"]
    st, _, _ = request(srv, "GET", tok + f"t/{ids[0]}", headers={"If-None-Match": h["ETag"]})
    assert st == 304
    st, _, img = request(srv, "GET", tok + f"p/{ids[0]}")
    assert st == 200 and img[:2] == b"\xff\xd8"


def test_server_refuses_without_token_host_or_json(running):
    b, srv = running
    tok = "/" + srv.token + "/"
    assert request(srv, "GET", "/")[0] == 404
    assert request(srv, "GET", "/wrong-token/")[0] == 404
    assert request(srv, "GET", tok, host="evil.example:80")[0] == 403  # DNS rebinding
    assert request(srv, "POST", tok + "api/photos", b"{}", {"Content-Type": "text/plain"})[0] == 415
    assert request(srv, "POST", tok + "api/not_a_call", b"{}", {"Content-Type": "application/json"})[0] == 404
    assert request(srv, "GET", tok + "api/photos")[0] == 404  # API is POST only
    for bad in ("static/../server.py", "static/..%2fserver.py", "static/.hidden", "t/../../lib.db", "t/abc"):
        assert request(srv, "GET", tok + bad)[0] == 404, bad
    st, _, data = request(srv, "POST", tok + "api/info", b'{"id": 999999}', {"Content-Type": "application/json"})
    assert st == 200 and json.loads(data) == {"missing": True}
    st, _, data = request(srv, "POST", tok + "api/info", b"[1]", {"Content-Type": "application/json"})
    assert st == 500


def test_classic_command_and_fallback():
    from photo_organizer.webui import window
    cmd = window.classic_command("people")
    assert "--classic" in cmd and cmd[-2:] == ["--open", "people"]
