"""What the new main screen asks for, answered from the photo library. No UI code here."""
from __future__ import annotations

import datetime as dt
import os
import queue
import sys
import threading
import time
from typing import Callable, Optional

from .. import paths, scanner, tagsync, thumbs, trash
from .. import trips as trips_mod
from ..library import Library, clean_tag
from ..search import Query

WEEKDAYS = "월화수목금토일"
PREVIEW_SIDE = 2000


def day_title(day: str) -> str:
    try:
        d = dt.date.fromisoformat(day)
    except ValueError:
        return "날짜 없음"
    return f"{d.year}년 {d.month}월 {d.day}일 ({WEEKDAYS[d.weekday()]})"


def trip_title(trip) -> str:
    a, b = trip.start[:10], trip.end[:10]
    try:
        da, db = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
        if a == b:
            when = f"{da.year}년 {da.month}월 {da.day}일"
        elif da.year == db.year and da.month == db.month:
            when = f"{da.year}년 {da.month}월 {da.day}일~{db.day}일"
        elif da.year == db.year:
            when = f"{da.year}년 {da.month}월 {da.day}일~{db.month}월 {db.day}일"
        else:
            when = f"{trip.date_range}"
    except ValueError:
        when = trip.date_range
    return f"{when} · {trip.title}" if trip.title else when


class Backend:
    """Thread-safe: the screen's requests come from several server threads."""

    def __init__(self, lib: Library, settings: dict, cache_dir=None,
                 open_classic: Optional[Callable[[str], None]] = None,
                 pick_folder: Optional[Callable[[], Optional[str]]] = None,
                 reveal: Optional[Callable[[str], None]] = None):
        self.lib = lib
        self.settings = settings
        self.cache_dir = cache_dir or paths.cache_dir()
        self.open_classic_cb = open_classic
        self.pick_folder_cb = pick_folder
        self.reveal_cb = reveal
        self._lock = threading.RLock()
        self.rev = 0            # bumps whenever the photo list may have changed
        self.task = ""          # one line for the status pill
        self.progress: Optional[float] = None
        self.busy: dict[str, bool] = {}
        self.stop_flags: dict[str, bool] = {}
        self._trips_key = None
        self._trips: list = []
        self._tag_q: "queue.Queue[list[int]]" = queue.Queue()
        threading.Thread(target=self._tag_writer, daemon=True).start()

    # ------------------------------------------------------------------ small helpers
    def _changed(self):
        with self._lock:
            self.rev += 1

    def _set_task(self, text: str, progress: Optional[float] = None):
        self.task, self.progress = text, progress

    def trash_folder(self) -> str:
        return self.settings.get("trash_folder") or trash.default_folder()

    def trips(self) -> list:
        stamp = self.lib.q("SELECT COUNT(*), MAX(id), SUM(lat IS NOT NULL), MAX(mtime) FROM photos WHERE missing=0")[0]
        names = self.lib.trip_names()
        gap = float(self.settings.get("trip_gap_hours", trips_mod.GAP_HOURS))
        home_km = float(self.settings.get("trip_home_km", trips_mod.HOME_KM))
        key = (tuple(stamp), tuple(sorted(names.items())), gap, home_km)
        with self._lock:
            if self._trips_key != key:
                try:
                    found = trips_mod.find_trips(self.lib.located_photos(), gap_hours=gap, home_km=home_km, names=names)
                except Exception as e:  # trips never break the screen
                    print("trips:", e, file=sys.stderr)
                    found = []
                self._trips_key, self._trips = key, found
            return self._trips

    # ------------------------------------------------------------------ screen data
    def init(self) -> dict:
        from .. import __version__
        roots = []
        for rid, path in self.lib.roots():
            n = self.lib.q("SELECT COUNT(*) FROM photos WHERE root_id=? AND missing=0", (rid,))[0][0]
            roots.append({"id": rid, "path": path, "count": n})
        persons = self.lib.person_rows()
        to_name = self.lib.q("SELECT COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id"
                             " WHERE p.missing=0 AND f.person_id IS NULL AND f.status='none'")[0][0]
        suggestions = self.lib.q("SELECT COUNT(DISTINCT pl.photo_id) FROM photo_labels pl JOIN photos p ON p.id=pl.photo_id"
                                 " WHERE p.missing=0 AND pl.status='suggested'")[0][0]
        return {
            "version": __version__,
            "roots": roots,
            "counts": {
                "all": self.lib.count_photos(),
                "trash": self.lib.trash_count(),
                "people": len(persons),
                "faces_to_name": to_name,
                "trips": len(self.trips()),
                "suggestions": suggestions,
            },
            "persons": [{"name": n, "count": c, "folder": f} for _, n, c, f in persons],
            "trips": [{"key": t.key, "title": t.title or t.date_range, "when": t.date_range, "count": len(t.photo_ids)}
                      for t in self.trips()[:8]],
            "tags": [{"name": n, "count": c} for n, c in sorted(self.lib.tag_counts(), key=lambda x: -x[1])[:12]],
            "confirm_delete": bool(self.settings.get("confirm_delete", True)),
            "trash_folder": self.trash_folder(),
            "rev": self.rev,
        }

    def photos(self, chips: list, sort: str = "taken_desc") -> dict:
        """The photo list for the screen, grouped into trips and days.

        chips: [{"kind": "person"|"tag"|"date"|"text"|"folder"|"trip"|"place", "value": ...}]
        Returns ids in order and groups [{title, sub, start, count}] over them.
        """
        t0 = time.perf_counter()
        q = Query()
        root_id = None
        only: Optional[set] = None
        trip_list = self.trips()
        for c in chips or []:
            kind, value = c.get("kind"), str(c.get("value", "")).strip()
            if not value:
                continue
            if kind == "person":
                q.persons.append(value)
            elif kind == "tag":
                q.tags.append(value)
            elif kind == "date":
                q.dates.append(value)
            elif kind == "folder":
                try:
                    root_id = int(value)
                except ValueError:
                    pass
            elif kind == "trip":
                trip = next((t for t in trip_list if t.key == value), None)
                ids = set(trip.photo_ids) if trip else set()
                only = ids if only is None else only & ids
            elif kind == "location":
                q.location = value == "yes"
            else:
                q.terms.append(value)
        if sort not in ("taken_desc", "taken_asc"):
            sort = "taken_desc"
        ids = self.lib.search(q, sort=sort, root_id=root_id, ids=only)
        days = {}
        for chunk in range(0, len(ids), 900):
            part = ids[chunk:chunk + 900]
            marks = ",".join("?" * len(part))
            for r in self.lib.q(f"SELECT id, substr(COALESCE(taken_at,''),1,10) FROM photos WHERE id IN ({marks})", part):
                days[r[0]] = r[1]
        trip_of = {}
        for t in trip_list:
            for pid in t.photo_ids:
                trip_of[pid] = t
        groups = []
        cur_key = None
        for i, pid in enumerate(ids):
            t = trip_of.get(pid)
            day = days.get(pid, "")
            key = ("trip", t.key) if t else ("day", day)
            if key != cur_key:
                if t:
                    groups.append({"title": trip_title(t), "sub": "여행", "start": i, "count": 0, "trip": t.key})
                else:
                    groups.append({"title": day_title(day) if day else "날짜 없음", "sub": "", "start": i, "count": 0})
                cur_key = key
            groups[-1]["count"] += 1
        return {"ids": ids, "groups": groups, "ms": round((time.perf_counter() - t0) * 1000), "rev": self.rev}

    def info(self, pid: int) -> dict:
        p = self.lib.get_photo(int(pid))
        if not p:
            return {"missing": True}
        sugg = [{"id": lid, "name": name} for lid, name, _ in self.lib.suggestions_for(p.id)]
        trip = next((t for t in self.trips() if p.id in t.photo_ids), None)
        return {
            "id": p.id, "filename": p.filename, "folder": p.folder, "path": p.path,
            "taken_at": p.taken_at or "", "when": self._when(p.taken_at),
            "camera": p.camera or "", "size": p.size, "width": p.width, "height": p.height,
            "has_location": p.lat is not None, "trip": trip_title(trip) if trip else "",
            "tags": self.lib.tags_of(p.id), "persons": self.lib.persons_in_photo(p.id), "suggestions": sugg,
        }

    @staticmethod
    def _when(taken: str) -> str:
        if not taken:
            return "날짜 모름"
        try:
            t = dt.datetime.fromisoformat(taken.replace("T", " ")[:19])
        except ValueError:
            return taken
        ampm = "오전" if t.hour < 12 else "오후"
        h = t.hour % 12 or 12
        return f"{t.year}년 {t.month}월 {t.day}일 {ampm} {h}:{t.minute:02d}"

    def info_many(self, ids: list) -> dict:
        ids = [int(i) for i in ids][:20000]
        counts: dict[str, int] = {}
        for chunk in range(0, len(ids), 900):
            part = ids[chunk:chunk + 900]
            marks = ",".join("?" * len(part))
            for name, n in self.lib.q(
                    f"SELECT t.name, COUNT(*) FROM photo_tags pt JOIN tags t ON t.id=pt.tag_id"
                    f" WHERE pt.photo_id IN ({marks}) GROUP BY t.name", part):
                counts[name] = counts.get(name, 0) + n
        tags = sorted(({"name": k, "count": v} for k, v in counts.items()), key=lambda x: (-x["count"], x["name"]))
        return {"count": len(ids), "tags": tags}

    def hints(self, text: str) -> list:
        """Suggestions while typing in the search box."""
        text = (text or "").strip()
        out = []
        low = text.lower()
        for _, name, n, _f in self.lib.person_rows():
            if not text or low in name.lower():
                out.append({"kind": "person", "value": name, "label": name, "sub": f"사람 · {n:,}장"})
        for name, n in self.lib.tag_counts():
            if not text or low in name.lower():
                out.append({"kind": "tag", "value": name, "label": name, "sub": f"태그 · {n:,}장"})
        for t in self.trips():
            if text and (low in t.title.lower() or low in t.date_range):
                out.append({"kind": "trip", "value": t.key, "label": t.title or t.date_range,
                            "sub": f"여행 · {t.date_range} · {len(t.photo_ids):,}장"})
        for rid, path in self.lib.roots():
            if text and low in path.lower():
                out.append({"kind": "folder", "value": str(rid), "label": os.path.basename(path.rstrip("\\/")) or path,
                            "sub": f"폴더 · {path}"})
        if text:
            import re
            if re.match(r"^(19|20)\d{2}(-\d{1,2}(-\d{1,2})?)?$", text):
                parts = text.split("-")
                norm = "-".join([parts[0]] + [p.zfill(2) for p in parts[1:]])
                out.insert(0, {"kind": "date", "value": norm, "label": norm, "sub": "날짜"})
            out.append({"kind": "text", "value": text, "label": text, "sub": "파일 이름이나 태그에 들어 있는 글자"})
        return out[:12]

    def tag_names(self, text: str) -> list:
        low = (text or "").strip().lower()
        names = self.lib.all_tag_names()
        return [n for n in names if low in n.lower()][:10] if low else names[:10]

    # ------------------------------------------------------------------ changes
    def add_tags(self, ids: list, names: list) -> dict:
        ids = [int(i) for i in ids]
        names = [clean_tag(n) for n in names if clean_tag(n)]
        if not ids or not names:
            return {"ok": False}
        self.lib.add_tags(ids, names)
        recent = names + [t for t in self.settings.get("recent_tags", []) if t.lower() not in {n.lower() for n in names}]
        self.settings["recent_tags"] = recent[:12]
        paths.save_settings(self.settings)
        self._queue_tag_write(ids)
        self._changed()
        return {"ok": True}

    def remove_tags(self, ids: list, names: list) -> dict:
        ids = [int(i) for i in ids]
        self.lib.remove_tags(ids, names)
        self._queue_tag_write(ids)
        self._changed()
        return {"ok": True}

    def answer_suggestion(self, pid: int, label_id: int, yes: bool) -> dict:
        """A food or object suggestion: yes makes it an ordinary tag, no is remembered."""
        pid, label_id = int(pid), int(label_id)
        name = next((n for lid, n, _ in self.lib.suggestions_for(pid) if lid == label_id), None)
        self.lib.answer_labels([(pid, label_id)], "confirmed" if yes else "rejected")
        if yes and name:
            self.add_tags([pid], [name])
        self._changed()
        return {"ok": True}

    def recent_tags(self) -> list:
        return list(self.settings.get("recent_tags", []))[:8]

    def _queue_tag_write(self, ids):
        if self.settings.get("tag_storage", tagsync.DB_AND_FILE) == tagsync.DB_AND_FILE:
            self._tag_q.put(list(ids))

    def _tag_writer(self):
        while True:
            ids = self._tag_q.get()
            time.sleep(0.3)
            while True:
                try:
                    ids += self._tag_q.get_nowait()
                except queue.Empty:
                    break
            ids = list(dict.fromkeys(ids))
            self.busy["tags"] = True
            try:
                written, failed = tagsync.write_files(
                    self.lib, ids, progress=lambda i, n: self._set_task(f"파일에 태그 쓰는 중 {i}/{n}", i / max(n, 1)))
                self._set_task(f"파일에 태그 씀: {written}장" + (f", 못 씀 {len(failed)}장" if failed else ""))
            except Exception as e:
                self._set_task(f"파일에 태그를 쓰지 못했어요: {e}")
            finally:
                self.busy["tags"] = False

    def delete(self, ids: list, no_more_asking: bool = False) -> dict:
        """Move photos to the 삭제함. Never erases a file."""
        if self.busy.get("trash"):
            return {"ok": False, "error": "이미 옮기는 중이에요."}
        folder = self.trash_folder()
        problem = trash.folder_problem(folder)
        if problem:
            return {"ok": False, "error": problem}
        if no_more_asking:
            self.settings["confirm_delete"] = False
            paths.save_settings(self.settings)
        photos = self.lib.get_photos([int(i) for i in ids])
        self.busy["trash"] = True
        try:
            res = trash.delete(self.lib, photos, folder,
                               progress=lambda i, n: self._set_task(f"삭제함으로 옮기는 중 {i}/{n}", i / max(n, 1)))
        finally:
            self.busy["trash"] = False
        moved = [it.photo_id for it in res.done]
        problems = [{"name": os.path.basename(it.src), "why": why} for it, why in res.failed + res.skipped]
        self._set_task(f"삭제함으로 옮김: {len(moved):,}장" + (f", 못 옮김 {len(problems)}장" if problems else ""))
        self._changed()
        return {"ok": True, "moved": moved, "problems": problems[:20], "problem_count": len(problems), "folder": folder}

    # ------------------------------------------------------------------ folders and scanning
    def add_folder(self) -> dict:
        if not self.pick_folder_cb:
            return {"ok": False}
        path = self.pick_folder_cb()
        if not path:
            return {"ok": False}
        return self.add_paths([path])

    def add_paths(self, given: list) -> dict:
        added, skipped = [], []
        for p in given:
            p = os.path.abspath(str(p))
            if os.path.isfile(p):
                p = os.path.dirname(p)  # a dropped photo means its folder
            if not os.path.isdir(p):
                skipped.append(p)
                continue
            if os.path.normcase(p) == os.path.normcase(os.path.splitdrive(p)[0] + os.sep):
                skipped.append(p)  # a whole drive: too much, and system folders
                continue
            self.lib.add_root(p)
            added.append(p)
        if added:
            self._changed()
            self.rescan()
        return {"ok": bool(added), "added": added, "skipped": skipped}

    def rescan(self) -> dict:
        if self.busy.get("scan"):
            return {"ok": False}
        self.busy["scan"] = True
        self.stop_flags["scan"] = False
        threading.Thread(target=self._scan, daemon=True).start()
        return {"ok": True}

    def stop(self) -> dict:
        for k in list(self.busy):
            self.stop_flags[k] = True
        return {"ok": True}

    def _scan(self):
        new_total = changed_total = 0
        skip = [self.trash_folder()]
        last = time.time()
        try:
            for rid, root in self.lib.roots():
                if self.stop_flags.get("scan"):
                    break
                if not os.path.isdir(root):
                    continue
                self._set_task(f"사진 찾는 중: {root}")
                known = self.lib.known_files(rid)
                present = list(scanner.iter_photo_files(root, skip=skip))
                present_set = set(present)
                gone = [v[0] for k, v in known.items() if k not in present_set]
                if gone:
                    self.lib.mark_missing(gone)
                todo = []
                for path in present:
                    k = known.get(path)
                    if k:
                        try:
                            st = os.stat(path)
                        except OSError:
                            continue
                        if k[1] == st.st_size and abs((k[2] or 0) - st.st_mtime) < 1:
                            continue
                    todo.append(path)
                for i, path in enumerate(todo, 1):
                    if self.stop_flags.get("scan"):
                        break
                    try:
                        info = scanner.scan_file(path)
                    except Exception:
                        continue
                    _, is_new = self.lib.upsert_photo(info, rid)
                    new_total += is_new
                    changed_total += not is_new
                    if i % 25 == 0 or i == len(todo):
                        self._set_task(f"사진 읽는 중 {i:,}/{len(todo):,}", i / max(len(todo), 1))
                        if time.time() - last > 2:
                            last = time.time()
                            self._changed()
            head = "멈춤" if self.stop_flags.get("scan") else "다 찾았어요"
            self._set_task(f"{head}: 새 사진 {new_total:,}장" + (f", 바뀐 사진 {changed_total:,}장" if changed_total else ""))
        except Exception as e:
            self._set_task(f"사진을 찾다가 멈췄어요: {e}")
        finally:
            self.busy["scan"] = False
            self._changed()

    def status(self) -> dict:
        return {"rev": self.rev, "task": self.task, "progress": self.progress,
                "busy": [k for k, v in self.busy.items() if v]}

    # ------------------------------------------------------------------ files for the screen
    def thumb_file(self, pid: int) -> Optional[str]:
        p = self.lib.get_photo(int(pid))
        if not p:
            return None
        out = thumbs.make_thumb(self.cache_dir, p.path, p.size, p.mtime)
        return str(out) if out else None

    def preview_bytes(self, pid: int) -> Optional[bytes]:
        import io
        p = self.lib.get_photo(int(pid))
        if not p:
            return None
        im = thumbs.load_preview(p.path, PREVIEW_SIDE)
        if im is None:
            return None
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=88)
        return buf.getvalue()

    # ------------------------------------------------------------------ hand-offs
    def reveal(self, pid: int) -> dict:
        p = self.lib.get_photo(int(pid))
        if p and self.reveal_cb:
            self.reveal_cb(p.path)
        return {"ok": bool(p)}

    def open_classic(self, where: str = "") -> dict:
        if self.open_classic_cb:
            self.open_classic_cb(where or "")
            return {"ok": True}
        return {"ok": False}
