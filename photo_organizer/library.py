"""SQLite storage for photos, tags, people and faces."""
from __future__ import annotations

import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from .faces import MODEL_ID
from .scanner import PhotoInfo
from .search import Query, parse_query

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS roots(id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS photos(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    root_id INTEGER,
    folder TEXT, filename TEXT,
    size INTEGER, mtime REAL,
    taken_at TEXT, taken_source TEXT,
    width INTEGER, height INTEGER,
    fingerprint TEXT,
    camera TEXT DEFAULT '',
    lat REAL, lon REAL,
    faces_done INTEGER DEFAULT 0,
    missing INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_photos_taken ON photos(taken_at);
CREATE INDEX IF NOT EXISTS ix_photos_fp ON photos(fingerprint);
CREATE INDEX IF NOT EXISTS ix_photos_root ON photos(root_id);
CREATE TABLE IF NOT EXISTS tags(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS photo_tags(
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY(photo_id, tag_id)
);
CREATE INDEX IF NOT EXISTS ix_photo_tags_tag ON photo_tags(tag_id);
CREATE TABLE IF NOT EXISTS persons(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL COLLATE NOCASE);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    x REAL, y REAL, w REAL, h REAL,
    score REAL,
    embedding BLOB,
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    status TEXT DEFAULT 'none'
);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
CREATE TABLE IF NOT EXISTS face_rejects(
    face_id INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    person_id INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    PRIMARY KEY(face_id, person_id)
);
"""

# Version of the database layout, kept in SQLite's user_version. To change the layout later, add a step
# here (old version -> SQL that brings it to the next one) and bump SCHEMA_VERSION. A database made by a
# newer version of the program is not opened, so it is never changed by an older one.
SCHEMA_VERSION = 6
MIGRATIONS: dict[int, str] = {
    0: "",  # databases from before versioning already have the version 1 layout
    # 1 -> 2: remember which face models made each embedding (this PC and the analysis server must match)
    1: f"ALTER TABLE faces ADD COLUMN model TEXT; UPDATE faces SET model='{MODEL_ID}';",
    # 2 -> 3: faces the user chose not to follow: status 'ignored', ignored = 'stranger' (someone they
    # don't know) or 'notface' (not a face); ignored_auto = 1 when it was hidden because it looks like one
    2: "ALTER TABLE faces ADD COLUMN ignored TEXT; "
       "ALTER TABLE faces ADD COLUMN ignored_auto INTEGER NOT NULL DEFAULT 0;",
    # 3 -> 4: people can be grouped into folders ("가족", "회사/영업팀"), and trips can get a name of the
    # user's own, kept under the trip's first day
    3: "ALTER TABLE persons ADD COLUMN folder TEXT NOT NULL DEFAULT ''; "
       "CREATE TABLE IF NOT EXISTS trip_names(day TEXT PRIMARY KEY, name TEXT NOT NULL);",
    # 4 -> 5: food and object names. vis_embed: one image embedding per photo (float16); labels: names the
    # user can add or hide; label_embed: the text embedding of each name; photo_labels: suggestions and the
    # user's answers ('suggested', 'confirmed', 'rejected')
    4: "CREATE TABLE IF NOT EXISTS vis_embed(photo_id INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,"
       " model TEXT NOT NULL, emb BLOB NOT NULL);"
       "CREATE TABLE IF NOT EXISTS labels(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL COLLATE NOCASE,"
       " kind TEXT NOT NULL, hint TEXT NOT NULL DEFAULT '', builtin INTEGER NOT NULL DEFAULT 0,"
       " enabled INTEGER NOT NULL DEFAULT 1);"
       "CREATE TABLE IF NOT EXISTS label_embed(label_id INTEGER PRIMARY KEY REFERENCES labels(id) ON DELETE CASCADE,"
       " model TEXT NOT NULL, prompts TEXT NOT NULL, emb BLOB NOT NULL);"
       "CREATE TABLE IF NOT EXISTS photo_labels(photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,"
       " label_id INTEGER NOT NULL REFERENCES labels(id) ON DELETE CASCADE, score REAL NOT NULL DEFAULT 0,"
       " status TEXT NOT NULL, PRIMARY KEY(photo_id, label_id));"
       "CREATE INDEX IF NOT EXISTS ix_photo_labels_label ON photo_labels(label_id, status);",
    # 5 -> 6: the 삭제함. Deleting a photo moves it to a trash folder; the row stays with missing=2,
    # deleted_from = where it was (so it can go back) and deleted_at = when
    5: "ALTER TABLE photos ADD COLUMN deleted_from TEXT; "
       "ALTER TABLE photos ADD COLUMN deleted_at TEXT;",
}

# photos.missing: 0 = there, 1 = not found at the last scan, 2 = moved to the 삭제함 by the user
TRASHED = 2


def clean_folder(folder: str) -> str:
    """'가족 > 친척', '가족\\친척' and ' 가족/친척/ ' all become '가족/친척'."""
    parts = []
    for raw in (folder or "").replace("\\", "/").replace(">", "/").split("/"):
        part = " ".join(raw.split())
        if part:
            parts.append(part[:60])
    return "/".join(parts)


def in_folder(folder: str, parent: str) -> bool:
    return folder == parent or folder.startswith(parent + "/")

STRANGER = "stranger"
NOT_FACE = "notface"


class NewerDatabaseError(Exception):
    pass


SORTS = {
    "taken_desc": "p.taken_at DESC, p.filename",
    "taken_asc": "p.taken_at ASC, p.filename",
    "name": "p.filename COLLATE NOCASE, p.folder",
    "folder": "p.folder COLLATE NOCASE, p.filename COLLATE NOCASE",
}


@dataclass
class Photo:
    id: int
    path: str
    folder: str
    filename: str
    size: int
    taken_at: str
    taken_source: str
    width: int
    height: int
    camera: str
    lat: Optional[float]
    lon: Optional[float]
    fingerprint: str
    mtime: float = 0.0


PHOTO_COLS = (
    "p.id, p.path, p.folder, p.filename, p.size, p.taken_at, p.taken_source, "
    "p.width, p.height, p.camera, p.lat, p.lon, p.fingerprint, p.mtime"
)


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


class Library:
    """Thread-safe wrapper: one connection guarded by a lock (sqlite work here is short)."""

    def __init__(self, db_file: str | os.PathLike):
        self.db_file = os.fspath(db_file)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(self.db_file, check_same_thread=False, timeout=30)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA foreign_keys=ON")
        # overwrite deleted data instead of leaving it in free pages (face data, removed tags)
        self._con.execute("PRAGMA secure_delete=ON")
        version = self._con.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            self._con.close()
            raise NewerDatabaseError(f"database version {version} is newer than this program ({SCHEMA_VERSION})")
        self._con.executescript(SCHEMA)
        while version < SCHEMA_VERSION:
            if MIGRATIONS[version]:
                self._migrate(MIGRATIONS[version])
            version += 1
            self._con.execute(f"PRAGMA user_version={int(version)}")
        self._con.commit()

    def _migrate(self, script: str) -> None:
        """Run one migration. A column it adds that is already there is left alone, so a step that was
        cut short (or a copy of a newer database marked older) can be finished."""
        for stmt in script.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            m = re.match(r"ALTER TABLE (\w+) ADD COLUMN (\w+)", stmt, re.I)
            if m and m.group(2).lower() in {
                    r[1].lower() for r in self._con.execute(f"PRAGMA table_info({m.group(1)})")}:
                continue
            self._con.execute(stmt)

    def close(self) -> None:
        with self._lock:
            self._con.close()

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self._con
                self._con.commit()
            except Exception:
                self._con.rollback()
                raise

    def q(self, sql: str, args: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._con.execute(sql, args).fetchall()

    # ------------------------------------------------------------------ roots
    def add_root(self, path: str) -> int:
        path = os.path.abspath(path)
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO roots(path) VALUES(?)", (path,))
            return c.execute("SELECT id FROM roots WHERE path=?", (path,)).fetchone()[0]

    def remove_root(self, root_id: int) -> None:
        """Forget a folder (its photos and their tags in the DB). Files are not touched."""
        with self.tx() as c:
            c.execute("DELETE FROM photos WHERE root_id=?", (root_id,))
            c.execute("DELETE FROM roots WHERE id=?", (root_id,))

    def roots(self) -> list[tuple[int, str]]:
        return [(r["id"], r["path"]) for r in self.q("SELECT id, path FROM roots ORDER BY path")]

    def root_for(self, path: str) -> Optional[int]:
        p = _norm(path)
        best = None
        for rid, rpath in self.roots():
            rp = _norm(rpath)
            if p == rp or p.startswith(rp.rstrip(os.sep) + os.sep):
                if best is None or len(rp) > best[1]:
                    best = (rid, len(rp))
        return best[0] if best else None

    # ------------------------------------------------------------------ photos
    def known_files(self, root_id: int) -> dict[str, tuple[int, int, float]]:
        rows = self.q("SELECT id, path, size, mtime FROM photos WHERE root_id=?", (root_id,))
        return {r["path"]: (r["id"], r["size"], r["mtime"]) for r in rows}

    def upsert_photo(self, info: PhotoInfo, root_id: Optional[int]) -> tuple[int, bool]:
        """Insert or update one photo. Returns (photo id, is_new).

        A new path whose fingerprint matches a photo marked missing is treated as
        the same photo moved: it keeps its tags and faces.
        """
        with self.tx() as c:
            row = c.execute("SELECT id, missing FROM photos WHERE path=?", (info.path,)).fetchone()
            if row and row["missing"] == TRASHED:  # a photo in the 삭제함 stays there
                return row["id"], False
            vals = (
                root_id, info.folder, info.filename, info.size, info.mtime, info.taken_at,
                info.taken_source, info.width, info.height, info.fingerprint, info.camera,
                info.lat, info.lon,
            )
            if row:
                c.execute(
                    "UPDATE photos SET root_id=?, folder=?, filename=?, size=?, mtime=?, taken_at=?,"
                    " taken_source=?, width=?, height=?, fingerprint=?, camera=?, lat=?, lon=?,"
                    " missing=0 WHERE id=?",
                    vals + (row["id"],),
                )
                pid, new = row["id"], False
            else:
                moved = c.execute(
                    "SELECT id FROM photos WHERE missing=1 AND fingerprint=? AND size=? LIMIT 1",
                    (info.fingerprint, info.size),
                ).fetchone()
                if moved:
                    c.execute(
                        "UPDATE photos SET path=?, root_id=?, folder=?, filename=?, size=?, mtime=?,"
                        " taken_at=?, taken_source=?, width=?, height=?, fingerprint=?, camera=?,"
                        " lat=?, lon=?, missing=0 WHERE id=?",
                        (info.path,) + vals[:] + (moved["id"],),
                    )
                    pid, new = moved["id"], False
                else:
                    cur = c.execute(
                        "INSERT INTO photos(root_id, folder, filename, size, mtime, taken_at,"
                        " taken_source, width, height, fingerprint, camera, lat, lon, path)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        vals + (info.path,),
                    )
                    pid, new = cur.lastrowid, True
            if info.file_tags:
                self._add_tags_tx(c, [pid], info.file_tags)
            return pid, new

    def mark_missing(self, photo_ids: Iterable[int]) -> None:
        ids = list(photo_ids)
        with self.tx() as c:
            c.executemany(f"UPDATE photos SET missing=1 WHERE id=? AND missing<>{TRASHED}", [(i,) for i in ids])

    def purge_missing(self) -> int:
        with self.tx() as c:
            return c.execute("DELETE FROM photos WHERE missing=1").rowcount

    def update_file_state(self, photo_id: int, path: str, size: int, mtime: float, fp: str) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE photos SET path=?, folder=?, filename=?, size=?, mtime=?, fingerprint=?,"
                " root_id=COALESCE(?, root_id) WHERE id=?",
                (path, os.path.dirname(path), os.path.basename(path), size, mtime, fp,
                 self.root_for(path), photo_id),
            )

    def clone_photo(self, src_id: int, new_path: str) -> Optional[int]:
        """Register a copy made by the program: same metadata, tags and faces."""
        new_path = os.path.abspath(new_path)
        root = self.root_for(new_path)
        st = os.stat(new_path)
        with self.tx() as c:
            if c.execute("SELECT 1 FROM photos WHERE path=?", (new_path,)).fetchone():
                return None
            cur = c.execute(
                "INSERT INTO photos(path, root_id, folder, filename, size, mtime, taken_at, taken_source,"
                " width, height, fingerprint, camera, lat, lon, faces_done)"
                " SELECT ?, ?, ?, ?, ?, ?, taken_at, taken_source, width, height, fingerprint, camera,"
                " lat, lon, faces_done FROM photos WHERE id=?",
                (new_path, root, os.path.dirname(new_path), os.path.basename(new_path), st.st_size,
                 st.st_mtime, src_id))
            nid = cur.lastrowid
            c.execute("INSERT INTO photo_tags(photo_id, tag_id) SELECT ?, tag_id FROM photo_tags WHERE photo_id=?",
                      (nid, src_id))
            c.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, status)"
                      " SELECT ?, x, y, w, h, score, embedding, person_id, status FROM faces WHERE photo_id=?",
                      (nid, src_id))
            return nid

    # ------------------------------------------------------------------ 삭제함
    def mark_trashed(self, photo_id: int, new_path: str) -> None:
        """The photo was moved to the 삭제함 at new_path. Its tags, faces and names stay with it."""
        new_path = os.path.abspath(new_path)
        with self.tx() as c:
            c.execute(
                "UPDATE photos SET deleted_from=path, deleted_at=datetime('now','localtime'), path=?, folder=?,"
                f" filename=?, missing={TRASHED} WHERE id=?",
                (new_path, os.path.dirname(new_path), os.path.basename(new_path), photo_id))

    def trashed(self) -> list[tuple[Photo, str, str]]:
        """(photo where it is now, where it came from, when it was deleted), newest first."""
        return [(Photo(*r[:14]), r[14] or "", r[15] or "") for r in self.q(
            f"SELECT {PHOTO_COLS}, p.deleted_from, p.deleted_at FROM photos p WHERE p.missing={TRASHED}"
            " ORDER BY p.deleted_at DESC, p.id DESC")]

    def trash_count(self) -> int:
        return self.q(f"SELECT COUNT(*) FROM photos WHERE missing={TRASHED}")[0][0]

    def mark_restored(self, photo_id: int, path: str) -> None:
        """The photo was moved back out of the 삭제함 to path."""
        path = os.path.abspath(path)
        with self.tx() as c:
            c.execute(
                "UPDATE photos SET path=?, folder=?, filename=?, root_id=COALESCE(?, root_id), missing=0,"
                " deleted_from=NULL, deleted_at=NULL WHERE id=?",
                (path, os.path.dirname(path), os.path.basename(path), self.root_for(path), photo_id))

    def forget_photos(self, photo_ids: Iterable[int]) -> None:
        """Take photos out of the program's list (tags and faces too). Files are not touched."""
        with self.tx() as c:
            c.executemany("DELETE FROM photos WHERE id=?", [(i,) for i in photo_ids])

    def get_photo(self, photo_id: int) -> Optional[Photo]:
        rows = self.q(f"SELECT {PHOTO_COLS} FROM photos p WHERE p.id=?", (photo_id,))
        return Photo(*rows[0]) if rows else None

    def get_photos(self, ids: Sequence[int]) -> list[Photo]:
        out = []
        for chunk in _chunks(list(ids), 500):
            marks = ",".join("?" * len(chunk))
            out += [Photo(*r) for r in self.q(f"SELECT {PHOTO_COLS} FROM photos p WHERE p.id IN ({marks})", chunk)]
        order = {pid: i for i, pid in enumerate(ids)}
        out.sort(key=lambda p: order.get(p.id, 0))
        return out

    def count_photos(self) -> int:
        return self.q("SELECT COUNT(*) FROM photos WHERE missing=0")[0][0]

    # ------------------------------------------------------------------ search
    def search(self, query: str | Query = "", sort: str = "taken_desc", root_id: Optional[int] = None,
               tag: Optional[str] = None, untagged: bool = False, person: Optional[str] = None,
               camera: Optional[str] = None, month: Optional[str] = None,
               has_location: Optional[bool] = None, person_folder: Optional[str] = None,
               ids: Optional[Iterable[int]] = None) -> list[int]:
        q = parse_query(query) if isinstance(query, str) else query
        where, args = ["p.missing=0"], []

        def has_tag(name: str) -> str:
            args.append(name)
            return ("EXISTS(SELECT 1 FROM photo_tags pt JOIN tags t ON t.id=pt.tag_id"
                    " WHERE pt.photo_id=p.id AND t.name=? COLLATE NOCASE)")

        def has_person(name: str) -> str:
            args.append(name)
            return ("EXISTS(SELECT 1 FROM faces f JOIN persons ps ON ps.id=f.person_id"
                    " WHERE f.photo_id=p.id AND f.status='confirmed' AND ps.name=? COLLATE NOCASE)")

        for term in q.terms:
            where.append("(" + has_tag(term) + " OR p.filename LIKE ? ESCAPE '\\')")
            args.append("%" + _like_escape(term) + "%")
        for t in q.tags:
            where.append(has_tag(t))
        for t in q.exclude:
            where.append("NOT " + has_tag(t))
        for name in q.persons:
            where.append(has_person(name))
        for d in q.dates:
            where.append("p.taken_at LIKE ?")
            args.append(d + "%")
        if q.location is not None:
            where.append("p.lat IS NOT NULL" if q.location else "p.lat IS NULL")
        if root_id is not None:
            where.append("p.root_id=?")
            args.append(root_id)
        if tag:
            where.append(has_tag(tag))
        if person:
            where.append(has_person(person))
        if untagged:
            where.append("NOT EXISTS(SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id)")
        if camera is not None:
            where.append("COALESCE(p.camera,'')=?")
            args.append(camera)
        if month:
            where.append("p.taken_at LIKE ?")
            args.append(month + "%")
        if has_location is not None:
            where.append("p.lat IS NOT NULL" if has_location else "p.lat IS NULL")
        if person_folder is not None:
            args.extend([person_folder, _like_escape(person_folder) + "/%"])
            where.append("EXISTS(SELECT 1 FROM faces f JOIN persons ps ON ps.id=f.person_id"
                         " WHERE f.photo_id=p.id AND f.status='confirmed'"
                         " AND (ps.folder=? OR ps.folder LIKE ? ESCAPE '\\'))")
        order = SORTS.get(sort, SORTS["taken_desc"])
        sql = f"SELECT p.id FROM photos p WHERE {' AND '.join(where)} ORDER BY {order}"
        found = [r[0] for r in self.q(sql, args)]
        if ids is not None:
            keep = set(ids)
            found = [i for i in found if i in keep]
        return found

    # ------------------------------------------------------------------ tags
    def _tag_id_tx(self, c, name: str) -> int:
        c.execute("INSERT OR IGNORE INTO tags(name) VALUES(?)", (name,))
        return c.execute("SELECT id FROM tags WHERE name=? COLLATE NOCASE", (name,)).fetchone()[0]

    def _add_tags_tx(self, c, photo_ids: Sequence[int], names: Iterable[str]) -> None:
        for name in names:
            name = clean_tag(name)
            if not name:
                continue
            tid = self._tag_id_tx(c, name)
            c.executemany("INSERT OR IGNORE INTO photo_tags(photo_id, tag_id) VALUES(?,?)",
                          [(pid, tid) for pid in photo_ids])

    def add_tags(self, photo_ids: Sequence[int], names: Iterable[str]) -> None:
        with self.tx() as c:
            self._add_tags_tx(c, photo_ids, names)

    def remove_tags(self, photo_ids: Sequence[int], names: Iterable[str]) -> None:
        with self.tx() as c:
            for name in names:
                row = c.execute("SELECT id FROM tags WHERE name=? COLLATE NOCASE", (name,)).fetchone()
                if row:
                    c.executemany("DELETE FROM photo_tags WHERE photo_id=? AND tag_id=?",
                                  [(pid, row[0]) for pid in photo_ids])
            c.execute("DELETE FROM tags WHERE id NOT IN (SELECT DISTINCT tag_id FROM photo_tags)")

    def set_tags(self, photo_id: int, names: Iterable[str]) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM photo_tags WHERE photo_id=?", (photo_id,))
            self._add_tags_tx(c, [photo_id], names)

    def tags_of(self, photo_id: int) -> list[str]:
        return [r[0] for r in self.q(
            "SELECT t.name FROM tags t JOIN photo_tags pt ON pt.tag_id=t.id WHERE pt.photo_id=?"
            " ORDER BY t.name COLLATE NOCASE", (photo_id,))]

    def tags_for_many(self, photo_ids: Sequence[int]) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {pid: [] for pid in photo_ids}
        for chunk in _chunks(list(photo_ids), 500):
            marks = ",".join("?" * len(chunk))
            for r in self.q(
                f"SELECT pt.photo_id, t.name FROM photo_tags pt JOIN tags t ON t.id=pt.tag_id"
                f" WHERE pt.photo_id IN ({marks}) ORDER BY t.name COLLATE NOCASE", chunk):
                out[r[0]].append(r[1])
        return out

    def tag_counts(self) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT t.name, COUNT(p.id) FROM tags t JOIN photo_tags pt ON pt.tag_id=t.id"
            " JOIN photos p ON p.id=pt.photo_id AND p.missing=0"
            " GROUP BY t.id ORDER BY t.name COLLATE NOCASE")]

    def photos_with_tag(self, name: str) -> list[int]:
        return [r[0] for r in self.q(
            "SELECT pt.photo_id FROM photo_tags pt JOIN tags t ON t.id=pt.tag_id WHERE t.name=? COLLATE NOCASE",
            (name,))]

    def rename_tag(self, old: str, new: str) -> None:
        new = clean_tag(new)
        if not new:
            return
        with self.tx() as c:
            src = c.execute("SELECT id FROM tags WHERE name=? COLLATE NOCASE", (old,)).fetchone()
            if not src:
                return
            dst = c.execute("SELECT id FROM tags WHERE name=? COLLATE NOCASE", (new,)).fetchone()
            if dst and dst[0] != src[0]:  # merge into the existing tag
                c.execute("INSERT OR IGNORE INTO photo_tags(photo_id, tag_id)"
                          " SELECT photo_id, ? FROM photo_tags WHERE tag_id=?", (dst[0], src[0]))
                c.execute("DELETE FROM tags WHERE id=?", (src[0],))
            else:
                c.execute("UPDATE tags SET name=? WHERE id=?", (new, src[0]))

    def delete_tag(self, name: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM tags WHERE name=? COLLATE NOCASE", (name,))

    def all_tag_names(self) -> list[str]:
        return [r[0] for r in self.q("SELECT name FROM tags ORDER BY name COLLATE NOCASE")]

    # ------------------------------------------------------------------ metadata groups
    def month_counts(self) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT substr(taken_at,1,7) m, COUNT(*) FROM photos WHERE missing=0 AND taken_at IS NOT NULL"
            " GROUP BY m ORDER BY m DESC")]

    def camera_counts(self) -> list[tuple[str, int]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT COALESCE(camera,'') c, COUNT(*) FROM photos WHERE missing=0 GROUP BY c ORDER BY COUNT(*) DESC")]

    def location_count(self) -> int:
        return self.q("SELECT COUNT(*) FROM photos WHERE missing=0 AND lat IS NOT NULL")[0][0]

    def locations(self, ids: Sequence[int]) -> list[tuple[int, float, float]]:
        """(id, lat, lon) of the given photos that have a location, in the given order."""
        found = {}
        for chunk in _chunks(list(ids), 900):
            marks = ",".join("?" * len(chunk))
            for r in self.q(f"SELECT id, lat, lon FROM photos WHERE lat IS NOT NULL AND lon IS NOT NULL"
                            f" AND id IN ({marks})", chunk):
                found[r[0]] = (r[0], r[1], r[2])
        return [found[i] for i in ids if i in found]

    def untagged_count(self) -> int:
        return self.q("SELECT COUNT(*) FROM photos p WHERE missing=0 AND NOT EXISTS"
                      "(SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id)")[0][0]

    # ------------------------------------------------------------------ people (stage 2)
    def persons(self) -> list[tuple[int, str, int]]:
        return [(r[0], r[1], r[2]) for r in self.q(
            "SELECT ps.id, ps.name, COUNT(DISTINCT f.photo_id) FROM persons ps"
            " LEFT JOIN faces f ON f.person_id=ps.id AND f.status='confirmed'"
            " GROUP BY ps.id ORDER BY ps.name COLLATE NOCASE")]

    def person_rows(self) -> list[tuple[int, str, int, str]]:
        """(id, name, photo count, folder), by folder and then name."""
        return [(r[0], r[1], r[2], r[3]) for r in self.q(
            "SELECT ps.id, ps.name, COUNT(DISTINCT CASE WHEN p.missing=0 THEN f.photo_id END), ps.folder"
            " FROM persons ps LEFT JOIN faces f ON f.person_id=ps.id AND f.status='confirmed'"
            " LEFT JOIN photos p ON p.id=f.photo_id"
            " GROUP BY ps.id ORDER BY ps.folder COLLATE NOCASE, ps.name COLLATE NOCASE")]

    def person_folders(self) -> list[str]:
        """Every folder in use, parents included ('가족', '회사', '회사/영업팀')."""
        out = set()
        for (folder,) in self.q("SELECT DISTINCT folder FROM persons WHERE folder<>''"):
            parts = folder.split("/")
            for i in range(1, len(parts) + 1):
                out.add("/".join(parts[:i]))
        return sorted(out, key=str.casefold)

    def set_person_folder(self, person_ids: Sequence[int], folder: str) -> None:
        folder = clean_folder(folder)
        with self.tx() as c:
            c.executemany("UPDATE persons SET folder=? WHERE id=?", [(folder, pid) for pid in person_ids])

    def rename_person_folder(self, old: str, new: str) -> None:
        """Rename a folder and everything under it. An empty new name takes the people out of it."""
        old, new = clean_folder(old), clean_folder(new)
        if not old:
            return
        with self.tx() as c:
            rows = c.execute("SELECT id, folder FROM persons").fetchall()
            for pid, folder in rows:
                if in_folder(folder, old):
                    rest = folder[len(old):].lstrip("/")
                    c.execute("UPDATE persons SET folder=? WHERE id=?", (clean_folder(new + "/" + rest), pid))

    def trip_names(self) -> dict[str, str]:
        return {r[0]: r[1] for r in self.q("SELECT day, name FROM trip_names")}

    def set_trip_name(self, day: str, name: Optional[str]) -> None:
        name = " ".join((name or "").split())[:80]
        with self.tx() as c:
            if name:
                c.execute("INSERT OR REPLACE INTO trip_names(day, name) VALUES(?,?)", (day, name))
            else:
                c.execute("DELETE FROM trip_names WHERE day=?", (day,))

    def located_photos(self) -> list[Photo]:
        """Every photo with a date, for finding trips (photos without a location are needed too)."""
        return [Photo(*r) for r in self.q(
            f"SELECT {PHOTO_COLS} FROM photos p WHERE p.missing=0 AND p.taken_at IS NOT NULL"
            " AND p.taken_at<>'' ORDER BY p.taken_at")]

    # ------------------------------------------------------------------ food and objects
    def ensure_labels(self, builtin: dict[str, list[tuple[str, str]]]) -> None:
        """Add built-in names that are not there yet (a name the user removed stays removed: hidden)."""
        with self.tx() as c:
            for kind, items in builtin.items():
                for name, hint in items:
                    c.execute("INSERT OR IGNORE INTO labels(name, kind, hint, builtin) VALUES(?,?,?,1)",
                              (name, kind, hint))

    def label_rows(self, enabled_only: bool = False) -> list[dict]:
        sql = ("SELECT l.id, l.name, l.kind, l.hint, l.builtin, l.enabled,"
               " SUM(pl.status='confirmed'), SUM(pl.status='suggested') FROM labels l"
               " LEFT JOIN photo_labels pl ON pl.label_id=l.id"
               + (" WHERE l.enabled=1" if enabled_only else "") + " GROUP BY l.id ORDER BY l.kind, l.name")
        return [{"id": r[0], "name": r[1], "kind": r[2], "hint": r[3], "builtin": bool(r[4]),
                 "enabled": bool(r[5]), "confirmed": r[6] or 0, "suggested": r[7] or 0} for r in self.q(sql)]

    def add_label(self, name: str, kind: str, hint: str = "") -> Optional[int]:
        name = clean_tag(name)
        if not name:
            return None
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO labels(name, kind, hint) VALUES(?,?,?)", (name, kind, hint.strip()))
            c.execute("UPDATE labels SET enabled=1 WHERE name=? COLLATE NOCASE", (name,))
            return c.execute("SELECT id FROM labels WHERE name=? COLLATE NOCASE", (name,)).fetchone()[0]

    def update_label(self, label_id: int, hint: Optional[str] = None, enabled: Optional[bool] = None) -> None:
        with self.tx() as c:
            if hint is not None:
                c.execute("UPDATE labels SET hint=? WHERE id=?", (hint.strip(), label_id))
                c.execute("DELETE FROM label_embed WHERE label_id=?", (label_id,))
            if enabled is not None:
                c.execute("UPDATE labels SET enabled=? WHERE id=?", (int(enabled), label_id))
                if not enabled:
                    c.execute("DELETE FROM photo_labels WHERE label_id=? AND status='suggested'", (label_id,))

    def delete_label(self, label_id: int) -> None:
        """A name the user added goes away; a built-in name is only hidden, so it doesn't come back."""
        with self.tx() as c:
            row = c.execute("SELECT builtin FROM labels WHERE id=?", (label_id,)).fetchone()
            if row and row[0]:
                c.execute("UPDATE labels SET enabled=0 WHERE id=?", (label_id,))
                c.execute("DELETE FROM photo_labels WHERE label_id=? AND status='suggested'", (label_id,))
            else:
                c.execute("DELETE FROM labels WHERE id=?", (label_id,))

    def save_label_embeddings(self, rows: Sequence[tuple[int, str, str, bytes]]) -> None:
        with self.tx() as c:
            c.executemany("INSERT OR REPLACE INTO label_embed(label_id, model, prompts, emb) VALUES(?,?,?,?)", rows)

    def label_embeddings(self, model: str) -> dict[int, tuple[str, bytes]]:
        return {r[0]: (r[1], r[2]) for r in self.q("SELECT label_id, prompts, emb FROM label_embed WHERE model=?",
                                                    (model,))}

    def photos_without_vis(self, model: str) -> list[tuple[int, str]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT p.id, p.path FROM photos p LEFT JOIN vis_embed v ON v.photo_id=p.id AND v.model=?"
            " WHERE p.missing=0 AND v.photo_id IS NULL ORDER BY p.taken_at DESC", (model,))]

    def vis_progress(self, model: str) -> tuple[int, int]:
        r = self.q("SELECT (SELECT COUNT(*) FROM vis_embed v JOIN photos p ON p.id=v.photo_id"
                   " WHERE v.model=? AND p.missing=0), (SELECT COUNT(*) FROM photos WHERE missing=0)", (model,))[0]
        return r[0], r[1]

    def save_vis(self, rows: Sequence[tuple[int, str, bytes]]) -> None:
        with self.tx() as c:
            c.executemany("INSERT OR REPLACE INTO vis_embed(photo_id, model, emb) VALUES(?,?,?)", rows)

    def vis_rows(self, model: str) -> list[tuple[int, bytes]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT v.photo_id, v.emb FROM vis_embed v JOIN photos p ON p.id=v.photo_id"
            " WHERE v.model=? AND p.missing=0 AND length(v.emb)>0", (model,))]

    def photo_label_rows(self, status: Optional[str] = None) -> list[tuple[int, int, float, str]]:
        sql = "SELECT photo_id, label_id, score, status FROM photo_labels"
        return [tuple(r) for r in (self.q(sql + " WHERE status=?", (status,)) if status else self.q(sql))]

    def replace_suggestions(self, rows: Sequence[tuple[int, int, float]]) -> None:
        """Drop the old suggestions and store new ones; the user's answers stay."""
        with self.tx() as c:
            c.execute("DELETE FROM photo_labels WHERE status='suggested'")
            c.executemany("INSERT OR IGNORE INTO photo_labels(photo_id, label_id, score, status)"
                          " VALUES(?,?,?,'suggested')", rows)

    def answer_labels(self, pairs: Sequence[tuple[int, int]], status: str) -> None:
        """status 'confirmed' (맞아요) or 'rejected' (아니에요) for (photo_id, label_id) pairs."""
        if status not in ("confirmed", "rejected"):
            raise ValueError(status)
        with self.tx() as c:
            c.executemany("INSERT INTO photo_labels(photo_id, label_id, score, status) VALUES(?,?,0,?)"
                          " ON CONFLICT(photo_id, label_id) DO UPDATE SET status=excluded.status",
                          [(p, l, status) for p, l in pairs])

    def suggestions_for(self, photo_id: int) -> list[tuple[int, str, float]]:
        return [(r[0], r[1], r[2]) for r in self.q(
            "SELECT l.id, l.name, pl.score FROM photo_labels pl JOIN labels l ON l.id=pl.label_id"
            " WHERE pl.photo_id=? AND pl.status='suggested' AND l.enabled=1 ORDER BY pl.score DESC", (photo_id,))]

    def clear_vision(self) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM vis_embed")
            c.execute("DELETE FROM label_embed")
            c.execute("DELETE FROM photo_labels WHERE status='suggested'")

    def person_id(self, name: str, create: bool = True) -> Optional[int]:
        name = clean_tag(name)
        if not name:
            return None
        with self.tx() as c:
            if create:
                c.execute("INSERT OR IGNORE INTO persons(name) VALUES(?)", (name,))
            row = c.execute("SELECT id FROM persons WHERE name=? COLLATE NOCASE", (name,)).fetchone()
            return row[0] if row else None

    def rename_person(self, person_id: int, new: str) -> None:
        new = clean_tag(new)
        if not new:
            return
        with self.tx() as c:
            dst = c.execute("SELECT id FROM persons WHERE name=? COLLATE NOCASE", (new,)).fetchone()
            if dst and dst[0] != person_id:
                c.execute("UPDATE faces SET person_id=? WHERE person_id=?", (dst[0], person_id))
                c.execute("INSERT OR IGNORE INTO face_rejects SELECT face_id, ? FROM face_rejects WHERE person_id=?",
                          (dst[0], person_id))
                c.execute("DELETE FROM persons WHERE id=?", (person_id,))
            else:
                c.execute("UPDATE persons SET name=? WHERE id=?", (new, person_id))

    def delete_person(self, person_id: int) -> None:
        with self.tx() as c:
            c.execute("UPDATE faces SET person_id=NULL, status='none' WHERE person_id=?", (person_id,))
            c.execute("DELETE FROM persons WHERE id=?", (person_id,))

    def persons_in_photo(self, photo_id: int) -> list[str]:
        return [r[0] for r in self.q(
            "SELECT DISTINCT ps.name FROM faces f JOIN persons ps ON ps.id=f.person_id"
            " WHERE f.photo_id=? AND f.status='confirmed' ORDER BY ps.name", (photo_id,))]

    def photos_needing_faces(self) -> list[tuple[int, str]]:
        return [(r[0], r[1]) for r in self.q(
            "SELECT id, path FROM photos WHERE missing=0 AND faces_done=0 ORDER BY taken_at DESC")]

    def save_faces(self, photo_id: int, faces: list[tuple], model: str = MODEL_ID) -> None:
        """faces: (x, y, w, h, score, embedding_bytes)"""
        with self.tx() as c:
            c.execute("DELETE FROM faces WHERE photo_id=?", (photo_id,))
            c.executemany(
                "INSERT INTO faces(photo_id, x, y, w, h, score, embedding, status, model)"
                " VALUES(?,?,?,?,?,?,?,'none',?)",
                [(photo_id,) + tuple(f) + (model,) for f in faces])
            c.execute("UPDATE photos SET faces_done=1 WHERE id=?", (photo_id,))

    def face_rows(self, where: str = "1", args: Sequence = ()) -> list[sqlite3.Row]:
        return self.q(
            "SELECT f.id, f.photo_id, f.x, f.y, f.w, f.h, f.score, f.embedding, f.person_id, f.status,"
            " f.ignored, f.ignored_auto, p.path FROM faces f JOIN photos p ON p.id=f.photo_id WHERE p.missing=0 AND " + where, args)

    def set_face_person(self, face_ids: Sequence[int], person_id: Optional[int], status: str) -> None:
        with self.tx() as c:
            c.executemany("UPDATE faces SET person_id=?, status=? WHERE id=?",
                          [(person_id, status if person_id else "none", fid) for fid in face_ids])

    def ignore_faces(self, face_ids: Sequence[int], kind: str, auto: bool = False) -> None:
        """Stop following these faces: not shown as candidates, not suggested, not used for grouping."""
        if kind not in (STRANGER, NOT_FACE):
            raise ValueError(kind)
        with self.tx() as c:
            c.executemany("UPDATE faces SET status='ignored', person_id=NULL, ignored=?, ignored_auto=? WHERE id=?",
                          [(kind, int(auto), fid) for fid in face_ids])

    def unignore_faces(self, face_ids: Sequence[int]) -> None:
        with self.tx() as c:
            c.executemany("UPDATE faces SET status='none', ignored=NULL, ignored_auto=0 WHERE id=? AND status='ignored'",
                          [(fid,) for fid in face_ids])

    def ignored_rows(self, kind: Optional[str] = None, auto: Optional[bool] = None) -> list[sqlite3.Row]:
        where, args = "f.status='ignored'", []
        if kind:
            where += " AND f.ignored=?"
            args.append(kind)
        if auto is not None:
            where += " AND f.ignored_auto=?"
            args.append(int(auto))
        return self.face_rows(where, args)

    def ignored_counts(self) -> dict[str, int]:
        return {r[0]: r[1] for r in self.q(
            "SELECT f.ignored, COUNT(*) FROM faces f JOIN photos p ON p.id=f.photo_id"
            " WHERE p.missing=0 AND f.status='ignored' GROUP BY f.ignored")}

    def reject_face(self, face_id: int, person_id: int) -> None:
        with self.tx() as c:
            c.execute("INSERT OR IGNORE INTO face_rejects(face_id, person_id) VALUES(?,?)", (face_id, person_id))
            c.execute("UPDATE faces SET person_id=NULL, status='none' WHERE id=? AND person_id=?",
                      (face_id, person_id))

    def rejects(self) -> set[tuple[int, int]]:
        return {(r[0], r[1]) for r in self.q("SELECT face_id, person_id FROM face_rejects")}

    def clear_faces(self) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM face_rejects")
            c.execute("DELETE FROM faces")
            c.execute("DELETE FROM persons")
            c.execute("UPDATE photos SET faces_done=0")
        with self._lock:
            self._con.execute("VACUUM")  # shrink the file so nothing of the deleted faces is left in it
            self._con.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # and nothing in the write-ahead log

    def face_progress(self) -> tuple[int, int]:
        r = self.q("SELECT SUM(faces_done), COUNT(*) FROM photos WHERE missing=0")[0]
        return int(r[0] or 0), int(r[1] or 0)


def clean_tag(name: str) -> str:
    return " ".join((name or "").replace(";", " ").split())[:100]


def _like_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _chunks(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]
