"""Copy or move photos into date or person folders. Never overwrites, never deletes on failure."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

PATTERNS = {
    "year_month": ("연도\\연-월  (2024\\2024-05)", lambda d: os.path.join(d[:4], d[:7])),
    "year_mm": ("연도\\월  (2024\\05)", lambda d: os.path.join(d[:4], d[5:7])),
    "year_day": ("연도\\연-월-일  (2024\\2024-05-17)", lambda d: os.path.join(d[:4], d[:10])),
    "month": ("연-월  (2024-05)", lambda d: d[:7]),
    "flat": ("한 폴더에 모두", lambda d: ""),
}


@dataclass
class Item:
    photo_id: int
    src: str
    dst: str
    # A photo that goes to more than one folder (two people in it): the first item is the photo itself,
    # later ones are copies. When moving, a copy is made from where the first item put the photo.
    first: Optional["Item"] = field(default=None, compare=False, repr=False)
    done: bool = field(default=False, compare=False)

    @property
    def is_extra_copy(self) -> bool:
        return self.first is not None


@dataclass
class Result:
    done: list[Item] = field(default_factory=list)
    skipped: list[tuple[Item, str]] = field(default_factory=list)
    failed: list[tuple[Item, str]] = field(default_factory=list)


# Names Windows reserves for devices, with or without an extension ("CON", "nul.txt").
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}


def safe_folder_name(name: str) -> str:
    bad = '<>:"/\\|?*'
    cleaned = "".join("_" if ch in bad or ord(ch) < 32 else ch for ch in name).strip().rstrip(". ")
    if cleaned.split(".")[0].strip().upper() in RESERVED_NAMES:
        cleaned += "_"
    return cleaned or "이름없음"


def _inside(path: str, folder: str) -> bool:
    path = os.path.normcase(os.path.abspath(path))
    folder = os.path.normcase(os.path.abspath(folder))
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def target_problem(target: str, roots: Iterable[str]) -> Optional[tuple[str, str]]:
    """Check the chosen destination folder before organizing.

    Returns None when fine, ("error", message) when it can't be used, or ("warn", message) when the
    user should confirm (the folder is inside a folder the program already scans).
    """
    if not target or not os.path.isabs(target):
        return "error", "정리할 폴더는 드라이브부터 쓴 전체 경로로 골라 주세요. 예: D:\\사진정리"
    for r in roots:
        if _inside(target, r):
            return "warn", (f"고른 폴더가 이미 등록된 폴더({r}) 안에 있어요.\n"
                            "복사하면 다음 스캔 때 같은 사진이 한 번 더 목록에 잡혀요. 그래도 여기로 정리할까요?")
    return None


class _Namer:
    """Pick destination names that exist neither on disk nor earlier in the same plan."""

    def __init__(self):
        self.reserved: set[str] = set()

    def pick(self, folder: str, filename: str) -> str:
        stem, ext = os.path.splitext(filename)
        cand = os.path.join(folder, filename)
        n = 1
        while os.path.normcase(cand) in self.reserved or os.path.exists(cand):
            cand = os.path.join(folder, f"{stem}_{n}{ext}")
            n += 1
        self.reserved.add(os.path.normcase(cand))
        return cand


def plan_by_date(photos: Iterable, target: str, pattern: str = "year_month") -> list[Item]:
    make = PATTERNS[pattern][1]
    namer = _Namer()
    items = []
    for p in photos:
        date = (p.taken_at or "0000-00-00")[:10]
        folder = os.path.join(target, make(date))
        if os.path.normcase(os.path.dirname(os.path.abspath(p.path))) == os.path.normcase(os.path.abspath(folder)):
            continue  # already in place
        items.append(Item(p.id, p.path, namer.pick(folder, p.filename)))
    return items


# What to do with a photo in which several of the chosen people appear
SHARED_EACH = "each"          # a copy in each person's folder (default)
SHARED_TOGETHER = "together"  # once, in a separate folder
TOGETHER_FOLDER = "여러 명"


def folder_parts(folder: str) -> list[str]:
    return [safe_folder_name(part) for part in folder.split("/") if part.strip()]


def plan_by_person(photos_by_person: dict[str, list], target: str,
                   person_folders: Optional[dict[str, str]] = None,
                   shared: str = SHARED_EACH) -> list[Item]:
    """photos_by_person: {name: [photo,...]} in the order the user listed the people.

    person_folders: {name: '가족/친척'} puts that person's folder inside those folders.
    shared: SHARED_EACH puts a photo with several of these people in each of their folders (the first is
    the photo itself, the rest are copies); SHARED_TOGETHER puts it once in the '여러 명' folder.
    """
    person_folders = person_folders or {}
    who: dict[int, list[str]] = {}
    for name, photos in photos_by_person.items():
        for p in photos:
            who.setdefault(p.id, [])
            if name not in who[p.id]:
                who[p.id].append(name)
    namer = _Namer()
    items: list[Item] = []
    first: dict[int, Item] = {}

    def add(p, folder):
        if os.path.normcase(os.path.dirname(os.path.abspath(p.path))) == os.path.normcase(os.path.abspath(folder)):
            return  # already in place
        it = Item(p.id, p.path, namer.pick(folder, p.filename), first.get(p.id))
        first.setdefault(p.id, it)
        items.append(it)

    together_done: set[int] = set()
    for name, photos in photos_by_person.items():
        folder = os.path.join(target, *folder_parts(person_folders.get(name, "")), safe_folder_name(name))
        for p in photos:
            if shared == SHARED_TOGETHER and len(who[p.id]) > 1:
                if p.id not in together_done:
                    together_done.add(p.id)
                    add(p, os.path.join(target, TOGETHER_FOLDER))
                continue
            add(p, folder)
    return items


def plan_by_trip(trips: Iterable, photos: dict[int, object], target: str) -> list[Item]:
    """trips: trips.Trip objects; photos: {id: photo}. Each trip gets '2024-05-17~05-20 제주'."""
    namer = _Namer()
    items: list[Item] = []
    first: dict[int, Item] = {}
    for trip in trips:
        folder = os.path.join(target, safe_folder_name(trip.folder_name))
        for pid in trip.photo_ids:
            p = photos.get(pid)
            if p is None:
                continue
            if os.path.normcase(os.path.dirname(os.path.abspath(p.path))) == os.path.normcase(os.path.abspath(folder)):
                continue
            it = Item(p.id, p.path, namer.pick(folder, p.filename), first.get(p.id))
            first.setdefault(p.id, it)
            items.append(it)
    return items


def execute(items: list[Item], mode: str = "copy",
            progress: Optional[Callable[[int, int], None]] = None,
            stop: Optional[Callable[[], bool]] = None) -> Result:
    """mode 'copy' (default) or 'move'. Move = copy, check size, then remove the original."""
    if mode not in ("copy", "move"):
        raise ValueError(mode)
    res = Result()
    total = len(items)
    for i, it in enumerate(items, 1):
        if stop and stop():
            break
        try:
            src = it.src
            extra = it.first is not None  # a second folder for the same photo: always a copy
            if extra and mode == "move" and not os.path.exists(src):
                if not it.first.done:
                    res.skipped.append((it, "첫 번째 폴더로 옮기지 못해서 건너뜀"))
                    continue
                src = it.first.dst  # the photo was moved there a moment ago
            if not os.path.exists(src):
                res.skipped.append((it, "원본이 없습니다"))
                continue
            dst = it.dst
            if os.path.exists(dst):  # appeared after planning: never overwrite
                stem, ext = os.path.splitext(dst)
                n = 1
                while os.path.exists(f"{stem}_{n}{ext}"):
                    n += 1
                dst = f"{stem}_{n}{ext}"
                it.dst = dst
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if extra or mode == "copy":
                _copy_checked(src, dst)
            elif _same_device(src, os.path.dirname(dst)):
                os.rename(src, dst)  # atomic on the same drive, refuses to overwrite on Windows
            else:
                _copy_checked(src, dst, verify_content=True)
                os.remove(src)  # only after the copy was checked byte for byte
            it.done = True
            res.done.append(it)
        except Exception as e:
            res.failed.append((it, str(e)))
        if progress:
            progress(i, total)
    return res


def _same_device(a: str, b_dir: str) -> bool:
    try:
        return os.stat(a).st_dev == os.stat(b_dir).st_dev
    except OSError:
        return False


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_checked(src: str, dst: str, verify_content: bool = False) -> None:
    """Copy to a new hidden temporary file next to dst, check it, then give it its name.

    The temporary file is created exclusively, so it can never overwrite a file that is already there.
    With verify_content (used before deleting the original in a move) the copy must match byte for byte.
    """
    folder = os.path.dirname(dst) or "."
    fd, tmp = tempfile.mkstemp(prefix=".op_", suffix=".partial", dir=folder)
    os.close(fd)
    try:
        shutil.copy2(src, tmp)
        if os.path.getsize(tmp) != os.path.getsize(src):
            raise OSError("복사한 파일 크기가 다릅니다")
        if verify_content and file_hash(tmp) != file_hash(src):
            raise OSError("복사한 파일 내용이 원본과 다릅니다")
        if os.path.exists(dst):
            raise FileExistsError(dst)
        os.rename(tmp, dst)  # Windows refuses to rename onto an existing file
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
