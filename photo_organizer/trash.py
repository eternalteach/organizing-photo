"""삭제함: deleting a photo moves it into a trash folder the user chose. Nothing is ever erased.

A move goes through organize.execute, so it never overwrites a file, and between drives the original is
removed only after the copy matched it byte for byte. Photos in the 삭제함 keep their tags and faces and
can be moved back to where they were.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterable, Optional

from . import organize

FOLDER_NAME = "사진정리 삭제함"


def default_folder() -> str:
    pictures = Path.home() / "Pictures"
    return str((pictures if pictures.is_dir() else Path.home()) / FOLDER_NAME)


def folder_problem(folder: str) -> Optional[str]:
    """Why folder can't be the 삭제함, or None."""
    if not folder or not os.path.isabs(folder):
        return "삭제함 폴더를 정해 주세요."
    if os.path.exists(folder) and not os.path.isdir(folder):
        return "그 이름의 파일이 이미 있어요. 다른 폴더를 골라 주세요."
    drive_root = os.path.splitdrive(os.path.abspath(folder))[0] + os.sep
    if os.path.normcase(os.path.abspath(folder)) in (os.path.normcase(drive_root), os.path.normcase(os.sep)):
        return "드라이브 맨 위 폴더는 삭제함으로 쓸 수 없어요."
    return None


def is_inside(path: str, folder: str) -> bool:
    return organize._inside(path, folder)


def plan_delete(photos: Iterable, folder: str) -> list[organize.Item]:
    """One item per photo, into the 삭제함 under its own name (name_1.jpg when the name is taken).
    Photos already in the 삭제함 are left out."""
    namer = organize._Namer()
    return [organize.Item(p.id, p.path, namer.pick(folder, p.filename))
            for p in photos if not is_inside(p.path, folder)]


def plan_restore(rows: Iterable[tuple]) -> list[organize.Item]:
    """rows: (photo now in the 삭제함, where it came from). Back to the same place; when a file of that
    name is there now, the photo comes back as name_1.jpg next to it."""
    namer = organize._Namer()
    items = []
    for photo, original, *_ in rows:
        if original:
            items.append(organize.Item(photo.id, photo.path,
                                       namer.pick(os.path.dirname(original), os.path.basename(original))))
    return items


def delete(lib, photos: list, folder: str,
           progress: Optional[Callable[[int, int], None]] = None,
           stop: Optional[Callable[[], bool]] = None) -> organize.Result:
    os.makedirs(folder, exist_ok=True)
    res = organize.execute(plan_delete(photos, folder), mode="move", progress=progress, stop=stop)
    for it in res.done:
        lib.mark_trashed(it.photo_id, it.dst)
    return res


def restore(lib, rows: list,
            progress: Optional[Callable[[int, int], None]] = None,
            stop: Optional[Callable[[], bool]] = None) -> organize.Result:
    res = organize.execute(plan_restore(rows), mode="move", progress=progress, stop=stop)
    for it in res.done:
        lib.mark_restored(it.photo_id, it.dst)
    return res
