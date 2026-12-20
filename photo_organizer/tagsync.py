"""Keep tags inside photo files in step with the database, when the user chose that option."""
from __future__ import annotations

import os
import threading
from typing import Callable, Iterable, Optional

from . import filetags
from .scanner import fingerprint

DB_AND_FILE = "db_and_file"
DB_ONLY = "db_only"

# Held while photo files are written to or moved, so tag writing never runs during an organize
# (writing to a file that is being moved would put a copy back at the old place).
FILE_LOCK = threading.RLock()


def write_files(lib, photo_ids: Iterable[int], progress: Optional[Callable[[int, int], None]] = None,
                stop: Optional[Callable[[], bool]] = None) -> tuple[int, list[tuple[str, str]]]:
    """Write each photo's DB tags into its file (JPEG only). Returns (written, [(path, reason)])."""
    ids = list(dict.fromkeys(photo_ids))
    written, failed = 0, []
    for i, pid in enumerate(ids, 1):
        if stop and stop():
            break
        with FILE_LOCK:
            p = lib.get_photo(pid)  # read the path now: an organize may have moved the file
            if p is not None and filetags.supports(p.path):
                try:
                    if not os.path.exists(p.path):
                        raise filetags.FileTagError("파일이 없습니다")
                    filetags.write_tags(p.path, lib.tags_of(p.id))
                    st = os.stat(p.path)
                    lib.update_file_state(p.id, p.path, st.st_size, st.st_mtime, fingerprint(p.path, st.st_size))
                    written += 1
                except filetags.FileTagError as e:
                    failed.append((p.path, str(e)))
        if progress:
            progress(i, len(ids))
    return written, failed


def jpeg_ids(lib) -> list[int]:
    return [r[0] for r in lib.q(
        "SELECT p.id FROM photos p WHERE p.missing=0 AND EXISTS(SELECT 1 FROM photo_tags pt WHERE pt.photo_id=p.id)"
        " AND (lower(p.filename) LIKE '%.jpg' OR lower(p.filename) LIKE '%.jpeg' OR lower(p.filename) LIKE '%.jpe')")]
