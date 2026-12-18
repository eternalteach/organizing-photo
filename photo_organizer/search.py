"""Search box language.

    가족 바다        tag or filename match, all terms must match
    #가족            tag only
    -흔들림          photos without this tag
    @엄마            photos where the person "엄마" appears (stage 2)
    2024, 2024-05, 2024-05-17   taken in that year / month / day
    위치:있음 / 위치:없음        with / without GPS location
    "제주 여행"      quotes keep spaces inside one tag
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from typing import Optional

DATE_RE = re.compile(r"^(19|20)\d{2}(-\d{1,2}(-\d{1,2})?)?$")
LOC_YES = {"위치:있음", "위치:o", "gps:yes", "location:yes"}
LOC_NO = {"위치:없음", "위치:x", "gps:no", "location:no"}


@dataclass
class Query:
    terms: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    persons: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    location: Optional[bool] = None

    def is_empty(self) -> bool:
        return not (self.terms or self.tags or self.exclude or self.persons or self.dates
                    or self.location is not None)


def _split(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:  # unbalanced quote
        return text.replace('"', " ").split()


def _norm_date(tok: str) -> str:
    parts = tok.split("-")
    return "-".join([parts[0]] + [p.zfill(2) for p in parts[1:]])


def parse_query(text: str) -> Query:
    q = Query()
    for tok in _split(text or ""):
        tok = tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in LOC_YES:
            q.location = True
        elif low in LOC_NO:
            q.location = False
        elif tok.startswith("-") and len(tok) > 1:
            q.exclude.append(tok[1:])
        elif tok.startswith("#") and len(tok) > 1:
            q.tags.append(tok[1:])
        elif tok.startswith("@") and len(tok) > 1:
            q.persons.append(tok[1:])
        elif DATE_RE.match(tok):
            q.dates.append(_norm_date(tok))
        else:
            q.terms.append(tok)
    return q
