"""Group photos into trips: photos taken away from home, close together in time.

Everything here runs on this PC. Place names come from the bundled offline list in places.py.
"""
from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Optional

from . import places as places_mod

GAP_HOURS = 48      # no photo away from home for this long ends a trip
HOME_KM = 50        # farther than this from home counts as away
MIN_PHOTOS = 3      # fewer photos than this is not listed as a trip
EDGE_HOURS = 3      # photos without a location this close to a trip's first or last photo belong to it


@dataclass
class Trip:
    key: str                      # first day "YYYY-MM-DD"; a name the user gives is kept under it
    start: str
    end: str
    photo_ids: list[int] = field(default_factory=list)
    located: int = 0
    places: list[str] = field(default_factory=list)
    country_name: str = ""
    abroad: bool = False
    auto_name: str = ""
    name: str = ""

    @property
    def title(self) -> str:
        return self.name or self.auto_name

    @property
    def date_range(self) -> str:
        a, b = self.start[:10], self.end[:10]
        if a == b:
            return a
        if a[:4] == b[:4]:
            return f"{a}~{b[5:]}"
        return f"{a}~{b}"

    @property
    def folder_name(self) -> str:
        return f"{self.date_range} {self.title}".strip()


def parse_time(s: str) -> Optional[dt.datetime]:
    if not s or s.startswith("0000"):
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("T", " ")[:19])
    except ValueError:
        try:
            return dt.datetime.fromisoformat(s[:10])
        except ValueError:
            return None


def find_home(photos: Iterable) -> Optional[tuple[float, float]]:
    """The place where photos were taken on the most different days (about 25 km cells)."""
    days: dict[tuple[int, int], set] = defaultdict(set)
    pts: dict[tuple[int, int], list] = defaultdict(list)
    for p in photos:
        if p.lat is None or p.lon is None:
            continue
        cell = (round(p.lat * 4), round(p.lon * 4))
        days[cell].add((p.taken_at or "")[:10])
        pts[cell].append((p.lat, p.lon))
    if not days:
        return None
    best = max(days, key=lambda c: (len(days[c]), len(pts[c])))
    lat = sorted(x[0] for x in pts[best])[len(pts[best]) // 2]
    lon = sorted(x[1] for x in pts[best])[len(pts[best]) // 2]
    return lat, lon


def find_trips(photos: Iterable, gap_hours: float = GAP_HOURS, home_km: float = HOME_KM,
               min_photos: int = MIN_PHOTOS, home: Optional[tuple[float, float]] = None,
               names: Optional[dict[str, str]] = None,
               index: Optional[places_mod.PlaceIndex] = None) -> list[Trip]:
    """Trips, newest first. photos need id, taken_at, lat and lon."""
    timed = [(parse_time(p.taken_at), p) for p in photos]
    timed = sorted(((t, p) for t, p in timed if t is not None), key=lambda x: (x[0], x[1].id))
    if home is None:
        home = find_home(p for _, p in timed)
    if home is None:
        return []
    index = index or places_mod.index()
    home_country = index.lookup(*home).country
    gap = dt.timedelta(hours=gap_hours)

    # 1. runs of photos with a location away from home; a photo at home or a long gap ends a run
    runs: list[list[tuple[dt.datetime, object]]] = []
    cur: list = []
    for t, p in timed:
        if p.lat is None or p.lon is None:
            continue
        away = places_mod.distance_km(home[0], home[1], p.lat, p.lon) > home_km
        if not away:
            if cur:
                runs.append(cur)
                cur = []
            continue
        if cur and t - cur[-1][0] > gap:
            runs.append(cur)
            cur = []
        cur.append((t, p))
    if cur:
        runs.append(cur)

    # 2. add photos without a location taken during the run (camera photos), never ones taken at home
    edge = dt.timedelta(hours=EDGE_HOURS)
    trips = []
    names = names or {}
    for run in runs:
        first, last = run[0][0] - edge, run[-1][0] + edge
        in_run = {p.id for _, p in run}
        members = [p for t, p in timed
                   if first <= t <= last and (p.id in in_run or p.lat is None or p.lon is None)]
        ids = [p.id for p in members]
        if len(ids) < min_photos:
            continue
        found = [index.lookup(p.lat, p.lon) for _, p in run]
        counts = Counter(pl.name for pl in found)
        top = [n for n, c in counts.most_common(3) if c >= max(1, 0.15 * len(found))][:2]
        countries = Counter(pl.country for pl in found if pl.country)
        country = countries.most_common(1)[0][0] if countries else ""
        country_name = index.countries.get(country, "")
        abroad = bool(country and home_country and country != home_country)
        auto = "·".join(top)
        if abroad and country_name and country_name not in top:
            auto = f"{country_name} {auto}".strip()
        trip = Trip(key=run[0][1].taken_at[:10], start=members[0].taken_at, end=members[-1].taken_at,
                    photo_ids=ids, located=len(run), places=top, country_name=country_name,
                    abroad=abroad, auto_name=auto or "여행")
        trip.name = names.get(trip.key, "")
        trips.append(trip)
    trips.sort(key=lambda tr: tr.start, reverse=True)
    return trips
