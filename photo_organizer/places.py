"""Offline place names for photo locations (Natural Earth, public domain). Nothing is sent anywhere."""
from __future__ import annotations

import gzip
import math
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np

CITY_KM = 40      # a city or town this close names the spot
PROVINCE_KM = 150  # otherwise the nearest province or state this close
EARTH_KM = 6371.0


def data_path() -> str:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return os.path.join(base, "photo_organizer", "data", "places.tsv.gz")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "places.tsv.gz")


def distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class Place:
    name: str          # "제주", "경상남도" or a country name when nothing closer is known
    country: str       # ISO 3166-1 alpha-3, "" when unknown
    country_name: str


class PlaceIndex:
    def __init__(self, path: Optional[str] = None):
        kinds, codes, lat, lon, names = [], [], [], [], []
        self.countries: dict[str, str] = {}
        with gzip.open(path or data_path(), "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                kind, code, la, lo, name = line.rstrip("\n").split("\t")
                if kind == "C":
                    self.countries[code] = name
                    continue
                kinds.append(kind)
                codes.append(code)
                lat.append(float(la))
                lon.append(float(lo))
                names.append(name)
        self.kind = np.array(kinds)
        self.code = codes
        self.name = names
        self.lat = np.radians(np.array(lat))
        self.lon = np.radians(np.array(lon))
        self._cache: dict[tuple[int, int], Place] = {}
        self._lock = threading.Lock()

    def _km(self, lat: float, lon: float) -> np.ndarray:
        p1, l1 = math.radians(lat), math.radians(lon)
        a = (np.sin((self.lat - p1) / 2) ** 2
             + math.cos(p1) * np.cos(self.lat) * np.sin((self.lon - l1) / 2) ** 2)
        return 2 * EARTH_KM * np.arcsin(np.minimum(1.0, np.sqrt(a)))

    def lookup(self, lat: float, lon: float) -> Place:
        key = (round(lat * 20), round(lon * 20))  # about 5 km cells
        with self._lock:
            hit = self._cache.get(key)
        if hit:
            return hit
        d = self._km(lat, lon)
        place = None
        for kind, limit in (("P", CITY_KM), ("A", PROVINCE_KM)):
            masked = np.where(self.kind == kind, d, np.inf)
            i = int(np.argmin(masked))
            if masked[i] <= limit:
                code = self.code[i]
                place = Place(self.name[i], code, self.countries.get(code, ""))
                break
        if place is None:
            i = int(np.argmin(d))
            code = self.code[i] if d[i] <= 500 else ""
            cname = self.countries.get(code, "")
            place = Place(cname or "알 수 없는 곳", code, cname)
        with self._lock:
            self._cache[key] = place
        return place


_INDEX: Optional[PlaceIndex] = None
_INDEX_LOCK = threading.Lock()


def index() -> PlaceIndex:
    global _INDEX
    with _INDEX_LOCK:
        if _INDEX is None:
            _INDEX = PlaceIndex()
        return _INDEX
