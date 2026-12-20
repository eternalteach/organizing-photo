"""Map inside the program: OpenStreetMap tiles on a tkinter Canvas, with pins grouped by distance.

The pure functions (projection, fitting, grouping) have no tkinter dependency so they can be tested.
Only the visible map area is requested from the tile server; photos are never sent anywhere.
"""
from __future__ import annotations

import math
import os
import queue
import threading
import time
import tkinter as tk
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import ttk
from typing import Callable, Optional

from . import __version__

TILE = 256
MIN_ZOOM = 2
MAX_ZOOM = 19
FIT_MAX_ZOOM = 16  # don't zoom in further than this when fitting a single place
MAX_LAT = 85.05112878
TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = f"OrganizingPhoto/{__version__} (+https://github.com/eternalteach/organizing-photo)"
TILE_MAX_AGE = 30 * 24 * 3600
ATTRIBUTION = "© OpenStreetMap contributors"
COPYRIGHT_URL = "https://www.openstreetmap.org/copyright"
CACHE_MAX_BYTES = 300 * 1024 * 1024  # trim the tile cache back to CACHE_KEEP_BYTES above this
CACHE_KEEP_BYTES = 250 * 1024 * 1024
CLUSTER_CELL = 56  # px: pins closer than about this are shown as one numbered circle


# ----------------------------------------------------------------- projection (Web Mercator)
def world_size(z: int) -> int:
    return TILE << z


def to_px(lat: float, lon: float, z: int) -> tuple[float, float]:
    lat = max(-MAX_LAT, min(MAX_LAT, lat))
    s = world_size(z)
    x = (lon + 180.0) / 360.0 * s
    r = math.radians(lat)
    y = (1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * s
    return x, y


def to_latlon(x: float, y: float, z: int) -> tuple[float, float]:
    s = world_size(z)
    lon = x / s * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * y / s
    lat = math.degrees(math.atan(math.sinh(n)))
    return lat, lon


def fit_view(points, width: int, height: int, pad: int = 48,
             max_zoom: int = FIT_MAX_ZOOM) -> tuple[int, float, float]:
    """Zoom and centre (lat, lon) that show every (lat, lon) point inside a width x height view."""
    pts = [(p[0], p[1]) for p in points]
    if not pts:
        return MIN_ZOOM, 30.0, 127.0
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    lo_lat, hi_lat, lo_lon, hi_lon = min(lats), max(lats), min(lons), max(lons)
    w = max(1, width - 2 * pad)
    h = max(1, height - 2 * pad)
    zoom = MIN_ZOOM
    for z in range(max_zoom, MIN_ZOOM - 1, -1):
        x0, y1 = to_px(lo_lat, lo_lon, z)
        x1, y0 = to_px(hi_lat, hi_lon, z)
        if x1 - x0 <= w and y1 - y0 <= h:
            zoom = z
            break
    x0, y1 = to_px(lo_lat, lo_lon, zoom)
    x1, y0 = to_px(hi_lat, hi_lon, zoom)
    return zoom, *to_latlon((x0 + x1) / 2, (y0 + y1) / 2, zoom)


@dataclass
class Cluster:
    ids: list = field(default_factory=list)
    x: float = 0.0  # world px at the zoom it was made for
    y: float = 0.0
    lats: list = field(default_factory=list)
    lons: list = field(default_factory=list)

    @property
    def same_place(self) -> bool:
        return max(self.lats) - min(self.lats) < 1e-5 and max(self.lons) - min(self.lons) < 1e-5


def cluster_points(points, z: int, cell: int = CLUSTER_CELL) -> list[Cluster]:
    """Group (id, lat, lon) points that fall in the same cell at zoom z, then merge groups whose
    centres are closer than one cell, so neighbouring pins don't overlap."""
    cells: dict[tuple[int, int], Cluster] = {}
    for pid, lat, lon in points:
        x, y = to_px(lat, lon, z)
        key = (int(x // cell), int(y // cell))
        c = cells.get(key)
        if c is None:
            c = cells[key] = Cluster()
        c.ids.append(pid)
        c.x += x
        c.y += y
        c.lats.append(lat)
        c.lons.append(lon)
    out = []
    for c in cells.values():
        c.x /= len(c.ids)
        c.y /= len(c.ids)
        out.append(c)
    out.sort(key=lambda c: -len(c.ids))
    merged: list[Cluster] = []
    for c in out:
        for m in merged:
            if abs(m.x - c.x) < cell * 0.75 and abs(m.y - c.y) < cell * 0.75:
                n, k = len(m.ids), len(c.ids)
                m.x = (m.x * n + c.x * k) / (n + k)
                m.y = (m.y * n + c.y * k) / (n + k)
                m.ids += c.ids
                m.lats += c.lats
                m.lons += c.lons
                break
        else:
            merged.append(c)
    return merged


# ----------------------------------------------------------------- tiles
class TileSource:
    """Downloads tiles in two background threads (the OpenStreetMap limit) and keeps them on disk."""

    def __init__(self, cache: Path, on_ready: Callable[[tuple], None], enabled: bool = True):
        self.cache = Path(cache)
        self.enabled = enabled  # False: show only tiles already on disk, ask the server for nothing
        self.on_ready = on_ready  # called from a worker thread with the tile key
        self.q: "queue.LifoQueue[tuple]" = queue.LifoQueue()
        self.pending: set[tuple] = set()
        self.failed: dict[tuple, float] = {}
        self.lock = threading.Lock()
        self.offline = False
        for _ in range(2):
            threading.Thread(target=self._worker, daemon=True).start()

    def path(self, key: tuple) -> Path:
        z, x, y = key
        return self.cache / str(z) / str(x) / f"{y}.png"

    def cached(self, key: tuple) -> Optional[Path]:
        p = self.path(key)
        try:
            if p.stat().st_size > 0:
                return p
        except OSError:
            pass
        return None

    def request(self, key: tuple) -> None:
        if not self.enabled:
            return
        with self.lock:
            if key in self.pending or time.time() - self.failed.get(key, 0) < 60:
                return
            self.pending.add(key)
        self.q.put(key)

    def stale(self, key: tuple) -> bool:
        try:
            return time.time() - self.path(key).stat().st_mtime > TILE_MAX_AGE
        except OSError:
            return True

    def prune(self, max_bytes: int = CACHE_MAX_BYTES, keep_bytes: int = CACHE_KEEP_BYTES) -> int:
        """Delete the least recently used tiles when the cache is bigger than max_bytes. Returns files removed."""
        files = []
        total = 0
        for root, _dirs, names in os.walk(self.cache):
            for n in names:
                p = os.path.join(root, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
                total += st.st_size
        if total <= max_bytes:
            return 0
        removed = 0
        for _mtime, size, p in sorted(files):
            if total <= keep_bytes:
                break
            try:
                os.remove(p)
                total -= size
                removed += 1
            except OSError:
                pass
        return removed

    def _worker(self):
        while True:
            key = self.q.get()
            try:
                self._fetch(key)
                with self.lock:
                    self.failed.pop(key, None)
                self.offline = False
            except Exception:
                with self.lock:
                    self.failed[key] = time.time()
                self.offline = True
            finally:
                with self.lock:
                    self.pending.discard(key)
            self.on_ready(key)

    def _fetch(self, key: tuple) -> None:
        z, x, y = key
        req = urllib.request.Request(TILE_URL.format(z=z, x=x, y=y), headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = r.read()
        if not data.startswith(b"\x89PNG"):
            raise ValueError("not a PNG tile")
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        tmp.write_bytes(data)
        os.replace(tmp, p)


# ----------------------------------------------------------------- widget
class MapView(ttk.Frame):
    """Pan by dragging, zoom with the wheel or the +/- buttons.

    Clicking a pin calls on_pick(ids); clicking a numbered circle zooms into it, or picks all of its
    photos when they were all taken at the same spot. Double-clicking a single pin calls on_open(id).
    """

    def __init__(self, master, tile_cache: Path, online: bool = True):
        super().__init__(master)
        self.on_pick: Callable[[list], None] = lambda ids: None
        self.on_open: Callable[[int], None] = lambda pid: None
        self.points: list[tuple] = []
        self.highlight: set = set()
        self.zoom = MIN_ZOOM
        self.cx, self.cy = to_px(30.0, 127.0, self.zoom)
        self.clusters: list[Cluster] = []
        self.images: "OrderedDict[tuple, tk.PhotoImage]" = OrderedDict()
        self.empty_text = ""
        self._ready: "queue.Queue[tuple]" = queue.Queue()
        self._polling = False
        self._drag = None
        self._need_fit = True
        self.tiles = TileSource(tile_cache, self._ready.put, enabled=online)
        threading.Thread(target=self.tiles.prune, daemon=True).start()

        self.canvas = tk.Canvas(self, background="#e8e4dc", highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        c = self.canvas
        c.bind("<Configure>", self._configure)
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Double-Button-1>", self._double)
        c.bind("<MouseWheel>", lambda e: self.zoom_at(1 if e.delta > 0 else -1, e.x, e.y))
        c.bind("<Button-4>", lambda e: self.zoom_at(1, e.x, e.y))
        c.bind("<Button-5>", lambda e: self.zoom_at(-1, e.x, e.y))

        bar = ttk.Frame(self, padding=2)
        bar.place(x=8, y=8)
        ttk.Button(bar, text="＋", width=3, command=lambda: self.zoom_at(1)).pack(side="left")
        ttk.Button(bar, text="－", width=3, command=lambda: self.zoom_at(-1)).pack(side="left", padx=2)
        ttk.Button(bar, text="모두 보기", command=self.fit).pack(side="left")
        self.note = ttk.Label(self, text="", background="#fff8d0")
        attr = tk.Label(self, text=ATTRIBUTION, background="#ffffff", foreground="#245",
                        font=("Segoe UI", 8), cursor="hand2", padx=4)
        attr.place(relx=1.0, rely=1.0, anchor="se")
        attr.bind("<Button-1>", lambda e: __import__("webbrowser").open(COPYRIGHT_URL))

    # ------------------------------------------------------------- public
    def set_points(self, points: list[tuple], fit: bool = True) -> None:
        """points: [(photo id, lat, lon)]"""
        self.points = list(points)
        if fit:
            self._need_fit = True
            self.fit()
        else:
            self.redraw()

    def set_online(self, enabled: bool) -> None:
        self.tiles.enabled = enabled
        self.redraw()

    def set_highlight(self, ids) -> None:
        self.highlight = set(ids)
        self._draw_pins()

    def fit(self) -> None:
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 50 or h < 50:
            return  # _configure will fit once the canvas has a size
        self._need_fit = False
        if self.points:
            z, lat, lon = fit_view([(p[1], p[2]) for p in self.points], w, h)
            self._set_view(z, lat, lon)
        self.redraw()

    def zoom_at(self, d: int, x: Optional[float] = None, y: Optional[float] = None) -> None:
        z = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom + d))
        if z == self.zoom:
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if x is None:
            x, y = w / 2, h / 2
        # keep the point under the cursor where it is
        wx = self.cx - w / 2 + x
        wy = self.cy - h / 2 + y
        f = 2 ** (z - self.zoom)
        self.cx = wx * f - (x - w / 2)
        self.cy = wy * f - (y - h / 2)
        self.zoom = z
        self._clamp()
        self.redraw()

    # ------------------------------------------------------------- view
    def _set_view(self, z: int, lat: float, lon: float) -> None:
        self.zoom = z
        self.cx, self.cy = to_px(lat, lon, z)
        self._clamp()

    def _clamp(self) -> None:
        s = world_size(self.zoom)
        h = self.canvas.winfo_height() or 400
        self.cx %= s
        if s <= h:
            self.cy = s / 2
        else:
            self.cy = max(h / 2, min(s - h / 2, self.cy))

    def _configure(self, e) -> None:
        if self._need_fit:
            self.fit()
        else:
            self._clamp()
            self.redraw()

    def redraw(self) -> None:
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 2 or h < 2:
            return
        self._draw_tiles(w, h)
        self.clusters = cluster_points(self.points, self.zoom)
        self._draw_pins()
        if not self.points and self.empty_text:
            c.create_text(w / 2, h / 2, text=self.empty_text, fill="#555", font=("Segoe UI", 11),
                          width=w - 80, justify="center")
        if not self.tiles.enabled:
            self.note.configure(text=" 지도 배경 받기가 꺼져 있어요. 설정에서 켤 수 있어요. ")
            self.note.place(relx=0.5, y=46, anchor="n")
        elif self.tiles.offline:
            self.note.configure(text=" 지도를 받아오지 못했어요. 인터넷 연결을 확인해 주세요. ")
            self.note.place(relx=0.5, y=46, anchor="n")
        else:
            self.note.place_forget()

    def _draw_tiles(self, w: int, h: int) -> None:
        z = self.zoom
        n = 1 << z
        left, top = self.cx - w / 2, self.cy - h / 2
        tx0, tx1 = int(math.floor(left / TILE)), int(math.floor((left + w) / TILE))
        ty0, ty1 = max(0, int(top // TILE)), min(n - 1, int((top + h) // TILE))
        wanted = []
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                key = (z, tx % n, ty)
                sx, sy = tx * TILE - left, ty * TILE - top
                img = self._tile_image(key)
                if img is not None:
                    self.canvas.create_image(sx, sy, image=img, anchor="nw", tags="tile")
                else:
                    self.canvas.create_rectangle(sx, sy, sx + TILE, sy + TILE, fill="#e8e4dc",
                                                 outline="#ddd8cc", tags="tile")
                    wanted.append(key)
        if wanted and self.tiles.enabled:
            cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
            # request the far tiles first: the queue is last-in-first-out, so the centre loads first
            for key in sorted(wanted, key=lambda k: -((k[1] - cx) ** 2 + (k[2] - cy) ** 2)):
                self.tiles.request(key)
            self._start_poll()

    def _tile_image(self, key: tuple) -> Optional[tk.PhotoImage]:
        img = self.images.get(key)
        if img is not None:
            self.images.move_to_end(key)
            return img
        p = self.tiles.cached(key)
        if p is None:
            return None
        try:
            img = tk.PhotoImage(file=str(p), master=self.canvas)
        except tk.TclError:
            try:
                os.remove(p)
            except OSError:
                pass
            return None
        if self.tiles.stale(key):
            self.tiles.request(key)  # show the old tile now, refresh it in the background
        self.images[key] = img
        while len(self.images) > 300:
            self.images.popitem(last=False)
        return img

    def _start_poll(self) -> None:
        if not self._polling:
            self._polling = True
            self.after(80, self._poll)

    def _poll(self) -> None:
        got = False
        while True:
            try:
                key = self._ready.get_nowait()
            except queue.Empty:
                break
            self.images.pop(key, None)
            if key[0] == self.zoom:
                got = True
        if got:
            self.redraw()
        if self.tiles.pending:
            self.after(120, self._poll)
        else:
            self._polling = False
            if got is False and self.tiles.offline:
                self.redraw()

    def _draw_pins(self) -> None:
        c = self.canvas
        c.delete("pin")
        w, h = c.winfo_width(), c.winfo_height()
        left, top = self.cx - w / 2, self.cy - h / 2
        s = world_size(self.zoom)
        for i, cl in enumerate(self.clusters):
            x = cl.x - left
            # the map repeats sideways: draw the pin on the copy nearest the view
            x -= round((x - w / 2) / s) * s
            y = cl.y - top
            if x < -40 or x > w + 40 or y < -40 or y > h + 40:
                continue
            hot = bool(self.highlight.intersection(cl.ids))
            tag = ("pin", f"pin{i}")
            if len(cl.ids) == 1:
                r = 8
                c.create_oval(x - r, y - r, x + r, y + r, fill="#e8590c" if hot else "#1c7ed6",
                              outline="white", width=2, tags=tag)
            else:
                r = 13 + min(12, int(math.log10(len(cl.ids)) * 7))
                c.create_oval(x - r, y - r, x + r, y + r, fill="#e8590c" if hot else "#1971c2",
                              outline="white", width=3, tags=tag)
                c.create_text(x, y, text=f"{len(cl.ids):,}", fill="white",
                              font=("Segoe UI", 9, "bold"), tags=tag)

    # ------------------------------------------------------------- mouse
    def _cluster_at(self, e) -> Optional[Cluster]:
        for item in reversed(self.canvas.find_overlapping(e.x - 1, e.y - 1, e.x + 1, e.y + 1)):
            for t in self.canvas.gettags(item):
                if t.startswith("pin") and t != "pin":
                    return self.clusters[int(t[3:])]
        return None

    def _press(self, e) -> None:
        self._drag = (e.x, e.y, self.cx, self.cy, False)

    def _motion(self, e) -> None:
        if not self._drag:
            return
        x0, y0, cx, cy, moved = self._drag
        if not moved and abs(e.x - x0) + abs(e.y - y0) < 4:
            return
        self._drag = (x0, y0, cx, cy, True)
        self.cx = cx - (e.x - x0)
        self.cy = cy - (e.y - y0)
        self._clamp()
        self.redraw()

    def _release(self, e) -> None:
        drag, self._drag = self._drag, None
        if drag and drag[4]:
            return
        cl = self._cluster_at(e)
        if cl is None:
            return
        if len(cl.ids) == 1 or cl.same_place or self.zoom >= MAX_ZOOM:
            self.on_pick(list(cl.ids))
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        z, lat, lon = fit_view(list(zip(cl.lats, cl.lons)), w, h, max_zoom=MAX_ZOOM)
        self._set_view(max(z, self.zoom + 1), lat, lon)
        self.redraw()

    def _double(self, e) -> None:
        cl = self._cluster_at(e)
        if cl is not None and len(cl.ids) == 1:
            self.on_open(cl.ids[0])
        elif cl is None:
            self.zoom_at(1, e.x, e.y)
