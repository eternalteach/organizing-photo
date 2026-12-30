"""Main window (tkinter)."""
from __future__ import annotations

import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import OrderedDict
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageTk

from . import __version__, analyzers, faces, filetags, mapview, organize, paths, remote, scanner, tagsync, thumbs
from . import trips as trips_mod
from . import labels as labels_mod
from . import model_store, objects, trash, vision_model
from .ui_theme import P
from . import ui_theme
from .library import NewerDatabaseError, Library, clean_folder, clean_tag, in_folder

APP_TITLE = "사진정리"
SORT_LABELS = OrderedDict([
    ("taken_desc", "촬영일 (최신순)"),
    ("taken_asc", "촬영일 (오래된순)"),
    ("name", "파일 이름"),
    ("folder", "폴더"),
])


# =============================================================================== helpers
class Worker:
    """Runs a function in a thread and hands results back to the Tk thread through a queue."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.q: "queue.Queue[Callable[[], None]]" = queue.Queue()
        self._poll()

    def _poll(self):
        try:
            for _ in range(200):
                fn = self.q.get_nowait()
                try:
                    fn()
                except Exception as e:  # keep the UI alive
                    print("UI callback error:", e, file=sys.stderr)
        except queue.Empty:
            pass
        self.root.after(40, self._poll)

    def ui(self, fn: Callable[[], None]) -> None:
        self.q.put(fn)

    def run(self, fn: Callable, done: Optional[Callable] = None, error: Optional[Callable] = None):
        def target():
            try:
                res = fn()
            except Exception as e:
                if error:
                    self.ui(lambda e=e: error(e))
                else:
                    self.ui(lambda e=e: messagebox.showerror(APP_TITLE, f"오류가 났어요:\n{e}"))
                return
            if done:
                self.ui(lambda: done(res))

        t = threading.Thread(target=target, daemon=True)
        t.start()
        return t


MAP_TILES_QUESTION = (
    "지도 배경 그림을 인터넷의 OpenStreetMap 서버에서 받을까요?\n\n"
    "지도는 사진을 찍은 곳에 맞춰 열리기 때문에, 그 지역의 지도 그림을 받으면서 "
    "사진을 찍은 대략적인 지역과 이 PC의 인터넷 주소가 그 서버에 전달돼요. 사진이나 파일 이름은 보내지 않아요.\n\n"
    "‘아니요’를 고르면 배경 없이 핀만 보여요. 설정에서 언제든 바꿀 수 있어요.")


def root_paths(lib) -> list[str]:
    return [path for _id, path in lib.roots()]


# ------------------------------------------------------------------ drag and drop (optional package)
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:  # pragma: no cover - the program still works without dropping folders
    DND_FILES, TkinterDnD = None, None


def enable_dnd(root) -> bool:
    if TkinterDnD is None:
        return False
    try:
        TkinterDnD.require(root)
        return True
    except Exception:
        return False


def dropped_paths(widget, data: str) -> list[str]:
    """Paths from a drop event (Tcl list: paths with spaces come in braces)."""
    return [os.path.normpath(p) for p in widget.tk.splitlist(data) if p]


def accept_folder_drops(widget, callback, dnd_ok: bool) -> None:
    """Let folders be dropped from Explorer on this widget and everything inside it."""
    if not dnd_ok:
        return

    def handler(e, w=widget):
        callback(dropped_paths(w, e.data))
        return e.action

    stack = [widget]
    while stack:
        w = stack.pop()
        stack.extend(w.winfo_children())
        if isinstance(w, (tk.Menu, tk.Toplevel)) and w is not widget:
            continue
        try:
            w.drop_target_register(DND_FILES)
            w.dnd_bind("<<Drop>>", handler)
        except Exception:
            pass


# ------------------------------------------------------------------ window positions
def _screen_area(root) -> tuple[int, int, int, int]:
    """(left, top, width, height) of all monitors together."""
    if sys.platform == "win32":
        try:
            import ctypes
            m = ctypes.windll.user32.GetSystemMetrics
            return m(76), m(77), m(78), m(79)  # SM_X/YVIRTUALSCREEN, SM_CX/CYVIRTUALSCREEN
        except Exception:
            pass
    return 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()


def parse_geometry(g: str) -> Optional[tuple[Optional[int], Optional[int], int, int]]:
    """'WxH+X+Y' or '+X+Y' (Tk writes a negative X as '+-8') -> (w, h, x, y); None when unreadable."""
    import re
    m = re.fullmatch(r"(?:(\d+)x(\d+))?\+(-?\d+)\+(-?\d+)", g or "")
    if not m:
        return None
    w, h = (int(m.group(1)), int(m.group(2))) if m.group(1) else (None, None)
    return w, h, int(m.group(3)), int(m.group(4))


def remember_place(win, app, key: str, parent=None, size: bool = False) -> None:
    """Open `win` where it was when last closed (and at that size, with size=True); the first time,
    centred over its parent window. Off-screen positions (a monitor that was unplugged) are ignored."""
    parent = parent or app.root
    win.update_idletasks()
    saved = parse_geometry(app.settings.get("windows", {}).get(key, ""))
    left, top, sw, sh = _screen_area(win)
    w = saved[0] if (size and saved and saved[0]) else (win.winfo_width() if size else win.winfo_reqwidth())
    h = saved[1] if (size and saved and saved[1]) else (win.winfo_height() if size else win.winfo_reqheight())
    if size and (w < 50 or h < 50):
        w, h = win.winfo_reqwidth(), win.winfo_reqheight()
    if saved and left - 40 <= saved[2] <= left + sw - 120 and top <= saved[3] <= top + sh - 80:
        x, y = saved[2], saved[3]
    else:
        try:
            px, py, pw, ph = parent.winfo_rootx(), parent.winfo_rooty(), parent.winfo_width(), parent.winfo_height()
        except tk.TclError:
            px, py, pw, ph = left, top, sw, sh
        x = px + max(0, (pw - w) // 2)
        y = py + max(0, (ph - h) // 3)
        x = min(max(x, left), left + max(0, sw - w))
        y = min(max(y, top), top + max(0, sh - h))
    win.geometry(f"{w}x{h}+{x}+{y}" if size else f"+{x}+{y}")
    original_destroy = win.destroy

    def destroy_and_remember():
        try:
            if win.winfo_exists() and win.state() == "normal":
                g = win.geometry()  # WxH+X+Y
                if not size:
                    g = g[g.index("+"):] if "+" in g else g
                app.settings.setdefault("windows", {})[key] = g
        except tk.TclError:
            pass
        original_destroy()

    win.destroy = destroy_and_remember


def ask_string(app, parent, key: str, title: str, prompt: str, initial: str = "",
               values: Optional[list[str]] = None) -> Optional[str]:
    """A small question window that opens where it was last closed (tkinter's simpledialog opened in the
    top-left corner). With values, the entry is a combo box of those choices."""
    dlg = tk.Toplevel(parent)
    dlg.withdraw()
    dlg.title(title)
    dlg.transient(parent)
    dlg.resizable(False, False)
    ttk.Label(dlg, text=prompt, padding=(12, 12, 12, 4), wraplength=420, justify="left").pack(anchor="w")
    var = tk.StringVar(value=initial)
    entry = ttk.Combobox(dlg, textvariable=var, values=values, width=34) if values is not None \
        else ttk.Entry(dlg, textvariable=var, width=36)
    entry.pack(padx=12, fill="x")
    result = {"v": None}

    def ok(e=None):
        result["v"] = var.get()
        dlg.destroy()

    b = ttk.Frame(dlg, padding=12)
    b.pack(anchor="e")
    ttk.Button(b, text="확인", command=ok).pack(side="left")
    ttk.Button(b, text="취소", command=dlg.destroy).pack(side="left", padx=(6, 0))
    entry.bind("<Return>", ok)
    dlg.bind("<Escape>", lambda e: dlg.destroy())
    remember_place(dlg, app, key, parent)
    dlg.deiconify()
    entry.focus_set()
    entry.select_range(0, "end")
    dlg.grab_set()
    parent.wait_window(dlg)
    return result["v"]


def ask_delete(app, parent, count: int, folder: str) -> Optional[bool]:
    """Ask before moving photos to the 삭제함. None = cancelled, otherwise whether to stop asking."""
    win = tk.Toplevel(parent)
    win.title("삭제함으로 옮기기")
    win.transient(parent)
    win.resizable(False, False)
    f = ttk.Frame(win, padding=16)
    f.pack(fill="both", expand=True)
    what = "이 사진을" if count == 1 else f"사진 {count:,}장을"
    ttk.Label(f, text=f"{what} 삭제함으로 옮길까요?", font=("", 11, "bold")).pack(anchor="w")
    ttk.Label(f, wraplength=420, justify="left", text=(
        "지우지 않고 아래 폴더로 옮겨 둬요. 태그와 인물 정보도 함께 남고, ‘🗑 삭제함’에서 원래 자리로 되돌릴 수 있어요.\n"
        "정말 지우려면 나중에 탐색기에서 이 폴더의 파일을 지우면 돼요.")).pack(anchor="w", pady=(6, 0))
    ttk.Label(f, text=folder, foreground=P["muted"], wraplength=420).pack(anchor="w", pady=(6, 0))
    no_more = tk.BooleanVar(value=False)
    ttk.Checkbutton(f, variable=no_more, text="다음부터 묻지 않기 (설정에서 다시 켤 수 있어요)").pack(anchor="w", pady=(10, 0))
    result: list = [None]

    def ok():
        result[0] = bool(no_more.get())
        win.destroy()

    btns = ttk.Frame(f)
    btns.pack(anchor="e", pady=(14, 0))
    yes = ttk.Button(btns, text="삭제함으로 옮기기", style="Accent.TButton", command=ok)
    yes.pack(side="left")
    ttk.Button(btns, text="취소", command=win.destroy).pack(side="left", padx=(6, 0))
    win.bind("<Return>", lambda e: ok())
    win.bind("<Escape>", lambda e: win.destroy())
    remember_place(win, app, "ask_delete", parent=parent)
    yes.focus_set()
    win.grab_set()
    win.wait_window()
    return result[0]


def open_in_explorer(path: str) -> None:
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])
    except OSError:
        pass


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return str(n)


class ScrollFrame(ttk.Frame):
    """A vertically scrollable frame."""

    def __init__(self, master, **kw):
        super().__init__(master, **kw)
        self.canvas = tk.Canvas(self, highlightthickness=0, background=P["bg"])
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        for w in (self.canvas, self.inner):
            w.bind("<Enter>", lambda e: self._bind_wheel(True))
            w.bind("<Leave>", lambda e: self._bind_wheel(False))

    def _bind_wheel(self, on: bool):
        if on:
            self.canvas.bind_all("<MouseWheel>", self._wheel)
            self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-3, "units"))
            self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(3, "units"))
        else:
            self.canvas.unbind_all("<MouseWheel>")
            self.canvas.unbind_all("<Button-4>")
            self.canvas.unbind_all("<Button-5>")

    def _wheel(self, e):
        self.canvas.yview_scroll(int(-e.delta / 40) or (-1 if e.delta > 0 else 1), "units")

    def clear(self):
        for c in self.inner.winfo_children():
            c.destroy()
        self.canvas.yview_moveto(0)


# =============================================================================== thumbnail grid
class ThumbGrid(ttk.Frame):
    PAD = 8
    TEXT_H = 18

    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        self.size = int(app.settings.get("thumb_size", 150))
        self.ids: list[int] = []
        self.meta: dict[int, tuple] = {}  # id -> (path, size, mtime, filename, taken)
        self.selected: set[int] = set()
        self.anchor: Optional[int] = None  # index
        self.cursor: Optional[int] = None  # index
        self.images: "OrderedDict[tuple, ImageTk.PhotoImage]" = OrderedDict()
        self.pending: set[tuple] = set()
        self.req_q: "queue.LifoQueue[tuple]" = queue.LifoQueue()
        self.on_select: Callable[[], None] = lambda: None
        self.on_open: Callable[[int], None] = lambda pid: None
        self.on_context: Callable[[tk.Event], None] = lambda e: None
        self.on_photos_changed: Callable[[], None] = lambda: None
        self.on_delete: Callable[[], None] = lambda: None

        self.canvas = tk.Canvas(self, background=P["surface"], highlightthickness=0, takefocus=1)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self._yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.empty_text = ""
        self.empty_click: Optional[Callable[[], None]] = None  # set: draw a drop zone that adds a folder

        c = self.canvas
        c.bind("<Configure>", lambda e: self.redraw(relayout=True))
        c.bind("<Button-1>", self._click)
        c.bind("<Control-Button-1>", lambda e: self._click(e, ctrl=True))
        c.bind("<Shift-Button-1>", lambda e: self._click(e, shift=True))
        c.bind("<Double-Button-1>", self._double)
        c.bind("<Button-3>", self._right)
        c.bind("<MouseWheel>", lambda e: self._scroll(-e.delta / 120 * 2))
        c.bind("<Button-4>", lambda e: self._scroll(-2))
        c.bind("<Button-5>", lambda e: self._scroll(2))
        for key, d in (("<Left>", -1), ("<Right>", 1)):
            c.bind(key, lambda e, d=d: self._move(d, e))
        c.bind("<Up>", lambda e: self._move(-self.cols, e))
        c.bind("<Down>", lambda e: self._move(self.cols, e))
        c.bind("<Prior>", lambda e: self._move(-self.cols * self.visible_rows(), e))
        c.bind("<Next>", lambda e: self._move(self.cols * self.visible_rows(), e))
        c.bind("<Home>", lambda e: self._goto(0, e))
        c.bind("<End>", lambda e: self._goto(len(self.ids) - 1, e))
        c.bind("<Return>", lambda e: self.cursor is not None and self.on_open(self.ids[self.cursor]))
        c.bind("<Control-a>", lambda e: self.select_all())
        c.bind("<Escape>", lambda e: self.set_selection([]))
        c.bind("<Delete>", lambda e: self.selected and self.on_delete())

        for _ in range(3):
            threading.Thread(target=self._thumb_worker, daemon=True).start()

    # ----------------------------------------------------------------- geometry
    @property
    def cell_w(self):
        return self.size + self.PAD * 2

    @property
    def cell_h(self):
        return self.size + self.PAD * 2 + self.TEXT_H

    @property
    def cols(self):
        return max(1, (self.canvas.winfo_width() or 600) // self.cell_w)

    def visible_rows(self):
        return max(1, (self.canvas.winfo_height() or 400) // self.cell_h)

    def total_height(self):
        rows = (len(self.ids) + self.cols - 1) // self.cols
        return rows * self.cell_h + self.PAD

    def _yview(self, *args):
        self.canvas.yview(*args)
        self.redraw()

    def _scroll(self, units):
        self.canvas.yview_scroll(int(units) or (1 if units > 0 else -1), "units")
        self.redraw()

    # ----------------------------------------------------------------- data
    def set_photos(self, ids: list[int], meta: dict[int, tuple], keep_selection=True):
        self.ids = ids
        self.meta = meta
        index = {pid: i for i, pid in enumerate(ids)}
        if keep_selection:
            self.selected &= set(ids)
        else:
            self.selected = set()
        if self.cursor is not None and (self.cursor >= len(ids)):
            self.cursor = None
        self.anchor = self.cursor
        if not keep_selection:
            self.canvas.yview_moveto(0)
            self.cursor = self.anchor = None
        self._index = index
        self.redraw(relayout=True)
        self.on_select()
        self.on_photos_changed()

    def set_size(self, size: int):
        if size == self.size:
            return
        first = self.first_visible_index()
        self.size = size
        self.images.clear()
        self.redraw(relayout=True)
        self.scroll_to_index(first, top=True)

    def first_visible_index(self) -> int:
        y = self.canvas.canvasy(0)
        return int(y // self.cell_h) * self.cols

    def scroll_to_index(self, idx: int, top=False):
        if not self.ids:
            return
        total = self.total_height()
        row_y = (idx // self.cols) * self.cell_h
        view_top = self.canvas.canvasy(0)
        view_h = self.canvas.winfo_height()
        if top or row_y < view_top:
            self.canvas.yview_moveto(row_y / max(total, 1))
        elif row_y + self.cell_h > view_top + view_h:
            self.canvas.yview_moveto((row_y + self.cell_h - view_h) / max(total, 1))
        self.redraw()

    # ----------------------------------------------------------------- drawing
    def redraw(self, relayout=False):
        c = self.canvas
        width = c.winfo_width() or 600
        total = self.total_height()
        if relayout:
            c.configure(scrollregion=(0, 0, width, max(total, c.winfo_height())))
        c.delete("all")
        if not self.ids:
            if self.empty_click:
                h = c.winfo_height() or 400
                x0, y0, x1, y1 = 40, 40, width - 40, min(h - 40, 420)
                c.create_rectangle(x0, y0, x1, y1, outline=P["accent"], dash=(6, 4), width=2)
                mid = (y0 + y1) // 2
                c.create_text(width // 2, mid - 46, text="📁", fill=P["accent"], font=("", 34))
                c.create_text(width // 2, mid + 6, text="사진 폴더를 여기로 끌어 놓으세요",
                              fill=P["text"], font=("", 15, "bold"))
                c.create_text(width // 2, mid + 40, text="또는 이곳을 눌러 폴더를 고르세요. 하위 폴더까지 모두 찾고, "
                                                         "원본 사진은 옮기거나 지우지 않아요.",
                              fill=P["muted"], font=("", 10), width=max(200, x1 - x0 - 40), justify="center")
                return
            c.create_text(width // 2, 60, text=self.empty_text, fill=P["muted"], font=("", 11), justify="center")
            return
        top = c.canvasy(0)
        bottom = top + (c.winfo_height() or 400)
        cols = self.cols
        first_row = max(0, int(top // self.cell_h))
        last_row = int(bottom // self.cell_h) + 1
        x_off = max(0, (width - cols * self.cell_w) // 2)
        wanted = []
        for row in range(first_row, last_row + 1):
            for col in range(cols):
                i = row * cols + col
                if i >= len(self.ids):
                    break
                pid = self.ids[i]
                x = x_off + col * self.cell_w
                y = row * self.cell_h
                sel = pid in self.selected
                if sel:
                    c.create_rectangle(x + 2, y + 2, x + self.cell_w - 2, y + self.cell_h - 2,
                                       fill=P["sel_fill"], outline=P["accent"], width=2)
                if i == self.cursor:
                    c.create_rectangle(x + 1, y + 1, x + self.cell_w - 1, y + self.cell_h - 1,
                                       outline=P["muted"], dash=(2, 2))
                key = (pid, self.size)
                img = self.images.get(key)
                cx, cy = x + self.cell_w // 2, y + self.PAD + self.size // 2
                if img is not None:
                    self.images.move_to_end(key)
                    c.create_image(cx, cy, image=img)
                else:
                    c.create_rectangle(cx - self.size // 2 + 10, cy - self.size // 2 + 10,
                                       cx + self.size // 2 - 10, cy + self.size // 2 - 10,
                                       fill=P["placeholder"], outline="")
                    wanted.append(key)
                m = self.meta.get(pid)
                label = (m[4] or "")[:10] if m else ""
                c.create_text(cx, y + self.PAD * 2 + self.size + 2, text=label, fill=P["muted"],
                              font=("", 8), anchor="n")
        for key in reversed(wanted):
            if key not in self.pending:
                self.pending.add(key)
                self.req_q.put(key)

    def _thumb_worker(self):
        while True:
            key = self.req_q.get()
            pid, size = key
            m = self.meta.get(pid)
            img = None
            if m and size == self.size:
                path, fsize, mtime = m[0], m[1], m[2]
                tp = thumbs.make_thumb(self.app.cache_dir, path, fsize, mtime)
                if tp:
                    try:
                        with Image.open(tp) as im:
                            im = im.convert("RGB")
                            im.thumbnail((size, size), Image.LANCZOS)
                            img = im.copy()
                    except Exception:
                        img = None
                if img is None:
                    img = Image.new("RGB", (size, size), P["thumb_error"])
            self.app.worker.ui(lambda key=key, img=img: self._got(key, img))

    def _got(self, key, img):
        self.pending.discard(key)
        if img is None or key[1] != self.size:
            return
        self.images[key] = ImageTk.PhotoImage(img)
        while len(self.images) > 600:
            self.images.popitem(last=False)
        self._schedule_redraw()

    def _schedule_redraw(self):
        if not getattr(self, "_redraw_pending", False):
            self._redraw_pending = True

            def go():
                self._redraw_pending = False
                self.redraw()

            self.after(30, go)

    def invalidate(self, pid: int):
        for key in [k for k in self.images if k[0] == pid]:
            del self.images[key]

    # ----------------------------------------------------------------- selection
    def index_at(self, e) -> Optional[int]:
        width = self.canvas.winfo_width()
        x_off = max(0, (width - self.cols * self.cell_w) // 2)
        x = self.canvas.canvasx(e.x) - x_off
        y = self.canvas.canvasy(e.y)
        if x < 0 or x >= self.cols * self.cell_w:
            return None
        i = int(y // self.cell_h) * self.cols + int(x // self.cell_w)
        return i if 0 <= i < len(self.ids) else None

    def _click(self, e, ctrl=False, shift=False):
        if not self.ids and self.empty_click:
            self.empty_click()
            return
        self.canvas.focus_set()
        i = self.index_at(e)
        if i is None:
            if not ctrl and not shift:
                self.set_selection([])
            return
        pid = self.ids[i]
        if shift and self.anchor is not None:
            a, b = sorted((self.anchor, i))
            sel = set(self.ids[a:b + 1])
            if ctrl:
                sel |= self.selected
            self.selected = sel
        elif ctrl:
            self.selected ^= {pid}
            self.anchor = i
        else:
            self.selected = {pid}
            self.anchor = i
        self.cursor = i
        self.redraw()
        self.on_select()

    def _double(self, e):
        i = self.index_at(e)
        if i is not None:
            self.on_open(self.ids[i])

    def _right(self, e):
        i = self.index_at(e)
        if i is not None and self.ids[i] not in self.selected:
            self.selected = {self.ids[i]}
            self.cursor = self.anchor = i
            self.redraw()
            self.on_select()
        if self.selected:
            self.on_context(e)

    def _move(self, d, e):
        if not self.ids:
            return
        i = 0 if self.cursor is None else min(max(self.cursor + d, 0), len(self.ids) - 1)
        self._goto(i, e)

    def _goto(self, i, e):
        if not self.ids:
            return
        i = min(max(i, 0), len(self.ids) - 1)
        shift = bool(e.state & 0x0001)
        if shift and self.anchor is not None:
            a, b = sorted((self.anchor, i))
            self.selected = set(self.ids[a:b + 1])
        else:
            self.selected = {self.ids[i]}
            self.anchor = i
        self.cursor = i
        self.scroll_to_index(i)
        self.on_select()

    def select_all(self):
        self.selected = set(self.ids)
        self.redraw()
        self.on_select()
        return "break"

    def set_selection(self, ids):
        self.selected = set(ids) & set(self.ids)
        self.redraw()
        self.on_select()

    def selected_in_order(self) -> list[int]:
        return [pid for pid in self.ids if pid in self.selected]


# =============================================================================== tag editor
class TagPanel(ttk.Frame):
    def __init__(self, master, app: "App"):
        super().__init__(master)
        self.app = app
        self.ids: list[int] = []
        ttk.Label(self, text="태그", font=("", 10, "bold")).pack(anchor="w")
        self.chips = ttk.Frame(self)
        self.chips.pack(fill="x", pady=(2, 4))
        row = ttk.Frame(self)
        row.pack(fill="x")
        self.entry = ttk.Combobox(row, postcommand=self._fill_values)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.add())
        self.add_btn = ttk.Button(row, text="추가", width=5, command=self.add)
        self.add_btn.pack(side="left", padx=(4, 0))
        self.hint = ttk.Label(self, text="쉼표(,)로 여러 개를 한 번에 넣을 수 있어요", foreground=P["muted"])
        self.hint.pack(anchor="w")
        self.recent = ttk.Frame(self)
        self.recent.pack(anchor="w", fill="x", pady=(4, 0))
        self.sugg = ttk.Frame(self)
        self.sugg.pack(anchor="w", fill="x", pady=(6, 0))
        self.set_photos([])

    def _answer(self, label_id: int, name: str, yes: bool):
        pid = self.ids[0]
        self.app.lib.answer_labels([(pid, label_id)], "confirmed" if yes else "rejected")
        if yes:
            self.app.add_tags([pid], [name])
        else:
            self.set_photos(self.ids)
        self.app.refresh_object_suggestions()

    def _fill_values(self):
        typed = self.entry.get().strip().lower()
        names = self.app.lib.all_tag_names()
        if typed:
            names = [n for n in names if typed in n.lower()]
        self.entry["values"] = names[:200]

    def set_photos(self, ids: list[int]):
        self.ids = ids
        for c in self.chips.winfo_children():
            c.destroy()
        state = "normal" if ids else "disabled"
        self.entry.configure(state=state)
        self.add_btn.configure(state=state)
        for c in list(self.recent.winfo_children()) + list(self.sugg.winfo_children()):
            c.destroy()
        if len(ids) == 1:
            found = self.app.lib.suggestions_for(ids[0])
            if found:
                ttk.Label(self.sugg, text="이런 것 같아요 (✓ 맞아요, ✕ 아니에요)", style="Muted.TLabel").pack(anchor="w")
                line = ttk.Frame(self.sugg)
                line.pack(anchor="w")
                for lid, name, _score in found[:6]:
                    chip = tk.Frame(line, background=P["chip_part"], padx=4, pady=1)
                    chip.pack(side="left", padx=(0, 4), pady=2)
                    tk.Label(chip, text=f"{name}?", background=P["chip_part"], foreground=P["text"]).pack(side="left")
                    ok = tk.Label(chip, text="✓", background=P["chip_part"], foreground=P["ok"], cursor="hand2")
                    ok.pack(side="left", padx=(4, 0))
                    ok.bind("<Button-1>", lambda e, lid=lid, name=name: self._answer(lid, name, True))
                    no = tk.Label(chip, text="✕", background=P["chip_part"], foreground=P["danger"], cursor="hand2")
                    no.pack(side="left", padx=(4, 0))
                    no.bind("<Button-1>", lambda e, lid=lid, name=name: self._answer(lid, name, False))
        recent = self.app.settings.get("recent_tags", [])[:6] if ids else []
        if recent:
            ttk.Label(self.recent, text="최근 태그", style="Muted.TLabel").pack(anchor="w")
            line = ttk.Frame(self.recent)
            line.pack(anchor="w", fill="x")
            for i, t in enumerate(recent):
                ttk.Button(line, text=f"+ {t}", command=lambda t=t: self.app.add_tags(self.ids, [t])).grid(
                    row=i // 3, column=i % 3, sticky="w", padx=(0, 4), pady=2)
        if not ids:
            ttk.Label(self.chips, text="사진을 고르면 태그를 달 수 있어요", foreground=P["muted"]).pack(anchor="w")
            return
        per = self.app.lib.tags_for_many(ids)
        counts: dict[str, int] = {}
        for tags in per.values():
            for t in tags:
                counts[t] = counts.get(t, 0) + 1
        if not counts:
            ttk.Label(self.chips, text="아직 태그가 없어요", foreground=P["muted"]).pack(anchor="w")
            return
        wrap = tk.Frame(self.chips, background=P["bg"])
        wrap.pack(fill="x")
        x_line = tk.Frame(wrap, background=P["bg"])
        x_line.pack(fill="x", anchor="w")
        used = 0
        maxw = 300
        for name in sorted(counts, key=str.lower):
            n = counts[name]
            label = name if n == len(ids) else f"{name} ({n}/{len(ids)})"
            est = len(label) * 9 + (60 if n != len(ids) else 40)
            if used + est > maxw and used > 0:
                x_line = tk.Frame(wrap, background=P["bg"])
                x_line.pack(fill="x", anchor="w")
                used = 0
            used += est
            bg = P["chip_full"] if n == len(ids) else P["chip_part"]
            chip = tk.Frame(x_line, background=bg, padx=4, pady=1)
            chip.pack(side="left", padx=2, pady=2)
            tk.Label(chip, text=label, background=bg, foreground=P["text"]).pack(side="left")
            x = tk.Label(chip, text="✕", background=bg, foreground=P["danger"], cursor="hand2")
            x.pack(side="left", padx=(3, 0))
            x.bind("<Button-1>", lambda e, t=name: self.remove(t))
            if n != len(ids):
                plus = tk.Label(chip, text="＋", background=bg, foreground=P["ok"], cursor="hand2")
                plus.pack(side="left", padx=(3, 0))
                plus.bind("<Button-1>", lambda e, t=name: self.app.add_tags(self.ids, [t]))

    def add(self):
        text = self.entry.get()
        names = [clean_tag(t) for t in text.replace("，", ",").split(",")]
        names = [n for n in names if n]
        if names and self.ids:
            self.app.add_tags(self.ids, names)
        self.entry.set("")

    def remove(self, name):
        self.app.remove_tags(self.ids, [name])

    def focus(self):
        self.entry.focus_set()


# =============================================================================== viewer
class Viewer(tk.Toplevel):
    def __init__(self, app: "App", ids: list[int], start: int):
        super().__init__(app.root)
        self.app, self.ids, self.i = app, ids, start
        self.title("크게 보기")
        self.geometry("1100x800")
        remember_place(self, app, "viewer", size=True)
        self.configure(background="black")
        self.label = tk.Label(self, background="black")
        self.label.pack(fill="both", expand=True)
        self.info = tk.Label(self, background="#222", foreground="white", anchor="w", padx=8)
        self.info.pack(fill="x")
        # tags right here: what this photo has, a box to add more, and the tags used most recently
        tagbar = ttk.Frame(self, padding=(8, 6))
        tagbar.pack(fill="x")
        ttk.Label(tagbar, text="태그", style="Section.TLabel").pack(side="left")
        self.chips = ttk.Frame(tagbar)
        self.chips.pack(side="left", padx=(8, 8))
        self.tag_entry = ttk.Combobox(tagbar, width=18, postcommand=self._fill_tags)
        self.tag_entry.pack(side="left")
        self.tag_entry.bind("<Return>", lambda e: self.add_tag())
        ttk.Button(tagbar, text="추가", command=self.add_tag).pack(side="left", padx=(4, 12))
        ttk.Button(tagbar, text="🗑 삭제함으로", command=self.delete_current).pack(side="right")
        self.recent = ttk.Frame(tagbar)
        self.recent.pack(side="left")
        self.bind("<Left>", lambda e: self._key_go(e, -1))
        self.bind("<Right>", lambda e: self._key_go(e, 1))
        self.bind("<KeyPress-t>", lambda e: None if self._typing(e) else (self.tag_entry.focus_set(), "break")[1])
        self.bind("<Escape>", lambda e: self.focus_set() if self._typing(e) else self.destroy())
        self.bind("<Delete>", lambda e: None if self._typing(e) else self.delete_current())
        self.bind("<Configure>", lambda e: self._resize())
        self._img = None
        self._pil = None
        self._job = None
        self.focus_set()
        self.show()

    def _typing(self, e) -> bool:
        return isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Combobox))

    def _key_go(self, e, d):
        if not self._typing(e):
            self.go(d)

    def go(self, d):
        self.i = min(max(self.i + d, 0), len(self.ids) - 1)
        self.show()

    def delete_current(self):
        """Move this photo to the 삭제함 and show the next one."""
        pid = self.ids[self.i]

        def after(moved: set):
            if pid not in moved or not self.winfo_exists():
                return
            self.ids = [i for i in self.ids if i != pid]
            if not self.ids:
                self.destroy()
                return
            self.i = min(self.i, len(self.ids) - 1)
            self.show()

        self.app.delete_photos([pid], parent=self, after=after)

    def _fill_tags(self):
        typed = self.tag_entry.get().strip().lower()
        names = self.app.lib.all_tag_names()
        self.tag_entry["values"] = [n for n in names if typed in n.lower()][:200] if typed else names[:200]

    def add_tag(self, name: Optional[str] = None):
        names = [name] if name else [t for t in self.tag_entry.get().split(",") if clean_tag(t)]
        if not names:
            return
        self.app.add_tags([self.ids[self.i]], names)
        self.tag_entry.set("")
        self.show_tags()

    def remove_tag(self, name: str):
        self.app.remove_tags([self.ids[self.i]], [name])
        self.show_tags()

    def show_tags(self):
        pid = self.ids[self.i]
        have = self.app.lib.tags_of(pid)
        for w in list(self.chips.winfo_children()) + list(self.recent.winfo_children()):
            w.destroy()
        if not have:
            ttk.Label(self.chips, text="없음", style="Muted.TLabel").pack(side="left")
        for t in have:
            chip = tk.Frame(self.chips, background=P["chip_full"], padx=4, pady=1)
            chip.pack(side="left", padx=2)
            tk.Label(chip, text=t, background=P["chip_full"], foreground=P["text"]).pack(side="left")
            x = tk.Label(chip, text="✕", background=P["chip_full"], foreground=P["danger"], cursor="hand2")
            x.pack(side="left", padx=(3, 0))
            x.bind("<Button-1>", lambda e, t=t: self.remove_tag(t))
        recent = [t for t in self.app.settings.get("recent_tags", []) if t.lower() not in {h.lower() for h in have}]
        if recent:
            ttk.Label(self.recent, text="최근", style="Muted.TLabel").pack(side="left", padx=(0, 4))
        for t in recent[:6]:
            ttk.Button(self.recent, text=f"+ {t}", command=lambda t=t: self.add_tag(t)).pack(side="left", padx=2)

    def show(self):
        pid = self.ids[self.i]
        p = self.app.lib.get_photo(pid)
        if not p:
            return
        tags = ", ".join(self.app.lib.tags_of(pid))
        people = ", ".join(self.app.lib.persons_in_photo(pid))
        extra = (f"   태그: {tags}" if tags else "") + (f"   인물: {people}" if people else "")
        self.info.configure(text=f"{self.i + 1}/{len(self.ids)}   {p.taken_at}   {p.filename}{extra}   (← → 넘기기, T 태그, Del 삭제함으로, Esc 닫기)")
        self.show_tags()
        path = p.path

        def load():
            return thumbs.load_preview(path, 2400)

        def done(im):
            if self.winfo_exists() and self.ids[self.i] == pid:
                self._pil = im
                self._resize()

        self.app.worker.run(load, done)

    def _resize(self):
        if self._pil is None:
            return
        w, h = max(100, self.label.winfo_width()), max(100, self.label.winfo_height())
        im = self._pil.copy()
        im.thumbnail((w, h), Image.LANCZOS)
        self._img = ImageTk.PhotoImage(im)
        self.label.configure(image=self._img)


# =============================================================================== main app
class App:
    def __init__(self, root: tk.Tk, db_file: Optional[Path] = None):
        self.root = root
        self.settings, self._settings_broken = paths.load_settings()
        if self._settings_broken or self.settings.get("tag_storage") not in (None, tagsync.DB_AND_FILE, tagsync.DB_ONLY):
            # never fall back to writing into photo files when we can't tell what the user chose
            self._settings_broken = True
            self.settings["tag_storage"] = tagsync.DB_ONLY
        self.settings.setdefault("tag_storage", tagsync.DB_AND_FILE)
        self.settings.setdefault("group_threshold", faces.DEFAULT_GROUP_THRESHOLD)
        self.settings.setdefault("suggest_threshold", faces.DEFAULT_SUGGEST_THRESHOLD)
        self.lib = Library(db_file or paths.db_path())
        self.lib.ensure_labels(labels_mod.BUILTIN)
        self.cache_dir = paths.cache_dir()
        self.worker = Worker(root)
        self.filter: dict = {}
        self.filter_label = "전체 사진"
        self.busy: dict[str, bool] = {}
        self.stop_flags: dict[str, bool] = {}
        self.file_tag_failures: list[tuple[str, str]] = []
        self._tag_write_q: "queue.Queue[list[int]]" = queue.Queue()
        threading.Thread(target=self._tag_writer, daemon=True).start()

        root.title(APP_TITLE)
        root.geometry(self.settings.get("geometry", "1400x860"))
        root.minsize(900, 600)
        self._style()
        self._menu()
        self._layout()
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.dnd_ok = enable_dnd(root)
        accept_folder_drops(root, self.folders_dropped, self.dnd_ok)
        root.bind_all("<Control-f>", lambda e: (self.search_entry.focus_set(), self.search_entry.select_range(0, "end")))
        root.bind("<KeyPress-t>", self._tag_shortcut)
        self.refresh_sidebar()
        self.refresh_photos(keep_selection=False)
        if self.lib.roots() and self.settings.get("auto_rescan", True):
            self.root.after(800, lambda: self.rescan(quiet=True))  # pick up photos added since last time
        self.root.after(1500, self.check_server_status)
        if self._settings_broken:
            self.root.after(400, lambda: messagebox.showwarning(
                APP_TITLE, "설정 파일을 읽지 못했어요.\n\n안전을 위해 태그는 당분간 데이터베이스에만 저장하고, 사진 파일은 바꾸지 않아요.\n"
                           "설정 → 설정…에서 태그 저장 방식을 다시 골라 주세요."))

    # ----------------------------------------------------------------- setup
    def _style(self):
        ui_theme.apply(self.root, self.settings.get("theme", "system"))

    def _menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=False)
        f.add_command(label="폴더 추가…", command=self.add_folder)
        f.add_command(label="다시 스캔", command=self.rescan)
        f.add_separator()
        f.add_command(label="삭제함…", command=self.open_trash)
        f.add_separator()
        f.add_command(label="끝내기", command=self.quit)
        m.add_cascade(label="파일", menu=f)
        o = tk.Menu(m, tearoff=False)
        o.add_command(label="1단계: 날짜별 정리…", command=lambda: OrganizeDialog(self, "date"))
        o.add_command(label="2단계: 인물별 정리…", command=lambda: OrganizeDialog(self, "person"))
        o.add_command(label="여행별 정리…", command=lambda: OrganizeDialog(self, "trip"))
        m.add_cascade(label="정리", menu=o)
        p = tk.Menu(m, tearoff=False)
        p.add_command(label="인물 분석 시작", command=self.analyze_faces)
        p.add_command(label="인물 관리…", command=self.open_people)
        p.add_separator()
        p.add_command(label="인물 정보 모두 지우기…", command=self.clear_faces)
        m.add_cascade(label="인물", menu=p)
        ob = tk.Menu(m, tearoff=False)
        ob.add_command(label="음식·사물 분석 시작", command=self.analyze_objects)
        ob.add_command(label="음식·사물 제안 확인…", command=self.open_objects)
        ob.add_separator()
        ob.add_command(label="모델 파일 지우기…", command=self.remove_model)
        m.add_cascade(label="음식·사물", menu=ob)
        v = tk.Menu(m, tearoff=False)
        v.add_command(label="사진 목록", command=lambda: self.center.select(self.grid))
        v.add_command(label="지도", command=lambda: self.center.select(self.map))
        m.add_cascade(label="보기", menu=v)
        s = tk.Menu(m, tearoff=False)
        s.add_command(label="설정…", command=lambda: SettingsDialog(self))
        m.add_cascade(label="설정", menu=s)
        h = tk.Menu(m, tearoff=False)
        h.add_command(label="검색 방법", command=self.search_help)
        h.add_command(label="정보", command=lambda: messagebox.showinfo(
            APP_TITLE, f"{APP_TITLE} {__version__}\n\n데이터 위치:\n{paths.data_dir()}"))
        m.add_cascade(label="도움말", menu=h)
        self.root.configure(menu=m)

    def _layout(self):
        bar = ttk.Frame(self.root, padding=(10, 8))
        bar.pack(fill="x")
        ttk.Button(bar, text="📁 폴더 추가", command=self.add_folder, style="Accent.TButton").pack(side="left")
        ttk.Button(bar, text="⟳ 다시 스캔", command=self.rescan).pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="검색").pack(side="left")
        self.search_var = tk.StringVar()
        self.search_entry = ttk.Entry(bar, textvariable=self.search_var, width=34)
        self.search_entry.pack(side="left", padx=4)
        self.search_entry.bind("<Return>", lambda e: self.refresh_photos(keep_selection=False))
        self.search_var.trace_add("write", lambda *a: self._debounce("search", 350,
                                                                     lambda: self.refresh_photos(False)))
        ttk.Button(bar, text="?", width=2, command=self.search_help).pack(side="left")
        ttk.Label(bar, text="  정렬").pack(side="left")
        self.sort_var = tk.StringVar(value=SORT_LABELS.get(self.settings.get("sort", "taken_desc")))
        sort = ttk.Combobox(bar, textvariable=self.sort_var, values=list(SORT_LABELS.values()),
                            state="readonly", width=15)
        sort.pack(side="left", padx=4)
        sort.bind("<<ComboboxSelected>>", lambda e: self.refresh_photos(True))
        ttk.Label(bar, text="  크기").pack(side="left")
        self.size_var = tk.IntVar(value=int(self.settings.get("thumb_size", 150)))
        ttk.Scale(bar, from_=90, to=300, variable=self.size_var, length=110,
                  command=lambda v: self._debounce("size", 120, lambda: self.grid.set_size(self.size_var.get()))
                  ).pack(side="left")
        ttk.Button(bar, text="⚙", width=3, command=lambda: SettingsDialog(self)).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="정리…", command=self._organize_menu).pack(side="right")
        ttk.Button(bar, text="🍽 음식·사물", command=self.open_objects).pack(side="right", padx=(4, 0))
        ttk.Button(bar, text="👤 인물", command=self.open_people).pack(side="right", padx=4)
        ttk.Button(bar, text="🗺 지도", command=self.toggle_map).pack(side="right")
        self.server_var = tk.StringVar()
        self.server_label = ttk.Label(bar, textvariable=self.server_var, style="Muted.TLabel", cursor="hand2")
        self.server_label.pack(side="right", padx=10)
        self.server_label.bind("<Button-1>", lambda e: SettingsDialog(self))

        self.status_var = tk.StringVar()
        self.task_var = tk.StringVar()
        sb = ttk.Frame(self.root)
        sb.pack(fill="x", side="bottom")
        ttk.Label(sb, textvariable=self.status_var, style="Status.TLabel").pack(side="left", fill="x", expand=True)
        self.stop_btn = ttk.Button(sb, text="멈추기", command=self.stop_job)
        self.job_bar = ttk.Progressbar(sb, length=180, mode="determinate")
        ttk.Label(sb, textvariable=self.task_var, style="Status.TLabel").pack(side="right")
        self._job = None  # the job the status bar shows: "scan" or "faces"

        main = ttk.PanedWindow(self.root, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, padding=(4, 0))
        self.tree = ttk.Treeview(left, show="tree", selectmode="browse")
        tsb = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=tsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        tsb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._tree_select)
        self.tree.bind("<Button-3>", self._tree_menu)
        main.add(left, weight=0)

        self.center = ttk.Notebook(main)
        self.grid = ThumbGrid(self.center, self)
        self.grid.on_select = lambda: self._debounce("select", 120, self.show_selection)
        self.grid.on_open = self.open_viewer
        self.grid.on_context = self._grid_menu
        self.grid.on_photos_changed = self._photos_changed
        self.grid.on_delete = lambda: self.delete_photos(self.grid.selected_in_order())
        self.center.add(self.grid, text="  사진  ")
        self.map = mapview.MapView(self.center, paths.tile_dir(), online=self.settings.get("map_tiles") is True)
        self.map.on_pick = self._map_pick
        self.map.on_open = self.open_viewer
        self.map.empty_text = ("지금 보이는 사진 중에 위치 정보가 있는 사진이 없어요.\n"
                               "휴대폰 카메라의 '위치 태그' 설정을 켜고 찍은 사진에 위치가 들어 있어요.")
        self.center.add(self.map, text="  지도  ")
        self.center.bind("<<NotebookTabChanged>>", lambda e: self._map_tab_changed())
        self._map_dirty = True
        main.add(self.center, weight=1)

        right = ttk.Frame(main, padding=8, width=340)
        pbox = tk.Frame(right, width=324, height=324, background=P["placeholder"])
        pbox.pack_propagate(False)
        pbox.pack(anchor="n")
        self.preview = tk.Label(pbox, background=P["placeholder"], foreground=P["muted"], text="사진을 고르세요")
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Double-Button-1>", lambda e: self.grid.cursor is not None and
                          self.open_viewer(self.grid.ids[self.grid.cursor]))
        self.info = ttk.Label(right, text="", justify="left", wraplength=320)
        self.info.pack(fill="x", pady=6)
        self.people_label = ttk.Label(right, text="", justify="left", wraplength=320, foreground=P["accent_text"])
        self.people_label.pack(fill="x")
        self.tags = TagPanel(right, self)
        self.tags.pack(fill="x", pady=(8, 0))
        self.open_btn = ttk.Button(right, text="탐색기에서 보기", command=self._open_selected)
        self.open_btn.pack(anchor="w", pady=(10, 0))
        main.add(right, weight=0)
        self.tree.column("#0", width=240)
        self._main_pane = main
        self.root.after(50, self._place_sashes)


    def _place_sashes(self):
        w = self._main_pane.winfo_width()
        if w < 50:
            self.root.after(50, self._place_sashes)
            return
        try:
            self._main_pane.sashpos(0, 250)
            self._main_pane.sashpos(1, w - 360)
        except tk.TclError:
            pass

    def _organize_menu(self):
        m = tk.Menu(self.root, tearoff=False)
        m.add_command(label="1단계: 날짜별 정리…", command=lambda: OrganizeDialog(self, "date"))
        m.add_command(label="2단계: 인물별 정리…", command=lambda: OrganizeDialog(self, "person"))
        m.add_command(label="여행별 정리…", command=lambda: OrganizeDialog(self, "trip"))
        m.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())

    def _debounce(self, name, ms, fn):
        job = getattr(self, f"_job_{name}", None)
        if job:
            self.root.after_cancel(job)
        setattr(self, f"_job_{name}", self.root.after(ms, fn))

    def _tag_shortcut(self, e):
        if isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        if self.grid.selected:
            self.tags.focus()
            return "break"

    # ----------------------------------------------------------------- sidebar
    def refresh_sidebar(self):
        t = self.tree
        open_state = {iid: t.item(iid, "open") for iid in t.get_children("")} if t.get_children("") else {}
        for top in ("people",):
            if t.exists(top):
                stack = list(t.get_children(top))
                while stack:
                    iid = stack.pop()
                    if iid.startswith("pfolder:"):
                        open_state[iid] = t.item(iid, "open")
                        stack.extend(t.get_children(iid))
        sel = t.selection()
        t.delete(*t.get_children())
        self._tree_filters = {}

        def add(parent, iid, text, flt=None, open_=False):
            t.insert(parent, "end", iid=iid, text=text, open=open_state.get(iid, open_))
            if flt is not None:
                self._tree_filters[iid] = flt

        add("", "all", f"전체 사진 ({self.lib.count_photos():,})", {})
        add("", "folders", "📁 폴더", open_=True)
        for rid, path in self.lib.roots():
            add("folders", f"root:{rid}", path, {"root_id": rid})
        add("", "tags", "🏷 태그", open_=True)
        add("tags", "untagged", f"태그 없는 사진 ({self.lib.untagged_count():,})", {"untagged": True})
        for name, n in self.lib.tag_counts():
            add("tags", f"tag:{name}", f"{name} ({n:,})", {"tag": name})
        add("", "people", "👤 인물", open_=True)
        rows = self.lib.person_rows()
        for folder in self.lib.person_folders():
            parent = f"pfolder:{folder.rsplit('/', 1)[0]}" if "/" in folder else "people"
            members = sum(1 for r in rows if in_folder(r[3], folder))
            add(parent, f"pfolder:{folder}", f"📂 {folder.split('/')[-1]} ({members}명)",
                {"person_folder": folder}, open_=True)
        for pid, name, n, folder in rows:
            add(f"pfolder:{folder}" if folder else "people", f"person:{pid}", f"{name} ({n:,})", {"person": name})
        add("people", "people_manage", "인물 관리…")
        add("", "trips", "✈ 여행")
        found = self.trips()
        for tr in found:
            add("trips", f"trip:{tr.key}", f"{tr.date_range} {tr.title} ({len(tr.photo_ids):,})",
                {"ids": tuple(tr.photo_ids)})
        if not found:
            add("trips", "trips_none", "아직 없어요 (위치가 있는 사진으로 찾아요)")
        add("", "dates", "📅 날짜")
        years: dict[str, list] = {}
        for month, n in self.lib.month_counts():
            years.setdefault(month[:4], []).append((month, n))
        for y, months in years.items():
            add("dates", f"year:{y}", f"{y} ({sum(n for _, n in months):,})", {"month": y})
            for month, n in months:
                add(f"year:{y}", f"month:{month}", f"{month[5:]}월 ({n:,})", {"month": month})
        add("", "cameras", "📷 카메라")
        for cam, n in self.lib.camera_counts():
            add("cameras", f"cam:{cam}", f"{cam or '(알 수 없음)'} ({n:,})", {"camera": cam})
        add("", "located", f"📍 위치 있는 사진 ({self.lib.location_count():,})", {"has_location": True})
        add("", "trash", f"🗑 삭제함 ({self.lib.trash_count():,})")
        if sel and t.exists(sel[0]):
            t.selection_set(sel[0])
        elif not sel:
            pass

    # ------------------------------------------------------------------ trips and people folders
    def trips(self) -> list:
        """Trips found from photo dates and locations, cached until photos, names or settings change."""
        stamp = self.lib.q("SELECT COUNT(*), MAX(id), SUM(lat IS NOT NULL), MAX(mtime) FROM photos WHERE missing=0")[0]
        names = self.lib.trip_names()
        gap = float(self.settings.get("trip_gap_hours", trips_mod.GAP_HOURS))
        home_km = float(self.settings.get("trip_home_km", trips_mod.HOME_KM))
        key = (tuple(stamp), tuple(sorted(names.items())), gap, home_km)
        if getattr(self, "_trips_key", None) != key:
            try:
                found = trips_mod.find_trips(self.lib.located_photos(), gap_hours=gap, home_km=home_km, names=names)
            except Exception as e:  # never let trip finding break the main window
                print("trips:", e, file=sys.stderr)
                found = []
            self._trips_key, self._trips = key, found
        return self._trips

    def rename_trip(self, day: str, reset: bool = False):
        trip = next((t for t in self.trips() if t.key == day), None)
        if trip is None:
            return
        if reset:
            self.lib.set_trip_name(day, None)
        else:
            new = ask_string(self, self.root, "trip_name", APP_TITLE,
                             f"{trip.date_range} 여행의 이름 (비우면 자동 이름 ‘{trip.auto_name}’)", initial=trip.title)
            if new is None:
                return
            self.lib.set_trip_name(day, None if new.strip() == trip.auto_name else new)
        self.refresh_sidebar()

    def ask_person_folder(self, parent, person_ids: list[int], after: Optional[Callable[[], None]] = None):
        if not person_ids:
            return
        rows = {r[0]: r for r in self.lib.person_rows()}
        current = rows[person_ids[0]][3] if person_ids[0] in rows else ""
        who = rows[person_ids[0]][1] if len(person_ids) == 1 and person_ids[0] in rows else f"인물 {len(person_ids)}명"
        new = ask_string(self, parent, "person_folder", APP_TITLE,
                         f"‘{who}’을(를) 넣을 폴더 이름\n하위 폴더는 ‘회사/영업팀’처럼 써요. 비우면 폴더에서 빼요.",
                         initial=current, values=self.lib.person_folders())
        if new is None:
            return
        self.lib.set_person_folder(person_ids, new)
        self.refresh_sidebar()
        if after:
            after()

    def rename_person_folder(self, parent, folder: str, after: Optional[Callable[[], None]] = None):
        new = ask_string(self, parent, "person_folder", APP_TITLE,
                         f"‘{folder}’ 폴더의 새 이름 (안의 인물과 하위 폴더도 함께 옮겨져요)", initial=folder)
        if new is None or not clean_folder(new) or clean_folder(new) == folder:
            return
        self.lib.rename_person_folder(folder, new)
        self.refresh_sidebar()
        if after:
            after()

    def ungroup_person_folder(self, folder: str, after: Optional[Callable[[], None]] = None):
        parent = folder.rsplit("/", 1)[0] if "/" in folder else ""
        self.lib.rename_person_folder(folder, parent)  # people and sub-folders move up one level
        self.refresh_sidebar()
        if after:
            after()

    def _tree_select(self, e=None):
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        if iid == "people_manage":
            self.open_people()
            return
        if iid == "trash":
            self.tree.selection_remove(iid)  # so a second click opens it again
            self.open_trash()
            return
        if iid in self._tree_filters:
            new = self._tree_filters[iid]
            if new != self.filter:
                self.filter = new
                self.filter_label = self.tree.item(iid, "text")
                self.refresh_photos(keep_selection=False)

    def _tree_menu(self, e):
        iid = self.tree.identify_row(e.y)
        if not iid:
            return
        m = tk.Menu(self.root, tearoff=False)
        if iid.startswith("tag:"):
            name = iid[4:]
            m.add_command(label=f"'{name}' 이름 바꾸기…", command=lambda: self.rename_tag(name))
            m.add_command(label=f"'{name}' 태그 지우기…", command=lambda: self.delete_tag(name))
        elif iid.startswith("root:"):
            rid = int(iid[5:])
            m.add_command(label="이 폴더 다시 스캔", command=self.rescan)
            m.add_command(label="목록에서 빼기…", command=lambda: self.remove_root(rid))
        elif iid.startswith("person:"):
            pid = int(iid[7:])
            m.add_command(label="폴더에 넣기…", command=lambda: self.ask_person_folder(self.root, [pid]))
            m.add_command(label="인물 관리…", command=self.open_people)
        elif iid.startswith("pfolder:"):
            folder = iid[8:]
            m.add_command(label="폴더 이름 바꾸기…", command=lambda: self.rename_person_folder(self.root, folder))
            m.add_command(label="폴더 풀기 (인물은 남겨요)", command=lambda: self.ungroup_person_folder(folder))
            m.add_command(label="이 폴더 인물별로 정리…",
                          command=lambda: OrganizeDialog(self, "person", person_folder=folder))
        elif iid.startswith("trip:"):
            day = iid[5:]
            m.add_command(label="여행 이름 바꾸기…", command=lambda: self.rename_trip(day))
            m.add_command(label="자동 이름으로 되돌리기", command=lambda: self.rename_trip(day, reset=True))
            m.add_command(label="이 여행 정리…", command=lambda: OrganizeDialog(self, "trip", trip_key=day))
            m.add_separator()
            m.add_command(label="여행 찾기 기준…", command=lambda: SettingsDialog(self))
        elif iid in ("trips", "trips_none"):
            m.add_command(label="여행별 정리…", command=lambda: OrganizeDialog(self, "trip"))
            m.add_command(label="여행 찾기 기준…", command=lambda: SettingsDialog(self))
        else:
            return
        m.tk_popup(e.x_root, e.y_root)

    # ----------------------------------------------------------------- photos
    def current_sort(self) -> str:
        label = self.sort_var.get()
        for k, v in SORT_LABELS.items():
            if v == label:
                return k
        return "taken_desc"

    def refresh_photos(self, keep_selection=True):
        query = self.search_var.get()
        ids = self.lib.search(query, sort=self.current_sort(), **self.filter)
        rows = {}
        for chunk_start in range(0, len(ids), 900):
            chunk = ids[chunk_start:chunk_start + 900]
            marks = ",".join("?" * len(chunk))
            for r in self.lib.q(f"SELECT id, path, size, mtime, filename, taken_at FROM photos WHERE id IN ({marks})",
                                chunk):
                rows[r[0]] = (r[1], r[2], r[3], r[4], r[5])
        if not self.lib.roots():
            self.grid.empty_click = self.add_folder
            self.grid.empty_text = "‘📁 폴더 추가’를 눌러 사진 폴더를 등록해 주세요."
        else:
            self.grid.empty_click = None
            self.grid.empty_text = "조건에 맞는 사진이 없어요."
        self.grid.set_photos(ids, rows, keep_selection=keep_selection)
        self.update_status()

    def update_status(self):
        n = len(self.grid.ids)
        s = len(self.grid.selected)
        text = f"{self.filter_label.split(' (')[0]} · {n:,}장"
        if s:
            text += f" 중 {s:,}장 선택"
        if self.settings.get("tag_storage") == tagsync.DB_ONLY:
            text += " · 태그: 데이터베이스만"
        else:
            text += " · 태그: 데이터베이스+파일"
        if self.file_tag_failures:
            text += f" · 파일에 못 쓴 사진 {len(self.file_tag_failures)}장"
        if hasattr(self, "map") and self.map_visible():
            text += f" · 지도에 {len(self.map.points):,}장"

        self.status_var.set(text)

    def show_selection(self):
        ids = self.grid.selected_in_order()
        self.update_status()
        self.map.set_highlight(ids)
        self.tags.set_photos(ids)
        if not ids:
            self.preview.configure(image="", text="사진을 고르세요")
            self._preview_img = None
            self.info.configure(text="")
            self.people_label.configure(text="")
            return
        pid = self.grid.ids[self.grid.cursor] if self.grid.cursor is not None and \
            self.grid.ids[self.grid.cursor] in self.grid.selected else ids[0]
        p = self.lib.get_photo(pid)
        if not p:
            return
        src = "" if p.taken_source == "exif" else " (파일 날짜)"
        lines = [p.filename, f"촬영일: {p.taken_at}{src}", f"{p.width}×{p.height} · {fmt_size(p.size)}"]
        if p.camera:
            lines.append(f"카메라: {p.camera}")
        if p.lat is not None:
            lines.append(f"위치: {p.lat:.5f}, {p.lon:.5f}")
        lines.append(p.folder)
        if len(ids) > 1:
            lines.insert(0, f"{len(ids):,}장 선택됨 (태그는 선택한 사진 모두에 적용돼요)")
        self.info.configure(text="\n".join(lines))
        people = self.lib.persons_in_photo(pid)
        self.people_label.configure(text=("인물: " + ", ".join(people)) if people else "")
        path = p.path

        def load():
            return thumbs.load_preview(path, 640)

        def done(im):
            cur = self.grid.selected_in_order()
            if not cur or pid not in cur:
                return
            if im is None:
                self.preview.configure(image="", text="미리보기를 만들 수 없어요")
                return
            im.thumbnail((320, 320), Image.LANCZOS)
            self._preview_img = ImageTk.PhotoImage(im)
            self.preview.configure(image=self._preview_img, text="")

        self.worker.run(load, done)

    def open_viewer(self, pid: int):
        if pid in self.grid.ids:
            Viewer(self, list(self.grid.ids), self.grid.ids.index(pid))

    def _open_selected(self):
        ids = self.grid.selected_in_order()
        if ids:
            p = self.lib.get_photo(ids[0])
            if p:
                open_in_explorer(p.path)

    def _grid_menu(self, e):
        m = tk.Menu(self.root, tearoff=False)
        n = len(self.grid.selected)
        m.add_command(label="크게 보기", command=lambda: self.open_viewer(self.grid.selected_in_order()[0]))
        m.add_command(label="탐색기에서 보기", command=self._open_selected)
        m.add_separator()
        m.add_command(label=f"태그 달기… ({n}장)", command=self.tags.focus)
        m.add_command(label=f"선택한 사진 날짜별로 정리… ({n}장)",
                      command=lambda: OrganizeDialog(self, "date", selected_only=True))
        m.add_separator()
        m.add_command(label=f"삭제함으로 옮기기… ({n}장)  Del",
                      command=lambda: self.delete_photos(self.grid.selected_in_order()))
        m.tk_popup(e.x_root, e.y_root)

    # ----------------------------------------------------------------- 삭제함
    def trash_folder(self) -> str:
        return self.settings.get("trash_folder") or trash.default_folder()

    def delete_photos(self, ids: list[int], parent=None, after: Optional[Callable[[set], None]] = None):
        """Move photos to the 삭제함 (never erase them). after gets the ids that were moved."""
        ids = list(ids)
        parent = parent or self.root
        if not ids or self.busy.get("trash"):
            return
        folder = self.trash_folder()
        problem = trash.folder_problem(folder)
        if problem:
            messagebox.showwarning(APP_TITLE, f"{problem}\n\n설정에서 삭제함 폴더를 바꿀 수 있어요.", parent=parent)
            return
        if self.settings.get("confirm_delete", True):
            answer = ask_delete(self, parent, len(ids), folder)
            if answer is None:
                return
            if answer:  # "다음부터 묻지 않기"
                self.settings["confirm_delete"] = False
                paths.save_settings(self.settings)
        photos = self.lib.get_photos(ids)
        self.busy["trash"] = True
        self.task_var.set(f"삭제함으로 옮기는 중 0/{len(photos):,}")

        def work():
            return trash.delete(self.lib, photos, folder, progress=lambda i, n: self.worker.ui(
                lambda: self.task_var.set(f"삭제함으로 옮기는 중 {i:,}/{n:,}")))

        def done(res):
            self.busy["trash"] = False
            moved = {it.photo_id for it in res.done}
            self.task_var.set(f"삭제함으로 옮김: {len(moved):,}장" + (f", 못 옮김 {len(res.failed):,}장" if res.failed else ""))
            self.refresh_photos(True)
            self.refresh_sidebar()
            self.tags.set_photos(self.grid.selected_in_order())
            problems = res.failed + res.skipped
            if problems:
                lines = "\n".join(f"· {os.path.basename(it.src)}: {why}" for it, why in problems[:8])
                more = f"\n…외 {len(problems) - 8}장" if len(problems) > 8 else ""
                messagebox.showwarning(APP_TITLE, f"{len(problems):,}장은 옮기지 못했어요. 원본은 그대로 있어요.\n\n{lines}{more}",
                                       parent=parent if parent.winfo_exists() else self.root)
            if after:
                after(moved)

        def error(e):
            self.busy["trash"] = False
            self.task_var.set("")
            messagebox.showerror(APP_TITLE, f"삭제함으로 옮기지 못했어요:\n{e}", parent=self.root)

        self.worker.run(work, done, error)

    def open_trash(self):
        win = getattr(self, "_trash_win", None)
        if win is not None and win.winfo_exists():
            win.refresh()
            win.lift()
            return
        self._trash_win = TrashWindow(self)

    # ----------------------------------------------------------------- tags
    def add_tags(self, ids, names):
        self.lib.add_tags(ids, names)
        recent = [clean_tag(n) for n in names if clean_tag(n)]
        old = [t for t in self.settings.get("recent_tags", []) if t.lower() not in {r.lower() for r in recent}]
        self.settings["recent_tags"] = (recent + old)[:12]
        self._after_tag_change(ids)

    def remove_tags(self, ids, names):
        self.lib.remove_tags(ids, names)
        self._after_tag_change(ids)

    def _after_tag_change(self, ids):
        self.tags.set_photos(self.grid.selected_in_order())
        self._debounce("sidebar", 400, self.refresh_sidebar)
        if self.settings.get("tag_storage", tagsync.DB_AND_FILE) == tagsync.DB_AND_FILE:
            self._tag_write_q.put(list(ids))

    def _tag_writer(self):
        while True:
            ids = self._tag_write_q.get()
            # gather a burst of edits into one pass
            time.sleep(0.3)
            while True:
                try:
                    ids += self._tag_write_q.get_nowait()
                except queue.Empty:
                    break
            ids = list(dict.fromkeys(ids))
            total = len(ids)
            self.worker.ui(lambda: self.task_var.set(f"파일에 태그 쓰는 중 0/{total}"))
            written, failed = tagsync.write_files(
                self.lib, ids,
                progress=lambda i, n: self.worker.ui(lambda: self.task_var.set(f"파일에 태그 쓰는 중 {i}/{n}")))

            def done():
                self.task_var.set(f"파일에 태그 씀: {written}장" + (f", 실패 {len(failed)}장" if failed else ""))
                ok_paths = {p.path for p in self.lib.get_photos(ids)} - {f[0] for f in failed}
                self.file_tag_failures = [f for f in self.file_tag_failures if f[0] not in ok_paths] + failed
                for pid in ids:
                    self.grid.invalidate(pid)
                self.refresh_photos(True)

            self.worker.ui(done)

    def rename_tag(self, name):
        new = ask_string(self, self.root, "rename_tag", APP_TITLE, f"'{name}' 태그의 새 이름", initial=name)
        if new and clean_tag(new) and clean_tag(new) != name:
            ids = self.lib.photos_with_tag(name)
            self.lib.rename_tag(name, new)
            self.filter = {}
            self._after_tag_change(ids)
            self.refresh_photos(True)

    def delete_tag(self, name):
        ids = self.lib.photos_with_tag(name)
        if messagebox.askyesno(APP_TITLE, f"'{name}' 태그를 {len(ids):,}장의 사진에서 지울까요?\n\n사진 파일은 지우지 않아요."):
            self.lib.delete_tag(name)
            self.filter = {}
            self._after_tag_change(ids)
            self.refresh_photos(True)

    # ----------------------------------------------------------------- long jobs in the status bar
    def job_progress(self, kind: str, i: int, n: int):
        """Show a running job's progress with a stop button at the bottom of the window."""
        if self._job is None:
            self.job_bar.pack(side="right", padx=6, pady=2)
            self.stop_btn.pack(side="right", padx=(0, 6), pady=2)
        self._job = kind
        self.job_bar.configure(maximum=max(n, 1), value=i)
        self.stop_btn.configure(state="normal", text="멈추기")

    def job_done(self, kind: str):
        if self._job != kind:
            return
        others = [k for k in ("scan", "faces", "objects", "model") if k != kind and self.busy.get(k)]
        if others:
            self._job = others[0]
            return
        self._job = None
        self.job_bar.pack_forget()
        self.stop_btn.pack_forget()

    def stop_job(self):
        if self._job:
            self.stop_flags[self._job] = True
            self.stop_btn.configure(state="disabled", text="멈추는 중…")

    def check_server_status(self):
        """Show where faces are analysed: this PC, or the analysis server and whether it answers."""
        srv = self.analysis_server()
        if srv is None:
            self.server_var.set("인물 분석: 이 PC")
            self.server_label.configure(foreground=P["muted"])
            return
        name = (self.settings.get("analysis_server") or {}).get("name") or "분석 서버"

        def work():
            try:
                info = srv.info()
                return info.get("device") or "연결됨"
            except Exception:
                return None

        def done(device):
            self.server_var.set(f"● {name} 연결됨" if device else f"○ {name} 꺼짐 · 이 PC에서 분석")
            self.server_label.configure(foreground=P["ok"] if device else P["muted"])
            if getattr(self, "_server_job", None):
                self.root.after_cancel(self._server_job)
            self._server_job = self.root.after(60_000, self.check_server_status)

        self.worker.run(work, done, lambda e: done(None))

    # ----------------------------------------------------------------- folders & scanning
    def add_folder(self):
        d = filedialog.askdirectory(title="사진 폴더 고르기", parent=self.root)
        if not d:
            return
        self.lib.add_root(d)
        self.refresh_sidebar()
        self.rescan()

    def folders_dropped(self, dropped: list[str]):
        """Folders dragged from Explorer onto the main window become photo folders."""
        folders = [p for p in dropped if os.path.isdir(p)]
        if not folders:
            messagebox.showinfo(APP_TITLE, "사진이 든 폴더를 끌어다 놓아 주세요. 파일은 폴더 단위로 등록돼요.")
            return
        roots = root_paths(self.lib)
        added, skipped = [], []
        for d in folders:
            if any(organize._inside(d, r) for r in roots):
                skipped.append(d)
                continue
            self.lib.add_root(d)
            roots.append(d)
            added.append(d)
        if skipped:
            messagebox.showinfo(APP_TITLE, "이미 등록된 폴더(또는 그 안의 폴더)라서 건너뛰었어요:\n" + "\n".join(skipped[:5]))
        if added:
            self.refresh_sidebar()
            self.task_var.set(f"폴더 {len(added)}개를 추가했어요. 사진을 찾는 중…")
            self.rescan()

    def remove_root(self, rid):
        path = dict(self.lib.roots()).get(rid, "")
        if messagebox.askyesno(APP_TITLE, f"이 폴더를 목록에서 뺄까요?\n{path}\n\n프로그램에 저장한 이 폴더 사진의 태그와 인물 정보도 함께 빠져요.\n사진 파일은 그대로 남아요."):
            self.lib.remove_root(rid)
            self.filter = {}
            self.refresh_sidebar()
            self.refresh_photos(False)

    def rescan(self, quiet: bool = False):
        if self.busy.get("scan"):
            return
        self.busy["scan"] = True
        self.stop_flags["scan"] = False
        roots = self.lib.roots()
        last_refresh = [time.time()]
        stopped = lambda: self.stop_flags.get("scan")
        trash_dir = self.trash_folder()

        def work():
            new_total = changed_total = 0
            for rid, root in roots:
                if stopped():
                    break
                if not os.path.isdir(root):
                    continue
                self.worker.ui(lambda root=root: self.task_var.set(f"찾는 중: {root}"))
                known = self.lib.known_files(rid)
                present = list(scanner.iter_photo_files(root, skip=[trash_dir]))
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
                    if stopped():
                        break
                    try:
                        info = scanner.scan_file(path)
                    except Exception:
                        continue
                    _, is_new = self.lib.upsert_photo(info, rid)
                    new_total += is_new
                    changed_total += not is_new
                    if i % 25 == 0 or i == len(todo):
                        self.worker.ui(lambda i=i, n=len(todo): (self.task_var.set(f"사진 읽는 중 {i:,}/{n:,}"),
                                                                 self.job_progress("scan", i, n)))
                    if time.time() - last_refresh[0] > 3:
                        last_refresh[0] = time.time()
                        self.worker.ui(lambda: self.refresh_photos(True))
            return new_total, changed_total

        def done(res):
            self.busy["scan"] = False
            self.job_done("scan")
            new, changed = res
            head = "스캔 멈춤" if stopped() else "스캔 끝"
            if quiet and not new and not changed and not stopped():
                self.task_var.set("")
            else:
                self.task_var.set(f"{head}: 새 사진 {new:,}장" + (f", 바뀐 사진 {changed:,}장" if changed else ""))
            self.refresh_sidebar()
            self.refresh_photos(True)
            if (new or changed) and not stopped() and self.settings.get("auto_analyze", True):
                then = (lambda: self.analyze_objects(quiet=True)) if self.objects_ready() else None
                done_n, total = self.lib.face_progress()
                if done_n < total:
                    self.analyze_faces(on_done=then)
                elif then:
                    then()

        def err(e):
            self.busy["scan"] = False
            self.job_done("scan")
            self.task_var.set("")
            messagebox.showerror(APP_TITLE, f"스캔 중 오류가 났어요:\n{e}")

        self.worker.run(work, done, err)

    # ----------------------------------------------------------------- map
    def map_visible(self) -> bool:
        try:
            return self.center.select() == str(self.map)
        except tk.TclError:
            return False

    def toggle_map(self):
        self.center.select(self.grid if self.map_visible() else self.map)

    def _photos_changed(self):
        self._map_dirty = True
        if self.map_visible():
            self._update_map()

    def _map_tab_changed(self):
        if self.map_visible():
            if self.settings.get("map_tiles") is None:
                self.settings["map_tiles"] = messagebox.askyesno(APP_TITLE, MAP_TILES_QUESTION)
                paths.save_settings(self.settings)
                self.map.set_online(self.settings["map_tiles"])
            self._update_map()
        else:
            self.update_status()

    def _update_map(self):
        if not self._map_dirty:
            return
        self._map_dirty = False
        pts = self.lib.locations(self.grid.ids)
        if pts != self.map.points:  # keep the user's view when only tags or the selection changed
            self.map.set_points(pts, fit=True)
        self.map.set_highlight(self.grid.selected)
        self.center.tab(self.map, text=f"  지도 ({len(pts):,})  ")
        self.update_status()

    def _map_pick(self, ids):
        self.grid.set_selection(ids)
        if ids and ids[0] in self.grid.ids:
            self.grid.cursor = self.grid.ids.index(ids[0])
            self.grid.anchor = self.grid.cursor
            self.grid.scroll_to_index(self.grid.cursor)

    # ----------------------------------------------------------------- faces
    def analyze_faces(self, on_progress=None, on_done=None):
        if self.busy.get("faces"):
            return
        if not faces.models_available():
            messagebox.showerror(APP_TITLE, "얼굴 분석 모델 파일을 찾지 못했어요.")
            return
        self.busy["faces"] = True
        self.stop_flags["faces"] = False

        router = analyzers.Router(self.analysis_server())
        self._router = router

        def where_text(where):
            if where == analyzers.SERVER:
                return f"분석 서버({router.device or '연결됨'})에서"
            if router.server is not None:
                return "이 PC에서(분석 서버에 연결할 수 없음)"
            return "이 PC에서"

        def work():
            def prog(i, n, where):
                self.worker.ui(lambda: (self.task_var.set(f"{where_text(where)} 인물 분석 중 {i:,}/{n:,}"),
                                        self.job_progress("faces", i, n)))
                if on_progress:
                    self.worker.ui(lambda: on_progress(i, n))

            n = analyzers.analyze_library(self.lib, router, prog, stop=lambda: self.stop_flags.get("faces"))
            faces.refresh_suggestions(self.lib, float(self.settings["suggest_threshold"]))
            return n

        def done(n):
            self.busy["faces"] = False
            self.job_done("faces")
            done_n, total = self.lib.face_progress()
            stopped = self.stop_flags.get("faces")
            text = ("인물 분석 멈춤" if stopped else "인물 분석 끝") + f": {done_n:,}/{total:,}장 분석됨"
            if router.server is not None:
                text += f" (분석 서버 {router.counts[analyzers.SERVER]:,}장, 이 PC {router.counts[analyzers.LOCAL]:,}장)"
            self.task_var.set(text)
            self.refresh_sidebar()
            if router.disabled_reason:
                messagebox.showwarning(APP_TITLE, router.disabled_reason + "\n\n남은 사진은 이 PC에서 분석했어요.")
            if on_done:
                on_done()

        def err(e):
            self.busy["faces"] = False
            self.job_done("faces")
            messagebox.showerror(APP_TITLE, f"인물 분석 중 오류가 났어요:\n{e}")
            if on_done:
                on_done()

        self.worker.run(work, done, err)

    def analysis_server(self) -> Optional[remote.RemoteServer]:
        """The registered analysis server when the setting says to use one, else None (this PC)."""
        if self.settings.get("analysis_mode") != analyzers.SERVER:
            return None
        srv = self.settings.get("analysis_server") or {}
        if not srv.get("address") or not srv.get("fingerprint"):
            return None
        try:
            token = remote.unprotect(srv.get("token", ""))
        except Exception:
            token = ""
        return remote.RemoteServer(srv["address"], srv["fingerprint"], token) if token else None

    def stop_faces(self):
        self.stop_flags["faces"] = True

    def open_people(self):
        if getattr(self, "_people", None) and self._people.winfo_exists():
            self._people.lift()
            return
        self._people = PeopleWindow(self)

    def clear_faces(self):
        if messagebox.askyesno(APP_TITLE, "얼굴 분석 결과와 인물 이름을 모두 지울까요?\n\n사진 파일과 태그는 그대로예요. 다시 분석할 수 있어요."):
            self.lib.clear_faces()
            shutil.rmtree(paths.faces_dir(), ignore_errors=True)  # cached face pictures
            self.refresh_sidebar()

    # ----------------------------------------------------------------- food and objects
    def vision_cfg(self) -> Optional[dict]:
        if not model_store.installed():
            return None
        try:
            return vision_model.load_config(model_store.folder())
        except Exception:
            return None

    def objects_ready(self) -> bool:
        """The model is on this PC, or the analysis server has said it has it."""
        return self.vision_cfg() is not None or bool(self.settings.get("server_vision_model"))

    def objects_model_id(self) -> Optional[str]:
        cfg = self.vision_cfg()
        return objects.model_id(cfg) if cfg else self.settings.get("server_vision_model")

    def objects_cfg(self) -> Optional[dict]:
        """Scale and bias for the probabilities: from the local model, or remembered from the server."""
        return self.vision_cfg() or self.settings.get("server_vision_cfg")

    def objects_progress(self) -> tuple[int, int]:
        mid = self.objects_model_id()
        return self.lib.vis_progress(mid) if mid else (0, self.lib.count_photos())

    def object_settings(self) -> objects.Settings:
        return objects.Settings(food=float(self.settings.get("food_threshold", objects.FOOD_THRESHOLD)),
                                other=float(self.settings.get("other_threshold", objects.OTHER_THRESHOLD)))

    def open_objects(self):
        from .objects_ui import ObjectsWindow
        if getattr(self, "_objects", None) and self._objects.winfo_exists():
            self._objects.lift()
            return
        self._objects = ObjectsWindow(self)

    def _server_vision(self, server) -> Optional[str]:
        """Ask the server whether it has the food and object model; remember what it says."""
        if server is None:
            return None
        try:
            info = server.info()
        except Exception:
            return self.settings.get("server_vision_model")
        mid = info.get("vision_model")
        self.settings["server_vision_model"] = mid
        vc = info.get("vision_cfg")
        if isinstance(vc, dict) and {"logit_scale", "logit_bias"} <= set(vc):
            self.settings["server_vision_cfg"] = {"logit_scale": float(vc["logit_scale"]),
                                                  "logit_bias": float(vc["logit_bias"])}
        return mid

    def analyze_objects(self, on_done=None, quiet: bool = False):
        if self.busy.get("objects"):
            return
        server = self.analysis_server()
        if self.vision_cfg() is None and not quiet:
            srv_has = self._server_vision(server) if server else None
            if not srv_has:
                self.download_model(then=lambda: self.analyze_objects(on_done))
                return
        if not self.objects_ready():
            return
        self.busy["objects"] = True
        self.stop_flags["objects"] = False
        stopped = lambda: self.stop_flags.get("objects")

        def work():
            local = model_store.folder() if model_store.installed() else None
            mid = self.objects_model_id()
            if server is not None:
                srv_mid = self._server_vision(server)
                mid = mid or srv_mid
            if not mid:
                raise vision_model.ModelMissing("model")
            emb = objects.Embedder(local, server, mid)
            if not emb.available:
                raise vision_model.ModelMissing("model")
            cfg = self.objects_cfg()  # this PC's model, or the scale and bias the server reported
            self.worker.ui(lambda: self.task_var.set("음식·사물 이름 준비 중…"))
            objects.update_label_embeddings(self.lib, emb, mid)

            def prog(i, n, where):
                place = "분석 서버에서" if where == "server" else "이 PC에서"
                self.worker.ui(lambda: (self.task_var.set(f"{place} 음식·사물 분석 중 {i:,}/{n:,}"),
                                        self.job_progress("objects", i, n)))

            n = objects.analyze(self.lib, emb, mid, prog, stopped)
            found = objects.refresh_suggestions(self.lib, cfg, mid, self.object_settings()) if cfg else 0
            return n, found, emb.counts

        def done(res):
            self.busy["objects"] = False
            self.job_done("objects")
            n, found, counts = res
            head = "음식·사물 분석 멈춤" if stopped() else "음식·사물 분석 끝"
            self.task_var.set(f"{head}: 새로 {n:,}장, 확인할 제안 {found:,}개")
            if on_done:
                on_done()

        def err(e):
            self.busy["objects"] = False
            self.job_done("objects")
            self.task_var.set("")
            if not quiet:
                messagebox.showerror(APP_TITLE, f"음식·사물 분석 중 오류가 났어요:\n{e}")
            if on_done:
                on_done()

        self.worker.run(work, done, err)

    def refresh_object_suggestions(self, after=None, embed_names: bool = False):
        """Recompute suggestions after answers or name changes (quick: no photo is read again)."""
        mid, cfg = self.objects_model_id(), self.objects_cfg()
        if not mid or not cfg:
            if after:
                after()
            return
        server = self.analysis_server()

        def work():
            if embed_names:
                local = model_store.folder() if model_store.installed() else None
                objects.update_label_embeddings(self.lib, objects.Embedder(local, server, mid), mid)
            return objects.refresh_suggestions(self.lib, cfg, mid, self.object_settings())

        def done(n):
            self.tags.set_photos(self.grid.selected_in_order())
            if after:
                after()

        self.worker.run(work, done, lambda e: (messagebox.showerror(APP_TITLE, f"제안을 다시 계산하지 못했어요:\n{e}"),
                                                after() if after else None))

    def download_model(self, then=None):
        if self.busy.get("model"):
            return
        size = model_store.download_size()
        size_text = f"약 {size / 1e9:.1f}GB" if size else "약 3.1GB"
        if not messagebox.askyesno(APP_TITLE, (
                f"음식·사물을 찾으려면 모델 파일({size_text})을 한 번 받아야 해요.\n\n"
                "이 프로그램의 GitHub 릴리스에서 받고, 받은 뒤 파일이 맞는지 확인해요. "
                "사진이나 사진 정보는 보내지 않아요.\n"
                "등록한 분석 서버에 모델이 있으면 그 PC에서 분석하고, 이 PC의 모델은 서버가 꺼졌을 때 써요.\n\n"
                "지금 받을까요?")):
            return
        self.busy["model"] = True
        self.stop_flags["model"] = False

        def work():
            return model_store.download(
                lambda i, n: self.worker.ui(lambda: (self.task_var.set(f"모델 받는 중 {i / 1e9:.2f}/{n / 1e9:.2f}GB"),
                                                     self.job_progress("model", i, n))),
                lambda: self.stop_flags.get("model"))

        def done(_):
            self.busy["model"] = False
            self.job_done("model")
            self.task_var.set("모델을 받았어요")
            if then:
                then()

        def err(e):
            self.busy["model"] = False
            self.job_done("model")
            if isinstance(e, model_store.DownloadStopped):
                self.task_var.set("모델 받기를 멈췄어요. 다시 시작하면 이어서 받아요.")
                return
            self.task_var.set("")
            messagebox.showerror(APP_TITLE, f"모델을 받지 못했어요:\n{e}\n\n다시 시작하면 받은 부분부터 이어서 받아요.")

        self.worker.run(work, done, err)

    def remove_model(self):
        if not os.path.isdir(model_store.folder()):
            messagebox.showinfo(APP_TITLE, "이 PC에 받은 모델 파일이 없어요.")
            return
        if messagebox.askyesno(APP_TITLE, "이 PC에 받은 음식·사물 모델 파일을 지울까요?\n\n"
                                          "분석 결과와 붙인 태그는 그대로예요. 다시 쓰려면 다시 받아야 해요."):
            model_store.remove()
            self.task_var.set("모델 파일을 지웠어요")

    def show_photo_ids(self, ids: set, label: str):
        found = self.lib.search("", sort=self.current_sort(), ids=ids)
        self.filter = {"ids": tuple(found)}
        self.filter_label = label
        self.refresh_photos(keep_selection=False)
        self.root.lift()

    # ----------------------------------------------------------------- misc
    def search_help(self):
        messagebox.showinfo(APP_TITLE, (
            "검색창에 이렇게 써 보세요. 여러 조건을 띄어 쓰면 모두 만족하는 사진을 찾아요.\n\n"
            "가족 바다      → '가족'과 '바다' 태그(또는 파일 이름)\n"
            "-흔들림        → '흔들림' 태그가 없는 사진\n"
            "#가족          → 태그만 검색\n"
            "@엄마          → '엄마'로 이름 붙인 인물이 나온 사진\n"
            "2024 / 2024-05 / 2024-05-17  → 그때 찍은 사진\n"
            "위치:있음 / 위치:없음\n"
            "\"제주 여행\"     → 띄어쓰기가 있는 태그\n\n"
            "단축키: Ctrl+F 검색, T 태그 입력, Ctrl+A 전체 선택, Enter 크게 보기, Esc 선택 해제"))

    def quit(self):
        self.settings["geometry"] = self.root.geometry()
        self.settings["thumb_size"] = self.size_var.get()
        self.settings["sort"] = self.current_sort()
        paths.save_settings(self.settings)
        if not self._tag_write_q.empty():
            if not messagebox.askyesno(APP_TITLE, "파일에 태그를 쓰는 중이에요. 그래도 끝낼까요?\n(태그는 프로그램에 저장되어 있어요)"):
                return
        self.root.destroy()


# =============================================================================== organize dialog
class OrganizeDialog(tk.Toplevel):
    TITLES = {"date": "1단계: 날짜별 정리", "person": "2단계: 인물별 정리", "trip": "여행별 정리"}

    def __init__(self, app: App, kind: str, selected_only: bool = False, person_folder: Optional[str] = None,
                 trip_key: Optional[str] = None):
        super().__init__(app.root)
        self.app, self.kind = app, kind
        self.title(self.TITLES[kind])
        self.transient(app.root)
        self.resizable(False, False)
        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)

        if kind == "date":
            n_vis, n_sel = len(app.grid.ids), len(app.grid.selected)
            self.scope = tk.StringVar(value="selected" if selected_only and n_sel else "visible")
            ttk.Label(f, text="정리할 사진", font=("", 10, "bold")).grid(row=0, column=0, sticky="w")
            ttk.Radiobutton(f, text=f"지금 보이는 사진 {n_vis:,}장", value="visible",
                            variable=self.scope).grid(row=1, column=0, columnspan=3, sticky="w")
            rb = ttk.Radiobutton(f, text=f"선택한 사진 {n_sel:,}장", value="selected", variable=self.scope)
            rb.grid(row=2, column=0, columnspan=3, sticky="w")
            if not n_sel:
                rb.configure(state="disabled")
            ttk.Label(f, text="폴더 구조", font=("", 10, "bold")).grid(row=3, column=0, sticky="w", pady=(10, 0))
            self.pattern = tk.StringVar(value=organize.PATTERNS["year_month"][0])
            ttk.Combobox(f, textvariable=self.pattern, state="readonly", width=34,
                         values=[v[0] for v in organize.PATTERNS.values()]).grid(row=4, column=0, columnspan=3,
                                                                                  sticky="w")
        elif kind == "person":
            head = ttk.Frame(f)
            head.grid(row=0, column=0, columnspan=3, sticky="we")
            ttk.Label(head, text="정리할 인물 (여러 명: Ctrl+클릭)", font=("", 10, "bold")).pack(side="left")
            folders = app.lib.person_folders()
            self.pick_folder = tk.StringVar(value="")
            if folders:
                ttk.Label(head, text="폴더째 고르기").pack(side="left", padx=(12, 4))
                cb = ttk.Combobox(head, textvariable=self.pick_folder, state="readonly", width=16,
                                  values=["(모두)"] + folders)
                cb.pack(side="left")
                cb.bind("<<ComboboxSelected>>", lambda e: self._select_folder(self.pick_folder.get()))
            self.people = tk.Listbox(f, selectmode="extended", height=8, exportselection=False)
            self.people.grid(row=1, column=0, columnspan=3, sticky="we")
            self.persons = app.lib.person_rows()
            for _, name, n, folder in self.persons:
                where = f"{folder.replace('/', ' › ')} › " if folder else ""
                self.people.insert("end", f"{where}{name}  ({n:,}장)")
            if not self.persons:
                self.people.insert("end", "아직 이름 붙인 인물이 없어요. ‘인물’에서 먼저 이름을 붙여 주세요.")
                self.people.configure(state="disabled")
            elif person_folder:
                self._select_folder(person_folder)
            opt = ttk.Frame(f)
            opt.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
            self.use_folders = tk.BooleanVar(value=True)
            ttk.Checkbutton(opt, variable=self.use_folders,
                            text="인물 폴더 구조대로 (예: 가족\\엄마)").pack(anchor="w")
            ttk.Label(opt, text="여러 명이 함께 나온 사진").pack(anchor="w", pady=(4, 0))
            self.shared = tk.StringVar(value=organize.SHARED_EACH)
            ttk.Radiobutton(opt, value=organize.SHARED_EACH, variable=self.shared,
                            text="나온 사람 폴더마다 하나씩 (추천)").pack(anchor="w", padx=(16, 0))
            ttk.Radiobutton(opt, value=organize.SHARED_TOGETHER, variable=self.shared,
                            text=f"‘{organize.TOGETHER_FOLDER}’ 폴더에 한 장만").pack(anchor="w", padx=(16, 0))
        else:
            ttk.Label(f, text="정리할 여행 (여러 개: Ctrl+클릭)", font=("", 10, "bold")).grid(
                row=0, column=0, columnspan=3, sticky="w")
            self.people = tk.Listbox(f, selectmode="extended", height=9, exportselection=False, width=60)
            self.people.grid(row=1, column=0, columnspan=3, sticky="we")
            self.trip_list = app.trips()
            for tr in self.trip_list:
                self.people.insert("end", f"{tr.date_range}  {tr.title}  ({len(tr.photo_ids):,}장)")
            if not self.trip_list:
                self.people.insert("end", "아직 찾은 여행이 없어요. 위치 정보가 있는 사진으로 찾아요.")
                self.people.configure(state="disabled")
            else:
                keys = [t.key for t in self.trip_list]
                if trip_key in keys:
                    self.people.selection_set(keys.index(trip_key))
                    self.people.see(keys.index(trip_key))
                else:
                    self.people.selection_set(0, "end")
            ttk.Label(f, foreground=P["muted"], text="폴더 이름은 ‘2024-05-17~05-20 제주’처럼 날짜와 여행 이름으로 만들어요.").grid(
                row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))

        ttk.Label(f, text="어디로", font=("", 10, "bold")).grid(row=5, column=0, sticky="w", pady=(10, 0))
        self.target = tk.StringVar(value=app.settings.get("last_target", ""))
        ttk.Entry(f, textvariable=self.target, width=40).grid(row=6, column=0, columnspan=2, sticky="we")
        ttk.Button(f, text="찾아보기…", command=self._browse).grid(row=6, column=2, padx=(4, 0))

        ttk.Label(f, text="방법", font=("", 10, "bold")).grid(row=7, column=0, sticky="w", pady=(10, 0))
        self.mode = tk.StringVar(value="copy")
        ttk.Radiobutton(f, text="복사 (원본은 그대로, 추천)", value="copy", variable=self.mode,
                        command=self._mode_changed).grid(row=8, column=0, columnspan=3, sticky="w")
        ttk.Radiobutton(f, text="이동 (원본 위치에서 옮김)", value="move", variable=self.mode,
                        command=self._mode_changed).grid(row=9, column=0, columnspan=3, sticky="w")
        self.add_root = tk.BooleanVar(value=False)
        self.add_root_cb = ttk.Checkbutton(f, text="복사한 사진도 목록에 추가하기 (태그·인물 정보도 함께 복사)",
                                           variable=self.add_root)
        self.add_root_cb.grid(row=10, column=0, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(f, text="같은 이름의 파일이 있으면 덮어쓰지 않고 이름 뒤에 _1, _2를 붙여요.",
                  foreground=P["muted"]).grid(row=11, column=0, columnspan=3, sticky="w", pady=(8, 0))

        self.preview = tk.Text(f, height=7, width=60, wrap="none", background=P["field"], foreground=P["text"])
        self.preview.grid(row=12, column=0, columnspan=3, pady=(8, 0))
        self.preview.insert("end", "‘미리 보기’를 누르면 어디로 정리될지 보여 드려요.")
        self.preview.configure(state="disabled")
        self.progress = ttk.Progressbar(f, length=300)
        self.progress.grid(row=13, column=0, columnspan=3, sticky="we", pady=(8, 0))
        btns = ttk.Frame(f)
        btns.grid(row=14, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(btns, text="미리 보기", command=self.make_plan).pack(side="left")
        self.run_btn = ttk.Button(btns, text="정리 시작", command=self.run, style="Accent.TButton")
        self.run_btn.pack(side="left", padx=6)
        self.close_btn = ttk.Button(btns, text="닫기", command=self._close_or_stop)
        self.close_btn.pack(side="left")
        self._running = False
        self._stop = False
        self.protocol("WM_DELETE_WINDOW", self._close_or_stop)
        self.plan: list[organize.Item] = []
        if app.dnd_ok:
            ttk.Label(f, text="탐색기에서 폴더를 이 창에 끌어다 놓으면 정리할 폴더로 정해져요.",
                      foreground=P["muted"]).grid(row=15, column=0, columnspan=3, sticky="w", pady=(8, 0))
        accept_folder_drops(self, self._dropped, app.dnd_ok)
        remember_place(self, app, "organize")
        self.grab_set()

    def _close_or_stop(self):
        if self._running:  # stop after the photo being copied now; nothing is left half done
            self._stop = True
            self.close_btn.configure(text="멈추는 중…", state="disabled")
        else:
            self.destroy()

    def _browse(self):
        d = filedialog.askdirectory(title="정리할 폴더 고르기", parent=self)
        if d:
            self.target.set(d)

    def _dropped(self, dropped: list[str]):
        folders = [p for p in dropped if os.path.isdir(p)]
        if folders:
            self.target.set(folders[0])
        else:
            messagebox.showinfo(APP_TITLE, "정리할 곳은 폴더를 끌어다 놓아 주세요.", parent=self)

    def _mode_changed(self):
        self.add_root_cb.configure(state="normal" if self.mode.get() == "copy" else "disabled")

    def _select_folder(self, folder: str):
        self.people.selection_clear(0, "end")
        for i, row in enumerate(self.persons):
            if folder in ("", "(모두)") or in_folder(row[3], folder):
                self.people.selection_set(i)

    def _photos(self):
        lib, grid = self.app.lib, self.app.grid
        if self.kind == "date":
            ids = grid.selected_in_order() if self.scope.get() == "selected" else list(grid.ids)
            return lib.get_photos(ids)
        if self.kind == "trip":
            return [self.trip_list[i] for i in self.people.curselection()] if self.trip_list else []
        chosen = [self.persons[i] for i in self.people.curselection()] if self.persons else []
        out = {}
        for _, name, _, _ in chosen:
            out[name] = lib.get_photos(lib.search(person=name, sort="taken_asc"))
        return out

    def make_plan(self) -> bool:
        target = self.target.get().strip()
        if not target:
            messagebox.showwarning(APP_TITLE, "정리할 폴더를 골라 주세요.", parent=self)
            return False
        problem = organize.target_problem(target, [])
        if problem:
            messagebox.showwarning(APP_TITLE, problem[1], parent=self)
            return False
        if self.kind == "date":
            key = next(k for k, v in organize.PATTERNS.items() if v[0] == self.pattern.get())
            self.plan = organize.plan_by_date(self._photos(), target, key)
        elif self.kind == "trip":
            chosen = self._photos()
            if not chosen:
                messagebox.showwarning(APP_TITLE, "정리할 여행을 골라 주세요.", parent=self)
                return False
            ids = [pid for tr in chosen for pid in tr.photo_ids]
            photos = {p.id: p for p in self.app.lib.get_photos(ids)}
            self.plan = organize.plan_by_trip(chosen, photos, target)
        else:
            people = self._photos()
            if not people:
                messagebox.showwarning(APP_TITLE, "정리할 인물을 골라 주세요.", parent=self)
                return False
            folders = {r[1]: r[3] for r in self.persons} if self.use_folders.get() else {}
            self.plan = organize.plan_by_person(people, target, folders, self.shared.get())
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        verb = "복사" if self.mode.get() == "copy" else "이동"
        extra = sum(1 for it in self.plan if it.is_extra_copy)
        photos_n = len(self.plan) - extra
        if extra:
            self.preview.insert("end", f"사진 {photos_n:,}장을 {verb}하고, 여러 명이 나온 사진은 "
                                       f"다른 사람 폴더에 복사본 {extra:,}장을 더 만들어요.\n\n")
        else:
            self.preview.insert("end", f"{len(self.plan):,}장을 {verb}해요.\n\n")
        for it in self.plan[:6]:
            self.preview.insert("end", f"{os.path.basename(it.src)}  →  {os.path.relpath(it.dst, target)}\n")
        if len(self.plan) > 6:
            self.preview.insert("end", f"… 외 {len(self.plan) - 6:,}장\n")
        self.preview.configure(state="disabled")
        return True

    def run(self):
        if not self.make_plan() or not self.plan:
            return
        target = self.target.get().strip()
        mode = self.mode.get()
        problem = organize.target_problem(target, root_paths(self.app.lib))
        if problem and problem[0] == "warn" and mode == "copy" and not messagebox.askyesno(
                APP_TITLE, problem[1], icon="warning", parent=self):
            return
        if mode == "move":
            moving = sum(1 for it in self.plan if not it.is_extra_copy)
            if not messagebox.askyesno(APP_TITLE, f"{moving:,}장을 원래 위치에서\n{target}\n으로 옮길까요?\n\n"
                                       "옮긴 뒤에는 원래 폴더에 사진이 남지 않아요. 확인하고 진행해 주세요.",
                                       icon="warning", parent=self):
                return
        self.app.settings["last_target"] = target
        self.run_btn.configure(state="disabled")
        self._running, self._stop = True, False
        self.close_btn.configure(text="멈추기")
        plan = self.plan
        lib = self.app.lib
        add_root = self.add_root.get()

        def prog(i, n):
            self.app.worker.ui(lambda: self.progress.configure(maximum=n, value=i))

        def work():
            if not tagsync.FILE_LOCK.acquire(blocking=False):
                self.app.worker.ui(lambda: self.app.task_var.set("파일에 태그 쓰기가 끝나면 정리를 시작해요"))
                tagsync.FILE_LOCK.acquire()
            try:  # no tag writing while files are copied or moved, and paths are updated in the DB
                res = organize.execute(plan, mode, prog, stop=lambda: self._stop)
                if mode == "move" or add_root:
                    lib.add_root(target)
                for it in res.done:
                    if mode == "move" and it.is_extra_copy:
                        lib.clone_photo(it.photo_id, it.dst)  # the target folder is now in the list
                    elif mode == "move":
                        st = os.stat(it.dst)
                        lib.update_file_state(it.photo_id, it.dst, st.st_size, st.st_mtime,
                                              scanner.fingerprint(it.dst, st.st_size))
                    elif add_root:
                        lib.clone_photo(it.photo_id, it.dst)
                return res
            finally:
                tagsync.FILE_LOCK.release()

        def done(res):
            self._running = False
            msg = f"{len(res.done):,}장을 {'복사' if mode == 'copy' else '이동'}했어요."
            if self._stop:
                msg = "정리를 멈췄어요. " + msg + f"\n남은 {len(plan) - len(res.done) - len(res.skipped) - len(res.failed):,}장은 그대로예요."
            if res.skipped:
                msg += f"\n건너뛴 사진 {len(res.skipped):,}장 (원본이 없음)"
            if res.failed:
                msg += f"\n실패 {len(res.failed):,}장 (원본은 그대로):\n" + "\n".join(
                    f"- {os.path.basename(it.src)}: {why}" for it, why in res.failed[:5])
            messagebox.showinfo(APP_TITLE, msg, parent=self)
            self.app.refresh_sidebar()
            self.app.refresh_photos(True)
            if res.done:
                open_in_explorer(res.done[0].dst)
            self.destroy()

        self.app.worker.run(work, done)


# =============================================================================== settings
class TrashWindow(tk.Toplevel):
    """Photos moved to the 삭제함: move them back, or take them off the list. Nothing is erased here."""

    def __init__(self, app: App):
        super().__init__(app.root)
        self.app = app
        self.title("삭제함")
        self.geometry("760x460")
        f = ttk.Frame(self, padding=14)
        f.pack(fill="both", expand=True)
        head = ttk.Frame(f)
        head.pack(fill="x")
        self.head = ttk.Label(head, font=("", 11, "bold"))
        self.head.pack(side="left")
        ttk.Button(head, text="폴더 열기", command=self.open_folder).pack(side="right")
        self.where = ttk.Label(f, foreground=P["muted"], wraplength=720, justify="left")
        self.where.pack(anchor="w", pady=(4, 0))
        ttk.Label(f, foreground=P["muted"], wraplength=720, justify="left", text=(
            "여기 있는 사진은 지워진 게 아니라 삭제함 폴더로 옮겨 둔 거예요. 되돌리면 원래 있던 폴더로 다시 옮겨요. "
            "정말 지우려면 탐색기에서 삭제함 폴더의 파일을 지우면 돼요.")).pack(anchor="w", pady=(2, 8))
        btns = ttk.Frame(f)
        btns.pack(side="bottom", fill="x", pady=(10, 0))
        box = ttk.Frame(f)
        box.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(box, columns=("name", "from", "when"), show="headings", selectmode="extended")
        for col, text, w in (("name", "파일 이름", 180), ("from", "원래 있던 곳", 380), ("when", "삭제한 때", 140)):
            self.tree.heading(col, text=text)
            self.tree.column(col, width=w, anchor="w")
        sb = ttk.Scrollbar(box, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-Button-1>", lambda e: self.view())
        self.tree.bind("<Control-a>", lambda e: self.tree.selection_set(self.tree.get_children()))
        ttk.Button(btns, text="↩ 원래 자리로 되돌리기", style="Accent.TButton", command=self.restore).pack(side="left")
        ttk.Button(btns, text="크게 보기", command=self.view).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="목록에서 빼기…", command=self.forget).pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="닫기", command=self.destroy).pack(side="right")
        remember_place(self, app, "trash", size=True)
        self.rows: dict[str, tuple] = {}
        self.refresh()

    def refresh(self):
        folder = self.app.trash_folder()
        self.where.configure(text=f"삭제함 폴더: {folder}")
        self.tree.delete(*self.tree.get_children())
        self.rows = {}
        for photo, original, when in self.app.lib.trashed():
            iid = str(photo.id)
            self.rows[iid] = (photo, original, when)
            self.tree.insert("", "end", iid=iid, values=(photo.filename, os.path.dirname(original), when))
        self.head.configure(text=f"삭제함 · {len(self.rows):,}장")

    def _picked(self) -> list[tuple]:
        return [self.rows[i] for i in self.tree.selection() if i in self.rows]

    def open_folder(self):
        folder = self.app.trash_folder()
        if os.path.isdir(folder):
            try:
                if sys.platform == "win32":
                    os.startfile(folder)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(["xdg-open", folder])
            except OSError:
                pass
        else:
            messagebox.showinfo(APP_TITLE, "아직 삭제함으로 옮긴 사진이 없어서 폴더가 없어요.", parent=self)

    def view(self):
        rows = self._picked() or [self.rows[i] for i in self.tree.get_children()[:1]]
        if rows:
            ids = [int(i) for i in self.tree.get_children()]
            Viewer(self.app, ids, ids.index(rows[0][0].id))

    def restore(self):
        rows = self._picked()
        if not rows:
            messagebox.showinfo(APP_TITLE, "되돌릴 사진을 골라 주세요. (Ctrl+A: 모두)", parent=self)
            return
        if self.app.busy.get("trash"):
            return
        self.app.busy["trash"] = True
        app = self.app

        def done(res):
            app.busy["trash"] = False
            app.task_var.set(f"삭제함에서 되돌림: {len(res.done):,}장")
            app.refresh_photos(True)
            app.refresh_sidebar()
            if self.winfo_exists():
                self.refresh()
            renamed = [it for it in res.done
                       if os.path.normcase(it.dst) != os.path.normcase(next(o for p, o, _ in rows if p.id == it.photo_id))]
            msg = []
            if renamed:
                msg.append(f"{len(renamed):,}장은 원래 자리에 같은 이름의 파일이 있어서 이름 뒤에 _1 같은 번호를 붙였어요.")
            gone = [it for it, why in res.skipped]
            if gone:
                msg.append(f"{len(gone):,}장은 삭제함 폴더에 파일이 없어요. 탐색기에서 지웠을 수 있어요. "
                           "‘목록에서 빼기’로 목록에서 뺄 수 있어요.")
            if res.failed:
                lines = "\n".join(f"· {os.path.basename(it.src)}: {why}" for it, why in res.failed[:8])
                msg.append(f"{len(res.failed):,}장은 옮기지 못했어요.\n{lines}")
            if msg:
                messagebox.showinfo(APP_TITLE, "\n\n".join(msg), parent=self if self.winfo_exists() else app.root)

        def error(e):
            app.busy["trash"] = False
            messagebox.showerror(APP_TITLE, f"되돌리지 못했어요:\n{e}", parent=app.root)

        app.worker.run(lambda: trash.restore(app.lib, rows), done, error)

    def forget(self):
        rows = self._picked()
        if not rows:
            messagebox.showinfo(APP_TITLE, "목록에서 뺄 사진을 골라 주세요.", parent=self)
            return
        if not messagebox.askyesno(APP_TITLE, (
                f"{len(rows):,}장을 이 프로그램의 목록에서 뺄까요?\n\n"
                "삭제함 폴더의 파일은 그대로 두고, 이 사진의 태그와 인물 정보만 목록에서 빠져요. "
                "빼고 나면 이 프로그램에서 되돌릴 수 없어요."), parent=self):
            return
        self.app.lib.forget_photos([p.id for p, _, _ in rows])
        self.refresh()
        self.app.refresh_sidebar()


class SettingsDialog(tk.Toplevel):
    def __init__(self, app: App):
        super().__init__(app.root)
        self.app = app
        self.title("설정")
        self.transient(app.root)
        self.resizable(False, True)
        # the settings are taller than a small screen: they scroll, and 저장/취소 stay in view below them
        bottom = ttk.Frame(self, padding=(16, 8, 16, 14))
        bottom.pack(side="bottom", fill="x")
        sf = ScrollFrame(self)
        sf.pack(fill="both", expand=True)
        self.bind("<MouseWheel>", sf._wheel)
        self.bind("<Button-4>", lambda e: sf.canvas.yview_scroll(-3, "units"))
        self.bind("<Button-5>", lambda e: sf.canvas.yview_scroll(3, "units"))
        f = ttk.Frame(sf.inner, padding=(16, 16, 16, 4))
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="태그 저장 방식", font=("", 10, "bold")).pack(anchor="w")
        self.storage = tk.StringVar(value=app.settings.get("tag_storage", tagsync.DB_AND_FILE))
        ttk.Radiobutton(f, value=tagsync.DB_AND_FILE, variable=self.storage,
                        text="데이터베이스 + 사진 파일 (JPEG)").pack(anchor="w", pady=(4, 0))
        ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left",
                  text="윈도우 탐색기의 ‘태그’ 칸과 검색(태그:가족)에서도 보이고, 다른 PC로 옮겨도 태그가 남아요. "
                       "사진 화질은 그대로이고 파일 안의 메타데이터만 바뀌어요. "
                       "사진을 다른 사람에게 보내면 파일에 쓴 태그도 함께 전달돼요.").pack(anchor="w", padx=(22, 0))
        ttk.Radiobutton(f, value=tagsync.DB_ONLY, variable=self.storage,
                        text="데이터베이스만").pack(anchor="w", pady=(8, 0))
        ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left",
                  text="원본 파일을 전혀 바꾸지 않아요. 태그는 이 프로그램에서만 보여요.").pack(anchor="w", padx=(22, 0))

        ttk.Label(f, text="지도", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        self.map_tiles = tk.BooleanVar(value=app.settings.get("map_tiles") is True)
        ttk.Checkbutton(f, variable=self.map_tiles, text="지도 배경 그림 받기 (OpenStreetMap)").pack(anchor="w", pady=(4, 0))
        ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left",
                  text="켜면 보고 있는 지역의 지도 그림을 인터넷에서 받아요. 사진을 찍은 대략적인 지역과 이 PC의 인터넷 주소가 "
                       "OpenStreetMap 서버에 전달돼요. 끄면 이미 받아 둔 그림과 핀만 보여요.").pack(anchor="w", padx=(22, 0))

        ttk.Label(f, text="화면", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="테마").pack(side="left")
        self.theme = tk.StringVar(value=ui_theme.MODES.get(app.settings.get("theme", "system"), ui_theme.MODES["system"]))
        ttk.Combobox(row, textvariable=self.theme, state="readonly", width=18,
                     values=list(ui_theme.MODES.values())).pack(side="left", padx=6)
        ttk.Label(row, text="(프로그램을 다시 켜면 바뀌어요)", foreground=P["muted"]).pack(side="left")
        self.auto_rescan = tk.BooleanVar(value=app.settings.get("auto_rescan", True))
        ttk.Checkbutton(f, variable=self.auto_rescan, text="프로그램을 켤 때 폴더에서 새 사진·바뀐 사진 찾기").pack(anchor="w", pady=(6, 0))
        self.auto_analyze = tk.BooleanVar(value=app.settings.get("auto_analyze", True))
        ttk.Checkbutton(f, variable=self.auto_analyze, text="새 사진을 찾으면 인물 분석도 이어서 하기").pack(anchor="w")

        ttk.Label(f, text="삭제함", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        row = ttk.Frame(f)
        row.pack(anchor="w", fill="x", pady=(4, 0))
        self.trash_dir = tk.StringVar(value=app.trash_folder())
        ttk.Label(row, textvariable=self.trash_dir, foreground=P["muted"], wraplength=330).pack(side="left")
        ttk.Button(row, text="바꾸기…", command=self.pick_trash).pack(side="left", padx=6)
        self.confirm_delete = tk.BooleanVar(value=app.settings.get("confirm_delete", True))
        ttk.Checkbutton(f, variable=self.confirm_delete,
                        text="삭제할 때마다 묻기 (삭제는 이 폴더로 옮기는 거예요)").pack(anchor="w")

        ttk.Label(f, text="여행 찾기", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="집에서").pack(side="left")
        self.trip_km = tk.IntVar(value=int(float(app.settings.get("trip_home_km", trips_mod.HOME_KM))))
        ttk.Spinbox(row, from_=10, to=1000, increment=10, textvariable=self.trip_km, width=6).pack(side="left", padx=4)
        ttk.Label(row, text="km 넘게 떨어진 곳, 사진 사이가").pack(side="left")
        self.trip_gap = tk.IntVar(value=int(float(app.settings.get("trip_gap_hours", trips_mod.GAP_HOURS))))
        ttk.Spinbox(row, from_=6, to=240, increment=6, textvariable=self.trip_gap, width=5).pack(side="left", padx=4)
        ttk.Label(row, text="시간 넘게 비면 다른 여행").pack(side="left")
        ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left",
                  text="집은 사진을 가장 많은 날 찍은 곳으로 정해요. 장소 이름은 프로그램에 든 지명 목록에서 찾고, "
                       "위치 정보를 인터넷으로 보내지 않아요.").pack(anchor="w", padx=(0, 0))

        ttk.Label(f, text="음식·사물 제안", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="음식 기준").pack(side="left")
        self.food_t = tk.DoubleVar(value=float(app.settings.get("food_threshold", objects.FOOD_THRESHOLD)))
        ttk.Spinbox(row, from_=0.05, to=0.95, increment=0.05, textvariable=self.food_t, width=6).pack(side="left", padx=4)
        ttk.Label(row, text="  사물·풍경 기준").pack(side="left")
        self.other_t = tk.DoubleVar(value=float(app.settings.get("other_threshold", objects.OTHER_THRESHOLD)))
        ttk.Spinbox(row, from_=0.05, to=0.95, increment=0.05, textvariable=self.other_t, width=6).pack(side="left", padx=4)
        ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left",
                  text="이름끼리 비교한 확실함(0~1)이에요. 낮추면 제안이 많아지고, 높이면 확실한 것만 제안해요. "
                       "분석은 이 PC나 분석 서버에서만 해요.").pack(anchor="w")

        ttk.Label(f, text="인물 분석", font=("", 10, "bold")).pack(anchor="w", pady=(14, 0))
        self.analysis_mode = tk.StringVar(value=app.settings.get("analysis_mode", analyzers.LOCAL))
        ttk.Radiobutton(f, value=analyzers.LOCAL, variable=self.analysis_mode,
                        text="이 PC에서 분석").pack(anchor="w", pady=(4, 0))
        srv_row = ttk.Frame(f)
        srv_row.pack(anchor="w", fill="x")
        ttk.Radiobutton(srv_row, value=analyzers.SERVER, variable=self.analysis_mode,
                        text="분석 서버에 맡기기 (꺼져 있으면 이 PC에서)").pack(side="left")
        ttk.Button(srv_row, text="분석 서버…", command=lambda: ServerDialog(app, self)).pack(side="left", padx=8)
        self.server_label = ttk.Label(f, foreground=P["muted"], wraplength=420, justify="left")
        self.server_label.pack(anchor="w", padx=(22, 0))
        self.show_server()
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=2)
        ttk.Label(row, text="후보 묶기 기준 (높을수록 엄격)").pack(side="left")
        self.group_t = tk.DoubleVar(value=float(app.settings["group_threshold"]))
        ttk.Spinbox(row, from_=0.25, to=0.8, increment=0.01, textvariable=self.group_t, width=6).pack(side="left", padx=6)
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=2)
        ttk.Label(row, text="자동 추천 기준 (높을수록 엄격)").pack(side="left")
        self.sug_t = tk.DoubleVar(value=float(app.settings["suggest_threshold"]))
        ttk.Spinbox(row, from_=0.25, to=0.8, increment=0.01, textvariable=self.sug_t, width=6).pack(side="left", padx=6)

        btns = ttk.Frame(bottom)
        btns.pack(anchor="e")
        ttk.Button(btns, text="저장", command=self.save, style="Accent.TButton").pack(side="left")
        ttk.Button(btns, text="취소", command=self.destroy).pack(side="left", padx=(6, 0))
        self.update_idletasks()
        room = self.winfo_screenheight() - bottom.winfo_reqheight() - 140
        sf.canvas.configure(width=f.winfo_reqwidth(), height=max(300, min(f.winfo_reqheight(), room)))
        remember_place(self, app, "settings")
        self.grab_set()

    def pick_trash(self):
        d = filedialog.askdirectory(parent=self, title="삭제함으로 쓸 폴더",
                                    initialdir=os.path.dirname(self.trash_dir.get()) or str(Path.home()))
        if not d:
            return
        d = os.path.abspath(d)
        problem = trash.folder_problem(d)
        if problem:
            messagebox.showwarning(APP_TITLE, problem, parent=self)
            return
        self.trash_dir.set(d)

    def show_server(self):
        srv = self.app.settings.get("analysis_server") or {}
        if srv.get("address"):
            self.server_label.configure(text=f"등록된 서버: {srv.get('name') or '이름 없음'} ({srv['address']}, "
                                             f"인증서 {remote.short_fingerprint(srv.get('fingerprint', ''))})")
        else:
            self.server_label.configure(text="등록된 서버가 없어요. ‘분석 서버…’에서 등록해 주세요.")

    def save(self):
        app = self.app
        old = app.settings.get("tag_storage", tagsync.DB_AND_FILE)
        app.settings["analysis_mode"] = self.analysis_mode.get()
        new = self.storage.get()
        try:
            app.settings["group_threshold"] = round(float(self.group_t.get()), 2)
            app.settings["suggest_threshold"] = round(float(self.sug_t.get()), 2)
        except (tk.TclError, ValueError):
            pass
        try:
            old_t = (app.settings.get("food_threshold"), app.settings.get("other_threshold"))
            app.settings["food_threshold"] = round(min(0.95, max(0.05, float(self.food_t.get()))), 2)
            app.settings["other_threshold"] = round(min(0.95, max(0.05, float(self.other_t.get()))), 2)
            if old_t != (app.settings["food_threshold"], app.settings["other_threshold"]):
                app.root.after(200, app.refresh_object_suggestions)
        except (tk.TclError, ValueError):
            pass
        try:
            app.settings["trip_home_km"] = min(1000.0, max(5.0, float(self.trip_km.get())))
            app.settings["trip_gap_hours"] = min(240.0, max(3.0, float(self.trip_gap.get())))
        except (tk.TclError, ValueError):
            pass
        app.settings["tag_storage"] = new
        app.settings["auto_rescan"] = bool(self.auto_rescan.get())
        app.settings["auto_analyze"] = bool(self.auto_analyze.get())
        app.settings["confirm_delete"] = bool(self.confirm_delete.get())
        if os.path.normcase(self.trash_dir.get()) != os.path.normcase(trash.default_folder()) or app.settings.get("trash_folder"):
            app.settings["trash_folder"] = self.trash_dir.get()
        app.settings["theme"] = next((k for k, v in ui_theme.MODES.items() if v == self.theme.get()), "system")
        app.settings["map_tiles"] = bool(self.map_tiles.get())
        app.map.set_online(app.settings["map_tiles"])
        if not paths.save_settings(app.settings):
            messagebox.showwarning(APP_TITLE, "설정을 저장하지 못했어요. 프로그램을 다시 켜면 이전 설정으로 돌아갈 수 있어요.", parent=self)
        self.destroy()
        app.update_status()
        app.refresh_sidebar()
        app.check_server_status()
        if old == tagsync.DB_ONLY and new == tagsync.DB_AND_FILE:
            ids = tagsync.jpeg_ids(app.lib)
            if ids and messagebox.askyesno(APP_TITLE, f"지금까지 단 태그를 사진 파일에도 쓸까요?\n\nJPEG 사진 {len(ids):,}장에 써요. 화질은 바뀌지 않아요."):
                app._tag_write_q.put(ids)


# =============================================================================== analysis server
class ServerDialog(tk.Toplevel):
    """Find, register, test and forget the analysis server."""

    def __init__(self, app: App, settings_dialog: Optional["SettingsDialog"] = None):
        super().__init__(settings_dialog or app.root)
        self.app = app
        self.sd = settings_dialog
        self.title("분석 서버")
        self.transient(settings_dialog or app.root)
        self.resizable(False, False)
        f = ttk.Frame(self, padding=16)
        f.pack(fill="both", expand=True)
        ttk.Label(f, wraplength=460, justify="left", text=(
            "그래픽카드가 있는 집 안의 다른 PC에서 ‘사진정리 분석 서버’를 실행하면 인물 분석을 그 PC에 맡길 수 있어요. "
            "서버가 꺼져 있거나 연결이 끊기면 이 PC에서 이어서 분석해요. "
            "서버로는 크기를 줄이고 위치·촬영 정보를 뺀 사진만 보내고, 서버는 아무것도 저장하지 않아요.")).pack(anchor="w")
        self.current = ttk.Label(f, justify="left", wraplength=460)
        self.current.pack(anchor="w", pady=(10, 6))
        self.found = tk.Listbox(f, height=4, width=64)
        self.found.pack(fill="x")
        self._found: list[dict] = []
        btns = ttk.Frame(f)
        btns.pack(anchor="w", pady=(8, 0))
        self.find_btn = ttk.Button(btns, text="서버 찾기", command=self.find)
        self.find_btn.pack(side="left")
        ttk.Button(btns, text="고른 서버 등록", command=self.register_selected).pack(side="left", padx=4)
        ttk.Button(btns, text="주소 직접 입력", command=self.register_address).pack(side="left")
        btns2 = ttk.Frame(f)
        btns2.pack(anchor="w", pady=(6, 0))
        ttk.Button(btns2, text="연결 시험", command=self.test).pack(side="left")
        ttk.Button(btns2, text="등록 해제", command=self.forget).pack(side="left", padx=4)
        ttk.Button(btns2, text="닫기", command=self.destroy).pack(side="left")
        self.status = ttk.Label(f, foreground=P["accent_text"], wraplength=460, justify="left")
        self.status.pack(anchor="w", pady=(8, 0))
        self.refresh()
        remember_place(self, app, "server", settings_dialog or app.root)
        self.grab_set()

    def refresh(self):
        srv = self.app.settings.get("analysis_server") or {}
        if srv.get("address"):
            self.current.configure(text=f"등록된 서버: {srv.get('name') or '이름 없음'}\n주소 {srv['address']} · "
                                        f"인증서 지문 {remote.short_fingerprint(srv['fingerprint'])}")
        else:
            self.current.configure(text="등록된 서버가 없어요.")
        if self.sd is not None and self.sd.winfo_exists():
            self.sd.show_server()

    def find(self):
        self.find_btn.configure(state="disabled")
        self.status.configure(text="집 안 네트워크에서 찾는 중…")

        def done(found):
            if not self.winfo_exists():
                return
            self.find_btn.configure(state="normal")
            self._found = found
            self.found.delete(0, "end")
            for d in found:
                self.found.insert("end", f"{d['name']}  ·  {d['address']}  ·  {d['device']}  ·  "
                                         f"지문 {remote.short_fingerprint(d['fingerprint'])}")
            self.status.configure(text=f"서버 {len(found)}대를 찾았어요." if found else
                                  "서버를 찾지 못했어요. 서버 PC에서 프로그램이 켜져 있는지 확인하거나, 서버 창의 주소를 직접 입력해 주세요.")

        self.app.worker.run(lambda: remote.discover(1.5), done,
                            lambda e: (self.find_btn.configure(state="normal"), self.status.configure(text=f"찾지 못했어요: {e}")))

    def register_selected(self):
        sel = self.found.curselection()
        if not sel:
            self.status.configure(text="먼저 ‘서버 찾기’로 찾은 서버를 골라 주세요.")
            return
        d = self._found[sel[0]]
        self._pair_with(d["address"], d["name"], d["fingerprint"])

    def register_address(self):
        addr = ask_string(self.app, self, "server_address", "분석 서버", "서버 창에 나온 주소를 입력해 주세요 (예: 192.168.0.20:47120)")
        if not addr:
            return
        try:
            remote.split_address(addr)
        except ValueError:
            self.status.configure(text="주소 형식이 맞지 않아요.")
            return
        self.status.configure(text="연결하는 중…")

        def got_fp(fp):
            self._pair_with(addr.strip(), "", fp)

        self.app.worker.run(lambda: remote.RemoteServer(addr, "").server_fingerprint(), got_fp,
                            lambda e: self.status.configure(text=f"연결할 수 없어요: {e}"))

    def _pair_with(self, address: str, name: str, fp: str):
        code = ask_string(
            self.app, self, "server_code", "분석 서버 등록",
            f"서버 창에서 ‘등록 받기’를 누르고, 나온 6자리 번호를 입력해 주세요.\n\n"
            f"서버 창의 인증서 지문이 {remote.short_fingerprint(fp)} 와 같은지도 확인해 주세요.\n"
            f"다르면 등록하지 마세요.")
        if not code:
            return
        client = remote.RemoteServer(address, "")
        pc_name = (os.environ.get("COMPUTERNAME") or socket.gethostname() or "사진정리")[:40]
        self.status.configure(text="등록하는 중…")

        def work():
            client.pair(code.strip(), pc_name, expected_fp=fp)
            info = client.info()
            return info

        def done(info):
            self.app.settings["analysis_server"] = {
                "name": str(info.get("name") or name)[:60], "address": address,
                "fingerprint": client.fingerprint, "token": remote.protect(client.token)}
            self.app.settings["analysis_mode"] = analyzers.SERVER
            paths.save_settings(self.app.settings)
            if self.sd is not None and self.sd.winfo_exists():
                self.sd.analysis_mode.set(analyzers.SERVER)
            self.refresh()
            self.status.configure(text=f"등록했어요. 이제 인물 분석을 이 서버({info.get('device', '')})에 맡겨요.")

        def err(e):
            msg = str(e)
            if "403" in msg:
                msg = "등록 번호가 맞지 않거나 시간이 지났어요. 서버 창에서 ‘등록 받기’를 다시 눌러 새 번호로 해 주세요."
            self.status.configure(text=f"등록하지 못했어요: {msg}")

        self.app.worker.run(work, done, err)

    def test(self):
        srv = self.app.analysis_server() if self.app.settings.get("analysis_server") else None
        if srv is None:
            stored = self.app.settings.get("analysis_server") or {}
            if not stored.get("address"):
                self.status.configure(text="등록된 서버가 없어요.")
                return
            srv = remote.RemoteServer(stored["address"], stored["fingerprint"], remote.unprotect(stored.get("token", "")))
        self.status.configure(text="확인하는 중…")
        self.app.worker.run(srv.info, lambda info: self.status.configure(
            text=f"연결돼요: {info.get('name', '')} · {info.get('device', '')} · 동시에 {info.get('max_inflight', '?')}장"),
            lambda e: self.status.configure(text=f"연결할 수 없어요: {e}\n인물 분석은 이 PC에서 진행돼요."))

    def forget(self):
        if not self.app.settings.get("analysis_server"):
            return
        if messagebox.askyesno(APP_TITLE, "등록된 분석 서버를 지울까요?\n서버 창의 ‘등록된 프로그램’ 목록에서도 지울 수 있어요.", parent=self):
            self.app.settings.pop("analysis_server", None)
            self.app.settings["analysis_mode"] = analyzers.LOCAL
            paths.save_settings(self.app.settings)
            if self.sd is not None and self.sd.winfo_exists():
                self.sd.analysis_mode.set(analyzers.LOCAL)
            self.refresh()


STRANGER_KINDS = ("stranger", "notface")  # library.STRANGER, library.NOT_FACE


class FacePreview(tk.Toplevel):
    """A face shown large, next to the whole photo with the face boxed, to check who it really is.

    ← → move through the faces of the same group or person, Space marks or unmarks the face (when the
    list it came from supports marking), Enter or Esc closes. Extra buttons act on the face shown.
    """

    def __init__(self, people: "PeopleWindow", rows: list, index: int, marked: Optional[set] = None,
                 on_mark: Optional[Callable[[int], None]] = None, mark_text: str = "",
                 actions: Optional[list[tuple[str, Callable]]] = None):
        super().__init__(people)
        self.people, self.app = people, people.app
        self.rows, self.i = rows, index
        self.marked, self.on_mark, self.mark_text = marked, on_mark, mark_text
        self.title("얼굴 크게 보기")
        self.configure(background="#222")
        body = tk.Frame(self, background="#222")
        body.pack(fill="both", expand=True)
        self.face = tk.Label(body, background="#222")
        self.face.pack(side="left", padx=12, pady=12, anchor="n")
        self.photo = tk.Label(body, background="#222")
        self.photo.pack(side="left", fill="both", expand=True, padx=(0, 12), pady=12)
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        self.info = ttk.Label(bar, text="")
        self.info.pack(side="left")
        ttk.Button(bar, text="닫기", command=self.destroy).pack(side="right")
        ttk.Button(bar, text="원본 크게 보기", command=self.open_photo).pack(side="right", padx=4)
        for label, fn in (actions or []):
            ttk.Button(bar, text=label, command=lambda fn=fn: self._act(fn)).pack(side="right", padx=4)
        if on_mark:
            self.mark_btn = ttk.Button(bar, text="", command=self.toggle_mark)
            self.mark_btn.pack(side="right", padx=4)
        ttk.Button(bar, text="◀", width=3, command=lambda: self.go(-1)).pack(side="left", padx=(12, 2))
        ttk.Button(bar, text="▶", width=3, command=lambda: self.go(1)).pack(side="left")
        self.bind("<Left>", lambda e: self.go(-1))
        self.bind("<Right>", lambda e: self.go(1))
        self.bind("<space>", lambda e: self.toggle_mark())
        self.bind("<Escape>", lambda e: self.destroy())
        self.bind("<Return>", lambda e: self.destroy())
        self._imgs = []
        self.geometry("1180x720")
        remember_place(self, self.app, "face_preview", people, size=True)
        self.show()
        self.focus_set()

    @property
    def row(self):
        return self.rows[self.i]

    def go(self, d):
        self.i = (self.i + d) % len(self.rows)
        self.show()

    def toggle_mark(self):
        if self.on_mark:
            self.on_mark(self.row["id"])
            self._update_mark()

    def _update_mark(self):
        if self.on_mark:
            on = self.row["id"] in self.marked
            self.mark_btn.configure(text=("✔ " if on else "") + self.mark_text + " (Space)")
            self.face.configure(highlightthickness=4 if on else 0, highlightbackground=P["danger"])

    def _act(self, fn):
        fn(self.row)
        self.destroy()

    def open_photo(self):
        Viewer(self.app, [self.row["photo_id"]], 0)

    def show(self):
        r = self.row
        box = (r["x"], r["y"], r["w"], r["h"])
        path = r["path"]
        self.info.configure(text=f"{self.i + 1} / {len(self.rows)}  ·  {os.path.basename(path)}")
        self._update_mark()
        want = (r["id"], self.i)

        def load():
            from PIL import ImageDraw
            crop = thumbs.face_crop(path, box, 300)
            im = thumbs.load_preview(path, 1400)
            if im is not None:
                im = im.convert("RGB")
                W, H = im.size
                d = ImageDraw.Draw(im)
                x, y, w, h = box
                lw = max(3, int(max(W, H) / 300))
                d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=(255, 70, 70), width=lw)
            return crop, im

        def done(res):
            if not self.winfo_exists() or (self.row["id"], self.i) != want:
                return
            crop, im = res
            self._imgs = []
            if crop is not None:
                ci = ImageTk.PhotoImage(crop)
                self._imgs.append(ci)
                self.face.configure(image=ci, text="")
            if im is not None:
                maxw = max(200, self.photo.winfo_width() or 800)
                maxh = max(200, self.photo.winfo_height() or 600)
                im.thumbnail((maxw, maxh))
                pi = ImageTk.PhotoImage(im)
                self._imgs.append(pi)
                self.photo.configure(image=pi, text="")
            else:
                self.photo.configure(image="", text="사진을 열 수 없어요", foreground="white")

        self.app.worker.run(load, done)


# =============================================================================== people window
class PeopleWindow(tk.Toplevel):
    FACE = 72

    def __init__(self, app: App):
        super().__init__(app.root)
        self.app = app
        self.title("인물 (2단계)")
        self.geometry("980x720")
        remember_place(self, app, "people", size=True)
        self._imgs: dict[int, ImageTk.PhotoImage] = {}
        self._crop_q: "queue.LifoQueue[tuple]" = queue.LifoQueue()
        self._crop_waiters: dict[int, list] = {}
        self._crop_dir = paths.faces_dir()
        self._alive = True
        for _ in range(2):
            threading.Thread(target=self._crop_worker, daemon=True).start()

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.analyze_btn = ttk.Button(top, text="인물 분석 시작", command=self.toggle_analyze, style="Accent.TButton")
        self.analyze_btn.pack(side="left")
        self.progress = ttk.Progressbar(top, length=220)
        self.progress.pack(side="left", padx=8)
        self.progress_label = ttk.Label(top, text="")
        self.progress_label.pack(side="left")
        ttk.Button(top, text="후보 다시 묶기", command=self.load_groups).pack(side="right")

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.cand = ScrollFrame(self.nb)
        self.nb.add(self.cand, text="인물 후보 (이름 붙이기)")
        pf = ttk.Frame(self.nb)
        self.nb.add(pf, text="이름 붙인 인물")
        left = ttk.Frame(pf)
        left.pack(side="left", fill="y", padx=(0, 8), pady=8)
        # buttons first at the bottom, so a short window never hides them
        ttk.Button(left, text="이 인물 사진 보기", command=self.show_person_photos).pack(side="bottom", fill="x")
        ttk.Button(left, text="폴더에 넣기…", command=self.move_to_folder).pack(side="bottom", fill="x", pady=(0, 4))
        pb = ttk.Frame(left)
        pb.pack(side="bottom", fill="x", pady=4)
        ttk.Button(pb, text="이름 바꾸기", command=self.rename_person).pack(side="left")
        ttk.Button(pb, text="삭제", command=self.delete_person).pack(side="left", padx=4)
        self.plist = ttk.Treeview(left, show="tree", selectmode="extended", height=8)
        self.plist.column("#0", width=230)
        self.plist.pack(fill="both", expand=True)
        self.plist.bind("<<TreeviewSelect>>", lambda e: self.show_person())
        self.plist.bind("<Button-3>", self._plist_menu)
        self.pdetail = ScrollFrame(pf)
        self.pdetail.pack(side="left", fill="both", expand=True, pady=8)
        self.hidden = ScrollFrame(self.nb)
        self.nb.add(self.hidden, text="숨긴 얼굴")
        self.nb.bind("<<NotebookTabChanged>>",
                     lambda e: self.load_hidden() if self.nb.select() == str(self.hidden) else None)

        self.protocol("WM_DELETE_WINDOW", self.close)
        self.update_progress()
        self.load_groups()
        self.load_people()

    def close(self):
        self._alive = False
        self.destroy()

    # ----------------------------------------------------------------- face crops
    def _crop_worker(self):
        while True:
            fid, path, box = self._crop_q.get()
            if not self._alive:
                continue
            out = self._crop_dir / f"{fid}.jpg"
            im = None
            try:
                if out.exists():
                    im = Image.open(out).convert("RGB")
                else:
                    im = thumbs.face_crop(path, box, self.FACE)
                    if im is not None:
                        out.parent.mkdir(parents=True, exist_ok=True)
                        im.save(out, "JPEG", quality=88)
            except Exception:
                im = None
            if im is None:
                im = Image.new("RGB", (self.FACE, self.FACE), P["face_bg"])
            self.app.worker.ui(lambda fid=fid, im=im: self._got_crop(fid, im))

    def _got_crop(self, fid, im):
        if not self._alive or not self.winfo_exists():
            return
        self._imgs[fid] = ImageTk.PhotoImage(im)
        for lbl in self._crop_waiters.pop(fid, []):
            try:
                lbl.configure(image=self._imgs[fid])
            except tk.TclError:
                pass

    def face_label(self, parent, row, **kw) -> tk.Label:
        lbl = tk.Label(parent, width=self.FACE, height=self.FACE, background=P["face_bg"], bd=2, relief="flat", **kw)
        fid = row["id"]
        if fid in self._imgs:
            lbl.configure(image=self._imgs[fid])
        else:
            lbl.configure(image=self._blank())
            self._crop_waiters.setdefault(fid, []).append(lbl)
            self._crop_q.put((fid, row["path"], (row["x"], row["y"], row["w"], row["h"])))
        return lbl

    def _blank(self):
        if not hasattr(self, "_blank_img"):
            self._blank_img = ImageTk.PhotoImage(Image.new("RGB", (self.FACE, self.FACE), P["placeholder"]))
        return self._blank_img

    # ----------------------------------------------------------------- analysis
    def toggle_analyze(self):
        if self.app.busy.get("faces"):
            self.app.stop_faces()
            self.analyze_btn.configure(text="멈추는 중…", state="disabled")
            return
        self.analyze_btn.configure(text="멈추기")

        def prog(i, n):
            if self.winfo_exists():
                self.progress.configure(maximum=n, value=i)
                self.progress_label.configure(text=f"분석 중 {i:,}/{n:,}장")

        def done():
            if self.winfo_exists():
                self.analyze_btn.configure(text="인물 분석 시작", state="normal")
                self.update_progress()
                self.load_groups()
                self.load_people()

        self.app.analyze_faces(prog, done)

    def update_progress(self):
        d, t = self.app.lib.face_progress()
        self.progress.configure(maximum=max(t, 1), value=d)
        nf = self.app.lib.q("SELECT COUNT(*) FROM faces")[0][0]
        self.progress_label.configure(text=f"{d:,}/{t:,}장 분석됨 · 얼굴 {nf:,}개")
        if self.app.busy.get("faces"):
            self.analyze_btn.configure(text="멈추기")

    # ----------------------------------------------------------------- candidates
    def load_groups(self, show_all=False):
        top = self.cand.canvas.yview()[0]  # keep the place in the list after naming or hiding a group
        self.after_idle(lambda: self.cand.canvas.yview_moveto(top))
        self.cand.clear()
        lib = self.app.lib
        rows = lib.face_rows("f.status='none'")
        inner = self.cand.inner
        if not rows:
            d, t = lib.face_progress()
            msg = ("‘인물 분석 시작’을 누르면 사진에서 얼굴을 찾아요. 시간이 걸릴 수 있고, 중간에 멈춰도 다음에 이어서 해요."
                   if d < t else "이름이 없는 얼굴이 없어요.")
            ttk.Label(inner, text=msg, padding=20, wraplength=700).pack(anchor="w")
            return
        groups = faces.group_faces(rows, float(self.app.settings["group_threshold"]))
        by_id = {r["id"]: r for r in rows}
        names = [n for _, n, _ in lib.persons()]
        known = lib.face_rows("f.status='confirmed' AND f.person_id IS NOT NULL")
        person_names = {pid: n for pid, n, _ in lib.persons()}
        guess_at = float(self.app.settings["suggest_threshold"]) - 0.08

        def guess(g):
            """Name of the person this group most looks like, to prefill (the user still saves)."""
            if not known:
                return ""
            c = np.mean([faces.emb(by_id[f]["embedding"]) for f in g], axis=0)
            c = (c / (np.linalg.norm(c) or 1.0)).astype(np.float32)
            hit = faces.suggest([{"id": 0, "embedding": c.tobytes()}], known, set(), guess_at)
            return person_names.get(hit[0][1], "") if hit else ""

        multi = [g for g in groups if len(g) >= 2]
        singles = [g for g in groups if len(g) == 1]
        ttk.Label(inner, text="닮은 얼굴끼리 묶었어요. 이름을 쓰고 Enter(또는 ‘저장’)를 누르면 그 사람으로 저장돼요.\n"
                              "• 묶음에 섞인 다른 얼굴은 한 번 눌러 빨간 테두리로 표시하면 빼고 저장·숨기기를 해요.\n"
                              "• 얼굴을 두 번 누르면 크게 보며 확인할 수 있어요(← → 다음 얼굴, Space 빼기 표시). 오른쪽 버튼 메뉴도 있어요.\n"
                              "• 모르는 사람이거나 얼굴이 아닌 것은 ‘모르는 사람’ / ‘얼굴 아님’으로 숨기면 후보·추천에 다시 나오지 않고, "
                              "닮은 얼굴도 앞으로 자동으로 숨겨요. ‘숨긴 얼굴’ 탭에서 되돌릴 수 있어요.",
                  wraplength=900, padding=(4, 4), justify="left").pack(anchor="w")
        show = groups if show_all else multi[:40]
        for gi, g in enumerate(show):
            self._group_row(inner, gi + 1, [by_id[f] for f in g], names, guess(g))
        rest = len(groups) - len(show)
        if rest > 0 and not show_all:
            ttk.Button(inner, text=f"나머지 {rest:,}묶음 더 보기 (한 장뿐인 얼굴 {len(singles):,}개 포함)",
                       command=lambda: self.load_groups(True)).pack(anchor="w", pady=8, padx=4)

    def _group_row(self, parent, n, rows, names=(), guess: str = ""):
        box = ttk.LabelFrame(parent, text=f"후보 {n} · 얼굴 {len(rows):,}개", padding=6)
        box.pack(fill="x", padx=4, pady=4)
        strip = ttk.Frame(box)
        strip.pack(fill="x")
        excluded: set[int] = set()
        labels: dict[int, tk.Label] = {}
        count = tk.StringVar()

        def mark(fid):
            if fid in excluded:
                excluded.discard(fid)
            else:
                excluded.add(fid)
            lbl = labels.get(fid)
            if lbl is not None and lbl.winfo_exists():
                on = fid in excluded
                lbl.configure(background=P["danger"] if on else P["face_bg"], relief="solid" if on else "flat")
            count.set(f"빨간 테두리 {len(excluded)}개는 빼고 적용" if excluded else "")

        def hide_one(r, kind):
            self.app.lib.ignore_faces([r["id"]], kind)
            self.after_change()

        def preview(i):
            FacePreview(self, rows, i, excluded, mark, "이 묶음에서 빼기",
                        actions=[("이 얼굴만 얼굴 아님", lambda r: hide_one(r, STRANGER_KINDS[1])),
                                 ("이 얼굴만 모르는 사람", lambda r: hide_one(r, STRANGER_KINDS[0]))])

        shown = rows[:28]
        for i, r in enumerate(shown):
            lbl = self.face_label(strip, r, cursor="hand2")
            lbl.grid(row=i // 14, column=i % 14, padx=2, pady=2)
            labels[r["id"]] = lbl
            lbl.bind("<Button-1>", lambda e, fid=r["id"]: mark(fid))
            lbl.bind("<Double-Button-1>", lambda e, i=i, fid=r["id"]: (mark(fid), preview(i)))
            menu_items = [("크게 보기", lambda i=i: preview(i)),
                          ("이 얼굴만 모르는 사람으로 숨기기", lambda r=r: hide_one(r, STRANGER_KINDS[0])),
                          ("이 얼굴만 얼굴 아님으로 숨기기", lambda r=r: hide_one(r, STRANGER_KINDS[1]))]
            lbl.bind("<Button-3>", lambda e, m=menu_items: self._popup(e, m))
        if len(rows) > len(shown):
            ttk.Button(strip, text=f"+{len(rows) - len(shown):,}개 크게 보며 넘기기",
                       command=lambda: preview(len(shown))).grid(row=2, column=0, columnspan=6, sticky="w", pady=2)

        line = ttk.Frame(box)
        line.pack(fill="x", pady=(6, 0))
        ttk.Label(line, text="이름").pack(side="left")
        var = tk.StringVar(value=guess)
        cb = ttk.Combobox(line, textvariable=var, values=list(names), width=22)
        cb.pack(side="left", padx=4)

        def save(e=None):
            name = clean_tag(var.get())
            if not name:
                cb.focus_set()
                return
            ids = [r["id"] for r in rows if r["id"] not in excluded]
            if ids:
                lib = self.app.lib
                lib.set_face_person(ids, lib.person_id(name), "confirmed")
                self.after_change()

        cb.bind("<Return>", save)
        ttk.Button(line, text="저장", command=save).pack(side="left")
        if guess:
            ttk.Label(line, text=f"‘{guess}’ 같아요", foreground=P["accent_text"]).pack(side="left", padx=6)

        def hide(kind):
            ids = [r["id"] for r in rows if r["id"] not in excluded]
            if ids:
                self.app.lib.ignore_faces(ids, kind)
                self.after_change()

        ttk.Button(line, text="사진 보기",
                   command=lambda: self.show_photos({r["photo_id"] for r in rows}, "인물 후보")).pack(side="right")
        ttk.Button(line, text="얼굴 아님", command=lambda: hide(STRANGER_KINDS[1])).pack(side="right", padx=4)
        ttk.Button(line, text="모르는 사람", command=lambda: hide(STRANGER_KINDS[0])).pack(side="right")
        ttk.Label(box, textvariable=count, foreground=P["danger"]).pack(anchor="w")

    def _popup(self, e, items):
        m = tk.Menu(self, tearoff=False)
        for label, fn in items:
            m.add_command(label=label, command=fn)
        m.tk_popup(e.x_root, e.y_root)

    def ask_name(self, title) -> Optional[str]:
        names = [n for _, n, _ in self.app.lib.persons()]
        v = ask_string(self.app, self, "name_dialog", title, "이름 (이미 있는 이름을 고르면 그 사람에 더해져요)",
                       values=names)
        return clean_tag(v or "") or None

    def name_group(self, face_ids):
        if not face_ids:
            return
        name = self.ask_name("이름 붙이기")
        if not name:
            return
        lib = self.app.lib
        pid = lib.person_id(name)
        lib.set_face_person(face_ids, pid, "confirmed")
        self.after_change()

    def load_hidden(self):
        self.hidden.clear()
        inner = self.hidden.inner
        lib = self.app.lib
        ttk.Label(inner, wraplength=860, justify="left", padding=(4, 4), text=(
            "숨긴 얼굴은 인물 후보와 추천에 나오지 않아요. 잘못 숨겼으면 눌러서 고른 뒤 되돌리세요. "
            "직접 숨긴 얼굴과 닮은 얼굴은 새로 분석할 때도 자동으로 숨겨져요.")).pack(anchor="w")
        for kind, title in ((STRANGER_KINDS[0], "모르는 사람"), (STRANGER_KINDS[1], "얼굴 아님")):
            rows = lib.ignored_rows(kind)
            auto = sum(1 for r in rows if r["ignored_auto"])
            box = ttk.LabelFrame(inner, padding=6,
                                 text=f"{title} · {len(rows):,}개" + (f" (비슷해서 자동으로 숨긴 {auto:,}개 포함)" if auto else ""))
            box.pack(fill="x", padx=4, pady=4)
            if not rows:
                ttk.Label(box, text="없어요.", foreground=P["muted"]).pack(anchor="w")
                continue
            grid = ttk.Frame(box)
            grid.pack(fill="x")
            picked: set[int] = set()
            shown = rows[:200]
            for i, r in enumerate(shown):
                lbl = self.face_label(grid, r, cursor="hand2")
                lbl.grid(row=i // 11, column=i % 11, padx=2, pady=2)

                def toggle(e, fid=r["id"], lbl=lbl, picked=picked):
                    if fid in picked:
                        picked.discard(fid)
                        lbl.configure(background=P["face_bg"], relief="flat")
                    else:
                        picked.add(fid)
                        lbl.configure(background=P["ok"], relief="solid")

                lbl.bind("<Button-1>", toggle)
            if len(rows) > len(shown):
                ttk.Label(box, text=f"… 외 {len(rows) - len(shown):,}개", foreground=P["muted"]).pack(anchor="w")
            b = ttk.Frame(box)
            b.pack(anchor="w", pady=(4, 0))

            def restore(ids):
                if ids:
                    lib.unignore_faces(list(ids))
                    self.after_change()
                    self.load_hidden()

            ttk.Button(b, text="고른 얼굴 되돌리기", command=lambda p=picked: restore(p)).pack(side="left")
            ttk.Button(b, text="모두 되돌리기", command=lambda rs=rows, t=title: messagebox.askyesno(
                APP_TITLE, f"‘{t}’로 숨긴 얼굴 {len(rs):,}개를 모두 되돌릴까요?", parent=self)
                and restore([r["id"] for r in rs])).pack(side="left", padx=4)

    def after_change(self):
        faces.refresh_suggestions(self.app.lib, float(self.app.settings["suggest_threshold"]))
        self.load_groups()
        self.load_people()
        self.app.refresh_sidebar()
        self.app.show_selection()

    # ----------------------------------------------------------------- people
    def load_people(self):
        t = self.plist
        sel = [i for i in t.selection() if i.startswith("p:")]
        lib = self.app.lib
        rows = lib.person_rows()
        self.persons = [(pid, name, n) for pid, name, n, _ in rows]
        self._person_by_iid = {f"p:{pid}": (pid, name, n) for pid, name, n, _ in rows}
        sug = dict(lib.q("SELECT person_id, COUNT(*) FROM faces WHERE status='suggested' GROUP BY person_id"))
        t.delete(*t.get_children())
        for folder in lib.person_folders():
            parent = f"f:{folder.rsplit('/', 1)[0]}" if "/" in folder else ""
            t.insert(parent, "end", iid=f"f:{folder}", text=f"📂 {folder.split('/')[-1]}", open=True)
        for pid, name, n, folder in rows:
            extra = f" · 추천 {sug[pid]}" if sug.get(pid) else ""
            t.insert(f"f:{folder}" if folder else "", "end", iid=f"p:{pid}", text=f"{name} ({n:,}장){extra}")
        keep = [i for i in sel if t.exists(i)]
        if keep:
            t.selection_set(keep)
            t.see(keep[0])
        elif rows:
            t.selection_set(f"p:{rows[0][0]}")
        self.show_person()

    def selected_people(self) -> list[tuple[int, str, int]]:
        out, seen = [], set()
        for iid in self.plist.selection():
            if iid.startswith("p:"):
                ids = [iid]
            else:  # a folder: everyone in it
                ids, stack = [], [iid]
                while stack:
                    cur = stack.pop()
                    for c in self.plist.get_children(cur):
                        (ids if c.startswith("p:") else stack).append(c)
            for i in ids:
                if i not in seen and i in self._person_by_iid:
                    seen.add(i)
                    out.append(self._person_by_iid[i])
        return out

    def current_person(self):
        sel = self.plist.selection()
        focus = self.plist.focus()
        iid = focus if focus in sel and focus.startswith("p:") else next((i for i in sel if i.startswith("p:")), None)
        return self._person_by_iid.get(iid) if iid else None

    def move_to_folder(self):
        chosen = self.selected_people()
        if not chosen:
            messagebox.showinfo(APP_TITLE, "폴더에 넣을 인물을 먼저 골라 주세요. Ctrl+클릭으로 여러 명을 고를 수 있어요.", parent=self)
            return
        self.app.ask_person_folder(self, [p[0] for p in chosen], self.load_people)

    def _plist_menu(self, e):
        iid = self.plist.identify_row(e.y)
        if not iid:
            return
        if iid not in self.plist.selection():
            self.plist.selection_set(iid)
        m = tk.Menu(self, tearoff=False)
        if iid.startswith("f:"):
            folder = iid[2:]
            m.add_command(label="폴더 이름 바꾸기…", command=lambda: self.app.rename_person_folder(self, folder, self.load_people))
            m.add_command(label="폴더 풀기 (인물은 남겨요)", command=lambda: self.app.ungroup_person_folder(folder, self.load_people))
        else:
            m.add_command(label="폴더에 넣기…", command=self.move_to_folder)
            m.add_command(label="이름 바꾸기…", command=self.rename_person)
        m.tk_popup(e.x_root, e.y_root)

    def show_person(self):
        self.pdetail.clear()
        inner = self.pdetail.inner
        p = self.current_person()
        if not p:
            ttk.Label(inner, text="‘인물 후보’ 탭에서 얼굴 묶음에 이름을 붙이면 여기에 나와요.", padding=20).pack(anchor="w")
            return
        pid, name, _ = p
        lib = self.app.lib
        sug = lib.face_rows("f.person_id=? AND f.status='suggested'", (pid,))
        conf = lib.face_rows("f.person_id=? AND f.status='confirmed'", (pid,))
        if sug:
            box = ttk.LabelFrame(inner, text=f"‘{name}’ 같아요 · 추천 {len(sug):,}개", padding=6)
            box.pack(fill="x", padx=4, pady=4)
            ttk.Label(box, text="맞으면 그대로, 아니면 얼굴을 눌러 빨간 테두리로 표시한 뒤 ‘확인’을 누르세요. 표시한 얼굴은 다시 추천하지 않아요.",
                      wraplength=640, foreground=P["muted"]).pack(anchor="w")
            wrap = ttk.Frame(box)
            wrap.pack(fill="x")
            no: set[int] = set()
            shown = sug[:48]
            for i, r in enumerate(shown):
                lbl = self.face_label(wrap, r, cursor="hand2")
                lbl.grid(row=i // 8, column=i % 8, padx=2, pady=2)

                def toggle(e, fid=r["id"], lbl=lbl):
                    if fid in no:
                        no.discard(fid)
                        lbl.configure(background=P["face_bg"], relief="flat")
                    else:
                        no.add(fid)
                        lbl.configure(background=P["danger"], relief="solid")

                lbl.bind("<Button-1>", toggle)
                lbl.bind("<Double-Button-1>", lambda e, i=i, t=toggle: (t(e), FacePreview(
                    self, shown, i, no, lambda fid: self._toggle_in(no, wrap, shown, fid), "이 사람 아님")))
            ttk.Button(box, text=f"확인 (표시 안 한 {len(shown):,}개는 ‘{name}’으로)",
                       command=lambda: self.confirm(pid, [r["id"] for r in shown], no)).pack(anchor="w", pady=(6, 0))
        box = ttk.LabelFrame(inner, text=f"‘{name}’ 얼굴 {len(conf):,}개", padding=6)
        box.pack(fill="x", padx=4, pady=4)
        ttk.Label(box, wraplength=640, foreground=P["muted"], justify="left", text=(
            "잘못 들어간 얼굴은 눌러서 빨간 테두리로 고른 뒤 ‘고른 얼굴 빼기’를 누르세요. "
            "두 번 누르면 크게 보며 확인할 수 있어요(← → 다음 얼굴, Space 고르기).")).pack(anchor="w")
        wrap = ttk.Frame(box)
        wrap.pack(fill="x")
        picked: set[int] = set()
        labels: dict[int, tk.Label] = {}
        out_btn = ttk.Button(box, text="고른 얼굴 빼기", state="disabled",
                             command=lambda: self.remove_faces(list(picked), pid))

        def pick(fid):
            if fid in picked:
                picked.discard(fid)
            else:
                picked.add(fid)
            lbl = labels.get(fid)
            if lbl is not None and lbl.winfo_exists():
                on = fid in picked
                lbl.configure(background=P["danger"] if on else P["face_bg"], relief="solid" if on else "flat")
            out_btn.configure(text=f"고른 얼굴 {len(picked)}개 빼기" if picked else "고른 얼굴 빼기",
                              state="normal" if picked else "disabled")

        def zoom(i):
            FacePreview(self, conf, i, picked, pick, "뺄 얼굴로 고르기")

        shown = conf[:96]
        for i, r in enumerate(shown):
            lbl = self.face_label(wrap, r, cursor="hand2")
            lbl.grid(row=i // 8, column=i % 8, padx=2, pady=2)
            labels[r["id"]] = lbl
            lbl.bind("<Button-1>", lambda e, fid=r["id"]: pick(fid))
            lbl.bind("<Double-Button-1>", lambda e, i=i, fid=r["id"]: (pick(fid), zoom(i)))
            lbl.bind("<Button-3>", lambda e, i=i: self._popup(e, [("크게 보기", lambda: zoom(i))]))
        if len(conf) > len(shown):
            ttk.Button(box, text=f"… 외 {len(conf) - len(shown):,}개 크게 보며 넘기기",
                       command=lambda: zoom(len(shown))).pack(anchor="w")
        out_btn.pack(anchor="w", pady=(6, 0))

    def _toggle_in(self, marked: set, wrap, rows, fid):
        if fid in marked:
            marked.discard(fid)
        else:
            marked.add(fid)
        idx = next((k for k, r in enumerate(rows) if r["id"] == fid), None)
        if idx is not None:
            for w in wrap.grid_slaves(row=idx // 8, column=idx % 8):
                on = fid in marked
                w.configure(background=P["danger"] if on else P["face_bg"], relief="solid" if on else "flat")

    def confirm(self, pid, face_ids, rejected):
        lib = self.app.lib
        lib.set_face_person([f for f in face_ids if f not in rejected], pid, "confirmed")
        for f in rejected:
            lib.reject_face(f, pid)
        self.after_change()

    def remove_faces(self, fids, pid):
        if fids and messagebox.askyesno(APP_TITLE, f"고른 얼굴 {len(fids)}개를 이 인물에서 뺄까요?\n"
                                                   "다시 이 인물로 추천하지 않고, 인물 후보로 돌아가요.", parent=self):
            for fid in fids:
                self.app.lib.reject_face(fid, pid)
            self.after_change()

    def rename_person(self):
        p = self.current_person()
        if not p:
            return
        new = ask_string(self.app, self, "name_dialog", APP_TITLE, "새 이름 (다른 인물 이름을 쓰면 두 인물이 합쳐져요)",
                         initial=p[1])
        if new and clean_tag(new):
            self.app.lib.rename_person(p[0], new)
            self.after_change()

    def delete_person(self):
        p = self.current_person()
        if p and messagebox.askyesno(APP_TITLE, f"‘{p[1]}’ 인물을 지울까요?\n얼굴은 다시 이름 없는 후보로 돌아가요. 사진은 그대로예요.",
                                     parent=self):
            self.app.lib.delete_person(p[0])
            self.after_change()

    def show_person_photos(self):
        p = self.current_person()
        if p:
            self.app.search_var.set(f'@"{p[1]}"' if " " in p[1] else f"@{p[1]}")
            self.app.filter, self.app.filter_label = {}, "검색"
            self.app.refresh_photos(False)
            self.app.root.lift()

    def show_photos(self, photo_ids, label):
        app = self.app
        ids = [i for i in app.lib.search("", sort=app.current_sort()) if i in photo_ids]
        app.filter_label = label
        meta = dict(app.grid.meta)
        if ids:
            marks = ",".join("?" * len(ids))
            for r in app.lib.q(f"SELECT id, path, size, mtime, filename, taken_at FROM photos WHERE id IN ({marks})", ids):
                meta[r[0]] = (r[1], r[2], r[3], r[4], r[5])
        app.grid.set_photos(ids, meta, keep_selection=False)
        app.update_status()
        app.root.lift()


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 2 and args[0] == "--selftest":
        from .selftest import run

        sys.exit(run(args[1]))
    if args and args[0] == "--classic":
        args = args[1:]
    open_what = args[1] if len(args) >= 2 and args[0] == "--open" else ""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    try:
        app = App(root)
    except NewerDatabaseError:
        root.withdraw()
        messagebox.showerror(APP_TITLE, "사진 데이터베이스가 이 프로그램보다 새 버전에서 만들어졌어요.\n"
                                        "데이터를 지키기 위해 열지 않았어요. 최신 버전으로 실행해 주세요.")
        root.destroy()
        return
    # the new screen sends people here for the parts it doesn't have yet
    opener = {"people": app.open_people, "objects": app.open_objects, "trash": app.open_trash,
              "organize": lambda: OrganizeDialog(app, "date"), "settings": lambda: SettingsDialog(app),
              "trips": lambda: app.center.select(app.map)}.get(open_what)
    if opener:
        root.after(800, opener)
    root.mainloop()
