"""Window for food, object and scene suggestions: check them (맞아요 / 아니에요) and edit the list of names."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from . import labels as labels_mod
from . import thumbs
from .library import clean_tag
from .ui_theme import P

TITLE = "사진정리"


class ObjectsWindow(tk.Toplevel):
    THUMB = 112
    SHOW = 24  # photos shown per name; the rest are checked with "크게 보며 확인"

    def __init__(self, app):
        from .app import ScrollFrame, remember_place
        super().__init__(app.root)
        self.app = app
        self.title("음식·사물 분류")
        self.geometry("1040x740")
        remember_place(self, app, "objects", size=True)
        self._imgs: dict[int, ImageTk.PhotoImage] = {}
        self._waiters: dict[int, list] = {}
        self._q: "queue.LifoQueue[tuple]" = queue.LifoQueue()
        self._alive = True
        for _ in range(2):
            threading.Thread(target=self._thumb_worker, daemon=True).start()

        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        self.run_btn = ttk.Button(top, text="음식·사물 분석 시작", style="Accent.TButton", command=self.toggle)
        self.run_btn.pack(side="left")
        self.info = ttk.Label(top, text="", style="Muted.TLabel")
        self.info.pack(side="left", padx=10)
        ttk.Label(top, text="보기").pack(side="right", padx=(8, 4))
        self.kind = tk.StringVar(value="전체")
        cb = ttk.Combobox(top, textvariable=self.kind, state="readonly", width=10,
                          values=["전체"] + list(labels_mod.KINDS.values()))
        cb.pack(side="right")
        cb.bind("<<ComboboxSelected>>", lambda e: self.load())

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.cards = ScrollFrame(self.nb)
        self.nb.add(self.cards, text="제안 확인 (맞아요 / 아니에요)")
        self.names = ttk.Frame(self.nb, padding=8)
        self.nb.add(self.names, text="이름 목록")
        self._build_names()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.update_info()
        self.load()

    def close(self):
        self._alive = False
        self.destroy()

    # ----------------------------------------------------------------- thumbnails
    def _thumb_worker(self):
        while True:
            pid, path, mtime = self._q.get()
            if not self._alive:
                continue
            im = None
            try:
                p = thumbs.make_thumb(self.app.cache_dir, path, 256, mtime)
                if p:
                    im = Image.open(p).convert("RGB")
                    im.thumbnail((self.THUMB, self.THUMB))
            except Exception:
                im = None
            self.app.worker.ui(lambda pid=pid, im=im: self._thumb_ready(pid, im))

    def _thumb_ready(self, pid, im):
        if not self._alive or im is None:
            return
        self._imgs[pid] = ImageTk.PhotoImage(im)
        for lbl in self._waiters.pop(pid, []):
            if lbl.winfo_exists():
                lbl.configure(image=self._imgs[pid])

    def thumb(self, parent, photo) -> tk.Label:
        lbl = tk.Label(parent, width=self.THUMB, height=self.THUMB, background=P["face_bg"], bd=3,
                       relief="flat", cursor="hand2")
        if photo.id in self._imgs:
            lbl.configure(image=self._imgs[photo.id])
        else:
            if not hasattr(self, "_blank"):
                self._blank = ImageTk.PhotoImage(Image.new("RGB", (self.THUMB, self.THUMB), P["placeholder"]))
            lbl.configure(image=self._blank)
            self._waiters.setdefault(photo.id, []).append(lbl)
            self._q.put((photo.id, photo.path, photo.mtime))
        return lbl

    # ----------------------------------------------------------------- analysis
    def toggle(self):
        if self.app.busy.get("objects"):
            self.app.stop_flags["objects"] = True
            self.run_btn.configure(text="멈추는 중…", state="disabled")
        else:
            self.app.analyze_objects(on_done=self.after_analysis)
            self.update_info()

    def after_analysis(self):
        if self.winfo_exists():
            self.update_info()
            self.load()

    def update_info(self):
        if not self.winfo_exists():
            return
        busy = self.app.busy.get("objects")
        self.run_btn.configure(text="분석 멈추기" if busy else "음식·사물 분석 시작", state="normal")
        done, total = self.app.objects_progress()
        n = self.app.lib.q("SELECT COUNT(*) FROM photo_labels WHERE status='suggested'")[0][0]
        self.info.configure(text=f"{done:,}/{total:,}장 분석됨 · 확인할 제안 {n:,}개")
        if busy:
            self.after(1500, self.update_info)

    # ----------------------------------------------------------------- suggestions
    def load(self):
        self.cards.clear()
        inner = self.cards.inner
        lib = self.app.lib
        want = next((k for k, v in labels_mod.KINDS.items() if v == self.kind.get()), None)
        rows = {r["id"]: r for r in lib.label_rows(enabled_only=True)}
        by_label: dict[int, list[tuple[int, float]]] = {}
        for pid, lid, score, status in lib.photo_label_rows("suggested"):
            if lid in rows and (want is None or rows[lid]["kind"] == want):
                by_label.setdefault(lid, []).append((pid, score))
        if not by_label:
            ttk.Label(inner, padding=20, justify="left", text=(
                "확인할 제안이 없어요.\n\n‘음식·사물 분석 시작’을 누르면 사진마다 음식 이름, 사물, 풍경을 찾아 제안해요. "
                "맞으면 태그로 붙고, 맞다·아니다를 누를수록 제안이 정확해져요.")).pack(anchor="w")
            return
        ttk.Label(inner, style="Muted.TLabel", wraplength=900, justify="left", text=(
            "맞으면 ‘맞아요’를 누르세요. 아닌 사진은 한 번 눌러 빨간 테두리로 표시하면 ‘아니에요’로 기억해요. "
            "두 번 누르면 크게 볼 수 있어요.")).pack(anchor="w", padx=4, pady=(4, 6))
        order = sorted(by_label, key=lambda lid: -len(by_label[lid]))
        for lid in order[:60]:
            self._card(inner, rows[lid], sorted(by_label[lid], key=lambda x: -x[1]))

    def _card(self, parent, row, items):
        lib = self.app.lib
        box = ttk.LabelFrame(parent, padding=6,
                             text=f"‘{row['name']}’ 같아요 · {labels_mod.KINDS.get(row['kind'], '')} · {len(items):,}장")
        box.pack(fill="x", padx=4, pady=4)
        wrap = ttk.Frame(box)
        wrap.pack(fill="x")
        shown_ids = [pid for pid, _ in items[:self.SHOW]]
        photos = {p.id: p for p in lib.get_photos(shown_ids)}
        shown = [photos[i] for i in shown_ids if i in photos]
        no: set[int] = set()
        labels: dict[int, tk.Label] = {}
        count = tk.StringVar()

        def refresh_count():
            count.set(f"맞아요 ({len(shown) - len(no):,}장)" if no else f"맞아요 ({len(shown):,}장)")

        def toggle(pid):
            if pid in no:
                no.discard(pid)
            else:
                no.add(pid)
            lbl = labels[pid]
            on = pid in no
            lbl.configure(background=P["danger"] if on else P["face_bg"], relief="solid" if on else "flat")
            refresh_count()

        cols = 8
        for i, p in enumerate(shown):
            lbl = self.thumb(wrap, p)
            lbl.grid(row=i // cols, column=i % cols, padx=2, pady=2)
            labels[p.id] = lbl
            lbl.bind("<Button-1>", lambda e, pid=p.id: toggle(pid))
            lbl.bind("<Double-Button-1>", lambda e, i=i: self._view(shown_ids, i))
        refresh_count()
        btns = ttk.Frame(box)
        btns.pack(fill="x", pady=(6, 0))
        ttk.Button(btns, textvariable=count, style="Accent.TButton",
                   command=lambda: self.answer(row, [p.id for p in shown], no)).pack(side="left")
        ttk.Button(btns, text="모두 아니에요",
                   command=lambda: self.answer(row, [], set(p.id for p in shown))).pack(side="left", padx=6)
        if len(items) > len(shown):
            ttk.Label(btns, style="Muted.TLabel",
                      text=f"나머지 {len(items) - len(shown):,}장은 이걸 처리하면 이어서 보여요").pack(side="left", padx=6)
        ttk.Button(btns, text="이 사진들 목록에서 보기",
                   command=lambda: self._show_in_main([pid for pid, _ in items], row["name"])).pack(side="right")

    def _view(self, ids, i):
        from .app import Viewer
        Viewer(self.app, ids, i)

    def _show_in_main(self, ids, name):
        self.app.show_photo_ids(set(ids), f"‘{name}’ 제안")

    def answer(self, row, shown_ids, no: set[int]):
        yes = [pid for pid in shown_ids if pid not in no]
        lib = self.app.lib
        if yes:
            lib.answer_labels([(pid, row["id"]) for pid in yes], "confirmed")
            self.app.add_tags(yes, [row["name"]])  # the name becomes an ordinary tag
        if no:
            lib.answer_labels([(pid, row["id"]) for pid in no], "rejected")
        self.app.refresh_object_suggestions(after=self.after_analysis)

    # ----------------------------------------------------------------- names
    def _build_names(self):
        f = self.names
        ttk.Label(f, style="Muted.TLabel", wraplength=900, justify="left", text=(
            "제안에 쓰는 이름이에요. 한식 이름을 더하면 그 음식도 찾아요. ‘설명’에 영어나 자세한 말(예: spicy soft tofu stew)을 "
            "쓰면 비슷한 음식과 덜 헷갈려요. 기본 이름은 지워도 숨겨지기만 해요.")).pack(anchor="w", pady=(0, 6))
        cols = ("kind", "hint", "confirmed", "suggested", "on")
        self.tree = ttk.Treeview(f, columns=cols, show="tree headings", selectmode="extended", height=18)
        self.tree.heading("#0", text="이름")
        for c, t, w in (("kind", "종류", 90), ("hint", "설명", 360), ("confirmed", "확정", 60),
                        ("suggested", "제안", 60), ("on", "사용", 60)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w" if c == "hint" else "center")
        self.tree.column("#0", width=200)
        b = ttk.Frame(f)
        b.pack(side="bottom", fill="x", pady=(6, 0))
        sb = ttk.Scrollbar(f, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        ttk.Button(b, text="이름 더하기…", style="Accent.TButton", command=self.add_name).pack(side="left")
        ttk.Button(b, text="설명 바꾸기…", command=self.edit_hint).pack(side="left", padx=6)
        ttk.Button(b, text="사용 / 쓰지 않기", command=self.toggle_enabled).pack(side="left")
        ttk.Button(b, text="지우기", command=self.delete_names).pack(side="left", padx=6)
        self.load_names()

    def load_names(self):
        t = self.tree
        t.delete(*t.get_children())
        self._rows = {}
        for r in self.app.lib.label_rows():
            iid = f"l:{r['id']}"
            self._rows[iid] = r
            t.insert("", "end", iid=iid, text=r["name"], values=(
                labels_mod.KINDS.get(r["kind"], r["kind"]), r["hint"], r["confirmed"] or "", r["suggested"] or "",
                "사용" if r["enabled"] else "안 씀"))

    def _selected(self):
        return [self._rows[i] for i in self.tree.selection() if i in self._rows]

    def add_name(self):
        from .app import ask_string
        name = ask_string(self.app, self, "label_name", TITLE,
                          "더할 이름 (예: 순두부찌개, 우리 집 강아지 장난감)")
        if not name or not clean_tag(name):
            return
        kind_name = ask_string(self.app, self, "label_kind", TITLE, "종류", initial="음식",
                               values=list(labels_mod.KINDS.values()))
        kind = next((k for k, v in labels_mod.KINDS.items() if v == kind_name), labels_mod.FOOD)
        hint = ask_string(self.app, self, "label_hint", TITLE,
                          "설명 (없어도 돼요. 영어로 쓰면 더 정확해요. 예: spicy soft tofu stew)") or ""
        self.app.lib.add_label(name, kind, hint)
        self.load_names()
        self.app.refresh_object_suggestions(after=self.after_analysis, embed_names=True)

    def edit_hint(self):
        from .app import ask_string
        rows = self._selected()
        if not rows:
            return
        hint = ask_string(self.app, self, "label_hint", TITLE, f"‘{rows[0]['name']}’ 설명", initial=rows[0]["hint"])
        if hint is None:
            return
        self.app.lib.update_label(rows[0]["id"], hint=hint)
        self.load_names()
        self.app.refresh_object_suggestions(after=self.after_analysis, embed_names=True)

    def toggle_enabled(self):
        for r in self._selected():
            self.app.lib.update_label(r["id"], enabled=not r["enabled"])
        self.load_names()
        self.app.refresh_object_suggestions(after=self.after_analysis, embed_names=True)

    def delete_names(self):
        rows = self._selected()
        if not rows or not messagebox.askyesno(
                TITLE, f"이름 {len(rows)}개를 목록에서 지울까요?\n이미 붙은 태그는 그대로예요.", parent=self):
            return
        for r in rows:
            self.app.lib.delete_label(r["id"])
        self.load_names()
        self.app.refresh_object_suggestions(after=self.after_analysis)
