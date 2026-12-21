"""Food, object and scene suggestions: compare each photo with the list of names, learn from the answers.

1. Every photo gets one image embedding (vis_embed), made on this PC or on the analysis server.
2. Every name gets a text embedding: the average of a few phrasings ("김치찌개", "김치찌개 사진", the hint).
3. SigLIP gives each (photo, name) pair a probability. Per photo the program suggests the most likely dish
   when it is likely enough, and up to three objects or scenes.
4. Learning: photos the user confirmed for a name ("맞아요") make that name's examples. A photo that looks
   very much like a confirmed example is suggested too, even when the name alone scored low. A photo that
   looks almost the same as one the user rejected ("아니에요") is not suggested for that name again.
Confirmed names become ordinary tags, so search, the sidebar and organizing all work with them.
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from . import labels as labels_mod
from . import remote, thumbs, vision_model

# SigLIP's own probabilities for a short name are small even when it is right (a photo of two cats gives
# "고양이" about 0.002 and every other built-in name below 0.0001), so the program compares the names with
# each other: the share of a name among all names (softmax of the logits) decides, and the model's own
# probability only has to clear a small floor so that a photo that matches nothing gets no suggestion.
FOOD_THRESHOLD = 0.50      # suggest the best dish when its share is at least this
OTHER_THRESHOLD = 0.30     # objects and scenes
FLOOR = 0.0005             # the model's own probability must be at least this
MAX_OTHER = 3
LEARN_SIMILAR = 0.86       # image-to-image cosine with a confirmed example that counts as "the same kind"
REJECT_SIMILAR = 0.93      # this close to a rejected example: don't suggest that name again
SEND_SIDE = 512            # photos sent to the analysis server for this are small; 256 px are used


def model_id(cfg: dict) -> str:
    return f"{cfg.get('name', vision_model.MODEL_NAME)}@{str(cfg.get('revision', ''))[:12]}"


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float16).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float16).astype(np.float32)


def small_jpeg(path: str, side: int = SEND_SIDE) -> Optional[bytes]:
    im = thumbs.load_preview(path, side)
    if im is None:
        return None
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)  # no metadata
    return buf.getvalue()


# ----------------------------------------------------------------------------- where embeddings are made
class Embedder:
    """Makes embeddings on the analysis server when it has the same model, otherwise on this PC."""

    def __init__(self, local_folder: Optional[str], server: Optional[remote.RemoteServer], expected: str):
        self.local_folder = local_folder
        self.server = server
        self.expected = expected
        self._local: Optional[vision_model.VisionModel] = None
        self.where = "local"
        self.counts = {"server": 0, "local": 0}
        self.server_ok = False
        self._retry_at = 0.0
        if server is not None:
            self._check_server()

    def _check_server(self) -> None:
        try:
            info = self.server.info()
            self.server_ok = info.get("vision_model") == self.expected
        except Exception:
            self.server_ok = False
        self._retry_at = time.time() + 60

    def local(self) -> vision_model.VisionModel:
        if self._local is None:
            if not self.local_folder:
                raise vision_model.ModelMissing("이 PC에 음식·사물 모델이 없어요")
            self._local = vision_model.get(self.local_folder)
        return self._local

    @property
    def available(self) -> bool:
        return bool(self.local_folder) or self.server_ok

    def images(self, paths: Sequence[str]) -> list[Optional[np.ndarray]]:
        if self.server is not None and not self.server_ok and time.time() > self._retry_at:
            self._check_server()
        if self.server_ok:
            try:
                out = []
                for p in paths:
                    data = small_jpeg(p)
                    out.append(None if data is None else
                               np.frombuffer(self.server.embed_image(data), dtype=np.float32).copy())
                self.counts["server"] += len(paths)
                self.where = "server"
                return out
            except (remote.Unauthorized, remote.BadCertificate):
                self.server, self.server_ok = None, False
            except Exception:
                self.server_ok = False
                self._retry_at = time.time() + 60
        self.where = "local"
        imgs = [thumbs.load_preview(p, SEND_SIDE) for p in paths]
        ok = [i for i, im in enumerate(imgs) if im is not None]
        out: list[Optional[np.ndarray]] = [None] * len(paths)
        if ok:
            emb = self.local().embed_images([imgs[i] for i in ok])
            for j, i in enumerate(ok):
                out[i] = emb[j]
        self.counts["local"] += len(paths)
        return out

    def texts(self, texts: Sequence[str]) -> np.ndarray:
        if self.server_ok:
            try:
                out = []
                for i in range(0, len(texts), 64):
                    out += [np.frombuffer(b, dtype=np.float32) for b in self.server.embed_texts(list(texts[i:i + 64]))]
                return np.stack(out)
            except Exception:
                self.server_ok = False
        return self.local().embed_texts(texts)


# ----------------------------------------------------------------------------- names
def update_label_embeddings(lib, embedder: Embedder, model: str) -> None:
    """Embed names that are new or whose wording changed (the hint)."""
    have = lib.label_embeddings(model)
    todo = []
    for row in lib.label_rows(enabled_only=True):
        prompts = labels_mod.prompts(row["name"], row["kind"], row["hint"])
        key = json.dumps(prompts, ensure_ascii=False)
        if have.get(row["id"], ("",))[0] != key:
            todo.append((row["id"], key, prompts))
    if not todo:
        return
    flat = [t for _, _, prompts in todo for t in prompts]
    emb = embedder.texts(flat)
    rows, k = [], 0
    for lid, key, prompts in todo:
        v = emb[k:k + len(prompts)].mean(axis=0)
        k += len(prompts)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        rows.append((lid, model, key, v.astype(np.float32).tobytes()))
    lib.save_label_embeddings(rows)


@dataclass
class Settings:
    food: float = FOOD_THRESHOLD
    other: float = OTHER_THRESHOLD
    learn: float = LEARN_SIMILAR
    reject: float = REJECT_SIMILAR


def suggest(photo_ids: Sequence[int], E: np.ndarray, label_ids: Sequence[int], kinds: Sequence[str],
            T: np.ndarray, cfg: dict, answers: dict[tuple[int, int], str],
            st: Optional[Settings] = None) -> list[tuple[int, int, float]]:
    """(photo_id, label_id, score) suggestions. E: photos x d image embeddings, T: names x d text embeddings."""
    st = st or Settings()
    if not len(photo_ids) or not len(label_ids):
        return []
    kinds_a = np.array(kinds)
    food = kinds_a == labels_mod.FOOD
    lab_index = {lid: j for j, lid in enumerate(label_ids)}
    pid_index = {pid: i for i, pid in enumerate(photo_ids)}

    # examples from the user's answers
    learned = np.zeros((len(photo_ids), len(label_ids)), dtype=np.float32)
    blocked = np.zeros((len(photo_ids), len(label_ids)), dtype=bool)
    by_label: dict[int, dict[str, list[int]]] = {}
    for (pid, lid), status in answers.items():
        if lid in lab_index and pid in pid_index:
            by_label.setdefault(lid, {}).setdefault(status, []).append(pid_index[pid])
    for lid, groups in by_label.items():
        j = lab_index[lid]
        if groups.get("confirmed"):
            sim = E @ E[groups["confirmed"]].T
            learned[:, j] = sim.max(axis=1)
        if groups.get("rejected"):
            sim = E @ E[groups["rejected"]].T
            blocked[:, j] = sim.max(axis=1) >= st.reject

    out = []
    for start in range(0, len(photo_ids), 2048):
        L = vision_model.logits(E[start:start + 2048], T, cfg)
        P = 1.0 / (1.0 + np.exp(-L))
        S = np.exp(L - L.max(axis=1, keepdims=True))
        S /= S.sum(axis=1, keepdims=True)
        for r in range(P.shape[0]):
            i = start + r
            pid = photo_ids[i]
            picks: dict[int, float] = {}
            p, share = P[r], S[r]
            if food.any():
                j = int(np.argmax(np.where(food, share, -1)))
                if share[j] >= st.food and p[j] >= FLOOR:
                    picks[j] = float(share[j])
            other = np.where(~food & (share >= st.other) & (p >= FLOOR))[0]
            for j in other[np.argsort(-share[other])][:MAX_OTHER]:
                picks[int(j)] = float(share[j])
            for j in np.where(learned[i] >= st.learn)[0]:
                picks[int(j)] = max(picks.get(int(j), 0.0), float(learned[i, j]))
            for j, score in picks.items():
                lid = label_ids[j]
                if blocked[i, j] or (pid, lid) in answers:
                    continue
                out.append((pid, lid, score))
    return out


def refresh_suggestions(lib, cfg: dict, model: str, st: Optional[Settings] = None) -> int:
    vis = lib.vis_rows(model)
    lab = lib.label_embeddings(model)
    rows = [r for r in lib.label_rows(enabled_only=True) if r["id"] in lab]
    if not vis or not rows:
        lib.replace_suggestions([])
        return 0
    photo_ids = [pid for pid, _ in vis]
    E = np.stack([from_blob(b) for _, b in vis])
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    T = np.stack([np.frombuffer(lab[r["id"]][1], dtype=np.float32) for r in rows])
    answers = {(p, l): s for p, l, _, s in lib.photo_label_rows() if s in ("confirmed", "rejected")}
    found = suggest(photo_ids, E, [r["id"] for r in rows], [r["kind"] for r in rows], T, cfg, answers, st)
    lib.replace_suggestions(found)
    return len(found)


def analyze(lib, embedder: Embedder, model: str, progress: Optional[Callable[[int, int, str], None]] = None,
            stop: Optional[Callable[[], bool]] = None, batch: int = 8) -> int:
    """Embed every photo that has no embedding yet. Saved batch by batch, so a stop loses nothing."""
    todo = lib.photos_without_vis(model)
    done = 0
    for k in range(0, len(todo), batch):
        if stop and stop():
            break
        chunk = todo[k:k + batch]
        embs = embedder.images([p for _, p in chunk])
        # a photo that can't be read gets an empty row, so it isn't tried again on every run
        lib.save_vis([(pid, model, b"" if e is None else to_blob(e)) for (pid, _), e in zip(chunk, embs)])
        done += len(chunk)
        if progress:
            progress(done, len(todo), embedder.where)
    return done
