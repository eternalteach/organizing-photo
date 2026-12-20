"""Stage 2: find faces, compute embeddings, group unknown faces, suggest known people.

Everything runs locally with OpenCV's YuNet (detection) and SFace (recognition) models.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .thumbs import open_oriented

DET_MODEL = "face_detection_yunet_2023mar.onnx"
REC_MODEL = "face_recognition_sface_2021dec.onnx"
ANALYZE_SIDE = 1280
MIN_SCORE = 0.8
MIN_FACE_RATIO = 0.02  # face's longer side vs image's longer side
DEFAULT_GROUP_THRESHOLD = 0.42
DEFAULT_SUGGEST_THRESHOLD = 0.45


# Name of the model pair whose embeddings are stored in faces.model. Embeddings from different
# models can't be compared, so the analysis server must report the same name to be used.
MODEL_ID = "yunet-2023mar+sface-2021dec"


def finish_faces(found, bgr: np.ndarray, embed) -> list[tuple]:
    """Shared by this PC's engine and the analysis server: filter YuNet rows (x, y, w, h, 10 landmarks,
    score) and turn them into (x, y, w, h as 0..1 ratios, score, normalized float32 embedding bytes)."""
    out = []
    if found is None:
        return out
    H, W = bgr.shape[:2]
    longest = max(W, H)
    for f in found:
        x, y, w, h = [float(v) for v in f[:4]]
        score = float(f[14])
        if score < MIN_SCORE or max(w, h) < MIN_FACE_RATIO * longest or min(w, h) < 16:
            continue
        feat = np.asarray(embed(f), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feat)) or 1.0
        feat = feat / norm
        bx, by = max(0.0, x) / W, max(0.0, y) / H
        bw, bh = min(w, W - max(0.0, x)) / W, min(h, H - max(0.0, y)) / H
        out.append((bx, by, bw, bh, score, feat.astype(np.float32).tobytes()))
    return out


def models_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for cand in (base / "photo_organizer" / "models", Path(__file__).resolve().parent / "models"):
        if (cand / DET_MODEL).exists():
            return cand
    return Path(__file__).resolve().parent / "models"


def models_available() -> bool:
    d = models_dir()
    return (d / DET_MODEL).exists() and (d / REC_MODEL).exists()


class FaceEngine:
    def __init__(self, model_dir: Optional[Path] = None):
        import cv2

        self.cv2 = cv2
        d = Path(model_dir or models_dir())
        # load from memory buffers so non-ASCII install paths work on Windows
        det = np.fromfile(str(d / DET_MODEL), dtype=np.uint8)
        rec = np.fromfile(str(d / REC_MODEL), dtype=np.uint8)
        empty = np.zeros(0, dtype=np.uint8)
        self.detector = cv2.FaceDetectorYN.create("onnx", det, empty, (320, 320), MIN_SCORE, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create("onnx", rec, empty)

    def analyze_image(self, rgb: np.ndarray) -> list[tuple]:
        """rgb: HxWx3 uint8 upright image. Returns [(x, y, w, h, score, embedding_bytes)] with 0..1 boxes."""
        img = np.ascontiguousarray(rgb[:, :, ::-1])  # to BGR
        H, W = img.shape[:2]
        self.detector.setInputSize((W, H))
        _, found = self.detector.detect(img)
        return finish_faces(found, img, lambda f: self.recognizer.feature(self.recognizer.alignCrop(img, f)))

    def analyze_file(self, path: str) -> list[tuple]:
        im = open_oriented(path, ANALYZE_SIDE)
        return self.analyze_image(np.asarray(im.convert("RGB")))


def emb(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


@dataclass
class Group:
    face_ids: list[int] = field(default_factory=list)
    photo_ids: set = field(default_factory=set)
    centroid: Optional[np.ndarray] = None
    count: int = 0


def group_faces(rows, threshold: float = DEFAULT_GROUP_THRESHOLD) -> list[list[int]]:
    """Greedy centroid grouping of unnamed faces.

    rows: sequence with keys id, photo_id, score, embedding. Two faces from the same
    photo never share a group. Returns lists of face ids, biggest group first.
    """
    rows = sorted(rows, key=lambda r: -(r["score"] or 0))
    groups: list[Group] = []
    cents: Optional[np.ndarray] = None
    for r in rows:
        e = emb(r["embedding"])
        best, best_sim = None, threshold
        if groups:
            sims = cents @ e
            for gi in np.argsort(-sims):
                if sims[gi] < threshold:
                    break
                if r["photo_id"] in groups[gi].photo_ids:
                    continue
                best, best_sim = int(gi), float(sims[gi])
                break
        if best is None:
            g = Group(face_ids=[r["id"]], photo_ids={r["photo_id"]}, centroid=e.copy(), count=1)
            groups.append(g)
            cents = e[None, :].copy() if cents is None else np.vstack([cents, e[None, :]])
        else:
            g = groups[best]
            g.face_ids.append(r["id"])
            g.photo_ids.add(r["photo_id"])
            c = g.centroid * g.count + e
            g.count += 1
            c /= (np.linalg.norm(c) or 1.0)
            g.centroid = c
            cents[best] = c
    groups.sort(key=lambda g: -len(g.face_ids))
    return [g.face_ids for g in groups]


def suggest(unknown_rows, known_rows, rejects: set, threshold: float = DEFAULT_SUGGEST_THRESHOLD
            ) -> list[tuple[int, int, float]]:
    """Match unnamed faces to named people.

    known_rows: confirmed faces (id, person_id, embedding). For each unknown face the most
    similar confirmed face decides the person, skipping people the user said it isn't.
    Returns [(face_id, person_id, similarity)].
    """
    if not known_rows or not unknown_rows:
        return []
    K = np.stack([emb(r["embedding"]) for r in known_rows])
    kp = np.array([r["person_id"] for r in known_rows])
    people = sorted(set(kp.tolist()))
    out = []
    U = np.stack([emb(r["embedding"]) for r in unknown_rows])
    for start in range(0, len(unknown_rows), 2000):
        S = U[start:start + 2000] @ K.T
        for i, r in enumerate(unknown_rows[start:start + 2000]):
            best_p, best_s = None, threshold
            for p in people:
                if (r["id"], p) in rejects:
                    continue
                s = float(S[i][kp == p].max())
                if s >= best_s:
                    best_p, best_s = p, s
            if best_p is not None:
                out.append((r["id"], int(best_p), best_s))
    return out


def match_ignored(unknown_rows, ignored_rows, threshold: float = DEFAULT_SUGGEST_THRESHOLD
                  ) -> list[tuple[int, str, float]]:
    """Unnamed faces that look like a face the user hid by hand (someone they don't know, or not a face).
    Returns [(face_id, kind, similarity)] for those at least `threshold` alike."""
    if not unknown_rows or not ignored_rows:
        return []
    G = np.stack([emb(r["embedding"]) for r in ignored_rows])
    kinds = [r["ignored"] for r in ignored_rows]
    U = np.stack([emb(r["embedding"]) for r in unknown_rows])
    out = []
    for start in range(0, len(unknown_rows), 2000):
        S = U[start:start + 2000] @ G.T
        best = S.argmax(axis=1)
        for i, r in enumerate(unknown_rows[start:start + 2000]):
            s = float(S[i, best[i]])
            if s >= threshold:
                out.append((r["id"], kinds[best[i]], s))
    return out


def refresh_suggestions(lib, threshold: float = DEFAULT_SUGGEST_THRESHOLD) -> int:
    """Recompute 'suggested' faces from the confirmed ones, then hide faces that look like ones the user
    hid by hand (so the same stranger doesn't come back as a new candidate). Returns how many were suggested."""
    with lib.tx() as c:
        c.execute("UPDATE faces SET person_id=NULL, status='none' WHERE status='suggested'")
        c.execute("UPDATE faces SET status='none', ignored=NULL, ignored_auto=0 WHERE status='ignored' AND ignored_auto=1")
    known = lib.face_rows("f.status='confirmed' AND f.person_id IS NOT NULL")
    unknown = lib.face_rows("f.status='none'")
    pairs = suggest(unknown, known, lib.rejects(), threshold)
    with lib.tx() as c:
        c.executemany("UPDATE faces SET person_id=?, status='suggested' WHERE id=?",
                      [(p, f) for f, p, _ in pairs])
    suggested = {f for f, _, _ in pairs}
    rest = [r for r in unknown if r["id"] not in suggested]  # a known person always wins over "ignore"
    hidden = match_ignored(rest, lib.ignored_rows(auto=False), threshold)
    for kind in {k for _, k, _ in hidden}:
        lib.ignore_faces([f for f, k, _ in hidden if k == kind], kind, auto=True)
    return len(pairs)


def analyze_library(lib, engine: FaceEngine, progress: Optional[Callable[[int, int], None]] = None,
                    stop: Optional[Callable[[], bool]] = None) -> int:
    """Analyze every photo not analyzed yet. Saves after each photo so it can resume."""
    todo = lib.photos_needing_faces()
    done = 0
    for pid, path in todo:
        if stop and stop():
            break
        try:
            faces = engine.analyze_file(path) if os.path.exists(path) else []
        except Exception:
            faces = []
        lib.save_faces(pid, faces)
        done += 1
        if progress:
            progress(done, len(todo))
    return done
