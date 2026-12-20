"""YuNet + SFace on ONNX Runtime (DirectML on Windows GPUs, CPU otherwise).

Gives the same results as photo_organizer.faces.FaceEngine (OpenCV), so faces analysed here and on the
user's PC can be mixed. Decoding of YuNet's outputs follows OpenCV's FaceDetectorYN (2023mar model).
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from photo_organizer import faces

DYN_DET_MODEL = "face_detection_yunet_2023mar_dynamic.onnx"
STRIDES = (8, 16, 32)
NMS_THRESHOLD = 0.3
TOP_K = 5000


def server_models_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for cand in (base / "face_server" / "models", Path(__file__).resolve().parent / "models"):
        if (cand / DYN_DET_MODEL).exists():
            return cand
    return Path(__file__).resolve().parent / "models"


def pick_providers(mode: str = "auto") -> list[str]:
    import onnxruntime as ort

    have = ort.get_available_providers()
    order = {"cpu": [], "cuda": ["CUDAExecutionProvider"], "auto": ["DmlExecutionProvider", "CUDAExecutionProvider"]}
    return [p for p in order.get(mode, order["auto"]) if p in have] + ["CPUExecutionProvider"]


class OrtFaceEngine:
    def __init__(self, mode: str = "auto"):
        import cv2
        import onnxruntime as ort

        self.cv2 = cv2
        so = ort.SessionOptions()
        so.log_severity_level = 3
        # DirectML needs sequential execution without memory patterns (input sizes change between photos)
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = pick_providers(mode)
        det = (server_models_dir() / DYN_DET_MODEL).read_bytes()
        rec_path = faces.models_dir() / faces.REC_MODEL
        rec = rec_path.read_bytes()
        try:
            self.det = ort.InferenceSession(det, so, providers=providers)
            self.rec = ort.InferenceSession(rec, so, providers=providers)
        except Exception:  # GPU driver problem: keep serving on the CPU rather than not at all
            providers = ["CPUExecutionProvider"]
            self.det = ort.InferenceSession(det, so, providers=providers)
            self.rec = ort.InferenceSession(rec, so, providers=providers)
        used = self.det.get_providers()
        self.device = describe_device(used[0])
        # OpenCV's FaceRecognizerSF only for alignCrop (a cheap CPU warp), so the crops match exactly
        empty = np.zeros(0, dtype=np.uint8)
        self.aligner = cv2.FaceRecognizerSF.create("onnx", np.frombuffer(rec, dtype=np.uint8), empty)
        # one inference at a time per session (required by DirectML); decoding runs in parallel elsewhere
        self.lock = threading.Lock()

    # --------------------------------------------------------------- detection
    def detect(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        cv2 = self.cv2
        H, W = bgr.shape[:2]
        ph, pw = (H + 31) // 32 * 32, (W + 31) // 32 * 32
        pad = cv2.copyMakeBorder(bgr, 0, ph - H, 0, pw - W, cv2.BORDER_CONSTANT, value=0)
        blob = pad.astype(np.float32).transpose(2, 0, 1)[None]
        with self.lock:
            outs = self.det.run(None, {"input": blob})
        rows, boxes, scores = [], [], []
        for i, s in enumerate(STRIDES):
            cls, obj, bbox, kps = (o[0] for o in (outs[i], outs[i + 3], outs[i + 6], outs[i + 9]))
            cols, nrows = pw // s, ph // s
            r, c = np.divmod(np.arange(cols * nrows), cols)
            score = np.sqrt(np.clip(cls[:, 0], 0, 1) * np.clip(obj[:, 0], 0, 1))
            cx = (c + bbox[:, 0]) * s
            cy = (r + bbox[:, 1]) * s
            w = np.exp(bbox[:, 2]) * s
            h = np.exp(bbox[:, 3]) * s
            x1, y1 = cx - w / 2, cy - h / 2
            lm = np.empty((len(score), 10), np.float32)
            lm[:, 0::2] = (kps[:, 0::2] + c[:, None]) * s
            lm[:, 1::2] = (kps[:, 1::2] + r[:, None]) * s
            keep = score >= faces.MIN_SCORE  # NMSBoxes drops lower scores anyway; filter early for speed
            part = np.concatenate([np.stack([x1, y1, w, h], 1), lm, score[:, None]], 1)[keep]
            rows.append(part.astype(np.float32))
            boxes += [[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in part]
            scores += part[:, 14].tolist()
        if not boxes:
            return None
        allrows = np.concatenate(rows, 0)
        keep = cv2.dnn.NMSBoxes(boxes, scores, faces.MIN_SCORE, NMS_THRESHOLD, top_k=TOP_K)
        if len(keep) == 0:
            return None
        return allrows[np.asarray(keep).reshape(-1)]

    # --------------------------------------------------------------- recognition
    def feature(self, bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.aligner.alignCrop(bgr, face_row)  # 112x112 BGR
        blob = aligned[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None]  # RGB, like OpenCV (swapRB)
        with self.lock:
            return self.rec.run(None, {"data": np.ascontiguousarray(blob)})[0][0]

    def analyze_image(self, rgb: np.ndarray) -> list[tuple]:
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        return faces.finish_faces(self.detect(bgr), bgr, lambda f: self.feature(bgr, f))


def describe_device(provider: str) -> str:
    if provider == "DmlExecutionProvider":
        name = _gpu_name()
        return f"DirectML: {name}" if name else "DirectML (GPU)"
    if provider == "CUDAExecutionProvider":
        return "CUDA (NVIDIA GPU)"
    return "CPU"


def _gpu_name() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import subprocess

        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ', '"],
            capture_output=True, text=True, timeout=10, creationflags=0x08000000)
        return out.stdout.strip()[:120]
    except Exception:
        return ""
