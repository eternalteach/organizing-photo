"""Food and object recognition model (SigLIP so400m, multilingual) on ONNX Runtime.

The model compares a photo with names written in Korean (or any language): each name gets a probability
that the photo shows it. The files are made once from Google's released model by tools/export_siglip.py
(on GitHub Actions) and are downloaded the first time the user turns the feature on. Photos never leave
this PC or the user's own analysis server.

Files in the model folder (siglip.json lists them with SHA-256):
    vision.onnx      image encoder, float32, output L2-normalised
    text.onnx        text encoder, float16 weights (int8 was not close enough), output L2-normalised
    spiece.model     tokenizer (sentencepiece)
    siglip.json      settings: image size, mean, std, text length, pad id, logit scale and bias
"""
from __future__ import annotations

import json
import math
import os
import threading
from typing import Optional, Sequence

import numpy as np
from PIL import Image

MODEL_NAME = "siglip-so400m-i18n"
CONFIG = "siglip.json"
RESAMPLE = {0: Image.NEAREST, 2: Image.BILINEAR, 3: Image.BICUBIC, 1: Image.LANCZOS}


class ModelMissing(Exception):
    pass


def load_config(folder: str) -> dict:
    path = os.path.join(folder, CONFIG)
    if not os.path.exists(path):
        raise ModelMissing(folder)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class Tokenizer:
    """Turns names into the fixed-length token ids the text encoder expects, exactly as the original
    SigLIP tokenizer does (sentencepiece; the export checks the settings below against it)."""

    def __init__(self, folder: str, cfg: dict):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=os.path.join(folder, cfg.get("tokenizer_file", "spiece.model")))
        self.length = int(cfg["text_length"])
        self.pad_id = int(cfg["pad_id"])
        self.eos_id = int(cfg["eos_id"])
        self.lower = bool(cfg.get("lowercase", True))
        self.strip_punct = bool(cfg.get("strip_punctuation", True))
        self.unk_prefix = bool(cfg.get("unk_prefix", True))
        self.underline = bool(cfg.get("underline_prefix", False))

    def prepare(self, text: str) -> str:
        if self.lower:
            text = text.lower()
        if self.strip_punct:
            text = text.translate(_PUNCT)
        return " ".join(text.split())

    def ids(self, text: str) -> list[int]:
        text = self.prepare(text)
        if self.underline:
            text = "\u2581" + text
        if self.unk_prefix:  # what the original does so that no extra word-start piece appears
            pieces = self.sp.encode("<unk>" + text, out_type=str)
            n = len(self.sp.encode("<unk>", out_type=str))
            pieces = pieces[n:] if len(pieces) >= n else pieces
            ids = [self.sp.piece_to_id(p) for p in pieces]
        else:
            ids = list(self.sp.encode(text))
        ids = ids[:self.length - 1] + [self.eos_id]
        return ids + [self.pad_id] * (self.length - len(ids))

    def batch(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self.ids(t) for t in texts], dtype=np.int64)


_PUNCT = str.maketrans("", "", __import__("string").punctuation)


def preprocess(img: Image.Image, cfg: dict) -> np.ndarray:
    """RGB image -> float32 CHW, resized and normalised the way the original image processor does it."""
    size = int(cfg["image_size"])
    im = img.convert("RGB").resize((size, size), RESAMPLE.get(int(cfg.get("resample", 3)), Image.BICUBIC))
    a = np.asarray(im, dtype=np.float32) * float(cfg.get("rescale", 1 / 255))
    mean = np.array(cfg.get("mean", [0.5, 0.5, 0.5]), dtype=np.float32)
    std = np.array(cfg.get("std", [0.5, 0.5, 0.5]), dtype=np.float32)
    return ((a - mean) / std).transpose(2, 0, 1)


def logits(image_emb: np.ndarray, text_emb: np.ndarray, cfg: dict) -> np.ndarray:
    return image_emb @ text_emb.T * math.exp(float(cfg["logit_scale"])) + float(cfg["logit_bias"])


def probabilities(image_emb: np.ndarray, text_emb: np.ndarray, cfg: dict) -> np.ndarray:
    """SigLIP gives each (photo, name) pair its own probability: sigmoid(scale * cos + bias)."""
    return 1.0 / (1.0 + np.exp(-logits(image_emb, text_emb, cfg)))


class VisionModel:
    """Image and text encoders. Loading takes a while and a few GB of memory, so it is done once."""

    def __init__(self, folder: str, prefer_gpu: bool = True, text: bool = True):
        import onnxruntime as ort
        self.folder = folder
        self.cfg = load_config(folder)
        providers = ["CPUExecutionProvider"]
        avail = ort.get_available_providers()
        if prefer_gpu and "DmlExecutionProvider" in avail:
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if "DmlExecutionProvider" in providers:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        def session(name):
            path = os.path.join(folder, name)
            try:
                return ort.InferenceSession(path, opts, providers=providers)
            except Exception:
                if providers[0] == "CPUExecutionProvider":
                    raise
                return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

        self.vision = session(self.cfg.get("vision_file", "vision.onnx"))
        self.device = "DirectML" if self.vision.get_providers()[0] == "DmlExecutionProvider" else "CPU"
        self.text = session(self.cfg.get("text_file", "text.onnx")) if text else None
        self.tokenizer = Tokenizer(folder, self.cfg) if text else None
        self._lock = threading.Lock()  # DirectML runs one inference at a time

    @property
    def dim(self) -> int:
        return int(self.cfg["dim"])

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        x = np.stack([preprocess(im, self.cfg) for im in images]).astype(np.float32)
        with self._lock:
            out = self.vision.run(None, {self.vision.get_inputs()[0].name: x})[0]
        return _normalise(out)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if self.text is None:
            raise RuntimeError("text encoder not loaded")
        ids = self.tokenizer.batch(texts)
        with self._lock:
            out = self.text.run(None, {self.text.get_inputs()[0].name: ids})[0]
        return _normalise(out)


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


_MODEL: Optional[VisionModel] = None
_MODEL_LOCK = threading.Lock()


def get(folder: str) -> VisionModel:
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None or _MODEL.folder != folder:
            _MODEL = VisionModel(folder)
        return _MODEL
