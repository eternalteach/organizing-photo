"""Make the food and object model files from Google's SigLIP so400m multilingual model (Apache 2.0).

Runs on GitHub Actions (.github/workflows/model.yml); the result is uploaded to a GitHub release that the
program downloads from. It needs torch and transformers, which the program itself never uses.

    python tools/export_siglip.py OUT_FOLDER

Checks before it writes anything for upload:
  - the program's own tokenizer (photo_organizer/vision_model.py) gives exactly the original token ids
  - ONNX Runtime embeddings match PyTorch (image cosine >= 0.999, int8 text cosine >= 0.97)
  - the probabilities for a test photo rank the names the same way as the original
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import os
import sys
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from photo_organizer import vision_model  # noqa: E402

REPO = os.environ.get("SIGLIP_REPO", "google/siglip-so400m-patch16-256-i18n")
REVISION = os.environ.get("SIGLIP_REVISION", "main")
TEST_PHOTO = "http://images.cocodataset.org/val2017/000000039769.jpg"  # two cats on a sofa (COCO, CC BY)
TEST_TEXTS = [
    "김치찌개", "된장찌개", "부대찌개", "비빔밥", "떡볶이", "삼겹살", "불고기", "냉면", "짜장면", "치킨",
    "고양이", "강아지", "바다", "산", "눈 내리는 풍경", "꽃", "자동차", "케이크", "커피", "생일 파티",
    "a photo of two cats", "A Photo Of Kimchi Stew!", "라면 한 그릇과 김치", "",
    "아주 아주 긴 이름 " * 20,
]
PHOTO_LABELS = ["고양이 두 마리", "고양이", "강아지", "김치찌개", "바다", "자동차", "a photo of two cats"]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def features(out):
    """transformers may return a tensor or an output object, depending on the version."""
    if isinstance(out, torch.Tensor):
        return out
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        v = getattr(out, name, None)
        if v is not None:
            return v
    raise TypeError(type(out))


class Vision(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        return F.normalize(features(self.m.get_image_features(pixel_values=pixel_values)), dim=-1)


class Text(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids):
        return F.normalize(features(self.m.get_text_features(input_ids=input_ids)), dim=-1)


def export(module, example, path, input_name):
    kwargs = dict(input_names=[input_name], output_names=["embedding"], opset_version=18,
                  dynamic_axes={input_name: {0: "batch"}, "embedding": {0: "batch"}})
    try:
        torch.onnx.export(module, (example,), path, dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(module, (example,), path, **kwargs)
    except Exception as e:
        print("TorchScript export failed, trying the dynamo exporter:", e)
        torch.onnx.export(module, (example,), path, dynamo=True, external_data=True,
                          input_names=[input_name], output_names=["embedding"],
                          dynamic_shapes={"pixel_values" if input_name == "pixel_values" else "input_ids": {0: "batch"}})


def single_file(path: str) -> None:
    """Store a model that fits in one file (< 2 GB) without a separate .data file."""
    import onnx
    m = onnx.load(path, load_external_data=True)
    if m.ByteSize() < 2_000_000_000:
        tmp = path + ".tmp"
        onnx.save(m, tmp)
        for f in os.listdir(os.path.dirname(path)):
            full = os.path.join(os.path.dirname(path), f)
            if full != tmp and full != path and f.startswith(os.path.basename(path)):
                os.remove(full)
        os.replace(tmp, path)


def main(out: str) -> None:
    from huggingface_hub import model_info
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "_work")
    os.makedirs(work, exist_ok=True)
    rev = model_info(REPO, revision=REVISION).sha
    print("model", REPO, "revision", rev)
    processor = AutoProcessor.from_pretrained(REPO, revision=rev)
    model = AutoModel.from_pretrained(REPO, revision=rev, torch_dtype=torch.float32).eval()
    length = int(model.config.text_config.max_position_embeddings)
    ip = processor.image_processor
    size = ip.size.get("height") or ip.size.get("shortest_edge")
    cfg = {
        "name": vision_model.MODEL_NAME, "source": REPO, "revision": rev, "license": "Apache-2.0",
        "image_size": int(size), "resample": int(getattr(ip, "resample", 3)),
        "rescale": float(getattr(ip, "rescale_factor", 1 / 255)),
        "mean": [float(x) for x in ip.image_mean], "std": [float(x) for x in ip.image_std],
        "text_length": length, "logit_scale": float(model.logit_scale.item()),
        "logit_bias": float(model.logit_bias.item()), "vision_file": "vision.onnx", "text_file": "text.onnx",
        "tokenizer_file": "tokenizer.json",
    }

    # ---- tokenizer: find the settings under which our tokenizer gives the original ids
    tok = processor.tokenizer
    print("tokenizer class", type(tok).__name__, "fast", getattr(tok, "is_fast", False))
    fast = tok if getattr(tok, "is_fast", False) else AutoTokenizer.from_pretrained(REPO, revision=rev, use_fast=True)
    fast.backend_tokenizer.save(os.path.join(out, "tokenizer.json"))
    official = [processor(text=[t], padding="max_length", max_length=length, truncation=True,
                          return_tensors="np")["input_ids"][0].tolist() for t in TEST_TEXTS]
    cfg["pad_id"] = int(tok.pad_token_id if tok.pad_token_id is not None else official[0][-1])
    cfg["eos_id"] = None if tok.eos_token_id is None else int(tok.eos_token_id)
    chosen = None
    for lower, special, force in itertools.product((False, True), (True, False), (False, True)):
        trial = dict(cfg, lowercase=lower, add_special_tokens=special, force_eos=force)
        ours = vision_model.Tokenizer(out, trial)
        bad = [(t, o, ours.ids(t)) for t, o in zip(TEST_TEXTS, official) if ours.ids(t) != o]
        print(f"tokenizer lower={lower} special={special} force_eos={force}: {len(bad)} differ")
        if not bad:
            chosen = trial
            break
    if chosen is None:
        ours = vision_model.Tokenizer(out, dict(cfg, lowercase=False, add_special_tokens=True, force_eos=False))
        for t, o in list(zip(TEST_TEXTS, official))[:5]:
            print(repr(t[:30]), "\n official", o[:20], "\n ours    ", ours.ids(t)[:20])
        raise SystemExit("no tokenizer settings reproduce the original token ids")
    cfg = chosen

    # ---- export
    with torch.no_grad():
        export(Vision(model), torch.zeros(1, 3, cfg["image_size"], cfg["image_size"]),
               os.path.join(out, "vision.onnx"), "pixel_values")
        text_fp32 = os.path.join(work, "text_fp32.onnx")
        export(Text(model), torch.tensor([official[0]], dtype=torch.long), text_fp32, "input_ids")
    single_file(os.path.join(out, "vision.onnx"))
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(text_fp32, os.path.join(out, "text.onnx"), weight_type=QuantType.QInt8,
                     use_external_data_format=True)
    single_file(os.path.join(out, "text.onnx"))
    cfg["dim"] = int(model.config.text_config.projection_size
                     if getattr(model.config.text_config, "projection_size", None) else
                     model.config.vision_config.hidden_size)

    # ---- check against PyTorch with the program's own code
    with open(os.path.join(out, vision_model.CONFIG), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=1)
    from PIL import Image
    photo = Image.open(io.BytesIO(urllib.request.urlopen(TEST_PHOTO, timeout=60).read())).convert("RGB")
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (300, 420, 3), dtype=np.uint8))
    vm = vision_model.VisionModel(out, prefer_gpu=False)
    with torch.no_grad():
        px = processor(images=[photo, noise], return_tensors="pt")["pixel_values"]
        ours_px = torch.from_numpy(np.stack([vision_model.preprocess(im, cfg) for im in (photo, noise)]))
        print("pixel difference", float((px - ours_px).abs().max()))
        ref_img = Vision(model)(px).numpy()
        ref_txt = Text(model)(torch.tensor([official[i] for i in range(6)])).numpy()
        ids = torch.tensor(processor(text=PHOTO_LABELS, padding="max_length", max_length=length,
                                     truncation=True, return_tensors="np")["input_ids"])
        ref_lab = Text(model)(ids).numpy()
    img = vm.embed_images([photo, noise])
    txt = vm.embed_texts(TEST_TEXTS[:6])
    lab = vm.embed_texts(PHOTO_LABELS)
    cos_img = float(np.min(np.sum(img * ref_img, axis=1)))
    cos_txt = float(np.min(np.sum(np.concatenate([txt, lab]) * np.concatenate([ref_txt, ref_lab]), axis=1)))
    print(f"image cosine {cos_img:.5f}, text cosine {cos_txt:.5f}")
    p_ref = vision_model.probabilities(ref_img[:1], ref_lab, cfg)[0]
    p_ours = vision_model.probabilities(img[:1], lab, cfg)[0]
    for name, a, b in zip(PHOTO_LABELS, p_ref, p_ours):
        print(f"  {name:20s} original {a:.4f}  ours {b:.4f}")
    if cos_img < 0.999 or cos_txt < 0.97:
        raise SystemExit("ONNX results differ from PyTorch")
    if int(np.argmax(p_ref)) != int(np.argmax(p_ours)):
        raise SystemExit("the best name for the test photo differs")

    # ---- manifest
    files = {}
    for f in sorted(os.listdir(out)):
        full = os.path.join(out, f)
        if os.path.isfile(full) and f != vision_model.CONFIG:
            files[f] = {"sha256": sha256(full), "size": os.path.getsize(full)}
    cfg["files"] = files
    cfg["check"] = {"image_cosine": cos_img, "text_cosine": cos_txt}
    with open(os.path.join(out, vision_model.CONFIG), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=1)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(files, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
