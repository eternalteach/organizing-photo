"""Make the food and object model files from Google's SigLIP so400m multilingual model (Apache 2.0).

Runs on GitHub Actions (.github/workflows/model.yml); the result is uploaded to a GitHub release that the
program downloads from. It needs torch and transformers, which the program itself never uses.

    python tools/export_siglip.py OUT_FOLDER

Checks before it writes anything for upload:
  - the program's own tokenizer (photo_organizer/vision_model.py) gives exactly the original token ids
  - ONNX Runtime embeddings match PyTorch (image cosine >= 0.999, smaller text encoder cosine >= 0.99)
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


def make_text(src: str, dst: str, ids: np.ndarray, ref: np.ndarray) -> str:
    """The smallest text encoder whose embeddings stay close to the original (cosine >= 0.99)."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    def cosine(path):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: ids})[0]
        out = out / np.linalg.norm(out, axis=1, keepdims=True)
        return float(np.min(np.sum(out * ref, axis=1)))

    tries = [
        ("int8-per-channel-matmul", lambda: quantize_dynamic(
            src, dst, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"],
            use_external_data_format=True)),
        ("float16", lambda: _float16(src, dst)),
    ]
    for name, make in tries:
        for f in os.listdir(os.path.dirname(dst)):
            if f.startswith(os.path.basename(dst)):
                os.remove(os.path.join(os.path.dirname(dst), f))
        make()
        single_file(dst)
        c = cosine(dst)
        print(f"text encoder {name}: cosine {c:.5f}, {sum(os.path.getsize(os.path.join(os.path.dirname(dst), f)) for f in os.listdir(os.path.dirname(dst)) if f.startswith(os.path.basename(dst))) / 1e9:.2f} GB")
        if c >= 0.99:
            return name
    raise SystemExit("no small text encoder is close enough to the original")


def _float16(src: str, dst: str) -> None:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m = onnx.load(src, load_external_data=True)
    m16 = convert_float_to_float16(m, keep_io_types=True, disable_shape_infer=True)
    onnx.save(m16, dst, save_as_external_data=m16.ByteSize() > 1_900_000_000, location=os.path.basename(dst) + ".data")


def main(out: str) -> None:
    from huggingface_hub import model_info
    from transformers import AutoModel, AutoProcessor, AutoTokenizer

    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "_work")
    os.makedirs(work, exist_ok=True)
    rev = model_info(REPO, revision=REVISION).sha
    print("model", REPO, "revision", rev)
    processor = AutoProcessor.from_pretrained(REPO, revision=rev)
    model = AutoModel.from_pretrained(REPO, revision=rev, dtype=torch.float32).eval()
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
    }

    # ---- tokenizer: find the settings under which our tokenizer gives the original ids
    tok = processor.tokenizer
    print("tokenizer class", type(tok).__name__, "lower", getattr(tok, "do_lower_case", None))
    import shutil
    shutil.copyfile(tok.vocab_file, os.path.join(out, "spiece.model"))
    cfg["tokenizer_file"] = "spiece.model"
    official = [processor(text=[t], padding="max_length", max_length=length, truncation=True,
                          return_tensors="np")["input_ids"][0].tolist() for t in TEST_TEXTS]
    cfg["pad_id"] = int(tok.pad_token_id)
    cfg["eos_id"] = int(tok.eos_token_id)
    chosen = None
    for lower, punct, unk, under in itertools.product((True, False), (True, False), (True, False), (False, True)):
        trial = dict(cfg, lowercase=lower, strip_punctuation=punct, unk_prefix=unk, underline_prefix=under)
        ours = vision_model.Tokenizer(out, trial)
        bad = [t for t, o in zip(TEST_TEXTS, official) if ours.ids(t) != o]
        print(f"tokenizer lower={lower} punct={punct} unk_prefix={unk} underline={under}: {len(bad)} differ")
        if not bad:
            chosen = trial
            break
    if chosen is None:
        ours = vision_model.Tokenizer(out, dict(cfg))
        for t, o in list(zip(TEST_TEXTS, official))[:6]:
            print(repr(t[:30]), "\n official", o[:16], "\n ours    ", ours.ids(t)[:16])
        raise SystemExit("no tokenizer settings reproduce the original token ids")
    cfg = chosen

    # ---- export
    with torch.no_grad():
        export(Vision(model), torch.zeros(1, 3, cfg["image_size"], cfg["image_size"]),
               os.path.join(out, "vision.onnx"), "pixel_values")
        text_fp32 = os.path.join(work, "text_fp32.onnx")
        export(Text(model), torch.tensor([official[0]], dtype=torch.long), text_fp32, "input_ids")
    single_file(os.path.join(out, "vision.onnx"))
    with torch.no_grad():
        check_ids = [official[i] for i in range(len(TEST_TEXTS))]
        ref_check = Text(model)(torch.tensor(check_ids)).numpy()
    text_variant = make_text(text_fp32, os.path.join(out, "text.onnx"), np.array(check_ids, dtype=np.int64), ref_check)
    cfg["text_variant"] = text_variant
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
    # what the program's own names and thresholds give for the test photo (to set the default thresholds)
    from photo_organizer import labels as labels_mod
    names = [(n, k, h) for k, items in labels_mod.BUILTIN.items() for n, h in items]
    flat = [t for n, k, h in names for t in labels_mod.prompts(n, k, h)]
    emb = vm.embed_texts(flat)
    T, i = [], 0
    for n, k, h in names:
        m = len(labels_mod.prompts(n, k, h))
        v = emb[i:i + m].mean(axis=0)
        T.append(v / np.linalg.norm(v))
        i += m
    probs = vision_model.probabilities(img[:1], np.stack(T), cfg)[0]
    for j in np.argsort(-probs)[:12]:
        print(f"  test photo: {names[j][0]:12s} ({names[j][1]}) {probs[j]:.4f}")
    if cos_img < 0.999 or cos_txt < 0.99:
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
