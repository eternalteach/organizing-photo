"""Food and object suggestions with a stand-in model: scoring, learning from answers, storage, download."""
import hashlib
import io
import json
import os

import numpy as np
import pytest

from photo_organizer import labels as L
from photo_organizer import library, model_store, objects, vision_model
from photo_organizer.scanner import PhotoInfo

CFG = {"logit_scale": np.log(100.0), "logit_bias": -10.0}  # sigmoid(100 * cos - 10)
D = 16


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def axis(i, noise=0.0, seed=0):
    v = np.zeros(D, dtype=np.float32)
    v[i] = 1
    if noise:
        v += np.random.default_rng(seed).normal(0, noise, D).astype(np.float32)
    return unit(v)


def test_probabilities_and_food_pick():
    # names: 0 김치찌개(food), 1 된장찌개(food), 2 고양이(object), 3 바다(scene)
    T = np.stack([axis(0), axis(1), axis(2), axis(3)])
    E = np.stack([unit(axis(0) + 0.05 * axis(1)),        # kimchi stew
                  unit(axis(2) + axis(3)),                 # cat at the sea: both
                  axis(5)])                                # nothing
    found = objects.suggest([1, 2, 3], E, [10, 11, 12, 13], ["food", "food", "object", "scene"], T, CFG, {})
    pairs = {(p, l) for p, l, _ in found}
    assert (1, 10) in pairs and (1, 11) not in pairs      # only the best dish
    assert {(2, 12), (2, 13)} <= pairs
    assert not any(p == 3 for p, _ in pairs)


def test_learning_from_answers():
    T = np.stack([axis(0), axis(1)])
    # photo 1 was confirmed as 김치찌개 although the name scored low; photo 2 looks almost the same
    E = np.stack([unit(axis(7) + 0.2 * axis(0)), unit(axis(7) + 0.21 * axis(0)), axis(9)])
    answers = {(1, 10): "confirmed"}
    found = objects.suggest([1, 2, 3], E, [10, 11], ["food", "food"], T, CFG, answers)
    assert (2, 10) in {(p, l) for p, l, _ in found}       # learned from the confirmed example
    assert (1, 10) not in {(p, l) for p, l, _ in found}   # answered pairs are not suggested again
    # a photo nearly identical to a rejected one is not suggested for that name
    E2 = np.stack([axis(0), unit(axis(0) + 0.01 * axis(4))])
    found = objects.suggest([1, 2], E2, [10, 11], ["food", "food"], T, CFG, {(1, 10): "rejected"})
    assert not found


def test_prompts_and_builtin_names():
    assert L.prompts("김치찌개", L.FOOD, "kimchi stew")[-1] == "a photo of kimchi stew, a type of food"
    names = [n for items in L.BUILTIN.values() for n, _ in items]
    assert len(names) == len(set(names)) and len(names) > 150


class FakeEmbedder:
    where = "local"
    counts = {"server": 0, "local": 0}
    available = True

    def __init__(self, vecs):
        self.vecs = vecs  # path -> vector
        self.text_calls = 0

    def images(self, paths):
        return [self.vecs.get(p) for p in paths]

    def texts(self, texts):
        self.text_calls += 1
        out = []
        for t in texts:
            out.append(axis(0) if "김치" in t or "kimchi" in t else axis(abs(hash(t)) % (D - 4) + 4))
        return np.stack(out)


def test_library_flow(tmp_path):
    lib = library.Library(str(tmp_path / "lib.db"))
    rid = lib.add_root(str(tmp_path))
    ids = []
    for i in range(3):
        pid, _ = lib.upsert_photo(PhotoInfo(**{"path": str(tmp_path / f"{i}.jpg"), "folder": str(tmp_path),
                                   "filename": f"{i}.jpg", "size": 1, "mtime": 1.0,
                                   "taken_at": "2024-01-01 10:00:00", "taken_source": "exif", "width": 1,
                                   "height": 1, "camera": "", "lat": None, "lon": None,
                                   "fingerprint": str(i)}), rid)
        ids.append(pid)
    lib.ensure_labels({L.FOOD: [("김치찌개", "kimchi stew"), ("된장찌개", "soybean paste stew")]})
    emb = FakeEmbedder({str(tmp_path / "0.jpg"): axis(0), str(tmp_path / "1.jpg"): axis(2)})  # 2.jpg unreadable
    model = "fake@1"
    objects.update_label_embeddings(lib, emb, model)
    objects.update_label_embeddings(lib, emb, model)
    assert emb.text_calls == 1                      # names are embedded once
    assert objects.analyze(lib, emb, model) == 3
    assert lib.photos_without_vis(model) == []      # the unreadable photo is not tried again
    assert len(lib.vis_rows(model)) == 2
    n = objects.refresh_suggestions(lib, CFG, model)
    sug = lib.photo_label_rows("suggested")
    assert n == 1 and sug[0][0] == ids[0]
    kimchi = sug[0][1]
    lib.answer_labels([(ids[0], kimchi)], "confirmed")
    objects.refresh_suggestions(lib, CFG, model)
    assert lib.photo_label_rows("suggested") == []  # answered: not suggested again
    # changing the hint embeds that name again; hiding a built-in name keeps it hidden
    lib.update_label(kimchi, hint="spicy kimchi stew")
    objects.update_label_embeddings(lib, emb, model)
    assert emb.text_calls == 2
    lib.delete_label(kimchi)
    lib.ensure_labels({L.FOOD: [("김치찌개", "kimchi stew")]})
    assert [r for r in lib.label_rows() if r["name"] == "김치찌개"][0]["enabled"] is False
    with pytest.raises(ValueError):
        lib.answer_labels([(ids[0], kimchi)], "maybe")


def test_tokenizer_rules(tmp_path):
    spm = pytest.importorskip("sentencepiece")
    import sentencepiece as sp
    corpus = tmp_path / "c.txt"
    corpus.write_text("김치찌개 된장찌개 a photo of two cats\n" * 50, encoding="utf-8")
    sp.SentencePieceTrainer.train(input=str(corpus), model_prefix=str(tmp_path / "spiece"), vocab_size=20,
                                  user_defined_symbols=[], unk_piece="<unk>", eos_piece="</s>", pad_id=-1)
    cfg = {"text_length": 8, "pad_id": 1, "eos_id": 2, "lowercase": True, "strip_punctuation": True,
           "unk_prefix": True, "tokenizer_file": "spiece.model"}
    tok = vision_model.Tokenizer(str(tmp_path), cfg)
    assert tok.prepare("A Photo,  Of  Cats!") == "a photo of cats"
    ids = tok.ids("a photo of two cats " * 5)
    assert len(ids) == 8 and ids[-1] == 2                 # cut, ending with the end-of-text token
    short = tok.ids("")
    assert short == [2] + [1] * 7


def test_model_download_checks_hashes(tmp_path, monkeypatch):
    files = {"vision.onnx": b"v" * 3000, "spiece.model": b"s" * 10}
    manifest = {"name": "x", "files": {k: {"sha256": hashlib.sha256(v).hexdigest(), "size": len(v)}
                                       for k, v in files.items()}}
    raw = json.dumps(manifest).encode()
    served = dict(files, **{"siglip.json": raw})

    class Resp(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_get(url, timeout=60, start=0):
        name = url.rsplit("/", 1)[1]
        r = Resp(served[name][start:])
        r.status = 206 if start else 200
        return r

    monkeypatch.setattr(model_store, "_get", fake_get)
    monkeypatch.setattr(model_store, "folder", lambda: str(tmp_path / "m"))
    monkeypatch.setattr(model_store, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    os.makedirs(tmp_path / "m")
    (tmp_path / "m" / "vision.onnx.part").write_bytes(b"v" * 1000)  # an earlier, interrupted download
    assert model_store.download_size() == 2010
    model_store.download()
    assert model_store.installed(str(tmp_path / "m"))
    assert (tmp_path / "m" / "vision.onnx").read_bytes() == files["vision.onnx"]
    # a manifest that isn't the pinned one is refused
    monkeypatch.setattr(model_store, "MANIFEST_SHA256", "0" * 64)
    with pytest.raises(RuntimeError):
        model_store.download()
    assert not model_store.installed(str(tmp_path / "m"))
    # a damaged file is refused and removed
    monkeypatch.setattr(model_store, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    served["spiece.model"] = b"x" * 10
    os.remove(tmp_path / "m" / "spiece.model")
    with pytest.raises(RuntimeError):
        model_store.download()
    assert not (tmp_path / "m" / "spiece.model.part").exists()


def test_schema_upgrade_from_v4(tmp_path):
    import sqlite3
    db = str(tmp_path / "old.db")
    lib = library.Library(db)
    lib.close()
    con = sqlite3.connect(db)
    for t in ("vis_embed", "label_embed", "photo_labels", "labels"):
        con.execute(f"DROP TABLE {t}")
    con.execute("PRAGMA user_version=4")
    con.commit()
    con.close()
    lib = library.Library(db)
    assert lib.q("PRAGMA user_version")[0][0] == library.SCHEMA_VERSION
    lib.ensure_labels(L.BUILTIN)
    assert len(lib.label_rows()) > 150
