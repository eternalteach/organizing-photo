"""Analysis server and the switching between server and this PC."""
import json
import os
import socket
import ssl
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cryptography")

from photo_organizer import analyzers, faces, remote, scanner
from photo_organizer.library import Library
from face_server.server import FaceServer, ServerState

from test_core import DATA, make_jpeg, need_samples

EMB = (np.ones(128, np.float32) / np.float32(np.sqrt(128))).astype(np.float32).tobytes()


class FakeEngine:
    device = "Fake GPU"

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = 0

    def analyze_image(self, rgb):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return [(0.1, 0.2, 0.3, 0.4, 0.95, EMB)]


class FakeLocal:
    def __init__(self):
        self.calls = 0

    def analyze_file(self, path):
        self.calls += 1
        return [(0.5, 0.5, 0.1, 0.1, 0.9, EMB)]


def start_server(tmp_path, engine=None, port=0, state=None, **kw):
    state = state or ServerState(tmp_path / "srv", name="테스트 서버")
    srv = FaceServer(state, engine or FakeEngine(), host="127.0.0.1", port=port, discovery=False, **kw)
    srv.start()
    return srv


@pytest.fixture
def server(tmp_path):
    srv = start_server(tmp_path)
    yield srv
    srv.stop()


def paired(srv) -> remote.RemoteServer:
    code = srv.state.start_pairing()
    client = remote.RemoteServer(f"127.0.0.1:{srv.port}", "")
    client.pair(code, "거실 PC")
    return client


def jpeg_bytes(size=(320, 240)):
    import io
    buf = io.BytesIO()
    Image.new("RGB", size, (90, 120, 150)).save(buf, "JPEG")
    return buf.getvalue()


def raw(srv, head: bytes, body: bytes = b"") -> int:
    """Send a hand-made request and return the status code."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with socket.create_connection(("127.0.0.1", srv.port), timeout=5) as s:
        with ctx.wrap_socket(s) as t:
            t.sendall(head + body)
            data = t.recv(4096)
    return int(data.split(b" ", 2)[1])


# ------------------------------------------------------------- pairing and security
def test_pair_and_analyze(server):
    client = paired(server)
    assert client.fingerprint == server.state.fingerprint and client.token
    info = client.info()
    assert info["model"] == faces.MODEL_ID and info["device"] == "Fake GPU" and info["api"] == "v1"
    found = client.analyze_jpeg(jpeg_bytes())
    assert len(found) == 1 and found[0][5] == EMB
    # only a hash of the token is kept on the server
    saved = (server.state.dir / "server.json").read_text(encoding="utf-8")
    assert client.token not in saved and "거실 PC" in saved


def test_pair_code_used_once(server):
    code = server.state.start_pairing()
    remote.RemoteServer(f"127.0.0.1:{server.port}", "").pair(code, "a")
    with pytest.raises(remote.RemoteError):
        remote.RemoteServer(f"127.0.0.1:{server.port}", "").pair(code, "b")


def test_pair_wrong_code_five_times_kills_code(server):
    code = server.state.start_pairing()
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(5):
        with pytest.raises(remote.RemoteError):
            remote.RemoteServer(f"127.0.0.1:{server.port}", "").pair(wrong, "x")
    with pytest.raises(remote.RemoteError):
        remote.RemoteServer(f"127.0.0.1:{server.port}", "").pair(code, "x")
    assert server.state.pairing_left() == 0


def test_pair_code_expires(server):
    code = server.state.start_pairing()
    server.state.pair_until = time.time() - 1
    with pytest.raises(remote.RemoteError):
        remote.RemoteServer(f"127.0.0.1:{server.port}", "").pair(code, "x")


def test_proof_is_bound_to_certificate(server):
    """A machine in the middle has another certificate, so the proof it could forward doesn't match."""
    code = server.state.start_pairing()
    fake_fp = "ab" * 32
    body = json.dumps({"proof": remote.pairing_proof(code, fake_fp), "client": "mitm"}).encode()
    head = (f"POST /v1/pair HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode()
    assert raw(server, head, body) == 403
    assert server.state.clients() == []


def test_pinned_certificate(server):
    client = paired(server)
    other = remote.RemoteServer(client.address, "cd" * 32, client.token)
    with pytest.raises(remote.BadCertificate):
        other.info()


def test_bad_token_refused_and_rate_limited(server):
    bad = remote.RemoteServer(f"127.0.0.1:{server.port}", server.state.fingerprint, "nope")
    for _ in range(10):
        with pytest.raises(remote.Unauthorized):
            bad.info()
    with pytest.raises(remote.ServerBusy):  # 429 after 10 failures within a minute
        bad.info()


def test_size_limits_checked_before_decoding(server):
    client = paired(server)
    auth = f"Authorization: Bearer {client.token}\r\n"
    head = (f"POST /v1/analyze HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: image/jpeg\r\n"
            f"Content-Length: {remote.MAX_BODY + 1}\r\nConnection: close\r\n\r\n").encode()
    assert raw(server, head) == 413  # refused without reading the body
    with pytest.raises(remote.RemoteError, match="413"):
        client.analyze_jpeg(jpeg_bytes((3000, 200)))
    with pytest.raises(remote.RemoteError, match="400"):
        client._request("POST", "/v1/analyze", b"not a jpeg at all", "image/jpeg")
    png = __import__("io").BytesIO()
    Image.new("RGB", (10, 10)).save(png, "PNG")
    with pytest.raises(remote.RemoteError, match="400"):
        client._request("POST", "/v1/analyze", png.getvalue(), "image/jpeg")
    assert server.engine.calls == 0


def test_busy_when_all_slots_used(tmp_path):
    srv = start_server(tmp_path, FakeEngine(delay=0.6), max_inflight=1)
    try:
        client = paired(srv)
        results = []

        def go():
            try:
                client.analyze_jpeg(jpeg_bytes())
                results.append("ok")
            except remote.ServerBusy:
                results.append("busy")

        ts = [threading.Thread(target=go) for _ in range(2)]
        for t in ts:
            t.start()
            time.sleep(0.1)
        for t in ts:
            t.join()
        assert sorted(results) == ["busy", "ok"]
    finally:
        srv.stop()


def test_only_private_addresses_served(server):
    assert server.httpd.verify_request(None, ("8.8.8.8", 1234)) is False
    assert server.httpd.verify_request(None, ("2001:db8::1", 1234)) is False


def test_remove_client(server):
    client = paired(server)
    server.state.remove_client(server.state.clients()[0]["token_sha256"])
    with pytest.raises(remote.Unauthorized):
        client.info()


def test_discovery(tmp_path):
    state = ServerState(tmp_path / "srv")
    srv = FaceServer(state, FakeEngine(), host="127.0.0.1", port=0, discovery=True)
    srv.start()
    try:
        if srv._udp is None:
            pytest.skip("discovery port in use")
        found = remote.discover(timeout=1.0, extra_targets=("127.0.0.1",))
        mine = [f for f in found if f["fingerprint"] == state.fingerprint]
        assert mine and mine[0]["address"].endswith(f":{srv.port}") and mine[0]["device"] == "Fake GPU"
    finally:
        srv.stop()


def test_state_survives_restart(tmp_path):
    s1 = ServerState(tmp_path / "srv")
    code = s1.start_pairing()
    token = s1.pair(remote.pairing_proof(code, s1.fingerprint), "pc")
    s2 = ServerState(tmp_path / "srv")
    assert s2.fingerprint == s1.fingerprint and s2.token_ok(token) and not s2.token_ok("x")


# ------------------------------------------------------------- switching between server and this PC
@pytest.fixture
def photos(tmp_path):
    lib = Library(tmp_path / "db.sqlite")
    root = lib.add_root(str(tmp_path / "p"))
    for i in range(9):
        p = make_jpeg(tmp_path / "p" / f"{i}.jpg", color=(i * 20, 80, 40))
        lib.upsert_photo(scanner.scan_file(p), root)
    yield lib
    lib.close()


def run(lib, router, on_progress=None):
    wheres = []

    def prog(i, n, where):
        wheres.append(where)
        if on_progress:
            on_progress(i)

    n = analyzers.analyze_library(lib, router, prog, workers=1)
    return n, wheres


def faces_per_photo(lib):
    return [r[0] for r in lib.q("SELECT COUNT(f.id) FROM photos p LEFT JOIN faces f ON f.photo_id=p.id GROUP BY p.id")]


def test_no_server_registered_runs_here(photos):
    local = FakeLocal()
    n, wheres = run(photos, analyzers.Router(None, lambda: local))
    assert n == 9 and set(wheres) == {"local"} and local.calls == 9


def test_server_off_at_start_runs_here(photos, tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there
    local = FakeLocal()
    router = analyzers.Router(remote.RemoteServer(f"127.0.0.1:{port}", "ab" * 32, "t"), lambda: local,
                              sleep=lambda s: None)
    n, wheres = run(photos, router)
    assert n == 9 and set(wheres) == {"local"} and not router.disabled_reason
    assert faces_per_photo(photos) == [1] * 9


def test_server_lost_then_back(photos, tmp_path):
    state = ServerState(tmp_path / "srv")
    srv = start_server(tmp_path, state=state)
    client = paired(srv)
    port = srv.port
    local = FakeLocal()
    router = analyzers.Router(client, lambda: local, recheck=0.4, sleep=lambda s: None)
    box = {"srv": srv}

    def on_progress(i):
        if i == 3:  # the server PC goes away after 3 photos
            box["srv"].stop()
        if i == 6:  # ...and comes back; the next check (0.4 s later) finds it
            box["srv"] = start_server(tmp_path, state=state, port=port)
            time.sleep(0.5)

    n, wheres = run(photos, router, on_progress)
    box["srv"].stop()
    assert n == 9
    assert wheres[:3] == ["server"] * 3
    assert wheres[3:6] == ["local"] * 3
    assert wheres[6:] == ["server"] * 3
    assert faces_per_photo(photos) == [1] * 9  # nothing skipped, nothing twice
    models = {r[0] for r in photos.q("SELECT DISTINCT model FROM faces")}
    assert models == {faces.MODEL_ID}


def test_unregistered_program_stops_using_server(photos, tmp_path):
    srv = start_server(tmp_path)
    try:
        client = remote.RemoteServer(f"127.0.0.1:{srv.port}", srv.state.fingerprint, "wrong-token")
        local = FakeLocal()
        router = analyzers.Router(client, lambda: local, recheck=0.0, sleep=lambda s: None)
        n, wheres = run(photos, router)
        assert n == 9 and set(wheres) == {"local"}
        assert "다시 등록" in router.disabled_reason
        assert srv.engine.calls == 0
    finally:
        srv.stop()


def test_different_model_not_used(photos, tmp_path, monkeypatch):
    srv = start_server(tmp_path)
    try:
        client = paired(srv)
        real_info = srv.info
        monkeypatch.setattr(srv, "info", lambda: dict(real_info(), model="something-else"))
        local = FakeLocal()
        router = analyzers.Router(client, lambda: local, sleep=lambda s: None)
        n, wheres = run(photos, router)
        assert set(wheres) == {"local"} and "모델" in router.disabled_reason
    finally:
        srv.stop()


def test_sent_image_has_no_metadata(tmp_path):
    p = make_jpeg(tmp_path / "gps.jpg", date="2024:05:01 10:00:00", gps=(37.5, 127.0), size=(2400, 1600))
    data = remote.prepare_jpeg(str(p))
    im = Image.open(__import__("io").BytesIO(data))
    assert max(im.size) == remote.SEND_SIDE
    assert not im.getexif() and b"Exif" not in data[:200] and b"gps" not in data.lower()


# ------------------------------------------------------------- the real engine
def test_ort_engine_matches_opencv_on_blank():
    pytest.importorskip("onnxruntime")
    from face_server.engine import OrtFaceEngine
    eng = OrtFaceEngine("cpu")
    assert eng.analyze_image(np.full((480, 640, 3), 128, np.uint8)) == []


@need_samples
def test_ort_engine_matches_opencv(tmp_path):
    pytest.importorskip("onnxruntime")
    from face_server.engine import OrtFaceEngine
    from photo_organizer import thumbs
    cv, ort_ = faces.FaceEngine(), OrtFaceEngine("cpu")
    lena = np.asarray(thumbs.open_oriented(str(DATA / "lena.jpg"), 1280).convert("RGB"))
    messi = np.asarray(thumbs.open_oriented(str(DATA / "messi5.jpg"), 1280).convert("RGB"))
    collage = np.zeros((900, 1100, 3), np.uint8)
    collage[:512, :512] = lena
    collage[520:862, 540:1088] = messi
    for img in (lena, messi, collage, lena[:301, :417]):
        a, b = cv.analyze_image(img), ort_.analyze_image(img)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert max(abs(x[i] - y[i]) for i in range(5)) < 1e-4
            assert float(np.frombuffer(x[5], np.float32) @ np.frombuffer(y[5], np.float32)) > 0.999


@need_samples
def test_end_to_end_server_result_matches_this_pc(tmp_path):
    pytest.importorskip("onnxruntime")
    from face_server.engine import OrtFaceEngine
    srv = start_server(tmp_path, OrtFaceEngine("cpu"))
    try:
        client = paired(srv)
        here = faces.FaceEngine().analyze_file(str(DATA / "messi5.jpg"))
        there = client.analyze_jpeg(remote.prepare_jpeg(str(DATA / "messi5.jpg")))
        assert len(here) == len(there) == 1
        cos = float(np.frombuffer(here[0][5], np.float32) @ np.frombuffer(there[0][5], np.float32))
        assert cos > 0.95  # the server gets a re-compressed JPEG, so not bit-identical
    finally:
        srv.stop()


# ------------------------------------------------------------- discovery on Windows (bug: one PC couldn't find the server on another)
class FlakyUDP:
    """A real UDP socket whose receive first fails the way Windows does after an ICMP 'port unreachable'
    (WSAECONNRESET), then with an oversized packet (WSAEMSGSIZE), before working normally."""

    def __init__(self, real):
        self.real = real
        self.errors = [ConnectionResetError(10054, "connection reset"), OSError(10040, "message too long")]

    def recvfrom(self, n):
        if self.errors:
            raise self.errors.pop(0)
        return self.real.recvfrom(n)

    def __getattr__(self, name):
        return getattr(self.real, name)


def test_discovery_survives_icmp_reset_on_client(tmp_path, monkeypatch):
    state = ServerState(tmp_path / "srv")
    srv = FaceServer(state, FakeEngine(), host="127.0.0.1", port=0, discovery=True)
    srv.start()
    try:
        if srv._udp is None:
            pytest.skip("discovery port in use")
        real_open = remote.open_udp
        monkeypatch.setattr(remote, "open_udp", lambda *a, **k: FlakyUDP(real_open(*a, **k)))
        found = remote.discover(timeout=1.0)
        assert [f["fingerprint"] for f in found] == [state.fingerprint]
    finally:
        srv.stop()


def test_discovery_responder_survives_bad_packets(tmp_path, monkeypatch):
    real_open = remote.open_udp
    monkeypatch.setattr(remote, "open_udp", lambda *a, **k: FlakyUDP(real_open(*a, **k)))
    state = ServerState(tmp_path / "srv")
    srv = FaceServer(state, FakeEngine(), host="127.0.0.1", port=0, discovery=True)
    srv.start()
    try:
        if srv._udp is None:
            pytest.skip("discovery port in use")
        monkeypatch.setattr(remote, "open_udp", real_open)
        junk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        junk.sendto(b"x" * 4000, ("127.0.0.1", remote.DISCOVERY_PORT))  # someone else's big broadcast
        junk.close()
        time.sleep(0.3)
        found = remote.discover(timeout=1.0)
        assert [f["fingerprint"] for f in found] == [state.fingerprint]
    finally:
        srv.stop()


def test_udp_receive_after_sending_to_closed_port():
    """On Windows this used to raise WSAECONNRESET and end discovery; now it just keeps listening."""
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    closed = probe.getsockname()[1]
    probe.close()
    s = remote.open_udp(broadcast=True)
    s.settimeout(0.3)
    try:
        s.sendto(remote.DISCOVERY_MAGIC, ("127.0.0.1", closed))
        time.sleep(0.2)
        assert remote.udp_receive(s) is None
        other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        other.sendto(b"hello", ("127.0.0.1", s.getsockname()[1]))
        other.close()
        got = None
        for _ in range(5):
            got = remote.udp_receive(s)
            if got:
                break
        assert got and got[0] == b"hello"
    finally:
        s.close()
    with pytest.raises(OSError):
        remote.udp_receive(s)  # closed socket still ends the loop


def test_broadcast_targets_include_each_network(monkeypatch):
    monkeypatch.setattr(remote, "local_addresses", lambda: ["192.168.0.23", "10.0.5.7"])
    t = remote.broadcast_targets()
    assert t[0] == "255.255.255.255" and "192.168.0.255" in t and "10.0.5.255" in t and "127.0.0.1" in t


def test_same_server_listed_once(monkeypatch):
    """A server answers once per broadcast address it receives; list it once, by its network address."""
    import json as _json
    answers = [
        (_json.dumps({"name": "거실 PC", "port": 47120, "fingerprint": "ab" * 32}).encode(), ("127.0.0.1", 47121)),
        (_json.dumps({"name": "거실 PC", "port": 47120, "fingerprint": "ab" * 32}).encode(), ("192.168.0.104", 47121)),
        (_json.dumps({"name": "거실 PC", "port": 47120, "fingerprint": "ab" * 32}).encode(), ("127.0.0.1", 47121)),
    ]

    class Fake:
        def settimeout(self, t): pass
        def sendto(self, data, addr): pass
        def close(self): pass
        def fileno(self): return 3
        def recvfrom(self, n):
            if answers:
                return answers.pop(0)
            raise socket.timeout()

    monkeypatch.setattr(remote, "open_udp", lambda *a, **k: Fake())
    found = remote.discover(timeout=0.3)
    assert [f["address"] for f in found] == ["192.168.0.104:47120"]


# ------------------------------------------------------------- food and objects on the server
class FakeVision:
    cfg = {"logit_scale": 1.0, "logit_bias": 0.0}

    def embed_images(self, images):
        import numpy as np
        return np.ones((len(images), 8), dtype=np.float32) / np.sqrt(8)

    def embed_texts(self, texts):
        import numpy as np
        return np.stack([np.full(8, len(t), dtype=np.float32) for t in texts])


def test_food_and_object_embeddings(server, monkeypatch):
    client = paired(server)
    with pytest.raises(remote.RemoteError):  # no model downloaded on the server yet
        client.embed_image(jpeg_bytes())
    monkeypatch.setattr(server, "vision", lambda: FakeVision())
    import numpy as np
    emb = np.frombuffer(client.embed_image(jpeg_bytes()), dtype=np.float32)
    assert emb.shape == (8,) and abs(float(np.linalg.norm(emb)) - 1) < 1e-5
    texts = client.embed_texts(["김치찌개", "바다"])
    assert [np.frombuffer(t, dtype=np.float32)[0] for t in texts] == [4.0, 2.0]
    assert server.stats.vision == 1
    bad = remote.RemoteServer(client.address, client.fingerprint, "wrong-token")
    with pytest.raises(remote.Unauthorized):
        bad.embed_image(jpeg_bytes())


def test_objects_embedder_falls_back_to_this_pc(server, monkeypatch, tmp_path):
    """The server goes away in the middle: the rest is done on this PC, nothing is skipped."""
    import numpy as np
    from photo_organizer import objects
    client = paired(server)
    monkeypatch.setattr(server, "vision", lambda: FakeVision())
    monkeypatch.setattr(server, "vision_model_id", lambda: "fake@1")
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.jpg"
        p.write_bytes(jpeg_bytes())
        paths.append(str(p))
    emb = objects.Embedder(None, client, "fake@1")
    monkeypatch.setattr(emb, "_local", FakeVision())
    emb.local_folder = "unused"
    assert emb.server_ok
    out = emb.images(paths[:2])
    assert emb.where == "server" and all(o is not None for o in out)
    server.stop()
    out = emb.images(paths[2:])
    assert emb.where == "local" and all(o is not None for o in out)
    assert emb.counts == {"server": 2, "local": 2}


# ------------------------------------------------------------- graphics card fails on the first photo
def test_engine_moves_to_cpu_when_graphics_card_fails(monkeypatch):
    """Korean Windows: ONNX Runtime's DirectML error arrives as a UnicodeDecodeError hiding a cp949 message."""
    pytest.importorskip("onnxruntime")
    from face_server import engine as E
    from photo_organizer.vision_model import error_text

    hidden = UnicodeDecodeError("utf-8", "장치를 찾을 수 없습니다".encode("cp949"), 0, 1, "invalid start byte")
    assert error_text(hidden) == "장치를 찾을 수 없습니다"

    eng = E.OrtFaceEngine("cpu")

    class Broken:
        def __init__(self, real):
            self.real = real

        def get_providers(self):
            return ["DmlExecutionProvider", "CPUExecutionProvider"]

        def run(self, *a, **k):
            raise hidden

    monkeypatch.setattr(eng, "det", Broken(eng.det))
    monkeypatch.setattr(eng, "rec", Broken(eng.rec))
    assert eng.analyze_image(np.full((480, 640, 3), 128, np.uint8)) == []
    assert eng.det.get_providers()[0] == "CPUExecutionProvider"
    assert eng.gpu_error == "장치를 찾을 수 없습니다"
    assert eng.device.startswith("CPU")
