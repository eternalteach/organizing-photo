"""HTTPS server for face analysis, meant for one home network.

Security (see docs/DESIGN.md 4.7):
- HTTPS only, with a self-signed certificate made on first start; clients pin its fingerprint.
- Registration: a 6-digit code valid for 5 minutes after "start pairing", dropped after 5 wrong tries.
  The client sends HMAC(code, certificate fingerprint), never the code itself.
- Every other request needs a token; only SHA-256 hashes of tokens are stored.
- Requests from outside private address ranges are refused.
- Size limits are checked before an image is decoded; timeouts and concurrency limits on connections.
- Photos are analysed in memory and dropped; nothing about them is stored or logged.
"""
from __future__ import annotations

import datetime as dt
import base64
import hashlib
import hmac
import io
import json
import os
import secrets
import socket
import ssl
import sys
import threading
import time
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from photo_organizer import __version__, faces, remote

PAIR_SECONDS = 300
PAIR_MAX_TRIES = 5
AUTH_FAILS_PER_MINUTE = 10
CONN_TIMEOUT = 30
MAX_CONNECTIONS = 32
DEFAULT_INFLIGHT = 8


def default_config_dir() -> Path:
    override = os.environ.get("ORGANIZING_PHOTO_SERVER_HOME")
    if override:
        return Path(override)
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "OrganizingPhotoFaceServer"
    return Path.home() / ".config" / "OrganizingPhotoFaceServer"


# ----------------------------------------------------------------- certificate and saved state
def make_certificate(cert_file: Path, key_file: Path, name: str) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"OrganizingPhoto Face Server {name}"[:64])])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
            .sign(key, hashes.SHA256()))
    _write_private(key_file, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def _write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    # on Windows the file inherits the user-only permissions of %APPDATA%


class ServerState:
    """Certificate, registered clients (token hashes) and the current pairing code."""

    def __init__(self, config_dir: Optional[Path] = None, name: str = ""):
        self.dir = Path(config_dir or default_config_dir())
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cert_file, self.key_file = self.dir / "server-cert.pem", self.dir / "server-key.pem"
        self.config_file = self.dir / "server.json"
        self.lock = threading.Lock()
        self.config = self._load()
        if name:
            self.config["name"] = name
        self.config.setdefault("name", socket.gethostname()[:40] or "분석 서버")
        self.config.setdefault("port", remote.DEFAULT_PORT)
        self.config.setdefault("clients", [])
        if not (self.cert_file.exists() and self.key_file.exists()):
            make_certificate(self.cert_file, self.key_file, self.config["name"])
        self.fingerprint = remote.fingerprint(ssl.PEM_cert_to_DER_cert(self.cert_file.read_text()))
        self._save()
        self.pair_code: Optional[str] = None
        self.pair_until = 0.0
        self.pair_tries = 0
        self.fails: dict[str, deque] = defaultdict(deque)

    def _load(self) -> dict:
        try:
            d = json.loads(self.config_file.read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        tmp = self.config_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.config_file)

    # ------------------------------------------------------------- pairing
    def start_pairing(self) -> str:
        with self.lock:
            self.pair_code = f"{secrets.randbelow(10 ** 6):06d}"
            self.pair_until = time.time() + PAIR_SECONDS
            self.pair_tries = 0
            return self.pair_code

    def stop_pairing(self) -> None:
        with self.lock:
            self.pair_code = None

    def pairing_left(self) -> int:
        with self.lock:
            if not self.pair_code:
                return 0
            left = int(self.pair_until - time.time())
            if left <= 0:
                self.pair_code = None
                return 0
            return left

    def pair(self, proof: str, client: str) -> Optional[str]:
        """Returns a new token when the proof matches the current code, else None."""
        with self.lock:
            if not self.pair_code or time.time() > self.pair_until:
                self.pair_code = None
                return None
            expected = remote.pairing_proof(self.pair_code, self.fingerprint)
            if not hmac.compare_digest(str(proof), expected):
                self.pair_tries += 1
                if self.pair_tries >= PAIR_MAX_TRIES:
                    self.pair_code = None  # too many wrong tries: this code is dead
                return None
            self.pair_code = None  # a code registers one program only
            token = secrets.token_urlsafe(32)
            self.config["clients"].append({
                "client": (client or "이름 없음")[:60],
                "token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                "added": time.strftime("%Y-%m-%d %H:%M"),
            })
            self._save()
            return token

    def clients(self) -> list[dict]:
        with self.lock:
            return [dict(c) for c in self.config["clients"]]

    def remove_client(self, token_sha256: str) -> None:
        with self.lock:
            self.config["clients"] = [c for c in self.config["clients"] if c["token_sha256"] != token_sha256]
            self._save()

    def token_ok(self, token: str) -> bool:
        h = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            return any(hmac.compare_digest(h, c["token_sha256"]) for c in self.config["clients"])

    # ------------------------------------------------------------- failed attempts per address
    def too_many_fails(self, ip: str) -> bool:
        with self.lock:
            q = self.fails[ip]
            while q and q[0] < time.time() - 60:
                q.popleft()
            return len(q) >= AUTH_FAILS_PER_MINUTE

    def note_fail(self, ip: str) -> None:
        with self.lock:
            self.fails[ip].append(time.time())


# ----------------------------------------------------------------- HTTP
class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.photos = 0
        self.faces = 0
        self.ms = 0.0
        self.vision = 0

    def add_vision(self):
        with self.lock:
            self.vision += 1

    def add(self, n_faces: int, ms: float):
        with self.lock:
            self.photos += 1
            self.faces += n_faces
            self.ms += ms


class Handler(BaseHTTPRequestHandler):
    server_version = "OrganizingPhotoFaceServer"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = CONN_TIMEOUT

    def log_message(self, fmt, *args):  # no request log: it would contain addresses and timings only
        pass

    @property
    def app(self) -> "FaceServer":
        return self.server.app  # type: ignore[attr-defined]

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _client_ip(self) -> str:
        return self.client_address[0]

    def _authorized(self) -> bool:
        ip = self._client_ip()
        if self.app.state.too_many_fails(ip):
            self._send(429, {"error": "too many failed attempts"})
            return False
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and self.app.state.token_ok(auth[7:].strip()):
            return True
        self.app.state.note_fail(ip)
        self._send(401, {"error": "unauthorized"})
        return False

    def _read_body(self, limit: int) -> Optional[bytes]:
        try:
            n = int(self.headers.get("Content-Length", "-1"))
        except ValueError:
            n = -1
        if n < 0:
            self._send(411, {"error": "length required"})
            return None
        if n > limit:
            self._send(413, {"error": "too large"})
            return None
        return self.rfile.read(n)

    def do_GET(self):
        if self.path != f"/{remote.API}/info":
            return self._send(404, {"error": "not found"})
        if not self._authorized():
            return
        self._send(200, self.app.info())

    def do_POST(self):
        if self.path == f"/{remote.API}/pair":
            return self._pair()
        if self.path == f"/{remote.API}/analyze":
            return self._analyze()
        if self.path == f"/{remote.API}/embed_image":
            return self._embed_image()
        if self.path == f"/{remote.API}/embed_text":
            return self._embed_text()
        self._send(404, {"error": "not found"})

    # ------------------------------------------------------------- food and objects (when the model is here)
    def _embed_image(self):
        if not self._authorized():
            return
        vm = self.app.vision()
        if vm is None:
            return self._send(503, {"error": "no food and object model on this server"})
        if not self.headers.get("Content-Type", "").startswith("image/jpeg"):
            return self._send(415, {"error": "image/jpeg only"})
        body = self._read_body(remote.MAX_BODY)
        if body is None:
            return
        from PIL import Image
        try:
            im = Image.open(io.BytesIO(body))
            if im.format != "JPEG" or max(im.size) > remote.MAX_SIDE:
                raise ValueError("bad image")
        except Exception:
            return self._send(400, {"error": "not a readable JPEG"})
        if not self.app.slots.acquire(blocking=False):
            return self._send(429, {"error": "busy"})
        try:
            emb = vm.embed_images([im.convert("RGB")])[0]
        except Exception:
            return self._send(500, {"error": "analysis failed"})
        finally:
            self.app.slots.release()
        self.app.stats.add_vision()
        self.app.notify()
        self._send(200, {"embedding": base64.b64encode(emb.astype("float32").tobytes()).decode()})

    def _embed_text(self):
        if not self._authorized():
            return
        vm = self.app.vision()
        if vm is None:
            return self._send(503, {"error": "no food and object model on this server"})
        body = self._read_body(64 * 1024)
        if body is None:
            return
        try:
            texts = [str(t)[:200] for t in json.loads(body.decode("utf-8"))["texts"]][:64]
        except (ValueError, KeyError, TypeError):
            return self._send(400, {"error": "bad request"})
        if not self.app.slots.acquire(blocking=False):
            return self._send(429, {"error": "busy"})
        try:
            emb = vm.embed_texts(texts) if texts else []
        except Exception:
            return self._send(500, {"error": "analysis failed"})
        finally:
            self.app.slots.release()
        self._send(200, {"embeddings": [base64.b64encode(e.astype("float32").tobytes()).decode() for e in emb]})

    def _pair(self):
        ip = self._client_ip()
        if self.app.state.too_many_fails(ip):
            return self._send(429, {"error": "too many failed attempts"})
        body = self._read_body(4096)
        if body is None:
            return
        try:
            d = json.loads(body.decode("utf-8"))
            proof, client = str(d["proof"]), str(d.get("client", ""))
        except (ValueError, KeyError, TypeError):
            return self._send(400, {"error": "bad request"})
        token = self.app.state.pair(proof, client)
        if not token:
            self.app.state.note_fail(ip)
            return self._send(403, {"error": "pairing refused"})
        self.app.notify()
        self._send(200, {"token": token})

    def _analyze(self):
        if not self._authorized():
            return
        if not self.headers.get("Content-Type", "").startswith("image/jpeg"):
            return self._send(415, {"error": "image/jpeg only"})
        body = self._read_body(remote.MAX_BODY)
        if body is None:
            return
        from PIL import Image

        try:
            im = Image.open(io.BytesIO(body))  # reads the header only
            if im.format != "JPEG":
                raise ValueError("not a JPEG")
            if max(im.size) > remote.MAX_SIDE:
                return self._send(413, {"error": f"image larger than {remote.MAX_SIDE}px"})
        except Exception:
            return self._send(400, {"error": "not a readable JPEG"})
        if not self.app.slots.acquire(blocking=False):
            return self._send(429, {"error": "busy"})
        try:
            t0 = time.perf_counter()
            import numpy as np

            rgb = np.asarray(im.convert("RGB"))
            found = self.app.engine.analyze_image(rgb)
            ms = (time.perf_counter() - t0) * 1000
        except Exception:
            return self._send(500, {"error": "analysis failed"})
        finally:
            self.app.slots.release()
            body = None
        self.app.stats.add(len(found), ms)
        self.app.notify()
        self._send(200, {"width": rgb.shape[1], "height": rgb.shape[0], "faces": remote.encode_faces(found),
                         "ms": round(ms, 1)})


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, app: "FaceServer", ctx: ssl.SSLContext, family=socket.AF_INET):
        self.address_family = family
        self.app = app
        self.ctx = ctx
        self.conns = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(addr, handler)

    def verify_request(self, request, client_address) -> bool:
        if not remote.is_private_address(client_address[0]):
            return False  # outside the home network: drop without answering
        return self.conns.acquire(blocking=False)

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(CONN_TIMEOUT)
            tls = self.ctx.wrap_socket(request, server_side=True)
        except (OSError, ssl.SSLError):
            self.shutdown_request(request)
            self.conns.release()
            return
        try:
            super().process_request_thread(tls, client_address)
        finally:
            self.conns.release()


class FaceServer:
    def __init__(self, state: ServerState, engine, host: str = "", port: Optional[int] = None,
                 max_inflight: int = DEFAULT_INFLIGHT, discovery: bool = True):
        self.state = state
        self.engine = engine
        self.max_inflight = max_inflight
        self.slots = threading.BoundedSemaphore(max_inflight)
        self.stats = Stats()
        self.listeners: list = []
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(state.cert_file, state.key_file)
        port = state.config["port"] if port is None else port
        self.httpd = _HTTPServer((host, port), Handler, self, ctx)
        self.port = self.httpd.server_address[1]
        self.discovery = discovery
        self._udp: Optional[socket.socket] = None
        self._threads: list[threading.Thread] = []
        self._vision = None
        self._vision_lock = threading.Lock()
        self.vision_error = ""

    def vision(self):
        """The food and object model, loaded on first use when it has been downloaded on this PC."""
        from photo_organizer import model_store, vision_model
        with self._vision_lock:
            if self._vision is None and model_store.installed():
                try:
                    self._vision = vision_model.VisionModel(model_store.folder())
                except Exception as e:
                    self.vision_error = str(e)
            return self._vision

    def vision_model_id(self) -> Optional[str]:
        from photo_organizer import model_store, objects, vision_model
        if not model_store.installed():
            return None
        try:
            return objects.model_id(vision_model.load_config(model_store.folder()))
        except Exception:
            return None

    def info(self) -> dict:
        return {"server": "OrganizingPhoto Face Server", "version": __version__, "api": remote.API,
                "name": self.state.config["name"], "model": faces.MODEL_ID,
                "device": getattr(self.engine, "device", "CPU"), "max_inflight": self.max_inflight,
                "vision_model": self.vision_model_id(), "vision_cfg": self.vision_scale()}

    def vision_scale(self) -> Optional[dict]:
        """The two numbers a client needs to turn embeddings into probabilities without the model."""
        from photo_organizer import model_store, vision_model
        if not model_store.installed():
            return None
        try:
            cfg = vision_model.load_config(model_store.folder())
            return {"logit_scale": cfg["logit_scale"], "logit_bias": cfg["logit_bias"]}
        except Exception:
            return None

    def notify(self) -> None:
        for fn in list(self.listeners):
            try:
                fn()
            except Exception:
                pass

    def start(self) -> None:
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        self._threads.append(t)
        if self.discovery:
            self._start_discovery()

    def _start_discovery(self) -> None:
        try:
            u = remote.open_udp(remote.DISCOVERY_PORT, reuse=True)
            u.settimeout(0.5)
        except OSError:
            return  # another server on this PC, or the port is taken: address can still be typed in
        self._udp = u
        reply = json.dumps({"name": self.state.config["name"], "port": self.port,
                            "fingerprint": self.state.fingerprint,
                            "device": getattr(self.engine, "device", "CPU")}).encode()
        t = threading.Thread(target=discovery_loop, args=(u, reply, lambda: self._udp is not None), daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._udp is not None:
            u, self._udp = self._udp, None
            u.close()


local_addresses = remote.local_addresses


def discovery_loop(u: socket.socket, reply: bytes, alive) -> None:
    """Answer discovery broadcasts until the socket is closed. A bad packet or an ICMP report from a
    client that already went away must not end it (that used to stop discovery for good)."""
    while alive():
        try:
            got = remote.udp_receive(u)
        except OSError:
            break  # socket closed: server stopping
        if got is None:
            continue
        data, addr = got
        if data == remote.DISCOVERY_MAGIC and remote.is_private_address(addr[0]):
            try:
                u.sendto(reply, addr)
            except OSError:
                pass
