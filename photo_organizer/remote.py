"""Talking to the face analysis server (face_server) on another PC in the home network.

Shared by the photo program (client) and the server: protocol constants, the pairing proof,
certificate fingerprints, the private-address check and image preparation.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import io
import ipaddress
import json
import socket
import ssl
import sys
import time
from typing import Optional

API = "v1"
DEFAULT_PORT = 47120
DISCOVERY_PORT = 47121
DISCOVERY_MAGIC = b"OPFS-DISCOVER-1"
MAX_BODY = 8 * 1024 * 1024
MAX_SIDE = 2048
SEND_SIDE = 1280  # same size this PC analyses at
INFO_TIMEOUT = 3.0
ANALYZE_TIMEOUT = 30.0


class RemoteError(Exception):
    """The server could not be used for this request (network, busy, error)."""


class ServerBusy(RemoteError):
    pass


class Unauthorized(RemoteError):
    """The token was refused: the program has to be registered again."""


class BadCertificate(RemoteError):
    """The server's certificate is not the one saved at registration (another machine?)."""


# ----------------------------------------------------------------- shared helpers
def fingerprint(der: bytes) -> str:
    return hashlib.sha256(der).hexdigest()


def short_fingerprint(fp: str) -> str:
    """First 8 hex digits, shown on both screens so the user can compare them."""
    return f"{fp[:4]}-{fp[4:8]}".upper()


def pairing_proof(code: str, fp: str) -> str:
    """Proves knowledge of the pairing code without sending it, bound to the server's certificate:
    a machine in the middle presents a different certificate, so its proof would not match."""
    return hmac.new(code.strip().encode(), fp.encode(), hashlib.sha256).hexdigest()


def is_private_address(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        return ip in ipaddress.ip_network("10.0.0.0/8") or ip in ipaddress.ip_network("172.16.0.0/12") \
            or ip in ipaddress.ip_network("192.168.0.0/16")
    return ip in ipaddress.ip_network("fc00::/7")  # unique local addresses (fd00::/8 in practice)


def prepare_jpeg(path: str) -> bytes:
    """The photo as sent to the server: upright, at most SEND_SIDE px, JPEG quality 90, and no metadata
    at all (no EXIF, GPS, file name)."""
    from .thumbs import open_oriented

    im = open_oriented(path, SEND_SIDE).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def decode_faces(payload: dict) -> list[tuple]:
    out = []
    for f in payload.get("faces", []):
        x, y, w, h = (float(v) for v in f["box"])
        emb = base64.b64decode(f["embedding"])
        if len(emb) != 128 * 4:
            raise RemoteError("embedding has the wrong size")
        out.append((x, y, w, h, float(f["score"]), emb))
    return out


def encode_faces(found: list[tuple]) -> list[dict]:
    return [{"box": [x, y, w, h], "score": score, "embedding": base64.b64encode(emb).decode()}
            for x, y, w, h, score, emb in found]


def split_address(address: str) -> tuple[str, int]:
    address = address.strip()
    if address.startswith("["):  # [ipv6]:port
        host, _, port = address[1:].partition("]")
        port = port.lstrip(":")
    elif address.count(":") == 1:
        host, port = address.split(":")
    else:
        host, port = address, ""
    return host, int(port) if port else DEFAULT_PORT


# ----------------------------------------------------------------- client
def _tls_context() -> ssl.SSLContext:
    # The certificate is self-signed, so it can't be checked against a CA; instead its SHA-256
    # fingerprint is compared with the one saved at registration before anything is sent.
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


class RemoteServer:
    def __init__(self, address: str, fingerprint_hex: str, token: str = ""):
        self.address = address
        self.host, self.port = split_address(address)
        self.fingerprint = fingerprint_hex
        self.token = token

    def _connect(self, timeout: float) -> http.client.HTTPSConnection:
        conn = http.client.HTTPSConnection(self.host, self.port, context=_tls_context(), timeout=timeout)
        try:
            conn.connect()
            fp = fingerprint(conn.sock.getpeercert(binary_form=True))
        except (OSError, ssl.SSLError) as e:
            conn.close()
            raise RemoteError(f"연결할 수 없습니다: {e}") from e
        if self.fingerprint and not hmac.compare_digest(fp, self.fingerprint):
            conn.close()
            raise BadCertificate("서버 인증서가 등록할 때와 다릅니다")
        self._last_fp = fp
        return conn

    def _request(self, method: str, path: str, body: Optional[bytes] = None, ctype: str = "",
                 timeout: float = ANALYZE_TIMEOUT, auth: bool = True) -> dict:
        conn = self._connect(timeout)
        try:
            headers = {"User-Agent": "OrganizingPhoto"}
            if auth:
                headers["Authorization"] = f"Bearer {self.token}"
            if ctype:
                headers["Content-Type"] = ctype
            conn.request(method, path, body=body, headers=headers)
            r = conn.getresponse()
            data = r.read(MAX_BODY)
        except (OSError, http.client.HTTPException) as e:
            raise RemoteError(f"통신이 끊겼습니다: {e}") from e
        finally:
            conn.close()
        if r.status == 401:
            raise Unauthorized("서버가 이 프로그램을 알아보지 못했습니다(다시 등록 필요)")
        if r.status in (429, 503):
            raise ServerBusy(f"서버가 바쁩니다 ({r.status})")
        if r.status != 200:
            raise RemoteError(f"서버 오류 {r.status}")
        try:
            return json.loads(data.decode("utf-8"))
        except ValueError as e:
            raise RemoteError("서버 응답을 읽을 수 없습니다") from e

    def info(self, timeout: float = INFO_TIMEOUT) -> dict:
        return self._request("GET", f"/{API}/info", timeout=timeout)

    def embed_image(self, jpeg: bytes, timeout: float = ANALYZE_TIMEOUT) -> bytes:
        """Food and object embedding of one photo (float32 bytes), when the server has that model."""
        out = self._request("POST", f"/{API}/embed_image", jpeg, "image/jpeg", timeout)
        return base64.b64decode(out["embedding"])

    def embed_texts(self, texts: list[str], timeout: float = ANALYZE_TIMEOUT) -> list[bytes]:
        body = json.dumps({"texts": texts[:64]}, ensure_ascii=False).encode("utf-8")
        out = self._request("POST", f"/{API}/embed_text", body, "application/json", timeout)
        return [base64.b64decode(e) for e in out["embeddings"]]

    def analyze_jpeg(self, jpeg: bytes, timeout: float = ANALYZE_TIMEOUT) -> list[tuple]:
        return decode_faces(self._request("POST", f"/{API}/analyze", jpeg, "image/jpeg", timeout))

    # ------------------------------------------------------------- registration
    def server_fingerprint(self, timeout: float = INFO_TIMEOUT) -> str:
        """The certificate fingerprint of whatever answers at this address (before registering)."""
        saved, self.fingerprint = self.fingerprint, ""
        try:
            conn = self._connect(timeout)
            conn.close()
            return self._last_fp
        finally:
            self.fingerprint = saved

    def pair(self, code: str, client_name: str, expected_fp: str = "") -> None:
        """Register with the code shown on the server. Saves the token and pins the certificate."""
        fp = self.server_fingerprint()
        if expected_fp and fp != expected_fp:
            raise BadCertificate("찾은 서버와 연결된 서버의 인증서가 다릅니다")
        self.fingerprint = fp
        body = json.dumps({"proof": pairing_proof(code, fp), "client": client_name[:60]}).encode()
        res = self._request("POST", f"/{API}/pair", body, "application/json", INFO_TIMEOUT * 3, auth=False)
        token = res.get("token", "")
        if not token:
            raise RemoteError("등록하지 못했습니다")
        self.token = token


def open_udp(port: int = 0, broadcast: bool = False, reuse: bool = False) -> socket.socket:
    """A UDP socket that keeps working on Windows after an ICMP "port unreachable".

    Windows reports such an ICMP message (for example from sending to a PC where no server listens) as
    WSAECONNRESET on the *next* receive of the same socket, which used to end discovery before the real
    server's answer was read. SIO_UDP_CONNRESET turns that report off.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if sys.platform == "win32":
            _disable_udp_connreset(s)
        if broadcast:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        if reuse:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("", port))
    except OSError:
        s.close()
        raise
    return s


def _disable_udp_connreset(s: socket.socket) -> bool:  # pragma: no cover - Windows only
    """WSAIoctl(SIO_UDP_CONNRESET, FALSE). Python's socket.ioctl doesn't accept this code, so ctypes.
    If it fails, udp_receive still skips the error; this only avoids losing a receive call to it."""
    try:
        import ctypes
        from ctypes import wintypes

        ws2 = ctypes.WinDLL("ws2_32")
        fn = ws2.WSAIoctl
        fn.argtypes = [ctypes.c_size_t, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        flag, ret = wintypes.BOOL(False), wintypes.DWORD(0)
        return fn(s.fileno(), 0x9800000C, ctypes.byref(flag), ctypes.sizeof(flag), None, 0,
                  ctypes.byref(ret), None, None) == 0
    except Exception:
        return False


def udp_receive(s: socket.socket, size: int = 2048) -> Optional[tuple[bytes, tuple]]:
    """One datagram, or None for "nothing this time" (timeout, an ICMP report, an oversized packet).
    Raises OSError only when the socket itself is closed."""
    try:
        return s.recvfrom(size)
    except socket.timeout:
        return None
    except OSError:
        if s.fileno() == -1:
            raise
        return None  # e.g. WSAECONNRESET (10054) or WSAEMSGSIZE (10040) on Windows: keep listening


def broadcast_targets() -> list[str]:
    # the general broadcast, each network's own broadcast (Windows with several network adapters sends
    # the general one on only one of them), and this PC itself (a server on the same PC)
    nets = [a.rsplit(".", 1)[0] + ".255" for a in local_addresses()]
    return list(dict.fromkeys(["255.255.255.255", *nets, "127.0.0.1"]))


def discover(timeout: float = 1.5, extra_targets: tuple[str, ...] = ()) -> list[dict]:
    """Ask the home network who runs a face server. Returns [{name, address, fingerprint, device}]."""
    found: dict[str, dict] = {}
    s = open_udp(broadcast=True)
    try:
        s.settimeout(0.2)
        targets = broadcast_targets() + list(extra_targets)
        for target in targets:
            try:
                s.sendto(DISCOVERY_MAGIC, (target, DISCOVERY_PORT))
            except OSError:
                pass
        end = time.monotonic() + timeout
        resent = False
        while time.monotonic() < end:
            if not resent and time.monotonic() > end - timeout / 2:
                resent = True  # one more round halfway, in case a packet was lost (Wi-Fi power saving)
                for target in targets:
                    try:
                        s.sendto(DISCOVERY_MAGIC, (target, DISCOVERY_PORT))
                    except OSError:
                        pass
            try:
                got = udp_receive(s)
            except OSError:
                break
            if got is None:
                continue
            data, (ip, _port) = got
            if not is_private_address(ip):
                continue
            try:
                d = json.loads(data.decode("utf-8"))
                port = int(d["port"])
                fp = str(d["fingerprint"])
            except (ValueError, KeyError, TypeError):
                continue
            addr = f"{ip}:{port}"
            prev = found.get(fp)
            if prev and not prev["address"].startswith("127."):
                continue  # the same server answered on several addresses: keep its network address
            found[fp] = {"name": str(d.get("name", ""))[:60], "address": addr, "fingerprint": fp,
                         "device": str(d.get("device", ""))[:120]}
    finally:
        s.close()
    return list(found.values())


def local_addresses() -> list[str]:
    """This PC's private IPv4 addresses."""
    out = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            out.add(info[4][0])
    except OSError:
        pass
    try:  # the address used to reach the network (connect on UDP sends no packet)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.168.0.1", 9))
        out.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    return sorted(a for a in out if is_private_address(a) and not a.startswith("127."))


# ----------------------------------------------------------------- token storage
def protect(secret: str) -> str:
    """Encrypt with the Windows user account (DPAPI). Elsewhere (tests) it is only encoded."""
    data = secret.encode()
    if sys.platform == "win32":
        return "dpapi:" + base64.b64encode(_dpapi(data, protect=True)).decode()
    return "plain:" + base64.b64encode(data).decode()


def unprotect(stored: str) -> str:
    kind, _, b64 = (stored or "").partition(":")
    raw = base64.b64decode(b64) if b64 else b""
    if kind == "dpapi":
        return _dpapi(raw, protect=False).decode()
    if kind == "plain":
        return raw.decode()
    return ""


def _dpapi(data: bytes, protect: bool) -> bytes:  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data, len(data))
    src = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    dst = BLOB()
    crypt32 = ctypes.windll.crypt32
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = fn(ctypes.byref(src), None, None, None, None, 0x01, ctypes.byref(dst))  # UI_FORBIDDEN
    if not ok:
        raise OSError("DPAPI failed")
    try:
        return ctypes.string_at(dst.pbData, dst.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(dst.pbData)
