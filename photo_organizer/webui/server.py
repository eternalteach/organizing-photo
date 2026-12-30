"""Serves the new screen, its API and the thumbnails on 127.0.0.1 only.

Every address carries a random token made at start-up, so other programs and web pages on the PC
can't read photos or change anything through it. The Host header must be this server's own address
(no DNS rebinding), and API calls must be POST with a JSON body.
"""
from __future__ import annotations

import json
import mimetypes
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

STATIC = Path(__file__).with_name("static")
MAX_BODY = 4 * 1024 * 1024
CSP = ("default-src 'self' 'unsafe-inline' 'unsafe-eval'; img-src 'self' data: blob:; connect-src 'self'; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")


def _api_table(b):
    """name -> function(body). Only these can be called."""
    return {
        "init": lambda a: b.init(),
        "photos": lambda a: b.photos(a.get("chips") or [], a.get("sort", "taken_desc")),
        "info": lambda a: b.info(a["id"]),
        "info_many": lambda a: b.info_many(a.get("ids") or []),
        "hints": lambda a: b.hints(a.get("text", "")),
        "tag_names": lambda a: b.tag_names(a.get("text", "")),
        "recent_tags": lambda a: b.recent_tags(),
        "add_tags": lambda a: b.add_tags(a.get("ids") or [], a.get("names") or []),
        "remove_tags": lambda a: b.remove_tags(a.get("ids") or [], a.get("names") or []),
        "answer_suggestion": lambda a: b.answer_suggestion(a["id"], a["label_id"], a.get("yes", False)),
        "delete": lambda a: b.delete(a.get("ids") or [], bool(a.get("no_more_asking"))),
        "add_folder": lambda a: b.add_folder(),
        "rescan": lambda a: b.rescan(),
        "stop": lambda a: b.stop(),
        "status": lambda a: b.status(),
        "reveal": lambda a: b.reveal(a["id"]),
        "open_classic": lambda a: b.open_classic(a.get("where", "")),
    }


class UIServer:
    def __init__(self, backend, port: int = 0):
        self.backend = backend
        self.token = secrets.token_urlsafe(24)
        self.api = _api_table(backend)
        handler = self._handler_class()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/{self.token}/"

    def start(self):
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _handler_class(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # quiet
                pass

            def _host_ok(self) -> bool:
                return self.headers.get("Host", "") in (f"127.0.0.1:{server.port}", f"localhost:{server.port}")

            def _parts(self) -> Optional[list[str]]:
                path = unquote(urlparse(self.path).path)
                parts = [p for p in path.split("/") if p]
                if not parts or not secrets.compare_digest(parts[0], server.token):
                    return None
                return parts[1:]

            def _send(self, code: int, body: bytes, ctype: str, extra: Optional[dict] = None):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _deny(self, code=404):
                self._send(code, b"", "text/plain")

            def do_GET(self):
                if not self._host_ok():
                    return self._deny(403)
                parts = self._parts()
                if parts is None:
                    return self._deny(404)
                try:
                    if not parts or parts == ["index.html"]:
                        return self._static("index.html")
                    if parts[0] == "static" and len(parts) == 2:
                        return self._static(parts[1])
                    if parts[0] == "t" and len(parts) == 2 and parts[1].isdigit():
                        f = server.backend.thumb_file(int(parts[1]))
                        if not f:
                            return self._deny(404)
                        etag = '"' + os.path.basename(f) + '"'
                        if self.headers.get("If-None-Match") == etag:
                            return self._send(304, b"", "image/jpeg", {"ETag": etag})
                        return self._send(200, Path(f).read_bytes(), "image/jpeg",
                                          {"Cache-Control": "private, max-age=600", "ETag": etag})
                    if parts[0] == "p" and len(parts) == 2 and parts[1].isdigit():
                        data = server.backend.preview_bytes(int(parts[1]))
                        if not data:
                            return self._deny(404)
                        return self._send(200, data, "image/jpeg", {"Cache-Control": "private, max-age=60"})
                except (BrokenPipeError, ConnectionResetError):
                    return
                return self._deny(404)

            def _static(self, name: str):
                if "/" in name or "\\" in name or name.startswith("."):
                    return self._deny(404)
                f = STATIC / name
                if not f.is_file():
                    return self._deny(404)
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript",):
                    ctype += "; charset=utf-8"
                extra = {"Cache-Control": "no-cache"}
                if name.endswith(".html"):
                    extra["Content-Security-Policy"] = CSP
                self._send(200, f.read_bytes(), ctype, extra)

            def do_POST(self):
                if not self._host_ok():
                    return self._deny(403)
                parts = self._parts()
                if parts is None or len(parts) != 2 or parts[0] != "api" or parts[1] not in server.api:
                    return self._deny(404)
                if not (self.headers.get("Content-Type", "").startswith("application/json")):
                    return self._deny(415)
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    return self._deny(413)
                try:
                    args = json.loads(self.rfile.read(n) or b"{}")
                    if not isinstance(args, dict):
                        raise ValueError("body must be an object")
                    result = server.api[parts[1]](args)
                    body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                    self._send(200, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})
                except Exception as e:
                    body = json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8")
                    self._send(500, body, "application/json; charset=utf-8")

            do_HEAD = do_GET

        return Handler
