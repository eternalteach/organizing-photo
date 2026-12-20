"""Where face analysis runs: this PC (OpenCV) or the analysis server, switching on its own.

- Mode "local": always this PC.
- Mode "server": the registered server while it answers. When it is off at the start, or stops
  answering (after 3 retries 1, 2 and 4 seconds apart), the remaining photos are analysed on this PC,
  and the server is checked again every minute; when it is back, work goes to it again.
- A refused token, a different certificate or a different model stops using the server for this run
  (retrying would not help), and the reason is shown.
Each photo is saved only after its result arrived, so nothing is skipped or done twice.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Optional

from . import faces, remote

LOCAL = "local"
SERVER = "server"
RETRY_WAITS = (1.0, 2.0, 4.0)
RECHECK_SECONDS = 60.0


class Router:
    def __init__(self, server: Optional[remote.RemoteServer] = None,
                 local_factory: Callable[[], object] = faces.FaceEngine,
                 recheck: float = RECHECK_SECONDS, retry_waits=RETRY_WAITS,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        self.server = server
        self.local_factory = local_factory
        self.recheck = recheck
        self.retry_waits = retry_waits
        self.sleep = sleep
        self.clock = clock
        self._local = None
        self._local_lock = threading.Lock()  # OpenCV's detector is not thread-safe
        self._state_lock = threading.Lock()
        self.server_ok = False
        self.next_check = 0.0
        self.disabled_reason = ""  # set when the server can't be used for the rest of this run
        self.device = ""
        self.counts = {LOCAL: 0, SERVER: 0}

    # ------------------------------------------------------------- server state
    def check_server(self) -> bool:
        """Ask the server whether it is there and compatible. Updates the state."""
        if self.server is None or self.disabled_reason:
            return False
        try:
            info = self.server.info()
            if info.get("model") != faces.MODEL_ID:
                self._disable("분석 서버의 얼굴 모델이 이 프로그램과 달라요. 서버를 같은 버전으로 맞춰 주세요.")
                return False
            ok = True
            self.device = str(info.get("device", ""))[:120]
        except remote.Unauthorized:
            self._disable("분석 서버가 이 프로그램을 알아보지 못했어요. 설정에서 서버를 다시 등록해 주세요.")
            return False
        except remote.BadCertificate:
            self._disable("분석 서버의 인증서가 등록할 때와 달라요. 다른 기기일 수 있어 연결하지 않았어요.")
            return False
        except remote.RemoteError:
            ok = False
        with self._state_lock:
            self.server_ok = ok
            self.next_check = self.clock() + self.recheck
        return ok

    def _disable(self, reason: str) -> None:
        with self._state_lock:
            self.disabled_reason = reason
            self.server_ok = False

    def _use_server_now(self) -> bool:
        if self.server is None or self.disabled_reason:
            return False
        with self._state_lock:
            ok, due = self.server_ok, self.clock() >= self.next_check
        if ok:
            return True
        return due and self.check_server()

    def _mark_down(self) -> None:
        with self._state_lock:
            self.server_ok = False
            self.next_check = self.clock() + self.recheck

    @property
    def where(self) -> str:
        return SERVER if (self.server_ok and not self.disabled_reason) else LOCAL

    # ------------------------------------------------------------- analysis
    def _local_engine(self):
        if self._local is None:
            self._local = self.local_factory()
        return self._local

    def analyze_local(self, path: str) -> list[tuple]:
        with self._local_lock:
            return self._local_engine().analyze_file(path)

    def analyze_path(self, path: str) -> tuple[list[tuple], str]:
        """Returns (faces, where it ran). Raises only for problems with the photo itself."""
        if self._use_server_now():
            jpeg = remote.prepare_jpeg(path)
            for wait_s in (0.0,) + tuple(self.retry_waits):
                if wait_s:
                    self.sleep(wait_s)
                if self.disabled_reason or not self.server_ok:
                    break  # another photo found the server gone meanwhile
                try:
                    found = self.server.analyze_jpeg(jpeg)
                    self.counts[SERVER] += 1
                    return found, SERVER
                except remote.Unauthorized:
                    self._disable("분석 서버가 이 프로그램을 알아보지 못했어요. 설정에서 서버를 다시 등록해 주세요.")
                except remote.BadCertificate:
                    self._disable("분석 서버의 인증서가 등록할 때와 달라요. 다른 기기일 수 있어 연결하지 않았어요.")
                except remote.RemoteError:
                    continue
                break
            if not self.disabled_reason:
                self._mark_down()  # this photo and the next ones go to this PC until the next check
        found = self.analyze_local(path)
        self.counts[LOCAL] += 1
        return found, LOCAL


def analyze_library(lib, router: Router, progress: Optional[Callable[[int, int, str], None]] = None,
                    stop: Optional[Callable[[], bool]] = None, workers: int = 0) -> int:
    """Analyse every photo not analysed yet, through the router. Results are saved one photo at a time
    in this thread; several photos are in flight at once when a server is used."""
    todo = lib.photos_needing_faces()
    if not todo:
        return 0
    router.check_server()
    if workers <= 0:
        workers = 1 if router.server is None else 8
    done = 0
    it = iter(todo)

    def job(pid, path):
        try:
            if not os.path.exists(path):
                return pid, [], LOCAL
            found, where = router.analyze_path(path)
            return pid, found, where
        except Exception:
            return pid, [], LOCAL

    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = set()
        while True:
            while len(running) < workers and not (stop and stop()):
                nxt = next(it, None)
                if nxt is None:
                    break
                running.add(pool.submit(job, *nxt))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                pid, found, where = fut.result()
                lib.save_faces(pid, found)
                done += 1
                if progress:
                    progress(done, len(todo), where)
    return done
