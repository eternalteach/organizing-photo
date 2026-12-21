"""Window (and command line) for the face analysis server.

    OrganizingPhotoFaceServer.exe              window
    OrganizingPhotoFaceServer.exe --console    no window, prints the address and pairing code
    options: --port N, --cpu (no GPU), --cuda (NVIDIA CUDA if installed), --name NAME
"""
from __future__ import annotations

import argparse
import sys
import threading
import time

from photo_organizer import __version__, remote

from .server import FaceServer, ServerState, local_addresses

TITLE = "사진정리 분석 서버"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_NAME = "OrganizingPhotoFaceServer"


def make_engine(args):
    from .engine import OrtFaceEngine

    mode = "cpu" if args.cpu else "cuda" if args.cuda else "auto"
    return OrtFaceEngine(mode)


def console(args) -> int:
    state = ServerState(name=args.name or "")
    engine = make_engine(args)
    srv = FaceServer(state, engine, port=args.port)
    srv.start()
    print(f"{TITLE} {__version__} · {engine.device}")
    print("주소:", ", ".join(f"{a}:{srv.port}" for a in local_addresses()) or f"(이 PC):{srv.port}")
    print("인증서 지문:", remote.short_fingerprint(state.fingerprint))
    code = state.start_pairing()
    print(f"등록 번호(5분): {code}   끝내려면 Ctrl+C")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.stop()
    return 0


# ----------------------------------------------------------------- start with Windows
def autostart_enabled() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            winreg.QueryValueEx(k, RUN_NAME)
            return True
    except OSError:
        return False


def set_autostart(on: bool) -> None:
    if sys.platform != "win32":
        return
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if on:
            winreg.SetValueEx(k, RUN_NAME, 0, winreg.REG_SZ, f'"{sys.executable}"')
        else:
            try:
                winreg.DeleteValue(k, RUN_NAME)
            except OSError:
                pass


# ----------------------------------------------------------------- window
def window(args) -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title(TITLE)
    root.resizable(False, False)
    from photo_organizer import ui_theme
    from photo_organizer.ui_theme import P
    ui_theme.apply(root, "system")
    try:
        state = ServerState(name=args.name or "")
        engine = make_engine(args)
        srv = FaceServer(state, engine, port=args.port)
        srv.start()
    except OSError as e:
        root.withdraw()
        messagebox.showerror(TITLE, f"서버를 시작하지 못했어요.\n이미 실행 중이거나 포트가 쓰이고 있을 수 있어요.\n\n{e}")
        return 1

    f = ttk.Frame(root, padding=16)
    f.pack(fill="both", expand=True)
    bold = ("Malgun Gothic" if sys.platform == "win32" else "", 13, "bold")
    ttk.Label(f, text=state.config["name"], font=bold).grid(row=0, column=0, columnspan=2, sticky="w")
    rows = [
        ("주소", ", ".join(f"{a}:{srv.port}" for a in local_addresses()) or f"포트 {srv.port}"),
        ("장치", engine.device + (f" — 그래픽카드 오류: {engine.gpu_error[:120]}" if getattr(engine, "gpu_error", "") else "")),
        ("인증서 지문", remote.short_fingerprint(state.fingerprint)),
    ]
    for i, (k, v) in enumerate(rows, 1):
        ttk.Label(f, text=k, foreground=P["muted"]).grid(row=i, column=0, sticky="w", padx=(0, 12))
        ttk.Label(f, text=v).grid(row=i, column=1, sticky="w")
    stats = tk.StringVar()
    ttk.Label(f, textvariable=stats, foreground=P["accent_text"]).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))

    pair_box = ttk.LabelFrame(f, text="프로그램 등록", padding=10)
    pair_box.grid(row=5, column=0, columnspan=2, sticky="we", pady=(12, 0))
    code_var, left_var = tk.StringVar(value="------"), tk.StringVar()
    ttk.Label(pair_box, textvariable=code_var, font=("Consolas", 24, "bold")).pack(anchor="w")
    ttk.Label(pair_box, textvariable=left_var, foreground=P["muted"], wraplength=380, justify="left").pack(anchor="w")

    def start_pairing():
        code_var.set(state.start_pairing())

    ttk.Button(pair_box, text="등록 받기 (5분)", command=start_pairing).pack(anchor="w", pady=(6, 0))

    cl_box = ttk.LabelFrame(f, text="등록된 프로그램", padding=10)
    cl_box.grid(row=6, column=0, columnspan=2, sticky="we", pady=(12, 0))
    lst = tk.Listbox(cl_box, height=4, width=48)
    lst.pack(fill="x")

    def fill_clients():
        lst.delete(0, "end")
        for c in state.clients():
            lst.insert("end", f"{c['client']}  ·  {c['added']}")

    def remove_client():
        sel = lst.curselection()
        if not sel:
            return
        c = state.clients()[sel[0]]
        if messagebox.askyesno(TITLE, f"‘{c['client']}’ 등록을 해제할까요?\n그 PC는 다시 등록해야 이 서버를 쓸 수 있어요."):
            state.remove_client(c["token_sha256"])
            fill_clients()

    ttk.Button(cl_box, text="등록 해제", command=remove_client).pack(anchor="w", pady=(6, 0))

    # food and object model: this server makes the embeddings for every registered program
    from photo_organizer import model_store
    vis_box = ttk.LabelFrame(f, text="음식·사물 분류 모델", padding=10)
    vis_box.grid(row=9, column=0, columnspan=2, sticky="we", pady=(12, 0))
    vis_var = tk.StringVar()
    ttk.Label(vis_box, textvariable=vis_var, foreground=P["muted"], wraplength=380, justify="left").pack(anchor="w")
    vis_bar = ttk.Progressbar(vis_box, length=300)
    vis_btn = ttk.Button(vis_box, text="모델 받기")
    vis_btn.pack(anchor="w", pady=(6, 0))
    dl = {"busy": False, "stop": False, "msg": ""}

    def show_vis():
        if dl["busy"]:
            return
        if model_store.installed():
            vis_var.set("받아 둠. 사진정리 프로그램의 음식·사물 분석을 이 PC(그래픽카드)에서 해요.")
            vis_btn.pack_forget()
        else:
            vis_var.set(dl["msg"] or "아직 없어요. 받으면 음식·사물 분석도 이 PC에서 해요(약 3.1GB, 한 번만).")
            vis_btn.configure(text="모델 받기", state="normal")

    def download():
        if dl["busy"]:
            dl["stop"] = True
            vis_btn.configure(text="멈추는 중…", state="disabled")
            return
        if not messagebox.askyesno(TITLE, "음식·사물 분류 모델(약 3.1GB)을 이 프로그램의 GitHub 릴리스에서 받을까요?\n"
                                          "받은 뒤 파일이 맞는지 확인해요. 사진은 보내지 않아요."):
            return
        dl.update(busy=True, stop=False, msg="")
        vis_bar.pack(anchor="w", pady=(6, 0))
        vis_btn.configure(text="멈추기")

        def prog(i, n):
            root.after(0, lambda: (vis_bar.configure(maximum=n, value=i),
                                   vis_var.set(f"받는 중 {i / 1e9:.2f} / {n / 1e9:.2f}GB")))

        def work():
            try:
                model_store.download(prog, lambda: dl["stop"])
                msg = ""
            except model_store.DownloadStopped:
                msg = "멈췄어요. 다시 누르면 이어서 받아요."
            except Exception as e:
                msg = f"받지 못했어요: {e}"
            root.after(0, lambda: finish(msg))

        def finish(msg):
            dl.update(busy=False, msg=msg)
            vis_bar.pack_forget()
            srv.notify()
            show_vis()

        threading.Thread(target=work, daemon=True).start()

    vis_btn.configure(command=download)
    show_vis()

    auto = tk.BooleanVar(value=autostart_enabled())
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        ttk.Checkbutton(f, text="윈도우를 켤 때 서버도 실행", variable=auto,
                        command=lambda: set_autostart(auto.get())).grid(row=7, column=0, columnspan=2, sticky="w", pady=(10, 0))
    ttk.Label(f, foreground=P["muted"], wraplength=400, justify="left", text=(
        "처음 실행할 때 윈도우 방화벽이 물으면 ‘개인 네트워크’만 허용해 주세요. "
        "집 Wi-Fi가 ‘공용’으로 되어 있으면 윈도우 설정 → 네트워크 및 인터넷 → 그 Wi-Fi의 속성에서 ‘개인’으로 바꿔 주세요. "
        "집 안 네트워크의 사진정리 프로그램만 이 서버를 쓸 수 있고, 사진은 저장하지 않아요. "
        "창을 닫으면 서버도 꺼지고, 사진정리 프로그램은 이 PC 대신 자기 PC에서 분석해요.")).grid(
        row=8, column=0, columnspan=2, sticky="w", pady=(10, 0))

    dirty = {"v": True}
    srv.listeners.append(lambda: dirty.__setitem__("v", True))

    def tick():
        left = state.pairing_left()
        if left:
            left_var.set(f"사진정리 프로그램의 설정 → 분석 서버… 에서 이 번호를 입력해 주세요. {left // 60}:{left % 60:02d} 남음")
        else:
            code_var.set("------")
            left_var.set("‘등록 받기’를 누르면 5분 동안 쓸 수 있는 번호가 나와요. 5번 틀리면 번호가 없어져요.")
        if dirty["v"]:
            dirty["v"] = False
            st = srv.stats
            avg = f", 한 장에 평균 {st.ms / st.photos:.0f}ms" if st.photos else ""
            vis = f", 음식·사물 {st.vision:,}장" if st.vision else ""
            stats.set(f"분석한 사진 {st.photos:,}장, 찾은 얼굴 {st.faces:,}개{avg}{vis}")
            fill_clients()
        root.after(1000, tick)

    def close():
        srv.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    tick()
    root.mainloop()
    return 0


def selftest(out_file: str) -> int:
    """Packaged-build check: models load on ONNX Runtime, HTTPS, pairing and one analysis work."""
    import os
    import tempfile
    import traceback
    from pathlib import Path

    lines, ok = [], True
    try:
        with tempfile.TemporaryDirectory() as tmp:
            import numpy as np

            from .engine import OrtFaceEngine

            eng = OrtFaceEngine("auto")
            lines.append(f"engine ok: {eng.device}")
            if eng.gpu_error:  # not a failure: the server works on the CPU, but say why the card isn't used
                lines.append(f"graphics card not used: {eng.gpu_error}")
            assert eng.analyze_image(np.full((480, 640, 3), 128, np.uint8)) == []
            state = ServerState(Path(tmp) / "srv", name="selftest")
            srv = FaceServer(state, eng, host="127.0.0.1", port=0, discovery=False)
            srv.start()
            try:
                client = remote.RemoteServer(f"127.0.0.1:{srv.port}", "")
                client.pair(state.start_pairing(), "selftest")
                info = client.info()
                lines.append(f"https+pairing ok: {info['model']}")
                import io

                from PIL import Image
                buf = io.BytesIO()
                Image.new("RGB", (640, 480), (120, 120, 120)).save(buf, "JPEG")
                assert client.analyze_jpeg(buf.getvalue()) == []
                lines.append("analyze ok")
            finally:
                srv.stop()
    except Exception as e:
        ok = False
        lines.append(traceback.format_exc())
        from photo_organizer.vision_model import error_text
        lines.append("message: " + error_text(e))  # readable even when Windows wrote it in Korean
    lines.append("OK" if ok else "FAILED")
    Path(out_file).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="OrganizingPhotoFaceServer")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--name", default="")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--console", action="store_true")
    p.add_argument("--selftest", metavar="OUT")
    args = p.parse_args(argv)
    if args.selftest:
        return selftest(args.selftest)
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    return console(args) if args.console else window(args)
