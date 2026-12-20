"""Windows 11 look for both programs: the Sun Valley ttk theme (sv-ttk, MIT), Korean font, dark title bar.

Plain tk widgets (canvases, labels drawn by hand) take their colors from P, which apply() fills for the
light or dark theme. If the theme can't be loaded, the program keeps the built-in look and still works.
"""
from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

LIGHT = {
    "bg": "#fafafa", "surface": "#ffffff", "field": "#ffffff", "text": "#1c1c1c", "muted": "#6b6b6b",
    "accent": "#005fb8", "accent_text": "#0b5cad", "sel_fill": "#dbe7fb", "placeholder": "#e9e9e9",
    "face_bg": "#e2e2e2", "danger": "#c42b1c", "ok": "#0f7b0f", "chip_full": "#dde9fa", "chip_part": "#ececec",
    "statusbar": "#f0f0f0", "thumb_error": "#f0d0d0", "border": "#d0d0d0",
}
DARK = {
    "bg": "#1c1c1c", "surface": "#202020", "field": "#2b2b2b", "text": "#fafafa", "muted": "#a8a8a8",
    "accent": "#4cc2ff", "accent_text": "#7fc8ff", "sel_fill": "#24405f", "placeholder": "#2e2e2e",
    "face_bg": "#333333", "danger": "#ff6b5e", "ok": "#6ccb5f", "chip_full": "#1f3a5a", "chip_part": "#333333",
    "statusbar": "#242424", "thumb_error": "#5a2b2b", "border": "#3a3a3a",
}
P: dict[str, str] = dict(LIGHT)  # current colors; filled by apply()
MODES = {"system": "Windows 설정 따라", "light": "밝게", "dark": "어둡게"}
state = {"theme": "", "dark": False}


def system_dark() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
            return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
    except OSError:
        return False


def _title_bar(win: tk.Misc, dark: bool) -> None:
    """Dark or light title bar on Windows 10 1809+ and 11 (DWMWA_USE_IMMERSIVE_DARK_MODE)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value),
                                                          ctypes.sizeof(value)) == 0:
                break
    except Exception:
        pass


def apply(root: tk.Tk, mode: str = "system") -> str:
    """Load the theme. Returns 'sun-valley-light', 'sun-valley-dark' or the fallback theme's name."""
    dark = mode == "dark" or (mode == "system" and system_dark())
    st = ttk.Style(root)
    try:
        import sv_ttk
        sv_ttk.set_theme("dark" if dark else "light", root)
        theme = st.theme_use()
    except Exception as e:  # missing or broken theme files: keep the plain look
        print("theme:", e, file=sys.stderr)
        dark = False
        theme = "vista" if "vista" in st.theme_names() else ("clam" if "clam" in st.theme_names() else st.theme_use())
        st.theme_use(theme)
    P.clear()
    P.update(DARK if dark else LIGHT)
    state.update(theme=theme, dark=dark)

    family = "Malgun Gothic" if sys.platform == "win32" else None  # Korean UI font of Windows 10 and 11
    names = ["TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkCaptionFont"]
    names += [n for n in tkfont.names(root) if n.startswith("SunValley")]
    for name in names:
        try:
            f = tkfont.nametofont(name, root=root)
            if family:
                f.configure(family=family)
            if name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "SunValleyBodyFont"):
                f.configure(size=10 if family else f.cget("size"))
        except (tk.TclError, TypeError):
            pass

    root.configure(background=P["bg"])
    for cls in ("Listbox", "Text"):  # plain tk widgets follow the theme too
        root.option_add(f"*{cls}.background", P["field"])
        root.option_add(f"*{cls}.foreground", P["text"])
        root.option_add(f"*{cls}.selectBackground", P["accent"])
        root.option_add(f"*{cls}.selectForeground", "#ffffff")
        root.option_add(f"*{cls}.highlightThickness", 1)
        root.option_add(f"*{cls}.highlightColor", P["accent"])
        root.option_add(f"*{cls}.highlightBackground", P["border"])
        root.option_add(f"*{cls}.relief", "flat")
    root.option_add("*Label.foreground", P["text"])
    root.option_add("*Label.background", P["bg"])
    root.option_add("*Frame.background", P["bg"])
    root.option_add("*Toplevel.background", P["bg"])
    st.configure("Treeview", rowheight=28)
    st.configure("Status.TLabel", background=P["statusbar"], padding=(10, 4))
    st.configure("Muted.TLabel", foreground=P["muted"])
    st.configure("Title.TLabel", font=("Malgun Gothic" if family else "", 15, "bold"))
    st.configure("Section.TLabel", font=("Malgun Gothic" if family else "", 10, "bold"))
    # dark or light title bars for the main window and every window opened later
    root.after(10, lambda: _title_bar(root, dark))
    root.bind_class("Toplevel", "<Map>", lambda e: _title_bar(e.widget, dark), add="+")
    return theme
