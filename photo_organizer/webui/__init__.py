"""The new main screen: the same program and data, drawn with web technology in a desktop window.

backend.py does the work (it calls the same library, scanner, tag and 삭제함 code as the classic
screen), server.py serves the screen and the thumbnails on 127.0.0.1 only, and window.py opens the
desktop window (pywebview, which uses Windows' own Edge WebView2). Nothing goes to the internet.
"""
