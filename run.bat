@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" goto run

echo 처음 실행이라 필요한 구성 요소를 설치하고 있어요. 몇 분 걸릴 수 있어요.
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY goto nopython
%PY% -m venv .venv
if errorlevel 1 goto nopython
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto piperror
echo 설치가 끝났어요. 프로그램을 시작해요.

:run
start "" ".venv\Scripts\pythonw.exe" "%~dp0run.pyw"
exit /b 0

:nopython
echo.
echo 파이썬을 찾지 못했어요.
echo https://www.python.org/downloads/ 에서 Python 3.12 이상을 설치한 뒤 다시 실행해 주세요.
echo 설치할 때 "Add python.exe to PATH"에 체크해 주세요.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1

:piperror
echo.
echo 구성 요소 설치에 실패했어요. 인터넷 연결을 확인하고 다시 실행해 주세요.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1
