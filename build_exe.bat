@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

rem 실행 파일(OrganizingPhoto.exe)을 만듭니다. 결과: dist\OrganizingPhoto\OrganizingPhoto.exe
if not exist ".venv\Scripts\python.exe" (
  echo 먼저 run.bat 을 한 번 실행해 주세요.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install "pyinstaller==6.22.3"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --name OrganizingPhoto ^
  --add-data "photo_organizer\models;photo_organizer\models" ^
  --add-data "photo_organizer\data;photo_organizer\data" ^
  --add-data "photo_organizer\webui\static;photo_organizer\webui\static" ^
  --collect-data sv_ttk ^
  --collect-binaries onnxruntime ^
  --collect-all pillow_heif ^
  --collect-all webview ^
  run.pyw
if errorlevel 1 goto fail
echo.
echo 완료: dist\OrganizingPhoto\OrganizingPhoto.exe
echo dist\OrganizingPhoto 폴더를 통째로 원하는 곳에 옮겨서 쓰면 돼요.
explorer "dist\OrganizingPhoto"
pause
exit /b 0
:fail
echo 실행 파일 만들기에 실패했어요.
pause
exit /b 1
