@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Drop an audio file onto this shortcut.
  pause
  exit /b 1
)
"C:\Python312\python.exe" "%~dp0transcribe.py" --language ru --device auto %*
echo.
pause
