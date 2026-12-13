@echo off
cd /d "%~dp0"
if exist .venv\Scripts\pythonw.exe (
  start "" .venv\Scripts\pythonw.exe gui.py
) else (
  echo Bitte zuerst die Python-Umgebung einrichten, siehe README.md
  pause
)
