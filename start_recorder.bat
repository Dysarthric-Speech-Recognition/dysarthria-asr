@echo off
title Aufnahme
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
  echo venv nicht gefunden. Siehe README.md.
  pause
  exit /b
)
"venv\Scripts\python.exe" recorder.py
if errorlevel 1 pause
