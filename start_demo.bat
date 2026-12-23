@echo off
chcp 65001 >nul
title Georgian NLP demo
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The .venv folder is missing. See "Quick start" in README.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m scripts.demo
if errorlevel 1 pause
