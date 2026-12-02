@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -B -m tools.motion_results --open %*
if errorlevel 1 pause
