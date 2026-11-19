@echo off
rem Double-click to start the DUK Tutor (Ollama + web UI).
rem Extra arguments are passed through, e.g.  start.bat -Port 9000  or  start.bat -Cli
rem -ExecutionPolicy Bypass applies to this one run only; it changes no system setting.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
if errorlevel 1 pause
