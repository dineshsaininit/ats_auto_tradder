@echo off
cd /d "%~dp0"
start "" http://localhost:8010
python server.py
pause
