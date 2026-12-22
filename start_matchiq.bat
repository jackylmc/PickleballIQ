@echo off
cd /d "%~dp0"
echo MatchIQ — leave this window open.
echo On this PC: http://127.0.0.1:8000
echo Phone on the same Wi-Fi: use this PC's LAN IP, port 8000
echo Away from home: run start_https_tunnel.bat as well.
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
