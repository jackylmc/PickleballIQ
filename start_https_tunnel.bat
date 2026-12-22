@echo off
REM Free Quick Tunnel. The https://....trycloudflare.com address changes
REM every time this window is closed and opened again.
REM Leave MatchIQ running first (start_matchiq.bat), then leave this window open.
echo Starting a free HTTPS link to http://127.0.0.1:8000
echo Open the https://....trycloudflare.com URL on iPhone Safari.
echo Set a PIN in the Me tab before you use it away from home.
cloudflared tunnel --url http://127.0.0.1:8000
