@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup in README.md first.
    pause
    exit /b 1
)

echo [1/2] Starting Cambodia Edge-Nav Local GPU Server on http://127.0.0.1:8080 ...
start "Cambodia Edge-Nav Backend" cmd /k ""%~dp0.venv\Scripts\python.exe" scripts\run_web_app.py --host 127.0.0.1 --port 8080 --weights yolo11n.pt"
timeout /t 3 /nobreak >nul

echo [2/2] Opening FREE Public HTTPS Tunnel for Mobile Phone Testing (Camera + GPS + Compass + Mic)...
where cloudflared >nul 2>nul
if %ERRORLEVEL% EQU 0 (
    echo Using Cloudflare Quick Tunnel ^(look for https://xxxx.trycloudflare.com below^)...
    cloudflared tunnel --url http://127.0.0.1:8080
    goto :eof
)

if exist "runs\cloudflared.exe" (
    echo Using runs\cloudflared.exe ^(look for https://xxxx.trycloudflare.com below^)...
    "runs\cloudflared.exe" tunnel --url http://127.0.0.1:8080
    goto :eof
)

echo Using built-in SSH localhost.run Free HTTPS Tunnel ^(no signup/install needed^)...
echo Copy or scan the https://xxxx.lhr.life URL printed below on your phone!
ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -R 80:127.0.0.1:8080 nokey@localhost.run
pause
