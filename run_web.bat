@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup in README.md first.
    pause
    exit /b 1
)
echo Starting Cambodia Edge-Nav Web Camera Server on http://127.0.0.1:8080 ...
start "" "http://127.0.0.1:8080"
".venv\Scripts\python.exe" scripts\run_web_app.py --host 127.0.0.1 --port 8080 --weights yolo11n.pt
