@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup in README.md first.
    pause
    exit /b 1
)
echo === Deploy Cambodia Edge-Nav to FREE Hugging Face Static Spaces ===
echo Detection runs in your phone browser; no Python cloud server is required.
echo You need a free account at https://huggingface.co and a WRITE token from
echo https://huggingface.co/settings/tokens
echo.
".venv\Scripts\python.exe" scripts\deploy_hf_space.py --space cambodia-edge-nav
pause
