@echo off
rem LIVE TRADING, DRY RUN: shows what the bot would buy and sell with your real account now. Sends nothing.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe live_trade.py
pause
