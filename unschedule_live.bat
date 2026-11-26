@echo off
rem Stops scheduled live trading (removes the task) and disarms it. Your coins and shares are not sold.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe scheduler.py remove-live
.venv\Scripts\python.exe live_trade.py --disarm
pause
