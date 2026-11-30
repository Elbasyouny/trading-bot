@echo off
rem REAL MONEY: runs live trading by itself, Monday-Friday, every hour from 17:45 to 23:45 Kuwait time.
rem Step 1 arms it: you type ARM LIVE TRADING UP TO $50 (the cap in config.yaml).
rem Step 2 creates the Windows task. Set up before 23:45 on a weekday, it starts that same day.
rem Stop it with unschedule_live.bat (removes the task and disarms).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe live_trade.py --arm
if errorlevel 1 (
    echo Not armed, so nothing was scheduled.
    pause
    exit /b 1
)
.venv\Scripts\python.exe scheduler.py install-live
pause
