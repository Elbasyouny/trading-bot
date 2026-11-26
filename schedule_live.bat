@echo off
rem REAL MONEY: schedules live trading Monday-Friday at 17:45 Kuwait time.
rem Works only after you armed it yourself:  .venv\Scripts\python live_trade.py --arm
rem Stop it with unschedule_live.bat (and .venv\Scripts\python live_trade.py --disarm).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe scheduler.py install-live
pause
