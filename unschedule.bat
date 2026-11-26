@echo off
rem Removes the daily paper trading task that schedule_daily.bat created. The paper accounts are kept.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe scheduler.py remove
pause
