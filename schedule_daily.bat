@echo off
rem Creates a Windows Task Scheduler task: paper trading every day at 08:00 Kuwait time,
rem and as soon as possible after a missed start (PC off or asleep). Undo with unschedule.bat.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe scheduler.py install
pause
