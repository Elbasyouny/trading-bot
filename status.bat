@echo off
rem Shows both paper accounts at a glance. Downloads nothing and changes nothing.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe paper_trade.py --status
pause
