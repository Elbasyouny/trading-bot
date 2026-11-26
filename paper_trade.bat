@echo off
rem Runs paper trading now: downloads prices and catches up every finished trading day since the last run.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe paper_trade.py %*
pause
