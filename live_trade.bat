@echo off
rem LIVE TRADING WITH REAL MONEY. Shows the plan, then asks you to type a confirmation before sending.
rem Run it during US market hours: 17:35-23:55 Kuwait in winter, 16:35-22:55 in summer, Monday to Friday.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe live_trade.py --live
pause
