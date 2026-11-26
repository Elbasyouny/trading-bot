@echo off
rem Runs the backtest on real prices. Extra options are passed on, e.g.  run_backtest.bat --refresh
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe run_backtest.py %*
echo.
echo Report: results\report.txt    Chart: results\equity.png
pause
