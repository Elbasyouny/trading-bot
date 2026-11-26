@echo off
rem Read-only test of your Binance API key: shows its permissions and your balances. Places no orders.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe live_trade.py --check
pause
