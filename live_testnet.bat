@echo off
rem Buys and sells a little BTC and ETH on the Binance spot TESTNET (fake money) to test the order code.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe live_trade.py --testnet
pause
