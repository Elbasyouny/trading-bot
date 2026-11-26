@echo off
rem One-time setup: creates the Python virtual environment (.venv), installs the packages, runs the tests.
setlocal
cd /d "%~dp0"
echo === Trading bot setup ===
echo.
if exist ".venv\Scripts\python.exe" goto :install
where py >nul 2>nul
if errorlevel 1 (
    echo The Python launcher "py" was not found. Install Python 3.11 or newer from python.org, then run this again.
    goto :fail
)
echo Creating the virtual environment .venv ...
py -3.12 -m venv .venv
if errorlevel 1 py -3 -m venv .venv
if errorlevel 1 goto :fail

:install
.venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo .venv uses a Python older than 3.11. Delete the .venv folder, install Python 3.11 or newer, run this again.
    goto :fail
)
echo Installing packages ...
.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
.venv\Scripts\python.exe -m pip install -r requirements.txt --quiet
if errorlevel 1 goto :fail
echo.
echo Running the unit tests ...
.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 goto :fail
echo.
echo Setup finished. Next: run_backtest.bat, then paper_trade.bat.
goto :end

:fail
echo.
echo SETUP FAILED - see the messages above.
:end
pause
