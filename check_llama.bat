@echo off
rem Checks that Ollama runs, downloads the model named in config.yaml if needed, and scores two test headlines.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.bat first.
    goto :end
)
where ollama >nul 2>nul
if errorlevel 1 (
    echo Ollama is not installed or not on PATH. Install it from https://ollama.com and run this again.
    goto :end
)
for /f "usebackq delims=" %%m in (`.venv\Scripts\python.exe -c "import yaml; print(yaml.safe_load(open('config.yaml', encoding='utf-8'))['llm']['model'])"`) do set "MODEL=%%m"
echo Model in config.yaml: %MODEL%
ollama list >nul 2>nul
if errorlevel 1 (
    echo Ollama is not running. Starting it ...
    start "Ollama" /min ollama serve
    timeout /t 8 /nobreak >nul
)
echo.
echo Downloading %MODEL% if it isn't here yet - about 5 GB the first time ...
ollama pull %MODEL%
if errorlevel 1 goto :end
echo.
echo Scoring two test headlines ...
.venv\Scripts\python.exe llm.py --test
:end
pause
