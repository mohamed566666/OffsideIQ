@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [OffsideIQ] Creating Python virtual environment...
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3.11 -m venv .venv 2>nul || py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo Could not create a virtual environment. Please install Python 3.11 or 3.12.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed.
        pause
        exit /b 1
    )
)

if not exist "models\pnlcalib\SV_kp" (
    echo [OffsideIQ] Downloading vision models ^(~720 MB, one time only^)...
    ".venv\Scripts\python.exe" scripts\fetch_models.py
    if errorlevel 1 (
        echo Model download failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" app.py %*
if errorlevel 1 pause
endlocal
