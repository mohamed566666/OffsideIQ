# OffsideIQ launcher for Windows PowerShell.
# Usage:  .\start.ps1            (or right-click -> Run with PowerShell)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "[OffsideIQ] Creating Python virtual environment..." -ForegroundColor Cyan
    $created = $false
    foreach ($ver in @("3.11", "3.12", "3.13")) {
        try { & py "-$ver" -m venv .venv; if ($LASTEXITCODE -eq 0) { $created = $true; break } } catch { }
    }
    if (-not $created) { & python -m venv .venv }
    & $python -m pip install --upgrade pip
    & $python -m pip install -r requirements.txt
}

if (-not (Test-Path "models\pnlcalib\SV_kp")) {
    Write-Host "[OffsideIQ] Downloading vision models (~720 MB, one time only)..." -ForegroundColor Cyan
    & $python scripts\fetch_models.py
}

& $python app.py @args
