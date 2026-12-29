# MyOwnAI launcher
#
# Usage (from anywhere):
#   .\run.ps1 web
#   .\run.ps1 desktop
#   .\run.ps1 smoke
#   .\run.ps1 train
#   .\run.ps1 generate -Prompt "The bay"
#   .\run.ps1 test
#   .\run.ps1 check

param(
    [ValidateSet("web", "desktop", "smoke", "train", "generate", "test", "check")]
    [string]$Task = "web",
    [string]$Prompt = "The town of Marrow Bay",
    [string]$Checkpoint = "artifacts/model.pt"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    Write-Host "Virtual environment not found: $Python" -ForegroundColor Red
    Write-Host "Create it with:" -ForegroundColor Yellow
    Write-Host "  py -3.11 -m venv .venv"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

if ($Task -in @("web", "desktop", "generate")) {
    $resolved = Join-Path $Root $Checkpoint
    if (-not (Test-Path $resolved)) {
        Write-Host "Checkpoint not found: $resolved" -ForegroundColor Red
        Write-Host "Train one first:  .\run.ps1 smoke" -ForegroundColor Yellow
        exit 1
    }
}

Push-Location $Root
try {
    switch ($Task) {
        "web" { & $Python -m app.api --checkpoint $Checkpoint }
        "desktop" { & $Python -m app.desktop --checkpoint $Checkpoint }
        "smoke" { & $Python -m src.train --smoke }
        "train" { & $Python -m src.train --data data/raw/training.example.txt --max-steps 500 }
        "generate" { & $Python -m src.generate --checkpoint $Checkpoint --prompt $Prompt }
        "test" { & $Python -m pytest -q }
        "check" { & $Python scripts/check_environment.py }
    }
}
finally {
    Pop-Location
}
