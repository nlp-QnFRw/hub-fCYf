param(
    [switch]$SkipTests,
    [switch]$SkipLive
)

# One-command reproduction (ASCII-only on purpose: Windows PowerShell 5.1 reads
# UTF-8 without BOM as ANSI, so Chinese text in a .ps1 can break parsing).
# Usage (in the week11 directory):
#   .\run_all.ps1
#   .\run_all.ps1 -SkipLive      # offline tests only
# Live run needs a Volcengine Ark API key (ARK_API_KEY / full HSYQ_KEY / Ark CLI login)
# and optionally DEEPSEEK_KEY for web_search. No key is ever printed.

# Keep 'Continue': Windows PowerShell 5.1 turns native stderr (unittest writes there)
# into error records; with 'Stop' the script would abort even though tests passed.
# Every native step below is checked explicitly via $LASTEXITCODE.
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$date = Get-Date -Format 'yyyy-MM-dd'
$newsPath = Join-Path $PSScriptRoot "outputs\news\$date.md"
$tracePath = Join-Path $PSScriptRoot "outputs\logs\live-daily-news-$date.json"

if (-not $SkipTests) {
    Write-Host '=== [1/3] Unit tests ===' -ForegroundColor Cyan
    python -X utf8 -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { Write-Host 'Tests failed.' -ForegroundColor Red; exit $LASTEXITCODE }

    if (Get-Command node -ErrorAction SilentlyContinue) {
        Write-Host '=== [2/3] JS syntax checks ===' -ForegroundColor Cyan
        node --check web\app.js
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        node --check scripts\ui_smoke.mjs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host 'node not found; skipped JS syntax checks.'
    }
}

if (-not $SkipLive) {
    Write-Host "=== [3/3] Live Harness run (daily news for $date) ===" -ForegroundColor Cyan
    # --news: load daily_news skill -> run fetch_news.py -> write briefing
    # default outputs: outputs/news/<date>.md and outputs/logs/live-daily-news-<date>.json
    python -X utf8 main.py --news
    if ($LASTEXITCODE -ne 0) { Write-Host 'Live run failed; see the error above.' -ForegroundColor Red; exit $LASTEXITCODE }

    Write-Host '=== Output check ===' -ForegroundColor Cyan
    foreach ($path in @($newsPath, $tracePath, (Join-Path $PSScriptRoot "outputs\news\raw\$date.json"))) {
        if (Test-Path $path) {
            $item = Get-Item $path
            Write-Host ("  [OK] {0}  ({1:N1} KB)" -f $item.FullName, ($item.Length / 1KB))
        } else {
            Write-Host ("  [MISSING] {0}" -f $path) -ForegroundColor Yellow
        }
    }
}

Write-Host 'Done.' -ForegroundColor Green
