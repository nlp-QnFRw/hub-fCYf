param(
    [switch]$SkipTests,
    [switch]$SkipLive
)

# One-command reproduction for week12 (ASCII-only on purpose: Windows PowerShell 5.1
# reads UTF-8 without BOM as ANSI, so Chinese text in a .ps1 can break parsing).
# Usage (in the week12 directory):
#   .\run_all.ps1              # offline tests + eval + demo + one real LLM subagent run
#   .\run_all.ps1 -SkipLive    # offline only (no API key needed, ~16s)
# Live run needs a Volcengine Ark API key (ARK_API_KEY / full HSYQ_KEY / Ark CLI login)
# and optionally DEEPSEEK_KEY for web_search. No key is ever printed.

$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot

$date = Get-Date -Format 'yyyy-MM-dd'
$liveTrace = Join-Path $PSScriptRoot "outputs\logs\live-subagents-$date.json"
$liveAnswer = Join-Path $PSScriptRoot "outputs\logs\live-subagents-$date-answer.md"

if (-not $SkipTests) {
    Write-Host '=== [1/4] Unit tests (offline) ===' -ForegroundColor Cyan
    python -X utf8 -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { Write-Host 'Tests failed.' -ForegroundColor Red; exit $LASTEXITCODE }

    if (Get-Command node -ErrorAction SilentlyContinue) {
        Write-Host '=== [2/4] JS syntax checks ===' -ForegroundColor Cyan
        node --check web\app.js
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        node --check scripts\ui_smoke.mjs
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host 'node not found; skipped JS syntax checks.'
    }
}

Write-Host '=== [3/4] Offline V1-V7 evaluation (5 scenarios, mock LLM) + demo ===' -ForegroundColor Cyan
python -X utf8 scripts\eval_subagents.py
if ($LASTEXITCODE -ne 0) { Write-Host 'Subagent evaluation failed.' -ForegroundColor Red; exit $LASTEXITCODE }
python -X utf8 demo\demo_subagents.py
if ($LASTEXITCODE -ne 0) { Write-Host 'Demo failed.' -ForegroundColor Red; exit $LASTEXITCODE }

if (-not $SkipLive) {
    Write-Host "=== [4/4] Live Harness run (real LLM, 3 subagents in parallel) $date ===" -ForegroundColor Cyan
    # --subagent-demo implies --with-subagents and uses the built-in 3-city query
    # (kept in main.py so this .ps1 stays ASCII-only for Windows PowerShell 5.1).
    python -X utf8 main.py --subagent-demo --trace-out $liveTrace --save-answer $liveAnswer
    if ($LASTEXITCODE -ne 0) { Write-Host 'Live run failed; see the error above.' -ForegroundColor Red; exit $LASTEXITCODE }

    Write-Host '=== Output check ===' -ForegroundColor Cyan
    foreach ($path in @($liveTrace, $liveAnswer, (Join-Path $PSScriptRoot 'trace\test_report.json'))) {
        if (Test-Path $path) {
            $item = Get-Item $path
            Write-Host ("  [OK] {0}  ({1:N1} KB)" -f $item.FullName, ($item.Length / 1KB))
        } else {
            Write-Host ("  [MISSING] {0}" -f $path) -ForegroundColor Yellow
        }
    }
}

Write-Host 'Done.' -ForegroundColor Green
