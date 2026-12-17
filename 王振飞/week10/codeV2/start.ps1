param([int]$Port = 8010)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    $pythonPath = Join-Path $PSScriptRoot '../code/.venv/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $pythonPath)) { $pythonPath = 'python' }
Write-Host "中医知识工作台：http://127.0.0.1:$Port"
& $pythonPath -m uvicorn service.app:app --host 127.0.0.1 --port $Port
