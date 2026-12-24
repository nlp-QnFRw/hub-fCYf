param([switch]$NoBrowser, [int]$Port = 8765)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $location = "http://127.0.0.1:$Port"
    try { $null = Invoke-RestMethod "$location/api/meta" -TimeoutSec 2; $running = $true }
    catch { $running = $false }
    if (-not $running) {
        if (-not (Test-Path '.venv/Scripts/python.exe')) {
            & uv sync --python 3.12
            if ($LASTEXITCODE -ne 0) { throw 'uv sync failed' }
        }
        $null = New-Item -ItemType Directory -Force '.runtime'
        $env:PYTHONUTF8 = '1'
        Start-Process -FilePath (Resolve-Path '.venv/Scripts/python.exe').Path -WorkingDirectory $PSScriptRoot `
            -ArgumentList @('-m','uvicorn','workbench.app:app','--host','127.0.0.1','--port',$Port,'--no-access-log') `
            -RedirectStandardOutput (Join-Path $PSScriptRoot '.runtime/server.log') `
            -RedirectStandardError (Join-Path $PSScriptRoot '.runtime/server-error.log') -WindowStyle Hidden
        for ($attempt=0; $attempt -lt 40 -and -not $running; $attempt++) {
            Start-Sleep -Milliseconds 500
            try { $null = Invoke-RestMethod "$location/api/meta" -TimeoutSec 2; $running = $true } catch {}
        }
        if (-not $running) { throw 'Service startup failed. See .runtime/server-error.log.' }
    }
    Write-Output $location
    if (-not $NoBrowser) { Start-Process $location }
} finally {
    Pop-Location
}
