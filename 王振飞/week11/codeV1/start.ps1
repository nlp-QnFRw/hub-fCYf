param([switch]$Background)
$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$pythonPath = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw '请先执行 python -m venv .venv，然后 .\.venv\Scripts\python.exe -m pip install -r requirements.txt' }
Set-Location -LiteralPath $taskRoot
$env:PYTHONIOENCODING = 'utf-8'
function Test-DockerReady {
    try {
        docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}
# 本项目的本地 PostgreSQL 由 Docker 管理；先恢复数据库再启动 API。
& $pythonPath -c "from backend.config import Config; from urllib.parse import urlparse; import socket; c=Config(); u=urlparse(c.database_url); local=c.memory_enabled and u.hostname in ('127.0.0.1','localhost') and (u.port or 5432)==5432; s=socket.socket(); s.settimeout(2); code=s.connect_ex(('127.0.0.1',5432)) if local else 0; s.close(); raise SystemExit(10 if local and code else 0)"
if ($LASTEXITCODE -eq 10) {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw '本地 PostgreSQL 未启动，请先安装并启动 Docker Desktop。' }
    if (-not (Test-DockerReady)) {
        $dockerDesktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
        if (-not (Test-Path -LiteralPath $dockerDesktop)) { throw '请先启动 Docker 服务。' }
        Start-Process -FilePath $dockerDesktop -WindowStyle Hidden
        $dockerReady = $false
        for ($attempt = 0; $attempt -lt 30; $attempt++) {
            Start-Sleep -Seconds 2
            if (Test-DockerReady) { $dockerReady = $true; break }
        }
        if (-not $dockerReady) { throw 'Docker 启动超时，请检查 Docker Desktop 后重新运行。' }
    }
    docker compose --env-file .env.postgres -f compose.postgres.yaml up -d --wait
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL 启动失败，Python 服务未启动。' }
} elseif ($LASTEXITCODE -ne 0) { throw '配置检查失败。' }
if ($Background) {
    $runtimePath = Join-Path $taskRoot '.runtime'
    New-Item -ItemType Directory -Force -Path $runtimePath | Out-Null
    $running = Start-Process -FilePath $pythonPath -ArgumentList 'run.py' -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtimePath 'python-server.log') -RedirectStandardError (Join-Path $runtimePath 'python-server-error.log') -PassThru
    $running.Id | Set-Content -LiteralPath (Join-Path $runtimePath 'python-server.pid')
    Write-Output "Python 服务已启动，PID: $($running.Id)；网页 http://127.0.0.1:5173"
} else {
    & $pythonPath run.py
}
