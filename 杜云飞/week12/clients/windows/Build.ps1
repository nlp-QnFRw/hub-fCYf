$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$tooling = Join-Path $root '.tooling'
$package = Join-Path $tooling 'webview2'
$output = Join-Path $root 'dist/windows'
$null = New-Item -ItemType Directory -Force $tooling,$output
$sdkVersion = '1.0.3537.50'
$libraries = Join-Path $package 'lib/net462'
if (-not (Test-Path (Join-Path $libraries 'Microsoft.Web.WebView2.Core.dll'))) {
    $zip = Join-Path $tooling 'webview2.zip'
    curl.exe -fLsS --retry 2 "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$sdkVersion/microsoft.web.webview2.$sdkVersion.nupkg" -o $zip
    if ($LASTEXITCODE -ne 0) { throw 'WebView2 SDK download failed' }
    Expand-Archive -LiteralPath $zip -DestinationPath $package -Force
}
$compiler = Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
$program = (Resolve-Path (Join-Path $PSScriptRoot 'Program.cs')).Path
$executable = Join-Path $output 'AutomationWorkbench.exe'
$core = (Resolve-Path (Join-Path $libraries 'Microsoft.Web.WebView2.Core.dll')).Path
$forms = (Resolve-Path (Join-Path $libraries 'Microsoft.Web.WebView2.WinForms.dll')).Path
$cscArgs = @('/nologo','/target:winexe','/platform:x64','/codepage:65001',
    "/out:$executable", '/reference:System.Windows.Forms.dll',
    '/reference:System.Drawing.dll', "/reference:$core", "/reference:$forms", $program)
& $compiler @cscArgs
if ($LASTEXITCODE -ne 0) { throw 'Windows build failed' }
Copy-Item "$libraries/Microsoft.Web.WebView2.Core.dll","$libraries/Microsoft.Web.WebView2.WinForms.dll",
    "$package/runtimes/win-x64/native/WebView2Loader.dll" -Destination $output
Write-Output "$output/AutomationWorkbench.exe"
