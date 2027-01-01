param([switch]$Install)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/../..").Path
$tooling = Join-Path $root '.tooling'
$sdk = $env:ANDROID_HOME
if (-not $sdk) { $sdk = Join-Path $tooling 'android-sdk' }
if (-not $env:JAVA_HOME) {
    $jdk = Get-ChildItem $tooling -Directory -Filter 'jdk-*' | Select-Object -First 1
    if ($jdk) { $env:JAVA_HOME = $jdk.FullName }
}
if (-not $env:JAVA_HOME) { throw 'Set JAVA_HOME to a JDK 21 installation.' }
$java = Join-Path $env:JAVA_HOME 'bin'
$androidJar = Join-Path $sdk 'platforms/android-35/android.jar'
$tools = Join-Path $sdk 'build-tools/35.0.0'
if (-not (Test-Path $androidJar)) { throw 'Android SDK platform 35 and build-tools 35.0.0 are required.' }
$target = Join-Path $root 'dist/android'
$intermediate = Join-Path $tooling ('android-build/' + [guid]::NewGuid())
$classes = Join-Path $intermediate 'classes'
$dex = Join-Path $intermediate 'dex'
$null = New-Item -ItemType Directory -Force $target,$classes,$dex
function Run([string]$command, [string[]]$options) {
    & $command @options
    if ($LASTEXITCODE -ne 0) { throw "Android tool failed ($LASTEXITCODE) | $command" }
}
$javaFile = Join-Path $PSScriptRoot 'src/local/automation/workbench/MainActivity.java'
Run "$java/javac.exe" @('-encoding','UTF-8','--release','8','-classpath',$androidJar,'-d',$classes,$javaFile)
$bytecode = @(Get-ChildItem $classes -Filter '*.class' -Recurse | ForEach-Object FullName)
Run "$tools/d8.bat" (@('--min-api','26','--lib',$androidJar,'--output',$dex) + $bytecode)
$unsigned = Join-Path $intermediate 'unsigned.apk'
Run "$tools/aapt2.exe" @('link','-I',$androidJar,'--manifest',"$PSScriptRoot/AndroidManifest.xml",'-o',$unsigned)
Run "$java/jar.exe" @('uf',$unsigned,'-C',$dex,'classes.dex')
$aligned = Join-Path $intermediate 'aligned.apk'
Run "$tools/zipalign.exe" @('-f','4',$unsigned,$aligned)
$keystore = Join-Path $tooling 'android-debug.keystore'
if (-not (Test-Path $keystore)) {
    Run "$java/keytool.exe" @('-genkeypair','-keystore',$keystore,'-storepass','android','-keypass','android',
      '-alias','androiddebugkey','-dname','CN=Workbench Debug','-keyalg','RSA','-keysize','2048','-validity','3650')
}
$apk = Join-Path $target 'AutomationWorkbench.apk'
Run "$tools/apksigner.bat" @('sign','--ks',$keystore,'--ks-pass','pass:android','--out',$apk,$aligned)
Run "$tools/apksigner.bat" @('verify',$apk)
Write-Output $apk
if ($Install) {
    $adb = Join-Path $sdk 'platform-tools/adb.exe'
    Run $adb @('reverse','tcp:8765','tcp:8765')
    Run $adb @('install','-r',$apk)
    Run $adb @('shell','am','start','-n','local.automation.workbench/.MainActivity')
}
