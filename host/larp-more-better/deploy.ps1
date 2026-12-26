# Makes or refreshes a playable copy of a LarpMoreBetter 0.8.1 install that runs the compact network.
#
#   powershell -ExecutionPolicy Bypass -File host\larp-more-better\deploy.ps1 -Install <your 0.8.1 install> -Target <new folder>
#   powershell -ExecutionPolicy Bypass -File host\larp-more-better\deploy.ps1 -Target <existing copy>      # refresh only
#
# The install you play on is only read. The copy gets:
#   bin\larp.exe                 the host built by setup.ps1 (the release's program is kept as larp-0.8.1-release.exe)
#   compactnr\                   compact_nr.dll, nvngx_dlssnr.dll (ours, if built), the cuBLAS DLLs, the weights with
#                                their .qcal and .gcal, all from native\out and ngx\out
#   compactnr-tools\             tools\ingame (run.ps1, bench.ps1, ...)
#   Play - compact NR ....cmd    double-click starters
# The shader cache stays shared with the install (docs/INTEGRATION.md I10).
param([string]$Install, [Parameter(Mandatory)][string]$Target,
      [string]$Weights = 'model_dwconv.fp16')
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$native = Join-Path $root 'native\out'
$exe = Join-Path $root 'third_party\larp-more-better\target\release\larp.exe'
if (!(Test-Path $exe)) { throw "no $exe : run host\larp-more-better\setup.ps1 first" }
if (!(Test-Path (Join-Path $native 'compact_nr.dll'))) { throw "no native\out\compact_nr.dll : build the engine first (README.md)" }
if (Get-Process larp -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Target*" }) { throw 'the copy is running: close the game first' }

if (!(Test-Path $Target)) {
    if (!$Install) { throw "$Target does not exist: name the install to copy with -Install" }
    if (!(Test-Path (Join-Path $Install 'bin\larp.exe'))) { throw "$Install does not look like a LarpMoreBetter install (no bin\larp.exe)" }
    "copying $Install to $Target (logs and screenshots left out)"
    & robocopy $Install $Target /E /XD logs screens screenshots /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
}
$bin = Join-Path $Target 'bin'
$release = Join-Path $bin 'larp-0.8.1-release.exe'
if (!(Test-Path $release)) { Copy-Item (Join-Path $bin 'larp.exe') $release }
Copy-Item $exe (Join-Path $bin 'larp.exe') -Force

$engine = Join-Path $Target 'compactnr'
New-Item -ItemType Directory -Force $engine | Out-Null
$files = @('compact_nr.dll') + (Get-ChildItem $native -Filter 'cublas*64_*.dll' | ForEach-Object Name) +
         @($Weights, "$Weights.qcal", "$Weights.gcal")
foreach ($name in $files) {
    $source = Join-Path $native $name
    if (!(Test-Path $source)) { Write-Warning "native\out\$name is missing: not copied"; continue }
    $dest = Join-Path $engine $name
    if (!(Test-Path $dest) -or (Get-Item $dest).Length -ne (Get-Item $source).Length -or
        (Get-Item $dest).LastWriteTimeUtc -lt (Get-Item $source).LastWriteTimeUtc) { Copy-Item $source $dest -Force; "copied $name" }
}
$ngx = Join-Path $root 'ngx\out\nvngx_dlssnr.dll'
if (Test-Path $ngx) { Copy-Item $ngx (Join-Path $engine 'nvngx_dlssnr.dll') -Force; 'copied nvngx_dlssnr.dll (ours)' }
else { Write-Warning 'ngx\out\nvngx_dlssnr.dll is not built: the route "-Via ngx" will not start' }

$tools = Join-Path $Target 'compactnr-tools'
New-Item -ItemType Directory -Force $tools | Out-Null
Copy-Item (Join-Path $root 'tools\ingame\*') $tools -Force -Exclude 'launchers'
Copy-Item (Join-Path $root 'tools\ingame\launchers\*.cmd') $Target -Force
"done: start with `"$Target\Play - compact NR ON.cmd`""
