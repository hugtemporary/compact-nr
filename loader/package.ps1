# The test package for LarpMoreBetter: out\package\ and out\dlss5-lmb-<version>.zip, from out\dlss5-loader.dll (build.ps1), the
# card test of native\out\kit_cards\ without its DLL (sh tools/make_kit.sh --cards; it runs the package's own compact-nr.dll) and the
# one-file engine with the model inside (ngx\build.ps1 -OneFile -Weights).
#   package.ps1 -Version v0.2.0-test1
param([Parameter(Mandatory)][string]$Version, [string]$Engine = '')
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$out = Join-Path $PSScriptRoot 'out'
if (!$Engine) { $Engine = Join-Path $repo 'ngx\out\onefile_model\nvngx_dlssnr.dll' }
$loader = Join-Path $out 'dlss5-loader.dll'
foreach ($f in $Engine, $loader) { if (!(Test-Path -LiteralPath $f)) { throw "not built: $f" } }
$p = Join-Path $out 'package'
if (Test-Path -LiteralPath $p) { Remove-Item -Recurse -Force -LiteralPath $p }
New-Item -ItemType Directory -Force (Join-Path $p 'mods'), (Join-Path $p 'licenses\nr-dropin'), (Join-Path $p 'licenses\minhook') | Out-Null
Copy-Item -LiteralPath $loader (Join-Path $p 'mods')
Copy-Item -LiteralPath $Engine (Join-Path $p 'mods\compact-nr.dll')
Copy-Item -LiteralPath (Join-Path $repo 'LICENSE') (Join-Path $p 'licenses\LICENSE.txt')
Copy-Item -LiteralPath (Join-Path $repo 'vendor\minhook\LICENSE.txt') (Join-Path $p 'licenses\minhook')
Copy-Item -LiteralPath (Join-Path $repo 'vendor\nr-dropin\LICENSE'), (Join-Path $repo 'vendor\nr-dropin\THIRD_PARTY_NOTICES.md') (Join-Path $p 'licenses\nr-dropin')
# The card test: the kit's scripts, pack and README; the network is the one in mods (card_test.py looks there).
$kit = Join-Path $repo 'native\out\kit_cards'
if (!(Test-Path -LiteralPath (Join-Path $kit 'card_test.py'))) { throw "not made: $kit (sh tools/make_kit.sh --cards)" }
$test = New-Item -ItemType Directory -Force (Join-Path $p 'card-test')
Get-ChildItem -LiteralPath $kit -File | Where-Object { $_.Extension -ne '.dll' -and $_.Name -ne 'LICENSE' } | Copy-Item -Destination $test
(Get-Content -LiteralPath (Join-Path $PSScriptRoot 'package\README.txt') -Raw) -replace '@VERSION@', $Version -replace "`r?`n", "`r`n" | Set-Content -LiteralPath (Join-Path $p 'README.txt') -Encoding ascii -NoNewline
$zip = Join-Path $out "dlss5-lmb-$Version.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip }
& "$env:SystemRoot\System32\tar.exe" -a -c -f $zip -C $p README.txt licenses mods card-test
if ($LASTEXITCODE) { throw 'the zip was not made' }
Get-Item $zip, (Join-Path $p 'mods\dlss5-loader.dll'), (Join-Path $p 'mods\compact-nr.dll') | ForEach-Object { '{0}  {1,12}  {2}' -f (Get-FileHash $_.FullName).Hash.ToLower(), $_.Length, $_.Name }
