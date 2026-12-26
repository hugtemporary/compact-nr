# Starts the game from the repository to test the model, with the repository's own settings file: local\lmb.toml
# (not in git: it names the game's folder). The F10 menu saves into that file; edit it by hand between runs.
#
#   powershell -ExecutionPolicy Bypass -File tools\play.ps1 -Init <deployed copy>   # once: makes local\lmb.toml
#   powershell -ExecutionPolicy Bypass -File tools\play.ps1                         # play, network on
#   powershell -ExecutionPolicy Bypass -File tools\play.ps1 -NR off -NoFrameGen     # any switch of tools\ingame\run.ps1
#   powershell -ExecutionPolicy Bypass -File tools\play.ps1 -Bench -Tag try1        # a measurement run (bench.ps1)
#
# The file is an ordinary lmb.toml plus one section of ours, which the game keeps as it is:
#   [compactnr]
#   copy = '<the deployed copy>'     the folder made by host\larp-more-better\deploy.ps1: its bin\larp.exe, its
#                                    compactnr\ (engine and weights), its data\ and logs\ are the ones used
# The scripts run are the repository's (tools\ingame), not the copy's. The engine is the copy's: after a build,
# refresh it with deploy.ps1 -Target <copy>, or give -EngineDir <repository>\native\out.
param([string]$Init = '', [switch]$Bench)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$config = Join-Path $repo 'local\lmb.toml'

if ($Init) {
    if (Test-Path -LiteralPath $config) { throw "$config exists already: edit it, or delete it first" }
    $copy = (Resolve-Path -LiteralPath $Init).Path
    $source = Join-Path $copy 'lmb.toml'
    if (-not (Test-Path -LiteralPath $source)) { throw "no lmb.toml in $copy" }
    New-Item -ItemType Directory -Force (Split-Path $config) | Out-Null
    $lines = @(Get-Content -LiteralPath $source) + @('', '[compactnr]', "copy = '$copy'")
    [IO.File]::WriteAllLines($config, $lines)
    "made $config from $source"
    return
}
if (-not (Test-Path -LiteralPath $config)) { throw "no $config : make it once with tools\play.ps1 -Init <deployed copy>" }
$copy = $null
$section = ''
foreach ($line in Get-Content -LiteralPath $config) {
    if ($line -match '^\s*\[(.+)\]\s*$') { $section = $Matches[1].Trim(); continue }
    if ($section -ne 'compactnr') { continue }
    if ($line -match "^\s*copy\s*=\s*'(.*)'\s*$") { $copy = $Matches[1] }
    elseif ($line -match '^\s*copy\s*=\s*"(.*)"\s*$') { $copy = $Matches[1] -replace '\\\\', '\' }
}
if (-not $copy) { throw "no copy = '<deployed copy>' under [compactnr] in $config" }
$script = Join-Path $PSScriptRoot $(if ($Bench) { 'ingame\bench.ps1' } else { 'ingame\run.ps1' })
"settings: $config"
"copy:     $copy"
& $script -Root $copy -Config $config @args
