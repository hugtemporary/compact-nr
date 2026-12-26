# Starts a sequence capture in the running game (started with run.ps1 -Seq <folder>): waits -After seconds
# (time to go back into the game and stand where the capture is wanted), then makes the file "go" in the
# sequence folder. The game deletes it when the sequence starts (looked for four times a second).
#   -Folder <folder>  the folder given to run.ps1 -Seq; else the one of the last run (logs\compactnr-seq.dir)
#   -After <s>        seconds to wait first (8)
param(
    [string]$Folder = '',
    [int]$After = 8
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
if (-not $Folder) {
    $said = Join-Path $root 'logs\compactnr-seq.dir'
    if (-not (Test-Path -LiteralPath $said)) { throw "no -Folder, and no run with -Seq left $said" }
    $Folder = (Get-Content -LiteralPath $said | Select-Object -First 1).Trim()
}
if (-not (Test-Path -LiteralPath $Folder)) { throw "$Folder is not there" }
$free = [math]::Round((Get-PSDrive -Name ((Resolve-Path -LiteralPath $Folder).Drive.Name)).Free / 1GB, 1)
Write-Host "sequence folder: $Folder ($free GB free; a 60-frame 1080p sequence is about 1.2 GB)"
for ($left = $After; $left -gt 0; $left--) { Write-Host "  go in $left s"; Start-Sleep -Seconds 1 }
$go = Join-Path $Folder 'go'
New-Item -ItemType File -Force $go | Out-Null
[console]::beep(880, 150)
$until = (Get-Date).AddSeconds(10)
while ((Test-Path -LiteralPath $go) -and (Get-Date) -lt $until) { Start-Sleep -Milliseconds 100 }
if (Test-Path -LiteralPath $go) {
    Write-Host "the game did not take 'go' in 10 s (no frame given to the network: a menu, the pass off or given up?). The file is left there: the next frame given starts the sequence."
} else {
    Write-Host "sequence started; 'compact NR: sequence: written' in logs\play.log.err says when it is on disk"
}
