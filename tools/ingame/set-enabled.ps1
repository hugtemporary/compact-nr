# Switches the network off and on while the game runs (started with run.ps1, which watches compactnr\enabled.txt
# outside a -Bench run, or with -EnabledFile).
#   set-enabled.ps1 off    the picture is shown as the title makes it; the engine and its memory stay loaded
#   set-enabled.ps1 on     the network runs again from the next frame, with its history reset
# The game reads the file four times a second; the log (logs\play.log.err) says "compact NR: switch:" at each
# change. The F10 row "Compact NR" (Graphics) is the same switch: whoever wrote last wins. Nothing is saved: the
# game always starts with the network on (run.ps1 removes the file at the start).
param([Parameter(Mandatory = $true)][ValidateSet('on', 'off')][string]$Value, [string]$File = '')
$ErrorActionPreference = 'Stop'
if (-not $File) { $File = Join-Path (Split-Path $PSScriptRoot -Parent) 'compactnr\enabled.txt' }
Set-Content -LiteralPath $File -Value $Value.ToLowerInvariant() -Encoding ASCII
Write-Host "compact NR: $($Value.ToLowerInvariant()) written to $File"
