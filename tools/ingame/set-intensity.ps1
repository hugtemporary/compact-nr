# Changes the network's output intensity while the game runs (started with run.ps1 -IntensityFile, which the
# "Play - compact NR ON" shortcuts do not give by themselves: see run.ps1).
#   set-intensity.ps1 0.5     0.0 to 2.0: 1.0 is the network as it is, 0.5 the original NVIDIA strength, 0.0 nothing added
#   set-intensity.ps1 off     the engine is told nothing again
# The game reads the file four times a second; the log (logs\play.log.err) says "compact NR: intensity:" at each change.
param([Parameter(Mandatory = $true)][string]$Value, [string]$File = '')
$ErrorActionPreference = 'Stop'
if (-not $File) { $File = Join-Path (Split-Path $PSScriptRoot -Parent) 'compactnr\intensity.txt' }
if ($Value -ne 'off') {
    $number = 0.0
    if (-not [double]::TryParse($Value, [Globalization.NumberStyles]::Float, [Globalization.CultureInfo]::InvariantCulture, [ref]$number) -or $number -lt 0 -or $number -gt 2) {
        throw "the intensity is a number from 0.0 to 2.0, or 'off' (given: $Value)"
    }
    $Value = $number.ToString([Globalization.CultureInfo]::InvariantCulture)
}
Set-Content -LiteralPath $File -Value $Value -Encoding ASCII
Write-Host "intensity: $Value written to $File"
