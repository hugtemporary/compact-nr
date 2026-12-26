# The canal comparison: the still camera of route-canal.txt in six states, screens at 6 and 10 s of each view.
# Network off and on, without and with DLSS Frame Generation 2x, at DLSS balanced; then off and on at DLSS quality.
param([string]$Shots = 'native\out\examples_ingame\canal')
$ErrorActionPreference = 'Stop'
$route = Join-Path $PSScriptRoot 'route-canal.txt'
$runs = @(
    @{ NR = 'off'; FrameGen = 'off'; Scale = 'balanced'; Tag = 'bal-off' },
    @{ NR = 'on';  FrameGen = 'off'; Scale = 'balanced'; Tag = 'bal-on' },
    @{ NR = 'off'; FrameGen = '2x';  Scale = 'balanced'; Tag = 'bal-off-fg2x' },
    @{ NR = 'on';  FrameGen = '2x';  Scale = 'balanced'; Tag = 'bal-on-fg2x' },
    @{ NR = 'off'; FrameGen = 'off'; Scale = 'quality';  Tag = 'qual-off' },
    @{ NR = 'on';  FrameGen = 'off'; Scale = 'quality';  Tag = 'qual-on' }
)
foreach ($r in $runs) {
    Write-Host "=== $($r.Tag)"
    & (Join-Path $PSScriptRoot 'bench.ps1') -NR $r.NR -FrameGen $r.FrameGen -Scale $r.Scale -Tag "canal-$($r.Tag)" -Route $route -Shots $Shots -ShotAt 6, 10 -Timeout 420 |
        Where-Object { $_ -match 'bench_route|first upscaler dispatch|time a frame|frame generation.*status|given up' } | Select-Object -Last 8
}
