# One measurement run of run.ps1 -Bench: starts the game, saves the screen at fixed moments of each zone,
# waits for the route's end, closes the game (only the process it started) and prints the result lines.
param(
    [ValidateSet('on', 'off')][string]$NR = 'on',
    [switch]$Split,
    [switch]$NoMotion,
    [switch]$FlipMotion,
    [ValidateSet('direct', 'ngx', 'ngx-list')][string]$Via = 'direct',
    [string]$Dump = '',
    [int]$DumpEvery = 0,
    [switch]$DumpCheck,
    [switch]$Idle,
    [string]$Intensity = '',
    [string]$IntensityFile = '',
    [string]$EnabledFile = '',
    [string]$Capture = '',
    [switch]$LegacyPath,
    [string]$Timing = '',
    [switch]$AdapterLog,
    [string]$Exe = '',
    [string]$Seq = '',
    [int]$SeqFrames = 0,
    [int]$SeqAt = 0,
    [string]$Priority = '',
    [string]$EngineDir = '',
    [string]$FrameGen = 'off',
    [string]$Route = '',
    [string]$Scale = 'balanced',
    [string]$Tag = 'run',
    [string]$Shots = '',
    [int[]]$ShotAt = @(15, 30),
    [int]$Timeout = 600,
    [string]$Root = '',
    [string]$Config = '',
    [string]$Prewarm = '',
    [switch]$NoMods
)
$ErrorActionPreference = 'Stop'
$extra = @{}
# -Root, -Config: another deployed copy than the one this script is in, another settings file (see run.ps1).
if ($Root) { $extra.Root = $Root } else { $Root = Split-Path $PSScriptRoot -Parent }
if ($Config) { $extra.Config = $Config }
if ($Prewarm) { $extra.Prewarm = $Prewarm }
if ($NoMods) { $extra.NoMods = $true }
$root = (Resolve-Path -LiteralPath $Root).Path
$log = Join-Path $root 'logs\play.log.err'
if ($Split) { $extra.Split = $true }
if ($NoMotion) { $extra.NoMotion = $true }
if ($FlipMotion) { $extra.FlipMotion = $true }
if ($Dump) { $extra.Dump = $Dump }
if ($DumpEvery -gt 0) { $extra.DumpEvery = $DumpEvery }
if ($Via -ne 'direct') { $extra.Via = $Via }
if ($Route) { $extra.Route = $Route }
if ($DumpCheck) { $extra.DumpCheck = $true }
if ($Idle) { $extra.Idle = $true }
if ($Intensity -ne '') { $extra.Intensity = $Intensity }
if ($IntensityFile) { $extra.IntensityFile = $IntensityFile }
if ($EnabledFile) { $extra.EnabledFile = $EnabledFile }
if ($Capture) { $extra.Capture = $Capture }
if ($LegacyPath) { $extra.LegacyPath = $true }
if ($Timing) { $extra.Timing = $Timing }
if ($AdapterLog) { $extra.AdapterLog = $true }
if ($Exe) { $extra.Exe = $Exe }
if ($Seq) { $extra.Seq = $Seq }
if ($SeqFrames -gt 0) { $extra.SeqFrames = $SeqFrames }
if ($SeqAt -gt 0) { $extra.SeqAt = $SeqAt }
if ($Priority) { $extra.Priority = $Priority }
if ($EngineDir) { $extra.EngineDir = $EngineDir }
& (Join-Path $PSScriptRoot 'run.ps1') -NR $NR -Bench -FrameGen $FrameGen -Scale $Scale @extra
$id = [int](Get-Content (Join-Path $root 'logs\compactnr-run.pid'))
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type -Namespace CompactNr -Name Dpi -MemberDefinition '[DllImport("user32.dll")] public static extern bool SetProcessDPIAware();'
$null = [CompactNr.Dpi]::SetProcessDPIAware()
function Save-Screen([string]$path) {
    $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}
$started = Get-Date
$smiLog = Join-Path $root "logs\bench-$Tag.gpu.csv"
$smi = $null
$zone = 0; $zoneAt = $null; $taken = @{}
while ($true) {
    Start-Sleep -Milliseconds 250
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if (-not $p) { Write-Host 'the game ended by itself'; break }
    if (((Get-Date) - $started).TotalSeconds -gt $Timeout) { Write-Host 'timeout'; break }
    $lines = @(Select-String -LiteralPath $log -Pattern "bench_route: (zone \d+ '[^']+' start|finished|ERROR)" -ErrorAction SilentlyContinue)
    $starts = @($lines | Where-Object { $_.Line -match "^bench_route: zone \d+ '.*' start" })
    if ($starts.Count -gt $zone) {
        $zone = $starts.Count; $zoneAt = Get-Date
        # The card's load once a second while the zones are flown (nvidia-smi: utilisation %, memory MiB, temperature C).
        if (-not $smi -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
            $smi = Start-Process nvidia-smi -ArgumentList '--query-gpu=utilization.gpu,memory.used,temperature.gpu', '--format=csv,noheader,nounits', '-l', '1' -PassThru -WindowStyle Hidden -RedirectStandardOutput $smiLog
        }
    }
    if ($Shots -and $zoneAt) {
        foreach ($at in $ShotAt) {
            $key = "$zone-$at"
            if (-not $taken[$key] -and ((Get-Date) - $zoneAt).TotalSeconds -ge $at) {
                $taken[$key] = $true
                New-Item -ItemType Directory -Force $Shots | Out-Null
                Save-Screen (Join-Path $Shots "zone$zone-t$at-$Tag.png")
            }
        }
    }
    if ($lines | Where-Object { $_.Line -match 'bench_route: (finished|ERROR)' }) { Start-Sleep 2; break }
}
if ($smi -and -not $smi.HasExited) { Stop-Process -Id $smi.Id -Force }
$p = Get-Process -Id $id -ErrorAction SilentlyContinue
if ($p -and $p.Name -like 'larp*') {
    $null = $p.CloseMainWindow(); Start-Sleep 6
    if (-not $p.HasExited) { Stop-Process -Id $id -Force }
    $null = $p.WaitForExit(15000); Start-Sleep 2
}
Copy-Item -LiteralPath $log -Destination (Join-Path $root "logs\bench-$Tag.log.err") -Force
Select-String -LiteralPath $log -Pattern "bench_route: (zone \d+ '[^']+' end|finished|ERROR)|compact NR|nr_d3d12" | ForEach-Object { $_.Line.Substring(0, [Math]::Min(520, $_.Line.Length)) }
$ngxLog = Join-Path $root 'logs\compact_nr_ngx.log'
if ($Via -ne 'direct' -and (Test-Path -LiteralPath $ngxLog)) {
    # The NGX DLL's own log of this run (its release line comes only if the feature was released).
    Copy-Item -LiteralPath $ngxLog -Destination (Join-Path $root "logs\bench-$Tag.ngx.log") -Force
    Get-Content -LiteralPath $ngxLog | ForEach-Object { "nvngx_dlssnr: $_" }
}
if (Test-Path -LiteralPath $smiLog) {
    $rows = @(Get-Content -LiteralPath $smiLog | ForEach-Object { $c = $_ -split ',\s*'; if ($c.Count -ge 3) { [pscustomobject]@{ Use = [double]$c[0]; Mem = [double]$c[1]; Temp = [double]$c[2] } } })
    if ($rows.Count) {
        $u = $rows | Measure-Object Use -Average -Maximum; $m = $rows | Measure-Object Mem -Maximum; $t = $rows | Measure-Object Temp -Maximum
        Write-Host ("card while the zones flew: {0} samples, utilisation mean {1:N0} % max {2:N0} %, memory max {3:N0} MiB, temperature max {4:N0} C" -f $rows.Count, $u.Average, $u.Maximum, $m.Maximum, $t.Maximum)
    }
}
