# Starts the patched LarpMoreBetter of this folder directly (bin\larp.exe), with the environment the launcher
# gives it, and the compact neural-rendering pass on or off.
#   -NR on|off      the pass (LARP_COMPACT_NR)
#   -Split          the title's picture on the left half, the network's on the right
#   -NoMotion       no motion vectors: the network runs without its history
#   -FlipMotion     the motion vectors with the wrong sign (only to check the convention)
#   -Via <route>    how the host reaches the network (LARP_COMPACT_NR_ROUTE). direct (default): it loads
#                   compact_nr.dll and drives the engine's adapter itself. ngx: it loads nvngx_dlssnr.dll (ours,
#                   in the same folder as the engine) itself, as Vodka does, and makes the NGX calls; the DLL is
#                   handed the host's queue (DLSSNR.Queue), so the picture is the same frame's. ngx-list: the same
#                   without the queue, the plain NGX protocol: the network's picture is one frame late. NVIDIA's
#                   NGX core is not involved in either. The DLL's own log: logs\compact_nr_ngx.log
#   -Dump <folder>  writes pairs of pictures there (what the network took, what it gave back), every 300th frame
#   -DumpEvery <n>  with -Dump: every n-th frame given to the network instead (twelve pairs a run at most)
#   -Seq <folder>   sequences of consecutive frames can be written there for an offline replay (pictures in and
#                   out, motion vectors, flags and scales; about 19 MB a 1080p frame). One starts when a file
#                   named "go" appears in the folder (compactnr-tools\seq-go.ps1 makes it, after a delay), or
#                   by itself with -SeqAt. The game stalls while one is written. Layout: the header of
#                   crates\larp-gpu\src\compactnr.rs
#   -SeqFrames <n>  the length of a sequence in presents (60)
#   -SeqAt <n>      a sequence starts by itself at the n-th frame given to the network (scripted runs)
#   -Intensity <v>  the strength of what the network adds, 0.0 to 2.0 (LARP_COMPACT_NR_INTENSITY; 1.0 is the
#                   network as it is, 0.5 the original NVIDIA strength, 0.0 nothing added). Not given: the engine
#                   is told nothing and the picture is the one of before the setting existed. Needs an engine
#                   whose adapter has nr_d3d12_set_intensity and applies NR_INTENSITY
#   -IntensityFile <file>  the intensity while the game runs: the file is read four times a second; a number
#                   in it is the intensity, "off" takes the setting away, no file leaves -Intensity's value
#                   (compactnr-tools\set-intensity.ps1 <v> writes compactnr\intensity.txt, which is the file
#                   read when the switch is not given, except in a -Bench run)
#   -EnabledFile <file>  the network switched off and on while the game runs: the file is read four times a
#                   second; "off" in it shows the title's picture untouched (the engine stays loaded), "on" runs
#                   the network again from the next frame with its history reset
#                   (compactnr-tools\set-enabled.ps1 on|off writes compactnr\enabled.txt, which is the file read
#                   when the switch is not given, except in a -Bench run). The file is removed at every start:
#                   the game always starts with the network on. The F10 row "Compact NR" is the same switch
#   -Capture <folder>  the host's own frame capture (LARP_CAPTURE): the presented picture is saved there at half
#                   size as frame-<n>.png when a file named "now" appears in the folder (and for the frames
#                   whose number is a power of two); with or without the pass
#   -LegacyPath     the frame through two textures of the host's own, as before round 3 (two more copies of the
#                   picture a frame); the default is the adapter's host-barrier entries where the engine has them
#   -Timing <file>  a CSV line a frame: the card's time for each part of the pass (timestamp queries) and the
#                   engine's own time on its stream. Columns: the header of crates\larp-gpu\src\compactnr.rs
#   -DumpCheck      with -Dump: also the picture as the title made it and as it is shown
#   -Idle           a measurement only: the engine is made (its memory on the card taken) and given no frame
#   -Priority <c>   the game's priority class (High: other programs' work on the processor disturbs a measurement
#                   less; default: the system's)
#   -AdapterLog     the adapter says on standard error what it hands the engine (flags, intensity) for the first
#                   frames and at every change (NR_D3D12_LOG=1)
#   -Exe <name>     another program of bin\ than larp.exe (larp-before-r3.exe: the build of before round 3)
#   -Bench          a measurement run: scripted A presses into the world, the short camera route
#                   (compactnr-tools\route-short.txt), no frame cap, no V-Sync, no Reflex, no frame generation;
#                   the overlay is off in such a run. Results: "bench_route:" lines in logs\play.log.err
#   -FrameGen <v>   with -Bench: LARP_FRAME_GENERATION (off; 2x to see the pass under frame generation)
#   -NoFrameGen     without -Bench: the user's settings, but frame generation off
#   -Route <file>   with -Bench: another route file than route-short.txt
#   -NoRoute        with -Bench: no camera route; the player stays where the save puts them
#   -InputScript <file>  with -Bench: another input script than input-script.txt
#   -Scale <mode>   with -Bench: the DLSS mode (balanced; quality, performance)
#   -Root <folder>  the deployed copy to start, when this script is not run from its compactnr-tools\ (tools\play.ps1
#                   of the repository gives it); default: the folder above this script's
#   -Config <file>  the settings file given to the game (--config) instead of <copy>\lmb.toml; the F10 menu saves
#                   into it. A -Bench run reads it and gives the game a copy with the frame cap lifted
#   -Prewarm <tier> LARP_PREWARM_TIER (full, essential, fast, off): "off" for a quick look with a program whose shaders
#                   the driver has not cached yet; the game stutters then, so not for a measurement
#   -NoMods         LARP_NO_MODS=1: nothing of mods\ is loaded, the loader included (the host as it is)
#   -Wait           do not return until the game has closed
param(
    [ValidateSet('on', 'off')][string]$NR = 'on',
    [switch]$Split,
    [switch]$NoMotion,
    [switch]$FlipMotion,
    [ValidateSet('direct', 'ngx', 'ngx-list')][string]$Via = 'direct',
    [string]$Dump = '',
    [int]$DumpEvery = 0,
    [string]$Seq = '',
    [int]$SeqFrames = 0,
    [int]$SeqAt = 0,
    [string]$EngineDir = '',
    [string]$Intensity = '',
    [string]$IntensityFile = '',
    [string]$EnabledFile = '',
    [string]$Capture = '',
    [switch]$LegacyPath,
    [string]$Timing = '',
    [switch]$DumpCheck,
    [switch]$Idle,
    [switch]$AdapterLog,
    [string]$Exe = 'larp.exe',
    [string]$Priority = '',
    [switch]$NoFrameGen,
    [switch]$Bench,
    [string]$FrameGen = 'off',
    [string]$Route = '',
    [switch]$NoRoute,
    [string]$InputScript = '',
    [string]$Scale = 'balanced',
    [string]$Tag = '',
    [string]$Root = '',
    [string]$Config = '',
    [string]$Prewarm = '',
    [switch]$NoMods,
    [switch]$Wait
)
$ErrorActionPreference = 'Stop'
$root = if ($Root) { (Resolve-Path -LiteralPath $Root).Path } else { Split-Path $PSScriptRoot -Parent }
$tools = $PSScriptRoot
$config = if ($Config) { (Resolve-Path -LiteralPath $Config).Path } else { Join-Path $root 'lmb.toml' }
if (-not (Test-Path -LiteralPath (Join-Path $root "bin\$Exe"))) { throw "no bin\$Exe in $root : not a deployed copy (host\larp-more-better\deploy.ps1)" }
$settings = $config
$gameDir = ((Get-Content -LiteralPath $config) | Where-Object { $_ -match '^\s*game_dir\s*=\s*"(.*)"' } | ForEach-Object { $Matches[1] -replace '\\\\', '\' } | Select-Object -First 1)
if (-not $gameDir) { throw "no game_dir in $config" }
$title = Join-Path $gameDir 'game_scarlett_master.exe'
if (-not (Test-Path -LiteralPath $title)) { $title = $gameDir }
$console = ((Get-Content -LiteralPath $config) | Where-Object { $_ -match '^\s*console\s*=\s*"(.*)"' } | ForEach-Object { $Matches[1] } | Select-Object -First 1)
if (-not $console) { $console = 'series-x' }

# As the launcher does: no LARP_* of the shell reaches the game.
Get-ChildItem Env: | Where-Object { $_.Name -like 'LARP_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
# The launcher's own three (frontier.rs v07_env). The cache is the one the installed 0.8.1 uses.
$env:LARP_CACHE_DIR = Join-Path $env:LOCALAPPDATA 'larp-epoch3-frontier\cache-v06'
$env:LARP_DATA_DIR = Join-Path $root 'data'
$env:MIMALLOC_ALLOW_LARGE_OS_PAGES = '1'
if ($Prewarm) { $env:LARP_PREWARM_TIER = $Prewarm }
if ($NoMods) { $env:LARP_NO_MODS = '1' }

Get-ChildItem Env: | Where-Object { $_.Name -like 'NR_NGX_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
if ($AdapterLog) { $env:NR_D3D12_LOG = '1' } else { Remove-Item Env:NR_D3D12_LOG -ErrorAction SilentlyContinue }
if ($NR -eq 'on') {
    $env:LARP_COMPACT_NR = '1'
    $env:LARP_COMPACT_NR_DIR = if ($EngineDir) { $EngineDir } else { Join-Path $root 'compactnr' }
    if ($Split) { $env:LARP_COMPACT_NR_SPLIT = '1' }
    if ($NoMotion) { $env:LARP_COMPACT_NR_MOTION = '0' }
    if ($FlipMotion) { $env:LARP_COMPACT_NR_MOTION = 'flip' }
    if ($Via -ne 'direct') {
        $env:LARP_COMPACT_NR_ROUTE = $Via
        # The DLL's own log (it appends): one file a start, the one of before kept as .prev.
        $ngxLog = Join-Path $root 'logs\compact_nr_ngx.log'
        New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
        if (Test-Path -LiteralPath $ngxLog) { Move-Item -Force -LiteralPath $ngxLog -Destination "$ngxLog.prev" }
        $env:NR_NGX_LOG = $ngxLog
    }
    if ($Dump) { $env:LARP_COMPACT_NR_DUMP = $Dump }
    if ($DumpEvery -gt 0) { $env:LARP_COMPACT_NR_DUMP_EVERY = "$DumpEvery" }
    if ($DumpCheck) { $env:LARP_COMPACT_NR_DUMP_CHECK = '1' }
    if ($Idle) { $env:LARP_COMPACT_NR_IDLE = '1' }
    if ($Intensity -ne '') { $env:LARP_COMPACT_NR_INTENSITY = $Intensity }
    # Outside a measurement run the intensity can always be changed while the game runs: set-intensity.ps1
    # writes compactnr\intensity.txt. Without that file nothing is changed; it stays from one start to the next.
    if (-not $IntensityFile -and -not $Bench) { $IntensityFile = Join-Path $root 'compactnr\intensity.txt' }
    if ($IntensityFile) { $env:LARP_COMPACT_NR_INTENSITY_FILE = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($IntensityFile) }
    # The same for the switch (set-enabled.ps1 writes compactnr\enabled.txt). The switch is of the session: a file
    # left from before is removed, so the game starts with the network on.
    if (-not $EnabledFile -and -not $Bench) { $EnabledFile = Join-Path $root 'compactnr\enabled.txt' }
    if ($EnabledFile) {
        $EnabledFile = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($EnabledFile)
        Remove-Item -LiteralPath $EnabledFile -ErrorAction SilentlyContinue
        $env:LARP_COMPACT_NR_ENABLED_FILE = $EnabledFile
    }
    if ($LegacyPath) { $env:LARP_COMPACT_NR_PATH = 'legacy' }
    if ($Timing) { $env:LARP_COMPACT_NR_TIMING = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Timing) }
    if ($Seq) {
        # Absolute: the game's working folder is not the caller's.
        $seqDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Seq)
        New-Item -ItemType Directory -Force $seqDir | Out-Null
        # A "go" left from before would start a sequence at the first frame.
        foreach ($name in 'go', 'go.txt') { Remove-Item -LiteralPath (Join-Path $seqDir $name) -ErrorAction SilentlyContinue }
        $env:LARP_COMPACT_NR_SEQ = $seqDir
        if ($SeqFrames -gt 0) { $env:LARP_COMPACT_NR_SEQ_FRAMES = "$SeqFrames" }
        if ($SeqAt -gt 0) { $env:LARP_COMPACT_NR_SEQ_AT = "$SeqAt" }
        New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
        Set-Content -LiteralPath (Join-Path $root 'logs\compactnr-seq.dir') -Value $seqDir
    }
}
if ($Capture) {
    $captureDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Capture)
    New-Item -ItemType Directory -Force $captureDir | Out-Null
    Remove-Item -LiteralPath (Join-Path $captureDir 'now') -ErrorAction SilentlyContinue
    $env:LARP_CAPTURE = $captureDir
}
# Outside a bench run: the user's settings, with frame generation off (LARP_FRAME_GENERATION wins over lmb.toml).
if ($NoFrameGen -and -not $Bench) { $env:LARP_FRAME_GENERATION = 'off' }
if ($Bench) {
    $env:LARP_INPUT_SCRIPT = if ($InputScript) { $InputScript } else { Join-Path $tools 'input-script.txt' }
    $env:LARP_INPUT_MIX = '1'
    if (-not $NoRoute) { $env:LARP_BENCH_ROUTE = if ($Route) { $Route } else { Join-Path $tools 'route-short.txt' } }
    $env:LARP_RESOLUTION = '1920x1080'
    $env:LARP_UPSCALER = 'dlss'
    $env:LARP_UPSCALER_SCALE = $Scale
    $env:LARP_FRAME_GENERATION = $FrameGen
    if ($FrameGen -ne 'off') { $env:LARP_FRAME_GENERATOR = 'dlss'; $env:LARP_FG_BACKEND = 'streamline' }
    $env:LARP_REFLEX = 'off'
    $env:LARP_VSYNC = '0'
    $env:LARP_FRAME_RATE = '300'
    $env:LARP_MAX_REFRESH = '0'
    # The user's settings, with the frame-rate cap lifted, in a file of the run (the settings file is not touched).
    New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
    $config = Join-Path $root 'logs\lmb-bench.toml'
    (Get-Content -LiteralPath $settings) -replace '^\s*frame_rate\s*=.*$', 'frame_rate = 300' | Set-Content -LiteralPath $config -Encoding ASCII
}
$logs = Join-Path $root 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
foreach ($name in 'play.log', 'play.log.err') {
    $file = Join-Path $logs $name
    if (Test-Path -LiteralPath $file) { Move-Item -Force -LiteralPath $file -Destination "$file.prev" }
}
$argv = @('run', "`"$title`"", '--execute', '--console', $console, '--config', "`"$config`"", '--progress-file', "`"$(Join-Path $logs 'prewarm-progress.json')`"", '--')
$game = Start-Process -FilePath (Join-Path $root "bin\$Exe") -ArgumentList $argv -WorkingDirectory $root -PassThru `
    -RedirectStandardOutput (Join-Path $logs 'play.log') -RedirectStandardError (Join-Path $logs 'play.log.err')
Set-Content -LiteralPath (Join-Path $logs 'compactnr-run.pid') -Value $game.Id
if ($Priority) { $game.PriorityClass = $Priority }
Write-Host "$Exe started (process $($game.Id)); compact NR $NR$(if ($NR -eq 'on') { " via $Via" }); logs: $logs\play.log.err"
if ($Wait) { $game.WaitForExit(); Write-Host "larp.exe ended with $($game.ExitCode)" }
