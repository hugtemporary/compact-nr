# Builds our nvngx_dlssnr.dll and out\test_host.exe with the Visual Studio toolchain native\build.ps1 uses.
#
#   build.ps1              out\nvngx_dlssnr.dll, the two-file arrangement: the DLL binds the engine (compact_nr.dll) at
#                          run time. No CUDA toolkit is needed.
#   build.ps1 -OneFile     out\onefile\nvngx_dlssnr.dll: the engine and the NGX exports in one DLL, static CUDA runtime,
#                          no cuBLAS, nothing beside it but the weights. Needs the CUDA toolkit (CUDA_PATH): the engine
#                          is compiled by native\build.ps1 (compile.cmd), which also makes the link, from the engine's
#                          objects and this layer's. It exports the 55 NGX names (same ordinals) and the engine's own
#                          nr_* and nr_d3d12_* entries.
#     -Relink              with -OneFile: no engine compile, the objects of the last -OneFile build are linked again
#                          (after a change in ngx\src only; seconds instead of minutes).
#     -Sm75Only            with -OneFile: the SM75-only engine inside (native\build.ps1 -Sm75Only), for an RTX 20 alone:
#                          out\onefile_sm75\nvngx_dlssnr.dll, beside the other one and not in its place.
#     -Weights <file>      with -OneFile: the model inside the DLL (DECISIONS D49): that weight file and, when they lie
#                          beside it, its .qcal, .gcal and .i8cal are linked in as resources, and the DLL needs nothing beside
#                          it: out\onefile_model\nvngx_dlssnr.dll (with -Sm75Only: out\onefile_model_sm75\). The engine's
#                          objects are those of the build without -Weights, so "-Weights <file> -Relink" after it takes
#                          seconds. A weight file beside the DLL still wins over the one inside (native\embed.cuh).
#     -NoVulkan            with -OneFile: without the Vulkan backend (vulkan\, DECISIONS D54). By default it is inside, and
#                          serves every adapter that is not NVIDIA's (vulkan\src\route.cpp); an RTX 20 build leaves it out. It
#                          needs glslang and the Vulkan headers (vulkan\build.ps1). The engine's Direct3D adapter is compiled
#                          under other names then (nr_cuda_d3d12_*), so "-Relink" wants objects made with the same choice.
# NR_DEV_ARCH and NR_EXTRA in the environment reach compile.cmd as they do for native\build.ps1.
param([switch]$OneFile, [switch]$Relink, [switch]$Sm75Only, [string]$Weights = '', [switch]$NoVulkan)
$ErrorActionPreference = 'Stop'
if ($Sm75Only) { $NoVulkan = $true }
$installer = Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $installer -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ Build Tools were not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$root = $PSScriptRoot
$native = Join-Path (Split-Path $root -Parent) 'native'
$out = Join-Path $root 'out'
$kind = 'onefile'
if ($Sm75Only) { $kind = 'onefile_sm75' }
$engineKind = $kind
if ($Weights) {
    if (!$OneFile) { throw '-Weights goes with -OneFile' }
    $Weights = (Resolve-Path -LiteralPath $Weights).Path
    $kind = $kind -replace '^onefile', 'onefile_model'
}
if ($OneFile) { $out = Join-Path $out $kind }
$obj = Join-Path $out 'obj'
New-Item -ItemType Directory -Force $obj | Out-Null
# /EHa: a structured exception that crosses this layer's frames releases their locks and references (common.h).
$flags = '/nologo /O2 /EHa /MT /W3 /std:c++17 /DUNICODE /D_UNICODE'
$libs = 'd3d12.lib dxgi.lib dxguid.lib'
$sources = "`"$root\src\common.cpp`" `"$root\src\feature.cpp`" `"$root\src\selftune.cpp`" `"$root\src\exports.cpp`""
$res = "rc /nologo /fo `"$obj\version.res`" `"$root\src\version.rc`""
$test = "cl /nologo /O2 /EHsc /MT /W3 /std:c++17 /DUNICODE /D_UNICODE `"$root\test\test_host.cpp`" /Fo`"$obj\\`" /Fe`"$(Join-Path $root 'out')\test_host.exe`" /link $libs"
if ($OneFile) {
    if (!$env:CUDA_PATH) { throw 'CUDA_PATH must point at the CUDA Toolkit' }
    if (!(Test-Path -LiteralPath (Join-Path $native 'build.ps1'))) { throw "the engine's sources are expected in $native" }
    # This layer's objects, with the engine's entries called directly (NR_ONE_FILE).
    if (!$NoVulkan) { $flags += ' /DNR_WITH_VULKAN' }
    $dll = "cl $flags /c /DNR_ONE_FILE /DNR_BUILD /I`"$native`" $sources /Fo`"$obj\\`""
} else {
    $dll = "cl $flags /LD $sources /Fo`"$obj\\`" /Fe`"$out\nvngx_dlssnr.dll`" /link /DEF:`"$root\src\nvngx_dlssnr.def`" /IMPLIB:`"$obj\nvngx_dlssnr.lib`" `"$obj\version.res`" $libs"
}
if ($Weights) {
    # The model as resources of type RCDATA; rc reads the files at compile time, by paths with forward slashes.
    $lines = @("NR_MODEL RCDATA `"$($Weights -replace '\\', '/')`"")
    foreach ($part in @(@('.qcal', 'NR_QCAL'), @('.gcal', 'NR_GCAL'), @('.i8cal', 'NR_I8CAL'))) {
        if (Test-Path -LiteralPath ($Weights + $part[0])) { $lines += "$($part[1]) RCDATA `"$(($Weights + $part[0]) -replace '\\', '/')`"" }
    }
    Set-Content -LiteralPath (Join-Path $obj 'weights.rc') -Value $lines -Encoding ascii
    $res = "$res 2>&1 && rc /nologo /fo `"$obj\weights.res`" `"$obj\weights.rc`""
}
$what = "$res 2>&1 && $dll 2>&1 && $test 2>&1"
& cmd.exe /d /c "`"$vcvars`" >nul 2>&1 && $what"
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }
if ($OneFile) {
    # The link is compile.cmd's, which runs in native\: this folder as seen from there, so that no path needs quotes.
    $here = '..\' + (Split-Path $root -Leaf) + "\out\$kind\obj"
    $def = '..\' + (Split-Path $root -Leaf) + '\src\nvngx_dlssnr.def'
    $link = "$here\common.obj $here\feature.obj $here\selftune.obj $here\exports.obj $here\version.res -Xlinker /DEF:$def -ldxguid"
    if ($Weights) { $link = "$here\weights.res $link" }
    $objects = "out\obj\$engineKind"
    $name = 'nvngx_dlssnr.dll'
    $extra = $env:NR_EXTRA
    if (!$NoVulkan) {
        & (Join-Path (Split-Path $root -Parent) 'vulkan\build.ps1') -Objects (Join-Path $obj 'vulkan') -Native $native
        $link = ((Get-ChildItem (Join-Path (Split-Path $root -Parent) 'vulkan\src\*.cpp') | ForEach-Object { "$here\vulkan\$($_.BaseName).obj" }) -join ' ') + " $link"
        $entries = 'abi', 'features', 'error', 'create', 'destroy', 'input_fence', 'output_fence', 'record_input', 'enqueue', 'record_output', 'record_input_copies',
                   'record_output_copy', 'set_intensity', 'set_params', 'buffer', 'engine_time', 'path',
                   'create_plan', 'tune_card', 'tune_plan', 'tune_start', 'tune_make', 'tune_drop', 'tune_stop', 'tune_enqueue', 'tune_times', 'tune_checked'
        $env:NR_EXTRA = "$extra " + (($entries | ForEach-Object { "-Dnr_d3d12_$_=nr_cuda_d3d12_$_" }) -join ' ')
    }
    try { & (Join-Path $native 'build.ps1') -Out $name -NoCublas -Objects $objects -Link $link -Relink:$Relink -Sm75Only:$Sm75Only }
    finally { $env:NR_EXTRA = $extra }
    $built = Join-Path $native "out\$name"
    if (!(Test-Path -LiteralPath $built)) { throw "the link left no $built" }
    Move-Item -LiteralPath $built -Destination (Join-Path $out $name) -Force
    foreach ($extra in 'nvngx_dlssnr.lib', 'nvngx_dlssnr.exp') {
        Remove-Item -LiteralPath (Join-Path $native "out\$extra") -ErrorAction SilentlyContinue
    }
}
Get-Item (Join-Path $out 'nvngx_dlssnr.dll'), (Join-Path $root 'out\test_host.exe') | Select-Object Name, Length, LastWriteTime
