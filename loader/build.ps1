# Builds the loader: the file a host loads by itself and that runs the network in it, without a change to the host.
#   build.ps1        out\dlss5-loader.dll. It looks for the network in compact-nr.dll beside itself, else in nvngx_dlssnr.dll
#                    out\dlss5-probe.dll: the same watching without the network, for a host not known yet
#                    out\mini_host.exe, _nvngx.dll: a test program that presents as LarpMoreBetter does, and the
#                    stand-in for NVIDIA's core that it calls (test\)
$ErrorActionPreference = 'Stop'
$installer = Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $installer -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ Build Tools were not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$src = Join-Path $PSScriptRoot 'src'
$out = Join-Path $PSScriptRoot 'out'
$obj = Join-Path $out 'obj'
New-Item -ItemType Directory -Force $obj | Out-Null
# No library of Direct3D is linked: d3d12.dll must not be loaded before the host chooses its version.
$sources = ('main', 'host', 'network', 'settings', 'panel', 'diag', 'hook', 'slots', 'log' | ForEach-Object { "`"$src\$_.cpp`"" }) -join ' '
$minhook = Join-Path (Split-Path $PSScriptRoot -Parent) 'vendor\minhook\src'
$mh = Join-Path $obj 'minhook'
New-Item -ItemType Directory -Force $mh | Out-Null
$mhc = ('cl /nologo /O2 /MT /W3 /c "{0}\buffer.c" "{0}\hook.c" "{0}\trampoline.c" "{0}\hde\hde64.c" /Fo"{1}\\"' -f $minhook, $mh)
$sources += " `"$mh\*.obj`""
$probe = Join-Path $obj 'probe'
New-Item -ItemType Directory -Force $probe | Out-Null
$flags = '/nologo /O2 /EHsc /MT /W3 /std:c++17 /LD /DUNICODE /D_UNICODE'
$cl = "cl $flags $sources /Fo`"$obj\\`" /Fe`"$out\dlss5-loader.dll`" /link /IMPLIB:`"$obj\loader.lib`" dxguid.lib user32.lib gdi32.lib"
$watch = "cl $flags /DNR_WATCH_ONLY $sources /Fo`"$probe\\`" /Fe`"$out\dlss5-probe.dll`" /link /IMPLIB:`"$probe\loader.lib`" dxguid.lib user32.lib gdi32.lib"
$fake = "cl /nologo /O2 /MT /W3 /LD `"$PSScriptRoot\test\fake_ngx.cpp`" /Fo`"$obj\\`" /Fe`"$out\_nvngx.dll`" /link /IMPLIB:`"$obj\fake.lib`""
$test = "cl /nologo /O2 /EHsc /MT /W3 /std:c++17 /DUNICODE /D_UNICODE `"$PSScriptRoot\test\mini_host.cpp`" /Fo`"$obj\\`" /Fe`"$out\mini_host.exe`" /link d3d12.lib dxgi.lib dxguid.lib d3dcompiler.lib user32.lib delayimp.lib /DELAYLOAD:d3d12.dll"
& cmd.exe /d /c "`"$vcvars`" >nul 2>&1 && $mhc 2>&1 && $cl 2>&1 && $watch 2>&1 && $fake 2>&1 && $test 2>&1"
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }
Get-ChildItem $out -File | Where-Object { $_.Extension -in '.dll', '.exe' } | Select-Object Name, Length, LastWriteTime
