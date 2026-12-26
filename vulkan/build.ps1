# Builds the Vulkan backend: the shaders (vulkan\shaders.py) and out\nr_vulkan.dll, the backend alone, with the entries of
# src\api.h (pictures in host memory) and the Direct3D 12 adapter of native\vodka_bridge.h. No CUDA, no Vulkan SDK.
#
#   build.ps1 [-Tools <folder with glslang and Vulkan-Headers>] [-Python <python.exe>] [-Native <folder with nr.h>]
#
# -Tools defaults to third_party\open-dlss\tools of the main working tree (REFERENCES R1, its fetch_tools.ps1). -Native: where the
# author's nr.h lies (native\ of the main tree). The SPIR-V validator and optimiser are used when NR_SPIRV_TOOLS names their folder.
#   build.ps1 -Objects <folder>   only the shaders and the objects, for a link elsewhere: with route.cpp choosing between this
#                                 backend and the CUDA engine by adapter (ngx\build.ps1 -OneFile). -Weights as there: the model
#                                 inside, out\nr_vulkan_model.dll.
#   build.ps1 -CardTest -Weights <file>   out\vulkan_card_test.exe, the testers' program (test\card_test.cpp), the model inside it.
param([string]$Tools = '', [string]$Python = '', [string]$Native = '', [string]$Objects = '', [string]$Weights = '', [switch]$CardTest)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$repo = Split-Path $root -Parent
$main = Split-Path (& git -C $repo rev-parse --path-format=absolute --git-common-dir) -Parent
if (!$Tools) { $Tools = Join-Path $main 'third_party\open-dlss\tools' }
if (!$Native) { $Native = Join-Path $main 'native' }
if (!$Python) { $Python = Join-Path $main '.venv\Scripts\python.exe'; if (!(Test-Path $Python)) { $Python = 'python' } }
$out = Join-Path $root 'out'
$obj = Join-Path $out 'obj'
New-Item -ItemType Directory -Force $obj | Out-Null
$shader = @("$root\shaders.py", '--out', $out, '--glslang', "$Tools\glslang\bin\glslang.exe")
if ($env:NR_SPIRV_TOOLS) { $shader += @('--spirv-val', "$env:NR_SPIRV_TOOLS\spirv-val.exe") }
& $Python @shader
if ($LASTEXITCODE) { throw 'the shaders do not compile' }
# nr.h alone, not the author's whole folder: the tracked files of native\ come from this tree.
Copy-Item -LiteralPath (Join-Path $Native 'nr.h') -Destination (Join-Path $repo 'native\nr.h') -Force -ErrorAction SilentlyContinue
Copy-Item -LiteralPath (Join-Path $Native 'vodka_bridge.h') -Destination (Join-Path $repo 'native\vodka_bridge.h') -Force -ErrorAction SilentlyContinue
$installer = Join-Path "${env:ProgramFiles(x86)}" 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $installer -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio C++ Build Tools were not found' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$sources = (Get-ChildItem "$root\src\*.cpp" | ForEach-Object { "`"$($_.FullName)`"" }) -join ' '
$flags = "/nologo /MP3 /O2 /EHsc /MT /W3 /std:c++17 /D_CRT_SECURE_NO_WARNINGS /DUNICODE /D_UNICODE /DNR_BUILD /I`"$Tools\Vulkan-Headers\include`""
$vulkan = "$out\nr_vulkan.dll"
if ($Objects) {
    New-Item -ItemType Directory -Force $Objects | Out-Null
    $work = "cl $flags /c /DNR_WITH_CUDA $sources /Fo`"$Objects\\`""
} else {
    $work = ''
    $res = ''
    if ($Weights) {
        $rc = Join-Path $obj 'weights.rc'
        Set-Content -LiteralPath $rc -Encoding ascii -Value "NR_MODEL RCDATA `"$((Resolve-Path -LiteralPath $Weights).Path -replace '\\', '/')`""
        $res = "`"$obj\weights.res`""
        $vulkan = "$out\nr_vulkan_model.dll"
        $work = "rc /nologo /fo $res `"$rc`" 2>&1 && "
    }
    if ($CardTest) {
        $vulkan = "$out\vulkan_card_test.exe"
        $exe = Join-Path $obj 'card_test'
        New-Item -ItemType Directory -Force $exe | Out-Null
        $work += "cl $flags $sources `"$root\test\card_test.cpp`" $res /Fo`"$exe\\`" /Fe`"$vulkan`" /link /IMPLIB:`"$exe\card_test.lib`" d3d12.lib dxgi.lib dxguid.lib"
    } else { $work += "cl $flags /LD $sources $res /Fo`"$obj\\`" /Fe`"$vulkan`" /link /IMPLIB:`"$obj\nr_vulkan.lib`" d3d12.lib dxgi.lib dxguid.lib" }
}
& cmd.exe /d /c "`"$vcvars`" >nul 2>&1 && $work 2>&1"
if ($LASTEXITCODE) { throw "build failed ($LASTEXITCODE)" }
if (!$Objects) { Get-Item $vulkan | Select-Object Name, Length, LastWriteTime }
