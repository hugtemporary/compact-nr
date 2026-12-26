#!/bin/sh
# Builds the race checker of the V1 graph in bands (host only, ten seconds):
#   sh tools/verify8/build.sh [<flow.cuh> [<name>]]      default: native/flow.cuh, verify8 (.exe)
# Name the flow.cuh the engine DLL was built from: the checker plans with it. Then, per size, from the tree's root:
#   NR_LOG=0 sh tools/gpu.sh tools/verify8/verify8.exe native/out/compact_nr.dll 1920 1080
# It must end with "no conflict in any plan". tools/verify8/mutants.sh shows that it still sees mistakes.
# One build at a time. Needs CUDA_PATH and Visual Studio's C++ tools (found with vswhere).
HERE="$(cd "$(dirname "$0")" && pwd)"
cp "${1:-$HERE/../../native/flow.cuh}" "$HERE/flow_checked.cuh" || exit 1
N="${2:-verify8}"
cd "$HERE" || exit 1
: "${CUDA_PATH:?set CUDA_PATH to the CUDA Toolkit}"
cat > _cc.cmd <<X
@echo off
for /f "usebackq delims=" %%i in (\`"%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath\`) do set VS=%%i
call "%VS%\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /std:c++17 /D_CRT_SECURE_NO_WARNINGS /I"%CUDA_PATH%\\include" verify8.cpp /Fe:$N.exe /link /LIBPATH:"%CUDA_PATH%\\lib\\x64" cuda.lib nvml.lib advapi32.lib
X
cmd //c ".\\_cc.cmd"; rc=$?; rm -f _cc.cmd verify8.obj flow_checked.cuh; exit $rc
