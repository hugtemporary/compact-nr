#!/bin/sh
# Builds verify16.exe (host only, ten seconds):  sh tools/verify16/build.sh
# Then, per build and size, with the FP16 path selected:
#   NR_LOG=0 NR_FP16=1 sh tools/gpu.sh tools/verify16/verify16.exe native/out/compact_nr.dll 1920 1080
#   NR_LOG=0 NR_ALLOW_NEWER_SM=1 sh tools/gpu.sh tools/verify16/verify16.exe native/out/compact_nr_sm75.dll 1920 1080
# It must end with "no conflict in any plan". Needs CUDA_PATH and Visual Studio's C++ tools (found with vswhere).
cd "$(dirname "$0")"
: "${CUDA_PATH:?set CUDA_PATH to the CUDA Toolkit}"
cat > _cc.cmd <<X
@echo off
for /f "usebackq delims=" %%i in (\`"%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath\`) do set VS=%%i
call "%VS%\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /std:c++17 /D_CRT_SECURE_NO_WARNINGS /I"%CUDA_PATH%\\include" verify16.cpp /Fe:verify16.exe /link /LIBPATH:"%CUDA_PATH%\\lib\\x64" cuda.lib nvml.lib advapi32.lib
X
cmd //c ".\\_cc.cmd"; rc=$?; rm -f _cc.cmd verify16.obj; exit $rc
