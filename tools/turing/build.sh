#!/bin/sh
# The Turing stand-in:  sh tools/turing/build.sh   writes native/out/standin.dll (standin.cpp, MinHook). Needs CUDA_PATH.
set -e
cd "$(dirname "$0")/../.."; mkdir -p native/out native/build/turing
cat > native/build/turing/cc.cmd <<'CMD'
@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul || call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /MT /W3 /std:c++17 /D_CRT_SECURE_NO_WARNINGS /LD tools\turing\standin.cpp vendor\minhook\src\hook.c vendor\minhook\src\buffer.c vendor\minhook\src\trampoline.c vendor\minhook\src\hde\hde64.c /Ivendor\minhook\include /I"%CUDA_PATH%\include" /Fonative\build\turing\ /Fenative\out\standin.dll /link /IMPLIB:native\build\turing\standin.lib "%CUDA_PATH%\lib\x64\cuda.lib"
CMD
cmd //c 'native\build\turing\cc.cmd'
