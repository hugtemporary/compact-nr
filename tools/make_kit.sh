#!/bin/sh
# The testers' kits (DECISIONS D30, O22):  sh tools/make_kit.sh [pack.zip]            the RTX 20 kit
#                                         sh tools/make_kit.sh --cards [engine.dll]   the kit for any RTX card
#                                         sh tools/make_kit.sh --amd                  the kit for an AMD card
#   RTX 20   native/out/kit_rtx20/ and .zip. Builds the SM75-only DLL (compact_nr_sm75.dll) with every launchable
#            variant of the candidate pack embedded, so that the plan the tuner finds on the card runs with no second
#            build. No weights: the tester has his own. Needs CUDA_PATH; about two minutes.
#            KIT_ENGINE=<dll> in front: takes that SM75-only DLL (built with the pack's variants) and builds nothing.
#   --cards  native/out/kit_cards/ and .zip. Builds nothing: takes the released engine, the one-file DLL with the model
#            inside (default ngx/out/onefile_model/nvngx_dlssnr.dll, made by ngx\build.ps1 -OneFile -Weights), as
#            compact-nr.dll, and adds card_test.py, the one command that runs every step and writes one file. No weights
#            file is needed beside that DLL. The pack's variants are inside it when it was built with NR_PTX_VARIANTS
#            (README, "Build"), as the released one is: a plan that names one the DLL does not have runs the default.
#   --amd    native/out/kit_amd/ and .zip: vulkan_card_test.exe (vulkan\\build.ps1 -CardTest -Weights <byte form of the
#            released weights>, vulkan/out), which holds the model and needs neither Python nor a file beside it, the
#            README and the licence. For AMD cards (DECISIONS D54); it runs on any card with Vulkan 1.3.
# In the folder of the first two: the DLL, card.py, tune_card.py with its three files and the pack, selftest.py, dropin_pack.py, the
# README, and nr-dropin's two notices (its kernels are inside the DLL).
# The pack: tools/ptx/candidates.py makes one (needs ptxas); native/out/pack_rtx20.zip.
# Nothing is sent from here.
set -e
cd "$(dirname "$0")/.."; R="$(pwd)"
PY=.venv/Scripts/python.exe; [ -x "$PY" ] || PY=python
if [ "$1" = "--amd" ]; then
  E=vulkan/out/vulkan_card_test.exe; N=kit_amd; K=native/out/$N
  [ -f "$E" ] || { echo "no $E: vulkan\\build.ps1 -CardTest -Weights <weights>"; exit 2; }
  mkdir -p "$K"; cp "$E" LICENSE "$K/"; cp tools/kit_amd_readme.txt "$K/README.txt"
  $PY -c "import shutil, sys; shutil.make_archive('native/out/' + sys.argv[1], 'zip', 'native/out', sys.argv[1])" $N
  ls -la "$K" native/out/$N.zip | awk '{print $5, $9}'
  exit 0
fi
if [ "$1" = "--cards" ]; then
  N=kit_cards; K=native/out/$N; README=tools/kit_cards_readme.txt; P=native/out/pack_rtx20.zip
  E="${2:-ngx/out/onefile_model/nvngx_dlssnr.dll}"
  [ -f "$E" ] || { echo "no engine at $E: build it with ngx\\build.ps1 -OneFile -Weights <file>, or name it"; exit 2; }
  [ -f "$P" ] || { echo "no pack at $P: make one with tools/ptx/candidates.py"; exit 2; }
  rm -rf "$K"; mkdir -p "$K/licenses/nr-dropin"
  cp "$E" "$K/compact-nr.dll"; cp tools/card_test.py LICENSE "$K/"
else
  N=kit_rtx20; K=native/out/$N; README=tools/kit_readme.txt; P="${1:-native/out/pack_rtx20.zip}"
  [ -f "$P" ] || { echo "no pack at $P: make one with tools/ptx/candidates.py, or name it"; exit 2; }
  if [ -z "$KIT_ENGINE" ]; then
    : "${CUDA_PATH:?set CUDA_PATH to the CUDA Toolkit}"
    V=native/build/kit_variants; rm -rf "$V"
    $PY tools/ptx/pack_variants.py "$P" "$V"
    NR_PTX_VARIANTS="$(cygpath -w "$R/$V")" powershell -NoProfile -ExecutionPolicy Bypass -File native/build.ps1 -Sm75Only -Out kit_sm75.dll
    KIT_ENGINE=native/out/kit_sm75.dll; BUILT=1
  fi
  rm -rf "$K"; mkdir -p "$K/licenses/nr-dropin"
  cp "$KIT_ENGINE" "$K/compact_nr_sm75.dll"
  [ -z "$BUILT" ] || rm -f native/out/kit_sm75.dll native/out/kit_sm75.lib native/out/kit_sm75.exp
fi
cp tools/bench/card.py tools/dropin_pack.py tools/tune_card.py tools/tune_engine.py tools/ptx/tune_ptx.py tools/ptx/cudrv.py \
   tools/selftest.py tools/selftest_expected.txt "$K/"
# The README's table of runs is card.py's own (one line per run there, nowhere else).
$PY - $README "$K/README.txt" <<'PYEOF'
import subprocess, sys
runs = subprocess.run([sys.executable, "tools/bench/card.py", "--list"], capture_output=True, text=True, check=True).stdout.rstrip("\n")
text = open(sys.argv[1], encoding="utf-8").read()
assert "@CARD_RUNS@" in text, sys.argv[1] + " has no @CARD_RUNS@ line"
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(text.replace("@CARD_RUNS@", runs))
PYEOF
cp "$P" "$K/pack.zip"
cp vendor/nr-dropin/LICENSE vendor/nr-dropin/THIRD_PARTY_NOTICES.md "$K/licenses/nr-dropin/"
rm -f native/out/$N.zip
$PY -c "import shutil, sys; shutil.make_archive('native/out/' + sys.argv[1], 'zip', 'native/out', sys.argv[1])" $N
ls -la "$K" native/out/$N.zip | awk '{print $5, $9}'
