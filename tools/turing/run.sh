#!/bin/sh
# A command under the Turing stand-in:  sh tools/turing/run.sh <command ...>
# e.g. AB_W=1216 AB_H=704 sh tools/turing/run.sh .venv/Scripts/python.exe tools/bench/ab.py --fps 0,60 40 a.dll "b.dll@NR_X=1"
# NR_TURING=0 in front: the same without the stand-in. Makes the SM75-only DLL start on this card.
D="$(cd "$(dirname "$0")" && pwd)"; O="$(cd "$D/../.." && pwd)/native/out"
export PYTHONPATH="$(cygpath -w "$D")" NR_TURING_DLL="$(cygpath -w "$O/standin.dll")" NR_ALLOW_NEWER_SM=1
export NR_TURING_REGS="${NR_TURING_REGS:-$(cygpath -w "$O/exp/regs.txt")}" NR_PLAN="${NR_PLAN:-0}"
exec "$@"
