#!/bin/sh
# Several comparisons in one hold of the card, under the stand-in:
#   sh tools/turing/batch.sh <list> <out> [<seconds>]     in the background; AB_W, AB_H as ab.py's (1216x704 here)
# <list>: one ab.py line-up a line ("base.dll base.dll@NR_X=1 ..."). NR_TURING=0 in front: without the stand-in.
# ROUNDS (30), FPS (0,120), COMPILE=1 (only the driver's first compile of the DLLs, class "check"), TOOLS (this tree's tools).
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R"
T="${TOOLS:-$R/tools}"; export AB_W="${AB_W:-1216}" AB_H="${AB_H:-704}" LIST="$1" OUT="$2" T R CLASS= HOW="--fps ${FPS:-0,120} ${ROUNDS:-30}"
[ -n "$COMPILE" ] && CLASS=--check HOW=--compile
sh "$T/gpu.sh" $CLASS timeout "${3:-90}" sh -c 'while read -r line; do [ -n "$line" ] || continue
  echo "== $line"; sh "$R/tools/turing/run.sh" "$R/.venv/Scripts/python.exe" "$T/bench/ab.py" $HOW $line 2>&1; done < "$LIST" >> "$OUT"'
echo "rc $?" >> "$OUT"
