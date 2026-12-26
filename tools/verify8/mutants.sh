#!/bin/sh
# Shows that verify8 still sees mistakes: builds it against copies of flow.cuh with one mistake each and expects every one
# of them to be reported.  sh tools/verify8/mutants.sh <dll> [<W> <H>]   (from the tree's root, about a minute; takes the
# card's lock itself, once per mistake). A line "not in flow.cuh" means the text to change has moved: fix the list here.
D="${1:?an engine DLL}"; W="${2:-1920}"; H="${3:-1080}"; T="$(cd "$(dirname "$0")" && pwd)"; P="${PYTHON:-.venv/Scripts/python.exe}"
bad=0
try() {   # name, text, replacement
  "$P" -c "
import sys
a, b, old, new = sys.argv[1:]
s = open(a, 'rb').read(); old = old.encode()
if s.count(old) != 1: sys.exit(1)
open(b, 'wb').write(s.replace(old, new.encode()))" "$T/../../native/flow.cuh" "$T/mutant.cuh" "$2" "$3" || { echo "$1: not in flow.cuh"; bad=1; return; }
  sh "$T/build.sh" "$T/mutant.cuh" mutant > "$T/mutant.txt" 2>&1 || { echo "$1: does not build"; cat "$T/mutant.txt"; bad=1; return; }
  NR_LOG=0 sh "$T/../gpu.sh" "$T/mutant.exe" "$D" "$W" "$H" > "$T/mutant.txt" 2>&1
  n=$(sed -n 's/.* \([0-9]*\) conflicts$/\1/p' "$T/mutant.txt" | awk '{ s += $1 } END { print s + 0 }'); m=$(grep -c "up field is not where" "$T/mutant.txt")
  if grep -q "CONFLICTS FOUND" "$T/mutant.txt"; then echo "$1: seen ($n conflicts, $m misplaced fields)"; else echo "$1: NOT SEEN"; tail -3 "$T/mutant.txt"; bad=1; fi
}
try "window pairs, halo of the merge"      "k.in == 3 ? r1 / 2 + 1 : 2 * r1; break;" "k.in == 3 ? r1 / 2 - 1 : 2 * r1; break;"
try "window pairs, 2x2 pooling"            "k.in == 3 ? r1 / 2 + 1 : 2 * r1; break;" "k.in == 3 ? r1 / 2 + 1 : 2 * r1 - 8; break;"
try "depthwise, row below"                 "case DEPTHWISE: rows = r1 + 2; break;"   "case DEPTHWISE: rows = r1 - 1; break;"
try "duo32_e4 and the head, low rows"      "rows = ((r1 + k.reach - 2) >> 1) + 2; break;" "rows = ((r1 + k.reach - 2) >> 1) - 1; break;"
try "duo32_e4, reach upwards"              "std::max(0, (r0 - k.reach) * (before.height / k.height))" "std::max(0, (r0 + 40) * (before.height / k.height))"
try "first32_e4, row below"                "case LIFT: rows = r1 + 1; break;"        "case LIFT: rows = r1 - 1; break;"
try "one value field for all levels"       "out += value_at;"                         "out += 0;"
try "the texture's shift"                  "range.res.linear.devPtr) + shift,"       "range.res.linear.devPtr),"
rm -f "$T/mutant.cuh" "$T/mutant.exe" "$T/mutant.txt"
[ $bad -eq 0 ] && echo "every mistake seen"; exit $bad
