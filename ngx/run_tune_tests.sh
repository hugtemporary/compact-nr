#!/bin/sh
# The search inside the DLL (ngx/src/selftune.h, NR_SELFTUNE) with the long-running test host (ngx/test/tune_host.cpp), on the
# one-file DLL. Takes the card's lock itself, once per run. Results are kept in out/tune/store, never in %LOCALAPPDATA%.
#   sh ngx/run_tune_tests.sh [groups]     default: ref same find stored bad stop ends faults fp16 room
#   ref     without the search: the pictures' hashes the other runs are compared with, and the host's times
#   same    the search over the list, 60 frames a second: every picture the one of `ref`, no plan that is not better
#   find    a slower default (NR_FLOW=0): the search must find its way out, serve and keep it, every picture the same
#   stored  what `find` kept: served from the start; then as if found by another DLL: tried again and not trusted
#   bad     stored files that are cut, garbage, huge, with refused switches, a folder in the file's place: creation goes on
#   stop    the file STOP: no search, no stored plan
#   ends    released and made again while an engine is being made; released; the device removed; each at several moments
#   faults  the candidate's creation fails (error, access violation), an access violation in a candidate's frame
#   fp16    `find` on the FP16 path (NR_FP16=1, the bands of its graph off at first), 30 frames a second
#   room    a margin no card has: no second engine is made. 120 frames a second: no room for a check, no engine either
# TUNE_LOCK: the command that takes the lock (default: sh <main tree>/tools/gpu.sh); "env" where the caller holds it already. TUNE_DLL, TUNE_WEIGHTS, TUNE_SEQ: other files.
HERE="$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; })"
MAIN="$(dirname "$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)")"
LOCK=${TUNE_LOCK:-sh $MAIN/tools/gpu.sh}
DLL=${TUNE_DLL:-$HERE/out/onefile/nvngx_dlssnr.dll}
W=${TUNE_WEIGHTS:-$HERE/../native/out/model_dwconv.fp16}
SEQ=${TUNE_SEQ:-$HERE/../native/out/seq/seq-004102}
D=$HERE/out/tune; S=$D/store; mkdir -p "$D"
GROUPS_=${*:-ref same find stored bad stop ends faults fp16 room}

# go <name> <seconds> <variables> <host arguments...>
go() {
    n=$1; limit=$2; vars=$3; shift 3
    rm -f "$D/$n.log" "$D/$n.engine.log"
    $LOCK timeout -k 5 "$limit" env NR_SELFTUNE_STORE="$S" NR_NGX_LOG="$D/$n.log" NR_LOG="$D/$n.engine.log" $vars \
        "$HERE/out/tune_host.exe" --dll "$DLL" --weights "$W" --seq "$SEQ" "$@" > "$D/$n.txt" 2>&1
    echo "exit $?" >> "$D/$n.txt"
    printf '%-22s %s | %s\n' "$n" "$(grep -E '^(PASS|DIFFERENT|FAILED)' "$D/$n.txt" | tail -1)" "$(tail -1 "$D/$n.txt")" | tee -a "$D/summary.txt"
}
# want <name> <pattern>: a line of the layer's log that must be there;  deny: one that must not
want() { grep -q "$2" "$D/$1.log" && echo "    said: $2" || echo "    MISSING in $1: $2" | tee -a "$D/summary.txt"; }
deny() { grep -q "$2" "$D/$1.log" && echo "    UNWANTED in $1: $2" | tee -a "$D/summary.txt" || echo "    not said: $2"; }
plan() { ls "$S"/*.plan 2>/dev/null | head -1; }
: > "$D/summary.txt"
FAST="NR_SELFTUNE_PAIRS=24 NR_SELFTUNE_WAIT=60"
for g in $GROUPS_; do case $g in
ref)
    go ref 100 "" --frames ${TUNE_REF:-5400} --fps 60 --hashes "$D/ref.bin"
    go ref_list 40 "" --frames 1200 --fps 60 --mode list ;;
same)
    rm -rf "$S"
    go same 200 "NR_SELFTUNE=1 NR_SELFTUNE_PAIRS=48" --frames 9600 --fps 60 --until-done --compare "$D/ref.bin"
    want same "finished; plan" ; grep "self-tuning" "$D/same.log" ;;
find)
    rm -rf "$S"
    go find 100 "NR_SELFTUNE=1 $FAST NR_SELFTUNE_DEFAULT=NR_FLOW=0 NR_SELFTUNE_PLANS=NR_FLOW=6;NR_LEVEL=0" --frames 5400 --fps 60 --until-done --compare "$D/ref.bin"
    want find "from here on NR_FLOW=6 serves"; want find "finished; plan: NR_FLOW=6"; cp "$(plan)" "$D/found.plan"; grep "self-tuning" "$D/find.log" ;;
stored)
    go stored 40 "NR_SELFTUNE=1 $FAST" --frames 300 --fps 60 --compare "$D/ref.bin"
    want stored "finished in an earlier run; plan: NR_FLOW=6"; grep -h "switches:" "$D/stored.engine.log" | cut -c1-200
    # Found by another DLL: the same text with another mark and a right checksum.
    python - "$(plan)" <<'PY'
import sys
p = sys.argv[1]; t = open(p, "rb").read().decode()
t = t[:t.rindex("checksum = ")].replace("dll = ", "dll = f")
h = 2166136261
for c in t.encode(): h = ((h ^ c) * 16777619) & 0xffffffff
open(p, "wb").write((t + "checksum = %08x\n" % h).encode())
PY
    go stale 100 "NR_SELFTUNE=1 $FAST NR_SELFTUNE_PLANS=NR_LEVEL=0" --frames 5400 --fps 60 --until-done --compare "$D/ref.bin"
    want stale "tried again, not trusted"; want stale "NR_FLOW=6: "; grep "self-tuning" "$D/stale.log" ;;
bad)
    P=$(plan); [ -n "$P" ] || { echo "bad: run find first"; continue; }
    head -c 120 "$D/found.plan" > "$P"; go bad_cut 30 "NR_SELFTUNE=1" --frames 60 --compare "$D/ref.bin"; want bad_cut "not whole"
    head -c 70000 "$DLL" > "$P"; go bad_garbage 30 "NR_SELFTUNE=1" --frames 60 --compare "$D/ref.bin"; want bad_garbage "not whole"
    : > "$P"; go bad_empty 30 "NR_SELFTUNE=1" --frames 60 --compare "$D/ref.bin"
    python - "$D/found.plan" "$P" <<'PY'
import sys
t = open(sys.argv[1], "rb").read().decode()
t = t[:t.rindex("checksum = ")] + "NR_PADDING=small\nNR_FLOW=99\nNR_EDGE=8\n[1920x\n=\nNR_\n"
h = 2166136261
for c in t.encode(): h = ((h ^ c) * 16777619) & 0xffffffff
open(sys.argv[2], "wb").write((t + "checksum = %08x\n" % h).encode())
PY
    go bad_switches 30 "NR_SELFTUNE=1" --frames 60 --compare "$D/ref.bin"; grep -h "refused:" "$D/bad_switches.engine.log" | sed 's/.*refused/    refused/' | head -1
    rm -f "$P"; mkdir "$P"; go bad_folder 30 "NR_SELFTUNE=1" --frames 60 --compare "$D/ref.bin"; rmdir "$P"
    echo x > "$D/afile"; S0=$S; S="$D/afile"; go bad_store 30 "NR_SELFTUNE=1" --frames 200 --compare "$D/ref.bin"; S=$S0 ;;
stop)
    mkdir -p "$S"; cp "$D/found.plan" "$S/$(cd "$S" && ls | grep -m1 '\.log' | sed 's/log$/plan/')"; : > "$S/STOP"
    go stop 30 "NR_SELFTUNE=1 $FAST" --frames 200 --compare "$D/ref.bin"; want stop "STOP is in its folder"
    grep -h "switches:" "$D/stop.engine.log" | grep -c "plan (in memory)"; rm -f "$S/STOP" ;;
ends)
    for at in 70 90 110 200 400; do
        rm -rf "$S"; go again_$at 40 "NR_SELFTUNE=1 $FAST" --frames 700 --fps 60 --again $at; grep Release "$D/again_$at.txt"; done
    for at in 80 130 260; do rm -rf "$S"; go release_$at 30 "NR_SELFTUNE=1 $FAST" --frames $at --fps 60 --compare "$D/ref.bin"; grep Release "$D/release_$at.txt"; done
    for at in 80 130 260; do rm -rf "$S"; go remove_$at 40 "NR_SELFTUNE=1 $FAST" --frames 700 --fps 60 --remove $at; grep Release "$D/remove_$at.txt"; done
    rm -rf "$S"; go list 60 "NR_SELFTUNE=1 $FAST NR_SELFTUNE_DEFAULT=NR_FLOW=0 NR_SELFTUNE_PLANS=NR_FLOW=6" --mode list --frames 2700 --fps 60 --until-done; want list "from here on NR_FLOW=6 serves" ;;
faults)
    rm -rf "$S"; go fault_error 60 "NR_SELFTUNE=1 $FAST NR_NGX_FAULT=tune-error NR_SELFTUNE_PLANS=NR_FLOW=5" --frames 1200 --compare "$D/ref.bin"; want fault_error "the control failed"
    rm -rf "$S"; go fault_av 60 "NR_SELFTUNE=1 $FAST NR_NGX_FAULT=tune-av NR_SELFTUNE_PLANS=NR_FLOW=5" --frames 600 --compare "$D/ref.bin"; want fault_av "kept from the host"
    rm -rf "$S"; go fault_frame 60 "NR_SELFTUNE=1 $FAST NR_NGX_FAULT=tune-frame-av NR_SELFTUNE_PLANS=NR_FLOW=5" --frames 900 --may-pass; want fault_frame "given up"; grep Release "$D/fault_frame.txt" ;;
fp16)
    go ref16 40 "NR_FP16=1" --frames 900 --fps 30 --hashes "$D/ref16.bin"
    rm -rf "$S"
    go fp16 90 "NR_FP16=1 NR_SELFTUNE=1 $FAST NR_SELFTUNE_PAIRS=64 NR_SELFTUNE_DEFAULT=NR_V2_FLOW=0 NR_SELFTUNE_PLANS=NR_V2_FLOW=6" --frames 2600 --fps 30 --until-done --compare "$D/ref16.bin"
    want fp16 "from here on NR_V2_FLOW=6 serves"; grep "self-tuning" "$D/fp16.log" ;;
room)
    rm -rf "$S"; go room 30 "NR_SELFTUNE=1 $FAST NR_SELFTUNE_MARGIN_MB=60000" --frames 400 --compare "$D/ref.bin"; want room "no room"; deny room "engine made"
    rm -rf "$S"; go fps120 30 "NR_SELFTUNE=1 $FAST" --frames 900 --fps 120 --compare "$D/ref.bin"; deny fps120 "engine made" ;;
esac; done
echo "--- summary"; cat "$D/summary.txt"
