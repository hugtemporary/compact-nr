#!/bin/sh
# Runs the test host on a captured sequence. The script takes the GPU lock itself (tools/gpu.sh), four runs to a hold:
# do not wrap it.
#   sh ngx/run_tests.sh [frames] [reference engine dll] [sequence folder] [what]
# what:
#   two      the two-file arrangement, out/nvngx_dlssnr.dll binding the engine DLL: list mode, queue mode, both under
#            the Direct3D 12 debug layer, list mode unpaced (the host faster than the network), the scene-linear smoke
#            run. The runs of before the one-file DLL.
#   one      the one-file DLL, out/onefile/nvngx_dlssnr.dll (engine inside): the same six runs against the reference
#            engine, the model parameters, then the groups below. The default when that DLL is there.
#   alone    the one-file DLL alone in a folder with the weights (hard links), on both routes (NGX and its own
#            nr_d3d12_* exports), with a PATH that holds only the Windows folders.
#   missing  the same folder without the weights: the host gets its picture back (NGX), a refusal with a message
#            (nr_d3d12_create), and the refusal of before with NR_NGX_PASSTHROUGH=0.
#   faults   NR_NGX_FAULT: the engine's creation or a frame made to fail, by an error, a C++ exception and an access
#            violation, on both threads; an engine that never signals its fence; every export with wild arguments.
#   controls the DLSSNR.* look controls (NR_NGX_CONTROLS): not acting without the switch; with it, the pictures of the
#            engine told the same values directly, and of the same values as CompactNR.*. On out/nvngx_dlssnr.dll;
#            controls_one: on the one-file DLL.
#   path     what the DLL says it runs, for a host to read (CompactNR.Running, CompactNR.Path, CompactNR.HalfResolution):
#            FP8, FP16, half resolution, and every rung of the engine's chain (NR_FALLBACK with the forced failures of
#            NR_FAIL_AT): creation that falls to FP16 and to a copy, a frame that fails, frames that fail for good. With
#            out/nvngx_dlssnr.dll there, also the two-file DLL on the reference engine (an engine without nr_d3d12_path
#            is reported as -1, "does not say"). NR_TEST_BEST: the card's best path (1 FP8, the default; 2 FP16).
#   one75    the SM75-only one-file DLL (build.ps1 -OneFile -Sm75Only, out/onefile_sm75/nvngx_dlssnr.dll): the runs of
#            `one` and `alone` and the path it reports, against the SM75-only engine (default reference:
#            native/out/compact_nr_sm75.dll). Every run has NR_ALLOW_NEWER_SM=1, which lets the Turing image start on a
#            newer card and does nothing on an RTX 20.
#   model    the one-file DLL with the model inside (build.ps1 -OneFile -Weights, out/onefile_model/nvngx_dlssnr.dll):
#            alone in a folder with no weight file, on both routes and under the engine's name; then with the weight
#            files beside it, which win over the model inside.
#   all      two, then one with its groups.
#   final    one, alone, missing, path and the short fault group (faults_short): for a second build (the four-image DLL)
#            of sources whose whole fault group has passed on the development build.
# The reference engine (default: the repository's native/out/compact_nr.dll) is what the pictures are compared with,
# driven directly through nr_d3d12_*; the weights are the model_dwconv.fp16 beside it.
# One line whatever the shell: "a && b || c && d" would run both pwd and give two.
HERE="$(cd "$(dirname "$0")" && { pwd -W 2>/dev/null || pwd; })"
# The repository: the one whose tools/gpu.sh guards the card. From a git worktree that is the main working tree, not the
# worktree's own copy of the script (its lock would be another folder, and two jobs would run on the card at once); the
# reference engine and the sequences are the main tree's too. Else the first folder above this one that holds
# tools/gpu.sh (this script also runs from a copy of ngx/).
REPO=""
COMMON_DIR="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
[ -n "$COMMON_DIR" ] && [ -f "$(dirname "$COMMON_DIR")/tools/gpu.sh" ] && REPO="$(cd "$(dirname "$COMMON_DIR")" && { pwd -W 2>/dev/null || pwd; })"
if [ -z "$REPO" ]; then
    REPO="$(dirname "$HERE")"
    while [ ! -f "$REPO/tools/gpu.sh" ] && [ "$REPO" != "$(dirname "$REPO")" ]; do REPO="$(dirname "$REPO")"; done
fi
[ -f "$REPO/tools/gpu.sh" ] || { echo "tools/gpu.sh was not found above $HERE"; exit 2; }
FRAMES=${1:-60}
ENGINE=${2:-$REPO/native/out/compact_nr.dll}
SEQ=${3:-$REPO/native/out/seq/seq-004102}
T="$HERE/out/test_host.exe"
TWO="$HERE/out/nvngx_dlssnr.dll"
ONE="$HERE/out/onefile/nvngx_dlssnr.dll"
W="$(dirname "$ENGINE")/model_dwconv.fp16"
OUT="$HERE/out/run"
WHAT=${4:-}
[ -z "$WHAT" ] && { if [ -f "$ONE" ]; then WHAT=one; else WHAT=two; fi; }
COMMON=""                    # variables of every run
BEST=${NR_TEST_BEST:-1}      # the card's best path with the DLL under test: 1 FP8, 2 FP16
if [ "$WHAT" = one75 ]; then
    ONE="$HERE/out/onefile_sm75/nvngx_dlssnr.dll"
    [ -n "$2" ] || ENGINE="$REPO/native/out/compact_nr_sm75.dll"
    W="$(dirname "$ENGINE")/model_dwconv.fp16"
    COMMON="NR_ALLOW_NEWER_SM=1"
    BEST=2
fi
mkdir -p "$OUT"
SUMMARY="$OUT/summary_$WHAT.txt"
: > "$SUMMARY"

# Every run is short (seconds), and the card is shared: the runs are gathered, four to ONE hold of the lock, so that
# this script waits for the card a few times, not once per run (`run` collects, `hold` executes what was collected).
# A hold of four takes about a minute. No run may keep the card: each has a time limit, after which it is ended
# (exit 124 and no PASS line: a run that hangs is a failed run). What is ended is the test, not the lock's holder
# (tools/gpu.sh), so the lock is given back as usual.
LIMIT=${NR_TEST_LIMIT:-90}   # seconds per run
PER_HOLD=${NR_TEST_BATCH:-4} # runs to a hold: more when many jobs wait for the card and a turn is rare (keep a hold short)
# NR_TEST_LOCK: another command that takes the same lock and runs what follows it (default: sh tools/gpu.sh). Its
# words are split at spaces: no folder with a space in it.
BATCH="$OUT/batch.sh"
: > "$BATCH"; PENDING=0; NAMES=""

# run <name> <command...>: collected for the next hold, with the variables of $ENVV; output in out/run/<name>.txt.
run() {
    name=$1; shift
    {
        printf 'echo "=== %s"\n' "$name"
        printf 'timeout -k 5 %s env %s %s' "$LIMIT" "$COMMON" "$ENVV"
        for a in "$@"; do printf " '%s'" "$a"; done
        printf ' > "%s/%s.txt" 2>&1\n' "$OUT" "$name"
        printf 'echo "exit $?" >> "%s/%s.txt"\n' "$OUT" "$name"
    } >> "$BATCH"
    NAMES="$NAMES $name"
    PENDING=$((PENDING + 1))
    [ "$PENDING" -ge "$PER_HOLD" ] && hold
    return 0
}
hold() {
    [ "$PENDING" -gt 0 ] || return 0
    began=$(date +%s)
    if [ -n "$NR_TEST_LOCK" ]; then $NR_TEST_LOCK sh "$BATCH"; else sh "$REPO/tools/gpu.sh" sh "$BATCH"; fi
    echo "(that hold of the card: about $(( $(date +%s) - began )) s with the wait for it)"
    for name in $NAMES; do
        grep -E "RESULT|PASS|DIFFERENT|FAILED|exit|evaluations|loaded in|CreateFeature\(18\)|nr_d3d12_create through|abuse:|alone:|beside the DLL|not the DLL|outside the Windows" "$OUT/$name.txt"
        printf '%-28s %s\n' "$name" "$(grep -E '^(PASS|DIFFERENT|FAILED)' "$OUT/$name.txt" | tail -1) ($(tail -1 "$OUT/$name.txt"))" >> "$SUMMARY"
    done
    # The three pictures a run with --out writes are for looking at a failure by hand; they are not kept.
    find "$OUT" -name "*.rgba" -delete 2>/dev/null
    : > "$BATCH"; PENDING=0; NAMES=""
}

six() {   # <prefix> <arguments that name the DLL>: the six runs of before
    p=$1; shift
    ENVV="" run ${p}list "$T" "$@" --seq "$SEQ" --frames "$FRAMES" --mode list --out "$OUT"
    ENVV="" run ${p}queue "$T" "$@" --seq "$SEQ" --frames "$FRAMES" --mode queue --out "$OUT"
    ENVV="NR_TEST_DEBUG_LAYER=1" run ${p}list_debug_layer "$T" "$@" --seq "$SEQ" --frames 12 --mode list --out "$OUT/debug"
    ENVV="NR_TEST_DEBUG_LAYER=1" run ${p}queue_debug_layer "$T" "$@" --seq "$SEQ" --frames 12 --mode queue --out "$OUT/debugq"
    ENVV="" run ${p}list_unpaced "$T" "$@" --seq "$SEQ" --frames "$FRAMES" --mode list --pace 0 --no-reference --out "$OUT/unpaced"
    ENVV="NR_NGX_HDR=1" run ${p}hdr_smoke "$T" "$@" --seq "$SEQ" --frames 6 --mode hdr --out "$OUT/hdr"
}

two() {
    six "" --dll "$TWO" --engine "$ENGINE"
    hold
}

# The one-file DLL where it was built, told where the weights are.
one() {
    six one_ --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE"
    ENVV="" run one_model_queue "$T" --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode queue --model
    ENVV="" run one_direct "$T" --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode direct
    hold
}

# A folder with the DLL and, as hard links, the weights with their .qcal and .gcal.
folder() {   # <folder> <with weights: 1 or 0>
    rm -rf "$1"; mkdir -p "$1"
    cp "$ONE" "$1/nvngx_dlssnr.dll" || exit 2
    [ "$2" = 1 ] || return 0
    for f in "$W" "$W.qcal" "$W.gcal"; do
        [ -f "$f" ] || continue
        ln "$f" "$1/$(basename "$f")" || { echo "cannot make a hard link to $f in $1 (another volume?)"; exit 2; }
    done
}
# Only the Windows folders in PATH: nothing of a CUDA toolkit can be found by name.
BARE="PATH=/c/Windows/System32:/c/Windows"

alone() {
    A="$HERE/out/alone"; folder "$A" 1
    ENVV="$BARE" run alone_queue "$T" --onefile --alone --dll "$A/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames "$FRAMES" --mode queue
    ENVV="$BARE" run alone_list "$T" --onefile --alone --dll "$A/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode list
    ENVV="$BARE" run alone_direct "$T" --onefile --alone --dll "$A/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode direct
    # A host that hands no folder at init: the layer's log goes beside the DLL (the census lists it).
    ENVV="$BARE" run alone_no_data_path "$T" --onefile --alone --no-data-path --dll "$A/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 12 --mode queue
    # The same file under the engine's name, for a host whose direct route loads "compact_nr.dll" by name
    # (the patched LarpMoreBetter): alone in a folder with the weights, through its nr_d3d12_* entries.
    E="$HERE/out/asengine"; rm -rf "$E"; mkdir -p "$E"
    cp "$ONE" "$E/compact_nr.dll" || exit 2
    for f in "$W" "$W.qcal" "$W.gcal"; do [ -f "$f" ] && { ln "$f" "$E/$(basename "$f")" || exit 2; }; done
    ENVV="$BARE" run renamed_direct "$T" --onefile --alone --dll "$E/compact_nr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode direct
    hold
}

# The one-file DLL has the engine's chain on by itself (DECISIONS D43), which ends in a copy and not in a refusal: the two
# runs that want the refusal turn it off.
missing() {
    M="$HERE/out/noweights"; folder "$M" 0
    ENVV="$BARE" run missing_queue "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 20 --mode queue --expect passthrough
    ENVV="$BARE" run missing_list "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 20 --mode list --expect passthrough
    ENVV="$BARE NR_TEST_DEBUG_LAYER=1" run missing_queue_debug_layer "$T" --onefile --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 12 --mode queue --expect passthrough
    ENVV="$BARE NR_FALLBACK=0" run missing_direct "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 4 --mode direct --expect create-fails
    ENVV="$BARE NR_FALLBACK=0 NR_NGX_PASSTHROUGH=0" run missing_strict "$T" --onefile --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 4 --mode queue --expect refused
    hold
}

# The DLL with the model inside: nothing beside it; then the files beside it (they are read, not the model inside).
model() {
    ONE="$HERE/out/onefile_model/nvngx_dlssnr.dll"
    M="$HERE/out/modelalone"; folder "$M" 0
    ENVV="$BARE" run model_queue "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames "$FRAMES" --mode queue
    ENVV="$BARE" run model_list "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode list
    ENVV="$BARE" run model_direct "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode direct
    E="$HERE/out/modelasengine"; rm -rf "$E"; mkdir -p "$E"
    cp "$ONE" "$E/compact_nr.dll" || exit 2
    ENVV="$BARE" run model_renamed_direct "$T" --onefile --alone --dll "$E/compact_nr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode direct
    B="$HERE/out/modelbeside"; folder "$B" 1
    ENVV="$BARE" run model_files_beside "$T" --onefile --alone --dll "$B/nvngx_dlssnr.dll" --engine "$ENGINE" --seq "$SEQ" --frames 20 --mode queue
    hold
}

# Every run is held to the engine driven directly with the values that ought to be in effect (--direct), bit for bit.
controls() {   # <arguments that name the DLL>
    TESTED="$*"   # split at spaces below: no folder with a space in it
    said() {   # <name> <variables> <test host arguments...>
        name=$1; ENVV=$2; shift 2
        run "$name" "$T" $TESTED --engine "$ENGINE" --seq "$SEQ" --frames 12 "$@" --out "$OUT/$name"
    }
    ON="NR_NGX_CONTROLS=1"
    LARP="Style=i1,Tone=f0.16,Structure=f0.26,Skin=f0.18,AutoMask=i1"   # LarpMoreBetter's types and values, another style
    FLOATS="Style=f1,Tone=f0.16,Structure=f0.26,Skin=f0.18,AutoMask=f1"
    said controls_off "" --mode queue --controls "0:$LARP"
    said controls_off_zero "NR_NGX_CONTROLS=0" --mode queue --controls "0:$LARP"
    said controls_on "$ON" --mode queue --controls "0:$LARP" --direct "0:$LARP"
    said controls_as_compact "" --mode queue --controls none --compact "0:$FLOATS" --direct "0:$LARP"
    said controls_on_list "$ON" --mode list --controls "0:$LARP" --direct "0:$LARP"
    said controls_on_fp16 "$ON NR_FP16=1" --mode queue --controls "0:$LARP" --direct "0:$LARP"
    said controls_vodka "$ON" --mode queue --strict --controls "0:Style=u0,Tone=f0,Structure=f1,Skin=f-1,AutoMask=u1" --direct "0:Style=f0,Tone=f0"
    # Types: a map that refuses the wrong one, and one that converts.
    said controls_strict_int "$ON" --mode queue --strict --controls "0:$LARP" --direct "0:$LARP"
    said controls_strict_unsigned "$ON" --mode queue --strict --controls "0:Style=u1,Tone=u0,Structure=i2,Skin=i-1,AutoMask=u0" --direct "0:Style=f1,Tone=f0,Structure=f2,AutoMask=f0"
    said controls_strict_float "$ON" --mode queue --strict --controls "0:$FLOATS" --direct "0:$LARP"
    said controls_float "$ON" --mode queue --controls "0:$FLOATS" --direct "0:$LARP"
    # CompactNR.* wins, one by one, with the switch and without it.
    said controls_wins "$ON" --mode queue --controls "0:$LARP" --compact "0:Tone=f0.5,Skin=f1.5" --direct "0:$LARP,Tone=f0.5,Skin=f1.5"
    said controls_wins_off "" --mode queue --controls "0:$LARP" --compact "0:Tone=f0.5" --direct "0:Tone=f0.5"
    # Nothing sent, one sent, nothing usable sent, values outside the ranges.
    said controls_absent "$ON" --mode queue --controls none
    said controls_one "$ON" --mode queue --controls "0:Tone=f0.5" --direct "0:Tone=f0.5"
    said controls_nan "$ON" --mode queue --controls "0:Style=fnan,Tone=fnan,Structure=finf,Skin=fnan,AutoMask=fnan"
    said controls_range "$ON" --mode queue --controls "0:Style=i7,Tone=f-3,Structure=f9,Skin=f-0.5,AutoMask=i5;6:Style=i-4,Tone=f1e30,Structure=f-1,Skin=f99" \
        --direct "0:Style=f2,Tone=f0,Structure=f2,Skin=f-1;6:Style=f0,Tone=f2,Structure=f0,Skin=f2"
    # Changes while frames run, a control that goes away included: they act from their frame on.
    STEPS="0:$LARP;4:Tone=f1,Style=i2;7:Skin=f-1,AutoMask=i0;9:Tone=x,AutoMask=x,Structure=f1.5"
    SAME="0:$LARP;4:Tone=f1,Style=f2;7:Skin=f-1,AutoMask=f0;9:Tone=f1,AutoMask=f1,Structure=f1.5"
    said controls_changes "$ON" --mode queue --controls "$STEPS" --direct "$SAME"
    said controls_changes_list "$ON" --mode list --controls "$STEPS" --direct "$SAME"
    said controls_changes_off "" --mode queue --controls "$STEPS"
    hold
    echo "--- pictures (one hash per run; runs told the same must agree, controls_off is the model as it is)"
    for f in "$OUT"/controls_*.txt; do printf '%-28s %s\n' "$(basename "$f" .txt)" "$(sed -n 's/^RESULT hash.*: //p' "$f")"; done
}

fault() {   # <name> <NR_NGX_FAULT> <more variables> <test host arguments...>
    name=$1; spec=$2; more=$3; shift 3
    ENVV="NR_NGX_FAULT=$spec $more" run "$name" "$T" --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 12 "$@"
}

faults() {
    ENVV="" run abuse_queue "$T" --onefile --abuse --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 12 --mode queue
    # The engine cannot be made: a feature that passes pictures through.
    fault fault_create_error create-error "" --mode queue --expect passthrough
    fault fault_create_throw create-throw "" --mode list --expect passthrough
    fault fault_create_av create-av "" --mode queue --expect passthrough
    fault fault_create_strict create-error "NR_NGX_PASSTHROUGH=0" --mode queue --expect refused
    # The fifth frame cannot run: the four before it are the network's, from there on the picture passes through.
    # In list mode the network's picture is one frame late and the worker fails beside the host: one more of margin.
    fault fault_frame_error_queue frame-error@5 "" --mode queue --ref-frames 4 --pass-from 4
    fault fault_frame_error_list frame-error@5 "" --mode list --ref-frames 4 --pass-from 6
    fault fault_frame_throw_queue frame-throw@5 "" --mode queue --ref-frames 4 --pass-from 4
    fault fault_frame_av_queue frame-av@5 "" --mode queue --ref-frames 4 --pass-from 4
    fault fault_frame_av_list frame-av@5 "" --mode list --ref-frames 4 --pass-from 6
    # An access violation in the evaluate call itself, with the feature's lock held.
    fault fault_evaluate_av_queue evaluate-av@5 "" --mode queue --ref-frames 4 --pass-from 4
    fault fault_evaluate_av_list evaluate-av@5 "" --mode list --ref-frames 3 --pass-from 4
    # The engine never signals its output fence for the fifth frame: the watchdog releases the queue that waits.
    fault fault_stall_queue stall@5 "NR_NGX_WATCHDOG_MS=1500" --mode queue --ref-frames 4 --pass-from 5
    fault fault_stall_list stall@5 "NR_NGX_WATCHDOG_MS=300" --mode list --pace 200 --ref-frames 4 --pass-from 8
    # An access violation while the engine is released: the frames are the network's, the host goes on.
    fault fault_release_av release-av "" --mode queue
    hold
}

# The path the DLL reports. The switches of a run are the process's, so the reference engine, driven directly in the same
# process, takes the same path and fails at the same places: the pictures stay comparable frame by frame.
path() {
    said() {   # <name> <variables> <test host arguments...>
        name=$1; ENVV=$2; shift 2
        run "$name" "$T" --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 12 "$@"
    }
    said path_best "" --mode queue --expect-path "$BEST"
    said path_best_list "" --mode list --expect-path "$BEST"
    said path_fp16 "NR_FP16=1" --mode queue --expect-path 2
    said path_half "NR_RESOLUTION=half" --mode queue --expect-path "$BEST" --expect-half
    said path_no_report "NR_NGX_REPORT=0" --mode queue --expect-path -9 --expect-unsaid
    # The chain on and nothing fails: the best path, the same picture.
    said path_chain "NR_FALLBACK=1" --mode queue --expect-path "$BEST"
    # The first rung cannot be made: FP16 (on a card whose best is FP16 there is no such rung and this run says 0).
    said path_chain_fp16 "NR_FALLBACK=1 NR_FAIL_AT=load:1" --mode queue --expect-path 2
    said path_chain_half "NR_FALLBACK=2 NR_FAIL_AT=memory:1" --mode queue --expect-path "$BEST" --expect-half
    # No rung can be made: the engine copies, the DLL says "not running" and passes the pictures through itself.
    said path_chain_none_queue "NR_FALLBACK=1 NR_FAIL_AT=load" --mode queue --expect passthrough --expect-path 0
    said path_chain_none_list "NR_FALLBACK=1 NR_FAIL_AT=load" --mode list --expect passthrough --expect-path 0
    # One frame fails inside the engine: it comes back as a copy, the path stays.
    said path_frame_queue "NR_FALLBACK=1 NR_FAIL_AT=frame:3" --mode queue --expect-path "$BEST"
    # Every frame from the fourth on fails: three copies by the engine (one frame late in list mode), then the engine
    # leaves its path for good and the DLL passes the pictures through.
    said path_frames_queue "NR_FALLBACK=1 NR_FAIL_AT=frames:4" --mode queue --ref-frames 3 --pass-from 3 --expect-path "$BEST,0"
    said path_frames_list "NR_FALLBACK=1 NR_FAIL_AT=frames:4" --mode list --ref-frames 3 --pass-from 8 --expect-path "$BEST,0"
    # A frame that fails in this layer (not in the engine): not running from there on.
    said path_fault_queue "NR_NGX_FAULT=frame-error@5" --mode queue --ref-frames 4 --pass-from 4 --expect-path "$BEST,0"
    # No weights: no engine.
    M="$HERE/out/noweights"; folder "$M" 0
    ENVV="$BARE" run path_missing "$T" --onefile --alone --dll "$M/nvngx_dlssnr.dll" --seq "$SEQ" --frames 12 --mode queue --expect passthrough --expect-path 0
    # The two-file DLL on the reference engine: -1 when that engine is one of before nr_d3d12_path.
    [ -f "$TWO" ] && ENVV="" run path_two "$T" --dll "$TWO" --engine "$ENGINE" --seq "$SEQ" --frames 12 --mode queue --expect-path "$BEST" --expect-path-old
    hold
}

# The fault runs whose code differs between two builds of the same layer sources only by what the last changes
# touched: the wild arguments (with the list of exports that answered success), the two stalls (the watchdog and the
# release line), one access violation on the worker thread, the fault at release. For a second build of sources whose
# whole fault group has passed on another build.
faults_short() {
    ENVV="" run abuse_queue "$T" --onefile --abuse --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 12 --mode queue
    fault fault_frame_av_list frame-av@5 "" --mode list --ref-frames 4 --pass-from 6
    fault fault_stall_queue stall@5 "NR_NGX_WATCHDOG_MS=1500" --mode queue --ref-frames 4 --pass-from 5
    fault fault_stall_list stall@5 "NR_NGX_WATCHDOG_MS=300" --mode list --pace 200 --ref-frames 4 --pass-from 8
    fault fault_release_av release-av "" --mode queue
    hold
}

case "$WHAT" in
    two) two ;;
    one) one; alone; missing; path; faults ;;
    path) path ;;
    controls) controls --dll "$TWO" ;;
    controls_one) controls --onefile --dll "$ONE" --weights "$W" ;;
    one75)
        one; alone
        ENVV="" run one75_path "$T" --onefile --dll "$ONE" --weights "$W" --engine "$ENGINE" --seq "$SEQ" --frames 12 --mode queue --expect-path "$BEST"
        hold ;;
    alone) alone ;;
    model) model ;;
    missing) missing ;;
    faults) faults ;;
    faults_short) faults_short ;;
    final) one; alone; missing; path; faults_short ;;
    all) two; one; alone; missing; path; faults ;;
    *) echo "unknown group $WHAT"; exit 2 ;;
esac
echo "--- summary ($SUMMARY)"
cat "$SUMMARY"
