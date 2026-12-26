#!/bin/sh
# Two DLLs (or one DLL with two sets of switches) on the frames of contract.py, bit for bit:
#   sh tools/quality/same.sh <a.dll[@VAR=v,...]> <b.dll[@VAR=v,...]> <WxH> ...
# Ten frames a size: motion, history, intensity, live parameters, a padded pitch, random alpha. Not under tools/gpu.sh:
# contract.py takes the lock itself, once per size. Switches after @ are set for that DLL only. NR_ALLOW_NEWER_SM=1 is
# set for both, so that the SM75-only DLL runs on a newer card ("SM75 on A"); it does nothing for the other builds.
cd "$(dirname "$0")/../.."; X=tools/quality; P=.venv/Scripts/python.exe
A="$1"; B="$2"; shift 2
run() { d="${1%%@*}"; e=""; case "$1" in *@*) e="$(echo "${1#*@}" | tr ',' ' ')";; esac; env NR_LOG=0 NR_ALLOW_NEWER_SM=1 $e $P $X/contract.py run "$d" "$2" $S; }
S="$*"; t=$$
run "$A" native/out/_same_a$t.json && run "$B" native/out/_same_b$t.json && $P $X/contract.py compare native/out/_same_a$t.json native/out/_same_b$t.json
rm -f native/out/_same_a$t.json native/out/_same_b$t.json
