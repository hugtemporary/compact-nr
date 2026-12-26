#!/bin/sh
# One GPU job at a time on this machine:  sh tools/gpu.sh <command...>
# Holds an exclusive lock (the directory tools/gpu.lock of the MAIN working tree, also when run from a git worktree)
# while the command runs, so that timings are not disturbed by another run. The waiters form a queue: each takes a
# numbered ticket (a file in tools/gpu.queue, named by its time of arrival) and only the lowest ticket may take the
# lock, so the order of arrival is the order of service however often a waiter looks. tools/gpu_lock.py is the same
# rule for Python (tools/quality/gate.py, tools/replay/replay.py, tools/qcal take the lock through it themselves:
# do not wrap them). A ticket not touched for a minute (its waiter was killed) and a lock older than 15 minutes
# (its holder was killed) are removed by whoever waits.
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMON="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
if [ -n "$COMMON" ] && [ -f "$(dirname "$COMMON")/tools/gpu.sh" ]; then TOOLS="$(dirname "$COMMON")/tools"; else TOOLS="$HERE"; fi
LOCK="$TOOLS/gpu.lock"; QUEUE="$TOOLS/gpu.queue"
mkdir -p "$QUEUE"
TICKET="$QUEUE/$(date +%s%N).$$"
trap 'rm -f "$TICKET"; exit 130' INT TERM
trap 'rm -f "$TICKET"' EXIT
n=0
while :; do
  touch "$TICKET"                                   # still waiting (and back in the queue if somebody removed it)
  for first in "$QUEUE"/*; do break; done           # the lowest ticket: the glob is sorted
  if [ "$first" = "$TICKET" ] && mkdir "$LOCK" 2>/dev/null; then break; fi
  n=$((n + 1))
  if [ $((n % 10)) -eq 0 ]; then
    find "$QUEUE" -maxdepth 1 -type f -mmin +1 -delete 2>/dev/null
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +15 2>/dev/null)" ]; then rmdir "$LOCK" 2>/dev/null; fi
  fi
  sleep 0.5
done
rm -f "$TICKET"
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
trap 'rmdir "$LOCK" 2>/dev/null; exit 130' INT TERM
"$@"
