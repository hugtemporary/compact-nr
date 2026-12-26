#!/bin/sh
# Who may use the card on this machine:
#   sh tools/gpu.sh <command...>                     "timing": alone on the card, so that nothing disturbs the run
#   sh tools/gpu.sh --check [--need MB] <command...> "check": a job whose result does not depend on speed; two at a time
#                                                    when their memory fits (MB: its peak, 1900), never beside a timing
# The lock is the directory tools/gpu.lock of the MAIN working tree, the queue tools/gpu.queue: tickets named by their time of
# arrival, the lowest is served. The rules, also for Python, are in tools/gpu_lock.py (`... status` shows holders and queue).
# The command is ended, with everything it started, after NR_GPU_LIMIT seconds (480) of holding the lock; the lock is then
# released, one line goes to stderr and the exit code is 124.
# Under a holder (GPU_LOCK_HELD, or a gpu.sh among the callers) the command just runs; a timing under a check is an error.
# Everything is inside main, which the shell reads whole before it runs: a shell reads a script while it runs it, and this one is
# waited in for minutes. Still: replace this file by a rename, never edit it in place.
main() {
KIND=timing; NEED=1900
while :; do case "$1" in --check) KIND=check; shift;; --timing) shift;; --need) NEED="$2"; shift 2;; *) break;; esac; done
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMON="$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
if [ -n "$COMMON" ] && [ -f "$(dirname "$COMMON")/tools/gpu.sh" ]; then TOOLS="$(dirname "$COMMON")/tools"; else TOOLS="$HERE"; fi
LOCK="$TOOLS/gpu.lock"; QUEUE="$TOOLS/gpu.queue"; CHECKS="$TOOLS/gpu.checks"
PY="$GPU_PY"; [ -n "$PY" ] || PY="$TOOLS/../.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python
SELF="$(cat /proc/$$/winpid 2>/dev/null || echo $$)"
if [ -n "$GPU_LOCK_HELD" ] && [ "${GPU_LOCK_HELD#*:}" = "$(stat -c %i "$LOCK" 2>/dev/null)" ]; then
  if [ "${GPU_LOCK_HELD%%:*}" = check ] && [ $KIND = timing ]; then
    echo "gpu.sh: a timing was started under a check, which shares the card; run it on its own" >&2; exit 3
  fi
  echo "(gpu.sh: the lock is already held by a caller, class ${GPU_LOCK_HELD%%:*}: not taken again)" >&2
  exec "$@"
fi
LIMIT="${NR_GPU_LIMIT:-480}"; case "$LIMIT" in ''|*[!0-9]*) echo "gpu.sh: NR_GPU_LIMIT=$LIMIT is not a number of seconds" >&2; exit 2;; esac
# The command in the foreground, a watcher beside it that ends it at the limit. The watcher holds none of our streams.
limited() {
  mkdir -p "$CHECKS"; OVER="$CHECKS/over.$SELF"; rm -f "$OVER"
  ( i=0; while [ $i -lt "$LIMIT" ]; do sleep 1; i=$((i + 1)); kill -0 $$ 2>/dev/null || exit; done
    : > "$OVER"; "$PY" "$HERE/gpu_lock.py" end "$SELF" ) </dev/null >/dev/null 2>&1 &
  WATCHER=$!
  "$@"; RC=$?
  if [ -f "$OVER" ]; then
    wait $WATCHER; rm -f "$OVER"; RC=124           # the lock is kept until the last of its processes is gone
    echo "gpu.sh: the command held the card for $LIMIT s (NR_GPU_LIMIT) and was ended: $*" >&2
  else
    kill $WATCHER 2>/dev/null
  fi
  return $RC
}
mkdir -p "$QUEUE"
if [ $KIND = check ]; then
  TOKEN="$("$PY" "$HERE/gpu_lock.py" take check "$NEED" "$SELF")" || exit 3
  TOKEN="$(echo "$TOKEN" | tr -d '\r')"
  [ "$TOKEN" = nested ] && exec "$@"
  WHAT="$*"
  trap '"$PY" "$HERE/gpu_lock.py" release "$TOKEN" "$WHAT"' EXIT
  trap 'exit 130' INT TERM
  GPU_LOCK_HELD="check:$(stat -c %i "$LOCK")"; export GPU_LOCK_HELD
  limited "$@"
  exit $?
fi
BEGAN=$(date +%s)
TICKET="$QUEUE/$(date +%s%N).$$"
trap 'rm -f "$TICKET"; exit 130' INT TERM
trap 'rm -f "$TICKET"' EXIT
n=0
while :; do
  touch "$TICKET"                                   # still waiting (and back in the queue if somebody removed it)
  for first in "$QUEUE"/*; do break; done           # the lowest ticket: the glob is sorted
  if [ "$first" = "$TICKET" ] && mkdir "$LOCK" 2>/dev/null; then break; fi
  n=$((n + 1))
  if [ $n -eq 1 ] && "$PY" "$HERE/gpu_lock.py" under "$SELF"; then
    echo "(gpu.sh: started under another gpu.sh, which holds the lock: not taken again)" >&2
    rm -f "$TICKET"; trap - EXIT INT TERM; exec "$@"
  fi
  if [ $((n % 10)) -eq 0 ]; then
    find "$QUEUE" -maxdepth 1 -type f -mmin +1 -delete 2>/dev/null
    # a stale lock; a group of checks whose members were killed is cleaned by the helper
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +15 2>/dev/null)" ]; then rmdir "$LOCK" 2>/dev/null; fi
    if [ $((n % 60)) -eq 0 ] && [ -n "$(find "$CHECKS" -maxdepth 1 -name '*.check' 2>/dev/null)" ]; then "$PY" "$HERE/gpu_lock.py" clean >/dev/null 2>&1; fi
  fi
  sleep 0.5
done
rm -f "$TICKET"
INO="$(stat -c %i "$LOCK")"; GPU_LOCK_HELD="timing:$INO"; export GPU_LOCK_HELD
GOT=$(date +%s); WHAT="$*"
leave() {
  [ "$(stat -c %i "$LOCK" 2>/dev/null)" = "$INO" ] && rmdir "$LOCK" 2>/dev/null
  mkdir -p "$CHECKS" && printf '%s timing waited %6d held %6d s  %.160s\n' "$(date '+%m-%d %H:%M:%S')" $((GOT - BEGAN)) $(($(date +%s) - GOT)) "$WHAT" >> "$CHECKS/holds.txt"
}
trap leave EXIT
trap 'exit 130' INT TERM
limited "$@"
exit $?
}
main "$@"
