"""The GPU lock of tools/gpu.sh for Python: who may use the card on this machine, in order of arrival. Two classes:

    from gpu_lock import GpuLock
    with GpuLock():                       # "timing", the default: the card is yours alone
    with GpuLock("check", need=1900):     # a job whose result does not depend on speed (gate, replay, same.sh, a run that
        ...                               # only makes the driver compile): shared by two, never beside a timing

    python tools/gpu_lock.py status       who holds, who waits, the last holds

The lock is the directory tools/gpu.lock of the MAIN working tree (also when this file is a git worktree's copy). A waiter
takes a numbered ticket, a file in tools/gpu.queue named by its time of arrival, and only the lowest ticket may take the lock:
how often a waiter looks does not matter. A ticket not touched for a minute (its waiter was killed) and a lock older than
15 minutes (its holder was killed) are removed by whoever waits.

Checks hold that same lock as a group. Its members are files in tools/gpu.checks (the lock directory itself stays empty: the
clients of before this file knew two classes remove a stale one with rmdir). A check joins the group when no timing waits (a
ticket without ".check" is a timing), when it is the first in the queue, when the group has a place, and when its memory fits:
used at the group's start + needs of the members + `need` <= the card's memory less 300 MB. Every join and leave refreshes
the lock's time; the last one out removes it. A member whose process is dead is dropped after a minute. A member counts only
while the lock is the very directory it joined (st_ino), so a lock that was stolen is never taken for the group's.

Nested takes: a holder puts GPU_LOCK_HELD into its children's environment. A take under a holder does nothing (one line on
stderr), except a timing under a check, which is an error at once. A program under a gpu.sh of before this variable is
recognised by its ancestors' command lines. Standard library only."""
import ctypes as C
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HELD = "GPU_LOCK_HELD"      # "<class>:<st_ino of gpu.lock>"
PLACES = 2                  # checks at once
SPARE = 300                 # MB of the card's memory nobody may claim
WINDOWS = os.name == "nt"


def tools_dir():
    here = Path(__file__).resolve().parent
    try:
        common = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        common = ""
    if common and (Path(common).parent / "tools" / "gpu.sh").is_file():
        return Path(common).parent / "tools"
    return here


# ---- processes ------------------------------------------------------------------------------------------------------

def process(pid, ended=False):
    """(parent's pid, command line, creation time) of a living process, or None. ended: also of one that has ended while
    somebody still holds a handle to it (the forks between an MSYS shell and its programs are such)."""
    if not WINDOWS:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return int(stat[1]), Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace"), int(stat[19])
        except (OSError, IndexError, ValueError):
            return None
    k, nt = C.WinDLL("kernel32"), C.WinDLL("ntdll")
    k.OpenProcess.restype = C.c_void_p
    k.CloseHandle.argtypes = [C.c_void_p]
    k.GetExitCodeProcess.argtypes = [C.c_void_p, C.c_void_p]
    k.GetProcessTimes.argtypes = [C.c_void_p] * 5
    nt.NtQueryInformationProcess.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_ulong, C.c_void_p]
    handle = k.OpenProcess(0x1000, 0, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = C.c_ulong()
        k.GetExitCodeProcess(handle, C.byref(code))
        if code.value != 259 and not ended:         # STILL_ACTIVE
            return None
        times = [C.c_uint64() for _ in range(4)]
        k.GetProcessTimes(handle, *(C.byref(t) for t in times))
        basic = (C.c_void_p * 6)()
        nt.NtQueryInformationProcess(handle, 0, basic, C.sizeof(basic), None)
        text = C.create_string_buffer(70000)
        line = ""
        if nt.NtQueryInformationProcess(handle, 60, text, len(text), None) == 0:     # ProcessCommandLineInformation
            size, at = C.c_ushort.from_buffer(text).value, C.c_void_p.from_buffer(text, 8).value
            line = C.wstring_at(at, size // 2) if at else ""
        return basic[5] or 0, line, times[0].value
    finally:
        k.CloseHandle(handle)


UNDER = re.compile(r'^\s*("[^"]*"|\S+)\s+("[^"]*\bgpu\.sh"|\S*\bgpu\.sh)(\s|$)')    # <shell> <path>gpu.sh ...


def under_gpu_sh(pid):
    """Is a gpu.sh among the ancestors of `pid`? It runs its command only after it got the lock, so then the lock is ours.
    When `pid` is a gpu.sh itself, the launcher or fork in front of it has the same arguments and does not count."""
    before, own = None, None
    arguments = lambda line: re.sub(r'^\s*("[^"]*"|\S+)\s*', "", line).replace('"', "").replace("\\", "/").strip()
    for _ in range(40):
        at = process(pid, ended=True)
        if at is None or (before is not None and at[2] > before[2]):    # gone, or a later process with a reused id
            return False
        if before is None:
            own = arguments(at[1])
        elif UNDER.match(at[1]) and arguments(at[1]) != own:
            return True
        before, pid = at, at[0]
    return False


def end_below(root):
    """Ends every process started below `root`, however deep, but not the caller's own line up to `root`. For the time limit
    of gpu.sh: `root` is that script, which stays alive, so its id cannot have been given to another process."""
    k = C.WinDLL("kernel32")
    k.OpenProcess.restype = C.c_void_p
    k.TerminateProcess.argtypes, k.CloseHandle.argtypes = [C.c_void_p, C.c_uint], [C.c_void_p]

    def line(pid):                                  # pid and its ancestors up to root, or None when root is not among them
        found, born = [], None
        for _ in range(40):
            at = process(pid, ended=True)
            if at is None or (born is not None and at[2] > born):
                return None
            if pid == root:
                return found
            found.append(pid)
            pid, born = at[0], at[2]
        return None

    own, found, ended = set(line(os.getpid()) or [os.getpid()]), {}, []
    for _ in range(4):                              # again: a process may start another while we look
        ids, size, fresh = (C.c_ulong * 8192)(), C.c_ulong(), True
        k.K32EnumProcesses(ids, C.sizeof(ids), C.byref(size))
        living = {pid: at for pid in ids[:size.value // 4] if pid not in own and pid != root and (at := process(pid))}
        while fresh:                                # all of them first: once a parent is gone its children cannot be traced
            fresh = False
            for pid, (parent, _, born) in living.items():
                if pid in found and found[pid] == born:
                    continue
                above = line(pid)
                if (parent in found and found[parent] <= born) if above is None else not own & set(above):
                    found[pid], fresh = born, True
        for pid, born in found.items():
            if pid in living and living[pid][2] == born:
                handle = k.OpenProcess(1, 0, pid)   # PROCESS_TERMINATE
                if handle:
                    if k.TerminateProcess(handle, 124):
                        ended.append(pid)
                    k.CloseHandle(handle)
        time.sleep(0.2)
    return ended


# ---- the card's memory ------------------------------------------------------------------------------------------------

def memory():
    """(used, total) in MB, or None."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout.splitlines()[0]
        used, total = (int(x) for x in text.split(","))
        return used, total
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


# ---- the lock ---------------------------------------------------------------------------------------------------------

def identity(path):
    try:
        return path.stat().st_ino
    except OSError:
        return None


class GpuLock:
    stale_lock, stale_ticket, stale_member, look = 900.0, 60.0, 60.0, 0.25

    def __init__(self, kind="timing", need=1900, say=None, every=30.0, owner=None):
        """kind: "timing" or "check". need: MB of the card's memory a check may use at its peak. say: a function called with
        a line of text every `every` seconds of waiting. owner: the process that holds the lock (default: this one)."""
        if kind not in ("timing", "check"):
            raise ValueError(f"GPU lock: class {kind!r}, not timing or check")
        tools = tools_dir()
        self.path, self.queue, self.checks = tools / "gpu.lock", tools / "gpu.queue", tools / "gpu.checks"
        self.kind, self.need, self.say, self.every, self.owner = kind, int(need), say, every, owner or os.getpid()
        self.nested, self.ino, self.member, self.since = False, None, None, 0.0

    # -- the group of checks: everything below runs under `mutex`, a byte lock that the system frees with its process

    @contextmanager
    def mutex(self):
        self.checks.mkdir(parents=True, exist_ok=True)
        with open(self.checks / ".mutex", "a+b") as f:
            f.seek(0)
            if WINDOWS:
                import msvcrt
                while True:
                    try:
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        time.sleep(0.02)
                try:
                    yield
                finally:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
                yield

    def members(self):
        """The group's members, the dead ones of more than a minute dropped (and the lock with the last of them)."""
        ino, living, dropped = identity(self.path), {}, False
        for file in self.checks.glob("*.check"):
            try:
                data = json.loads(file.read_text())
            except (OSError, ValueError):
                continue
            at = process(data["pid"])
            if at is not None and at[2] == data["born"]:
                pass
            elif "dead" not in data:                # noticed now: its children may still be on the card for a moment
                data["dead"] = time.time()
                file.write_text(json.dumps(data))
            elif time.time() - data["dead"] > self.stale_member:
                file.unlink(missing_ok=True)
                dropped = dropped or data["lock"] == ino
                continue
            if data["lock"] == ino:
                living[file.name] = data
        if dropped and not living and ino is not None:
            self.remove(ino)
        return living

    def remove(self, ino):
        if ino is not None and identity(self.path) == ino:
            try:
                self.path.rmdir()
            except OSError:
                pass

    def take_check(self, name):
        """One try of a check: True when it is in."""
        waiting = sorted(os.listdir(self.queue))
        if not waiting or waiting[0] != name:
            return False
        born = process(self.owner)
        if born is None:
            raise RuntimeError("GPU lock: the process to hold it for is gone")
        with self.mutex():
            group = self.members()
            if group:
                if len(group) >= PLACES or any(not t.endswith(".check") for t in os.listdir(self.queue)):
                    return False
                start = min(d["start"] for d in group.values())
                used, total = memory() or (None, 0)
                claimed = sum(d["need"] for d in group.values())
                if used is None or max(start + claimed, used) + self.need > total - SPARE:
                    return False
                ino = identity(self.path)
            else:
                try:
                    self.path.mkdir()
                except OSError:                      # held by a timing, or being removed at this moment
                    return False
                ino, (start, _) = identity(self.path), memory() or (99999, 0)     # memory unknown: nobody joins
            (self.checks / name).write_text(json.dumps({"lock": ino, "pid": self.owner, "born": born[2], "need": self.need, "start": start}))
            os.utime(self.path)
            self.ino, self.member = ino, name
            return True

    def leave_check(self):
        with self.mutex():
            (self.checks / self.member).unlink(missing_ok=True)
            if identity(self.path) != self.ino:
                return
            if self.members():
                os.utime(self.path)                 # the chain goes on: not a stale lock
            else:
                self.remove(self.ino)

    # -- taking and leaving

    def held_above(self):
        kind, _, ino = os.environ.get(HELD, "").partition(":")
        if ino and str(identity(self.path)) == ino:
            return kind
        if self.path.exists() and under_gpu_sh(self.owner):
            return "timing"
        return None

    def __enter__(self):
        above = self.held_above()
        if above == "check" and self.kind == "timing":
            raise RuntimeError("GPU lock: a timing was started under a check, which shares the card; run it on its own")
        if above:
            self.nested = True
            print(f"(the GPU lock is already held by a caller, class {above}: not taken again)", file=sys.stderr, flush=True)
            return self
        self.queue.mkdir(parents=True, exist_ok=True)
        name = f"{time.time_ns():019d}.{os.getpid()}" + (".check" if self.kind == "check" else "")
        ticket, start, said, looks = self.queue / name, time.time(), 0.0, 0
        try:
            while True:
                ticket.touch()                      # still waiting (and back in the queue if somebody removed it)
                now = time.time()
                if self.kind == "check":
                    if self.take_check(name):
                        break
                elif min(os.listdir(self.queue), default="") == name:
                    try:
                        self.path.mkdir()
                        self.ino = identity(self.path)
                        break
                    except OSError:                 # held (or being removed at this moment)
                        pass
                looks += 1
                if looks % 20 == 0:
                    self.clean(now)
                    if self.owner != os.getpid() and process(self.owner) is None:
                        raise RuntimeError("GPU lock: the process that asked for it is gone")
                if self.say and now - start - said > self.every:
                    said = now - start
                    self.say(f"waiting for tools/gpu.lock ({said:.0f} s, {len(os.listdir(self.queue))} in the queue)")
                time.sleep(self.look)
        finally:
            try:
                ticket.unlink()
            except OSError:
                pass
        self.since, self.waited = time.time(), time.time() - start
        os.environ[HELD] = f"{self.kind}:{self.ino}"
        return self

    def clean(self, now):
        for other in list(self.queue.iterdir()):
            try:
                if now - other.stat().st_mtime > self.stale_ticket:
                    other.unlink()
            except OSError:
                pass
        if self.checks.is_dir():
            with self.mutex():
                self.members()
        try:
            if now - self.path.stat().st_mtime > self.stale_lock:
                self.path.rmdir()
        except OSError:
            pass

    def __exit__(self, *_):
        if self.nested:
            self.nested = False
            return
        if self.member:
            self.leave_check()
        else:
            self.remove(self.ino)
        os.environ.pop(HELD, None)
        log(self.checks, self.kind, self.waited, time.time() - self.since, " ".join(sys.argv))


def log(folder, kind, waited, held, what):
    """One line a hold in tools/gpu.checks/holds.txt, for whoever looks why the queue is long."""
    try:
        folder.mkdir(exist_ok=True)
        with open(folder / "holds.txt", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S')} {kind:6s} waited {waited:6.1f} held {held:6.1f} s  {what[:160]}\n")
    except OSError:
        pass


def main(argv):
    """take check <need MB> <pid>  and  release <token>  are for tools/gpu.sh; status is for people."""
    if argv[:1] == ["take"]:
        lock = GpuLock(argv[1], need=argv[2], owner=int(argv[3]))
        lock.__enter__()
        print("nested" if lock.nested else f"{lock.member}|{lock.ino}|{lock.waited:.1f}|{lock.since:.1f}")
    elif argv[:1] == ["release"]:
        member, ino, waited, since = argv[1].split("|")
        lock = GpuLock("check")
        lock.member, lock.ino = member, int(ino)
        lock.leave_check()
        log(lock.checks, "check", float(waited), time.time() - float(since), argv[2] if len(argv) > 2 else "")
    elif argv[:1] == ["end"]:                       # gpu.sh's time limit
        print("ended", *end_below(int(argv[1])))
    elif argv[:1] == ["under"]:                     # exit 0: this process runs under a gpu.sh
        return 0 if under_gpu_sh(int(argv[1])) else 1
    else:
        lock = GpuLock()
        print("lock:", f"held for {time.time() - lock.path.stat().st_mtime:.0f} s (since the last join or leave)" if lock.path.exists() else "free")
        if lock.checks.is_dir():
            with lock.mutex():
                for name, data in lock.members().items():
                    print("  check", name, data)
            holds = lock.checks / "holds.txt"
            if holds.exists():
                print("last holds:", *holds.read_text(encoding="utf-8").splitlines()[-8:], sep="\n  ")
        print("queue:", *(sorted(os.listdir(lock.queue)) if lock.queue.is_dir() else []), sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
