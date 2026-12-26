"""The GPU lock of tools/gpu.sh for Python: one GPU job at a time on this machine, in order of arrival.

    from gpu_lock import GpuLock
    with GpuLock():
        ...                      # the card is yours

The lock is the directory tools/gpu.lock of the MAIN working tree (also when this file is a git worktree's copy).
A waiter takes a numbered ticket, a file in tools/gpu.queue named by its time of arrival, and only the lowest ticket
may take the lock: how often a waiter looks does not matter. A ticket not touched for a minute (its waiter was
killed) and a lock older than 15 minutes (its holder was killed) are removed by whoever waits. Not re-entrant: a
program started under `sh tools/gpu.sh` must not take it again. Standard library only.
"""
import os
import subprocess
import time
from pathlib import Path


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


class GpuLock:
    stale_lock, stale_ticket, look = 900.0, 60.0, 0.25

    def __init__(self, say=None, every=30.0):
        """say: a function called with a line of text every `every` seconds of waiting."""
        tools = tools_dir()
        self.path, self.queue, self.say, self.every = tools / "gpu.lock", tools / "gpu.queue", say, every

    def __enter__(self):
        self.queue.mkdir(parents=True, exist_ok=True)
        ticket = self.queue / f"{time.time_ns():019d}.{os.getpid()}"
        start, said, looks = time.time(), 0.0, 0
        try:
            while True:
                ticket.touch()                      # still waiting (and back in the queue if somebody removed it)
                now = time.time()
                if min(os.listdir(self.queue), default="") == ticket.name:
                    try:
                        self.path.mkdir()
                        return self
                    except FileExistsError:
                        pass
                looks += 1
                if looks % 20 == 0:
                    for other in list(self.queue.iterdir()):
                        try:
                            if now - other.stat().st_mtime > self.stale_ticket:
                                other.unlink()
                        except OSError:
                            pass
                    try:
                        if now - self.path.stat().st_mtime > self.stale_lock:
                            self.path.rmdir()
                    except OSError:
                        pass
                if self.say and now - start - said > self.every:
                    said = now - start
                    self.say(f"waiting for tools/gpu.lock ({said:.0f} s, {len(os.listdir(self.queue))} in the queue)")
                time.sleep(self.look)
        finally:
            try:
                ticket.unlink()
            except OSError:
                pass

    def __exit__(self, *_):
        try:
            self.path.rmdir()
        except OSError:
            pass
