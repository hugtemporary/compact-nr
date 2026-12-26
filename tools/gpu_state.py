"""The card's clocks, power, temperature and throttle reasons around a timing (CONVENTIONS C4), through NVML. Read only.

    with gpu_state.Watch() as w: ...     samples every 20 ms in a thread while the block runs
    print(w.text()); w.refused()         "" or why the timing does not count: throttled for another reason than the power cap

python tools/gpu_state.py                one line of the present state (the fields are nvidia-smi's)
NVML asks the driver, not the card's compute queue; the sampler was timed with and without (docs/reports/round5/meas.md)."""
import collections
import ctypes as C
import os
import statistics
import sys
import threading
import time

REASONS = {0x1: "idle", 0x2: "application clocks", 0x4: "power cap", 0x8: "hardware slowdown", 0x10: "sync boost",
           0x20: "software thermal", 0x40: "hardware thermal", 0x80: "power brake", 0x100: "display clocks"}
BAD = 0x8 | 0x20 | 0x40 | 0x80          # a run with these is refused; idle and the power cap are not
Sample = collections.namedtuple("Sample", "core memory watts limit celsius reasons")


class Card:
    def __init__(self):
        self.n = C.CDLL("nvml.dll") if sys.platform == "win32" else C.CDLL("libnvidia-ml.so.1")
        self.h = C.c_void_p()
        if self.n.nvmlInit_v2() or self.n.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.h)):
            raise OSError("NVML does not answer")

    def ask(self, name, *before, kind=C.c_uint):
        value = kind()
        return value.value if getattr(self.n, name)(self.h, *before, C.byref(value)) == 0 else 0

    def sample(self):
        return Sample(self.ask("nvmlDeviceGetClockInfo", 1), self.ask("nvmlDeviceGetClockInfo", 2),
                      self.ask("nvmlDeviceGetPowerUsage") / 1000, self.ask("nvmlDeviceGetEnforcedPowerLimit") / 1000,
                      self.ask("nvmlDeviceGetTemperature", 0),
                      self.ask("nvmlDeviceGetCurrentClocksThrottleReasons", kind=C.c_ulonglong))

    def used(self):
        """Memory in use on the card, MB."""
        m = (C.c_ulonglong * 3)()
        return m[2] / 2 ** 20 if self.n.nvmlDeviceGetMemoryInfo(self.h, C.byref(m)) == 0 else 0


def named(bits):
    return ", ".join(n for b, n in REASONS.items() if bits & b) or "none"


def line(s):
    return f"core {s.core} MHz, memory {s.memory} MHz, {s.watts:.0f} of {s.limit:.0f} W, {s.celsius} C, throttle: {named(s.reasons)}"


class Watch:
    """GPU_STATE_EVERY in the environment: seconds between two samples (0.02), to see what the sampler itself costs."""
    def __init__(self, every=None):
        every = every or float(os.environ.get("GPU_STATE_EVERY", "0.02"))
        self.card, self.every, self.samples, self.stop = None, every, [], threading.Event()
        try:
            self.card = Card()
        except OSError as error:
            print(f"(card state: {error})", file=sys.stderr)

    def __enter__(self):
        if self.card:
            self.before = self.card.sample()
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        return self

    def run(self):
        while not self.stop.wait(self.every):
            self.samples.append(self.card.sample())

    def __exit__(self, *_):
        if self.card:
            self.stop.set()
            self.thread.join()
            self.after = self.card.sample()

    def summary(self, samples=None):
        s = samples if samples is not None else self.samples
        if not s:
            return "no samples"
        mid = lambda f: statistics.median(getattr(x, f) for x in s)
        low = lambda f: min(getattr(x, f) for x in s)
        high = lambda f: max(getattr(x, f) for x in s)
        share = collections.Counter(b for x in s for b in REASONS if x.reasons & b)
        return (f"core {mid('core'):.0f} MHz ({low('core')} to {high('core')}), memory {mid('memory'):.0f} ({low('memory')} to {high('memory')}), "
                f"{mid('watts'):.0f} W of {mid('limit'):.0f} ({low('limit'):.0f} to {high('limit'):.0f}), {high('celsius')} C, throttle: "
                + (", ".join(f"{REASONS[b]} {100 * n // len(s)} %" for b, n in share.items()) or "none") + f" [{len(s)} samples]")

    def text(self):
        if not self.card:
            return "card state unknown"
        return f"card before: {line(self.before)}\ncard during: {self.summary()}\ncard after:  {line(self.after)}"

    def refused(self, share=0.02):
        """Why this run does not count, or "": a bad reason in front of it, or in more than `share` of the samples."""
        if not self.card:
            return ""
        bad = [x.reasons & BAD for x in self.samples if x.reasons & BAD]
        if len(bad) > share * max(1, len(self.samples)):
            return f"the card throttled for another reason than the power cap ({named(max(bad))}) in {len(bad)} of {len(self.samples)} samples"
        return ""


if __name__ == "__main__":
    card = Card()
    print(line(card.sample()) + f", {card.used():.0f} MB in use")
