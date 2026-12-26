"""Time to load a DLL (LoadLibraryExW), in a fresh process per sample, the candidates interleaved.

  python loadtime.py <rounds> <label>=<dll>[+<dll>...] [<label>=...]

A label with several DLLs joined by "+" is loaded in that order and timed as one (the two-file arrangement: the NGX
DLL, then the engine it binds). Prints one line per label: median, minimum and maximum in milliseconds, and the size.
Nothing of a DLL is called.
"""
import ctypes, os, statistics, subprocess, sys, time

def one(paths):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LoadLibraryExW.restype = ctypes.c_void_p
    kernel.LoadLibraryExW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
    start = time.perf_counter()
    for path in paths:
        if not kernel.LoadLibraryExW(os.path.abspath(path), None, 0x8):   # LOAD_WITH_ALTERED_SEARCH_PATH
            raise OSError(ctypes.get_last_error(), path)
    return (time.perf_counter() - start) * 1000.0

if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print("%.3f" % one(sys.argv[2:]))
        sys.exit(0)
    rounds = int(sys.argv[1])
    sets = [(a.split("=", 1)[0], a.split("=", 1)[1].split("+")) for a in sys.argv[2:]]
    times = {label: [] for label, _ in sets}
    for _ in range(rounds):
        for label, paths in sets:
            out = subprocess.run([sys.executable, __file__, "--one", *paths], capture_output=True, text=True, check=True)
            times[label].append(float(out.stdout.strip()))
    for label, paths in sets:
        t = times[label]
        size = sum(os.path.getsize(p) for p in paths)
        print("%-10s load median %.2f ms (min %.2f, max %.2f, %d fresh processes; first %.2f), %d bytes in %d file(s)"
              % (label, statistics.median(t), min(t), max(t), len(t), t[0], size, len(paths)))
