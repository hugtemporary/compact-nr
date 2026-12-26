"""Python runs this at its start when PYTHONPATH names this folder: it loads the stand-in (standin.cpp) into the process
when NR_TURING_DLL names it, so that ab.py, nodes.py and their children run unchanged under it."""
import ctypes, os, sys
_dll = os.environ.get("NR_TURING_DLL")
if _dll and os.environ.get("NR_TURING") != "0":
    _n = ctypes.CDLL(_dll).standin_start()
    if _n < 1:
        sys.stderr.write(f"standin: not in place ({_n})\n")
        os._exit(9)
