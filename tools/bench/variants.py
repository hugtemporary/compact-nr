"""Variants of the engine's kernels on the card:  python tools/bench/variants.py <engine.dll[@NR_X=1,...]> <list.txt> [bench|frame] [cycles] [W H]
The list and the DLL's side: native/variants.cuh; the variants: tools/ptx/variants.py. One engine is made; its creation runs the
measurement and prints the table. Takes the GPU lock itself (class "timing"), after the DLL and the weights are read."""
import os, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
TOOLS = Path(os.environ.get("NR_GPU_TOOLS", R / "tools"))       # where gpu_lock.py and gpu_state.py are
sys.path[:0] = [str(TOOLS), str(TOOLS / "bench"), str(R / "native")]


def main():
    spec, listed = sys.argv[1], str(Path(sys.argv[2]).resolve())
    mode, cycles = (sys.argv[3:4] or ["bench"])[0], (sys.argv[4:5] or ["24"])[0]
    w, h = (sys.argv[5:7] or ["1920", "1080"])
    dll, _, switches = spec.partition("@")
    import gpu_state
    from gpu_lock import GpuLock
    env = dict(os.environ, NR_PLAN="0", NR_VARIANTS=listed, NR_VARIANTS_MODE=mode, NR_VARIANTS_CYCLES=cycles)
    env.update(s.split("=", 1) for s in switches.split(",") if s)
    child = subprocess.Popen([sys.executable, str(TOOLS / "bench/nodes.py"), "--worker", str(Path(dll).resolve()), w, h], env=env, text=True,
                             errors="replace", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    first = child.stdout.readline()
    if "READY" not in first:
        sys.exit(first + child.communicate()[0][-2000:])
    with GpuLock(), gpu_state.Watch() as watch:
        try:
            said = child.communicate("GO\n", timeout=240)[0]
        except subprocess.TimeoutExpired:
            child.kill()
            sys.exit("no end after 240 s: stopped")
    print(said if child.returncode or "NR_VARIANTS" not in said else said[said.index("NR_VARIANTS"):])
    print("card:", watch.summary() if watch.card else "unknown", "| refused:", watch.refused())


if __name__ == "__main__":
    main()
