"""The CUDA driver through ctypes, standard library only: what a tuner needs on a tester's machine.

It is tools/ptx/cuda.py without NumPy (buffers are bytes) and with what a search wants on top: the card's own figures,
the registers and shared memory the driver's compiler gave a kernel, launches timed by events on the card, the card's
temperature. Nothing here needs the CUDA toolkit: nvcuda.dll comes with the display driver.

    cu = Cuda()
    f = cu.kernel(ptx_text, "gemm_wide_f16_144x128_ptx")     # the driver compiles the text for this card
    a = cu.upload(data_bytes); out = cu.alloc(nbytes, fill=0)
    cu.launch(f, (gx, gy, gz), threads, [a, out, u32(m)])    # device addresses and ctypes values, in the kernel's order
    data = cu.download(out, nbytes)

Facts used, from the toolkit's cuda.h (13.5): CU_JIT_ERROR_LOG_BUFFER = 5 and its size = 6; device attributes 16 (SM count),
75 and 76 (compute capability), 39 (threads per SM), 81 and 82 (shared memory and registers per SM), 106 (blocks per SM),
8 and 97 (shared memory per block, and with opt-in), 38 (L2 cache size); function attributes 1 (static shared memory),
4 (registers per thread), 8 (the dynamic shared memory a launch may ask for).
"""
import ctypes as C
import re
import statistics
import subprocess
import sys
import time

u32, u64, f32, i32 = C.c_uint32, C.c_uint64, C.c_float, C.c_int32


class CudaError(RuntimeError):
    pass


class Function(C.c_void_p):
    """A kernel's handle. shared: the dynamic shared memory its launches ask for; regs, static_shared: what the driver's compiler made."""
    shared = 0
    regs = 0
    static_shared = 0


def _library():
    if sys.platform == "win32":
        return C.WinDLL("nvcuda.dll")
    return C.CDLL("libcuda.so.1")


class Cuda:
    def __init__(self, device=0, context=True):
        """context=False: only the card's figures are read (no context, no memory, nothing launched)."""
        self.lib = lib = _library()
        lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
        lib.cuMemAlloc_v2.argtypes = [C.POINTER(u64), C.c_size_t]
        lib.cuMemcpyHtoD_v2.argtypes = [u64, C.c_void_p, C.c_size_t]
        lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, u64, C.c_size_t]
        lib.cuMemsetD8_v2.argtypes = [u64, C.c_ubyte, C.c_size_t]
        lib.cuMemFree_v2.argtypes = [u64]
        lib.cuEventRecord.argtypes = [C.c_void_p, C.c_void_p]
        lib.cuEventSynchronize.argtypes = [C.c_void_p]
        lib.cuEventElapsedTime.argtypes = [C.POINTER(C.c_float), C.c_void_p, C.c_void_p]
        lib.cuEventDestroy_v2.argtypes = [C.c_void_p]
        lib.cuModuleUnload.argtypes = [C.c_void_p]
        lib.cuFuncGetAttribute.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_void_p]
        lib.cuFuncSetAttribute.argtypes = [C.c_void_p, C.c_int, C.c_int]
        self._ok(lib.cuInit(0), "cuInit")
        dev = C.c_int()
        self._ok(lib.cuDeviceGet(C.byref(dev), device), "cuDeviceGet")
        self.device = dev
        name = C.create_string_buffer(128)
        self._ok(lib.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
        self.name = name.value.decode()
        attribute = lambda n: self._attribute(n)
        self.sm = attribute(75) * 10 + attribute(76)
        self.sm_count = attribute(16)
        self.threads_per_sm, self.blocks_per_sm = attribute(39), attribute(106)
        self.shared_per_sm, self.regs_per_sm = attribute(81), attribute(82)
        self.shared_per_block, self.shared_per_block_optin = attribute(8), attribute(97)
        self.l2_bytes = attribute(38)
        version = C.c_int()
        lib.cuDriverGetVersion(C.byref(version))
        self.cuda_driver = f"{version.value // 1000}.{version.value % 1000 // 10}"
        self._buffers = []
        if not context:
            return
        self.context = C.c_void_p()
        self._ok(lib.cuDevicePrimaryCtxRetain(C.byref(self.context), dev), "cuDevicePrimaryCtxRetain")
        self._ok(lib.cuCtxSetCurrent(self.context), "cuCtxSetCurrent")
        self._buffers = []
        self._start, self._stop = C.c_void_p(), C.c_void_p()
        self._ok(lib.cuEventCreate(C.byref(self._start), 0), "cuEventCreate")
        self._ok(lib.cuEventCreate(C.byref(self._stop), 0), "cuEventCreate")
        self.stream = C.c_void_p()                               # a stream of its own: the default stream cannot be captured
        self._ok(lib.cuStreamCreate(C.byref(self.stream), 0), "cuStreamCreate")
        for f in (lib.cuStreamBeginCapture_v2, lib.cuStreamEndCapture, lib.cuGraphLaunch, lib.cuGraphExecDestroy, lib.cuGraphDestroy):
            f.argtypes = [C.c_void_p, C.c_void_p]
        lib.cuStreamBeginCapture_v2.argtypes = [C.c_void_p, C.c_int]
        lib.cuGraphExecDestroy.argtypes = lib.cuGraphDestroy.argtypes = [C.c_void_p]
        lib.cuGraphInstantiateWithFlags.argtypes = [C.c_void_p, C.c_void_p, C.c_ulonglong]

    def _attribute(self, number):
        value = C.c_int()
        return value.value if self.lib.cuDeviceGetAttribute(C.byref(value), number, self.device) == 0 else 0

    def _ok(self, code, what):
        if code:
            text = C.c_char_p()
            self.lib.cuGetErrorString(code, C.byref(text))
            raise CudaError(f"{what}: {text.value.decode() if text.value else code}")

    def describe(self):
        return (f"{self.name} | compute capability {self.sm // 10}.{self.sm % 10} | {self.sm_count} SMs | "
                f"L2 {self.l2_bytes >> 20} MiB | CUDA driver {self.cuda_driver}")

    # ---- modules ---------------------------------------------------------------------------------------------
    def kernel(self, text, entry, shared=None):
        """A kernel of a PTX text. `shared`: its dynamic shared memory (default: the text's "// dynamic_shared" line)."""
        data = text.encode("utf-8") + b"\0"
        log = C.create_string_buffer(16384)
        options = (C.c_int * 2)(5, 6)
        values = (C.c_void_p * 2)(C.cast(log, C.c_void_p), C.c_void_p(len(log)))
        module = C.c_void_p()
        code = self.lib.cuModuleLoadDataEx(C.byref(module), data, 2, options, values)
        if code:
            self._ok(code, f"cuModuleLoadDataEx({entry}): {log.value.decode(errors='replace').strip()[:400]}")
        function = Function()
        code = self.lib.cuModuleGetFunction(C.byref(function), module, entry.encode())
        if code:
            self.lib.cuModuleUnload(module)
            self._ok(code, f"cuModuleGetFunction({entry})")
        function.module = module
        if shared is None:
            m = re.search(r"(?m)^// dynamic_shared (\d+)", text)
            shared = int(m.group(1)) if m else 0
        function.shared = shared
        value = C.c_int()
        if self.lib.cuFuncGetAttribute(C.byref(value), 4, function) == 0:
            function.regs = value.value
        if self.lib.cuFuncGetAttribute(C.byref(value), 1, function) == 0:
            function.static_shared = value.value
        if function.shared + function.static_shared > self.shared_per_block:   # above the default limit: opt in
            self._ok(self.lib.cuFuncSetAttribute(function, 8, self.shared_per_block_optin - function.static_shared),
                     f"shared memory opt-in for {entry}")
        return function

    def unload(self, function):
        self.lib.cuModuleUnload(function.module)

    def resident(self, function, threads):
        """Blocks of this kernel an SM of this card holds at a time: by threads, registers, shared memory and the block limit."""
        regs = -(-max(function.regs, 1) // 8) * 8 * threads     # registers are given out per warp, in units of 8 a thread
        shared = function.shared + function.static_shared
        return max(0, min(self.blocks_per_sm or 32, self.threads_per_sm // threads if self.threads_per_sm else 32,
                          self.regs_per_sm // regs if self.regs_per_sm else 32,
                          self.shared_per_sm // (-(-shared // 256) * 256) if shared and self.shared_per_sm else 32))

    # ---- memory ----------------------------------------------------------------------------------------------
    def alloc(self, nbytes, fill=None):
        p = u64()
        self._ok(self.lib.cuMemAlloc_v2(C.byref(p), max(int(nbytes), 16)), f"cuMemAlloc({nbytes})")
        self._buffers.append(p)
        if fill is not None:
            self._ok(self.lib.cuMemsetD8_v2(p, fill, int(nbytes)), "cuMemsetD8")
        return p

    def fill(self, p, nbytes, value=0):
        self._ok(self.lib.cuMemsetD8_v2(p, value, int(nbytes)), "cuMemsetD8")

    def upload(self, data, p=None):
        p = p or self.alloc(len(data))
        self._ok(self.lib.cuMemcpyHtoD_v2(p, data, len(data)), "cuMemcpyHtoD")
        return p

    def download(self, p, nbytes):
        out = C.create_string_buffer(int(nbytes))
        self._ok(self.lib.cuMemcpyDtoH_v2(out, p, int(nbytes)), "cuMemcpyDtoH")
        return out.raw

    def free_all(self):
        for p in self._buffers:
            self.lib.cuMemFree_v2(p)
        self._buffers.clear()

    def synchronize(self):
        self._ok(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    # ---- launches --------------------------------------------------------------------------------------------
    @staticmethod
    def params(args):
        """The argument block of a launch; keep the first value alive as long as the second is used."""
        keep = [a if isinstance(a, (u32, u64, f32, i32)) else u64(int(a)) for a in args]
        return keep, (C.c_void_p * len(keep))(*[C.cast(C.pointer(a), C.c_void_p) for a in keep])

    def launch(self, function, grid, threads, params, sync=False, stream=None):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        code = self.lib.cuLaunchKernel(function, gx, gy, gz, threads, 1, 1, function.shared, stream, params, None)
        if code:
            self._ok(code, "cuLaunchKernel")
        if sync:
            self.synchronize()

    def timed(self, run):
        """Milliseconds on the card for what `run()` launches: events on the default stream around it."""
        self._ok(self.lib.cuEventRecord(self._start, None), "cuEventRecord")
        run()
        self._ok(self.lib.cuEventRecord(self._stop, None), "cuEventRecord")
        self._ok(self.lib.cuEventSynchronize(self._stop), "cuEventSynchronize")
        ms = C.c_float()
        self._ok(self.lib.cuEventElapsedTime(C.byref(ms), self._start, self._stop), "cuEventElapsedTime")
        return ms.value


    # ---- graphs ------------------------------------------------------------------------------------------------
    # What an engine does with its frame: the launches are captured once from a stream into a graph (a chain: each
    # waits for the one before) and started with one call. Timing a graph keeps the host out of the measurement: with
    # one launch call per kernel, a host that is slow to issue the next one (a busy machine) would be timed too.
    def capture(self, run):
        """A graph of what `run(stream)` launches on the stream it is given. Returns a handle for graph_launch()."""
        self._ok(self.lib.cuStreamBeginCapture_v2(self.stream, 0), "cuStreamBeginCapture")     # 0: CU_STREAM_CAPTURE_MODE_GLOBAL
        graph = C.c_void_p()
        try:
            run(self.stream)
        finally:
            code = self.lib.cuStreamEndCapture(self.stream, C.byref(graph))
        self._ok(code, "cuStreamEndCapture")
        ready = C.c_void_p()
        self._ok(self.lib.cuGraphInstantiateWithFlags(C.byref(ready), graph, 0), "cuGraphInstantiate")
        return (ready, graph)

    def graph_free(self, handle):
        self.lib.cuGraphExecDestroy(handle[0])
        self.lib.cuGraphDestroy(handle[1])

    def timed_graph(self, before, handle):
        """Milliseconds on the card for one run of a graph. `before`: a graph started first on the same stream, so that
        the timed one is queued behind work in progress and starts the moment that ends, whatever the host does."""
        lib, stream = self.lib, self.stream
        self._ok(lib.cuGraphLaunch(before[0], stream), "cuGraphLaunch")
        self._ok(lib.cuEventRecord(self._start, stream), "cuEventRecord")
        self._ok(lib.cuGraphLaunch(handle[0], stream), "cuGraphLaunch")
        self._ok(lib.cuEventRecord(self._stop, stream), "cuEventRecord")
        self._ok(lib.cuEventSynchronize(self._stop), "cuEventSynchronize")
        ms = C.c_float()
        self._ok(lib.cuEventElapsedTime(C.byref(ms), self._start, self._stop), "cuEventElapsedTime")
        return ms.value


# ---- the card's state, without the driver API ------------------------------------------------------------------
def smi(fields):
    """nvidia-smi's answer for the first card as a list of strings, or None when it is not there."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    line = next((l for l in r.stdout.splitlines() if l.strip()), "")
    return [v.strip() for v in line.split(",")] if r.returncode == 0 and line else None


def temperature():
    v = smi("temperature.gpu")
    try:
        return int(float(v[0])) if v else None
    except ValueError:
        return None


def throttle_count():
    """Microseconds the card has spent in thermal slowdown, or None where the driver does not report it."""
    v = smi("clocks_event_reasons_counters.hw_thermal_slowdown,clocks_event_reasons_counters.sw_thermal_slowdown")
    try:
        return sum(int(x) for x in v) if v else None
    except ValueError:
        return None


# What NVML calls the clocks' event reasons and a measurement must not have run under (nvml.h, nvmlClocksEventReason* and
# nvmlClocksThrottleReason*): hardware slowdown 0x8, software thermal slowdown 0x20, hardware thermal 0x40, power brake 0x80.
# The software power cap (0x4) is not among them: it is a laptop's normal state under load.
SLOWED = 0x8 | 0x20 | 0x40 | 0x80
_nvml = []


def slow_reasons():
    """The SLOWED bits that are active on the first card now, or None where the driver does not say. A call takes microseconds
    (NVML, which comes with the display driver). throttle_count's software counter is no measure of heat on every card: on an RTX 5060
    Laptop it runs with the power cap's, also when the card is idle at 64 C (2026-12-26)."""
    try:
        if not _nvml:
            lib = C.WinDLL("nvml.dll") if sys.platform == "win32" else C.CDLL("libnvidia-ml.so.1")
            handle = C.c_void_p()
            if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, C.byref(handle)):
                return None
            _nvml.append((lib.nvmlDeviceGetCurrentClocksThrottleReasons, handle))
        value = C.c_ulonglong()
        call, handle = _nvml[0]
        return None if call(handle, C.byref(value)) else value.value & SLOWED
    except (OSError, AttributeError):
        return None


def cool(limit=70, target=64, wait=90, say=print):
    """The vendored tuner's guard: at `limit` degrees or more, wait until `target` or `wait` seconds. Returns the temperature."""
    t = temperature()
    if t is not None and t >= limit:
        say(f"card at {t} C: waiting for it to cool to {target} C")
        end = time.monotonic() + wait
        while t is not None and t > target and time.monotonic() < end:
            time.sleep(2)
            t = temperature()
    return t


def card_line():
    v = smi("name,driver_version,temperature.gpu,clocks.current.graphics")
    return ", ".join(v) if v else "nvidia-smi: not available"


def median(values):
    return statistics.median(values)


def scrub(text, folders):
    """Takes folder names out of a text that is to be sent back: the longest first (a folder inside the home folder
    before the home folder), in both spellings of the separator."""
    for folder in sorted({str(f) for f in folders if str(f)}, key=len, reverse=True):
        for spelled in {folder, folder.replace("\\", "/"), folder.replace("/", "\\")}:
            text = text.replace(spelled, "<folder>")
    return text
