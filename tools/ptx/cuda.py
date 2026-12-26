"""The CUDA driver, as much of it as loading a PTX module and launching its kernel needs (ctypes on nvcuda.dll).

nr-dropin starts its PTX kernels from Vulkan (VK_NV_cuda_kernel_launch). The same text loads with cuModuleLoadDataEx
and starts with cuLaunchKernel: that is how this project's engine runs them (DECISIONS D28), and what the checks and
timings in this folder use. No toolkit is needed for it, only the display driver.

    cu = Cuda()
    f = cu.kernel(ptx_text, "upsample_add_f16_ptx")          # the driver compiles the text for this card
    a = cu.upload(numpy_array); out = cu.alloc(nbytes)
    cu.launch(f, (grid_x, 1, 1), 256, [a, out, u32(w)])      # arguments: device pointers and ctypes values, in order
    ms = cu.time(f, grid, threads, args, repeats=50)         # median milliseconds on the card, by events
"""
import ctypes as C
import re
import statistics

import numpy as np

u32, u64, f32 = C.c_uint32, C.c_uint64, C.c_float
_JIT_ERROR_LOG_BUFFER, _JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 5, 6


class CudaError(RuntimeError):
    pass


class Function(C.c_void_p):
    """A kernel's handle; `shared` is the dynamic shared memory its launches ask for."""
    shared = 0


class Cuda:
    def __init__(self, device=0):
        self.lib = C.WinDLL("nvcuda.dll")
        self.lib.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p] * 3
        self.lib.cuMemcpyHtoD_v2.argtypes = [u64, C.c_void_p, C.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, u64, C.c_size_t]
        self.lib.cuMemsetD8_v2.argtypes = [u64, C.c_ubyte, C.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [u64]
        self._ok(self.lib.cuInit(0), "cuInit")
        dev = C.c_int()
        self._ok(self.lib.cuDeviceGet(C.byref(dev), device), "cuDeviceGet")
        self.device = dev
        name = C.create_string_buffer(128)
        self._ok(self.lib.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
        self.name = name.value.decode()
        major, minor, sms = C.c_int(), C.c_int(), C.c_int()
        for target, attribute in ((major, 75), (minor, 76), (sms, 16)):      # compute capability major, minor; SM count
            self._ok(self.lib.cuDeviceGetAttribute(C.byref(target), attribute, dev), "cuDeviceGetAttribute")
        self.sm, self.sm_count = major.value * 10 + minor.value, sms.value
        self.context = C.c_void_p()
        self._ok(self.lib.cuDevicePrimaryCtxRetain(C.byref(self.context), dev), "cuDevicePrimaryCtxRetain")
        self._ok(self.lib.cuCtxSetCurrent(self.context), "cuCtxSetCurrent")
        self._modules, self._buffers = [], []

    def _ok(self, code, what):
        if code:
            text = C.c_char_p()
            self.lib.cuGetErrorString(code, C.byref(text))
            raise CudaError(f"{what}: {text.value.decode() if text.value else code}")

    # ---- modules ---------------------------------------------------------------------------------------------
    def kernel(self, image, entry):
        """A kernel of a PTX text (str) or of an assembled module (bytes). Returns a handle for launch()."""
        data = image.encode("utf-8") + b"\0" if isinstance(image, str) else bytes(image)
        log = C.create_string_buffer(16384)
        options = (C.c_int * 2)(_JIT_ERROR_LOG_BUFFER, _JIT_ERROR_LOG_BUFFER_SIZE_BYTES)
        values = (C.c_void_p * 2)(C.cast(log, C.c_void_p), C.c_void_p(len(log)))
        module = C.c_void_p()
        code = self.lib.cuModuleLoadDataEx(C.byref(module), data, 2, options, values)
        if code:
            self._ok(code, f"cuModuleLoadDataEx({entry})\n{log.value.decode(errors='replace')}")
        self._modules.append(module)
        function = Function()
        self._ok(self.lib.cuModuleGetFunction(C.byref(function), module, entry.encode()), f"cuModuleGetFunction({entry})")
        if isinstance(image, str) and (m := re.search(r"(?m)^// dynamic_shared (\d+)", image)):
            function.shared = int(m.group(1))
        return function

    # ---- memory ----------------------------------------------------------------------------------------------
    def alloc(self, nbytes, fill=None):
        """Device memory; `fill` is a byte value it is set to. Returns the address as a c_uint64."""
        p = u64()
        self._ok(self.lib.cuMemAlloc_v2(C.byref(p), C.c_size_t(max(int(nbytes), 16))), f"cuMemAlloc({nbytes})")
        self._buffers.append(p)
        if fill is not None:
            self._ok(self.lib.cuMemsetD8_v2(p, C.c_ubyte(fill), C.c_size_t(int(nbytes))), "cuMemsetD8")
        return p

    def upload(self, array):
        array = np.ascontiguousarray(array)
        p = self.alloc(array.nbytes)
        self._ok(self.lib.cuMemcpyHtoD_v2(p, array.ctypes.data_as(C.c_void_p), C.c_size_t(array.nbytes)), "cuMemcpyHtoD")
        return p

    def download(self, p, dtype, shape):
        out = np.empty(shape, dtype=dtype)
        self._ok(self.lib.cuMemcpyDtoH_v2(out.ctypes.data_as(C.c_void_p), p, C.c_size_t(out.nbytes)), "cuMemcpyDtoH")
        return out

    def free_all(self):
        for p in self._buffers:
            self.lib.cuMemFree_v2(p)
        self._buffers.clear()

    # ---- launches --------------------------------------------------------------------------------------------
    @staticmethod
    def _params(args):
        keep = [a if isinstance(a, (u32, u64, f32, C.c_int32)) else u64(int(a)) for a in args]
        return keep, (C.c_void_p * len(keep))(*[C.cast(C.pointer(a), C.c_void_p) for a in keep])

    def launch(self, function, grid, threads, args, sync=True):
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        keep, params = self._params(args)
        self._ok(self.lib.cuLaunchKernel(function, gx, gy, gz, threads, 1, 1, function.shared, None, params, None), "cuLaunchKernel")
        if sync:
            self._ok(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def time(self, function, grid, threads, args, repeats=50, warm=5, batch=1):
        """Median time on the card of `batch` launches in a row, in milliseconds per launch."""
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        keep, params = self._params(args)
        start, stop = C.c_void_p(), C.c_void_p()
        self._ok(self.lib.cuEventCreate(C.byref(start), 0), "cuEventCreate")
        self._ok(self.lib.cuEventCreate(C.byref(stop), 0), "cuEventCreate")
        times = []
        for i in range(warm + repeats):
            self._ok(self.lib.cuEventRecord(start, None), "cuEventRecord")
            for _ in range(batch):
                self._ok(self.lib.cuLaunchKernel(function, gx, gy, gz, threads, 1, 1, function.shared, None, params, None), "cuLaunchKernel")
            self._ok(self.lib.cuEventRecord(stop, None), "cuEventRecord")
            self._ok(self.lib.cuEventSynchronize(stop), "cuEventSynchronize")
            ms = C.c_float()
            self._ok(self.lib.cuEventElapsedTime(C.byref(ms), start, stop), "cuEventElapsedTime")
            if i >= warm:
                times.append(ms.value / batch)
        self.lib.cuEventDestroy_v2(start); self.lib.cuEventDestroy_v2(stop)
        return statistics.median(times)
