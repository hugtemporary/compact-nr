"""ctypes binding of vulkan/src/api.h (nr_vulkan.dll, or the product DLL)."""
import ctypes as C
from pathlib import Path

NR_RESET, NR_MOTION, NR_INTENSITY = 1, 2, 4
P, U, F = C.c_void_p, C.c_uint32, C.c_float


class Frame(C.Structure):
    _fields_ = [("size", U), ("flags", U), ("input", P), ("output", P), ("motion", P), ("motion_width", U), ("motion_height", U),
                ("motion_scale_x", F), ("motion_scale_y", F), ("intensity", F), ("gpu_ms", F)]


class Params(C.Structure):
    _fields_ = [("size", U), ("auto_mask", U), ("style", F), ("tone", F), ("structure", F), ("skin", F), ("noise", F), ("blend", F),
                ("main_gain", F), ("full_skip", F), ("skip", F * 5)]


def load(path):
    dll = C.WinDLL(str(Path(path).resolve()))
    for name, args, result in [
        ("nr_vk_create", [C.c_wchar_p, U, U, U, U, C.POINTER(P)], C.c_int), ("nr_vk_destroy", [P], None),
        ("nr_vk_frame", [P, C.POINTER(Frame)], C.c_int), ("nr_vk_set_params", [P, C.POINTER(Params)], C.c_int),
        ("nr_vk_bench", [P, U, C.POINTER(F)], C.c_int), ("nr_vk_error", [], C.c_char_p), ("nr_vk_path", [P], C.c_char_p),
        ("nr_vk_history_ok", [P], C.c_int), ("nr_vk_profile", [P, C.c_char_p, U], U), ("nr_vk_report", [C.c_char_p, U], U), ("nr_vk_log", [P, C.c_char_p, U], U),
        ("nr_vk_validation", [], U),
    ]:
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, result
    return dll


def text(fn, *args):
    size = fn(*args, None, 0)
    buffer = C.create_string_buffer(size)
    fn(*args, buffer, size)
    return buffer.value.decode("utf-8", "replace")


class Engine:
    def __init__(self, dll, weights, width, height, guide=(1, 1)):
        self.dll, self.width, self.height, self.handle = dll, width, height, P()
        if dll.nr_vk_create(str(weights), width, height, guide[0], guide[1], C.byref(self.handle)):
            raise RuntimeError(dll.nr_vk_error().decode("utf-8", "replace"))
        self.path = dll.nr_vk_path(self.handle).decode()

    def frame(self, rgba, motion=None, scale=(0.0, 0.0), reset=False, intensity=None):
        """rgba: contiguous uint8 [h][w][4]; motion: contiguous float32 [h][w][2]. Returns (picture, ms on the card)."""
        import numpy as np
        out = np.empty_like(rgba)
        f = Frame(C.sizeof(Frame), NR_RESET if reset else 0, rgba.ctypes.data, out.ctypes.data)
        if motion is not None:
            f.flags |= NR_MOTION
            f.motion, f.motion_height, f.motion_width = motion.ctypes.data, motion.shape[0], motion.shape[1]
            f.motion_scale_x, f.motion_scale_y = scale
        if intensity is not None:
            f.flags |= NR_INTENSITY
            f.intensity = intensity
        self.check(self.dll.nr_vk_frame(self.handle, C.byref(f)))
        return out, f.gpu_ms

    def bench(self, frames):
        times = (F * frames)()
        self.check(self.dll.nr_vk_bench(self.handle, frames, times))
        return list(times)

    def params(self, **values):
        p = Params(C.sizeof(Params), 1, 2, 1, 1, -1, 1, 1, 1, 1, (F * 5)(1, 1, 1, 1, 1))
        for key, value in values.items():
            setattr(p, key, (F * 5)(*value) if key == "skip" else value)
        self.check(self.dll.nr_vk_set_params(self.handle, C.byref(p) if values else None))

    def check(self, status):
        if status:
            raise RuntimeError(self.dll.nr_vk_error().decode("utf-8", "replace"))

    def close(self):
        if self.handle:
            self.dll.nr_vk_destroy(self.handle)
            self.handle = P()
