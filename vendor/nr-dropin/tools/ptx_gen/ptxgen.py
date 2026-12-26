# MIT License
#
# Copyright (c) 2026 maan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Derived from reference/open-dlss/scripts/ptx/ptxgen.py (commit b9d4f7e8dc04a946a60207db73330177a586f1f1).
# Parameterized by target SM, PTX ISA version, tile shape, pipeline depth, and precision.

"""Minimal parameterized PTX emitter for nr_dropin V2/V1 kernel templates."""


DEFAULT_PTX_VERSION_FOR_SM = {
    "sm_75": "6.5",
    "sm_80": "7.0",
    "sm_86": "7.1",
    "sm_89": "8.0",
    "sm_120": "8.7",
}


class KernelConfig:
    """Compile-time specialization parameters passed to kernel templates."""

    def __init__(self, target="sm_75", version=None, tile_m=64, tile_n=64, tile_k=32,
                 stages=2, precision="f16", accum="f32"):
        self.target = target
        self.version = version or DEFAULT_PTX_VERSION_FOR_SM.get(target, "6.5")
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.tile_k = tile_k
        self.stages = stages
        self.precision = precision
        self.accum = accum


class Ptx:
    def __init__(self, target="sm_75", version=None):
        ver = version or DEFAULT_PTX_VERSION_FOR_SM.get(target, "6.5")
        self.target = target
        self.version = ver
        self.lines = [f".version {ver}", f".target {target}", ".address_size 64", ""]
        self.body = []
        self.counter = {}
        self.labels = 0
        self._entry = None

    def reg(self, kind):
        prefix = {
            "b32": "r", "b64": "rd", "pred": "p", "f32": "f",
            "b16": "h", "f16x2": "hx", "u32": "u", "f16": "hf",
        }[kind]
        n = self.counter.get(kind, 0)
        self.counter[kind] = n + 1
        return f"%{prefix}{n}"

    def regs(self, kind, count):
        return [self.reg(kind) for _ in range(count)]

    def label(self, base="L"):
        self.labels += 1
        return f"{base}_{self.labels}"

    def emit(self, text):
        self.body.append("  " + text)

    def comment(self, text):
        self.body.append("  // " + text)

    def entry(self, name, params, shared_bytes=0, max_threads=None, max_regs=None, dynamic_shared=False):
        decl = ", ".join(f".param .{t} {n}" for t, n in params)
        header = f".visible .entry {name}({decl})"
        if max_threads:
            header += f"\n.maxntid {max_threads}, 1, 1"
        if max_regs:
            header += f"\n.maxnreg {max_regs}"
        self._entry = (header, 0 if dynamic_shared else shared_bytes)
        if dynamic_shared:
            self.lines.append(f"// dynamic_shared {shared_bytes}")
            self.lines.append(".extern .shared .align 128 .b8 smem[];")

    def finish(self):
        header, shared_bytes = self._entry
        regdecl = []
        for kind, count in self.counter.items():
            ptxtype = {
                "b32": ".b32", "b64": ".b64", "pred": ".pred", "f32": ".f32",
                "b16": ".b16", "f16x2": ".b32", "u32": ".u32", "f16": ".f16",
            }[kind]
            prefix = {
                "b32": "r", "b64": "rd", "pred": "p", "f32": "f",
                "b16": "h", "f16x2": "hx", "u32": "u", "f16": "hf",
            }[kind]
            regdecl.append(f"  .reg {ptxtype} %{prefix}<{count}>;")
        shared = f"  .shared .align 128 .b8 smem[{shared_bytes}];" if shared_bytes else ""
        parts = ["\n".join(self.lines), header, "{", "\n".join(regdecl)]
        if shared:
            parts.append(shared)
        parts.append("\n".join(self.body))
        parts.append("}")
        return "\n".join(parts) + "\n"

    def load_param_u64(self, name):
        r = self.reg("b64")
        self.emit(f"ld.param.u64 {r}, [{name}];")
        return r

    def load_param_u32(self, name):
        r = self.reg("b32")
        self.emit(f"ld.param.u32 {r}, [{name}];")
        return r

    def load_param_f32(self, name):
        r = self.reg("f32")
        self.emit(f"ld.param.f32 {r}, [{name}];")
        return r

    def special(self, sreg):
        r = self.reg("b32")
        self.emit(f"mov.u32 {r}, %{sreg};")
        return r

    def imm32(self, value):
        r = self.reg("b32")
        self.emit(f"mov.u32 {r}, {value};")
        return r

    def op32(self, opcode, a, b):
        r = self.reg("b32")
        self.emit(f"{opcode} {r}, {a}, {b};")
        return r

    def add32(self, a, b): return self.op32("add.u32", a, b)
    def sub32(self, a, b): return self.op32("sub.u32", a, b)
    def mul32(self, a, b): return self.op32("mul.lo.u32", a, b)
    def and32(self, a, b): return self.op32("and.b32", a, b)
    def or32(self, a, b):  return self.op32("or.b32", a, b)
    def xor32(self, a, b): return self.op32("xor.b32", a, b)
    def shl32(self, a, b): return self.op32("shl.b32", a, b)
    def shr32(self, a, b): return self.op32("shr.u32", a, b)

    def mad32(self, a, b, c):
        r = self.reg("b32")
        self.emit(f"mad.lo.u32 {r}, {a}, {b}, {c};")
        return r

    def mad_wide(self, a, b, c64):
        r = self.reg("b64")
        self.emit(f"mad.wide.u32 {r}, {a}, {b}, {c64};")
        return r

    def add64(self, a, b):
        r = self.reg("b64")
        self.emit(f"add.u64 {r}, {a}, {b};")
        return r

    def widen(self, a):
        r = self.reg("b64")
        self.emit(f"cvt.u64.u32 {r}, {a};")
        return r

    def setp(self, cmp_op, a, b):
        p = self.reg("pred")
        self.emit(f"setp.{cmp_op} {p}, {a}, {b};")
        return p

    def selp32(self, p, a, b):
        r = self.reg("b32")
        self.emit(f"selp.b32 {r}, {a}, {b}, {p};")
        return r

    def shared_addr(self, byte_offset_reg):
        r = self.reg("b32")
        self.emit(f"mov.u32 {r}, smem;")
        return self.add32(r, byte_offset_reg)
