// Register limits and store hints of single kernels, by image (track tune-var, round 5). They change the machine code, never a result.
// Left to itself the assembler takes the registers it likes; for some kernels another limit gives a faster schedule. Which one is
// found by measurement only (tools/ptx/variants.py, `frame` mode of variants.cuh), on one card's code: the values below are the sm_120
// image's, measured on an RTX 5060 Laptop. The other images are compiled as before, without a limit.
//   NR_REGS(n): the limit n in the sm_120 image, nothing elsewhere. On an explicit specialization, whose body is the primary template's
//   (<kernel>_body): a limit on the template itself would hold for every instantiation, and any value, also 255, changes the code
//   of those that had none (65 kernels in a first try).
//   -DNR_FREE_REGS: a build without any of it, to compare.
#pragma once
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && !defined(NR_FREE_REGS)
#define NR_REGS(...) __maxnreg__(__VA_ARGS__)
#define NR_REGS_OR(older, ...) __maxnreg__((__VA_ARGS__))
#define NR_STREAM_STORES 1
#else
#define NR_REGS(...)
#define NR_REGS_OR(older, ...) __maxnreg__(older)
#define NR_STREAM_STORES 0
#endif

// 16 bytes to global memory. STREAM: as `st.global.cs` ("likely accessed once", PTX ISA, st), a hint to the cache only.
template<bool STREAM> __device__ __forceinline__ void store16(void* to, uint4 v) {
#if NR_STREAM_STORES
    if constexpr (STREAM) {
        asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(to), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
        return;
    }
#endif
    *reinterpret_cast<uint4*>(to) = v;
}
// 16 and 8 bytes from global memory. STREAM: as `ld.global.cs`, the same hint. Volatile: the load must stay behind its bounds check.
template<bool STREAM> __device__ __forceinline__ uint4 load16(const void* from) {
#if NR_STREAM_STORES
    if constexpr (STREAM) {
        uint4 v;
        asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from));
        return v;
    }
#endif
    return *reinterpret_cast<const uint4*>(from);
}
template<bool STREAM> __device__ __forceinline__ uint2 load8(const void* from) {
#if NR_STREAM_STORES
    if constexpr (STREAM) {
        uint2 v;
        asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(from));
        return v;
    }
#endif
    return *reinterpret_cast<const uint2*>(from);
}
