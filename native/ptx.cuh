// nr-dropin's PTX kernels inside this engine (DECISIONS D28 step 2, REFERENCES R6).
//
// nr-dropin's kernels are PTX text made by the generators of vendor/nr-dropin/tools/ptx_gen. Its own engine starts
// them from Vulkan; here the same text is loaded by the CUDA driver (cuModuleLoadDataEx, in the context the runtime
// made) and started with cuLaunchKernel on the engine's stream, where the pipeline runs. Such a launch is captured
// into the frame's graph like a runtime launch (a kernel node with the same CUfunction; docs/measurements/2026-12-24.md),
// so flow.cuh sees it as a kernel it does not know (launched whole) and NR_NODES=1 times it like any other node.
//
// - The text is in the DLL: tools/ptx/build.py --embed (run by compile.cmd before nvcc) generates the kernels named in
//   `embedded[]` below and writes build/ptx_embed.cpp, a table of NrPtxSource. Nothing is read from disk at run time.
//   Text, not what ptxas assembled: an assembled module runs on one architecture family only, the driver keeps what it
//   compiled in its cache (so only an engine's first creation on a machine pays), and the cost is small (measured:
//   swarm/merge/t1/REPORT.md).
// - A kernel is loaded at engine creation, for the stage that asks for it. A text the driver refuses is an error of
//   creation that carries the driver's log, not a crash. The log file names every kernel loaded and what it runs.
// - A kernel written for sm_75 carries Turing's register limit (.maxnreg). On a newer card the limit is dropped before
//   loading, as nr-dropin does (uncapped() of tools/ptx/build.py; the one kernel that keeps a limit there has it in
//   NrPtxSource::newer_maxnreg).
// - "// dynamic_shared N" of a text is the dynamic shared memory its launches ask for; the block size of a launch is
//   the text's .maxntid. Both come with the table. The grid is the caller's.
// - launch() checks the number and the sizes of its arguments against the text's .param list: a wrong list is an
//   error at the first launch (the warm-up pass of creation), not a wild read on the card.
//
// To add a kernel: its name in `embedded[]`; `handle = modules.load(name, sm, "what it runs")` at creation;
// `modules.launch(handle, stream, gx, gy, gz, args...)` where the pipeline runs, with the arguments in the order of
// the generator's "Params:" line (pointers and 32-bit values, exactly those types).
// A tuner's variant of a kernel is a text under another name with the same entry point (build.py --embed-extra):
// find(name) says whether this build holds it, and product() takes its launch geometry from the tile in its name.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "log.cuh"

// build/ptx_embed.cpp (generated). Texts end with a zero byte; `bytes` does not count it.
struct NrPtxSource { const char *name, *entry, *arch, *text; unsigned bytes, threads, dynamic_shared, newer_maxnreg; };
extern "C" {
extern const NrPtxSource nr_ptx_sources[];
extern const unsigned nr_ptx_source_count;
extern const char* const nr_ptx_notices;   // vendor/nr-dropin/LICENSE and THIRD_PARTY_NOTICES.md
}

namespace ptx {

// The kernels of nr-dropin that this engine names. tools/ptx/build.py --embed reads this list: one name per line.
inline const char* const embedded[] = {
    // Global blocks (1024 channels) of nr-dropin's path ptx_v2: m16n8k16, operands and weights in natural order.
    "gemm_wide_f16_192x128_silu_ptx",            // expand + activation
    "gemm_wide_f16_192x128_part_ptx",            // contract, as partial sums over K
    "wide_sum_f16_ptx",                          // their sum + residual * gain (also on the m16n8k8 path)
    "gemm_wide_f16_144x128_ptx",                 // QKV
    "global_attn_wide_f16_k16_ptx",              // attention
    "gemm_wide_f16_96x128_res_ptx",              // project + residual * gain
    "gemm_wide_f16_192x128_res_ptx",             // the same with the tile nr-dropin runs from 8192 rows on (a variant here: NR_PTX_PICK)
    // The same stage of its path ptx_v2_k8: m16n8k8, weights in nr-dropin's fragment order (frag_order below).
    "gemm_frag_f16_k8_128x64_staged_silu_ptx",
    "gemm_frag_f16_k8_128x64_staged_part_ptx",
    "gemm_frag_f16_k8_128x64_staged_ptx",
    "global_attn_lr_f16_k8_ptx",
    "gemm_frag_f16_k8_128x64_staged_res_ptx",
    // The 512-channel level as its v2_block() runs it. ptx_v2: with the 96x128_res and 144x128 products above.
    "gemm_f16_64x128x32_k16_f16acc_ptx",         // expand, value, the down and up linears
    "mlp_split_l4_f16_k16_f16acc_ptx",           // grouped expand + activation + mid
    "window_attn_f16_k16_f16acc_ptx",
    "dwconv3x3_f16x2_rows_ptx",                  // r5/hmid: with the first and the last row of the launch, for the bands of flow.cuh
    "upsample_add_f16_ptx",                      // decoder merge (NR_PTX8)
    "upsample_add_f16_rows_ptx",                 // the same with the first and the last row (both FP16 paths)
    // ptx_v2_k8: with the staged fragment-order products above.
    "mlp_split_l4_lr_f16_k8_ptx",
    "window_attn_f16_k8_f16acc_ptx",
    "dwconv3x3_lr_f16x2_rows_ptx",
    // m2/p8: nr-dropin's FP8 path (ptx_v1: m16n8k32 E4M3, sm_89 and newer), the stages of NR_PTX8. Global blocks:
    "gemm_e4m3_64x128x64_o8_f16acc_ptx",         // the first block's expand + activation, from the FP16 state
    "gemm_wide_e4m3_192x128_silu_o8_ptx",        // expand + activation
    "gemm_wide_e4m3_192x128_part_ptx",           // contract, as partial sums over K
    "wide_sum_f16_o8_ptx",                       // their sum + residual * gain, as FP16 and as E4M3
    "gemm_wide_e4m3_96x192_ptx",                 // QKV
    "global_attn_wide_e4m3_ptx",                 // attention
    "gemm_e4m3_64x128x64_a8_dual_f16acc_ptx",    // project + residual * gain, as FP16 and as E4M3
    "gemm_e4m3_64x128x64_a8_f16acc_ptx",         // the same in the last block, FP16 only
    // m2/p8: the 512-channel level as its v1_block() runs it, with the 64x128x64 products above and upsample_add_f16.
    "gemm_e4m3_pool_128x128_a8_f16acc_ptx",      // 2x2 average of the E4M3 state of the level below + down.3
    "gemm_e4m3_64x128x64_f16acc_ptx",            // QKV, up.3
    "mlp_split_l4_io8_e4m3_f16acc_ptx",          // grouped expand + activation + mid
    "window_attn_o8_e4m3_f16acc_ptx",
    "dwconv3x3_io8_e4m3_f16acc_ptx",
    // m2/p8 end
    // m2/p16: the levels of 256, 128 and 64 channels (NR_PTX bits 8, 16, 32), as record_v2_net() and v2_block() run them.
    "ffn_expmid_f16_k16_ptx",                    // 256: expand + activation + grouped mid (ptx_v2)
    "ffn_expmid_frag_f16_k8_ptx",                // the same, weights in fragment order (ptx_v2_k8)
    "ffn_expmid_fold_f16_k16_ptx",               // r5/hmid: the same on the operand of the down linear, with expand * down (NR_PTX_FOLD)
    "ffn_expmid_frag_fold_f16_k8_ptx",
    "down_row_c128_f16_k16_ptx",                 // 2x2 average + down linear into 256 channels; weights in fragment order on both paths
    "down_row_c128_f16_k8_ptx",
    "gemm_lr_f16_k8_ptx",                        // the up linear into 32 channels on the m16n8k8 path
    "down_row_c64_f16_k16_ptx",                  // 128: 2x2 average + down linear into the level
    "down_row_c64_f16_k8_ptx",
    "ffn_row_c128_qkv_f16_k16_ptx",              // window block: feed-forward + QKV (row kernels: weights in fragment order on both paths)
    "ffn_row_c128_qkv_f16_k8_ptx",
    "ffn_row_c128_value_f16_k16_ptx",            // DWConv block: feed-forward + value
    "ffn_row_c128_value_f16_k8_ptx",
    "ffn_row_c128_up_qkv_f16_k16_ptx",           // decoder's window block: merge + feed-forward + QKV
    "ffn_row_c128_up_qkv_f16_k8_ptx",
    "dw_project_c128_f16_k16_ptx",               // depthwise 3x3 + projection + residual * gain
    "dw_project_c128_f16_k8_ptx",
    "down_row_c32_f16_k16_ptx",                  // 64: 2x2 average + down linear into the level
    "down_row_c32_f16_k8_ptx",
    "ffn_row_c64_f16_k16_ptx",                   // window block: feed-forward
    "ffn_row_c64_f16_k8_ptx",
    "window_block_c64_f16_k16_ptx",              // QKV + window attention + projection + residual * gain
    "window_block_c64_f16_k8_ptx",
    "ffn_row_c64_value_f16_k16_ptx",             // DWConv block: feed-forward + value
    "ffn_row_c64_value_f16_k8_ptx",
    "ffn_row_c64_up_f16_k16_ptx",                // decoder's window block: merge + feed-forward
    "ffn_row_c64_up_f16_k8_ptx",
    "dw_project_c64_f16_k16_ptx",
    "dw_project_c64_f16_k8_ptx",
    // end m2/p16
    // m2/p32: the 32-channel blocks (ptx32.cuh; NR_PTX bits 64 and 128). ptx_v2: one kernel a block.
    "block_c32_lift_avg_f16_k16_ptx",            // first: lift, block, 2x2 average
    "block_c32_std_f16_k16_ptx",                 // encoder.0.0, encoder.0.1, decoder.0.1
    "block_c32_up_f16_k16_ptx",                  // decoder.0.0: upsample + skip * gain in front
    "block_c32_up_head_f16_k16_ptx",             // last: the same in front, the head behind
    // ptx_v2_k8: the feed-forward with the block's input stage, then value + depthwise 3x3 + projection.
    "ffn_c32_lift_folded_lr_f16_k8_ptx",
    "ffn_c32_std_f16_k8_ptx",
    "ffn_c32_up_lr_f16_k8_ptx",
    "dwblk_c32_avg_lr_f16_k8_ptx",
    "dwblk_c32_std_lr_f16_k8_ptx",
    "dwblk_c32_head_lr_f16_k8_ptx",
    // m2/p32 end
};

// FP16 weights [N][K] -> nr-dropin's fragment order [N / 8][K / 32][32 lanes][8 values], which its sm_75 products read
// (append_fragments() of vendor/nr-dropin/dll/src/nr_weights.cpp is the reference). One thread per 16-byte chunk.
__global__ void frag_order(const uint4* input, uint4* output, int n, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_tile = k / 32 * 32;   // chunks of a tile of 8 rows
    if (i >= n / 8 * per_tile) return;
    const int tile = i / per_tile, step = i % per_tile / 32, lane = i % 32, g = lane >> 2;
    const int row = 32 * (tile / 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4);
    output[i] = input[(static_cast<size_t>(row) * k + 32 * step + 8 * (lane & 3)) / 8];
}

// m2/p16: [N][K] -> fragment order after natural_k() of row_f16.py (value 2q + b of lane t <- column 8q + 2t + b of
// the lane's 32): "project.natfrag" of nr_weights.cpp, read by window_block_c64. One thread per value.
__global__ void frag_order_natural_k(const unsigned short* input, unsigned short* output, int n, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int per_tile = k / 32 * 256;   // values of a tile of 8 rows
    if (i >= n / 8 * per_tile) return;
    const int tile = i / per_tile, step = i % per_tile / 256, lane = i % 256 / 8, v = i % 8, g = lane >> 2, t = lane & 3;
    const int row = 32 * (tile / 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4);
    output[i] = input[static_cast<size_t>(row) * k + 32 * step + 8 * (v >> 1) + 2 * t + (v & 1)];
}
// m2/p16: depthwise taps [C][9] -> [C / 8][9][8], as nr-dropin's dw_project kernels read them ("dwconv.taps").
__global__ void row_taps(const unsigned short* input, unsigned short* output, int c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= c * 9) return;
    const int channel = i / 9, tap = i % 9;
    output[channel / 8 * 72 + tap * 8 + channel % 8] = input[i];
}

inline const NrPtxSource* find(const char* name) {
    for (unsigned i = 0; i < nr_ptx_source_count; ++i) if (!std::strcmp(nr_ptx_sources[i].name, name)) return nr_ptx_sources + i;
    return nullptr;
}

class Modules {
public:
    Modules() = default;
    Modules(const Modules&) = delete;
    Modules& operator=(const Modules&) = delete;
    ~Modules() { unload(); }

    // Loads the kernel `name` for a card of compute capability `sm` (75, 80, 89, 120, ...) in the current context and
    // returns its handle. `stage`: what it runs, for the log. Loading a kernel twice gives the same handle.
    int load(const char* name, int sm, const char* stage) {
        for (size_t i = 0; i < kernels_.size(); ++i) {
            if (std::strcmp(kernels_[i].source->name, name)) continue;
            if (kernels_[i].stage.find(stage) == std::string::npos) kernels_[i].stage += std::string("; ") + stage;
            return static_cast<int>(i);
        }
        const NrPtxSource* source = find(name);
        if (!source) throw std::runtime_error(std::string("PTX kernel ") + name + " is not in this build (ptx.cuh, embedded[])");
        const int needs = std::atoi(source->arch + 3);   // "sm_75"
        if (sm < needs) throw std::runtime_error(std::string("PTX kernel ") + name + " needs " + source->arch + " or newer");
        CUcontext context = nullptr;
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context) throw std::runtime_error("PTX kernels: no CUDA context on this thread");
        Kernel kernel;
        kernel.source = source;
        kernel.stage = stage;
        std::string text(source->text, source->bytes);
        if (needs == 75 && sm > 75) kernel.uncapped = uncap(text, source->newer_maxnreg);
        signature(text, source->entry, kernel);
        tile(source->entry, kernel);
        std::vector<char> log(16384, '\0');
        CUjit_option options[] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_WALL_TIME};
        void* values[] = {log.data(), reinterpret_cast<void*>(log.size()), nullptr};
        const auto started = std::chrono::steady_clock::now();
        CUresult result = cuModuleLoadDataEx(&kernel.module, text.c_str(), 3, options, values);
        if (result != CUDA_SUCCESS) {
            log.back() = '\0';
            throw std::runtime_error(std::string("PTX kernel ") + name + ": the driver refused the text (" + error_name(result) + ")" +
                                     (log[0] ? std::string(": ") + log.data() : std::string()));
        }
        std::memcpy(&kernel.compile_ms, &values[2], sizeof(float));   // CU_JIT_WALL_TIME overwrites the option's value with a float
        result = cuModuleGetFunction(&kernel.function, kernel.module, source->entry);
        kernel.load_ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (result != CUDA_SUCCESS) {
            cuModuleUnload(kernel.module);
            throw std::runtime_error(std::string("PTX kernel ") + name + ": no entry point " + source->entry + " (" + error_name(result) + ")");
        }
        kernels_.push_back(kernel);
        return static_cast<int>(kernels_.size() - 1);
    }

    // The block size of a kernel: the attention kernels' query tile follows from it (16 queries a warp).
    unsigned threads(int handle) const { return kernels_.at(handle).source->threads; }

    // r5/hmid: a launch of a kernel that may take the rows it computes as its last two parameters (the _rows kernels, which
    // flow.cuh launches in bands): the whole field, 0 to `height`. A tuner's variant without them gets the arguments alone.
    template<class... A> void launch_rows(int handle, cudaStream_t stream, unsigned gx, unsigned height, const A&... args) const {
        const unsigned row0 = 0;
        if (kernels_.at(handle).sizes.size() == sizeof...(A) + 2) launch(handle, stream, gx, 1, 1, args..., row0, height);
        else launch(handle, stream, gx, 1, 1, args...);
    }

    // One launch on `stream` with the kernel's block size and dynamic shared memory. The arguments are the kernel's
    // parameters in order, each a pointer or a 32-bit value.
    template<class... A> void launch(int handle, cudaStream_t stream, unsigned gx, unsigned gy, unsigned gz, const A&... args) const {
        const Kernel& kernel = kernels_.at(handle);
        static_assert(((sizeof(A) == 4 || sizeof(A) == 8) && ...), "a PTX kernel's parameters are pointers and 32-bit values");
        const unsigned char sizes[] = {static_cast<unsigned char>(sizeof(A))...};
        if (sizeof...(A) != kernel.sizes.size() || std::memcmp(sizes, kernel.sizes.data(), sizeof...(A))) {
            throw std::runtime_error(std::string("PTX kernel ") + kernel.source->name + ": the launch's arguments do not match its parameters");
        }
        void* params[] = {const_cast<void*>(static_cast<const void*>(&args))...};
        const CUresult result = cuLaunchKernel(kernel.function, gx, gy, gz, kernel.source->threads, 1, 1, kernel.source->dynamic_shared,
                                               reinterpret_cast<CUstream>(stream), params, nullptr);
        if (result != CUDA_SUCCESS) throw std::runtime_error(std::string("PTX kernel ") + kernel.source->name + ": launch failed (" + error_name(result) + ")");
    }

    // Out[M][N] = A[M][K] . B[N][K]^T on one of nr-dropin's FP16 product kernels, with the launch geometry of the
    // kernel's tile (the <bm>x<bn> of its entry point): grid (ceil(M / bm), N / bn, splits), as nr-dropin's v2_gemm().
    //   gemm_wide_f16_<bm>x<bn>[_part][_silu][_res]_ptx   A, B, Out in natural order (wide_gemm.py)
    //   gemm_frag_f16_k8_<bm>x<bn>[_staged][_part|_silu|_res]_ptx   B in fragment order (frag_gemm.py); when M > N the
    //       grid is (N / bn, ceil(M / bm), splits), so that the blocks that share rows of A start together
    //   gemm_f16_<bm>x<bn>x32_k16_f16acc_ptx, gemm_lr_f16_k8_ptx (128 x 64)   natural order; + res * gain when res is given
    // k_per: the K values of one split (K when the kernel is not a _part one). res, gain: for the kernels that add them.
    void product(int handle, cudaStream_t stream, const void* a, const void* b, void* out, unsigned M, unsigned N, unsigned K,
                 unsigned k_per, unsigned splits = 1, const void* res = nullptr, const void* gain = nullptr) const {
        const Kernel& kernel = kernels_.at(handle);
        if (!kernel.bm || (!kernel.flags && N % kernel.bn)) throw std::runtime_error(std::string("PTX kernel ") + kernel.source->name + ": not a product kernel for this shape");
        const unsigned gx = (M + kernel.bm - 1) / kernel.bm, gy = (N + kernel.bn - 1) / kernel.bn;
        if (kernel.frag) {
            const unsigned by_columns = M > N ? 1 : 0;
            launch(handle, stream, by_columns ? gy : gx, by_columns ? gx : gy, splits, a, b, out, res, gain, M, N, K, k_per, by_columns);
        } else if (kernel.flags) {
            const unsigned flags = res ? 2 : 0;   // 1 would be the activation
            launch(handle, stream, gx, gy, 1, a, b, out, res, gain, M, N, K, flags);
        } else if (kernel.res) {
            launch(handle, stream, gx, gy, splits, a, b, out, M, N, K, k_per, res, gain);
        } else {
            launch(handle, stream, gx, gy, splits, a, b, out, M, N, K, k_per);
        }
    }

    const char* name(int handle) const { return kernels_.at(handle).source->name; }
    float load_ms(int handle) const { return kernels_.at(handle).load_ms; }         // cuModuleLoadDataEx + cuModuleGetFunction
    float compile_ms(int handle) const { return kernels_.at(handle).compile_ms; }   // the driver's compiler, by its own clock
    size_t count() const { return kernels_.size(); }

    // One line per kernel into the log file.
    void log_summary() const {
        if (kernels_.empty() || !nrlog::on()) return;
        float compile = 0, load = 0;
        size_t bytes = 0;
        for (const Kernel& k : kernels_) { compile += k.compile_ms; load += k.load_ms; bytes += k.source->bytes; }
        nrlog::line("ptx: %zu kernels of nr-dropin (MIT; its notices are in this DLL, %zu bytes) loaded from %zu bytes of embedded text in %.1f ms, %.1f ms of it in the driver's compiler",
                    kernels_.size(), std::strlen(nr_ptx_notices), bytes, load, compile);
        for (const Kernel& k : kernels_) {
            nrlog::line("ptx:   %s (%s%s, %u threads a block, %u bytes of dynamic shared memory, %.1f ms to load): %s", k.source->name, k.source->arch,
                        k.uncapped ? ", register limit dropped for this card" : "", k.source->threads, k.source->dynamic_shared, k.load_ms, k.stage.c_str());
        }
    }

    // With the engine: after the graphs that hold these functions are destroyed, in the context that loaded them.
    void unload() {
        for (Kernel& k : kernels_) if (k.module) cuModuleUnload(k.module);
        kernels_.clear();
    }

private:
    struct Kernel {
        const NrPtxSource* source = nullptr;
        std::string stage;
        CUmodule module = nullptr;
        CUfunction function = nullptr;
        std::vector<unsigned char> sizes;   // bytes of each parameter, in order
        unsigned bm = 0, bn = 0;            // product kernels: rows and columns of a block
        bool frag = false, res = false, flags = false, uncapped = false;   // flags: the generic products, whose last parameter says what to add
        float compile_ms = 0, load_ms = 0;
    };
    std::vector<Kernel> kernels_;

    static std::string error_name(CUresult result) {
        const char* text = nullptr;
        return cuGetErrorString(result, &text) == CUDA_SUCCESS && text ? text : "CUDA error " + std::to_string(static_cast<int>(result));
    }
    // Drops the ".maxnreg <n>" line of an sm_75 text (or sets it to `keep`). True when the text had one.
    static bool uncap(std::string& text, unsigned keep) {
        const size_t at = text.find("\n.maxnreg ");
        if (at == std::string::npos) return false;
        const size_t end = text.find('\n', at + 1);
        text.replace(at + 1, end - at - 1, keep ? ".maxnreg " + std::to_string(keep) : std::string());
        return true;
    }
    // The parameter sizes of ".visible .entry <entry>(.param .u64 pA, .param .u32 M, ...)".
    static void signature(const std::string& text, const char* entry, Kernel& kernel) {
        const std::string head = std::string(".entry ") + entry + "(";
        const size_t at = text.find(head);
        const size_t end = at == std::string::npos ? at : text.find(')', at);
        if (end == std::string::npos) throw std::runtime_error(std::string("PTX kernel ") + kernel.source->name + ": no .entry line for " + entry);
        for (size_t p = text.find(".param .", at); p != std::string::npos && p < end; p = text.find(".param .", p + 1)) {
            const int bits = std::atoi(text.c_str() + p + 9);   // ".param .u64": the digits behind the type's letter
            if (bits != 32 && bits != 64) throw std::runtime_error(std::string("PTX kernel ") + kernel.source->name + ": a parameter that is neither 32 nor 64 bits");
            kernel.sizes.push_back(static_cast<unsigned char>(bits / 8));
        }
    }
    // gemm_wide_f16_192x128_silu_ptx, gemm_frag_f16_k8_128x64_staged_ptx: the tile of a product kernel, from its entry point.
    static void tile(const char* name, Kernel& kernel) {
        if (!std::strcmp(name, "gemm_lr_f16_k8_ptx")) { kernel.bm = 128; kernel.bn = 64; kernel.flags = true; return; }
        const bool wide = !std::strncmp(name, "gemm_wide_f16_", 14), frag = !std::strncmp(name, "gemm_frag_f16_k8_", 17);
        const bool generic = !wide && !frag && !std::strncmp(name, "gemm_f16_", 9) && std::strstr(name, "_f16acc") && !std::strstr(name, "_sk_");
        if (!wide && !frag && !generic) return;
        unsigned bm = 0, bn = 0;
        if (std::sscanf(name + (wide ? 14 : frag ? 17 : 9), "%ux%u", &bm, &bn) != 2 || !bm || !bn) return;
        kernel.bm = bm; kernel.bn = bn;
        kernel.frag = frag;
        kernel.flags = generic;
        kernel.res = std::strstr(name, "_res") != nullptr;
    }
};

}   // namespace ptx
