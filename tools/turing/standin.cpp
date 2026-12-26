// A stand-in for a Turing SM on a newer card: a DLL that, once loaded, makes every CUDA graph of its process hold at
// most as many CTAs of a kernel on an SM as a Turing SM would (65 536 registers, 64 KB of shared memory, 32 warps, 16
// CTAs), by asking for more dynamic shared memory than the kernel uses, and gives the engine the Turing answer when it
// asks for a kernel's occupancy (that is how it places its weights). Works on any engine DLL, unchanged. Diagnostic.
//   NR_TURING_REGS=<file>   tools/turing/regs.py: a kernel's registers and static shared memory as ptxas gives them for
//                           sm_75; a kernel that is not in it is taken as this card's driver compiled it ("jit")
//   NR_TURING_LOG=<file>    one line a kernel, appended: CTAs here, CTAs asked for, CTAs got
//   NR_TURING_SHARE=0       only the count of a kernel's own CTAs is Turing's, with the least shared memory that gives it
//   NR_TURING=0             loaded, but changes nothing
// Not modelled: the MMA rate, the L2, the clock, the memory; and the driver compiles the sm_75 PTX for this card
// (docs/reports/round5/proxy.md).
#include <windows.h>
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "MinHook.h"

namespace {
struct Known { int regs, shared; };
std::map<std::string, Known> table;
std::map<std::pair<CUfunction, std::pair<int, int>>, int> done;   // function, threads, dynamic shared -> the new one
std::mutex guard;
std::string log_path;
bool whole_share = true;

CUresult (CUDAAPI* occupancy)(int*, CUfunction, int, size_t) = nullptr;
CUresult (CUDAAPI* occupancy_flags)(int*, CUfunction, int, size_t, unsigned) = nullptr;

std::string bare(const char* name) {
    std::string s = name ? name : "?";
    if (s.compare(0, 3, "_ZN") == 0 && s.find("_GLOBAL__N_") < 12) {
        char* end = nullptr;
        const long n = std::strtol(s.c_str() + 3, &end, 10);
        const size_t from = (end - s.c_str()) + n;
        if (from < s.size()) return s.substr(from);
    }
    return s;
}

// CTAs of `threads` threads on a Turing SM.
int turing(CUfunction f, int threads, size_t dynamic, Known* used = nullptr, bool* jit = nullptr) {
    const char* raw = nullptr;
    cuFuncGetName(&raw, f);
    Known k{};
    const auto it = table.find(bare(raw));
    if (it != table.end()) k = it->second;
    else { cuFuncGetAttribute(&k.regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f); cuFuncGetAttribute(&k.shared, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f); }
    if (used) *used = k;
    if (jit) *jit = it == table.end();
    const int warps = (threads + 31) / 32, regs = ((k.regs > 1 ? k.regs : 1) + 7) / 8 * 8;
    const int shared = (int(k.shared + dynamic) + 255) / 256 * 256;
    int n = 16;
    if (32 / warps < n) n = 32 / warps;
    if (65536 / (warps * 32 * regs) < n) n = 65536 / (warps * 32 * regs);
    if (shared && 65536 / shared < n) n = 65536 / shared;
    return n;
}

int real(CUfunction f, int threads, int dynamic) {
    int n = 0;
    return occupancy(&n, f, threads, dynamic) == CUDA_SUCCESS ? n : 0;
}

int limited(CUfunction f, int threads, int dynamic) {
    if (std::getenv("NR_TURING_PLAIN")) return dynamic;
    std::lock_guard<std::mutex> hold(guard);
    const auto key = std::make_pair(f, std::make_pair(threads, dynamic));
    if (auto it = done.find(key); it != done.end()) return it->second;
    Known k{}; bool jit = false;
    const int want = turing(f, threads, dynamic, &k, &jit), here = real(f, threads, dynamic);
    int stat = 0, result = dynamic;
    cuFuncGetAttribute(&stat, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f);
    CUdevice device; int block = 0, sm = 0;
    cuCtxGetDevice(&device);
    cuDeviceGetAttribute(&block, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);
    sm = block;                                                      // the largest CTA fills an SM on every card so far
    auto ask = [&](int d) { if (d + stat > 48 * 1024) cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, d); };
    // The share of the SM's shared memory the kernel takes of Turing's 64 KB, so that CTAs of two kernels meet the same
    // limit too (bands of rows run side by side); then more, up to the count, where registers or warps set it there.
    if (whole_share && stat + dynamic > 0) {
        // Whole KB, rounded down, and never so much that a CTA is lost that both this card and a Turing SM hold.
        const int total = int((long long)(stat + dynamic) * sm / 65536) / 1024 * 1024, keep = want < here ? want : here;
        for (int d = total - stat; total <= block && d > dynamic; d -= 1024) { ask(d); if (real(f, threads, d) >= keep) { result = d; break; } }
    }
    if (want > 0 && real(f, threads, result) > want)
        for (int d = result / 1024 * 1024 + 1024; d + stat <= block; d += 1024) {
            ask(d);
            if (real(f, threads, d) <= want) { result = d; break; }
        }
    done[key] = result;
    done[std::make_pair(f, std::make_pair(threads, result))] = result;
    if (!log_path.empty()) if (FILE* out = std::fopen(log_path.c_str(), "a")) {
        const char* raw = nullptr; cuFuncGetName(&raw, f);
        std::fprintf(out, "%2d -> %2d got %2d  threads %4d regs %3d shared %6d + %6d -> %6d %s %.70s\n", here, want,
                     real(f, threads, result), threads, k.regs, k.shared, dynamic, result, jit ? "jit  " : "sm_75", bare(raw).c_str());
        std::fclose(out);
    }
    return result;
}

void bands_of_global(CUgraph graph, int bands);

void hold_down(CUgraph graph) {
    if (const char* v = std::getenv("NR_TURING_GBANDS")) for (int b = 2; b <= std::atoi(v); ++b) bands_of_global(graph, b);
    if (std::getenv("NR_TURING_PLAIN")) return;
    size_t count = 0;
    if (cuGraphGetNodes(graph, nullptr, &count) != CUDA_SUCCESS || !count) return;
    std::vector<CUgraphNode> nodes(count);
    cuGraphGetNodes(graph, nodes.data(), &count);
    for (CUgraphNode node : nodes) {
        CUgraphNodeType type;
        if (cuGraphNodeGetType(node, &type) != CUDA_SUCCESS || type != CU_GRAPH_NODE_TYPE_KERNEL) continue;
        CUDA_KERNEL_NODE_PARAMS p{};
        if (cuGraphKernelNodeGetParams(node, &p) != CUDA_SUCCESS) continue;
        if (!p.func && p.kern) cuKernelGetFunction(&p.func, p.kern);
        const int d = limited(p.func, int(p.blockDimX * p.blockDimY * p.blockDimZ), int(p.sharedMemBytes));
        if (d == int(p.sharedMemBytes)) continue;
        p.sharedMemBytes = d;
        const CUresult rc = cuGraphKernelNodeSetParams(node, &p);
        if (rc != CUDA_SUCCESS) std::fprintf(stderr, "standin: a node kept its launch (error %d)\n", int(rc));
    }
}

// NR_TURING_GBANDS=<n>: before the first graph that is a chain with the global stage in it (NR_V2_FLOW=0) is made, times that
// stage alone as a chain and as bands of token rows. A timing model only: a band launches its share of the CTAs, but on the
// first rows' data, so the caches are kinder than in a real one, and the results are garbage. The only barrier between bands is
// in front of each attention, which reads the keys and values of every row.
void bands_of_global(CUgraph graph, int bands) {
    size_t count = 0;
    cuGraphGetNodes(graph, nullptr, &count);
    std::vector<CUgraphNode> nodes(count);
    cuGraphGetNodes(graph, nodes.data(), &count);
    std::map<CUgraphNode, CUgraphNode> next;
    CUgraphNode at = nullptr;
    for (CUgraphNode node : nodes) {
        size_t n = 1; CUgraphNode before = nullptr; CUgraphEdgeData edge{};
        cuGraphNodeGetDependencies(node, nullptr, nullptr, &n);
        if (n == 0) { at = node; continue; }
        if (n > 1) return;
        cuGraphNodeGetDependencies(node, &before, &edge, &n);
        next[before] = node;
    }
    struct Step { CUDA_KERNEL_NODE_PARAMS p; bool attention; };
    std::vector<Step> stage;
    for (; at; at = next.count(at) ? next[at] : nullptr) {
        CUgraphNodeType type; cuGraphNodeGetType(at, &type);
        if (type != CU_GRAPH_NODE_TYPE_KERNEL) continue;
        Step s{}; cuGraphKernelNodeGetParams(at, &s.p);
        const char* raw = nullptr; cuFuncGetName(&raw, s.p.func);
        const std::string name = bare(raw);
        s.attention = name.find("global_attention") != std::string::npos;
        if (s.attention || name.find("global_dense") != std::string::npos) { s.p.sharedMemBytes = limited(s.p.func, int(s.p.blockDimX), int(s.p.sharedMemBytes)); stage.push_back(s); }
    }
    if (stage.size() < 40) return;
    auto make = [&](int b) {
        CUgraph g; cuGraphCreate(&g, 0);
        std::vector<CUgraphNode> last;
        for (Step& s : stage) {
            std::vector<CUgraphNode> now;
            // The rows are the attention's x, the plain grids' y, and spread over the jobs of a table (y = 1).
            const bool x = s.attention || s.p.gridDimY == 1;
            const unsigned tiles = x ? s.p.gridDimX : s.p.gridDimY;
            const int parts = int(tiles) < b ? int(tiles) : b;
            for (int i = 0; i < parts; ++i) {
                CUDA_KERNEL_NODE_PARAMS p = s.p;
                const unsigned share = tiles * (i + 1) / parts - tiles * i / parts;
                (x ? p.gridDimX : p.gridDimY) = share;
                std::vector<CUgraphNode> after;
                if (s.attention || int(last.size()) != parts) after = last; else after.push_back(last[i]);
                CUgraphNode node; cuGraphAddKernelNode(&node, g, after.data(), after.size(), &p);
                now.push_back(node);
            }
            last = now;
        }
        CUgraphExec e = nullptr; cuGraphInstantiate(&e, g, 0); cuGraphDestroy(g);
        return e;
    };
    CUgraphExec one = make(1), many = make(bands);
    CUstream stream; cuStreamCreate(&stream, 0);
    CUevent a, b; cuEventCreate(&a, 0); cuEventCreate(&b, 0);
    std::vector<float> t[2];
    for (int r = 0; r < 60; ++r) for (int k = 0; k < 2; ++k) {
        cuEventRecord(a, stream); cuGraphLaunch(k ? many : one, stream); cuEventRecord(b, stream); cuEventSynchronize(b);
        float ms = 0; cuEventElapsedTime(&ms, a, b); if (r >= 10) t[k].push_back(ms);
    }
    for (auto& v : t) std::sort(v.begin(), v.end());
    std::fprintf(stderr, "GBANDS %zu kernels: chain %.3f ms, %d bands %.3f ms (medians of %zu)\n", stage.size(), t[0][25], bands, t[1][25], t[0].size());
    cuGraphExecDestroy(one); cuGraphExecDestroy(many); cuStreamDestroy(stream); cuEventDestroy(a); cuEventDestroy(b);
}

thread_local bool inside = false;
struct Inside { bool outer; Inside() : outer(!inside) { inside = true; } ~Inside() { if (outer) inside = false; } };

CUresult CUDAAPI my_occupancy(int* n, CUfunction f, int threads, size_t dynamic) {
    const CUresult rc = occupancy(n, f, threads, dynamic);
    if (rc == CUDA_SUCCESS && !inside) { Inside in; const int t = turing(f, threads, dynamic); if (t < *n) *n = t; }
    return rc;
}
CUresult CUDAAPI my_occupancy_flags(int* n, CUfunction f, int threads, size_t dynamic, unsigned flags) {
    const CUresult rc = occupancy_flags(n, f, threads, dynamic, flags);
    if (rc == CUDA_SUCCESS && !inside) { Inside in; const int t = turing(f, threads, dynamic); if (t < *n) *n = t; }
    return rc;
}
// One entry per address: a call may come through nvcuda.dll's own exports (flow.cuh) or through cuGetProcAddress (the
// runtime inside the engine), and the driver has several entry points under one name.
template <int I> struct Params {
    static inline CUresult (CUDAAPI* real)(CUgraphExec*, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS*) = nullptr;
    static CUresult CUDAAPI mine(CUgraphExec* e, CUgraph g, CUDA_GRAPH_INSTANTIATE_PARAMS* p) { Inside in; if (in.outer) hold_down(g); return real(e, g, p); }
};
template <int I> struct Flags {
    static inline CUresult (CUDAAPI* real)(CUgraphExec*, CUgraph, unsigned long long) = nullptr;
    static CUresult CUDAAPI mine(CUgraphExec* e, CUgraph g, unsigned long long f) { Inside in; if (in.outer) hold_down(g); return real(e, g, f); }
};

std::vector<void*> taken;
bool place(void* target, void* mine, void** real_one) {
    if (!target) return false;
    for (void* t : taken) if (t == target) return true;
    taken.push_back(target);
    return MH_CreateHook(target, mine, real_one) == MH_OK && MH_EnableHook(target) == MH_OK;
}
void* driver(const char* name, int flags = 0) {
    void* target = nullptr;
    return cuGetProcAddress(name, &target, CUDA_VERSION, flags, nullptr) == CUDA_SUCCESS ? target : nullptr;
}
void* exported(const char* name) {                                              // nvcuda.dll's exports are jmp [rip + offset]
    const auto* code = reinterpret_cast<const unsigned char*>(GetProcAddress(GetModuleHandleA("nvcuda.dll"), name));
    if (!code || code[0] != 0xff || code[1] != 0x25) return nullptr;
    return *reinterpret_cast<void* const*>(code + 6 + *reinterpret_cast<const int*>(code + 2));
}
}

extern "C" __declspec(dllexport) int standin_start() {
    if (const char* v = std::getenv("NR_TURING"); v && std::atoi(v) == 0) return 0;
    if (const char* v = std::getenv("NR_TURING_SHARE")) whole_share = std::atoi(v) != 0;
    if (const char* v = std::getenv("NR_TURING_LOG")) log_path = v;
    if (const char* v = std::getenv("NR_TURING_REGS")) if (FILE* in = std::fopen(v, "r")) {
        char name[4096]; Known k;
        while (std::fscanf(in, "%4095s %d %d", name, &k.regs, &k.shared) == 3) table[name] = k;
        std::fclose(in);
    }
    if (cuInit(0) != CUDA_SUCCESS || MH_Initialize() != MH_OK) return -1;
    int placed = 0;
    placed += place(driver("cuOccupancyMaxActiveBlocksPerMultiprocessor"), &my_occupancy, reinterpret_cast<void**>(&occupancy));
    placed += place(driver("cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags"), &my_occupancy_flags, reinterpret_cast<void**>(&occupancy_flags));
    placed += place(driver("cuGraphInstantiate"), &Flags<0>::mine, reinterpret_cast<void**>(&Flags<0>::real));
    placed += place(exported("cuGraphInstantiate"), &Flags<1>::mine, reinterpret_cast<void**>(&Flags<1>::real));
    placed += place(exported("cuGraphInstantiateWithFlags"), &Flags<2>::mine, reinterpret_cast<void**>(&Flags<2>::real));
    placed += place(driver("cuGraphInstantiateWithParams"), &Params<0>::mine, reinterpret_cast<void**>(&Params<0>::real));
    placed += place(driver("cuGraphInstantiateWithParams", CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM), &Params<1>::mine, reinterpret_cast<void**>(&Params<1>::real));
    placed += place(exported("cuGraphInstantiateWithParams"), &Params<2>::mine, reinterpret_cast<void**>(&Params<2>::real));
    placed += place(exported("cuGraphInstantiateWithParams_ptsz"), &Params<3>::mine, reinterpret_cast<void**>(&Params<3>::real));
    return placed == 9 ? int(table.size()) + 1 : -placed;
}
