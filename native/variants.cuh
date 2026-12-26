// Instruction-level variants of the engine's own kernels, from cubins or PTX texts outside the DLL (track tune-var, round 5).
// Diagnostic; nothing here runs unless NR_VARIANTS is set. The captured chain knows each launch with its real arguments, so
// a variant of a kernel (same entry, same parameters, other instructions; tools/ptx/variants.py makes them) only has to take the
// place of the function in its node.
//
// NR_VARIANTS=<file>: one line per variant: <part of the kernel's mangled name> <label> <path of the .cubin or .ptx>.
//   The name part must hit nodes of one function only. '#' starts a comment.
// NR_VARIANTS_MODE=apply (default): every node of that function runs the variant (the last line for a function wins).
//   bench: each variant alone, as a chain of copies of the function's first node, directly beside the same chain of the function
//     the DLL holds, both orders in turn; the DLL's own function runs once more as a candidate, "again" (the noise).
//   frame: the captured chain with one variant label of every function at a time, a time stamp behind every node, in turn with the
//     chain as it is; a variant is read on its own nodes, divided by what the untouched nodes of the same pass did.
// NR_VARIANTS_CYCLES=<n>: cycles (24). NR_VARIANTS_MS=<x>: length of one timed chain in `bench` (2 ms).
// Included after flow.cuh and log.cuh.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace variants {
inline void ok(CUresult r, const std::string& what) {
    if (r == CUDA_SUCCESS) return;
    const char* text = nullptr;
    cuGetErrorString(r, &text);
    throw std::runtime_error("NR_VARIANTS: " + what + ": " + (text ? text : "?"));
}

struct Variant { std::string kernel, label, file; CUfunction function = nullptr; int regs = 0; std::vector<size_t> nodes; };

// The modules stay loaded for the life of the process: the frame's graph uses their functions.
inline std::vector<Variant> load(const char* path, const std::vector<flow::Kernel>& chain) {
    std::ifstream list(path);
    if (!list) throw std::runtime_error(std::string("NR_VARIANTS: cannot read ") + path);
    std::vector<Variant> out;
    for (std::string line; std::getline(list, line);) {
        std::istringstream words(line);
        Variant v;
        if (!(words >> v.kernel >> v.label) || v.kernel[0] == '#') continue;
        std::getline(words >> std::ws, v.file);
        while (!v.file.empty() && std::isspace(static_cast<unsigned char>(v.file.back()))) v.file.pop_back();
        for (size_t i = 0; i < chain.size(); ++i) {
            if (chain[i].name.find(v.kernel) == std::string::npos) continue;
            if (!v.nodes.empty() && chain[i].params.func != chain[v.nodes[0]].params.func) throw std::runtime_error("NR_VARIANTS: " + v.kernel + " names more than one kernel");
            v.nodes.push_back(i);
        }
        if (v.nodes.empty()) { nrlog::tee("NR_VARIANTS: %s is not in this chain\n", v.kernel.c_str()); continue; }
        std::ifstream file(v.file, std::ios::binary);
        std::string image((std::istreambuf_iterator<char>(file)), {});
        if (image.empty()) throw std::runtime_error("NR_VARIANTS: cannot read " + v.file);
        CUmodule module = nullptr;
        ok(cuModuleLoadData(&module, image.c_str()), "load " + v.file);
        unsigned count = 0;
        ok(cuModuleGetFunctionCount(&count, module), "count the functions of " + v.file);
        if (count != 1) throw std::runtime_error("NR_VARIANTS: one kernel expected in " + v.file);
        ok(cuModuleEnumerateFunctions(&v.function, 1, module), "function of " + v.file);
        const unsigned dynamic = chain[v.nodes[0]].params.sharedMemBytes;
        if (dynamic) ok(cuFuncSetAttribute(v.function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(dynamic)), "shared memory");
        cuFuncGetAttribute(&v.regs, CU_FUNC_ATTRIBUTE_NUM_REGS, v.function);
        out.push_back(std::move(v));
    }
    return out;
}

inline double middle(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

// A chain of kernel launches between two events, or with one behind every launch.
struct Timed {
    std::vector<CUevent> events;
    CUgraphExec exec = nullptr;
    Timed(const std::vector<CUDA_KERNEL_NODE_PARAMS>& launches, bool each) {
        CUgraph g = nullptr;
        ok(cuGraphCreate(&g, 0), "create a graph");
        CUgraphNode last = nullptr;
        auto stamp = [&] {
            CUevent e = nullptr;
            ok(cuEventCreate(&e, CU_EVENT_DEFAULT), "create an event");
            CUgraphNode node = nullptr;
            ok(cuGraphAddEventRecordNode(&node, g, last ? &last : nullptr, last ? 1 : 0, e), "add an event");
            events.push_back(e);
            last = node;
        };
        for (size_t i = 0; i < launches.size(); ++i) {
            if (i == 1 || (each && i > 1) || (each && i == 0)) stamp();      // not `each`: the first launch is not timed
            CUgraphNode node = nullptr;
            ok(cuGraphAddKernelNode(&node, g, last ? &last : nullptr, last ? 1 : 0, &launches[i]), "add a kernel");
            last = node;
        }
        stamp();
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
        cuGraphDestroy(g);
    }
    Timed(const Timed&) = delete;
    ~Timed() { if (exec) cuGraphExecDestroy(exec); for (CUevent e : events) cuEventDestroy(e); }
    std::vector<double> run(CUstream stream) {
        ok(cuGraphLaunch(exec, stream), "launch");
        ok(cuStreamSynchronize(stream), "synchronize");
        std::vector<double> ms;
        for (size_t i = 0; i + 1 < events.size(); ++i) {
            float t = 0;
            ok(cuEventElapsedTime(&t, events[i], events[i + 1]), "elapsed");
            ms.push_back(t);
        }
        return ms;
    }
};

// Per cycle candidate / default - 1, in percent: median over all, the even and the odd cycles (the two orders), and its error.
inline std::string against(const std::vector<double>& candidate, const std::vector<double>& base) {
    std::vector<double> all, part[2];
    for (size_t i = 0; i < base.size(); ++i) { all.push_back(100 * (candidate[i] / base[i] - 1)); part[i % 2].push_back(all.back()); }
    const double m = middle(all);
    std::vector<double> away;
    for (double x : all) away.push_back(std::abs(x - m));
    char text[160];
    std::snprintf(text, sizeof text, "%+7.2f %% (%+6.2f, %+6.2f) +-%.2f", m, middle(part[0]), middle(part[1]), 1.4826 * 1.2533 * middle(away) / std::sqrt(double(all.size())));
    return text;
}

inline std::string short_name(std::string name) {
    if (const size_t at = name.find("engine_cu_"); at != std::string::npos) name.erase(0, name.find_first_not_of("0123456789", at + 10));
    return name.substr(0, 64);
}

inline void bench(const std::vector<flow::Kernel>& chain, const std::vector<Variant>& all, CUstream stream, int cycles) {
    double wanted = 2;
    if (const char* v = std::getenv("NR_VARIANTS_MS")) wanted = std::max(0.1, std::atof(v));
    std::map<size_t, std::vector<const Variant*>> kernels;
    for (const Variant& v : all) kernels[v.nodes[0]].push_back(&v);
    for (const auto& [node, list] : kernels) {
        const CUDA_KERNEL_NODE_PARAMS params = chain[node].params;
        const double one = std::max(1e-3, [&] { Timed t(std::vector<CUDA_KERNEL_NODE_PARAMS>(5, params), false); t.run(stream); return t.run(stream)[0] / 4; }());
        const size_t copies = static_cast<size_t>(std::min(64.0, std::max(2.0, std::ceil(wanted / one))));
        std::vector<std::unique_ptr<Timed>> runs;
        auto add = [&](CUfunction f) {
            CUDA_KERNEL_NODE_PARAMS p = params;
            if (f) { p.func = f; p.kern = nullptr; p.ctx = nullptr; }
            runs.push_back(std::make_unique<Timed>(std::vector<CUDA_KERNEL_NODE_PARAMS>(copies + 1, p), false));
        };
        add(nullptr);
        for (const Variant* v : list) add(v->function);
        add(nullptr);
        // Each candidate directly beside a run of the DLL's function, the order of the two and of the list reversed every other cycle: the
        // card's clock moves by more within a cycle (power cap) than the variants differ.
        std::vector<std::vector<double>> ms(runs.size()), beside(runs.size());
        for (int c = -2; c < cycles; ++c) {
            for (size_t k = 1; k < runs.size(); ++k) {
                const size_t i = c % 2 ? runs.size() - k : k;
                double t[2];
                for (int turn = 0; turn < 2; ++turn) {
                    const int which = (turn + c + 2) % 2;
                    t[which] = runs[which ? i : 0]->run(stream)[0] / copies;
                }
                if (c >= 0) { beside[i].push_back(t[0]); ms[i].push_back(t[1]); }
            }
        }
        int regs = 0;
        cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, params.func);
        nrlog::tee("NR_VARIANTS bench %s: node %zu, %zu nodes, %ux%u, %zu copies, %d cycles\n", short_name(chain[node].name).c_str(), node, list[0]->nodes.size(), params.gridDimX,
                   params.gridDimY, copies, cycles);
        for (size_t i = 1; i < runs.size(); ++i) {
            const bool own = i > list.size();
            nrlog::tee("  %-22s regs %3d  %.4f ms  dll %.4f ms  %s\n", own ? "again" : list[i - 1]->label.c_str(), own ? regs : list[i - 1]->regs, middle(ms[i]), middle(beside[i]),
                       against(ms[i], beside[i]).c_str());
        }
    }
}

inline void frame(const std::vector<flow::Kernel>& chain, const std::vector<Variant>& all, CUstream stream, int cycles) {
    std::vector<CUDA_KERNEL_NODE_PARAMS> base;
    for (const flow::Kernel& k : chain) base.push_back(k.params);
    // Pass k takes the k-th variant of every function that has one: independent functions are scored in the same pass.
    std::map<size_t, std::vector<const Variant*>> kernels;
    size_t passes = 0;
    std::vector<bool> touched(chain.size());
    for (const Variant& v : all) {
        kernels[v.nodes[0]].push_back(&v);
        passes = std::max(passes, kernels[v.nodes[0]].size());
        for (size_t n : v.nodes) touched[n] = true;
    }
    std::vector<std::unique_ptr<Timed>> runs;
    runs.push_back(std::make_unique<Timed>(base, true));
    runs.push_back(std::make_unique<Timed>(base, true));
    for (size_t p = 0; p < passes; ++p) {
        std::vector<CUDA_KERNEL_NODE_PARAMS> now = base;
        for (const auto& entry : kernels) {
            if (p >= entry.second.size()) continue;
            for (size_t n : entry.second[p]->nodes) { now[n].func = entry.second[p]->function; now[n].kern = nullptr; now[n].ctx = nullptr; }
        }
        runs.push_back(std::make_unique<Timed>(now, true));
    }
    std::vector<std::vector<std::vector<double>>> ms(runs.size());   // [run][cycle][node]
    for (int c = -3; c < cycles; ++c) {
        for (size_t k = 0; k < runs.size(); ++k) {
            const size_t i = c % 2 ? runs.size() - 1 - k : k;
            std::vector<double> t = runs[i]->run(stream);
            if (c >= 0) ms[i].push_back(std::move(t));
        }
    }
    auto rest = [&](const std::vector<double>& t) { double s = 0; for (size_t i = 0; i < t.size(); ++i) if (!touched[i]) s += t[i]; return s; };
    nrlog::tee("NR_VARIANTS frame: %zu nodes, %d cycles; the untouched nodes are the measure\n", chain.size(), cycles);
    for (const auto& entry : kernels) {
        const std::vector<const Variant*>& list = entry.second;
        auto series = [&](size_t run) {
            std::vector<double> s;
            for (const auto& t : ms[run]) { double mine = 0; for (size_t n : list[0]->nodes) mine += t[n]; s.push_back(mine / rest(t)); }
            return s;
        };
        std::vector<double> plain;
        for (const auto& t : ms[0]) { double mine = 0; for (size_t n : list[0]->nodes) mine += t[n]; plain.push_back(mine); }
        const std::vector<double> reference = series(0);
        nrlog::tee("  %s, %zu nodes, %.4f ms\n", short_name(chain[entry.first].name).c_str(), list[0]->nodes.size(), middle(plain));
        nrlog::tee("    %-22s %s\n", "again", against(series(1), reference).c_str());
        for (size_t p = 0; p < list.size(); ++p) nrlog::tee("    %-22s %s\n", list[p]->label.c_str(), against(series(p + 2), reference).c_str());
    }
}

// Called on the captured graph before it is planned in bands or instantiated.
inline void run(CUgraph graph, CUstream stream) {
    const char* path = std::getenv("NR_VARIANTS");
    if (!path || !*path) return;
    const std::vector<flow::Kernel> chain = flow::read_chain(graph, {});
    if (chain.empty()) throw std::runtime_error("NR_VARIANTS: the captured graph is not a chain of kernels");
    const std::vector<Variant> all = load(path, chain);
    const char* m = std::getenv("NR_VARIANTS_MODE");
    const std::string mode = m ? m : "apply";
    int cycles = 24;
    if (const char* v = std::getenv("NR_VARIANTS_CYCLES")) cycles = std::max(2, std::atoi(v));
    if (mode == "bench") return bench(chain, all, stream, cycles);
    if (mode == "frame") return frame(chain, all, stream, cycles);
    if (mode != "apply") throw std::runtime_error("NR_VARIANTS_MODE: apply, bench or frame");
    for (const Variant& v : all) {
        for (size_t n : v.nodes) {
            CUDA_KERNEL_NODE_PARAMS p = chain[n].params;
            p.func = v.function;
            p.kern = nullptr;
            p.ctx = nullptr;
            ok(cuGraphKernelNodeSetParams(chain[n].source, &p), "put " + v.label + " in place of " + v.kernel);
        }
        nrlog::tee("NR_VARIANTS: %s on %zu nodes of %s\n", v.label.c_str(), v.nodes.size(), short_name(v.kernel).c_str());
    }
}
}
