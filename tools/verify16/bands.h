// flow.cuh for the probes: argument sizes from the driver instead of the engine's types.
#pragma once
#include "flow.h"
#include "../../native/flow.cuh"
inline std::vector<flow::Signature> driver_signatures(Bench& b) {
    std::vector<flow::Signature> s; for (const char* key : {"features16", "compose4", "onepass32_e4", "window_pair_e4", "dw_g", "first32_e4", "last32_e4", "duo32_e4", "dw_b", "features_h16", "onepass32_h", "window_pair16", "dw16", "window_front16", "window_back16"}) for (auto& n : b.nodes) if (n.name.find(key) == 0) { std::vector<size_t> z; size_t o, k; for (size_t i = 0; cuFuncGetParamInfo(n.k.func, i, &o, &k) == CUDA_SUCCESS; ++i) z.push_back(k); s.push_back({key, z}); break; } return s; }
inline CUtexObject linear_texture(const void* data, size_t bytes) {   // as EngineResources::texture, 16-byte texels; never released here
    CUDA_RESOURCE_DESC r{}; r.resType = CU_RESOURCE_TYPE_LINEAR; r.res.linear.devPtr = reinterpret_cast<CUdeviceptr>(data); r.res.linear.format = CU_AD_FORMAT_UNSIGNED_INT32; r.res.linear.numChannels = 4; r.res.linear.sizeInBytes = bytes;
    CUDA_TEXTURE_DESC t{}; t.flags = CU_TRSF_READ_AS_INTEGER; CUtexObject o = 0; OK(cuTexObjectCreate(&o, &r, &t, nullptr)); return o; }
inline std::vector<flow::Kernel> frame_chain(Bench& b) { auto c = flow::read_chain(b.graph, driver_signatures(b)); if (!c.empty()) { const flow::Kernel* g = nullptr; for (auto& k : c) if (!g && (k.kind == flow::FEATURES || k.kind == flow::COMPOSE)) g = &k;   // a kernel that has the Geometry (with NR_PTX=128 the first one is not registered)
    if (!g) return c;
    size_t r = size_t(*reinterpret_cast<const int*>(g->args[1].data() + 8)) * *reinterpret_cast<const int*>(g->args[1].data() + 12); flow::separate(c, r * 64, r * 16, linear_texture, ~size_t(0));   /* the engine must run with NR_V2_FLOW >= 2: it then allocates the windows' scratch for every level */ } return c; }
inline void numbers(const char* text, std::vector<int>& v) { v.clear(); for (int n = 0, used = 0; std::sscanf(text, "%d%n", &n, &used) == 1; text += used) v.push_back(n); }   // "3 6 5 4 5 4"
