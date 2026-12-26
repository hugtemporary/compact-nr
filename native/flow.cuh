// The frame's graph as overlapping bands of rows (round 4, track flow: swarm/r4/flow/REPORT.md).
//
// The captured graph is a chain: every kernel waits for the whole of the one before it, so the card runs dry at the tail of
// each launch (its last CTAs leave most SMs idle), 24 times a frame outside the global stage. All the other kernels are local
// in the picture, though: a row of the output needs a few rows of the input. Here each of them is launched as K bands of
// rows, and a band waits only for the bands that hold its input rows. While the last CTAs of one band finish, the next band,
// or the first band of the next kernel, already fills the SMs; and what a band reads was written a moment ago, so more of it
// is still in the L2.
//
// This is a rewrite of the captured chain with the same kernels and the same arguments, but for the band of rows:
//   features16, compose4, dw_g   `start`, the index of the launch's first CTA
//   dw_b                         the same, in whole rows of blocks
//   onepass32_e4                 `order` >> 8, the launch's first row, and `band`
//   window_pair_e4               the window grid's `top` (eight less for every row of windows in front of the band)
//   first32_e4, last32_e4        `row0` and `band` (edges32.cuh; last32_e4 is HEAD and COMPOSE in one)
//   narrow16_e4                  `start` and `band` (narrow16.cuh)
//   enc16_e4                     as duo32_e4 (enc16.cuh; the narrow encoder's two blocks, POOL with a reach of two rows)
//   last16_e4                    `row0` and `band` (last16.cuh; HEAD and COMPOSE in one)
//   duo32_e4                     `start`, `rows`, `jobs` and `round` (duo32.cuh; two blocks in one: POOL or MERGE with a reach of two rows)
// The FP16 path (V2; merge with nr-dropin, track t8) has the same shape and the same arguments in other places:
//   features_h16, compose4, dw16  `start`
//   onepass32_h, onepass32_i      `order` >> 8 and `band`; with EDGE its MODE 1 is HEAD and COMPOSE in one, as last32_e4
//   window_pair16                 the grid's `top`, and its `scratch` moved on by the windows in front of the band (a window's
//                                 private tiles are found by the CTA's index)
//   window_front16, window_back16 the same, and `tiles` (four a window of the band) with as many CTAs per row tile as the
//                                 captured launch has: a window block as two kernels whose CTAs own row tiles (mid16.cuh;
//                                 merge swarm 2, track f16). FRONT reads what PAIR reads and writes the windows' scratch
//                                 only; BACK reads that scratch and writes what PAIR writes, so a band of BACK waits for
//                                 the bands of FRONT that hold its rows of windows. Each level has a scratch buffer of its own.
// nr-dropin's kernels of the levels of 512 and 256 channels (NR_PTX bits 4 and 8; r5/hmid), one kind, TOKENS:
//   products, ffn_expmid,         pointers moved on by the rows in front of the band, and a smaller count of tokens
//   mlp_split_l4, pool2_f16,
//   down_row, window_attn_f16     the same; the last one only with the window grid at the top (it is, with this network)
//   dwconv3x3_*_rows,             `row0` and `row1`, with the pointers of the whole field: their rows reach into other bands'
//   upsample_add_f16_rows
// A kernel that is not one of these, or whose arguments are not the ones below, stays whole and waits for everything in
// front of it: an unknown kernel costs time, not correctness.
//
// Why no two bands race. need() is what a band [.., r1) reads of the kernel in front; the band waits for every band of that
// kernel that holds any of it. Bands it does not wait for lie below those rows, and so, one kernel further back, do the bands
// that those do not wait for. What such a band still reads or writes starts at its own first row less its halo, which is
// below the last row the new band writes: that is what the halo in need() guarantees. So writing in place, and the two
// half-resolution states that are used in turn, are safe. Only the buffers that the levels share one after the other are
// not; separate() gives every level its own region of them. swarm/r4/flow/probe/verify.cpp checks all of this on the final
// arguments of a graph, from the kernels' index arithmetic. A kernel whose reach changes needs its line in need() and
// first_needed() changed with it.
#pragma once
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace flow {

inline void ok(CUresult r, const char* what) {
    if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("graph bands: ") + what + " (" + std::to_string(r) + ")");
}

enum Kind { OTHER, FEATURES, LIFT, POOL, PLAIN, MERGE, HEAD, PAIR, DEPTHWISE, COMPOSE, FRONT, BACK, TOKENS };   // LIFT to HEAD: onepass32_e4; TOKENS: nr-dropin's kernels

struct Dims { int width, height, padded_width, padded_height; };   // Geometry (kernels.cuh)
struct Grid { int width, height, columns, top, left; };            // Windows (attention.cuh)

// The sizes of a kernel's arguments, by a piece of its name.
struct Signature { const char* key; std::vector<size_t> sizes; };
template<class... A> std::vector<size_t> sizes_of(void (*)(A...)) { return {sizeof(A)...}; }

struct Kernel {
    CUDA_KERNEL_NODE_PARAMS params{};               // as captured: its pointers live as long as the captured graph
    CUgraphNode source = nullptr;                   // the captured node, for the attributes that are not in params
    std::string name;
    std::vector<std::vector<unsigned char>> args;   // the arguments' values, of the kernels this file knows
    Kind kind = OTHER;
    int channels = 0, in = 0;       // PAIR: template arguments C and IN; DEPTHWISE: C
    bool up = false;                // DEPTHWISE: also writes the up linear of the finer level
    int width = 0, height = 0;      // of the field it writes
    int rows = 0;                   // rows of it that the launch covers
    int cell = 0;                   // FEATURES, COMPOSE, DEPTHWISE on dw_g: pixels per CTA
    int block = 0, across = 0;      // DEPTHWISE on dw_b: rows of pixels per row of CTAs, CTAs per row
    int low = 8, start = 9;         // DEPTHWISE: arguments that hold the up linear's output and the first CTA
    int row_at = 8, band_at = 5;    // LIFT to HEAD: which arguments are the launch's first row and its rows per CTA
    int head_at = 12, tail_at = 13; // PAIR: the arguments that are PairHead (its first member: the input) and PairTail (its last: the value field)
    int scratch_at = -1;            // PAIR on window_pair16: the argument that is the windows' scratch buffer, and
    size_t slot = 0;                // the bytes of it that one window owns (0: none)
    int windows_at = -1, per_cta = 1;   // window_pair16: the argument that is the launch's windows; windows per CTA (r5/hmid)
    int value_unit = 1;             // PAIR: bytes a channel of the value field it writes (E4M3: 1; FP16 path: 2)
    int tiles_at = -1;              // FRONT, BACK: the argument that is the launch's row tiles (four a window)
    bool packed = true;             // the first row is above the low 8 bits of its argument (onepass32_e4's `order`)
    int reach = 1;                  // LIFT to HEAD: rows of its input above and below a row of its output that count
    int spare = 0;                  // and rows below those that it fetches and does not use
    bool in_order = false;          // a band waits for every band above its rows too: what they read is written over (separate)
    bool skip16 = false, out16 = false;   // onepass32_e4: its skip, its result is a state of 16 channels (narrow16.cuh)
    int tall = 0;                   // LIFT to HEAD: rows per CTA to aim at (0: Options::band_rows)
    bool parts = false;             // duo32_e4, enc16_e4: the rows of all strips are one list, cut into as many parts as there are CTAs
    bool composes = false;          // HEAD on onepass32_h with EDGE: it writes the picture and the history too
    // TOKENS (r5/hmid). `moves`: the pointer arguments that go with the first row, and the bytes they move by per token of this kernel.
    struct Move { int arg; long long bytes; };
    std::vector<Move> moves;
    int grain = 1;                  // what a row counts for in this kernel's bands: 1; TOKENS: its tokens, so that a band of a
                                    // product ends where one of its CTAs does (at 512 channels a row is 60 tokens, a CTA 64 to 192)
    int span() const { return rows * grain; }
    int tokens = 0;                 // products: tokens of the field, until its sides are known
    int count_at = -1, count = 0;   // the argument that says how much there is, and what a token (products) or a row (the others) adds to it
    int rows_at = -1;               // or the arguments `row0` and `row1`
    int scale = 0;                  // 1: reads a field of twice the height (2x2 pooling), -1: of half the height (merge), and its own
    int halo = 0;                   // rows of the input above and below
    int align = 0;                  // rows a band must be a multiple of; 0: a CTA's tokens (products)
    long long units = 1; int tile = 0;   // work of a row (products: of a token), and of a CTA in the same unit, along the grid's axis
    bool along_y = false;           // that axis
    template<class T> T& arg(size_t i) { return *reinterpret_cast<T*>(args[i].data()); }
    template<class T> const T& arg(size_t i) const { return *reinterpret_cast<const T*>(args[i].data()); }
};

// The integer template arguments of name<...>, in order, from the mangled name.
inline std::vector<int> integers(const std::string& name, const char* key) {
    std::vector<int> v;
    size_t p = name.find(std::string(key) + "I");
    if (p == std::string::npos) return v;
    p += std::strlen(key) + 1;
    while (p + 2 < name.size() && name[p] == 'L') {
        p += 2;
        v.push_back(std::atoi(name.c_str() + p));
        p = name.find('E', p);
        if (p == std::string::npos) break;
        ++p;
    }
    return v;
}

// r5/hmid: nr-dropin's kernels of 512 and 256 channels. False: not one of them. The kind stays OTHER for one whose shape is not known.
// The arguments are those of the generators' "Params:" lines, the grids those of ptx::Modules::product and Engine::ptx_block.
inline bool read_tokens(Kernel& k) {
    const std::string& n = k.name;
    auto starts = [&](const char* p) { return n.rfind(p, 0) == 0; };
    const bool wide = starts("gemm_wide_f16_"), frag = starts("gemm_frag_f16_k8_"), generic = starts("gemm_f16_") && n.find("_f16acc") != std::string::npos;
    const bool expmid = starts("ffn_expmid_"), split = starts("mlp_split_l4_"), window = starts("window_attn_f16_"), dw = starts("dwconv3x3_") && n.find("_rows") != std::string::npos;
    const bool merge = starts("upsample_add_f16_rows"), down = starts("down_row_c128_"), pool = n.find("pool2_f16") != std::string::npos;
    if (!(wide || frag || generic || expmid || split || window || dw || merge || down || pool)) return false;
    size_t offset = 0, size = 0;
    std::vector<size_t> sizes;
    while (cuFuncGetParamInfo(k.params.func, sizes.size(), &offset, &size) == CUDA_SUCCESS) sizes.push_back(size);
    const size_t want = wide ? (n.find("_res") != std::string::npos ? 9 : 7) : frag ? 10 : generic ? 9 : expmid || split ? 6 : window ? 9 : dw ? 8 : merge ? 11 : 5;
    const bool fold = starts("ffn_expmid_") && n.find("_fold_") != std::string::npos;   // expand * down on the pooled field: K of its own
    if (!k.params.kernelParams || sizes.size() != want + fold) return true;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto* from = static_cast<const unsigned char*>(k.params.kernelParams[i]);
        k.args.emplace_back(from, from + sizes[i]);
    }
    auto num = [&](size_t i) { return k.arg<int>(i); };
    int c = 0;
    if (wide || frag || generic) {
        // Out[M][N] = A[M][K] B[N][K]^T (+ residual [M][N]): [M][N] is the level's field, K or N its channels.
        const size_t at = wide ? 3 : 5, residual = wide ? 7 : 3;
        const int N = num(at + 1), K = num(at + 2);
        c = N == 3 * K ? K : std::max(N, K);
        if (std::sscanf(n.c_str() + (wide ? 14 : frag ? 17 : 9), "%d", &k.tile) != 1 || k.tile < 1 || k.params.gridDimZ != 1) return true;
        k.tokens = num(at);
        k.count_at = static_cast<int>(at);
        k.up = K == 2 * N;
        k.along_y = frag && num(9);
        k.moves = {{0, 2ll * K}, {2, 2ll * N}};
        if (residual < k.args.size() && k.arg<void*>(residual)) k.moves.push_back({static_cast<int>(residual), 2ll * N});
    } else if (expmid || split) {
        c = expmid ? num(5) : 64 * num(5);
        k.tokens = num(4);
        k.count_at = 4;
        k.tile = 128;
        k.along_y = starts("ffn_expmid_frag");
        k.moves = {{0, 2ll * (fold ? num(6) : c)}, {3, 2ll * c}};
    } else if (window) {
        c = 32 * num(6);
        if (num(7)) return true;   // a grid that starts above the field
        k.width = num(4); k.height = num(5);
        k.count_at = 5; k.count = 1;
        k.align = k.tile = 8; k.units = 1; k.along_y = true;
        k.moves = {{0, 6ll * c}, {3, 2ll * c}};
    } else if (dw || merge) {
        c = num(dw ? 5 : 7);
        k.width = num(dw ? 3 : 5); k.height = num(dw ? 4 : 6);
        k.rows_at = dw ? 6 : 9;
        if (num(k.rows_at) || num(k.rows_at + 1) != k.height) return true;
        k.scale = dw ? 0 : -1;
        k.halo = dw ? 1 : 0;
        k.units = static_cast<long long>(k.width) * (c / 8);
        k.tile = k.params.blockDimX;
        k.align = 1;
    } else if (down) {
        c = 256;
        k.width = num(3); k.height = num(4);
        k.count_at = 4; k.count = 1;
        k.scale = 1;
        k.tile = (k.height + k.params.gridDimY - 1) / k.params.gridDimY; k.units = 1; k.along_y = true;   // rows a CTA: the captured launch's
        k.align = k.tile;
        k.moves = {{0, 4ll * (c / 2)}, {2, 2ll * c}};   // two rows of twice the width
    } else {   // pool2_f16: input, output, width, height (of the input), channels
        c = 2 * num(4);
        k.width = num(2) / 2; k.height = num(3) / 2;
        k.count_at = 3; k.count = 2;
        k.scale = 1;
        k.units = static_cast<long long>(k.width) * (c / 16);
        k.tile = k.params.blockDimX;
        k.align = 1;
        k.moves = {{0, 4ll * (c / 2)}, {1, 1ll * c}};
    }
    if (c != 512 && c != 256) return true;
    if (k.scale == 1) for (auto& m : k.moves) if (m.arg == 0) m.bytes *= 2;
    k.channels = c;
    k.rows = k.height;
    k.kind = TOKENS;
    return true;
}
// The sides of the products' fields, which their arguments do not name: those of a kernel of the chain with as many tokens. Then
// the moves become bytes a row.
inline void size_tokens(std::vector<Kernel>& chain) {
    for (Kernel& k : chain) {
        if (k.kind != TOKENS || !k.tokens) continue;
        for (const Kernel& other : chain) if ((other.kind == TOKENS || other.kind == PAIR || other.kind == DEPTHWISE) && !other.tokens && other.width * other.height == k.tokens) {
            k.width = other.width; k.height = k.rows = other.height;
        }
        if (!k.width) { k.kind = OTHER; continue; }
        k.count = 1;
    }
    for (Kernel& k : chain) if (k.kind == TOKENS) k.grain = k.width;
}

inline Kernel read(CUgraphNode node, const std::vector<Signature>& signatures) {
    Kernel k;
    ok(cuGraphKernelNodeGetParams(node, &k.params), "kernel parameters");
    k.source = node;
    const char* name = nullptr;
    k.name = cuFuncGetName(&name, k.params.func) == CUDA_SUCCESS && name ? name : "?";
    if (read_tokens(k)) return k;
    const Signature* s = nullptr;
    for (const Signature& known : signatures) if (k.name.find(known.key) != std::string::npos) s = &known;
    if (!s || !k.params.kernelParams || k.params.gridDimZ != 1) return k;
    for (size_t i = 0; i < s->sizes.size(); ++i) {
        const auto* from = static_cast<const unsigned char*>(k.params.kernelParams[i]);
        k.args.emplace_back(from, from + s->sizes[i]);
    }
    auto shaped = [&](std::initializer_list<std::pair<size_t, size_t>> want, size_t count) {   // the arguments used below
        if (k.args.size() != count) return false;
        for (auto w : want) if (k.args[w.first].size() != w.second) return false;
        return true;
    };
    const std::string key = s->key;
    const std::vector<int> t = integers(k.name, s->key);
    if ((key == "features16" || key == "features_h16") && shaped({{1, sizeof(Dims)}, {6, 4}}, 7)) {
        k.kind = FEATURES;
        k.width = k.arg<Dims>(1).padded_width;
        k.height = k.rows = k.arg<Dims>(1).padded_height;
        k.cell = k.params.blockDimX;
    } else if (key == "warp_h" && shaped({{1, sizeof(Dims)}, {6, 4}}, 7)) {   // r5/h32: features_h16 without its field: rows of the picture
        k.kind = FEATURES;
        k.width = k.arg<Dims>(1).width;
        k.height = k.rows = k.arg<Dims>(1).height;
        k.cell = k.params.blockDimX;
    } else if (key == "compose4" && shaped({{1, sizeof(Dims)}, {6, 4}}, 7)) {
        k.kind = COMPOSE;
        k.width = k.arg<Dims>(1).width;
        k.height = k.rows = k.arg<Dims>(1).height;
        k.cell = k.params.blockDimX;
    } else if (key == "onepass32_e4" && t.size() >= 5 && shaped({{3, 4}, {4, 4}, {5, 4}, {8, 4}}, 10)) {
        const bool merge = k.arg<void*>(7) != nullptr;   // Merge32::low
        const bool compose = k.arg<void*>(9) != nullptr;  // Compose32::slot: writes the picture as well, not handled
        if (compose || (t[4] == 1 && !merge) || (k.arg<int>(8) >> 8)) return k;
        k.kind = t[4] == 3 ? LIFT : t[4] == 2 ? POOL : t[4] == 1 ? HEAD : merge ? MERGE : PLAIN;
        k.skip16 = k.args[7].size() >= 32 && *reinterpret_cast<void* const*>(k.args[7].data() + 24) != nullptr;   // Merge32::narrow
        k.out16 = t[4] == 4;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
    } else if ((key == "onepass32_h" || key == "onepass32_i") && t.size() == 5 && (t[0] == 4 || t[0] == 8) && shaped({{3, 4}, {4, 4}, {5, 4}, {8, 4}}, 10)) {
        // V2. MODE is the second template argument. With EDGE the head kernel composes too (Compose32::slot is set): HEAD and
        // COMPOSE in one, as last32_e4; the lift kernel only reads the frame slot's constants.
        const bool merge = k.arg<void*>(7) != nullptr;   // Merge32::low
        if ((t[1] == 1 && !merge) || (k.arg<int>(8) >> 8)) return k;
        k.kind = t[1] == 3 ? LIFT : t[1] == 2 ? POOL : t[1] == 1 ? HEAD : merge ? MERGE : PLAIN;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
        k.composes = k.kind == HEAD && t[4] != 0;
    } else if (key == "narrow16_h" && t.size() == 4 && t[0] == 4 && shaped({{3, 8}, {4, 4}, {5, 4}, {6, 4}, {8, 4}}, 10) && !k.arg<int>(8)) {
        // r5/h32: V2's blocks in 16 channels (WARPS, HT, MODE, PLACE). MODE 1 is HEAD and COMPOSE in one; their rows are those of onepass32_h.
        k.kind = t[2] == 3 ? LIFT : t[2] == 2 ? POOL : t[2] == 1 ? HEAD : PLAIN;
        k.width = k.arg<int>(4);
        k.height = k.arg<int>(5);
        k.row_at = 8; k.band_at = 6; k.packed = false;
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(6));
        k.composes = k.kind == HEAD;
    } else if (key == "enc16_h" && t.size() == 1 && t[0] == 4 && shaped({{2, 8}, {3, 4}, {4, 4}, {5, 4}, {7, 4}}, 8) && !k.arg<int>(7)) {
        k.kind = POOL;   // r5/h32: encoder.0.0, encoder.0.1 and the pooling in one: two rows of its input above and below
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.row_at = 7; k.band_at = 5; k.packed = false;
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
        k.reach = 2;
    } else if (key == "first32_e4" && shaped({{3, 4}, {4, 4}, {5, 4}, {6, 4}}, 9) && !k.arg<int>(5)) {
        k.kind = LIFT;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.row_at = 5; k.band_at = 6; k.packed = false;
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(6));
    } else if (key == "last32_e4" && shaped({{2, 4}, {3, 4}, {4, 4}, {5, 4}}, 10) && !k.arg<int>(4)) {
        k.kind = HEAD;
        k.width = k.arg<int>(2);
        k.height = k.arg<int>(3);
        k.row_at = 4; k.band_at = 5; k.packed = false;
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
    } else if (key == "narrow16_e4" && t.size() == 3 && (t[2] == 0 || t[2] == 2 || t[2] == 3 || t[2] == 5) &&
               shaped({{4, 4}, {5, 4}, {6, 4}, {8, 4}}, 9) && !k.arg<int>(8)) {
        k.kind = t[2] == 3 ? LIFT : t[2] == 2 ? POOL : t[2] == 5 ? HEAD : PLAIN;
        k.width = k.arg<int>(4);
        k.height = k.arg<int>(5);
        k.row_at = 8; k.band_at = 6; k.packed = false;
        k.tall = k.arg<int>(6);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(6));
    } else if (key == "last16_e4" && shaped({{2, 4}, {3, 4}, {4, 4}, {5, 4}}, 9) && !k.arg<int>(4)) {
        k.kind = HEAD;
        k.width = k.arg<int>(2);
        k.height = k.arg<int>(3);
        k.row_at = 4; k.band_at = 5; k.packed = false;
        k.tall = k.arg<int>(5);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
    } else if (key == "enc16_e4" && shaped({{0, 8}, {3, 4}, {4, 4}, {5, 4}, {6, 4}, {7, 4}, {10, 8}, {12, 4}}, 13) && !k.arg<int>(12)) {   // r5/narrow
        k.kind = POOL;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = k.arg<int>(5);
        k.reach = 2;
        k.parts = true;
    } else if (key == "duo32_e4" && t.size() >= 3 && t[2] >= 1 && t[2] <= 3 &&
               shaped({{0, 8}, {3, 4}, {4, 4}, {5, 4}, {6, 4}, {7, 4}, {10, 8}, {12, 4}}, 14) && !k.arg<int>(12)) {
        k.kind = t[2] == 1 ? POOL : MERGE;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = k.arg<int>(5);
        k.reach = 2;
        k.spare = 1;
        k.parts = true;
    } else if (key == "window_pair_e4" && t.size() >= 6 && shaped({{1, sizeof(Grid)}}, 14) && k.params.gridDimY == 1) {
        k.kind = PAIR;
        k.channels = t[0];
        k.in = t[5];
        k.width = k.arg<Grid>(1).width;
        k.height = k.rows = k.arg<Grid>(1).height;
    } else if ((key == "window_pair16" || key == "window_duo16a" || key == "window_duo16b") && t.size() == 10 && t[9] > 0 && shaped({{1, sizeof(Grid)}, {4, 40}, {6, 8}, {7, 4}}, 8) && k.params.gridDimY == 1) {
        // V2: C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL, NW. Pair16Head: input, down, gain, expand (pointers), stop, pooled.
        const int in = t[6], pooled = *reinterpret_cast<const int*>(k.args[4].data() + 36);
        if (!t[8] || (in != 1 && in != 3 && in != 5)) return k;
        k.kind = PAIR;
        k.channels = t[0];
        k.in = in == 3 ? 3 : pooled ? 4 : 1;
        k.width = k.arg<Grid>(1).width;
        k.height = k.rows = k.arg<Grid>(1).height;
        k.head_at = 4; k.tail_at = 5; k.scratch_at = 6;
        k.windows_at = 7; k.per_cta = t[9];
        k.value_unit = 2;
        k.slot = static_cast<size_t>(t[7] == 0 ? 0 : t[7] == 1 ? 1 : 2) * 128 * t[0];   // pair16_scratch<C, LOC> uint4
    } else if (key == "window_pair_i8" && t.size() == 9 && t[8] > 0 && shaped({{1, sizeof(Grid)}, {4, 40}, {6, 8}, {7, 4}}, 8) && k.params.gridDimY == 1) {
        // INT8 (mid_i8.cuh): C, WARPS, R, RQ, RF, HC, IN, LOC, NW. Arguments, buffers and bytes are window_pair16's.
        k.kind = PAIR;
        k.channels = t[0];
        k.in = t[6] == 3 ? 3 : *reinterpret_cast<const int*>(k.args[4].data() + 36) ? 4 : 1;
        k.width = k.arg<Grid>(1).width;
        k.height = k.rows = k.arg<Grid>(1).height;
        k.head_at = 4; k.tail_at = 5; k.scratch_at = 6;
        k.windows_at = 7; k.per_cta = t[8];
        k.value_unit = 2;
        k.slot = static_cast<size_t>(t[7]) * 128 * t[0];
    } else if (key == "window_front16" && t.size() == 3 && shaped({{1, sizeof(Grid)}, {4, 40}, {5, 8}, {6, 4}}, 7) && k.params.gridDimY == 1) {
        // V2: C, WARPS, IN (3 or 5). The first half of window_pair16: reads its input, writes the windows' scratch.
        const Grid& g = k.arg<Grid>(1);
        const int pooled = *reinterpret_cast<const int*>(k.args[4].data() + 36);
        if (k.arg<int>(6) != 4 * g.columns * ((g.height + g.top + 7) / 8)) return k;
        k.kind = FRONT;
        k.channels = t[0];
        k.in = t[2] == 3 ? 3 : pooled ? 4 : 1;
        k.width = g.width;
        k.height = k.rows = g.height;
        k.head_at = 4; k.tail_at = -1; k.scratch_at = 5; k.tiles_at = 6;
        k.slot = static_cast<size_t>(576) * t[0];   // rows16_slot<C> uint4
    } else if (key == "window_back16" && t.size() == 2 && shaped({{1, sizeof(Grid)}, {3, 56}, {4, 8}, {5, 4}}, 6) && k.params.gridDimY == 1) {
        // V2: C, WARPS. The second half: reads the scratch, writes the state and the value field.
        const Grid& g = k.arg<Grid>(1);
        if (k.arg<int>(5) != 4 * g.columns * ((g.height + g.top + 7) / 8)) return k;
        k.kind = BACK;
        k.channels = t[0];
        k.width = g.width;
        k.height = k.rows = g.height;
        k.head_at = -1; k.tail_at = 3; k.scratch_at = 4; k.tiles_at = 5;
        k.value_unit = 2;
        k.slot = static_cast<size_t>(576) * t[0];
    } else if ((key == "dw16" || key == "dw_i8") && t.size() == 4 && shaped({{2, 4}, {3, 4}, {9, 4}}, 10) && !k.arg<int>(9)) {
        k.kind = DEPTHWISE;   // V2: C, R, U, UP; U units of 16 R pixels per CTA
        k.channels = t[0];
        k.up = t[3] > 0;
        k.width = k.arg<int>(2);
        k.height = k.rows = k.arg<int>(3);
        k.cell = 16 * t[1] * t[2];
    } else if (key == "dw_g" && t.size() >= 5 && shaped({{2, 4}, {3, 4}, {9, 4}}, 10)) {
        k.kind = DEPTHWISE;
        k.channels = t[0];
        k.up = t[4] > 0;
        k.width = k.arg<int>(2);
        k.height = k.rows = k.arg<int>(3);
        k.cell = 16 * t[1] * t[2];
    } else if (key == "dw_b" && t.size() >= 4 && shaped({{2, 4}, {3, 4}, {10, 4}}, 11)) {
        k.kind = DEPTHWISE;
        k.channels = t[0];
        k.up = t[2] > 0;
        k.width = k.arg<int>(2);
        k.height = k.rows = k.arg<int>(3);
        k.block = 2 * t[1];
        k.across = (k.width + 7) / 8;
        k.low = 9;
        k.start = 10;
    }
    return k;
}

// The kernels of a captured chain in order; empty when the graph is anything else.
inline std::vector<Kernel> read_chain(CUgraph graph, const std::vector<Signature>& signatures) {
    size_t count = 0;
    ok(cuGraphGetNodes(graph, nullptr, &count), "count");
    std::vector<CUgraphNode> raw(count);
    ok(cuGraphGetNodes(graph, raw.data(), &count), "list");
    std::unordered_map<CUgraphNode, CUgraphNode> next;
    CUgraphNode head = nullptr;
    for (CUgraphNode node : raw) {
        size_t n = 0;
        CUgraphNodeType type;
        ok(cuGraphNodeGetType(node, &type), "type");
        if (type != CU_GRAPH_NODE_TYPE_KERNEL) return {};
        ok(cuGraphNodeGetDependencies(node, nullptr, nullptr, &n), "dependencies");
        if (n == 0) { if (head) return {}; head = node; continue; }
        if (n > 1) return {};
        CUgraphNode before = nullptr;
        CUgraphEdgeData edge{};
        ok(cuGraphNodeGetDependencies(node, &before, &edge, &n), "dependency");
        if (!next.emplace(before, node).second) return {};
    }
    std::vector<Kernel> chain;
    for (CUgraphNode at = head; at; ) {
        chain.push_back(read(at, signatures));
        auto it = next.find(at);
        at = it == next.end() ? nullptr : it->second;
    }
    size_tokens(chain);
    return chain.size() == raw.size() ? chain : std::vector<Kernel>{};
}

// Pairs of consecutive kernels whose rows this file can relate. Any other kernel waits for the whole of the one before it.
inline bool related(const Kernel& k, const Kernel& before) {
    switch (k.kind) {
        case LIFT: return before.kind == FEATURES;
        // The decoder's second block writes where the skip of the first lies. Band by band that is safe while both have rows of the
        // same length; 32-channel rows over a 16-channel skip would run ahead of the bands that still read it.
        case PLAIN: return before.kind == LIFT || before.kind == PLAIN || (before.kind == MERGE && (!before.skip16 || k.out16));
        case POOL: return before.kind == LIFT || before.kind == PLAIN;
        case MERGE: return before.kind == DEPTHWISE && before.up && before.channels == 64;
        case HEAD: return before.kind == PLAIN || before.kind == MERGE;
        case PAIR: case FRONT:
            if (k.in == 4 || k.in == 5) return before.kind == POOL && before.height == 2 * k.height;   // r5/narrow: 5
            if (before.kind == TOKENS) return k.in == 3 && before.up && before.channels == 2 * k.channels && 2 * before.height == k.height;
            if (before.kind != DEPTHWISE) return false;
            return k.in == 1 ? !before.up && 2 * before.channels == k.channels && before.height == 2 * k.height
                             : k.in == 3 && before.up && before.channels == 2 * k.channels && 2 * before.height == k.height;
        case BACK: return before.kind == FRONT && before.channels == k.channels && before.height == k.height;
        case DEPTHWISE: return (before.kind == PAIR || before.kind == BACK) && before.channels == k.channels && before.height == k.height;
        case COMPOSE: return before.kind == HEAD;
        case TOKENS:
            if (before.kind != TOKENS && before.kind != DEPTHWISE) return false;
            if (k.scale == -1) return before.up && before.channels == 2 * k.channels && 2 * before.height == k.height;
            return !before.up && (k.scale == 1 ? 2 * before.channels == k.channels && before.height == 2 * k.height
                                               : before.channels == k.channels && before.height == k.height);
        default: return false;
    }
}

// Rows of the field of `before` that must exist before rows [.., r1) of `k` can be computed. Both in the kernels' own grain.
inline int need(const Kernel& k, const Kernel& before, int r1) {
    if (k.kind == TOKENS && before.kind == TOKENS && !k.align) return std::min(r1, before.span());   // token for token
    int rows = before.rows;
    r1 = (r1 + k.grain - 1) / k.grain;
    switch (k.kind) {
        case LIFT: rows = r1 + 1; break;                                                // the convolution's halo
        case PLAIN: case POOL: rows = (r1 + k.reach + k.spare) * (before.height / k.height); break;   // 2 behind `first`: its pooled field
        case MERGE: case HEAD: rows = ((r1 + k.reach - 2) >> 1) + 2; break;             // low-resolution rows of row r1 - 1 + reach
        case PAIR: case FRONT: rows = k.in == 3 ? r1 / 2 + 1 : 2 * r1; break;           // merge; 2x2 pooling
        case BACK: rows = r1; break;                                                    // the same rows of windows
        case DEPTHWISE: rows = r1 + 2; break;                                           // a band may end inside a row
        case COMPOSE: rows = r1 + 1; break;                                             // the same
        case TOKENS: rows = k.scale == 1 ? 2 * r1 : k.scale == -1 ? r1 / 2 + 1 : r1 + k.halo; break;
        default: break;
    }
    return std::min(rows, before.rows) * before.grain;
}
// First row of the field of `before` that rows [r0, ..) of `k` read, or one in front of it.
inline int first_needed(const Kernel& k, const Kernel& before, int r0) {
    if (k.kind == TOKENS && before.kind == TOKENS && !k.align) return r0;
    const int g = before.grain;
    r0 /= k.grain;
    switch (k.kind) {
        case PLAIN: case POOL: return std::max(0, (r0 - k.reach) * (before.height / k.height));
        case LIFT: return std::max(0, std::min(r0 - 2, before.rows < k.height ? 2 * (before.rows - 1) - k.height : r0 - 2));   // r5/h32: behind warp_h, rows below the picture are read mirrored
        case MERGE: case HEAD: return std::max(0, (r0 - 2) / 2 - 1);
        case PAIR: case FRONT: return g * std::max(0, k.in == 3 ? r0 / 2 - 1 : 2 * r0);
        case BACK: return r0;
        case TOKENS: return g * std::max(0, k.scale == 1 ? 2 * r0 : k.scale == -1 ? r0 / 2 - 1 : r0 - k.halo);
        default: return std::max(0, r0 - 2);
    }
}

// The value field (dw_a_) and the up linear's output (up_scratch_) are written and read level by level. Bands of two levels
// run at once, so every level gets its own region of the buffer. In bytes a full-resolution pixel: `value` holds 64 and
// needs 4 + 2 + 1 + 1/2 for each side of the network; `up` holds 16 and needs that once, and 1/2 for the up linear of the
// global stage, which stays in front.
// `texture` makes a linear texture of 16-byte texels over a range: duo32_e4 reads the up field through one, so a region
// starts on 512 bytes (CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT; on a card that wants more the graph falls back to the chain).
// `scratch_bytes` (FP16 path): the private tiles of window_pair16's windows are in one buffer, found by the window's index.
// Each level's kernel gets its own stretch of it; the two sides of the global stage, which never run together, start over.
// r5/v1: the padding below the picture. Rows of a decoder level that nothing behind reads are not launched: from the picture back
// to the global stage, a kernel keeps the rows that need() asks of it. A window needs all of its input, a depthwise kernel only
// that of the rows that are read. At 1080p one of the 36 rows of windows at 64 channels goes. No kernel in front of the global
// stage loses a row: that stage reads them all.
inline bool related(const Kernel& k, const Kernel& before);
inline int need(const Kernel& k, const Kernel& before, int r1);
inline void trim(std::vector<Kernel>& chain) {
    int asked = chain.empty() ? 0 : chain.back().rows;
    for (size_t i = chain.size(); i-- > 1; ) {
        Kernel& before = chain[i - 1];
        if (chain[i].kind == OTHER || before.kind == OTHER || before.kind == FEATURES || !related(chain[i], before)) return;
        asked = need(chain[i], before, asked);
        if (before.kind == PAIR || before.kind == FRONT || before.kind == BACK) {
            const int top = before.arg<Grid>(1).top;
            asked = before.rows = std::min(before.rows, (asked + top + 7) / 8 * 8 - top);
        } else if (before.kind == DEPTHWISE) {
            const int unit = before.block ? before.block : 1;
            before.rows = std::min(before.rows, (asked + unit - 1) / unit * unit);
        } else asked = before.span();   // launched whole; r5/integ: in its own units (TOKENS)
    }
}

using MakeTexture = std::function<CUtexObject(const void*, size_t)>;
inline void separate(std::vector<Kernel>& chain, size_t value_bytes, size_t up_bytes, const MakeTexture& texture, size_t scratch_bytes = 0) {
    size_t scratch_at = 0;
    for (Kernel& k : chain) {
        if (k.kind == OTHER) scratch_at = 0;
        if (k.kind != PAIR || !k.slot) continue;
        const Grid& g = k.arg<Grid>(1);
        const size_t bytes = static_cast<size_t>((g.columns + k.per_cta - 1) / k.per_cta * k.per_cta) * ((g.height + g.top + 7) / 8) * k.slot;
        if (scratch_at + bytes > scratch_bytes) throw std::runtime_error("graph bands: the windows' scratch buffer does not hold every level");
        k.arg<unsigned char*>(k.scratch_at) += scratch_at;
        scratch_at += bytes;
    }
    // The up field moves together with its reader. Where that is a kernel this file cannot re-point (merge_up with
    // NR_ONEPASS_MERGE=0, level_e4 behind dw_g with NR_LEVEL=4), the writer keeps its place and is launched whole.
    for (size_t i = 0; i < chain.size(); ++i) {
        const Kernel* reader = i + 1 < chain.size() ? &chain[i + 1] : nullptr;
        if (chain[i].kind == DEPTHWISE && chain[i].up && !(reader && (reader->kind == MERGE || (reader->kind == TOKENS && reader->scale == -1) || ((reader->kind == PAIR || reader->kind == FRONT) && reader->in == 3)))) chain[i].kind = OTHER;
    }
    // In front of the global stage the engine may have given the value fields no memory of their own (allocate_shared): all of them lie
    // from the start of the half-resolution state, and the pooled field on the features. A row of each lies above the rows of the field
    // under it that are still read, as a level has half the rows of the one before and no more bytes in each; but only if no band above
    // is still running. So those bands wait for all bands above them (in_order), and the fields stay where they are.
    for (size_t i = 0; i + 1 < chain.size() && chain[i].kind != OTHER; ++i) {
        if (chain[i].kind != POOL || !chain[i].parts || chain[i + 1].kind != PAIR || chain[i + 1].in != 4) continue;
        CUDA_RESOURCE_DESC range{};
        ok(cuTexObjectGetResourceDesc(&range, chain[i].arg<CUtexObject>(0)), "range of a texture");
        const auto& tail = chain[i + 1].args[chain[i + 1].tail_at];
        if (*reinterpret_cast<const CUdeviceptr*>(tail.data() + tail.size() - sizeof(void*)) != range.res.linear.devPtr) continue;
        for (size_t j = 1; j < chain.size() && chain[j].kind != OTHER; ++j) chain[j].in_order = true;
    }
    // A kernel launched whole (the global stage) waits for all in front of it: behind one the value fields start over, in the same
    // buffer or in one of that side's own (Engine::allocate_shared16).
    size_t value_at = 0, value_most = 0, up_at = 0, shift = 0, merged_at = 0, pooled_at = 0;
    bool moved = false;   // the kernel in front writes the up field `shift` bytes into the buffer
    for (size_t i = 0; i + 1 < chain.size(); ++i) {
        Kernel &p = chain[i], &d = chain[i + 1];
        if (p.kind == OTHER) value_at = 0;
        if (p.kind == TOKENS) {   // r5/hmid
            // The merge writes a field (pool_) that the block behind it reads: a region for each level, as for the up field.
            if (p.scale == -1) {
                const size_t bytes = static_cast<size_t>(p.width) * p.height * p.channels * 2;
                if (moved) p.arg<unsigned char*>(0) += shift;
                else up_at = std::max(up_at, bytes / 4);
                unsigned char* const field = p.arg<unsigned char*>(4);
                for (size_t j = i; merged_at && j < chain.size() && chain[j].kind == TOKENS && chain[j].height == p.height; ++j) {
                    for (size_t a = 0; a < chain[j].args.size(); ++a) if (chain[j].args[a].size() == 8 && chain[j].arg<unsigned char*>(a) == field) chain[j].arg<unsigned char*>(a) += merged_at;
                }
                merged_at += (bytes + 511) / 512 * 512;
            }
            // The 2x2 average in front of the down linear goes to the same buffer, behind the pooled field that the last 32-channel
            // block left there for the 64-channel level: that level's lower bands may still read it, and nothing orders them.
            if (p.scale == 1 && p.count == 2 && d.kind == TOKENS && d.arg<unsigned char*>(0) == p.arg<unsigned char*>(1)) {
                if (!pooled_at) for (size_t j = 0; j < i; ++j) if (chain[j].kind == PAIR && chain[j].in == 4) pooled_at = static_cast<size_t>(chain[j].width) * chain[j].height * chain[j].channels;
                pooled_at = (pooled_at + 511) / 512 * 512;
                unsigned char* const field = p.arg<unsigned char*>(1);
                p.arg<unsigned char*>(1) += pooled_at;
                for (size_t j = i + 1; j < chain.size() && j <= i + 2 && chain[j].kind == TOKENS; ++j) if (chain[j].arg<unsigned char*>(0) == field) chain[j].arg<unsigned char*>(0) += pooled_at;   // the down linear, and the expand with NR_PTX_FOLD
                pooled_at += static_cast<size_t>(p.width) * p.height * p.channels;
            }
            moved = false;
            const bool reads = (d.kind == TOKENS && d.scale == -1) || ((d.kind == PAIR || d.kind == FRONT) && d.in == 3);
            if (p.up && reads) {
                up_at = (up_at + 511) / 512 * 512;
                shift = up_at;
                p.arg<unsigned char*>(2) += shift;
                up_at += static_cast<size_t>(p.width) * p.height * p.channels;
                moved = true;
            } else if (p.up) p.kind = OTHER;   // a reader that is not re-pointed: the writer keeps its place and is launched whole
            continue;
        }
        const bool gathers = p.kind == PAIR || p.kind == FRONT;   // reads the up field as PairHead::input
        // A reader whose field was not moved reads from the buffer's start: the first of the decoder, and one behind an up
        // linear that is not registered here (a level on nr-dropin's kernels, NR_PTX=8 or 16). What is written after it starts
        // behind the largest such field.
        if (gathers && p.in == 3 && !moved) up_at = std::max(up_at, static_cast<size_t>(p.width) * p.height * p.channels / 2);
        if (moved && gathers && p.in == 3) p.arg<unsigned char*>(p.head_at) += shift;   // PairHead::input
        if (moved && p.kind == MERGE && !p.parts) p.arg<unsigned char*>(7) += shift;    // Merge32::low
        if (moved && p.kind == MERGE && p.parts) {                                      // duo32_e4: `low`
            CUDA_RESOURCE_DESC range{};
            ok(cuTexObjectGetResourceDesc(&range, p.arg<CUtexObject>(10)), "range of a texture");
            p.arg<CUtexObject>(10) = texture(reinterpret_cast<const unsigned char*>(range.res.linear.devPtr) + shift, range.res.linear.sizeInBytes);
        }
        if ((p.kind != PAIR && p.kind != BACK) || d.kind != DEPTHWISE) { if (p.kind != DEPTHWISE) moved = false; continue; }
        auto& tail = p.args[p.tail_at];
        unsigned char*& out = *reinterpret_cast<unsigned char**>(tail.data() + tail.size() - sizeof(void*));   // PairTail::out
        if (out != d.arg<unsigned char*>(1)) throw std::runtime_error("graph bands: the depthwise kernel does not read the value field of the window kernel in front of it");
        if (!p.in_order) {
            out += value_at;
            d.arg<unsigned char*>(1) += value_at;
            value_at += static_cast<size_t>(p.width) * p.height * p.channels * p.value_unit;
            value_most = std::max(value_most, value_at);
        }
        moved = d.up;
        if (d.up) {   // FP16, half the channels
            up_at = (up_at + 511) / 512 * 512;
            shift = up_at;
            d.arg<unsigned char*>(d.low) += up_at;
            up_at += static_cast<size_t>(d.width) * d.height * d.channels;
        }
    }
    if (value_most > value_bytes || up_at > up_bytes || merged_at > up_bytes || pooled_at > up_bytes) throw std::runtime_error("graph bands: the regions of the levels do not fit their buffer");
    trim(chain);
}

// Windows of a row of windows, in the scratch: whole CTAs, so that a band's last CTA has its slot in front of the next band.
inline int slots_across(const Kernel& k) { return (k.arg<Grid>(1).columns + k.per_cta - 1) / k.per_cta * k.per_cta; }

struct Options {
    int bands = 6;             // per kernel. Measured at 720p to 4K on the RTX 5060: 4 to 8 are within 0.05 ms, 2 and 3 slower
    int band_rows = 80;        // rows per CTA of the one-pass kernels, about
    int least = 4;             // a band with fewer CTAs is left to the next one
    float first_end = 0.3f;    // where the first band of a run of kernels ends; the bands above it shrink from kernel to kernel
    bool features_whole = true;   // measured: bands of it beside `first` gain nothing, and several launches at the head of a
                                  // graph cost 0.1 ms
    int duo_bands = 0;         // duo32_e4: bands of its own number (0: as the others; 1: whole)
    int duo_share = 100;       // its CTAs per row, percent of the captured launch's
    int duo_skew = 0;          // 1: a band with at least a CTA per SM keeps the unequal shares of the captured launch
    int token_bands = 0;       // bands of nr-dropin's kernels (0: as the others; 1: whole)
    std::vector<int> down, up;    // for tuning tools: bands at full and half resolution and at 64 to 512 channels, and back up
};

struct Band { int r0 = 0, r1 = 0, first = 0, count = 0, height = 0, round = 0; };   // rows finished; first unit and units (rows of CTAs, rows of windows, CTAs)

// The band of `k` that starts where `from` ended and finishes at row `limit` or in front of it; the last one runs to the end.
inline Band cut(const Kernel& k, const Band& from, int limit, bool last, const Options& o) {
    const int band_rows = k.tall ? k.tall : o.band_rows;
    Band b;
    b.r0 = b.r1 = from.r1;
    if (last) limit = k.span();
    if (k.kind == TOKENS) {
        const int step = k.align ? k.align * k.grain : k.tile, end = last ? k.span() : std::min(k.span(), limit / step * step);
        if (end <= b.r0) return b;
        b.first = b.r0;
        b.count = b.height = end - b.r0;
        b.r1 = end;
        return b;
    }
    if (k.kind == PAIR || k.kind == FRONT || k.kind == BACK) {
        const Grid& g = k.arg<Grid>(1);
        const int rows = (k.rows + g.top + 7) / 8, end = last ? rows : std::min(rows, (limit + g.top) / 8);
        b.first = from.first + from.count;
        b.count = std::max(0, end - b.first);
        if (b.count) b.r1 = std::min(k.rows, 8 * end - g.top);
    } else if (k.block) {
        const int rows = (k.rows + k.block - 1) / k.block, end = last ? rows : std::min(rows, limit / k.block);
        b.first = from.first + from.count;
        b.count = std::max(0, end - b.first);
        if (b.count) b.r1 = std::min(k.rows, k.block * end);
    } else if (k.cell) {
        const long long pixels = static_cast<long long>(k.width) * k.rows, cells = (pixels + k.cell - 1) / k.cell;
        const long long end = last ? cells : std::min(cells, static_cast<long long>(limit) * k.width / k.cell);
        b.first = from.first + from.count;
        b.count = static_cast<int>(std::max(0ll, end - b.first));
        if (b.count) b.r1 = static_cast<int>(std::min<long long>(k.rows, end * k.cell / k.width));
    } else if (k.parts) {
        const int rows = last ? k.rows - b.r0 : (limit - b.r0) / 2 * 2, sms = k.arg<int>(7);   // `round` of the captured launch
        if (rows <= 0) return b;
        int count = std::max(1, static_cast<int>(static_cast<long long>(k.params.gridDimX) * o.duo_share * rows / (100ll * k.rows)));
        const bool skew = o.duo_skew && count >= sms;
        if (skew) count = (count + sms / 2) / sms * sms;   // the kernel's unequal shares need whole rounds
        b.first = b.r0;
        b.count = count;
        b.height = rows;
        b.round = skew ? sms : count;
        b.r1 = b.r0 + rows;
    } else {
        // Rows per CTA are even (the 2x2 pooling pairs rows inside a CTA), and only the last band may run past its end.
        const int rows = limit - b.r0;
        if (rows <= 0) return b;
        const int count = std::max(1, (rows + band_rows / 2) / band_rows);
        const int height = last ? (rows + 2 * count - 1) / (2 * count) * 2 : rows / (2 * count) * 2;
        if (!height) return b;
        b.first = b.r0;
        b.count = count;
        b.height = height;
        b.r1 = last ? k.rows : b.r0 + count * height;
    }
    return b;
}
// CTAs of the row kernels (FRONT, BACK) for `windows` windows: as many per row tile as the captured launch has, and
// no CTA with more than four row tiles or with none.
inline int row_ctas(const Kernel& k, int windows) {
    const long long tiles = 4ll * windows, all = k.arg<int>(k.tiles_at);
    return static_cast<int>(std::min(tiles, std::max((tiles + 3) / 4, (tiles * k.params.gridDimX + all - 1) / all)));
}
inline int token_grid(const Kernel& k, int tokens) { return static_cast<int>(((k.align ? tokens / k.grain : tokens) * k.units + k.tile - 1) / k.tile); }
inline int ctas(const Kernel& k, const Band& b) {
    if (k.kind == TOKENS) return token_grid(k, b.count) * static_cast<int>(k.along_y ? k.params.gridDimX : k.params.gridDimY) * static_cast<int>(k.params.gridDimZ);
    if (k.kind == FRONT || k.kind == BACK) return row_ctas(k, b.count * k.arg<Grid>(1).columns);
    return k.kind == PAIR ? (b.count * k.arg<Grid>(1).columns + k.per_cta - 1) / k.per_cta : k.block ? b.count * k.across : k.cell || k.parts ? b.count : b.count * static_cast<int>(k.params.gridDimX);
}

// Bands asked for kernel i.
inline int wanted(const std::vector<Kernel>& chain, size_t i, const Options& o) {
    const Kernel& k = chain[i];
    if (k.kind == FEATURES && o.features_whole) return 1;
    if (k.parts && o.duo_bands) return o.duo_bands;
    if (k.kind == TOKENS && o.token_bands) return o.token_bands;
    const bool up = std::any_of(chain.begin(), chain.begin() + i, [](const Kernel& b) { return b.kind == OTHER; });
    const std::vector<int>& table = up ? o.up : o.down;
    if (table.size() != 6) return std::max(1, o.bands);
    const int depth = k.kind == PAIR || k.kind == DEPTHWISE || k.kind == FRONT || k.kind == BACK || k.kind == TOKENS ? (k.channels == 64 ? 2 : k.channels == 128 ? 3 : k.channels == 256 ? 4 : 5)
                      : k.kind == PLAIN || k.kind == POOL || k.kind == MERGE ? 1 : 0;
    return std::max(1, table[up ? 5 - depth : depth]);
}

struct Record { int kernel; unsigned grid, gx, gy; std::vector<std::vector<unsigned char>> args; std::vector<int> after; };   // verify.cpp
struct Plan { std::vector<std::vector<Band>> bands; std::vector<Record> records; };   // bands: empty for a kernel that stays whole

// The bands of every kernel. A band should end where bands of the kernel in front end, less the rows it needs beyond, or it
// waits for one band more than it has to. So the ends inherited from that kernel come first: all of them when more bands are
// wanted than there are (the longest bands are then halved), the most even choice of them otherwise.
inline Plan plan(const std::vector<Kernel>& chain, const Options& o) {
    Plan p;
    p.bands.resize(chain.size());
    for (size_t i = 0; i < chain.size(); ++i) {
        const Kernel& k = chain[i];
        if (k.kind == OTHER) continue;
        const int want = wanted(chain, i, o);
        std::vector<int> ends;   // row limits of the bands but the last
        if (i == 0 || !related(k, chain[i - 1]) || p.bands[i - 1].size() < 2) {
            for (int s = 1; s < want; ++s) ends.push_back(static_cast<int>(k.span() * (o.first_end + (1 - o.first_end) * (s - 1) / (want - 1))));
        } else {
            for (const Band& b : p.bands[i - 1]) {
                if (b.r1 >= chain[i - 1].span()) continue;
                int limit = k.span();
                while (limit > 0 && need(k, chain[i - 1], limit) > b.r1) --limit;
                if (limit > 0 && limit < k.span()) ends.push_back(limit);
            }
            auto from = [&](size_t e) { return e ? ends[e - 1] : 0; };
            auto to = [&](size_t e) { return e < ends.size() ? ends[e] : k.span(); };
            while (static_cast<int>(ends.size()) > want - 1) {   // drop the end whose neighbours are closest
                size_t drop = 0;
                for (size_t e = 1; e < ends.size(); ++e) if (to(e + 1) - from(e) < to(drop + 1) - from(drop)) drop = e;
                ends.erase(ends.begin() + drop);
            }
            while (static_cast<int>(ends.size()) < want - 1) {   // halve the longest band
                size_t longest = 0;
                for (size_t e = 1; e <= ends.size(); ++e) if (to(e) - from(e) > to(longest) - from(longest)) longest = e;
                ends.insert(ends.begin() + longest, (from(longest) + to(longest)) / 2);
            }
        }
        Band before;
        for (size_t s = 0; s <= ends.size(); ++s) {
            const bool last = s == ends.size();
            const Band b = cut(k, before, last ? k.span() : ends[s], last, o);
            if (!b.count || (!last && ctas(k, b) < o.least)) continue;
            p.bands[i].push_back(b);
            before = b;
        }
    }
    return p;
}

// The launch of one band: the captured launch with its band of rows. It owns the argument values.
struct Launch { CUDA_KERNEL_NODE_PARAMS params; std::vector<std::vector<unsigned char>> args; std::vector<void*> list; };
inline std::unique_ptr<Launch> launch_of(const Kernel& kernel, const Band& b) {
    Kernel k = kernel;
    if (k.kind == TOKENS) {
        for (const auto& m : k.moves) k.arg<unsigned char*>(m.arg) += b.first * m.bytes;
        if (k.rows_at >= 0) { k.arg<int>(k.rows_at) = b.r0 / k.grain; k.arg<int>(k.rows_at + 1) = b.r1 / k.grain; }
        else k.arg<int>(k.count_at) = (k.align ? b.count / k.grain : b.count) * k.count;
        (k.along_y ? k.params.gridDimY : k.params.gridDimX) = token_grid(k, b.count);
    } else if (k.kind == PAIR || k.kind == FRONT || k.kind == BACK) {
        const int windows = b.count * k.arg<Grid>(1).columns;
        k.params.gridDimX = k.tiles_at < 0 ? (windows + k.per_cta - 1) / k.per_cta : row_ctas(kernel, windows);
        if (k.windows_at >= 0) k.arg<int>(k.windows_at) = windows;
        if (k.tiles_at >= 0) k.arg<int>(k.tiles_at) = 4 * windows;
        if (k.slot) k.arg<unsigned char*>(k.scratch_at) += static_cast<size_t>(b.first) * slots_across(k) * k.slot;
        k.arg<Grid>(1).top -= 8 * b.first;
    } else if (k.block) {
        k.params.gridDimX = b.count * k.across;
        k.arg<int>(k.start) = b.first * k.across;
    } else if (k.cell) {
        k.params.gridDimX = b.count;
        k.arg<int>(k.kind == DEPTHWISE ? k.start : 6) = b.first;
    } else if (k.parts) {
        k.params.gridDimX = b.count;
        k.arg<int>(5) = b.height;
        k.arg<int>(6) = b.count;
        k.arg<int>(7) = b.round;
        k.arg<int>(12) = b.first;
    } else {
        k.params.gridDimY = b.count;
        k.arg<int>(k.band_at) = b.height;
        k.arg<int>(k.row_at) = k.packed ? (k.arg<int>(k.row_at) & 255) | b.first << 8 : b.first;
    }
    auto l = std::make_unique<Launch>();
    l->params = k.params;
    l->args = std::move(k.args);
    for (auto& a : l->args) l->list.push_back(a.data());
    l->params.kernelParams = l->list.data();
    l->params.extra = nullptr;
    return l;
}

// The graph of a plan. One launch of it on a stream is one launch of the captured graph, in every respect but time.
inline CUgraphExec build(const std::vector<Kernel>& chain, Plan& p) {
    CUgraph g = nullptr;
    ok(cuGraphCreate(&g, 0), "create");
    CUgraphExec exec = nullptr;
    try {
        struct Made { CUgraphNode node; int r0, r1, record; };
        std::vector<Made> before, now;
        std::vector<std::unique_ptr<Launch>> keep;   // until the graph is instantiated
        for (size_t i = 0; i < chain.size(); ++i) {
            const Kernel& k = chain[i];
            const bool all = i == 0 || !related(k, chain[i - 1]);
            now.clear();
            auto add = [&](const CUDA_KERNEL_NODE_PARAMS& params, const Band& b) {
                const int rows = i ? chain[i - 1].span() : 0, lo = all || k.in_order ? 0 : first_needed(k, chain[i - 1], b.r0), hi = all ? rows : need(k, chain[i - 1], b.r1);
                std::vector<CUgraphNode> after;
                Record record{static_cast<int>(i), static_cast<unsigned>(params.gridDimX * params.gridDimY * params.gridDimZ), static_cast<unsigned>(params.gridDimX), static_cast<unsigned>(params.gridDimY), {}, {}};
                for (const Made& m : before) {
                    if (!all && !(m.r1 > lo && m.r0 < hi) && !(hi >= rows && m.r1 >= rows)) continue;
                    after.push_back(m.node);
                    record.after.push_back(m.record);
                }
                CUgraphNode node = nullptr;
                ok(cuGraphAddKernelNode(&node, g, after.data(), after.size(), &params), "add kernel");
                // A cooperative launch (level_e4, level.cuh) stays one: CTAs that wait for each other must all be resident.
                ok(cuGraphKernelNodeCopyAttributes(node, k.source), "copy launch attributes");
                now.push_back({node, b.r0, b.r1 + (k.cell ? 1 : 0), static_cast<int>(p.records.size())});   // a band of cells may end inside a row
                p.records.push_back(std::move(record));
            };
            if (k.kind == OTHER) add(k.params, Band{});
            else for (const Band& b : p.bands[i]) {
                keep.push_back(launch_of(k, b));
                add(keep.back()->params, b);
                p.records.back().args = keep.back()->args;
            }
            before = now;
        }
        nrpace::step();   // r5/selftune
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
    } catch (...) {
        cuGraphDestroy(g);
        throw;
    }
    cuGraphDestroy(g);
    return exec;
}

inline std::string describe(const std::vector<Kernel>& chain, const Plan& p) {
    static const char* names[] = {"other", "features", "lift", "pool", "plain", "merge", "head", "pair", "depthwise", "compose", "front", "back", "tokens"};
    std::string text;
    char line[160];
    for (size_t i = 0; i < chain.size(); ++i) {
        if (chain[i].kind == OTHER) continue;
        std::snprintf(line, sizeof line, "  %2zu %-9s %3d %4dx%-4d", i, names[chain[i].kind], chain[i].channels, chain[i].width, chain[i].rows);
        text += line;
        for (const Band& b : p.bands[i]) { std::snprintf(line, sizeof line, "  [%d, %d) %d", b.r0, b.r1, ctas(chain[i], b)); text += line; }
        text += "\n";
    }
    return text;
}

} // namespace flow
