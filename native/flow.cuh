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
//   duo32_e4                     `start`, `rows`, `jobs` and `round` (duo32.cuh; two blocks in one: POOL or MERGE with a reach of two rows)
// The FP16 path (V2; merge with nr-dropin, track t8) has the same shape and the same arguments in other places:
//   features_h16, compose4, dw16  `start`
//   onepass32_h                   `order` >> 8 and `band`; with EDGE its MODE 1 is HEAD and COMPOSE in one, as last32_e4
//   window_pair16                 the grid's `top`, and its `scratch` moved on by the windows in front of the band (a window's
//                                 private tiles are found by the CTA's index)
//   window_front16, window_back16 the same, and `tiles` (four a window of the band) with as many CTAs per row tile as the
//                                 captured launch has: a window block as two kernels whose CTAs own row tiles (mid16.cuh;
//                                 merge swarm 2, track f16). FRONT reads what PAIR reads and writes the windows' scratch
//                                 only; BACK reads that scratch and writes what PAIR writes, so a band of BACK waits for
//                                 the bands of FRONT that hold its rows of windows. Each level has a scratch buffer of its own.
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

enum Kind { OTHER, FEATURES, LIFT, POOL, PLAIN, MERGE, HEAD, PAIR, DEPTHWISE, COMPOSE, FRONT, BACK };   // LIFT to HEAD: onepass32_e4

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
    int value_unit = 1;             // PAIR: bytes a channel of the value field it writes (E4M3: 1; FP16 path: 2)
    int tiles_at = -1;              // FRONT, BACK: the argument that is the launch's row tiles (four a window)
    bool packed = true;             // the first row is above the low 8 bits of its argument (onepass32_e4's `order`)
    int reach = 1;                  // LIFT to HEAD: rows of its input above and below a row of its output that count
    int spare = 0;                  // and rows below those that it fetches and does not use
    bool parts = false;             // duo32_e4: the rows of all strips are one list, cut into as many parts as there are CTAs
    bool composes = false;          // HEAD on onepass32_h with EDGE: it writes the picture and the history too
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

inline Kernel read(CUgraphNode node, const std::vector<Signature>& signatures) {
    Kernel k;
    ok(cuGraphKernelNodeGetParams(node, &k.params), "kernel parameters");
    k.source = node;
    const char* name = nullptr;
    k.name = cuFuncGetName(&name, k.params.func) == CUDA_SUCCESS && name ? name : "?";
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
    } else if (key == "compose4" && shaped({{1, sizeof(Dims)}, {6, 4}}, 7)) {
        k.kind = COMPOSE;
        k.width = k.arg<Dims>(1).width;
        k.height = k.rows = k.arg<Dims>(1).height;
        k.cell = k.params.blockDimX;
    } else if (key == "onepass32_e4" && t.size() == 5 && shaped({{3, 4}, {4, 4}, {5, 4}, {8, 4}}, 10)) {
        const bool merge = k.arg<void*>(7) != nullptr;   // Merge32::low
        const bool compose = k.arg<void*>(9) != nullptr;  // Compose32::slot: writes the picture as well, not handled
        if (compose || (t[4] == 1 && !merge) || (k.arg<int>(8) >> 8)) return k;
        k.kind = t[4] == 3 ? LIFT : t[4] == 2 ? POOL : t[4] == 1 ? HEAD : merge ? MERGE : PLAIN;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
    } else if (key == "onepass32_h" && t.size() == 5 && t[0] == 4 && shaped({{3, 4}, {4, 4}, {5, 4}, {8, 4}}, 10)) {
        // V2. MODE is the second template argument. With EDGE the head kernel composes too (Compose32::slot is set): HEAD and
        // COMPOSE in one, as last32_e4; the lift kernel only reads the frame slot's constants.
        const bool merge = k.arg<void*>(7) != nullptr;   // Merge32::low
        if ((t[1] == 1 && !merge) || (k.arg<int>(8) >> 8)) return k;
        k.kind = t[1] == 3 ? LIFT : t[1] == 2 ? POOL : t[1] == 1 ? HEAD : merge ? MERGE : PLAIN;
        k.width = k.arg<int>(3);
        k.height = k.arg<int>(4);
        k.rows = std::min<int>(k.height, k.params.gridDimY * k.arg<int>(5));
        k.composes = k.kind == HEAD && t[4] != 0;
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
    } else if (key == "duo32_e4" && t.size() >= 3 && (t[2] == 1 || t[2] == 2) &&
               shaped({{0, 8}, {3, 4}, {4, 4}, {5, 4}, {6, 4}, {7, 4}, {10, 8}, {12, 4}}, 13) && !k.arg<int>(12)) {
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
    } else if (key == "window_pair16" && t.size() == 9 && shaped({{1, sizeof(Grid)}, {4, 40}, {6, 8}}, 7) && k.params.gridDimY == 1) {
        // V2: C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL. Pair16Head: input, down, gain, expand (pointers), stop, pooled.
        const int in = t[6], pooled = *reinterpret_cast<const int*>(k.args[4].data() + 36);
        if (!t[8] || (in != 1 && in != 3 && in != 5)) return k;
        k.kind = PAIR;
        k.channels = t[0];
        k.in = in == 3 ? 3 : pooled ? 4 : 1;
        k.width = k.arg<Grid>(1).width;
        k.height = k.rows = k.arg<Grid>(1).height;
        k.head_at = 4; k.tail_at = 5; k.scratch_at = 6;
        k.value_unit = 2;
        k.slot = static_cast<size_t>(t[7] == 0 ? 0 : t[7] == 1 ? 1 : 2) * 128 * t[0];   // pair16_scratch<C, LOC> uint4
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
    } else if (key == "dw16" && t.size() == 4 && shaped({{2, 4}, {3, 4}, {9, 4}}, 10) && !k.arg<int>(9)) {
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
    return chain.size() == raw.size() ? chain : std::vector<Kernel>{};
}

// Pairs of consecutive kernels whose rows this file can relate. Any other kernel waits for the whole of the one before it.
inline bool related(const Kernel& k, const Kernel& before) {
    switch (k.kind) {
        case LIFT: return before.kind == FEATURES;
        case PLAIN: return before.kind == LIFT || before.kind == PLAIN || before.kind == MERGE;
        case POOL: return before.kind == LIFT || before.kind == PLAIN;
        case MERGE: return before.kind == DEPTHWISE && before.up && before.channels == 64;
        case HEAD: return before.kind == PLAIN || before.kind == MERGE;
        case PAIR: case FRONT:
            if (k.in == 4) return before.kind == POOL && before.height == 2 * k.height;
            if (before.kind != DEPTHWISE) return false;
            return k.in == 1 ? !before.up && 2 * before.channels == k.channels && before.height == 2 * k.height
                             : k.in == 3 && before.up && before.channels == 2 * k.channels && 2 * before.height == k.height;
        case BACK: return before.kind == FRONT && before.channels == k.channels && before.height == k.height;
        case DEPTHWISE: return (before.kind == PAIR || before.kind == BACK) && before.channels == k.channels && before.height == k.height;
        case COMPOSE: return before.kind == HEAD;
        default: return false;
    }
}

// Rows of the field of `before` that must exist before rows [.., r1) of `k` can be computed.
inline int need(const Kernel& k, const Kernel& before, int r1) {
    int rows = before.rows;
    switch (k.kind) {
        case LIFT: rows = r1 + 1; break;                                                // the convolution's halo
        case PLAIN: case POOL: rows = (r1 + k.reach + k.spare) * (before.height / k.height); break;   // 2 behind `first`: its pooled field
        case MERGE: case HEAD: rows = ((r1 + k.reach - 2) >> 1) + 2; break;             // low-resolution rows of row r1 - 1 + reach
        case PAIR: case FRONT: rows = k.in == 3 ? r1 / 2 + 1 : 2 * r1; break;           // merge; 2x2 pooling
        case BACK: rows = r1; break;                                                    // the same rows of windows
        case DEPTHWISE: rows = r1 + 2; break;                                           // a band may end inside a row
        case COMPOSE: rows = r1 + 1; break;                                             // the same
        default: break;
    }
    return std::min(rows, before.rows);
}
// First row of the field of `before` that rows [r0, ..) of `k` read, or one in front of it.
inline int first_needed(const Kernel& k, const Kernel& before, int r0) {
    switch (k.kind) {
        case PLAIN: case POOL: return std::max(0, (r0 - k.reach) * (before.height / k.height));
        case MERGE: case HEAD: return std::max(0, (r0 - 2) / 2 - 1);
        case PAIR: case FRONT: return std::max(0, k.in == 3 ? r0 / 2 - 1 : 2 * r0);
        case BACK: return r0;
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
using MakeTexture = std::function<CUtexObject(const void*, size_t)>;
inline void separate(std::vector<Kernel>& chain, size_t value_bytes, size_t up_bytes, const MakeTexture& texture, size_t scratch_bytes = 0) {
    size_t scratch_at = 0;
    for (Kernel& k : chain) {
        if (k.kind == OTHER) scratch_at = 0;
        if (k.kind != PAIR || !k.slot) continue;
        const Grid& g = k.arg<Grid>(1);
        const size_t bytes = static_cast<size_t>(g.columns) * ((g.height + g.top + 7) / 8) * k.slot;
        if (scratch_at + bytes > scratch_bytes) throw std::runtime_error("graph bands: the windows' scratch buffer does not hold every level");
        k.arg<unsigned char*>(k.scratch_at) += scratch_at;
        scratch_at += bytes;
    }
    // The up field moves together with its reader. Where that is a kernel this file cannot re-point (merge_up with
    // NR_ONEPASS_MERGE=0, level_e4 behind dw_g with NR_LEVEL=4), the writer keeps its place and is launched whole.
    for (size_t i = 0; i < chain.size(); ++i) {
        const Kernel* reader = i + 1 < chain.size() ? &chain[i + 1] : nullptr;
        if (chain[i].kind == DEPTHWISE && chain[i].up && !(reader && (reader->kind == MERGE || ((reader->kind == PAIR || reader->kind == FRONT) && reader->in == 3)))) chain[i].kind = OTHER;
    }
    size_t value_at = 0, up_at = 0, shift = 0;
    bool moved = false;   // the kernel in front writes the up field `shift` bytes into the buffer
    for (size_t i = 0; i + 1 < chain.size(); ++i) {
        Kernel &p = chain[i], &d = chain[i + 1];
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
        out += value_at;
        d.arg<unsigned char*>(1) += value_at;
        value_at += static_cast<size_t>(p.width) * p.height * p.channels * p.value_unit;
        moved = d.up;
        if (d.up) {   // FP16, half the channels
            up_at = (up_at + 511) / 512 * 512;
            shift = up_at;
            d.arg<unsigned char*>(d.low) += up_at;
            up_at += static_cast<size_t>(d.width) * d.height * d.channels;
        }
    }
    if (value_at > value_bytes || up_at > up_bytes) throw std::runtime_error("graph bands: the regions of the levels do not fit their buffer");
}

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
    std::vector<int> down, up;    // for tuning tools: bands at full and half resolution and at 64 to 512 channels, and back up
};

struct Band { int r0 = 0, r1 = 0, first = 0, count = 0, height = 0, round = 0; };   // rows finished; first unit and units (rows of CTAs, rows of windows, CTAs)

// The band of `k` that starts where `from` ended and finishes at row `limit` or in front of it; the last one runs to the end.
inline Band cut(const Kernel& k, const Band& from, int limit, bool last, const Options& o) {
    const int band_rows = o.band_rows;
    Band b;
    b.r0 = b.r1 = from.r1;
    if (last) limit = k.rows;
    if (k.kind == PAIR || k.kind == FRONT || k.kind == BACK) {
        const Grid& g = k.arg<Grid>(1);
        const int rows = (g.height + g.top + 7) / 8, end = last ? rows : std::min(rows, (limit + g.top) / 8);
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
inline int ctas(const Kernel& k, const Band& b) {
    if (k.kind == FRONT || k.kind == BACK) return row_ctas(k, b.count * k.arg<Grid>(1).columns);
    return k.kind == PAIR ? b.count * k.arg<Grid>(1).columns : k.block ? b.count * k.across : k.cell || k.parts ? b.count : b.count * static_cast<int>(k.params.gridDimX);
}

// Bands asked for kernel i.
inline int wanted(const std::vector<Kernel>& chain, size_t i, const Options& o) {
    const Kernel& k = chain[i];
    if (k.kind == FEATURES && o.features_whole) return 1;
    if (k.parts && o.duo_bands) return o.duo_bands;
    const bool up = std::any_of(chain.begin(), chain.begin() + i, [](const Kernel& b) { return b.kind == OTHER; });
    const std::vector<int>& table = up ? o.up : o.down;
    if (table.size() != 6) return std::max(1, o.bands);
    const int depth = k.kind == PAIR || k.kind == DEPTHWISE || k.kind == FRONT || k.kind == BACK ? (k.channels == 64 ? 2 : k.channels == 128 ? 3 : k.channels == 256 ? 4 : 5)
                      : k.kind == PLAIN || k.kind == POOL || k.kind == MERGE ? 1 : 0;
    return std::max(1, table[up ? 5 - depth : depth]);
}

struct Record { int kernel; unsigned grid; std::vector<std::vector<unsigned char>> args; std::vector<int> after; };   // verify.cpp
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
            for (int s = 1; s < want; ++s) ends.push_back(static_cast<int>(k.rows * (o.first_end + (1 - o.first_end) * (s - 1) / (want - 1))));
        } else {
            for (const Band& b : p.bands[i - 1]) {
                if (b.r1 >= chain[i - 1].rows) continue;
                int limit = k.rows;
                while (limit > 0 && need(k, chain[i - 1], limit) > b.r1) --limit;
                if (limit > 0 && limit < k.rows) ends.push_back(limit);
            }
            auto from = [&](size_t e) { return e ? ends[e - 1] : 0; };
            auto to = [&](size_t e) { return e < ends.size() ? ends[e] : k.rows; };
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
            const Band b = cut(k, before, last ? k.rows : ends[s], last, o);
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
    if (k.kind == PAIR || k.kind == FRONT || k.kind == BACK) {
        const int windows = b.count * k.arg<Grid>(1).columns;
        k.params.gridDimX = k.tiles_at < 0 ? windows : row_ctas(kernel, windows);
        if (k.tiles_at >= 0) k.arg<int>(k.tiles_at) = 4 * windows;
        if (k.slot) k.arg<unsigned char*>(k.scratch_at) += static_cast<size_t>(b.first) * k.arg<Grid>(1).columns * k.slot;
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
                const int rows = i ? chain[i - 1].rows : 0, lo = all ? 0 : first_needed(k, chain[i - 1], b.r0), hi = all ? rows : need(k, chain[i - 1], b.r1);
                std::vector<CUgraphNode> after;
                Record record{static_cast<int>(i), params.gridDimX * params.gridDimY, {}, {}};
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
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
    } catch (...) {
        cuGraphDestroy(g);
        throw;
    }
    cuGraphDestroy(g);
    return exec;
}

inline std::string describe(const std::vector<Kernel>& chain, const Plan& p) {
    static const char* names[] = {"other", "features", "lift", "pool", "plain", "merge", "head", "pair", "depthwise", "compose", "front", "back"};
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
