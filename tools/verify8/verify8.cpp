// Data-race check of the banded graph of the V1 path (NATIVE N15), the sister of tools/verify16:
//   verify8.exe <dll> <W> <H> [whole]      whole: kernels outside the global stage may be whole (a switch asked for it)
// The byte ranges every launch reads and writes in the engine's buffers, written by hand from the kernels' index
// arithmetic (features16.cuh, edges32.cuh, onepass32.cuh, duo32.cuh, pair.cuh, dwb.cuh, mid.cuh, resample.cuh) and taken
// from the launch's final arguments, not from flow.cuh's plan, against the order the graph guarantees: two launches that
// are not ordered must not touch the same bytes unless both only read. A kernel that flow.cuh keeps whole (level_e4, the
// global stage) must be ordered against everything, so its accesses need no model. A banded kernel without a model here is
// an error, not a pass. The host's pictures are not modelled (a band writes its own rows of them).
// Limits: inside one launch only a field that is read and written is reported (window_pair_e4 and the depthwise kernels
// update their state in place, each pixel by one CTA: modelled as a write); the counters inside level_e4 are not looked at.
// First written in round 4 (tracks flow, edges, half, mid, narrow; docs/reports/round4/integ.md, "Race checker").
namespace nrpace { inline void step() {} }   // flow.cuh may call it when it builds a graph (native/pace.cuh, self-tuning); nothing to wait for here
#include "flow_checked.cuh"
#define NR_FLOW_GIVEN
#include "../verify16/bands.h"
#include <bitset>
using u8 = unsigned char;
struct Range { const u8 *lo, *hi; bool write; const char* what; };

static const u8* texture_start(CUtexObject t) {
    CUDA_RESOURCE_DESC d{};
    OK(cuTexObjectGetResourceDesc(&d, t));
    return reinterpret_cast<const u8*>(d.res.linear.devPtr);
}

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("verify8 <dll> <W> <H>\n"); return 2; }
    Bench b;
    b.open(argv[1], atoi(argv[2]), atoi(argv[3]));
    if (!b.graph) { std::printf("no captured graph\n"); return 2; }
    auto chain = frame_chain(b);
    int known = 0;
    for (auto& c : chain) known += c.kind != flow::OTHER;
    std::printf("%zu kernels, %d known\n", chain.size(), known);
    if (known < 2) { std::printf("fewer than two registered kernels: no bands, or not the V1 path\n"); return 2; }
    int total_bad = argc > 4 && !std::strcmp(argv[4], "whole") ? 0 : strangers(chain, b);
    auto is = [](const flow::Kernel& k, const char* name) { return k.name.find(name) != std::string::npos; };
    // The up field: what a depthwise kernel writes, the next one reads.
    auto low_of = [&](const flow::Kernel& k) -> const u8* {
        if (k.kind == flow::DEPTHWISE) return k.arg<const u8*>(k.low);
        if (k.kind == flow::PAIR) return k.arg<const u8*>(k.head_at);
        return k.parts ? texture_start(k.arg<CUtexObject>(10)) : k.arg<const u8*>(7);
    };
    for (size_t i = 0; i < chain.size(); ++i) {
        if (chain[i].kind != flow::DEPTHWISE || !chain[i].up) continue;
        const bool reader = i + 1 < chain.size() && (chain[i + 1].kind == flow::MERGE || (chain[i + 1].kind == flow::PAIR && chain[i + 1].in == 3));
        if (!reader || low_of(chain[i]) != low_of(chain[i + 1])) { ++total_bad; std::printf("  kernel %zu: its up field is not where kernel %zu reads it\n", i, i + 1); }
    }
    auto check = [&](flow::Options o) {
        auto p = flow::plan(chain, o);
        CUgraphExec x = flow::build(chain, p);
        const int n = int(p.records.size());
        if (n > 2048) { std::printf("too many launches\n"); std::exit(2); }
        std::vector<std::bitset<2048>> before(n);
        std::vector<std::vector<Range>> acc(n);
        int bad = 0, pairs = 0;
        for (int i = 0; i < n; ++i) {
            for (int d : p.records[i].after) { before[i] |= before[d]; before[i].set(d); }
            auto& r = p.records[i];
            const flow::Kernel& k = chain[r.kernel];
            if (k.kind == flow::OTHER) continue;
            auto& a = r.args;
            auto ptr = [&](size_t j, size_t offset = 0) { return *reinterpret_cast<const u8* const*>(a[j].data() + offset); };
            auto num = [&](size_t j, size_t offset = 0) { return *reinterpret_cast<const int*>(a[j].data() + offset); };
            auto tex = [&](size_t j) { return texture_start(*reinterpret_cast<const CUtexObject*>(a[j].data())); };
            auto fault = [&](const char* what) { if (++bad < 12) std::printf("  launch %d (kernel %d, %.24s): %s\n", i, r.kernel, k.name.c_str(), what); };
            // Units [lo, hi) of `unit` bytes each from `base`, clipped to [0, max).
            auto rows = [&](const u8* base, long long unit, long long lo, long long hi, long long max, bool w, const char* what) {
                lo = std::max(0ll, lo); hi = std::min(max, hi);
                if (base && hi > lo) acc[i].push_back({base + lo * unit, base + hi * unit, w, what});
            };
            // Low rows (y - 1) >> 1 and the next of the rows [y0, y1) that a kernel merges.
            auto low_rows = [&](const u8* base, long long unit, long long y0, long long y1, long long h) {
                y0 = std::max(0ll, y0); y1 = std::min(h, y1);
                rows(base, unit, (y0 - 1) >> 1, ((y1 - 2) >> 1) + 2, h / 2, false, "low rows");
            };
            if (is(k, "features16") || is(k, "compose4")) {
                // Geometry: width, height, padded_width, padded_height. `start` (argument 6): CTAs of blockDimX pixels in front.
                const int W = num(1, 0), H = num(1, 4), PW = num(1, 8), PH = num(1, 12);
                const long long c0 = (long long)num(6) * k.params.blockDimX, c1 = c0 + (long long)r.grid * k.params.blockDimX;
                if (k.kind == flow::FEATURES) {   // slot, g, control, history, warped, output
                    rows(ptr(5), 16, c0, c1, (long long)PW * PH, true, "features");
                    auto inside = [&](long long c) { return std::min<long long>(H, c / PW) * W + (c / PW < H ? std::min<long long>(W, c % PW) : 0); };
                    rows(ptr(4), 8, inside(c0), inside(c1), (long long)W * H, true, "warped");
                    rows(ptr(3), 8ll * W, 0, H, H, false, "history");
                } else {                          // slot, g, control, head, warped, history
                    rows(ptr(3), 8ll * PW, c0 / W, (c1 + W - 1) / W, H, false, "head");
                    rows(ptr(4), 8, c0, c1, (long long)W * H, false, "warped");
                    rows(ptr(5), 8, c0, c1, (long long)W * H, true, "history");
                }
            } else if (is(k, "window_pair_e4")) {
                // state, Windows, ..., PairHead (12), PairTail (13). CTA i is window i of the band; E4M3 state and value.
                const flow::Grid g = *reinterpret_cast<const flow::Grid*>(a[1].data());
                const int C = k.channels;
                if (r.grid % g.columns) fault("a band of windows ends inside a row of windows");
                const long long y0 = -g.top, y1 = y0 + 8ll * (r.grid / g.columns), lo = std::max(0ll, y0), hi = std::min<long long>(g.height, y1);
                const u8* in = ptr(12);
                rows(ptr(0), (long long)g.width * C, lo, hi, g.height, true, "state");
                rows(ptr(13, a[13].size() - 8), (long long)g.width * C, lo, hi, g.height, true, "value");
                if (k.in == 5) rows(in, 32ll * g.width, lo, hi, g.height, false, "pooled");                             // FP16 [h][w][16], narrow16.cuh
                else if (k.in == 4) rows(in, 64ll * g.width, lo, hi, g.height, false, "pooled");                             // FP16 [h][w][32]
                else if (k.in == 1) rows(in, 1ll * g.width * C, 2 * lo, 2 * hi, 2 * g.height, false, "finer state");    // [2h][2w][C / 2]
                else if (k.in == 3) {                                                                                  // FP16 [h / 2][w / 2][C]
                    const long long sh = g.height / 2;
                    rows(in, 1ll * g.width * C, ((lo + 1) >> 1) - 1, std::min(hi >> 1, sh - 1) + 1, sh, false, "up field");
                } else fault("an input of window_pair_e4 without a model");
            } else if (is(k, "duo32_e4")) {
                // src, dst, pooled, width, height, rows, jobs, round, first, second, low, skip_gain, start. Rows [start, start + rows)
                // of every strip; two blocks read two source rows on each side, and one more below is fetched and dropped. KIND 3: states of 16 channels.
                const int w = num(3), h = num(4), jobs = num(6), round = num(7);
                const long long px = flow::integers(k.name, "duo32_e4").at(2) == 3 ? 32 : 64;
                const long long y0 = num(12), y1 = y0 + num(5);
                if (r.grid != unsigned(jobs) || round < 1 || jobs % round || (y0 | y1) & 1) fault("jobs, rounds or rows of duo32_e4 do not fit");
                rows(tex(0), px * w, y0 - 2, y1 + 3, h, false, "source");
                rows(ptr(1), px * w, y0, y1, h, true, "destination");
                if (k.kind == flow::POOL) rows(ptr(2), 64ll * (w / 2), y0 / 2, y1 / 2, h / 2, true, "pooled");
                else rows(tex(10), 64ll * (w / 2), y0 / 2 - 2, y1 / 2 + 2, h / 2, false, "low rows");
            } else if (is(k, "enc16_e4")) {
                // The arguments of duo32_e4; states and pooled field FP16 of 16 channels, two source rows on each side.
                const int w = num(3), h = num(4), jobs = num(6), round = num(7);
                const long long y0 = num(12), y1 = y0 + num(5);
                if (r.grid != unsigned(jobs) || round < 1 || jobs % round || (y0 | y1) & 1) fault("jobs, rounds or rows of enc16_e4 do not fit");
                rows(tex(0), 32ll * w, y0 - 2, y1 + 2, h, false, "source");
                rows(ptr(1), 32ll * w, y0, y1, h, true, "destination");
                rows(ptr(2), 32ll * (w / 2), y0 / 2, y1 / 2, h / 2, true, "pooled");
            } else if (is(k, "narrow16_e4")) {
                // src, dst, pooled, low, width, height, band, Narrow16, start. MODE 3 `first` (E4M3 in and out, pooled), 0 plain, 2 pooled,
                // 5 `last` and head (E4M3 skip, FP16 head of four channels). States FP16 of 16 channels.
                const int w = num(4), h = num(5), mode = flow::integers(k.name, "narrow16_e4").at(2);
                const long long y0 = num(8), y1 = std::min<long long>(h, y0 + (long long)(r.grid / k.params.gridDimX) * num(6));
                if ((mode == 2 || mode == 3) && ((y0 | num(6)) & 1)) fault("odd first row or band");
                rows(ptr(0), (mode == 3 || mode == 5 ? 16ll : 32ll) * w, y0 - 1, y1 + 1, h, false, "source");
                rows(ptr(1), (mode == 3 ? 16ll : mode == 5 ? 8ll : 32ll) * w, y0, y1, h, true, "destination");
                if (mode == 2 || mode == 3) rows(ptr(2), 32ll * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
                if (mode == 5) low_rows(ptr(3), 32ll * (w / 2), y0 - 1, y1 + 1, h);
            } else if (is(k, "last16_e4")) {
                // skip (E4M3), low (FP16), width, height, row0, band, Narrow16, Taps16, Compose32 (8), as last32_e4 with 16 channels.
                const int w = num(2), h = num(3), W = num(8, 8), H = num(8, 12);
                const long long y0 = num(4), y1 = std::min<long long>(h, y0 + (long long)(r.grid / k.params.gridDimX) * num(5));
                if ((y0 | num(5)) & 1) fault("odd first row or band");
                rows(tex(0), 16ll * w, y0 - 1, y1 + 1, h, false, "skip");
                low_rows(tex(1), 32ll * (w / 2), y0 - 1, y1 + 1, h);
                rows(ptr(8, 48), 8ll * W, y0, y1, H, false, "warped");
                rows(ptr(8, 56), 8ll * W, y0, y1, H, true, "history");
            } else if (is(k, "dw_b")) {
                // state, value, width, height, taps, project, gain, up, up_second, low, start. CTA: 8 x 2R pixels.
                const std::vector<int> t = flow::integers(k.name, "dw_b");
                const int w = num(2), h = num(3), C = k.channels, across = (w + 7) / 8, tall = 2 * t[1];
                if (num(10) % across || r.grid % across) fault("a band ends inside a row of blocks");
                const long long y0 = (long long)(num(10) / across) * tall, y1 = y0 + (long long)(r.grid / across) * tall;
                rows(ptr(0), (long long)w * C, y0, y1, h, true, "state");
                rows(ptr(1), (long long)w * C, y0 - 1, y1 + 1, h, false, "value");
                if (t[2]) rows(ptr(9), (long long)w * C, y0, y1, h, true, "up field");                                  // FP16 [h][w][C / 2]
            } else if (is(k, "dw_g")) {
                // state, value, width, height, taps, project, gain, up, low, start. CTA: 16 R U consecutive pixels.
                const std::vector<int> t = flow::integers(k.name, "dw_g");
                const int w = num(2), h = num(3), C = k.channels;
                const long long all = (long long)w * h, cell = 16ll * t[1] * t[2], c0 = num(9) * cell, c1 = std::min(all, c0 + r.grid * cell);
                rows(ptr(0), C, c0, c1, all, true, "state");
                rows(ptr(1), C, c0 - w - 1, c1 + w + 1, all, false, "value");
                if (t[4]) rows(ptr(8), C, c0, c1, all, true, "up field");
            } else if (is(k, "first32_e4")) {
                // field, skip (E4M3), pooled (FP16), width, height, row0, band: the field with one row on each side.
                const int w = num(3), h = num(4);
                const long long y0 = num(5), y1 = std::min<long long>(h, y0 + (long long)(r.grid / k.params.gridDimX) * num(6));
                if ((y0 | num(6)) & 1) fault("odd first row or band");
                rows(tex(0), 16ll * w, y0 - 1, y1 + 1, h, false, "field");
                rows(ptr(1), 32ll * w, y0, y1, h, true, "skip");
                rows(ptr(2), 64ll * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
            } else if (is(k, "last32_e4")) {
                // skip, low, width, height, row0, band, ..., Compose32 (9): slot, Geometry, Conditioning (24 bytes), warped, history.
                const int w = num(2), h = num(3), W = num(9, 8), H = num(9, 12);
                const long long y0 = num(4), y1 = std::min<long long>(h, y0 + (long long)(r.grid / k.params.gridDimX) * num(5));
                if ((y0 | num(5)) & 1) fault("odd first row or band");
                rows(tex(0), 32ll * w, y0 - 1, y1 + 1, h, false, "skip");
                low_rows(tex(1), 64ll * (w / 2), y0 - 1, y1 + 1, h);
                rows(ptr(9, 48), 8ll * W, y0, y1, H, false, "warped");
                rows(ptr(9, 56), 8ll * W, y0, y1, H, true, "history");
            } else if (is(k, "onepass32_e4")) {
                // src, dst, pooled, width, height, band, Block32, Merge32 (low first), order, Compose32 (null: flow.cuh).
                const int w = num(3), h = num(4), order = num(8), mode = flow::integers(k.name, "onepass32_e4").at(4);
                const long long y0 = order >> 8, y1 = std::min<long long>(h, y0 + (long long)(r.grid / k.params.gridDimX) * num(5));
                if ((y0 | num(5)) & 1) fault("odd first row or band");
                rows(ptr(0), (mode == 3 ? 16ll : ptr(7, 24) ? 32ll : mode == 1 && order & 8 ? 32ll : 64ll) * w, y0 - 1, y1 + 1, h, false, "source");
                rows(ptr(1), (mode == 1 ? 8ll : mode == 4 || (mode >= 2 && order & 4) ? 32ll : 64ll) * w, y0, y1, h, true, "destination");
                if (mode == 2 || mode == 3) rows(ptr(2), 64ll * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
                else if (ptr(7)) low_rows(ptr(7), 64ll * (w / 2), y0 - 1, y1 + 1, h);
            } else fault("a kernel in bands without an access model in verify8.cpp");
        }
        // Inside one launch: the CTAs are not ordered, so what one kernel reads beside its own pixels must not be what it writes.
        for (int i = 0; i < n; ++i) for (auto& u : acc[i]) for (auto& v : acc[i]) {
            if (!u.write || v.write || !(u.lo < v.hi && v.lo < u.hi)) continue;
            if (++bad < 12) std::printf("  launch %d (kernel %d) writes its %s where it reads its %s\n", i, p.records[i].kernel, u.what, v.what);
        }
        for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) {
            if (before[i][j]) continue;
            ++pairs;
            const int ki = p.records[i].kernel, kj = p.records[j].kernel;
            if (chain[ki].kind == flow::OTHER || chain[kj].kind == flow::OTHER) {
                if (++bad < 12) std::printf("  launch %d (kernel %d) not ordered against %d (kernel %d)\n", i, ki, j, kj);
                continue;
            }
            for (auto& u : acc[i]) for (auto& v : acc[j]) {
                if (!(u.write || v.write) || !(u.lo < v.hi && v.lo < u.hi)) continue;
                if (++bad < 12) std::printf("  RACE launch %d (kernel %d %s%s) and %d (kernel %d %s%s), %lld bytes\n", i, ki, u.what, u.write ? " W" : "",
                                            j, kj, v.what, v.write ? " W" : "", (long long)(std::min(u.hi, v.hi) - std::max(u.lo, v.lo)));
            }
        }
        for (size_t c = 0; c < chain.size(); ++c) {   // the bands join and cover every row
            if (chain[c].kind == flow::OTHER) continue;
            if (p.bands[c].empty()) { ++bad; std::printf("  kernel %zu: no band at all\n", c); continue; }
            int at = 0;
            for (auto& v : p.bands[c]) {
                if (v.r0 != at && !chain[c].cell) { ++bad; std::printf("  kernel %zu: a band starts at %d, not %d\n", c, v.r0, at); }
                at = v.r1;
            }
            if (at < chain[c].rows) { ++bad; std::printf("  kernel %zu: the bands end at %d of %d\n", c, at, chain[c].rows); }
        }
        std::printf("bands %d rows %d end %.2f least %d features %s%s: %d launches, %d pairs not ordered, %d conflicts\n", o.bands, o.band_rows, o.first_end, o.least,
                    o.features_whole ? "whole" : "banded", o.down.empty() ? "" : ", bands per level", n, pairs, bad);
        total_bad += bad;
        cuGraphExecDestroy(x);
    };
    { auto p = flow::plan(chain, flow::Options{}); std::printf("%s", flow::describe(chain, p).c_str()); }
    check(flow::Options{});
    for (int k : {2, 3, 4, 8, 12}) { flow::Options o; o.bands = k; check(o); }
    srand(1);
    for (int t = 0; t < 60; ++t) {
        flow::Options q;
        q.features_whole = rand() % 2;
        q.band_rows = 24 + 2 * (rand() % 50);
        q.least = 1 + rand() % 30;
        q.first_end = .1f + .1f * (rand() % 7);
        q.bands = 1 + rand() % 9;
        q.duo_bands = rand() % 3 ? 0 : 1 + rand() % 7;
        q.duo_share = 60 + 10 * (rand() % 15);
        q.duo_skew = rand() % 2;
        if (rand() % 2) for (int k = 0; k < 6; ++k) { q.down.push_back(1 + rand() % 8); q.up.push_back(1 + rand() % 8); }
        check(q);
    }
    std::printf("%s\n", total_bad ? "CONFLICTS FOUND" : "no conflict in any plan");
    b.destroy(b.engine);
    return total_bad != 0;
}
