// Data-race check of the banded graph of the FP16 path (NATIVE N17; written by track t8 of the merge):
//   verify16.exe <dll> <W> <H>          with NR_V2_FLOW=6 (with 0 the engine reserves one level's window
//                                       scratch for all: conflicts that no frame has) and the FP16 path selected in the environment (NR_FP16=1, or the
//                                       SM75-only DLL with NR_ALLOW_NEWER_SM=1)
// The byte ranges every launch reads and writes in the engine's buffers, written by hand from the kernels' index arithmetic
// (onepass32_f16.cuh, mid16.cuh, resample.cuh) and taken from the launch's final arguments, not from flow.cuh's plan, against
// (window_front16 and window_back16, NR_V2_ROWS, are modelled as the two halves of window_pair16: both own their windows' slots
// of the level's scratch buffer, the first reads the block's input, the second writes its state and value rows)
// the order the graph guarantees: two launches that are not ordered must not touch the same bytes unless both only read.
// A kernel that flow.cuh keeps whole must be ordered against everything. The host's pictures are not modelled (a band
// writes its own rows of them). A low row that onepass32_h fetches one pair ahead and never uses is not a read.
#include "bands.h"
#include <bitset>
using u8 = unsigned char;
struct Range { const u8 *lo, *hi; bool write; const char* what; };

int main(int argc, char** argv) {
    if (argc < 4) { std::printf("verify16 <dll> <W> <H>\n"); return 2; }
    Bench b;
    b.open(argv[1], atoi(argv[2]), atoi(argv[3]));
    auto chain = frame_chain(b);
    int known = 0;
    for (auto& c : chain) known += c.kind != flow::OTHER;
    std::printf("%zu kernels, %d known\n", chain.size(), known);
    if (known < 2) { std::printf("fewer than two registered kernels: no bands (NR_PTX=255), or not the FP16 path\n"); return 2; }
    int total_bad = 0;
    auto pointer = [](const flow::Kernel& k, size_t arg, size_t offset = 0) { return *reinterpret_cast<const u8* const*>(k.args[arg].data() + offset); };
    // The up field: what a kernel writes, the next one reads.
    auto low_of = [&](const flow::Kernel& k) { return k.kind == flow::DEPTHWISE ? pointer(k, k.low) : k.kind == flow::PAIR || k.kind == flow::FRONT ? pointer(k, k.head_at) : k.kind == flow::TOKENS ? pointer(k, k.up ? 2 : 0) : pointer(k, 7); };
    for (size_t i = 0; i < chain.size(); ++i) {
        if ((chain[i].kind != flow::DEPTHWISE && chain[i].kind != flow::TOKENS) || !chain[i].up) continue;
        const bool reader = i + 1 < chain.size() && (chain[i + 1].kind == flow::MERGE || (chain[i + 1].kind == flow::TOKENS && chain[i + 1].scale == -1) || ((chain[i + 1].kind == flow::PAIR || chain[i + 1].kind == flow::FRONT) && chain[i + 1].in == 3));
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
            // Units [lo, hi) of `unit` bytes each from `base`, clipped to [0, max).
            auto rows = [&](const u8* base, long long unit, long long lo, long long hi, long long max, bool w, const char* what) {
                lo = std::max(0ll, lo); hi = std::min(max, hi);
                if (base && hi > lo) acc[i].push_back({base + lo * unit, base + hi * unit, w, what});
            };
            // r5/h32: `first` without a feature field reads the warped history, rows beyond the picture mirrored (DirectFeatures).
            auto mirrored = [&](size_t io, long long lo, long long hi, long long padded) {
                const long long W = num(io, 8), H = num(io, 12);
                lo = std::max(0ll, lo); hi = std::min(padded, hi);
                rows(ptr(0), 8 * W, lo, hi, H, false, "warped (source)");
                if (hi > H) rows(ptr(0), 8 * W, 2 * (H - 1) - (hi - 1), 2 * (H - 1) - std::max(lo, H) + 1, H, false, "warped (source, mirrored)");
            };
            if (k.kind == flow::FEATURES || k.kind == flow::COMPOSE) {
                // Geometry: width, height, padded_width, padded_height. `start` (argument 6) CTAs of blockDimX pixels.
                const int W = num(1, 0), H = num(1, 4), PW = num(1, 8), PH = num(1, 12);
                const long long c0 = (long long)num(6) * k.params.blockDimX, c1 = c0 + (long long)r.grid * k.params.blockDimX;
                if (k.kind == flow::FEATURES && k.name.find("warp_h") != std::string::npos) {   // r5/h32: the warp alone, pixels of the picture
                    rows(ptr(4), 8, c0, c1, (long long)W * H, true, "warped");
                    rows(ptr(3), 8ll * W, 0, H, H, false, "history");
                } else if (k.kind == flow::FEATURES) {   // features_h16: history, warped, output
                    rows(ptr(5), 16, c0, c1, (long long)PW * PH, true, "features");
                    auto inside = [&](long long c) { return std::min<long long>(H, c / PW) * W + (c / PW < H ? std::min<long long>(W, c % PW) : 0); };
                    rows(ptr(4), 8, inside(c0), inside(c1), (long long)W * H, true, "warped");
                    rows(ptr(3), 8ll * W, 0, H, H, false, "history");
                } else {                          // compose4: head, warped, history
                    rows(ptr(3), 8ll * PW, c0 / W, (c1 + W - 1) / W, H, false, "head");
                    rows(ptr(4), 8, c0, c1, (long long)W * H, false, "warped");
                    rows(ptr(5), 8, c0, c1, (long long)W * H, true, "history");
                }
            } else if (k.kind == flow::PAIR || k.kind == flow::FRONT || k.kind == flow::BACK) {
                // window_pair16: state, Windows, Pair16W, Pair16Attn, Pair16Head, Pair16Tail, scratch. CTA i is window i of the band.
                // window_front16: state, Windows, Pair16W, Pair16Attn, Pair16Head, scratch, tiles; window_back16: state, Windows,
                // Pair16Attn, Pair16Tail, scratch, tiles. The launch is tiles / 4 windows; a CTA owns one to four row tiles of them.
                const flow::Grid g = *reinterpret_cast<const flow::Grid*>(a[1].data());
                const int C = k.channels, tiles = k.tiles_at < 0 ? 0 : num(k.tiles_at), windows = k.tiles_at >= 0 ? tiles / 4 : k.windows_at < 0 ? (int)r.grid : num(7);
                std::vector<int> pt;
                for (const char* key : {"window_pair16", "window_duo16a", "window_duo16b"}) if (pt.empty()) pt = flow::integers(k.name, key);
                if (pt.empty()) pt = flow::integers(k.name, "window_pair_i8");
                const int per = pt.size() == 10 ? pt[9] : pt.size() == 9 ? pt[8] : 1;   // windows per CTA; its scratch is a slot for each
                if (k.tiles_at < 0 && (int)r.grid != (windows + per - 1) / per) { ++bad; std::printf("  launch %d: %u CTAs for %d windows\n", i, r.grid, windows); }
                const long long y0 = -g.top, y1 = y0 + 8ll * (windows / g.columns), lo = std::max(0ll, y0), hi = std::min<long long>(g.height, y1);
                if (windows % g.columns) { ++bad; std::printf("  launch %d: a band of windows ends inside a row of windows\n", i); }
                if (k.tiles_at >= 0 && (tiles % 4 || 4ll * r.grid < tiles || (long long)r.grid > tiles)) { ++bad; std::printf("  launch %d: %u CTAs for %d row tiles\n", i, r.grid, tiles); }
                const bool reads = k.kind != flow::BACK, writes = k.kind != flow::FRONT;
                // FRONT only reads the state (the skip of the decoder merge); BACK writes it.
                if (writes || k.in == 3) rows(ptr(0), 2ll * g.width * C, lo, hi, g.height, writes, "state");
                if (writes) rows(ptr(k.tail_at, a[k.tail_at].size() - 8), 2ll * g.width * C, lo, hi, g.height, true, "value");
                const u8* in = reads ? ptr(k.head_at) : nullptr;
                if (!reads) {}
                else if (k.in == 4) rows(in, 1ll * g.width * C, lo, hi, g.height, false, "pooled");                  // [h][w][C / 2] halves
                else if (k.in == 1) rows(in, 2ll * g.width * C, 2 * lo, 2 * hi, 2 * g.height, false, "finer state");   // [2h][2w][C / 2] halves
                else if (k.in == 3) {                                                                                 // [h / 2][w / 2][C] halves
                    const long long sh = g.height / 2;
                    rows(in, 1ll * g.width * C, ((lo + 1) >> 1) - 1, std::min(hi >> 1, sh - 1) + 1, sh, false, "up field");
                }
                if (k.slot) rows(ptr(k.scratch_at), (long long)k.slot, 0, k.tiles_at < 0 ? (long long)r.grid * per : windows, 1ll << 40, true, "window scratch");
            } else if (k.kind == flow::TOKENS) {
                // nr-dropin's kernels of 512 and 256 channels, from the "Params:" lines and the index arithmetic of their generators
                // (wide_gemm.py, frag_gemm.py, gemm_f16.py, v2_f16.py, win_attn_f16.py, row_f16.py, resample_f16.py) and pool2_f16.
                // In rows of `w` tokens from the launch's own pointers and counts; nothing of flow.cuh's table of moves is used.
                auto is = [&](const char* p) { return k.name.rfind(p, 0) == 0; };
                const long long gx = r.gx, gy = r.gy, inf = 1ll << 40;
                auto bad_grid = [&](long long have, long long want) { if (have != want) { ++bad; std::printf("  launch %d (kernel %d): %lld CTAs where its rows take %lld\n", i, r.kernel, have, want); } };
                if (is("gemm_")) {
                    const bool wide = is("gemm_wide"), frag = is("gemm_frag"); const int at = wide ? 3 : 5, res = wide ? 7 : 3; int bm = 0, bn = 0;
                    std::sscanf(k.name.c_str() + (wide ? 14 : frag ? 17 : 9), "%dx%d", &bm, &bn);
                    const long long M = num(at), N = num(at + 1), K = num(at + 2);
                    const bool y = frag && num(9);
                    bad_grid(y ? gy : gx, (M + bm - 1) / bm); bad_grid(y ? gx : gy, (N + bn - 1) / bn);
                    rows(ptr(0), 2 * K, 0, M, inf, false, "operand");
                    if (res < (int)a.size()) rows(ptr(res), 2 * N, 0, M, inf, false, "residual");
                    rows(ptr(2), 2 * N, 0, M, inf, true, "product");
                } else if (is("ffn_expmid") || is("mlp_split")) {
                    const long long C = is("ffn_expmid") ? num(5) : 64 * num(5), M = num(4);
                    bad_grid(is("ffn_expmid_frag") ? gy : gx, (M + 127) / 128);
                    rows(ptr(0), 2 * (a.size() == 7 ? num(6) : C), 0, M, inf, false, "operand");   // ffn_expmid_fold: K
                    rows(ptr(3), 2 * C, 0, M, inf, true, "product");
                } else if (is("window_attn")) {
                    const long long w = num(4), h = num(5), C = 32 * num(6);
                    bad_grid(gy, (h + num(7) + 7) / 8); bad_grid(gx, (w + num(8) + 7) / 8);
                    rows(ptr(0), 6 * C * w, 0, h, inf, false, "qkv");
                    rows(ptr(3), 2 * C * w, 0, h, inf, true, "attention");
                } else if (is("dwconv3x3") || is("upsample_add")) {
                    const bool dw = is("dwconv3x3"); const long long w = num(dw ? 3 : 5), h = num(dw ? 4 : 6), C = num(dw ? 5 : 7), y0 = num(dw ? 6 : 9), y1 = num(dw ? 7 : 10);
                    bad_grid(gx, ((y1 - y0) * w * (C / 8) + 255) / 256);
                    if (dw) rows(ptr(0), 2 * C * w, y0 - 1, y1 + 1, h, false, "value");
                    else {
                        rows(ptr(0), C * w, (y0 >> 1) - (y0 & 1 ? 0 : 1), std::max(((y1 - 1) >> 1) + 1, y1 > 1 && (y1 - 1) & 1 ? (y1 >> 1) + 1 : 0ll), h / 2, false, "up field");
                        rows(ptr(1), 2 * C * w, y0, y1, h, false, "skip");
                    }
                    rows(ptr(dw ? 2 : 4), 2 * C * w, y0, y1, h, true, "result");
                } else if (is("down_row")) {
                    const long long w = num(3), h = num(4);
                    rows(ptr(0), 2 * 2 * w * 128 * 2, 0, h, inf, false, "finer state");
                    rows(ptr(2), 2 * w * 256, 0, h, inf, true, "state");
                } else {   // pool2_f16
                    const long long w = num(2), h = num(3), C = num(4);
                    rows(ptr(0), 2 * w * C, 0, h, inf, false, "finer state");
                    rows(ptr(1), 2 * (w / 2) * C, 0, h / 2, inf, true, "pooled");
                }
            } else if (k.kind == flow::DEPTHWISE) {
                // dw16, dw_i8: state, value, width, height, taps, project, gain, up, low, start. CTA: k.cell consecutive pixels.
                const int w = num(2), h = num(3), C = k.channels;
                const long long c0 = (long long)num(9) * k.cell, c1 = std::min<long long>((long long)w * h, c0 + (long long)r.grid * k.cell);
                rows(ptr(0), 2ll * C, c0, c1, (long long)w * h, true, "state");
                rows(ptr(1), 2ll * C, c0 - w - 1, c1 + w + 1, (long long)w * h, false, "value");
                if (k.up) rows(ptr(8), 1ll * C, c0, c1, (long long)w * h, true, "up field");
            } else if (k.name.find("enc16_h") != std::string::npos) {   // r5/h32
                // enc16_h: src, dst, pooled, width, height, band, Encoder16H, start.
                const int w = num(3), h = num(4), band = num(5);
                const long long y0 = num(7), bands = r.grid / k.params.gridDimX, y1 = std::min<long long>(h, y0 + bands * band);
                if ((y0 | band) & 1) { ++bad; std::printf("  launch %d: odd first row or band\n", i); }
                rows(ptr(0), 32ll * w, y0 - 2, y1 + 2, h, false, "source");
                rows(ptr(1), 32ll * w, y0, y1, h, true, "destination");
                rows(ptr(2), 64ll * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
            } else if (k.name.find("narrow16_h") != std::string::npos) {   // r5/h32
                // narrow16_h: src, dst, pooled, low, width, height, band, Narrow16H, start, Compose32. States of 16 channels: 32 bytes a pixel.
                const int w = num(4), h = num(5), band = num(6);
                const long long y0 = num(8), bands = r.grid / k.params.gridDimX, y1 = std::min<long long>(h, y0 + bands * band);
                const bool lift = k.kind == flow::LIFT;
                if ((y0 | band) & 1) { ++bad; std::printf("  launch %d: odd first row or band\n", i); }
                const std::vector<int> t = flow::integers(k.name, "narrow16_h");
                if (lift && t.size() == 4 && t[3]) mirrored(9, y0 - 1, y1 + 1, h);
                else rows(ptr(0), (lift ? 16ll : 32ll) * w, y0 - 1, y1 + 1, h, false, "source");
                if (k.kind == flow::HEAD) {
                    const int W = num(9, 8), H = num(9, 12);
                    rows(ptr(9, 48), 8ll * W, y0, y1, H, false, "warped");
                    rows(ptr(9, 56), 8ll * W, y0, y1, H, true, "history");
                    const long long f0 = std::max(0ll, y0 - 1), f1 = std::min<long long>(std::min<long long>(h - 1, y1), k.rows);
                    rows(ptr(3), 32ll * (w / 2), (f0 - 1) >> 1, ((f1 - 1) >> 1) + 2, h / 2, false, "low rows");
                } else rows(ptr(1), 32ll * w, y0, y1, h, true, "destination");
                if (lift || k.kind == flow::POOL) rows(ptr(2), (lift ? 32ll : 64ll) * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
            } else {
                // onepass32_h: src, dst, pooled, width, height, band, Block32H, Merge32, order, Compose32.
                const std::vector<int> t = flow::integers(k.name, k.name.find("onepass32_i") != std::string::npos ? "onepass32_i" : "onepass32_h");
                const int w = num(3), h = num(4), band = num(5), order = num(8);
                const long long y0 = order >> 8, bands = r.grid / k.params.gridDimX, y1 = std::min<long long>(h, y0 + bands * band);
                const bool lift = k.kind == flow::LIFT, head = k.kind == flow::HEAD, edge = t.size() == 5 && t[4];
                const bool skip16 = !lift && !head && t.size() == 5 && t[4] == 2, out16 = !lift && !head && t.size() == 5 && t[4] == 4;   // r5/h32: 16-channel fields
                if ((y0 | band) & 1) { ++bad; std::printf("  launch %d: odd first row or band\n", i); }
                if (lift && t.size() == 5 && t[4] == 3) mirrored(9, y0 - 1, y1 + 1, h);
                else rows(ptr(0), (lift ? (edge ? 16ll : 32ll) : skip16 ? 32ll : 64ll) * w, y0 - 1, y1 + 1, h, false, "source");
                if (head && edge) {
                    // Compose32: slot (8), Geometry (16), Conditioning (24), warped, history.
                    const int W = num(9, 8), H = num(9, 12);
                    rows(ptr(9, 48), 8ll * W, y0, y1, H, false, "warped");
                    rows(ptr(9, 56), 8ll * W, y0, y1, H, true, "history");
                } else rows(ptr(1), (head ? 8ll : out16 ? 32ll : 64ll) * w, y0, y1, h, true, "destination");
                if (lift || k.kind == flow::POOL) rows(ptr(2), 64ll * (w / 2), y0 / 2, (y1 + 1) / 2, h / 2, true, "pooled");
                if (const u8* low = ptr(7)) {   // Merge32::low: rows (y - 1) >> 1 and the next, for the rows y0 - 1 to y1 that are merged
                    const long long f0 = std::max(0ll, y0 - 1), f1 = std::min<long long>(std::min<long long>(h - 1, y1), k.rows);
                    rows(low, 64ll * (w / 2), (f0 - 1) >> 1, ((f1 - 1) >> 1) + 2, h / 2, false, "low rows");
                }
            }
        }
        for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) {
            if (before[i][j]) continue;
            ++pairs;
            if (chain[p.records[i].kernel].kind == flow::OTHER || chain[p.records[j].kernel].kind == flow::OTHER) {
                ++bad; std::printf("  launch %d (kernel %d) not ordered against %d (kernel %d)\n", i, p.records[i].kernel, j, p.records[j].kernel);
                continue;
            }
            for (auto& u : acc[i]) for (auto& v : acc[j]) {
                if (!(u.write || v.write) || !(u.lo < v.hi && v.lo < u.hi)) continue;
                if (++bad < 12) std::printf("  RACE launch %d (kernel %d %s%s) and %d (kernel %d %s%s), %lld bytes\n", i, p.records[i].kernel, u.what, u.write ? " W" : "",
                                            j, p.records[j].kernel, v.what, v.write ? " W" : "", (long long)(std::min(u.hi, v.hi) - std::max(u.lo, v.lo)));
            }
        }
        for (size_t c = 0; c < chain.size(); ++c) {   // the bands join and cover every row
            if (chain[c].kind == flow::OTHER || p.bands[c].empty()) continue;
            int at = 0;
            for (auto& v : p.bands[c]) {
                if (v.r0 != at && !chain[c].cell) { ++bad; std::printf("  kernel %zu: a band starts at %d, not %d\n", c, v.r0, at); }
                at = v.r1;
            }
            if (at < chain[c].span()) { ++bad; std::printf("  kernel %zu: the bands end at %d of %d\n", c, at, chain[c].span()); }
        }
        std::printf("bands %d rows %d end %.2f least %d features %s: %d launches, %d pairs not ordered, %d conflicts\n", o.bands, o.band_rows, o.first_end, o.least,
                    o.features_whole ? "whole" : "banded", n, pairs, bad);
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
        if (rand() % 2) for (int k = 0; k < 6; ++k) { q.down.push_back(1 + rand() % 9); q.up.push_back(1 + rand() % 9); }
        check(q);
    }
    if (!std::getenv("NR_PTX")) total_bad += strangers(chain, b);   // a kernel missing in the lists of names was not looked at (NR_PTX launches some whole on purpose)
    std::printf("%s\n", total_bad ? "CONFLICTS FOUND" : "no conflict in any plan");
    b.destroy(b.engine);
    return total_bad != 0;
}
