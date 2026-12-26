#include "network.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../out/shaders.inc"

namespace nrvk {
namespace {
constexpr uint32_t bindings_per_set = 11;   // 0 to 9 storage buffers, 10 the frame's uniform buffer
constexpr uint32_t frame_binding = 10;
constexpr uint32_t row_groups = 32768;      // workgroups along the rows before the next axis takes over (common.glsl, GROUP)
uint32_t up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
enum { INPUT = -1, OUTPUT = -2, MOTION = -3 };
// Offsets of weights in the units the plain shaders index them by (common.glsl); put() counts in groups of four FP16 values.
uint32_t row_of(uint32_t at) { return at / 8; }
uint32_t quad_of(uint32_t at) { return at / 32; }
uint32_t tile_of(uint32_t at) { return at / 256; }
}

Geometry working_extent(uint32_t w, uint32_t h) {
    const uint32_t aw = 64 * (1 + up(w, 8) % 2), ah = 64 * (1 + up(h, 8) % 2);
    Geometry g{w, h, std::max(320u, up(w, aw) * aw), std::max(320u, up(h, ah) * ah)};
    if (g.ph % (4 * ah) == 0 && g.pw % (4 * aw) == 0) g.pw += aw;
    return g;
}

// ---- weights ---------------------------------------------------------------------------------------------------------

uint32_t Network::put(const std::vector<uint16_t>& values) {
    const size_t at = (image_.size() + 2047) & ~size_t(2047);    // on a tile of 32 x 32 weights (common.glsl)
    image_.resize(at + values.size() * 2);
    std::memcpy(image_.data() + at, values.data(), values.size() * 2);
    return uint32_t(at / 8);
}

Network::Form Network::form(const std::string& shader) const {
    for (const auto& family : options_.families) {
        if (options_.keep_edges && (family[0] == 'e' || family[0] == 'q') && shader.rfind("c32", 0) == 0) continue;
        // The matrix families have one form for every length of a row.
        std::string own = shader;
        if (family != "g_" && own.rfind("gemm_wide_", 0) == 0) own = "gemm_raw_" + own.substr(10);
        for (const auto& s : shader_table) {
            if (family + own != s.name) continue;
            Form f;
            f.shader = s.name;
            if (family != "g_") {
                f.bytes = family[0] == 'e';
                f.inner = family == "e32_" ? 32 : 16;
            }
            return f;
        }
    }
    throw std::runtime_error("no shader " + shader);
}

// [parts][N][K] in the file (a grouped layer: one tensor per part, "<name>0" ...) -> per part, plain: [N / 32][K][32];
// matrices: [N / 16][K / inner][16][inner], in E4M3 at the power of two that puts the largest weight in [16, 32), the grid the
// calibrated weights lie on (tools/qcal), so that nothing is lost.
// heads_first: a projection stored as [q, k, v][head][32], put in the order [head][q, k, v][32] of the windowed blocks.
Network::Weights Network::linear(const Form& form, const std::string& name, uint32_t n, uint32_t k, uint32_t parts, bool heads_first) {
    std::vector<uint16_t> out(size_t(parts) * n * k);
    for (uint32_t part = 0; part < parts; ++part) {
        const auto& in = model_.at(parts > 1 ? name + std::to_string(part) : name, size_t(n) * k);
        uint16_t* to = out.data() + size_t(part) * n * k;
        for (uint32_t row = 0; row < n; ++row) {
            uint32_t from = row;
            if (heads_first) {
                const uint32_t heads = n / 96, head = row / 96, kind = row / 32 % 3;
                from = (kind * heads + head) * 32 + row % 32;
            }
            const uint16_t* w = in.data() + size_t(from) * k;
            if (!form.matrix()) {
                uint16_t* chunk = to + size_t(row / 32) * k * 32 + row % 32;
                for (uint32_t c = 0; c < k; ++c) chunk[size_t(c) * 32] = w[c];
            } else {
                for (uint32_t c = 0; c < k; c += form.inner)
                    std::copy(w + c, w + c + form.inner, to + size_t(row / 16) * k * 16 + size_t(c) * 16 + size_t(row % 16) * form.inner);
            }
        }
    }
    if (!form.bytes) return {put(out), 1.0f};
    uint16_t largest = 0;                                          // FP16 magnitudes compare as their bits
    for (uint16_t v : out) largest = std::max(largest, uint16_t(v & 0x7fff));
    std::vector<uint32_t> times(size_t(largest) + 1);
    for (uint16_t v : out) ++times[v & 0x7fff];
    // 2^exponent * v for every FP16 magnitude there is, once per tensor; the exponent that rounds the fewest values, looked for
    // where tools/qcal/merge.py looks for the grid.
    const int first = largest ? 4 - int(std::floor(std::log2(half_to_float(largest)))) : 0;
    int exponent = first;
    uint64_t least = ~0ull;
    std::vector<uint8_t> code, trial(times.size());
    for (const int e : {first, first + 1, first - 1, first + 2, first - 2, first + 3, first + 4}) {
        uint64_t rounded = 0;
        for (size_t h = 0; h < trial.size(); ++h) {
            if (!times[h]) continue;
            const float v = std::ldexp(half_to_float(uint16_t(h)), e);
            trial[h] = float_to_e4m3(v);
            if (e4m3_to_float(trial[h]) != v) rounded += times[h];
        }
        if (rounded < least) { least = rounded; exponent = e; code = trial; }
        if (!least) break;
    }
    rounded_ += least;
    std::vector<uint16_t> packed(out.size() / 2);
    auto* bytes = reinterpret_cast<uint8_t*>(packed.data());
    for (size_t i = 0; i < out.size(); ++i) {
        const uint16_t h = out[i] & 0x7fff;
        bytes[i] = uint8_t(code[h] | (out[i] >> 8 & 0x80));
    }
    return {put(packed), std::ldexp(1.0f, -exponent)};
}

uint32_t Network::vector(const std::string& name, uint32_t c) {
    const auto& values = model_.at(name, c);
    const uint32_t at = put(values);
    if (name == "main_gain" || name == "full_skip_gain" || name.rfind("skip_gain.", 0) == 0) gains_[name] = {at, values};
    return at;
}

uint32_t Network::gain(const Form& form, const std::string& name, uint32_t c) {
    if (!form.matrix()) return vector(name, c);
    const auto& values = model_.at(name, c);
    std::vector<uint16_t> rows;
    for (int i = 0; i < 16; ++i) rows.insert(rows.end(), values.begin(), values.end());
    return put(rows);
}

uint32_t Network::depthwise(const std::string& name, uint32_t c) {   // [C][9] -> [9][C]
    const auto& in = model_.at(name, size_t(c) * 9);
    std::vector<uint16_t> out(in.size());
    for (uint32_t i = 0; i < c; ++i) for (uint32_t t = 0; t < 9; ++t) out[size_t(t) * c + i] = in[size_t(i) * 9 + t];
    return put(out);
}

// ---- passes ----------------------------------------------------------------------------------------------------------

int Network::tensor(VkDeviceSize bytes, bool keep) {
    Tensor t;
    t.size = (bytes + 255) & ~VkDeviceSize(255);
    t.keep = keep;
    tensors_.push_back(t);
    return int(tensors_.size()) - 1;
}

void Network::pass(const std::string& name, const std::string& shader, uint32_t gx, uint32_t gy, uint32_t gz, std::vector<Binding> b, std::vector<uint32_t> push) {
    const int at = int(passes_.size());
    for (const auto& item : b) if (item.tensor >= 0) {
        auto& t = tensors_[size_t(item.tensor)];
        t.first = std::min(t.first, at);
        t.last = std::max(t.last, at);
    }
    Pass p;
    p.name = name; p.shader = shader;
    p.groups[0] = gx; p.groups[1] = gy; p.groups[2] = gz;
    p.bindings = std::move(b); p.push = std::move(push);
    passes_.push_back(std::move(p));
}

void Network::rows_pass(const std::string& name, const Form& form, uint32_t rows, uint32_t gy, std::vector<Binding> b, std::vector<uint32_t> push) {
    const uint32_t groups = up(rows, form.matrix() ? 16 : 64);
    pass(name, form.shader, std::min(groups, row_groups), gy, up(groups, row_groups), std::move(b), std::move(push));
}

// One product over rows (g_gemm.comp, c_gemm.comp). kind: the shader behind "gemm_".
void Network::gemm(const std::string& label, const std::string& kind, uint32_t rows, uint32_t n, uint32_t k, int in, int out, const std::string& weights, const Gemm& more) {
    const bool norm = kind.find("norm") != std::string::npos;
    const Form f = form("gemm_" + kind);
    const Weights w = linear(f, weights, n, k, 1, more.heads_first);
    uint32_t g = 0;
    if (norm) g = vector(more.gain, n / 96);
    else if (!more.gain.empty()) g = f.matrix() ? gain(f, more.gain, n) : row_of(gain(f, more.gain, n));
    const uint32_t lw = more.to ? more.to->w : 0, lh = more.to ? more.to->h : 0, lb = more.to ? more.to->bw : 0;
    std::vector<uint32_t> push{rows, k / 4, f.matrix() ? n / 4 : n / 32, f.matrix() ? w.at : quad_of(w.at), g, lw, lh, lb, more.source_blocks, bits(more.qscale)};
    if (f.matrix()) push.push_back(bits(w.scale));
    std::vector<Binding> b{{0, in}, {2, out}};
    if (more.residual >= 0) b.push_back({3, more.residual});
    rows_pass(label, f, rows, norm ? n / 96 : std::max(1u, n / 64), std::move(b), std::move(push));
}

// A 32-channel DWConv block. Returns its output state, or -1 for the last block, which writes the picture.
int Network::block32(const std::string& name, const std::string& mode, uint32_t level, int in, int skip, const std::string& skip_gain, const std::string& low_gain, bool last) {
    const Level& l = levels_[level];
    const uint32_t state = l.rows * 64;
    // The last block is computed where it is seen, and one row more for the convolution.
    const uint32_t rows = last ? std::min(up(g_.h + 1, 4) * l.bw * 16, l.rows) : l.rows;
    const Level& s = mode == "pool" ? levels_[level - 1] : levels_[std::min<size_t>(level + 1, levels_.size() - 1)];
    std::string source = mode;
    if (mode == "feat" && options_.families[0] != "g_") {      // the matrix paths: the features in a pass of their own
        const int lifted = tensor(state);
        rows_pass(name + " features", form(options_.half ? "feathalf" : "feat"), rows, 1, {{0, INPUT}, {2, lifted}, {4, MOTION}, {5, history_}, {6, warped_}},
                  {l.w, l.h, l.bw, tile_of(linear(form("feat"), "lift.weight", 32, 16).at)});
        in = lifted;
        source = "raw";
    }
    const int x = tensor(state), v = tensor(state);
    const bool features = source == "feat";
    const Form a = form("c32a_" + source + (features && options_.half ? "half" : ""));
    const Weights expand = linear(a, name + ".ffn.expand.weight", 128, 32), contract = linear(a, name + ".ffn.contract.weight", 32, 128), value = linear(a, name + ".attn.value.weight", 32, 32);
    const uint32_t g1 = gain(a, name + ".ffn_gain", 32), gs = skip_gain.empty() ? 0 : vector(skip_gain, 32), gl = low_gain.empty() ? 0 : vector(low_gain, 32);
    std::vector<uint32_t> push{l.w, l.h, l.bw, s.w, s.h, s.bw};
    if (a.matrix()) push.insert(push.end(), {expand.at, contract.at, g1, value.at, gs, gl, bits(expand.scale), bits(contract.scale), bits(value.scale)});
    else push.insert(push.end(), {tile_of(expand.at), tile_of(contract.at), row_of(g1), tile_of(value.at),
                                  features ? tile_of(linear(a, "lift.weight", 32, 16).at) : 0, row_of(gs), row_of(gl)});
    std::vector<Binding> b{{0, in}, {2, x}, {3, v}};
    if (features) { b.push_back({4, MOTION}); b.push_back({5, history_}); b.push_back({6, warped_}); }
    if (skip >= 0) b.push_back({4, skip});
    rows_pass(name + " a", a, rows, 1, b, push);

    const Form second = form(!last ? "c32b_buf" : options_.half ? "c32b_only" : "c32b_head");
    const Weights project = linear(second, name + ".attn.project.weight", 32, 32);
    const uint32_t dw = depthwise(name + ".attn.dwconv.weight", 32), g2 = gain(second, name + ".attn_gain", 32);
    uint32_t head = 0;
    if (last) {
        const auto& h = model_.at("head.weight", 128);       // [4][32] -> [32][4]
        std::vector<uint16_t> turned(128);
        for (uint32_t n = 0; n < 4; ++n) for (uint32_t k = 0; k < 32; ++k) turned[k * 4 + n] = h[n * 32 + k];
        head = put(turned);
    }
    push = {l.w, l.h, l.bw, last ? g_.w : l.w, last ? g_.h : l.h};
    if (second.matrix()) push.insert(push.end(), {dw, project.at, g2, head, bits(project.scale)});
    else push.insert(push.end(), {row_of(dw), tile_of(project.at), row_of(g2), head});
    if (last && options_.half) {
        const int heads = tensor(VkDeviceSize(l.rows) * 8);
        rows_pass(name + " b, head", second, std::min(up(g_.h, 4) * l.bw * 16, l.rows), 1, {{0, x}, {2, v}, {3, heads}}, push);
        pass("compose", form("compose_half").shader, up(width_, 8), up(height_, 8), 1, {{0, heads}, {3, OUTPUT}, {4, INPUT}, {5, history_}, {6, warped_}}, {l.bw});
        return -1;
    }
    if (last) {
        rows_pass(name + " b, head, compose", second, std::min(up(g_.h, 4) * l.bw * 16, l.rows), 1,
                  {{0, x}, {2, v}, {3, OUTPUT}, {4, INPUT}, {5, history_}, {6, warped_}}, push);
        return -1;
    }
    const int out = tensor(state);
    rows_pass(name + " b", second, l.rows, 1, {{0, x}, {2, v}, {3, out}}, push);
    return out;
}

int Network::feed_forward(const std::string& name, uint32_t level, int x) {
    const Level& l = levels_[level];
    const uint32_t c = l.c, f = c / 4;
    const VkDeviceSize state = VkDeviceSize(l.rows) * c * 2;
    const int mid = tensor(state), out = tensor(state);
    int in = x;
    uint32_t groups = c / 32, k = c, hidden = 128, each = 32, distance = 0;
    std::string expand = ".ffn.expand.weight";
    if (c == 512) {
        in = tensor(state);
        gemm(name + " expand", "raw_lin", l.rows, c, c, x, in, name + ".ffn.expand.weight");
        groups = 8; k = 64; hidden = 256; each = 64; distance = 16;
        expand = ".ffn.expand_grouped.weight";
    }
    const Form m = form(c == 512 ? "mlp_64" : "mlp_32");
    // The expansion of the narrower levels is one matrix whose rows are the groups' hidden channels one after the other.
    const Weights w1 = c == 512 ? linear(m, name + expand, hidden, k, groups) : linear(m, name + expand, 4 * c, c);
    const Weights w2 = linear(m, name + ".ffn.mid.weight", each, hidden, groups);
    std::vector<uint32_t> push{l.rows, f, k / 4, distance};
    if (m.matrix()) push.insert(push.end(), {hidden / 128, w1.at, w2.at, bits(w1.scale), bits(w2.scale)});
    else push.insert(push.end(), {hidden / 32, quad_of(w1.at), tile_of(w2.at)});
    rows_pass(name + " groups", m, l.rows, groups, {{0, in}, {2, mid}}, push);
    Gemm more;
    more.residual = x; more.gain = name + ".ffn_gain";
    gemm(name + " contract", "raw_res", l.rows, c, c, mid, out, name + ".ffn.contract.weight", more);
    return out;
}

// Levels with 64 to 512 channels: feed-forward, then the depthwise block or the window attention of a phase.
int Network::block(const std::string& name, uint32_t level, int in, int phase) {
    const Level& l = levels_[level];
    const uint32_t c = l.c;
    const VkDeviceSize state = VkDeviceSize(l.rows) * c * 2;
    const int x = feed_forward(name, level, in);
    const int context = tensor(state), out = tensor(state);
    if (model_.has(name + ".attn.dwconv.weight")) {
        const int value = tensor(state);
        gemm(name + " value", "raw_lin", l.rows, c, c, x, value, name + ".attn.value.weight");
        rows_pass(name + " depthwise", form("dw"), l.rows, c / 32, {{0, value}, {2, context}}, {l.w, l.h, l.bw, c / 32, row_of(depthwise(name + ".attn.dwconv.weight", c))});
    } else {
        const uint32_t heads = c / 32, top = phase == 1 || phase == 3 ? 4 : 0, left = phase == 1 || phase == 2 ? 4 : 0;
        const int qkv = tensor(state * 3);
        Gemm more;
        more.to = &l; more.gain = name + ".attn.temperature";
        gemm(name + " qkv", "raw_norm", l.rows, 3 * c, c, x, qkv, name + ".attn.qkv.weight", more);
        const Form w = form("window");
        const std::vector<uint32_t> push{l.w, l.h, l.bw, heads, left / 4, top / 4, put(model_.at(name + ".attn.bias", size_t(heads) * 4096))};
        if (w.matrix()) pass(name + " window", w.shader, l.bw, up(l.h, 4), heads, {{0, qkv}, {2, context}}, push);     // a block of queries per workgroup
        else pass(name + " window", w.shader, up(l.w + left, 8), up(l.h + top, 8), heads, {{0, qkv}, {2, context}}, push);
    }
    Gemm more;
    more.residual = x; more.gain = name + ".attn_gain";
    gemm(name + " project", "raw_res", l.rows, c, c, context, out, name + ".attn.project.weight", more);
    return out;
}

int Network::bottleneck(const std::string& name, int in) {
    const uint32_t tokens = (g_.pw >> 6) * (g_.ph >> 6), rows = up(tokens, 64) * 64, c = 1024, heads = 32;     // rows: filled up, c_global.comp
    const VkDeviceSize state = VkDeviceSize(rows) * c * 2;
    const int hidden = tensor(state * 4), x = tensor(state), qkv = tensor(state * 3), context = tensor(state), out = tensor(state);
    gemm(name + " expand", "wide_act", tokens, 4 * c, c, in, hidden, name + ".ffn.expand.weight");
    Gemm more;
    more.residual = in; more.gain = name + ".ffn_gain";
    gemm(name + " contract", "wide_res", tokens, c, 4 * c, hidden, x, name + ".ffn.contract.weight", more);
    Gemm norm;
    norm.qscale = std::sqrt(32.0f); norm.heads_first = true; norm.gain = name + ".attn.temperature";
    gemm(name + " qkv", "wide_norm", tokens, 3 * c, c, x, qkv, name + ".attn.qkv.weight", norm);
    if (form("gemm_wide_norm").matrix()) passes_.back().groups[0] = up(rows, 16);        // the rows behind the last token as zeros
    rows_pass(name + " attention", form("global"), tokens, heads, {{0, qkv}, {2, context}}, {tokens, heads});
    more.residual = x; more.gain = name + ".attn_gain";
    gemm(name + " project", "wide_res", tokens, c, c, context, out, name + ".attn.project.weight", more);
    return out;
}

void Network::build() {
    // Level 0 is the full size, 1 to 5 the encoder's; 6 is the bottleneck, whose tokens need no order.
    for (uint32_t i = 0; i < 7; ++i) {
        Level l;
        l.w = g_.pw >> i; l.h = g_.ph >> i;
        l.bw = up(l.w, 4);
        l.rows = l.bw * up(l.h, 4) * 16;
        l.c = i == 0 ? 32 : 16u << i;
        levels_.push_back(l);
    }
    const uint32_t tokens = levels_[6].w * levels_[6].h;
    dummy_ = tensor(256, true);
    history_ = tensor(VkDeviceSize(width_) * height_ * 8, true);
    warped_ = tensor(options_.half ? VkDeviceSize(width_) * height_ * 8 : VkDeviceSize(levels_[0].rows) * 8);
    int skips[6];
    skips[0] = block32("first", "feat", 0, INPUT, -1, "", "", false);
    int x = block32("encoder.0.0", "pool", 1, skips[0], -1, "", "", false);
    skips[1] = block32("encoder.0.1", "raw", 1, x, -1, "", "", false);
    for (uint32_t level = 1; level <= 5; ++level) {
        // down.<level - 1>: from the encoder's level to the next, or to the bottleneck
        const Level& from = levels_[level];
        const Level& to = levels_[level + 1];
        const bool deepest = level == 5;
        const uint32_t rows = deepest ? tokens : to.rows, c = from.c;
        x = tensor(VkDeviceSize(up(rows, 64) * 64) * 2 * c * 2);
        Gemm more;
        more.to = &to; more.source_blocks = from.bw;
        gemm("down." + std::to_string(level - 1), deepest ? "poolflat_lin" : "pool_lin", rows, 2 * c, c, skips[level], x, "down." + std::to_string(level - 1) + ".weight", more);
        if (deepest) break;
        const std::string e = "encoder." + std::to_string(level) + ".";
        x = block(e + "0", level + 1, x, 0);
        skips[level + 1] = block(e + "1", level + 1, x, 1);
    }
    for (int i = 0; i < 8; ++i) x = bottleneck("bottleneck." + std::to_string(i), x);
    for (uint32_t level = 5; level >= 1; --level) {
        const Level& to = levels_[level];
        const Level& from = levels_[level + 1];
        const uint32_t c = to.c;
        const std::string i = std::to_string(level - 1);
        const int low = tensor(VkDeviceSize(from.rows) * c * 2);
        Gemm more;
        more.to = &from;
        gemm("up." + i, level == 5 ? "flat_tiled" : level == 1 ? "raw_lin32" : "up_lin", from.rows, c, 2 * c, x, low, "up." + i + ".weight", more);
        const std::string d = "decoder." + i + ".", skip_gain = "skip_gain." + i;
        if (level == 1) {
            x = block32(d + "0", "merge", 1, low, skips[1], skip_gain, "", false);
            x = block32(d + "1", "raw", 1, x, -1, "", "", false);
        } else {
            const int merged = tensor(VkDeviceSize(to.rows) * c * 2);
            rows_pass("merge." + i, form("merge"), to.rows, c / 32, {{0, low}, {2, merged}, {4, skips[level]}},
                      {to.w, to.h, to.bw, from.w, from.h, from.bw, c / 32, row_of(vector(skip_gain, c))});
            x = block(d + "0", level, merged, 2);
            x = block(d + "1", level, x, 3);
        }
    }
    block32("last", "mergeg", 0, x, skips[0], "full_skip_gain", "main_gain", true);
}

// Offsets in one buffer: a tensor may lie where another one lies that is no longer read when it is first written.
void Network::place() {
    std::vector<int> order;
    for (size_t i = 0; i < tensors_.size(); ++i) {
        auto& t = tensors_[i];
        if (t.keep) { t.first = 0; t.last = int(passes_.size()); }
        if (t.last >= 0) order.push_back(int(i));
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return tensors_[size_t(a)].size > tensors_[size_t(b)].size; });
    VkDeviceSize end = 0;
    std::vector<int> placed;
    for (int i : order) {
        auto& t = tensors_[size_t(i)];
        std::vector<const Tensor*> close;
        for (int j : placed) {
            const auto& o = tensors_[size_t(j)];
            if (o.first <= t.last && t.first <= o.last) close.push_back(&o);
        }
        std::sort(close.begin(), close.end(), [](const Tensor* a, const Tensor* b) { return a->offset < b->offset; });
        VkDeviceSize at = 0;
        for (const auto* o : close) { if (at + t.size <= o->offset) break; at = std::max(at, o->offset + o->size); }
        t.offset = at;
        end = std::max(end, at + t.size);
        placed.push_back(i);
    }
    for (const auto& t : tensors_) if (t.size > device_->caps.max_range) throw std::runtime_error("a level of this size is larger than the card's storage buffer range");
    pool_.create(*device_, end, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

void Network::pipelines() {
    std::vector<VkDescriptorSetLayoutBinding> b(bindings_per_set);
    for (uint32_t i = 0; i < bindings_per_set; ++i) b[i] = {i, i == frame_binding ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    si.bindingCount = bindings_per_set; si.pBindings = b.data();
    check(vkCreateDescriptorSetLayout(device_->device, &si, nullptr, &set_layout_), "create the set layout");
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount = 1; li.pSetLayouts = &set_layout_; li.pushConstantRangeCount = 1; li.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(device_->device, &li, nullptr, &layout_), "create the pipeline layout");

    for (auto& p : passes_) {
        if (pipelines_.count(p.shader)) continue;
        const ShaderText* found = nullptr;
        for (const auto& s : shader_table) if (p.shader == s.name) found = &s;
        if (!found) throw std::runtime_error("no shader " + p.shader);
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = found->bytes; mi.pCode = found->code;
        VkShaderModule module = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device_->device, &mi, nullptr, &module), found->name);
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = layout_;
        const auto& c = device_->caps;
        const bool sizes = c.subgroup_control && (c.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT);
        const bool matrix = p.shader.rfind("g_", 0) != 0;
        const uint32_t lanes = options_.subgroup ? options_.subgroup : c.subgroup;
        if ((options_.subgroup || matrix) && sizes && lanes >= c.subgroup_min && lanes <= c.subgroup_max) {
            sg.requiredSubgroupSize = lanes;
            ci.stage.pNext = &sg;
        }
        // The matrix shaders: a workgroup is one whole subgroup of `lanes` (coop.glsl).
        const uint32_t constants[2] = {lanes, lanes};
        const VkSpecializationMapEntry entries[2] = {{0, 0, 4}, {1, 4, 4}};
        const VkSpecializationInfo special{2, entries, 8, constants};
        if (matrix) {
            ci.stage.pSpecializationInfo = &special;
            if (c.full_subgroups) ci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        if (device_->statistics) ci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const VkResult made = vkCreateComputePipelines(device_->device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline);
        vkDestroyShaderModule(device_->device, module, nullptr);
        check(made, (std::string("compile the shader ") + found->name).c_str());
        pipelines_[p.shader] = pipeline;
        if (device_->statistics && vkGetPipelineExecutablePropertiesKHR && vkGetPipelineExecutableStatisticsKHR) {
            VkPipelineInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
            which.pipeline = pipeline;
            uint32_t parts = 0;
            vkGetPipelineExecutablePropertiesKHR(device_->device, &which, &parts, nullptr);
            std::vector<VkPipelineExecutablePropertiesKHR> part(parts, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
            vkGetPipelineExecutablePropertiesKHR(device_->device, &which, &parts, part.data());
            for (uint32_t i = 0; i < parts; ++i) {
                VkPipelineExecutableInfoKHR one{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
                one.pipeline = pipeline; one.executableIndex = i;
                uint32_t count = 0;
                vkGetPipelineExecutableStatisticsKHR(device_->device, &one, &count, nullptr);
                std::vector<VkPipelineExecutableStatisticKHR> value(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
                vkGetPipelineExecutableStatisticsKHR(device_->device, &one, &count, value.data());
                statistics_ += p.shader + ": subgroup " + std::to_string(part[i].subgroupSize);
                for (const auto& v : value) {
                    statistics_ += std::string(", ") + v.name + " ";
                    if (v.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR) statistics_ += std::to_string(v.value.f64);
                    else if (v.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR) statistics_ += v.value.b32 ? "yes" : "no";
                    else statistics_ += std::to_string(v.value.u64);
                }
                statistics_ += "\n";
            }
        }
    }
}

// ---- the engine ------------------------------------------------------------------------------------------------------

Network::Network(std::shared_ptr<Device> device, const wchar_t* weights, uint32_t width, uint32_t height, const Options& options)
    : device_(std::move(device)), options_(options) {
    if (!width || !height || width > 16384 || height > 16384) throw std::runtime_error("invalid picture size");
    width_ = width; height_ = height;
    if (options_.half && width >= 640 && height >= 360) g_ = working_extent(up(width, 2), up(height, 2));
    else { options_.half = false; g_ = working_extent(width, height); }
    model_.load(weights);
    try {
        build();
        place();
        pipelines();
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        ci.queueFamilyIndex = device_->family;
        check(vkCreateCommandPool(device_->device, &ci, nullptr, &commands_), "create the command pool");
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
        check(vkCreateSemaphore(device_->device, &semaphore, nullptr, &done_), "create the timeline");
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2 * slots + uint32_t(passes_.size()) + 1;
        if (device_->caps.timestamp_bits) check(vkCreateQueryPool(device_->device, &qi, nullptr, &queries_), "create the query pool");
        frame_buffer_.create(*device_, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        weight_buffer_.create(*device_, image_.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (auto& s : ring_) { s.begin = command(); s.end = command(); }
        main_ = command();
        upload(image_);
        image_ = {};
        const float* c = model_.controls;
        const bool mask = c[4] >= 0;
        const float structure = mask ? c[4] : c[2];
        defaults_ = {sizeof(NrParams), mask, c[0] * 128.f, c[1], structure, mask && c[3] != structure ? c[3] : -1.f, 1.f, 1.f, 1.f, 1.f, {1.f, 1.f, 1.f, 1.f, 1.f}};
        params_ = defaults_;
        std::copy(c, c + 6, lanes_);
        cap_ = cap_default_ = half_to_float(model_.at("blend_scale", 1)[0]);
        if (!(cap_ > 0 && cap_ <= 1)) throw std::runtime_error("invalid history blend cap in the weights");
        model_.tensors.clear();
    } catch (...) {
        destroy();
        throw;
    }
    text_ = options_.path == Path::matrix8 ? "Vulkan, FP8 E4M3 (" : options_.path == Path::matrix16 ? "Vulkan, FP16 (" : "Vulkan, FP16 (plain shaders";
    text_ += options_.tag;
    if (options_.subgroup) text_ += ", subgroups of " + std::to_string(options_.subgroup);
    text_ += ")";
    if (options_.half) text_ += ", network at half resolution";
}

Network::~Network() { destroy(); }

void Network::destroy() {
    const VkDevice d = device_->device;
    if (submitted_) { try { finish(); } catch (...) {} }
    if (queries_) vkDestroyQueryPool(d, queries_, nullptr);
    if (done_) vkDestroySemaphore(d, done_, nullptr);
    if (commands_) vkDestroyCommandPool(d, commands_, nullptr);
    for (auto& p : pipelines_) vkDestroyPipeline(d, p.second, nullptr);
    if (descriptors_) vkDestroyDescriptorPool(d, descriptors_, nullptr);
    if (layout_) vkDestroyPipelineLayout(d, layout_, nullptr);
    if (set_layout_) vkDestroyDescriptorSetLayout(d, set_layout_, nullptr);
    queries_ = VK_NULL_HANDLE; done_ = VK_NULL_HANDLE; commands_ = VK_NULL_HANDLE; descriptors_ = VK_NULL_HANDLE; layout_ = VK_NULL_HANDLE; set_layout_ = VK_NULL_HANDLE;
    pipelines_.clear();
}

VkCommandBuffer Network::command() {
    VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    info.commandPool = commands_; info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; info.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check(vkAllocateCommandBuffers(device_->device, &info, &cmd), "allocate a command buffer");
    return cmd;
}

void Network::barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags did, VkPipelineStageFlags to, VkAccessFlags will) {
    VkMemoryBarrier m{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, did, will};
    vkCmdPipelineBarrier(cmd, from, to, 0, 1, &m, 0, nullptr, 0, nullptr);
}

void Network::upload(const std::vector<uint8_t>& image) {
    Buffer staging;
    staging.create(*device_, image.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    std::memcpy(staging.mapped, image.data(), image.size());
    VkCommandBuffer cmd = ring_[0].begin;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(cmd, &bi), "begin the upload");
    const VkBufferCopy all{0, 0, image.size()};
    vkCmdCopyBuffer(cmd, staging.buffer, weight_buffer_.buffer, 1, &all);
    vkCmdFillBuffer(cmd, pool_.buffer, 0, VK_WHOLE_SIZE, 0);
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    check(vkEndCommandBuffer(cmd), "end the upload");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    check(vkQueueSubmit(device_->queue, 1, &si, VK_NULL_HANDLE), "submit the upload");
    check(vkQueueWaitIdle(device_->queue), "wait for the upload");
}

void Network::bind(const Io& io) {
    io_ = io;
    const uint32_t count = uint32_t(passes_.size());
    const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count * (bindings_per_set - 1)}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, count}};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = count; pi.poolSizeCount = 2; pi.pPoolSizes = sizes;
    check(vkCreateDescriptorPool(device_->device, &pi, nullptr, &descriptors_), "create the descriptor pool");
    for (auto& p : passes_) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = descriptors_; ai.descriptorSetCount = 1; ai.pSetLayouts = &set_layout_;
        check(vkAllocateDescriptorSets(device_->device, &ai, &p.set), "allocate a descriptor set");
        VkDescriptorBufferInfo info[bindings_per_set];
        for (auto& i : info) i = {pool_.buffer, tensors_[size_t(dummy_)].offset, 256};      // every binding is something
        info[1] = {weight_buffer_.buffer, 0, VK_WHOLE_SIZE};
        info[frame_binding] = {frame_buffer_.buffer, 0, sizeof(FrameData)};
        for (const auto& b : p.bindings) {
            if (b.tensor >= 0) info[b.slot] = {pool_.buffer, tensors_[size_t(b.tensor)].offset, tensors_[size_t(b.tensor)].size};
            else info[b.slot] = {b.tensor == INPUT ? io.input : b.tensor == OUTPUT ? io.output : io.motion, 0, VK_WHOLE_SIZE};
        }
        VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        w[0].dstSet = w[1].dstSet = p.set;
        w[0].descriptorCount = frame_binding; w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[0].pBufferInfo = info;
        w[1].dstBinding = frame_binding; w[1].descriptorCount = 1; w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[1].pBufferInfo = &info[frame_binding];
        vkUpdateDescriptorSets(device_->device, 2, w, 0, nullptr);
    }
    record();
}

void Network::record() {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    check(vkBeginCommandBuffer(main_, &bi), "begin the frame's commands");
    const bool profile = options_.profile && queries_;
    if (profile) {
        vkCmdResetQueryPool(main_, queries_, 2 * slots, uint32_t(passes_.size()) + 1);
        vkCmdWriteTimestamp(main_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, 2 * slots);
    }
    VkPipeline bound = VK_NULL_HANDLE;
    for (size_t i = 0; i < passes_.size(); ++i) {
        const auto& p = passes_[i];
        const VkPipeline pipeline = pipelines_.at(p.shader);
        if (pipeline != bound) vkCmdBindPipeline(main_, VK_PIPELINE_BIND_POINT_COMPUTE, bound = pipeline);
        vkCmdBindDescriptorSets(main_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &p.set, 0, nullptr);
        uint32_t push[16]{};
        std::copy(p.push.begin(), p.push.end(), push);
        vkCmdPushConstants(main_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push);
        vkCmdDispatch(main_, p.groups[0], p.groups[1], p.groups[2]);
        barrier(main_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (profile) vkCmdWriteTimestamp(main_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, 2 * slots + 1 + uint32_t(i));
    }
    check(vkEndCommandBuffer(main_), "end the frame's commands");
}

void Network::set_params(const NrParams* given) {
    NrParams next = defaults_;
    if (given) {
        if (given->size != sizeof(NrParams)) throw std::runtime_error("invalid NrParams size");
        next = *given;
        auto limit = [](float& v, float low, float high) {
            if (!std::isfinite(v)) throw std::runtime_error("a parameter is not finite");
            v = std::min(std::max(v, low), high);
        };
        next.auto_mask = next.auto_mask != 0;
        limit(next.style, 0.f, 10.f); limit(next.tone, -1.f, 2.f); limit(next.structure, 0.f, 2.f); limit(next.skin, -1.f, 2.f);
        if (next.skin < 0) next.skin = -1.f;
        for (float* v : {&next.noise, &next.blend, &next.main_gain, &next.full_skip}) limit(*v, 0.f, 2.f);
        for (float& v : next.skip) limit(v, 0.f, 2.f);
    }
    if (!std::memcmp(&next, &params_, sizeof(next))) return;
    params_ = next;
    params_changed_ = true;
}

// As Engine::apply_params (native/engine.cu): the lanes and the cap go with the frame, the merge gains into the weights.
void Network::apply_params(VkCommandBuffer cmd) {
    if (!params_changed_) return;
    params_changed_ = false;
    const NrParams& p = params_;
    if (!std::memcmp(&p, &defaults_, sizeof(p))) std::copy(model_.controls, model_.controls + 6, lanes_);
    else {
        const float skin = p.skin < 0 ? p.structure : p.skin;
        const float lanes[6] = {p.style / 128.f, p.tone, p.auto_mask ? 1.f : p.structure, p.auto_mask ? skin : -1.f, p.auto_mask ? p.structure : -1.f, 0.f};
        std::copy(lanes, lanes + 6, lanes_);
    }
    cap_ = std::min(1.f, p.blend * cap_default_);
    for (auto& entry : gains_) {
        auto& gain = entry.second;
        const float factor = entry.first == "main_gain" ? p.main_gain : entry.first == "full_skip_gain" ? p.full_skip : p.skip[entry.first.back() - '0'];
        if (factor == gain.factor) continue;
        gain.factor = factor;
        std::vector<uint16_t> scaled(gain.values.size());
        for (size_t i = 0; i < scaled.size(); ++i) scaled[i] = float_to_half(half_to_float(gain.values[i]) * factor);
        vkCmdUpdateBuffer(cmd, weight_buffer_.buffer, VkDeviceSize(gain.at) * 8, scaled.size() * 2, scaled.data());
    }
}

void Network::submit(const FrameIn& in, VkSemaphore wait, uint64_t wait_value, VkSemaphore signal, uint64_t signal_value) {
    if (!descriptors_) throw std::runtime_error("no buffers bound");
    if (in.in_pitch < 4 * width_ || in.out_pitch < 4 * width_ || (in.in_pitch | in.out_pitch) & 3) throw std::runtime_error("invalid picture pitch");
    if (in.motion && (!in.motion_w || !in.motion_h || in.motion_w > 8192 || in.motion_h > 8192 || in.motion_pitch < in.motion_w * (in.motion_half ? 4 : 8) ||
                      (in.motion_pitch & 3) || !std::isfinite(in.scale_x) || !std::isfinite(in.scale_y))) throw std::runtime_error("invalid motion vectors");
    if (!std::isfinite(in.intensity)) throw std::runtime_error("invalid intensity");
    Slot& slot = ring_[submitted_ % slots];
    if (slot.value) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1; wi.pSemaphores = &done_; wi.pValues = &slot.value;
        const VkResult r = vkWaitSemaphores(device_->device, &wi, 5000000000ull);
        if (r == VK_TIMEOUT) throw std::runtime_error("the card has not finished a frame in 5 seconds");
        check(r, "wait for a frame");
    }
    collect();
    const uint32_t index = uint32_t(submitted_ % slots);
    FrameData f{};
    f.w = width_; f.h = height_; f.pw = g_.pw; f.ph = g_.ph; f.nw = g_.w; f.nh = g_.h;
    f.in_pitch = in.in_pitch / 4; f.out_pitch = in.out_pitch / 4;
    f.motion_w = in.motion ? in.motion_w : 1; f.motion_h = in.motion ? in.motion_h : 1; f.motion_pitch = in.motion_pitch / 4; f.motion_half = in.motion_half;
    f.seed = ++seed_;
    f.use_history = in.motion && history_valid_ && !in.reset;
    f.scale_x = in.scale_x; f.scale_y = in.scale_y;
    f.residual_scale = std::min(std::max(in.intensity, 0.f), 2.f) / model_.divisor;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(slot.begin, &bi), "begin a frame");
    // Behind the frame before: its last pass wrote the history and the picture, and read the buffers written here.
    barrier(slot.begin, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (queries_) {
        vkCmdResetQueryPool(slot.begin, queries_, 2 * index, 2);
        vkCmdWriteTimestamp(slot.begin, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, 2 * index);
    }
    auto hand = [&](VkCommandBuffer cmd, bool take) {      // shared buffers belong to Direct3D between the frames
        if (!io_.external) return;
        VkBufferMemoryBarrier b[3];
        const VkBuffer list[3] = {io_.input, io_.motion, io_.output};
        for (int i = 0; i < 3; ++i) {
            b[i] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            b[i].srcAccessMask = take ? 0 : VK_ACCESS_SHADER_WRITE_BIT;
            b[i].dstAccessMask = take ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : 0;
            b[i].srcQueueFamilyIndex = take ? VK_QUEUE_FAMILY_EXTERNAL : device_->family;
            b[i].dstQueueFamilyIndex = take ? device_->family : VK_QUEUE_FAMILY_EXTERNAL;
            b[i].buffer = list[i]; b[i].size = VK_WHOLE_SIZE;
        }
        vkCmdPipelineBarrier(cmd, take ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             take ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 3, b, 0, nullptr);
    };
    hand(slot.begin, true);
    if (io_.before) io_.before(slot.begin);
    apply_params(slot.begin);
    f.blend_cap = cap_;
    std::copy(lanes_, lanes_ + 6, f.lanes);
    f.noise = params_.noise;
    vkCmdUpdateBuffer(slot.begin, frame_buffer_.buffer, 0, sizeof(f), &f);
    barrier(slot.begin, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT);
    check(vkEndCommandBuffer(slot.begin), "end a frame's head");
    check(vkBeginCommandBuffer(slot.end, &bi), "begin a frame's tail");
    if (io_.after) {
        barrier(slot.end, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        io_.after(slot.end);
    }
    hand(slot.end, false);
    if (queries_) vkCmdWriteTimestamp(slot.end, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queries_, 2 * index + 1);
    if (!io_.external) barrier(slot.end, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT);
    check(vkEndCommandBuffer(slot.end), "end a frame's tail");

    const VkCommandBuffer list[3] = {slot.begin, main_, slot.end};
    const uint64_t value = submitted_ + 1;
    const VkSemaphore signals[2] = {done_, signal};
    const uint64_t signal_values[2] = {value, signal_value};
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ti.waitSemaphoreValueCount = wait ? 1 : 0; ti.pWaitSemaphoreValues = &wait_value;
    ti.signalSemaphoreValueCount = signal ? 2 : 1; ti.pSignalSemaphoreValues = signal_values;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ti};
    si.waitSemaphoreCount = wait ? 1 : 0; si.pWaitSemaphores = &wait; si.pWaitDstStageMask = &stage;
    si.commandBufferCount = 3; si.pCommandBuffers = list;
    si.signalSemaphoreCount = signal ? 2 : 1; si.pSignalSemaphores = signals;
    check(vkQueueSubmit(device_->queue, 1, &si, VK_NULL_HANDLE), "submit a frame");
    submitted_ = value;
    slot.value = value;
    slot.timed = queries_ != VK_NULL_HANDLE;
    history_valid_ = true;
}

void Network::collect() {
    uint64_t reached = 0;
    vkGetSemaphoreCounterValue(device_->device, done_, &reached);
    for (uint32_t i = 0; i < slots; ++i) {
        if (!ring_[i].timed || ring_[i].value > reached) continue;
        ring_[i].timed = false;
        uint64_t t[2]{};
        if (vkGetQueryPoolResults(device_->device, queries_, 2 * i, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) continue;
        const uint64_t mask = device_->caps.timestamp_bits >= 64 ? ~0ull : (1ull << device_->caps.timestamp_bits) - 1;
        time_sum_ += double((t[1] - t[0]) & mask) * device_->caps.timestamp_period * 1e-6;
        ++time_count_;
    }
}

void Network::finish() {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1; wi.pSemaphores = &done_; wi.pValues = &submitted_;
    const VkResult r = vkWaitSemaphores(device_->device, &wi, 20000000000ull);
    if (r == VK_TIMEOUT) throw std::runtime_error("the card has not finished in 20 seconds");
    check(r, "wait for the frames");
    collect();
}

bool Network::take_times(double* sum, uint32_t* count) {
    if (!queries_) return false;
    collect();
    *sum = time_sum_; *count = time_count_;
    time_sum_ = 0; time_count_ = 0;
    return true;
}

std::vector<PassTime> Network::profile() {
    std::vector<PassTime> out;
    if (!options_.profile || !queries_) return out;
    std::vector<uint64_t> t(passes_.size() + 1);
    check(vkGetQueryPoolResults(device_->device, queries_, 2 * slots, uint32_t(t.size()), t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "read the timestamps");
    for (size_t i = 0; i < passes_.size(); ++i) out.push_back({passes_[i].name + "|" + passes_[i].shader, double(t[i + 1] - t[i]) * device_->caps.timestamp_period * 1e-6});
    return out;
}

bool Network::history_is_finite() {
    finish();
    const auto& t = tensors_[size_t(history_)];
    Buffer back;
    back.create(*device_, t.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    VkCommandBuffer cmd = command();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(cmd, &bi), "begin a read back");
    const VkBufferCopy all{t.offset, 0, t.size};
    vkCmdCopyBuffer(cmd, pool_.buffer, back.buffer, 1, &all);
    barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    check(vkEndCommandBuffer(cmd), "end a read back");
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    check(vkQueueSubmit(device_->queue, 1, &si, VK_NULL_HANDLE), "submit a read back");
    check(vkQueueWaitIdle(device_->queue), "wait for a read back");
    const auto* h = static_cast<const uint16_t*>(back.mapped);
    for (size_t i = 0; i < size_t(width_) * height_ * 4; ++i) {
        const float v = half_to_float(h[i]);
        if (!(v >= 0.0f && v <= 1.0f)) return false;
    }
    return true;
}

}   // namespace nrvk
