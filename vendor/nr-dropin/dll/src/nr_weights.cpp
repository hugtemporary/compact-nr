#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#include "nr_weights.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

struct JsonCursor {
    const std::string& s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_number(double& out) {
        ws();
        size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        if (i < s.size() && s[i] == '.') {
            ++i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
            while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
        }
        if (i == start) return false;
        out = std::strtod(s.substr(start, i - start).c_str(), nullptr);
        return true;
    }
    bool skip_value() {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') { std::string tmp; return parse_string(tmp); }
        if (c == '{') {
            ++i;
            if (eat('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !eat(':') || !skip_value()) return false;
                if (eat('}')) return true;
                if (!eat(',')) return false;
            }
        }
        if (c == '[') {
            ++i;
            if (eat(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (eat(']')) return true;
                if (!eat(',')) return false;
            }
        }
        if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        double num = 0;
        return parse_number(num);
    }
};

std::wstring join_path(const std::wstring& dir, const wchar_t* name) {
    if (dir.empty()) return name;
    if (dir.back() == L'\\' || dir.back() == L'/') return dir + name;
    return dir + L'\\' + name;
}

// {"style": 2, "local_tone": 1.0, "structure": 1.0, "skin_structure": -1.0, "auto_mask": true}
bool parse_controls(JsonCursor& c, NrControls& out) {
    if (!c.eat('{')) return false;
    unsigned seen = 0;
    while (true) {
        std::string k;
        double v = 0;
        if (!c.parse_string(k) || !c.eat(':')) return false;
        if (k == "auto_mask") {
            c.ws();
            const bool yes = c.s.compare(c.i, 4, "true") == 0;
            if (!yes && c.s.compare(c.i, 5, "false") != 0) return false;
            c.i += yes ? 4 : 5;
            out.auto_mask = yes ? 1u : 0u;
            seen |= 16u;
        } else if (k == "style" || k == "local_tone" || k == "structure" || k == "skin_structure") {
            if (!c.parse_number(v) || !std::isfinite(v)) return false;
            const float f = static_cast<float>(v);
            if (k == "style") { out.style = static_cast<uint32_t>(v < 0 ? 99 : v); seen |= 1u; }
            else if (k == "local_tone") { out.local_tone = f; seen |= 2u; }
            else if (k == "structure") { out.structure = f; seen |= 4u; }
            else { out.skin_structure = f; seen |= 8u; }
        } else if (!c.skip_value()) {
            return false;
        }
        if (c.eat('}')) break;
        if (!c.eat(',')) return false;
    }
    auto in02 = [](float x) { return x >= 0.0f && x <= 2.0f; };
    out.from_manifest = seen == 31u && out.style <= 2u && in02(out.local_tone) && in02(out.structure) &&
                        (out.skin_structure == -1.0f || in02(out.skin_structure));
    return out.from_manifest;
}

bool read_file_bytes(const std::wstring& path, std::vector<uint8_t>& out) {
    std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz <= 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    return !!f.read(reinterpret_cast<char*>(out.data()), sz);
}

// Lower-case hex SHA-256 (Windows CNG), empty on failure.
std::string sha256_hex(const std::vector<uint8_t>& data) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    uint8_t digest[32] = {};
    bool ok = BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0 &&
              BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) >= 0;
    for (size_t pos = 0; ok && pos < data.size();) {
        const size_t n = data.size() - pos < (size_t(1) << 30) ? data.size() - pos : (size_t(1) << 30);
        ok = BCryptHashData(hash, const_cast<PUCHAR>(data.data() + pos), static_cast<ULONG>(n), 0) >= 0;
        pos += n;
    }
    ok = ok && BCryptFinishHash(hash, digest, sizeof(digest), 0) >= 0;
    if (hash) BCryptDestroyHash(hash);
    if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    if (!ok) return "";
    static const char* kHex = "0123456789abcdef";
    std::string s;
    for (uint8_t b : digest) { s += kHex[b >> 4]; s += kHex[b & 15]; }
    return s;
}

} // namespace

static bool load_weights_pack_named(const std::wstring& weights_dir, const wchar_t* manifest_name,
                                    const char* fallback_bin_name, NrWeightsPack& out, std::string& err) {
    std::vector<uint8_t> mbytes;
    if (!read_file_bytes(join_path(weights_dir, manifest_name), mbytes)) {
        err = "Failed to read manifest";
        return false;
    }
    std::string text(reinterpret_cast<const char*>(mbytes.data()), mbytes.size());
    JsonCursor c{text, 0};
    if (!c.eat('{')) { err = "Invalid manifest root"; return false; }

    std::string bin_rel = fallback_bin_name;
    uint64_t expected_bytes = 0;
    std::string expected_sha;
    bool has_format = false;
    out.tensors.clear();

    if (!c.eat('}')) {
        while (true) {
            std::string key;
            if (!c.parse_string(key) || !c.eat(':')) { err = "Malformed manifest key"; return false; }
            if (key == "format") {
                std::string fmt;
                has_format = true;
                if (!c.parse_string(fmt)) { err = "Malformed manifest format"; return false; }
                const std::string want = std::string(fallback_bin_name) == "weights.bin" ? "nr-dropin-fp16-v" :
                                         std::string(fallback_bin_name) == "weights_i8.bin" ? "nr-dropin-i8-v1" : "nr-dropin-e4m3-v2";
                if (fmt.compare(0, want.size(), want) != 0) { err = "unsupported pack version '" + fmt + "' (need " + want + ")"; return false; }
            } else if (key == "runtimeParameters" && c.eat('{')) {
                if (!c.eat('}')) {
                    while (true) {
                        std::string rk;
                        if (!c.parse_string(rk) || !c.eat(':')) { err = "Malformed runtimeParameters"; return false; }
                        double v = 0;
                        if (rk == "rgb_divisor" && c.parse_number(v)) out.rgb_divisor = static_cast<float>(v);
                        else if (rk == "blend_scale" && c.parse_number(v)) out.blend_scale = static_cast<float>(v);
                        else if (rk == "controls") {
                            if (!parse_controls(c, out.controls)) { err = "Invalid controls in the manifest"; return false; }
                        }
                        else if (!c.skip_value()) { err = "Skip failed in runtimeParameters"; return false; }
                        if (c.eat('}')) break;
                        if (!c.eat(',')) { err = "Expected comma in runtimeParameters"; return false; }
                    }
                }
            } else if (key == "weights" && c.eat('{')) {
                if (!c.eat('}')) {
                    while (true) {
                        std::string wk;
                        if (!c.parse_string(wk) || !c.eat(':')) { err = "Malformed weights meta"; return false; }
                        double v = 0;
                        if (wk == "file" && c.parse_string(bin_rel)) {}
                        else if (wk == "byteLength" && c.parse_number(v)) expected_bytes = static_cast<uint64_t>(v);
                        else if (wk == "sha256" && c.parse_string(expected_sha)) {
                            for (char& ch : expected_sha) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        }
                        else if (!c.skip_value()) { err = "Skip failed in weights"; return false; }
                        if (c.eat('}')) break;
                        if (!c.eat(',')) { err = "Expected comma in weights"; return false; }
                    }
                }
            } else if (key == "tensors" && c.eat('[')) {
                if (!c.eat(']')) {
                    while (true) {
                        if (!c.eat('{')) { err = "Expected tensor object"; return false; }
                        NrTensorEntry e;
                        if (!c.eat('}')) {
                            while (true) {
                                std::string tk;
                                if (!c.parse_string(tk) || !c.eat(':')) { err = "Malformed tensor field"; return false; }
                                double v = 0;
                                if (tk == "name" && c.parse_string(e.name)) {}
                                else if (tk == "offset" && c.parse_number(v)) e.offset = static_cast<uint64_t>(v);
                                else if (tk == "byteLength" && c.parse_number(v)) e.byte_length = static_cast<uint64_t>(v);
                                else if (tk == "shape" && c.eat('[')) {
                                    if (!c.eat(']')) {
                                        while (true) {
                                            double dim = 0;
                                            if (!c.parse_number(dim)) { err = "Bad shape dim"; return false; }
                                            e.shape.push_back(static_cast<uint32_t>(dim));
                                            if (c.eat(']')) break;
                                            if (!c.eat(',')) { err = "Expected comma in shape"; return false; }
                                        }
                                    }
                                } else if (!c.skip_value()) { err = "Skip failed in tensor"; return false; }
                                if (c.eat('}')) break;
                                if (!c.eat(',')) { err = "Expected comma in tensor"; return false; }
                            }
                        }
                        if (!e.name.empty()) {
                            out.tensors.emplace(e.name, std::move(e));
                        }
                        if (c.eat(']')) break;
                        if (!c.eat(',')) { err = "Expected comma in tensors array"; return false; }
                    }
                }
            } else if (!c.skip_value()) {
                err = "Skip failed in manifest root";
                return false;
            }
            if (c.eat('}')) break;
            if (!c.eat(',')) { err = "Expected comma in manifest root"; return false; }
        }
    }

    if (!has_format) { err = "manifest has no format version"; return false; }
    if (out.tensors.size() < 200) {
        err = "Too few tensors parsed from manifest.json: " + std::to_string(out.tensors.size());
        return false;
    }

    std::wstring bin_w(bin_rel.begin(), bin_rel.end());
    if (!read_file_bytes(join_path(weights_dir, bin_w.c_str()), out.bin)) {
        err = std::string("Failed to read ") + fallback_bin_name;
        return false;
    }
    if (expected_bytes != 0 && out.bin.size() != expected_bytes) {
        err = std::string(fallback_bin_name) + " size mismatch (" + std::to_string(out.bin.size()) + " bytes, manifest says " +
              std::to_string(expected_bytes) + ")";
        return false;
    }
    if (expected_sha.empty()) {
        err = std::string("manifest has no sha256 for ") + fallback_bin_name;
        return false;
    }
    if (sha256_hex(out.bin) != expected_sha) {
        err = std::string(fallback_bin_name) + " is corrupt (SHA-256 does not match the manifest)";
        return false;
    }
    for (const auto& kv : out.tensors) {
        const auto& e = kv.second;
        if (e.offset > out.bin.size() || e.byte_length > out.bin.size() - e.offset) {
            err = "Tensor out of range: " + e.name;
            return false;
        }
    }
    return true;
}

#ifdef NR_BENCH  // tools/bench_sm75: random values in the right shapes, no weight files
#include "bench_shapes.h"
static bool random_pack(NrWeightsPack& out, bool int8) {
    uint32_t s = 1;
    auto rnd = [&s] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    uint64_t total = 0;
    for (const BenchShape& b : kBenchShapes) {
        const std::string n = b.name;
        const bool scale = b.kind == 2 || (n.size() > 4 && n.compare(n.size() - 4, 4, ".inv") == 0);
        if (scale && !int8) continue;
        NrTensorEntry e;
        e.name = n;
        uint64_t elems = 1;
        for (uint32_t d : b.dims) if (d) { e.shape.push_back(d); elems *= d; }
        const int kind = int8 ? b.kind : 0;
        e.offset = total;
        e.byte_length = elems * (kind == 2 ? 4u : kind == 1 ? 1u : 2u);
        total = (e.offset + e.byte_length + 15u) & ~uint64_t(15);
        out.bin.resize(size_t(total));
        uint8_t* p = out.bin.data() + e.offset;
        for (uint64_t i = 0; i < elems; ++i) {
            const uint32_t r = rnd();
            if (kind == 1) p[i] = uint8_t(int8_t(int(r % 255u) - 127));
            else if (kind == 2) reinterpret_cast<float*>(p)[i] = 1e-5f;
            else if (scale) reinterpret_cast<uint16_t*>(p)[i] = 0x3400;                              // 0.25
            else reinterpret_cast<uint16_t*>(p)[i] = uint16_t((r & 0x8000u) | 0x2400u | (r & 0x3ffu));  // +-0.016 .. 0.031
        }
        out.tensors.emplace(n, std::move(e));
    }
    return true;
}
bool nr_load_weights_pack(const std::wstring&, NrWeightsPack& out, std::string&) { return random_pack(out, false); }
bool nr_load_i8_weights_pack(const std::wstring&, NrWeightsPack& out, std::string&) { return random_pack(out, true); }
#else
bool nr_load_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err) {
    return load_weights_pack_named(weights_dir, L"manifest.json", "weights.bin", out, err);
}

bool nr_load_i8_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err) {
    if (!load_weights_pack_named(weights_dir, L"manifest_i8.json", "weights_i8.bin", out, err)) return false;
    auto ends_with = [](const std::string& s, const char* e) {
        const std::string x(e);
        return s.size() > x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
    };
    size_t quantised = 0;
    for (const auto& kv : out.tensors) {
        const NrTensorEntry& t = kv.second;
        if (ends_with(t.name, ".inv") || ends_with(t.name, ".sw")) continue;
        uint64_t elems = 1;
        for (uint32_t d : t.shape) elems *= d;
        const NrTensorEntry *inv = out.find(t.name + ".inv"), *sw = out.find(t.name + ".sw");
        bool ok = t.offset % 16u == 0;
        if (inv || sw) {
            const size_t r = t.shape.size();
            const uint64_t g = r == 3 ? t.shape[0] : 1;
            ok = ok && inv && sw && (r == 2 || r == 3) && t.byte_length == elems && inv->offset % 16u == 0 && sw->offset % 16u == 0 &&
                 inv->byte_length == 2u * g * t.shape[r - 1] && sw->byte_length == 4u * g * t.shape[r - 2];
            ++quantised;
        } else {
            ok = ok && t.byte_length == 2u * elems;
        }
        if (!ok) { err = "tensor " + t.name + " has the wrong size or no scales"; return false; }
    }
    if (quantised == 0) { err = "no INT8 tensors in the pack"; return false; }
    return true;
}
#endif

bool nr_load_e4m3_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err) {
    return load_weights_pack_named(weights_dir, L"manifest_e4m3.json", "weights_e4m3.bin", out, err);
}

uint8_t nr_e4m3_from_float(float x) {
    float a = x < 0.0f ? -x : x;
    if (!(a < 448.0f)) a = 448.0f;
    uint32_t code;
    if (a < 0.015625f) {
        code = static_cast<uint32_t>(std::nearbyint(a * 512.0f));
    } else {
        uint32_t u;
        std::memcpy(&u, &a, 4);
        code = ((u + 0x7FFFFu + ((u >> 20) & 1u)) >> 20) - 960u;
    }
    return static_cast<uint8_t>(code | (x < 0.0f ? 0x80u : 0u));
}

uint16_t nr_half_from_float(float x) {
    const uint16_t sign = std::signbit(x) ? 0x8000u : 0u;
    const float a = std::fabs(x);
    if (!(a < 65520.0f)) return uint16_t(sign | (a != a ? 0x7E00u : 0x7C00u));
    if (a < 6.103515625e-05f) return uint16_t(sign | uint16_t(std::nearbyint(a * 16777216.0f)));   // subnormal, 2^-24 steps
    int e = 0;
    const float m = std::frexp(a, &e);   // a = m * 2^e, 0.5 <= m < 1
    return uint16_t(sign | uint16_t(uint32_t((e + 13) << 10) + uint32_t(std::nearbyint(m * 2048.0f))));
}

// Same for the fused C = 32 block (tools/ptx_gen/block_e4m3.py): lane 3 holds the pixels at -1 and 8 of the tile.
static void toeplitz_lane_block(const uint8_t* w9, uint32_t lane, uint8_t* out8) {
    const int n = int(lane >> 2), t = int(lane & 3);
    auto at = [&](int ky, int x) -> uint8_t {
        const int kx = x - n + 1;
        return (kx >= 0 && kx < 3) ? w9[ky * 3 + kx] : uint8_t(0);
    };
    if (t < 3) {
        for (int x = 0; x < 8; ++x) out8[x] = at(t, x);
    } else {
        const uint8_t v[8] = {at(0, -1), at(0, 8), at(1, -1), at(1, 8), at(2, -1), at(2, 8), 0, 0};
        for (int i = 0; i < 8; ++i) out8[i] = v[i];
    }
}

// Bytes of the m16n8k32 B fragment of one lane: B[n][k] = w[ky][kx] with the K layout of tools/ptx_gen/dwconv_e4m3.py.
static void toeplitz_lane(const uint8_t* w9, uint32_t lane, uint8_t* out8) {
    const int n = int(lane >> 2), t = int(lane & 3);
    auto at = [&](int ky, int px) -> uint8_t {
        const int kx = px - n;
        return (kx >= 0 && kx < 3) ? w9[ky * 3 + kx] : uint8_t(0);
    };
    if (t < 3) {
        for (int px = 0; px < 8; ++px) out8[px] = at(t, px);
    } else {
        const uint8_t v[8] = {at(0, 8), at(0, 9), at(1, 8), at(1, 9), at(2, 8), at(2, 9), 0, 0};
        for (int i = 0; i < 8; ++i) out8[i] = v[i];
    }
}

// Appends the matrices of the C = first .. last blocks in the order the row kernels read them (fragment_order() in
// tools/ptx_gen/row_f16.py): "<name>.frag" = [rows / 8][K / 32][32 lanes][8 values], elem = bytes per value.
static bool append_fragments(NrWeightsPack& pack, uint32_t first, uint32_t last, uint32_t elem, std::string& err) {
    struct Job { std::string name; const char* part; bool natural = false; };
    std::vector<Job> jobs;
    for (const auto& kv : pack.tensors) {
        const std::string& n = kv.first;
        const std::string suffix = ".ffn.expand.weight";
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        const uint32_t C = kv.second.shape.at(1);
        if (C < first || C > last) continue;
        const std::string block = n.substr(0, n.size() - suffix.size());
        for (const char* part : {".ffn.expand.weight", ".ffn.mid", ".ffn.contract.weight", ".attn.value.weight", ".attn.qkv.weight"})
            if (pack.tensors.count(block + part)) jobs.push_back({block, part});
        // FP16 project weights: behind the DWConv in the usual order, behind the C = 64 window attention with natural_k()
        if (elem == 2u && pack.tensors.count(block + ".attn.project.weight")) {
            const bool dw = pack.tensors.count(block + ".attn.dwconv.weight") != 0;
            jobs.push_back({block, ".attn.project.weight", !dw && C == 64u});
        }
    }
    if (elem == 2u)
        for (const char* m : {"down.0", "down.1", "down.2", "down.3", "down.4", "up.1", "up.2", "up.3", "up.4"})
            if ((last > 128u || m < std::string("down.3")) && pack.tensors.count(std::string(m) + ".weight")) jobs.push_back({m, ".weight"});
    for (const Job& j : jobs) {
        const NrTensorEntry e = pack.tensors.at(j.name + j.part);
        const uint32_t K = e.shape.back();
        const uint64_t N = e.byte_length / elem / K;
        if (K % 32u || N % 32u || N * K * elem != e.byte_length) {
            err = e.name + " has the wrong shape";
            return false;
        }
        NrTensorEntry t;
        t.name = e.name;
        const size_t dot = t.name.rfind(".weight");
        if (dot != std::string::npos) t.name.resize(dot);
        t.name += j.natural ? ".natfrag" : ".frag";
        t.shape = {uint32_t(N / 8u), K / 32u, 32u, 8u};
        t.offset = pack.bin.size();
        t.byte_length = e.byte_length;
        pack.bin.resize(size_t(t.offset + t.byte_length));
        const uint8_t* src = pack.bin.data() + e.offset;
        uint8_t* dst = pack.bin.data() + t.offset;
        for (uint32_t tile = 0; tile < N / 8u; ++tile)
            for (uint32_t k = 0; k < K / 32u; ++k)
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    const uint32_t g = lane >> 2, row = 32u * (tile / 4u) + 8u * (g >> 1) + (g & 1u) + 2u * (tile % 4u);
                    const uint8_t* line = src + (size_t(row) * K + 32u * k) * elem;
                    if (j.natural) {   // position 8t + 2q + b <- 8q + 2t + b
                        for (uint32_t q = 0; q < 4u; ++q) std::memcpy(dst + 2u * q * elem, line + (8u * q + 2u * (lane & 3u)) * elem, 2u * elem);
                    } else {
                        std::memcpy(dst, line + 8u * (lane & 3u) * elem, 8u * elem);
                    }
                    dst += 8u * elem;
                }
        pack.tensors.emplace(t.name, t);
    }
    return true;
}

static float float_from_half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float a = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(float(1024 + m), e - 25) : std::ldexp(float(m), -24);
    return h & 0x8000 ? -a : a;
}

bool nr_prepare_fp16_pack(NrWeightsPack& pack, std::string& err, bool int8, bool all_frags) {
    if (!int8 && !append_fragments(pack, 64u, all_frags ? 1024u : 128u, 2u, err)) return false;
    // Fused C = 32 blocks (tools/ptx_gen/block_f16.py): Toeplitz fragments of the DWConv and the contract weights in the
    // order the kernel reads them. Everything is appended; the original tensors stay as they are.
    // DWConv of the row kernels (row_f16.py) and of the k8 C = 32 blocks (v2_lr.py): the 9 taps of 8 neighbouring channels next to each other.
    std::vector<NrTensorEntry> convs, row_convs;
    for (const auto& kv : pack.tensors) {
        const std::string& n = kv.first;
        const std::string suffix = ".attn.dwconv.weight";
        if (n.size() <= suffix.size() || n.compare(n.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
        const uint32_t C = kv.second.shape.at(0);
        if (C == 32u) convs.push_back(kv.second);
        if (C == 32u || (!int8 && (C == 64u || C == 128u))) row_convs.push_back(kv.second);
    }
    auto append = [&](const std::string& name, std::vector<uint32_t> shape, const std::vector<uint16_t>& data) {
        NrTensorEntry t;
        t.name = name;
        t.shape = std::move(shape);
        t.offset = pack.bin.size();
        t.byte_length = data.size() * 2u;
        pack.bin.resize(size_t(t.offset + t.byte_length));
        std::memcpy(pack.bin.data() + t.offset, data.data(), size_t(t.byte_length));
        pack.tensors.emplace(t.name, t);
    };
    for (const NrTensorEntry& e : convs) {
        const std::string block = e.name.substr(0, e.name.size() - 19);
        const auto w2 = pack.tensors.find(block + ".ffn.contract.weight");
        if (e.byte_length != 32u * 9u * 2u || w2 == pack.tensors.end() || w2->second.byte_length != 32u * 128u * 2u) {
            err = block + ": the C = 32 weights have the wrong shape";
            return false;
        }
        std::vector<uint16_t> w(32u * 9u), c(32u * 128u), toep(32u * 32u * 8u, 0u), frag(32u * 128u);
        std::memcpy(w.data(), pack.bin.data() + e.offset, w.size() * 2u);
        std::memcpy(c.data(), pack.bin.data() + w2->second.offset, c.size() * 2u);
        for (uint32_t ch = 0; ch < 32u; ++ch) {
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const int n = int(lane >> 2), t = int(lane & 3);
                auto at = [&](int ky, int x) -> uint16_t {
                    const int kx = x - n + 1;
                    return (kx >= 0 && kx < 3) ? w[ch * 9u + size_t(ky * 3 + kx)] : uint16_t(0);
                };
                uint16_t* o = &toep[(ch * 32u + lane) * 8u];
                for (int q = 0; q < 3; ++q) {
                    o[2 * q] = at(q, 2 * t);
                    o[2 * q + 1] = at(q, 2 * t + 1);
                }
                if (t < 3) {
                    o[6] = at(t, -1);
                    o[7] = at(t, 8);
                }
            }
            for (uint32_t h = 0; h < 128u; ++h) frag[(h / 32u) * 1024u + ch * 32u + h % 32u] = c[ch * 128u + h];
        }
        append(block + ".attn.dwconv.toep", {32u, 32u, 8u}, toep);
        append(block + ".ffn.contract.frag", {4u, 32u, 32u}, frag);
    }
    for (const NrTensorEntry& e : row_convs) {
        const uint32_t C = e.shape.at(0);
        if (e.byte_length != C * 9u * 2u) {
            err = e.name + " has the wrong shape";
            return false;
        }
        std::vector<uint16_t> w(size_t(C) * 9u), taps(size_t(C) * 9u);
        std::memcpy(w.data(), pack.bin.data() + e.offset, w.size() * 2u);
        for (uint32_t c = 0; c < C; ++c)
            for (uint32_t k = 0; k < 9u; ++k) taps[(c / 8u) * 72u + k * 8u + c % 8u] = w[c * 9u + k];
        append(e.name.substr(0, e.name.size() - 6) + "taps", {C / 8u, 9u, 8u}, taps);
    }
    // Two linear layers in a row are one layer: the first block reads expand @ lift, the last one head @ project.
    auto product = [&](const char* left, const char* right, uint32_t N, uint32_t L, uint32_t K, std::vector<float>& out) {
        const auto a = pack.tensors.find(left), b = pack.tensors.find(right);
        if (a == pack.tensors.end() || b == pack.tensors.end() || a->second.byte_length != uint64_t(N) * L * 2u ||
            b->second.byte_length != uint64_t(L) * K * 2u) {
            err = std::string(left) + " or " + right + " is missing or has the wrong shape";
            return false;
        }
        std::vector<uint16_t> x(size_t(N) * L), y(size_t(L) * K);
        std::memcpy(x.data(), pack.bin.data() + a->second.offset, x.size() * 2u);
        std::memcpy(y.data(), pack.bin.data() + b->second.offset, y.size() * 2u);
        out.assign(size_t(N) * K, 0.0f);
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t k = 0; k < K; ++k) {
                double sum = 0.0;
                for (uint32_t l = 0; l < L; ++l) sum += double(float_from_half(x[n * L + l])) * float_from_half(y[l * K + k]);
                out[n * K + k] = float(sum);
            }
        return true;
    };
    if (!convs.empty()) {
        std::vector<float> lifted, headed;
        if (!product("first.ffn.expand.weight", "lift.weight", 128u, 32u, 16u, lifted) ||
            !product("head.weight", "last.attn.project.weight", 4u, 32u, 32u, headed)) return false;
        std::vector<uint16_t> wl(128u * 16u), wh(32u * 8u, 0u), rows(128u * 16u), hr(32u * 8u, 0u);
        for (uint32_t i = 0; i < 4u * 32u; ++i) hr[i] = nr_half_from_float(headed[i]);   // plain [4][32], padded to 8 rows (v2_lr.py)
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = nr_half_from_float(lifted[i]);
        append("first.ffn.expand.folded", {128u, 16u}, rows);   // same values, row by row (v2_lr.py)
        for (uint32_t tile = 0; tile < 16u; ++tile)
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t g = lane >> 2, row = 32u * (tile / 4u) + 8u * (g >> 1) + (g & 1u) + 2u * (tile % 4u);
                for (uint32_t j = 0; j < 4u; ++j) wl[(tile * 32u + lane) * 4u + j] = nr_half_from_float(lifted[row * 16u + 4u * (lane & 3u) + j]);
            }
        for (uint32_t lane = 0; lane < 16u; ++lane)   // only 4 of the 8 output rows exist
            for (uint32_t i = 0; i < 8u; ++i)
                wh[lane * 8u + i] = nr_half_from_float(headed[(lane >> 2) * 32u + 8u * (i >> 1) + 2u * (lane & 3u) + (i & 1u)]);
        append("first.ffn.expand.lifted", {16u, 32u, 4u}, wl);
        append("last.attn.project.headed", {32u, 8u}, wh);
        append("last.attn.project.headrow", {8u, 32u}, hr);
    }
    if (!convs.empty()) append("unit_gain", {32u}, std::vector<uint16_t>(32u, uint16_t(0x3C00)));
    return true;
}

bool nr_prepare_e4m3_pack(NrWeightsPack& pack, std::string& err) {
    auto ends_with = [](const std::string& s, const char* suffix) {
        const std::string x(suffix);
        return s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
    };
    std::vector<NrTensorEntry> convs;
    for (const auto& kv : pack.tensors) {
        const NrTensorEntry& e = kv.second;
        uint64_t elems = 1;
        for (uint32_t d : e.shape) elems *= d;
        const bool matmul = ends_with(e.name, ".weight") || ends_with(e.name, ".ffn.mid") || ends_with(e.name, ".ffn.expand_grouped");
        if (e.byte_length != elems * (matmul ? 1u : 2u)) {
            err = "tensor " + e.name + " has the wrong precision for ptx_v1; re-run convert_pt_to_e4m3.py";
            return false;
        }
        if (ends_with(e.name, ".dwconv.weight")) convs.push_back(e);
    }
    if (!append_fragments(pack, 128u, 256u, 1u, err)) return false;
    if (convs.empty()) {
        // Attention-only checkpoint: the head runs as a plain GEMM, which needs 8 output rows (4 are zero).
        const auto it = pack.tensors.find("head.weight");
        if (it == pack.tensors.end() || it->second.byte_length != 128u) {
            err = "head.weight missing or has the wrong shape";
            return false;
        }
        NrTensorEntry t;
        t.name = "head.weight8";
        t.shape = {8u, 32u};
        t.offset = pack.bin.size();
        t.byte_length = 256u;
        pack.bin.resize(size_t(t.offset + t.byte_length));
        std::memcpy(pack.bin.data() + t.offset, pack.bin.data() + it->second.offset, 128u);
        pack.tensors.emplace(t.name, t);
    }
    for (const NrTensorEntry& e : convs) {
        const uint32_t C = e.shape.at(0);
        NrTensorEntry t;
        t.name = e.name.substr(0, e.name.size() - 6) + "toep";
        t.shape = {C, 32u, 8u};
        t.offset = pack.bin.size();
        t.byte_length = uint64_t(C) * 256u;
        pack.bin.resize(size_t(t.offset + t.byte_length));
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t lane = 0; lane < 32; ++lane) {
                (C == 32u ? toeplitz_lane_block : toeplitz_lane)(pack.bin.data() + e.offset + c * 9u, lane,
                                                                 pack.bin.data() + t.offset + c * 256u + lane * 8u);
            }
        }
        pack.tensors.emplace(t.name, t);
    }
    NrTensorEntry unit;  // 32 x FP16 1.0 for stages without an input gain
    unit.name = "unit_gain";
    unit.shape = {32u};
    unit.offset = (pack.bin.size() + 1u) & ~size_t(1);
    unit.byte_length = 64;
    pack.bin.resize(size_t(unit.offset + 64u));
    for (int i = 0; i < 32; ++i) {
        const uint16_t one = 0x3C00;
        std::memcpy(pack.bin.data() + unit.offset + i * 2, &one, 2);
    }
    pack.tensors.emplace(unit.name, unit);
    return true;
}
