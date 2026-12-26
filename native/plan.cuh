// The engine's plan file (the merge with nr-dropin, DECISIONS D28 step 6): what a tuner found by measurement on one card.
// A small text file, read once when an engine is created:
//   where    compact_nr.plan beside this DLL;  NR_PLAN=<file>: that file;  NR_PLAN=0: none
//            a text handed over at creation (nr_create_ex, nr.h): that text and no file, whatever NR_PLAN says
//   lines    # comment
//            card = NVIDIA GeForce RTX 2080 Ti     the card the plan was found on: on another card the file is not used
//            build = 2026-12-25c                   the engine's plan build it was found with (plan_build below, nr_plan_build()):
//                                                  an engine of another one does not use the file. No such line: used, as before
//            sms = 68                              the card's SM count and
//            driver = 621.47                       the display driver it was found with: with another one the file is not used
//                                                  (a driver that cannot be asked for its version does not refuse the file)
//            [1920x1080]                           the lines below it hold for that output size only; [*]: for every size again
//            NR_FLOW=5                             a tuning switch, taken where the environment does not set it
//            ptx.wide_qkv_f16.540x3072x1024=bm96_bn128     a kernel variant per family and shape, for ptx.cuh (choice())
//            anything else of the form key = value (date, ...) is a note of the tool that wrote the file
// Only the switches of `allowed` below are taken, with values in their range: they choose between kernels, launch shapes
// and launch orders that give the same output bit for bit (NATIVE N13, N15), so a plan cannot change the picture. A switch
// with a quality cost (NR_PADDING, NR_EDGE bit 8, the term counts, ...) is never read from a plan, and neither is one that
// gives another rounding of the same path (NR_V2_ONEPASS, NR_MID16 without bit 8).
// One exception, by decision: NR_INT8 (D58).
// No file, or NR_PLAN=0: every switch comes from the environment as before, bit for bit, and the log's line is the same.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "log.cuh"
#include "builtin_plan.cuh"
#ifdef _WIN32
// By hand, as in log.cuh. version.dll is loaded only when a plan names a driver.
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryA(const char* name);
extern "C" __declspec(dllimport) void* __stdcall GetModuleHandleW(const wchar_t* name);
extern "C" __declspec(dllimport) long long (__stdcall* __stdcall GetProcAddress(void* module, const char* name))();
#endif

namespace nrplan {

// The display driver's version as nvidia-smi writes it ("621.47"), from the version resource of the driver's own nvcuda.dll (32.0.16.2147:
// the last five digits); empty when it cannot be read.
inline std::string driver_version() {
#ifdef _WIN32
    wchar_t path[1024];
    void* cuda = GetModuleHandleW(L"nvcuda.dll");
    void* version = cuda ? LoadLibraryA("version.dll") : nullptr;
    if (!version) return std::string();
    const unsigned long n = GetModuleFileNameW(cuda, path, 1024);
    if (n == 0 || n >= 1024) return std::string();
    const auto size_of = reinterpret_cast<unsigned long(__stdcall*)(const wchar_t*, unsigned long*)>(GetProcAddress(version, "GetFileVersionInfoSizeW"));
    const auto read = reinterpret_cast<int(__stdcall*)(const wchar_t*, unsigned long, unsigned long, void*)>(GetProcAddress(version, "GetFileVersionInfoW"));
    const auto query = reinterpret_cast<int(__stdcall*)(const void*, const wchar_t*, void**, unsigned*)>(GetProcAddress(version, "VerQueryValueW"));
    if (!size_of || !read || !query) return std::string();
    unsigned long unused = 0;
    const unsigned long bytes = size_of(path, &unused);
    std::vector<char> data(bytes);
    void* fixed = nullptr;
    unsigned length = 0;
    if (!bytes || !read(path, 0, bytes, data.data()) || !query(data.data(), L"\\", &fixed, &length) || length < 16) return std::string();
    const unsigned low = static_cast<const unsigned*>(fixed)[3];   // VS_FIXEDFILEINFO.dwFileVersionLS
    const unsigned digits = (low >> 16) % 10 * 10000 + (low & 0xffff);
    char text[16];
    std::snprintf(text, sizeof text, "%u.%02u", digits / 100, digits % 100);
    return digits >= 10000 ? text : "";
#else
    return std::string();
#endif
}

// What the lines of a plan mean in this engine. Whoever changes the meaning, the default or the range of a switch of
// `allowed`, or the names of the kernel variants the build embeds (ptx.cuh), changes this text: a plan found with another
// build of the engine would otherwise be applied to switches that no longer mean what was measured. The tuners write it
// into the plan (`build = ...`, read from the DLL through nr_plan_build()).
constexpr const char* plan_build = "2026-12-27.3";

// kind 0: one integer in [low, high]. 1: one to three integers in [low, high] separated by ':' (NR_FLOW_DUO). 2: `low` or `high`,
// nothing between. 4: exactly six integers in [low, high] separated by ',' (NR_FLOW_DOWN, NR_FLOW_UP: the engine takes six or none).
// The separators are the ones the engine reads: a list written the other way used to be accepted here and then not applied.
// 5: one to four integers in [low, high] separated by ':' (NR_G16_CUT, _TEAM, _ROUNDS: expand, contract, QKV, project).
// 3: launch shapes "<mode>.<order>.<rows>:<place>.<band>" separated by ';' (NR_V2_SHAPE), place -1 to 2, band 0 to `high`.
struct Allowed { const char* name; int low, high, kind; };
inline const Allowed* allowed(const std::string& name) {
    static const Allowed table[] = {
        // V1 (FP8 path), round 4: all bit-identical to each other (NATIVE N15)
        {"NR_FLOW", 0, 16, 0}, {"NR_FLOW_DUO", 0, 400, 1}, {"NR_FLOW_DOWN", 1, 16, 4}, {"NR_FLOW_UP", 1, 16, 4},
        {"NR_FLOW_END", 5, 90, 0},   // r5/v1: V1, end of the first band of a run of kernels, percent (NATIVE N15)
        {"NR_LEVEL", 0, 63, 0}, {"NR_DWB", 0, 3, 0}, {"NR_GLOBAL_TEAMS", 0, 3, 0}, {"NR_GLOBAL_JOBS", 0, 1, 0},
        {"NR_DUO", 0, 1, 0}, {"NR_EDGE", 0, 7, 0}, {"NR_ONEPASS_BAND", 16, 512, 0},
        // V2 (FP16 path), round v2 (NATIVE N13). Not here, because they are other roundings of the FP16 path and not the
        // default's picture (measured 2026-12-24: the first six frames differ): NR_V2_ONEPASS=0, and NR_MID16 without bit 8
        // (7, 23). NR_MID16: 31 (the default) or 15 (the decoder merge as a kernel of its own), which give the same picture.
        {"NR_G16_ORDER", 0, 1, 0}, {"NR_G16_JOBS", 0, 1, 0}, {"NR_MID16", 15, 31, 2},
        {"NR_V2_BAND", 0, 512, 0}, {"NR_V2_PLACE", -1, 2, 0}, {"NR_V2_SHAPE", 0, 512, 3},
        // Merge, track t8 (NATIVE N17): the bands of the FP16 graph and the feature and compose forms, bit-identical to each other.
        {"NR_V2_FLOW", 0, 16, 0}, {"NR_V2_EDGE", 0, 3, 0}, {"NR_V2_WIDE", 0, 3, 0},   // r5/h32
        // Round 5 (NATIVE N21). NR_V2_TWO is a mask of 2 and 4, without a value of its own for the odd numbers.
        {"NR_V2_TWO", 0, 6, 0}, {"NR_V2_FIXED", 0, 1, 0},
        // With a .narrow file only: the narrow kernels among themselves, never narrow against 32 channels.
        {"NR_V2_NARROW", 0, 3, 0}, {"NR_NARROW_PAIR", 0, 1, 0},
        // Merge swarm 2, track f16 (NATIVE N18): launch geometry of the global stage, window blocks in CTAs of row tiles; every
        // value gives the default's bytes (one the layer does not cut by, or an attention shape off the menu: the default launch).
        {"NR_G16_CUT", 0, 32, 5}, {"NR_G16_TEAM", 1, 16, 5}, {"NR_G16_ROUNDS", 1, 64, 5}, {"NR_G16_ATT", 1, 4, 1},
        {"NR_V2_ROWS", 0, 12, 0}, {"NR_V2_ROWS_CTAS", 0, 64, 1},
        // INT8 (int8_host.cuh): integer sums give the same bytes in every shape.
        {"NR_I8_SHAPE", 0, 6, 5}, {"NR_I8_MID", 0, 2, 5},
        // The one switch here whose values do NOT give the same picture (DECISIONS D58): which stages run on INT8 instead of FP16. Only
        // those of Engine::i8_default, which passed the quality gate, are taken from a plan. For one value of it, all the others in this list still give the same bytes.
        {"NR_INT8", 0, 111, 0},
    };
    for (const Allowed& a : table) if (name == a.name) return &a;
    return nullptr;
}

inline bool in_range(const Allowed& a, const std::string& value) {
    const char* at = value.c_str();
    int count = 0;
    if (a.kind == 3) {
        while (at && *at) {
            int mode = 0, order = 0, rows = 0, place = 0, band = 0, used = 0;
            if (std::sscanf(at, "%d.%d.%d:%d.%d%n", &mode, &order, &rows, &place, &band, &used) != 5) return false;
            if (mode < 0 || mode > 3 || order < 0 || rows < 1 || place < -1 || place > 2 || band < 0 || band > a.high) return false;
            at += used;
            if (*at && *at != ';') return false;
            if (*at) ++at;
            ++count;
        }
        return count > 0;
    }
    while (*at) {
        char* end = nullptr;
        const long v = std::strtol(at, &end, 10);
        if (end == at || v < a.low || v > a.high) return false;
        if (a.kind == 2 && v != a.low && v != a.high) return false;
        ++count;
        at = end;
        if (*at == 0) break;
        const char separator = a.kind == 1 || a.kind == 5 ? ':' : a.kind == 4 ? ',' : 0;
        if (!separator || *at != separator) return false;
        ++at;
    }
    return a.kind == 1 ? count >= 1 && count <= 3 : a.kind == 5 ? count >= 1 && count <= 4 : a.kind == 4 ? count == 6 : count == 1;
}

inline std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

class Plan {
public:
    // Reads `given` when there is one (a plan in memory; an empty text is a plan that sets nothing), else the file, if there is one.
    // `card`, `sms`, `capability`: the device's name, SM count and compute capability (75: 7.5); width, height: the engine's output size.
    // Neither a text nor a file, and no NR_PLAN=0: the built-in lines of the card's family (builtin_plan.cuh), if it has any.
    void load(const char* card, int sms, unsigned width, unsigned height, const char* given = nullptr, int capability = 0) {
        entries_.clear(); choices_.clear(); refused_.clear(); file_.clear(); skipped_.clear();
        if (given) {
            file_ = "(in memory)";
            parse(given, card, sms, width, height);
            return;
        }
        FILE* f = nullptr;
#ifdef _WIN32
        std::wstring path = nrlog::beside_dll() + L"compact_nr.plan";
        if (const wchar_t* named = _wgetenv(L"NR_PLAN")) {
            if (std::wcscmp(named, L"0") == 0) return;
            if (*named) path = named;
        }
        f = _wfopen(path.c_str(), L"rb");
        const size_t slash = path.find_last_of(L"\\/");
        for (wchar_t c : slash == std::wstring::npos ? path : path.substr(slash + 1)) file_ += c < 128 ? static_cast<char>(c) : '?';
#else
        const char* named = std::getenv("NR_PLAN");
        if (named && std::strcmp(named, "0") == 0) return;
        file_ = named && *named ? named : "compact_nr.plan";
        f = std::fopen(file_.c_str(), "rb");
#endif
        if (!f) {
            file_.clear();
            const int assumed = capability ? assumed_sms() : 0;
            if (assumed) sms = assumed;
            const std::string lines = builtin_plan(assumed ? 75 : capability, sms, width, height);
            if (lines.empty()) return;
            file_ = "(built in for " + std::to_string(sms) + " SMs of 7.5, not measured on this family)";
            parse(lines, card, sms, width, height);
            return;
        }
        std::string text;
        char buffer[4096];
        for (size_t n; text.size() < (size_t(1) << 20) && (n = std::fread(buffer, 1, sizeof buffer, f)) > 0;) text.append(buffer, n);
        std::fclose(f);
        parse(text, card, sms, width, height);
    }

    void parse(const std::string& text, const char* card, int sms, unsigned width, unsigned height) {
        char own[32];
        std::snprintf(own, sizeof own, "%ux%u", width, height);
        bool section = true;
        std::vector<std::pair<std::string, std::string>> taken;
        int lines = 0;
        auto skip = [&](const std::string& why) { skipped_ = why; taken.clear(); choices_.clear(); refused_.clear(); };
        for (size_t at = 0; at < text.size() && ++lines <= 4096;) {
            const size_t end = std::min(text.find('\n', at), text.size());
            const std::string line = trimmed(text.substr(at, end - at));
            at = end + 1;
            if (line.empty() || line[0] == '#') continue;
            if (line.front() == '[' && line.back() == ']') {
                const std::string size = trimmed(line.substr(1, line.size() - 2));
                section = size == "*" || size == own;
                continue;
            }
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            const std::string key = trimmed(line.substr(0, eq)), value = trimmed(line.substr(eq + 1));
            if (key == "card") {
                if (value != (card ? card : "")) { skip("made for another card (" + value + ")"); break; }
                continue;
            }
            if (key == "build") {
                if (value != plan_build) { skip("made for another build of the engine (" + value + "; this one is " + plan_build + ")"); break; }
                continue;
            }
            if (key == "sms") {
                if (std::atoi(value.c_str()) != sms) { skip("made for a card with another SM count (" + value + "; this one has " + std::to_string(sms) + ")"); break; }
                continue;
            }
            if (key == "driver") {
                const std::string here = driver_version();
                if (!here.empty() && !value.empty() && value[0] >= '0' && value[0] <= '9' && value != here) { skip("found with another driver (" + value + "; this one is " + here + ")"); break; }
                continue;
            }
            if (!section) continue;
            if (key.compare(0, 4, "ptx.") == 0) { choices_.emplace_back(key.substr(4), value); continue; }
            if (key.compare(0, 3, "NR_") != 0) continue;   // a note
            const Allowed* a = allowed(key);
            if (!a) { refuse(key + " (not a tuning switch)"); continue; }
            if (!in_range(*a, value)) { refuse(key + "=" + value + " (out of range)"); continue; }
            bool again = false;
            for (auto& t : taken) if (t.first == key) { t.second = value; again = true; }   // a later line wins (a size's section after [*])
            if (!again) taken.emplace_back(key, value);
        }
        for (auto& t : taken) entries_.push_back({t.first, t.second, false});
    }

    // A switch: the environment's value, else the plan's, else nullptr. Use it only for the switches of `allowed`.
    const char* env(const char* name) {
        if (const char* v = std::getenv(name)) {
            for (Entry& e : entries_) if (e.name == name) e.overridden = true;
            return v;
        }
        for (Entry& e : entries_) if (e.name == name) return e.value.c_str();
        return nullptr;
    }

    // The variant a plan names for a kernel family at a shape ("wide_qkv_f16", "540x3072x1024"), or nullptr: the default.
    const char* choice(const std::string& family, const std::string& shape) const {
        for (const auto& c : choices_) if (c.first == family + "." + shape) return c.second.c_str();
        return nullptr;
    }

    bool loaded() const { return !file_.empty(); }

    // For the log's "switches:" line: empty without a plan file, so that the line is the one of before.
    std::string summary() const {
        if (file_.empty()) return std::string();
        std::string text = "; plan " + file_ + ": ";
        if (!skipped_.empty()) return text + "not used, " + skipped_;
        std::string from, over;
        for (const Entry& e : entries_) (e.overridden ? over : from) += (e.overridden ? (over.empty() ? "" : " ") : (from.empty() ? "" : " ")) + e.name + "=" + e.value;
        text += from.empty() ? "no switch taken" : from;
        if (!choices_.empty()) text += "; " + std::to_string(choices_.size()) + " kernel choices";
        if (!over.empty()) text += "; not taken, set in the environment: " + over;
        if (!refused_.empty()) text += "; refused: " + refused_;
        return text;
    }

private:
    struct Entry { std::string name, value; bool overridden; };
    void refuse(const std::string& what) { refused_ += (refused_.empty() ? "" : ", ") + what; }
    std::vector<Entry> entries_;
    std::vector<std::pair<std::string, std::string>> choices_;
    std::string file_, skipped_, refused_;
};

}   // namespace nrplan
