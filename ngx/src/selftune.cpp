#include "selftune.h"
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

struct Card { uint32_t size, sms, compute, reserved; uint64_t free_bytes, total_bytes; char name[128], driver[32], build[32], path[96]; };  // NrTuneCard
struct FrameTime { uint64_t serial; uint32_t mode; float ms; double enqueued; };   // NrTuneTime
enum { PLAIN = 0, RUN_FRAME = 1, CHECK_FRAME = 2, ADOPT_FRAME = 3 };               // NR_TUNE_*

const double UNSTEADY = 1.5;     // an interval this many times the usual one is a hitch: no candidate frame behind it
const int SPACING = 8;           // one candidate frame in so many, at most
const int CHECKS = 4;

double now_ms() {
    static const double tick = [] { LARGE_INTEGER f; QueryPerformanceFrequency(&f); return 1000.0 / double(f.QuadPart); }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return tick * double(t.QuadPart);
}

std::wstring variable(const wchar_t* name) {
    wchar_t buffer[1024];
    const DWORD n = GetEnvironmentVariableW(name, buffer, 1024);
    return n > 0 && n < 1024 ? std::wstring(buffer, n) : std::wstring();
}
std::string narrow(const std::wstring& w) {
    std::string s;
    for (wchar_t c : w) s += c < 128 ? char(c) : '?';
    return s;
}
bool there(const std::wstring& path) { return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES; }

std::string trimmed(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}
std::vector<std::string> split(const std::string& s, char at) {
    std::vector<std::string> parts;
    for (size_t from = 0; from <= s.size();) {
        const size_t end = std::min(s.find(at, from), s.size());
        const std::string part = trimmed(s.substr(from, end - from));
        if (!part.empty()) parts.push_back(part);
        from = end + 1;
    }
    return parts;
}
// A plan here: "NR_A=1 NR_B=2", in the order of the names. `over` wins over `under`.
std::string merged(const std::string& under, const std::string& over) {
    std::vector<std::string> all = split(under, ' ');
    for (const std::string& s : split(over, ' ')) {
        const std::string name = s.substr(0, s.find('=') + 1);
        all.erase(std::remove_if(all.begin(), all.end(), [&](const std::string& x) { return x.compare(0, name.size(), name) == 0; }), all.end());
        all.push_back(s);
    }
    std::sort(all.begin(), all.end());
    std::string text;
    for (const std::string& s : all) text += (text.empty() ? "" : " ") + s;
    return text;
}
std::string as_lines(const std::string& plan) {
    std::string text;
    for (const std::string& s : split(plan, ' ')) text += s + "\n";
    return text;
}
uint32_t checksum(const std::string& s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) h = (h ^ c) * 16777619u;
    return h;
}

bool read_text(const std::wstring& path, std::string& text) {
    text.clear();
    const HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return false;
    char buffer[4096];
    DWORD n = 0;
    while (text.size() < 65536 && ReadFile(f, buffer, sizeof buffer, &n, nullptr) && n) text.append(buffer, n);
    CloseHandle(f);
    return true;
}
bool write_text(const std::wstring& path, const std::string& text, bool append) {
    const HANDLE f = CreateFileW(path.c_str(), append ? FILE_APPEND_DATA : GENERIC_WRITE, FILE_SHARE_READ, nullptr, append ? OPEN_ALWAYS : CREATE_ALWAYS, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return false;
    DWORD n = 0;
    const bool ok = WriteFile(f, text.data(), DWORD(text.size()), &n, nullptr) && n == text.size();
    CloseHandle(f);
    return ok;
}

std::wstring store_folder() {
    const std::wstring named = variable(L"NR_SELFTUNE_STORE");
    if (!named.empty()) return named;
    const std::wstring local = variable(L"LOCALAPPDATA");
    return local.empty() ? std::wstring() : local + L"\\compact-nr";
}

IDXGIAdapter3* adapter_of(ID3D12Device* device, std::string* name) {
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    typedef HRESULT(WINAPI* MakeFactory)(UINT, REFIID, void**);
    static const MakeFactory make = [] {
        const HMODULE m = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return m ? (MakeFactory)GetProcAddress(m, "CreateDXGIFactory2") : nullptr;
    }();
    IDXGIAdapter3* adapter = nullptr;
    if (!make || FAILED(make(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter)))) return nullptr;
    DXGI_ADAPTER_DESC d{};
    if (name && SUCCEEDED(adapter->GetDesc(&d))) *name = narrow(d.Description);
    return adapter;
}

// One file per card and size: "<folder>\1920x1080-<hash of the card's name>", with .plan and .log behind it.
std::wstring store_file(const std::wstring& folder, const std::string& card, uint32_t width, uint32_t height) {
    wchar_t name[64];
    swprintf_s(name, L"\\%ux%u-%08x", width, height, checksum(card));
    return folder + name;
}

// The DLL the engine is in, by its size and time: another build of it is another engine, whatever its plan build says.
std::string dll_mark(const EngineApi* api) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!api || !GetFileAttributesExW(api->path.c_str(), GetFileExInfoStandard, &d)) return "unknown";
    char text[48];
    snprintf(text, sizeof text, "%08lx-%08lx%08lx", d.nFileSizeLow, d.ftLastWriteTime.dwHighDateTime, d.ftLastWriteTime.dwLowDateTime);
    return text;
}

// The file: the plan's lines, then "checksum = <of everything above>". Anything else is no file.
bool checked_text(const std::wstring& path, std::string& text) {
    if (!read_text(path, text)) return false;
    const size_t at = text.rfind("checksum = ");
    if (at == std::string::npos || strtoul(text.c_str() + at + 11, nullptr, 16) != checksum(text.substr(0, at)) || text.find('\0') != std::string::npos) return false;
    text.resize(at);
    return true;
}
std::string line_of(const std::string& text, const char* key) {
    for (const std::string& l : split(text, '\n')) if (l.compare(0, strlen(key), key) == 0 && l.compare(strlen(key), 3, " = ") == 0) return l.substr(strlen(key) + 3);
    return std::string();
}
std::string switches_of(const std::string& text) {
    std::string plan;
    for (const std::string& l : split(text, '\n')) if (l.compare(0, 3, "NR_") == 0 && l.find(' ') == std::string::npos) plan += (plan.empty() ? "" : " ") + l;
    return plan;
}

// Mean without the tenth at each end, and its standard error.
void centre(std::vector<double> v, double* mean, double* error) {
    std::sort(v.begin(), v.end());
    const size_t cut = v.size() / 10;
    double sum = 0, squares = 0;
    const size_t n = v.size() - 2 * cut;
    for (size_t i = cut; i < v.size() - cut; ++i) sum += v[i];
    *mean = n ? sum / double(n) : 0;
    // Winsorized: the ends count as the last value kept (Tukey and McLaughlin's error of a trimmed mean).
    double centre = 0;
    for (size_t i = 0; i < v.size(); ++i) centre += v[std::min(std::max(i, cut), v.size() - cut - 1)];
    centre /= double(v.size());
    for (size_t i = 0; i < v.size(); ++i) { const double d = v[std::min(std::max(i, cut), v.size() - cut - 1)] - centre; squares += d * d; }
    *error = v.size() > 1 ? std::sqrt(squares / double(v.size() - 1)) / (0.8 * std::sqrt(double(v.size()))) : 1e9;
}
double middle(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

// Only choices that keep the engine's small memory layout (native/engine.cu, lean_path): another takes twice the memory and more.
const char* const fp8_candidates[] = {
    "NR_FLOW=5", "NR_FLOW=4", "NR_FLOW=8", "NR_FLOW=0", "NR_FLOW_DUO=2:100:0", "NR_FLOW_DUO=1:100:0", "NR_ONEPASS_BAND=56", "NR_ONEPASS_BAND=96", "NR_GLOBAL_TEAMS=0", "NR_GLOBAL_JOBS=0", "NR_EDGE=3"};
const char* const fp16_candidates[] = {
    "NR_V2_FLOW=4", "NR_V2_FLOW=8", "NR_V2_FLOW=0", "NR_G16_CUT=0:2:0:2", "NR_G16_ORDER=0", "NR_G16_JOBS=0", "NR_V2_BAND=48", "NR_V2_BAND=64",
    "NR_V2_BAND=96", "NR_V2_PLACE=0", "NR_V2_PLACE=1", "NR_V2_PLACE=2", "NR_G16_ATT=1:1"};

}  // namespace

bool SelfTune::wanted() {
    static const bool on = variable(L"NR_SELFTUNE") == L"1";
    if (!on) return false;
    const EngineApi* api = engine_api();
    if (!api || !api->tune_make) {
        nrlog("self-tuning: this engine has no nr_d3d12_tune_* entries: off");
        return false;
    }
    std::wstring folder = api->path.substr(0, api->path.find_last_of(L"\\/") + 1);
    if (GetEnvironmentVariableW(L"NR_PLAN", nullptr, 0) || there(folder + L"compact_nr.plan")) {
        nrlog("self-tuning: a plan was given (NR_PLAN, or compact_nr.plan beside the engine): that one is used, no search");
        return false;
    }
    return true;
}

std::string SelfTune::stored(ID3D12Device* device, uint32_t width, uint32_t height) {
    std::string text;
    guarded("self-tuning (stored plan)", [&] {
        const std::string first = narrow(variable(L"NR_SELFTUNE_DEFAULT"));
        const std::wstring folder = store_folder();
        if (folder.empty() || there(folder + L"\\STOP")) { text = as_lines(first); return; }
        std::string card, all;
        IDXGIAdapter3* adapter = adapter_of(device, &card);
        if (adapter) adapter->Release();
        const std::wstring file = store_file(folder, card, width, height) + L".plan";
        if (!checked_text(file, all)) {
            if (there(file)) nrlog("self-tuning: the stored plan is not whole and is not used");
            text = as_lines(first);
            return;
        }
        // Only what was found with this very DLL is served untried. The engine itself looks at card, driver and build.
        if (line_of(all, "dll") != dll_mark(engine_api())) text = as_lines(first);
        else text = all;
    });
    return text;
}

SelfTune* SelfTune::start(const EngineApi* api, void* bridge, ID3D12Device* device, uint32_t width, uint32_t height, const std::atomic<bool>* poisoned) {
    SelfTune* t = nullptr;
    guarded("self-tuning (start)", [&] {
        const std::wstring folder = store_folder();
        if (folder.empty()) { nrlog("self-tuning: no folder for its results: off"); return; }
        if (there(folder + L"\\STOP")) { nrlog("self-tuning: the file STOP is in its folder: off"); return; }
        Card card{};
        card.size = sizeof card;
        if (api->tune_card(bridge, &card)) { nrlog("self-tuning: %s: off", api->error()); return; }
        const bool fp8 = strstr(card.path, "FP8") != nullptr;
        if (!strncmp(card.path, "none", 4)) return;
        CreateDirectoryW(folder.c_str(), nullptr);
        std::string name;
        IDXGIAdapter3* adapter = adapter_of(device, &name);
        t = new SelfTune();
        t->api_ = api;
        t->bridge_ = bridge;
        t->poisoned_ = poisoned;
        t->adapter_ = adapter;
        t->width_ = width;
        t->height_ = height;
        t->folder_ = folder;
        t->file_ = store_file(folder, name, width, height);
        char head[512];
        snprintf(head, sizeof head, "card = %s\nsms = %u\nbuild = %s\ndriver = %s\ndll = %s\npath = %s\n", card.name, card.sms, card.build, card.driver,
                 dll_mark(api).c_str(), fp8 ? "FP8" : "FP16");
        t->head_ = head;
        const std::string first = merged("", narrow(variable(L"NR_SELFTUNE_DEFAULT")));
        std::string text;
        bool finished = false;
        if (checked_text(t->file_ + L".plan", text)) {
            const std::string plan = merged("", switches_of(text));
            // The same card, driver, build, DLL, size and path: what serves now is that plan. Else it is the first candidate.
            if (text.compare(0, t->head_.size(), t->head_) == 0) {
                t->serving_ = plan;
                finished = line_of(text, "state") == "finished";
            } else {
                if (line_of(text, "path") == (fp8 ? "FP8" : "FP16")) t->stale_ = plan;
                nrlog("self-tuning: the stored plan (%s) is of another driver, build or path: tried again, not trusted", plan.empty() ? "the defaults" : plan.c_str());
            }
        }
        if (t->serving_.empty() && !finished) t->serving_ = first;
        // The journal: what an earlier run of the same head has answered; a candidate that was begun and never answered took the
        // process down with it, or the host ended meanwhile: it is not tried again.
        if (read_text(t->file_ + L".log", text)) {
            const size_t mine = text.rfind("== " + std::to_string(checksum(t->head_)) + "\n");
            if (mine != std::string::npos) for (const std::string& l : split(text.substr(mine), '\n')) {
                if (l.compare(0, 6, "begin ") == 0) t->seen_.push_back(l.substr(6)), t->lost_.push_back(l.substr(6));
                if (l.compare(0, 5, "done ") == 0) t->lost_.erase(std::remove(t->lost_.begin(), t->lost_.end(), l.substr(5)), t->lost_.end());
            }
        }
        if (finished) {
            nrlog("self-tuning: finished in an earlier run; plan: %s", t->serving_.empty() ? "the defaults" : t->serving_.c_str());
            if (adapter) adapter->Release();
            delete t;
            t = nullptr;
            return;
        }
        std::string mark = "== " + std::to_string(checksum(t->head_)) + "\n";
        if (!read_text(t->file_ + L".log", text) || text.find(mark) == std::string::npos) t->seen_.clear(), write_text(t->file_ + L".log", mark, true);
        t->moments_.reserve(4096);
        for (Tally& tally : t->tally_) { tally.call.reserve(16384); tally.interval.reserve(16384); }   // the frame's thread allocates nothing
        nrlog("self-tuning: on; serving %s; results in %s", t->serving_.empty() ? "the defaults" : t->serving_.c_str(), narrow(t->file_).c_str());
        t->thread_ = CreateThread(nullptr, 0, [](void* self) -> DWORD { static_cast<SelfTune*>(self)->main(); return 0; }, t, 0, nullptr);
        if (!t->thread_) {
            delete t;
            t = nullptr;
        }
    });
    return t;
}

SelfTune::~SelfTune() {
    if (thread_) CloseHandle(thread_);
    if (adapter_ && thread_) static_cast<IDXGIAdapter3*>(adapter_)->Release();
}

bool SelfTune::finish() {
    stop_ = 1;
    phase_ = IDLE;
    if (thread_ && WaitForSingleObject(thread_, 8000) != WAIT_OBJECT_0) {
        nrlog("self-tuning: its thread did not end; it and the engine are left as they are");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------- the frame's thread

int SelfTune::enqueue(uint64_t serial, uint32_t reset, float scale_x, float scale_y) {
    const double begin = now_ms();
    ++frames_;
    if (over_) return api_->enqueue(bridge_, serial, reset, scale_x, scale_y);
    const double interval = last_ > 0 ? begin - last_ : 0;
    last_ = begin;
    const int state = state_.load();
    // From here to the end of the call the search does not take the candidate away (retract waits, this thread does not).
    Inside inside(inside_);
    const int phase = phase_.load();
    void* const candidate = phase == IDLE ? nullptr : candidate_.load();
    uint32_t mode = PLAIN;
    ++since_;
    if (candidate) {
        const double usual = usual_.load();
        const bool quiet = allowed_.load() && !reset && usual > 0 && interval < UNSTEADY * usual;
        if (phase == ADOPT) mode = ADOPT_FRAME;
        else if (quiet && since_ >= SPACING) mode = phase == CHECK ? CHECK_FRAME : RUN_FRAME;
        if (mode != PLAIN) since_ = 0;
    }
    if (mode == RUN_FRAME && fault_now("tune-frame-av")) fault_raise("tune-frame-av");
    const int refused = mode == PLAIN ? api_->tune_enqueue(bridge_, serial, reset, scale_x, scale_y, nullptr, PLAIN)
                                      : api_->tune_enqueue(bridge_, serial, reset, scale_x, scale_y, candidate, mode);
    if (mode == ADOPT_FRAME) {
        phase_ = IDLE;
        adopted_ = true;
    }
    if (moments_.size() < moments_.capacity() && (mode == CHECK_FRAME || mode == ADOPT_FRAME || state != left_from_)) moments_.push_back({serial, mode, state});
    Tally& tally = tally_[state];
    if (tally.call.size() < tally.call.capacity()) tally.call.push_back(float(now_ms() - begin));
    // The interval belongs to what went on while it passed.
    Tally& before = tally_[left_from_];
    if (interval > 0 && before.interval.size() < before.interval.capacity()) before.interval.push_back(float(interval));
    left_from_ = state;
    return refused;
}

// ---------------------------------------------------------------------------------------------- the search's thread

bool SelfTune::sleep(int ms) {
    for (; ms > 0 && !stop_; ms -= 10) Sleep(DWORD(std::min(ms, 10)));
    return !stop_;
}

void SelfTune::retract() {
    int expected = phase_.load();
    while (expected != IDLE && !phase_.compare_exchange_weak(expected, IDLE)) {}
    while (inside_) Sleep(1);
    candidate_ = nullptr;
}

void SelfTune::drop(void* candidate) {
    if (!candidate || *poisoned_) return;
    state_ = DROPPING;
    api_->tune_drop(bridge_, candidate, &stop_);
    state_ = QUIET;
}

void SelfTune::journal(const char* what, const std::string& plan, const std::string& note) {
    write_text(file_ + L".log", std::string(what) + " " + (plan.empty() ? "-" : plan) + (note.empty() ? "" : "\n# " + note) + "\n", true);
}

void SelfTune::keep(const std::string& plan, const char* state) {
    std::string text = head_ + "state = " + state + "\n[" + std::to_string(width_) + "x" + std::to_string(height_) + "]\n" + as_lines(plan);
    char tail[40];
    snprintf(tail, sizeof tail, "checksum = %08x\n", checksum(text));
    const std::wstring file = file_ + L".plan", fresh = file + L".new";
    if (!write_text(fresh, text + tail, false) || !MoveFileExW(fresh.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING))
        nrlog("self-tuning: the result could not be written (%lu)", GetLastError());
}

// What the engine timed since the last call; the usual interval, and whether candidate frames are allowed now.
void SelfTune::collect() {
    if (*poisoned_) return;
    FrameTime fresh[64];
    uint32_t n = 0;
    if (api_->tune_times(bridge_, fresh, 64, &n)) return;
    for (uint32_t i = 0; i < n; ++i) times_.push_back({fresh[i].serial, fresh[i].mode, fresh[i].ms, fresh[i].enqueued});
    if (times_.size() > 4096) {
        times_.erase(times_.begin(), times_.begin() + 2048);
        used_times_ = used_times_ > 2048 ? used_times_ - 2048 : 0;
    }
    std::vector<double> gaps, network;
    for (size_t i = times_.size() > 90 ? times_.size() - 90 : 1; i < times_.size(); ++i) {
        if (times_[i].serial == times_[i - 1].serial + 1) gaps.push_back(times_[i].at - times_[i - 1].at);
        if (times_[i].mode != RUN_FRAME) network.push_back(times_[i].ms);
    }
    bool allowed = false;
    if (gaps.size() >= 60) {
        const double usual = middle(gaps);
        usual_ = usual;
        network_ = middle(network);
        size_t late = 0;
        for (double g : gaps) late += g > 1.3 * usual;
        // Steady: at most one interval in ten is long. Room: a candidate frame costs two copies of the history and what the
        // candidate is slower; a check costs the whole network again behind the picture, and must end before the next frame.
        const double need = phase_ != RUN ? 2.15 * network_ + 1.0 : 1.15 * network_ + 0.5;
        allowed = late * 10 <= gaps.size() && usual >= need && now_ms() - times_.back().at < 500.0;
    }
    allowed_ = allowed;
}

// The rule for the card's memory: an engine more must leave the margin free, by the driver's count and by the budget Windows
// gives this process; with one there, half of the margin.
bool SelfTune::memory_allows(bool have_one) {
    static const uint64_t margin = uint64_t(std::max(256.0f, env_float(L"NR_SELFTUNE_MARGIN_MB", 1024.0f))) << 20;
    const uint64_t need = have_one ? 0 : engine_bytes_, spare = have_one ? margin / 2 : margin;
    Card card{};
    card.size = sizeof card;
    if (*poisoned_ || api_->tune_card(bridge_, &card) || card.free_bytes < need + spare) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (adapter_ && SUCCEEDED(static_cast<IDXGIAdapter3*>(adapter_)->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) && info.Budget)
        if (info.CurrentUsage + need + spare / 2 > info.Budget) return false;
    return true;
}

SelfTune::Result SelfTune::measure(void* candidate, bool control, int pairs) {
    Result result;
    std::vector<double> before, behind, both;
    used_times_ = times_.size();
    double looked = now_ms();
    uint32_t checks = 0, different = 0, failures = 0;
    candidate_ = candidate;
    state_ = CHECKING;
    phase_ = CHECK;
    for (;;) {
        if (!sleep(20)) return result;
        collect();
        if (*poisoned_ || api_->tune_checked(bridge_, candidate, &checks, &different, &failures) || failures) { result.verdict = FAILED; return result; }
        if (different) { result.verdict = DIFFERENT; return result; }
        if (checks >= uint32_t(CHECKS)) break;
        if (now_ms() - looked > 1000.0) {
            looked = now_ms();
            if (there(folder_ + L"\\STOP")) stop_ = 1;
            if (!memory_allows(true)) { result.verdict = NO_MEMORY; return result; }
        }
    }
    retract();
    candidate_ = candidate;
    state_ = RUNNING;
    phase_ = RUN;
    used_times_ = times_.size();
    int looks = 0;
    for (;;) {
        if (!sleep(20)) return result;
        collect();
        const double usual = usual_;
        for (; used_times_ + 1 < times_.size(); ++used_times_) {
            const size_t i = used_times_;
            if (i == 0 || times_[i].mode != RUN_FRAME) continue;
            const Time &a = times_[i - 1], &c = times_[i], &b = times_[i + 1];
            if (a.mode != PLAIN || b.mode != PLAIN || a.serial + 1 != c.serial || c.serial + 1 != b.serial) continue;
            if (c.at - a.at > UNSTEADY * usual || b.at - c.at > UNSTEADY * usual) continue;
            before.push_back(c.ms - a.ms);
            behind.push_back(c.ms - b.ms);
            both.push_back(c.ms - 0.5 * (a.ms + b.ms));
        }
        if (now_ms() - looked > 1000.0) {
            looked = now_ms();
            if (there(folder_ + L"\\STOP")) stop_ = 1;
            if (!memory_allows(true)) { result.verdict = NO_MEMORY; return result; }
        }
        if (api_->tune_checked(bridge_, candidate, &checks, &different, &failures) || failures) { result.verdict = FAILED; return result; }
        const int n = int(both.size());
        if (n < std::max(8, pairs / 4)) continue;
        double mean = 0, error = 0;
        centre(both, &mean, &error);
        result.pairs = n;
        result.gain = bias_ - mean;
        result.error = std::sqrt(error * error + bias_error_ * bias_error_);
        if (control) {
            if (n < pairs) continue;
            bias_ = mean;
            bias_error_ = error;
            result.gain = -mean;
            result.error = error;
            result.verdict = SLOWER;
            return result;
        }
        // The first look, at a quarter: whoever is not ahead by its own error goes.
        if (looks == 0 && n < pairs) {
            looks = 1;
            if (result.gain < result.error) { result.verdict = SLOWER; return result; }
        }
        if (n < pairs) continue;
        double first = 0, first_error = 0, second = 0, second_error = 0;
        centre(before, &first, &first_error);
        centre(behind, &second, &second_error);
        int ahead = 0;
        for (double d : both) ahead += d < bias_;
        const double sign = (ahead - 0.5 * n) / (0.5 * std::sqrt(double(n)));
        const bool wins = result.gain > std::max(0.02, 0.003 * network_) && result.gain > 3.0 * result.error &&
                          bias_ - first > 2.0 * first_error && bias_ - second > 2.0 * second_error && sign > 2.33;
        result.verdict = wins ? BETTER : SLOWER;
        return result;
    }
}

SelfTune::Result SelfTune::judge(const std::string& plan, bool control, int pairs, void** kept) {
    Result result;
    void* candidate = nullptr;
    *kept = nullptr;
    if (!memory_allows(false)) { result.verdict = NO_MEMORY; return result; }
    Card before{}, behind{};
    before.size = behind.size = sizeof before;
    api_->tune_card(bridge_, &before);
    state_ = MAKING;
    const double began = now_ms();
    Fault fault;
    int refused = 1;
    const bool returned = guarded("self-tuning (making an engine)", [&] {
        if (fault_now("tune-av")) fault_raise("tune-av");
        refused = fault_now("tune-error") ? 1 : api_->tune_make(bridge_, api_->weights.c_str(), as_lines(plan).c_str(), &stop_, &candidate);
    }, &fault);
    const double made = now_ms() - began;
    state_ = QUIET;
    if (!returned || refused || !candidate) {
        if (returned && !stop_) nrlog("self-tuning: %s: %s", plan.empty() ? "the defaults" : plan.c_str(), api_->error());
        result.verdict = stop_ ? STOPPED : FAILED;
        if (!returned) broken_ = true, stop_ = 1;   // something of it may be left behind in the driver: nothing more is tried in this process
        return result;
    }
    api_->tune_card(bridge_, &behind);
    if (before.free_bytes > behind.free_bytes) engine_bytes_ = std::max(engine_bytes_, before.free_bytes - behind.free_bytes);
    if (!memory_allows(true)) result.verdict = NO_MEMORY;
    else result = measure(candidate, control, pairs);
    retract();
    nrlog("self-tuning: %s%s: %s, %.3f +- %.3f ms %s (%d pairs; engine made in %.0f ms, %.1f s in all, %llu MiB free on the card with it; frame every %.2f ms, network %.2f ms)",
          control ? "control, " : "", plan.empty() ? "the defaults" : plan.c_str(),
          result.verdict == BETTER ? "better" : result.verdict == SLOWER ? (control ? "measured" : "not better") : result.verdict == DIFFERENT ? "ANOTHER PICTURE, refused"
          : result.verdict == FAILED ? "failed" : result.verdict == NO_MEMORY ? "the card's memory is needed elsewhere" : "stopped",
          std::fabs(result.gain), result.error, result.gain >= 0 ? "faster" : "slower", result.pairs, made, (now_ms() - began) / 1000, behind.free_bytes >> 20, usual_.load(), network_);
    if (result.verdict == BETTER) *kept = candidate;
    else drop(candidate);
    return result;
}

void SelfTune::search() {
    static const int pairs = std::max(16, int(env_float(L"NR_SELFTUNE_PAIRS", 96.0f)));
    static const uint64_t wait = uint64_t(std::max(1.0f, env_float(L"NR_SELFTUNE_WAIT", 300.0f)));
    while (frames_ < wait) if (!sleep(50)) return;
    if (api_->tune_start(bridge_)) { nrlog("self-tuning: %s: off", api_->error()); return; }
    engine_bytes_ = uint64_t(300.0 + 500.0 * double(width_) * height_ / (1920.0 * 1080.0)) << 20;   // measured in a pool: 405 MB at 1080p on FP8; FP16 takes more

    std::vector<std::string> plans;
    if (!stale_.empty()) plans.push_back(stale_);
    const std::string given = narrow(variable(L"NR_SELFTUNE_PLANS"));
    if (!given.empty()) for (const std::string& p : split(given, ';')) plans.push_back(p);
    else if (strstr(head_.c_str(), "path = FP8")) plans.insert(plans.end(), std::begin(fp8_candidates), std::end(fp8_candidates));
    else plans.insert(plans.end(), std::begin(fp16_candidates), std::end(fp16_candidates));

    int waits = 0, failed = 0;
    bool have_control = false, said = false;
    for (size_t i = 0; i < plans.size() && !stop_;) {
        // Frames first: enough of them, steady.
        collect();
        if (usual_ <= 0 || !allowed_) { if (!sleep(50)) return; continue; }
        const std::string plan = merged(serving_, plans[i]);
        bool environment = false;   // a switch the environment sets is not the plan's to choose
        for (const std::string& s : split(plans[i], ' ')) environment |= GetEnvironmentVariableA(s.substr(0, s.find('=')).c_str(), nullptr, 0) != 0;
        // A stored plan that is not trusted is tried again whatever was said of it, but not if a run ended in the middle of it.
        const std::vector<std::string>& answered = i == 0 && !stale_.empty() ? lost_ : seen_;
        if (have_control && (environment || plan == serving_ || std::find(answered.begin(), answered.end(), plan) != answered.end())) { ++i; continue; }
        void* candidate = nullptr;
        if (have_control) { seen_.push_back(plan); journal("begin", plan); }
        Result r = judge(have_control ? plan : serving_, !have_control, pairs, &candidate);
        if (r.verdict == STOPPED) return;
        if (r.verdict == NO_MEMORY) {
            // Everything goes back at once; another look after half a minute, then after twice as long each time.
            if (have_control) seen_.pop_back();
            state_ = DROPPING;
            if (!*poisoned_) api_->tune_stop(bridge_, &stop_);
            state_ = QUIET;
            if (!said) nrlog("self-tuning: the card has no room for a second engine (%llu MiB and the margin): waiting", engine_bytes_ >> 20);
            said = true;
            if (!sleep(30000 << std::min(waits++, 5))) return;
            continue;
        }
        if (!have_control) {
            if (r.verdict != SLOWER) { nrlog("self-tuning: the control failed: no search"); return; }
            have_control = true;
            continue;
        }
        if (r.verdict == FAILED && ++failed >= 3) { nrlog("self-tuning: three candidates failed: no more"); return; }
        if (r.verdict == BETTER) {
            // Once more, with a new engine and new frames, which chose nothing.
            drop(candidate);
            r = judge(plan, false, pairs, &candidate);
            if (r.verdict == STOPPED) return;
        }
        if (r.verdict == BETTER) {
            adopted_ = false;
            candidate_ = candidate;
            phase_ = ADOPT;
            while (!adopted_) if (!sleep(10)) break;
            retract();
            uint32_t checks = 0, different = 0, failures = 0;
            const bool serves = adopted_ && !api_->tune_checked(bridge_, candidate, &checks, &different, &failures) && !failures;
            if (serves) {
                serving_ = plan;
                keep(serving_, "searching");
                nrlog("self-tuning: from here on %s serves (%.3f ms less)", plan.c_str(), r.gain);
            }
            drop(candidate);   // the engine that served, or the candidate when the change did not happen
        }
        char note[96];
        snprintf(note, sizeof note, "verdict %d, %.3f +- %.3f ms, %d pairs", int(r.verdict), r.gain, r.error, r.pairs);
        journal("done", plan, note);
        ++i;
    }
    if (stop_) return;
    keep(serving_, "finished");
    nrlog("self-tuning: finished; plan: %s", serving_.empty() ? "the defaults" : serving_.c_str());
}

void SelfTune::main() {
    // Normal priority on purpose: this thread holds the driver's lock at times, and a lower one could be put aside with it.
    Fault fault;
    if (!guarded("self-tuning", [&] { search(); }, &fault)) nrlog("self-tuning: given up");
    phase_ = IDLE;
    while (inside_) Sleep(1);
    if (!fault.code && !broken_ && !*poisoned_) guarded("self-tuning (giving the memory back)", [&] {
        if (void* left = candidate_.exchange(nullptr)) drop(left);
        state_ = DROPPING;
        api_->tune_stop(bridge_, &stop_);
        state_ = QUIET;
    });
    over_ = true;
    guarded("self-tuning (summary)", [&] { while (inside_) Sleep(1); summary(); });
}

// What the frame's thread saw, by what the search was doing.
void SelfTune::summary() {
    static const char* const names[STATES] = {"nothing", "making an engine", "releasing one", "checking the bytes", "timing"};
    auto text = [](std::vector<float> v) {
        char line[128] = "none";
        if (v.empty()) return std::string(line);
        std::sort(v.begin(), v.end());
        auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
        snprintf(line, sizeof line, "median %.3f, p99 %.3f, p99.9 %.3f, max %.3f ms", at(0.5), at(0.99), at(0.999), v.back());
        return std::string(line);
    };
    // For a host's trace (ngx/test/tune_host.cpp): the frames at which the search went on to something else (0 nothing, 1 making,
    // 2 releasing, 3 checking, 4 timing), c: a frame checked, a: the change of engine.
    std::string moments;
    for (const Moment& m : moments_) moments += " " + std::to_string(m.serial) + (m.mode == CHECK_FRAME ? "c" : m.mode == ADOPT_FRAME ? "a" : ":" + std::to_string(m.state));
    for (size_t at = 0; at < moments.size() && at < 9000; at += 900) nrlog("self-tuning: moments%s", moments.substr(at, 900).c_str());
    for (int s = 0; s < STATES; ++s)
        if (!tally_[s].call.empty())
            nrlog("self-tuning: while it did %s, %zu frames: enqueue call %s; between frames %s", names[s], tally_[s].call.size(), text(tally_[s].call).c_str(), text(tally_[s].interval).c_str());
}
