#include "diag.h"
#include "host.h"
#include "log.h"
#include "network.h"
#include "settings.h"
#include <bcrypt.h>
#include <dxgi1_4.h>
#include <intrin.h>
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <math.h>
#include <mutex>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace diag {
namespace {
// Everything the loader writes for a report lies in one folder a session: <beside the DLL>\dlss5-loader\reports\session-...
std::wstring base, session;
std::string stamp;
HANDLE events = INVALID_HANDLE_VALUE, table = INVALID_HANDLE_VALUE;
SRWLOCK files = SRWLOCK_INIT;
LARGE_INTEGER rate, begun;
std::atomic<uint64_t> frame_now{0};

double seconds() { LARGE_INTEGER n; QueryPerformanceCounter(&n); return double(n.QuadPart - begun.QuadPart) / double(rate.QuadPart); }

void put(HANDLE f, const std::string& s) {
    if (f == INVALID_HANDLE_VALUE) return;
    DWORD n = 0;
    AcquireSRWLockExclusive(&files);
    WriteFile(f, s.data(), DWORD(s.size()), &n, nullptr);
    ReleaseSRWLockExclusive(&files);
}
std::string say(const char* format, ...) {
    char b[1500];
    va_list a;
    va_start(a, format);
    _vsnprintf_s(b, sizeof b, _TRUNCATE, format, a);
    va_end(a);
    return b;
}
HANDLE make_file(const std::wstring& path) {
    return CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
bool write_whole(const std::wstring& path, const void* data, size_t size) {
    HANDLE f = make_file(path);
    if (f == INVALID_HANDLE_VALUE) return false;
    DWORD n = 0;
    const bool ok = WriteFile(f, data, DWORD(size), &n, nullptr) && n == size;
    CloseHandle(f);
    return ok;
}

// --- Who and what: names of files and products, no folder, no user.
std::string sha256(const wchar_t* path) {
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (f == INVALID_HANDLE_VALUE) return "not there";
    HMODULE m = LoadLibraryExW(L"bcrypt.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto open = reinterpret_cast<decltype(&BCryptOpenAlgorithmProvider)>(GetProcAddress(m, "BCryptOpenAlgorithmProvider"));
    auto create = reinterpret_cast<decltype(&BCryptCreateHash)>(GetProcAddress(m, "BCryptCreateHash"));
    auto add = reinterpret_cast<decltype(&BCryptHashData)>(GetProcAddress(m, "BCryptHashData"));
    auto finish = reinterpret_cast<decltype(&BCryptFinishHash)>(GetProcAddress(m, "BCryptFinishHash"));
    BCRYPT_ALG_HANDLE a = nullptr;
    BCRYPT_HASH_HANDLE h = nullptr;
    std::string out = "unknown";
    if (open && create && add && finish && open(&a, BCRYPT_SHA256_ALGORITHM, nullptr, 0) >= 0 && create(a, &h, nullptr, 0, nullptr, 0, 0) >= 0) {
        std::vector<UCHAR> block(1 << 20);
        DWORD n = 0;
        while (ReadFile(f, block.data(), DWORD(block.size()), &n, nullptr) && n) add(h, block.data(), n, 0);
        UCHAR d[32];
        if (finish(h, d, 32, 0) >= 0) { out.clear(); for (UCHAR c : d) out += say("%02x", c); }
    }
    CloseHandle(f);
    return out;
}

void header() {
    std::string s = "Compact neural rendering, session of " + stamp + " (local time)\r\n";
    s += std::string("loader: built ") + __DATE__ " " __TIME__ + "\r\n";
    wchar_t path[MAX_PATH * 2];
    GetModuleFileNameW(nullptr, path, ARRAYSIZE(path));
    const wchar_t* name = wcsrchr(path, L'\\');
    s += say("host: %ls, SHA-256 %s\r\n", name ? name + 1 : L"?", sha256(path).c_str());
    s += say("engine: %ls, SHA-256 ", network::engine_name()) + sha256((std::wstring(network::engine_folder()) + network::engine_name()).c_str()) + "\r\n";
    typedef LONG(WINAPI * Version)(OSVERSIONINFOW*);
    OSVERSIONINFOW v = {sizeof v};
    if (auto get = reinterpret_cast<Version>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"))) get(&v);
    int regs[12] = {};
    for (int i = 0; i < 3; ++i) __cpuid(regs + i * 4, 0x80000002 + i);
    MEMORYSTATUSEX mem = {sizeof mem};
    GlobalMemoryStatusEx(&mem);
    s += say("Windows %lu.%lu.%lu; processor %.48s; %llu MB of memory\r\n", v.dwMajorVersion, v.dwMinorVersion, v.dwBuildNumber, reinterpret_cast<char*>(regs), mem.ullTotalPhys >> 20);
    put(events, s);
}

ComPtr<IDXGIAdapter3> adapter;
void card(ID3D12Device* device) {
    static bool done = false;
    if (done || !device) return;
    done = true;
    HMODULE m = GetModuleHandleW(L"dxgi.dll");
    auto make = m ? reinterpret_cast<HRESULT(WINAPI*)(UINT, REFIID, void**)>(GetProcAddress(m, "CreateDXGIFactory2")) : nullptr;
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> a;
    if (!make || FAILED(make(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&a)))) return;
    DXGI_ADAPTER_DESC1 d = {};
    a->GetDesc1(&d);
    LARGE_INTEGER driver = {};
    a->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
    const unsigned c = HIWORD(driver.LowPart), e = LOWORD(driver.LowPart);
    // NVIDIA's own number is the last five digits: 32.0.16.2147 is 621.47.
    const unsigned nv = (c % 10) * 10000 + e;
    put(events, say("card: %ls, %llu MB, driver %u.%u.%u.%u%s\r\n", d.Description, UINT64(d.DedicatedVideoMemory) >> 20, HIWORD(driver.HighPart), LOWORD(driver.HighPart), c, e,
                    d.VendorId == 0x10DE ? say(" (%u.%02u)", nv / 100, nv % 100).c_str() : ""));
    a.As(&adapter);
}

// --- The frames' times, a line of the table every five seconds.
std::mutex times_lock;
std::vector<float> times;
LARGE_INTEGER last_shown = {};
std::string last_picture = ",,,,,,,";

void times_line() {
    std::vector<float> t;
    { std::lock_guard<std::mutex> g(times_lock); t.swap(times); }
    if (t.empty()) return;
    double sum = 0;
    for (float x : t) sum += x;
    std::sort(t.begin(), t.end());
    const network::Status s = network::status();
    DXGI_QUERY_VIDEO_MEMORY_INFO m = {};
    if (adapter) adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m);
    const settings::Values v = settings::now();
    static uint64_t frames = 0, skipped = 0, resets = 0;
    put(table, say("%.1f,%zu,%.1f,%.2f,%.2f,%.2f,%d,%.3f,%llu,%llu,%llu,%llu,%llu,%.2f,%g,%g,%g,%g,%s\r\n", seconds(), t.size(), 1000.0 * double(t.size()) / sum, t[t.size() / 2],
                   t[size_t(double(t.size() - 1) * 0.95)], t.back(), int(s.state), s.ms, s.frames - frames, s.skipped - skipped, s.resets - resets, m.CurrentUsage >> 20, m.Budget >> 20,
                   v.v[settings::INTENSITY], v.v[settings::STYLE], v.v[settings::TONE], v.v[settings::STRUCTURE], settings::value(v, settings::SKIN), last_picture.c_str()));
    last_picture = ",,,,,,,";
    frames = s.frames; skipped = s.skipped; resets = s.resets;
}

// --- Pictures read back.
struct Slot { ComPtr<ID3D12Resource> in, out, mv; UINT64 bytes = 0, mv_bytes = 0; std::atomic<bool> busy{false}; };
struct Sequence { std::wstring folder; int length = 0, taken = 0, written = 0; uint32_t w = 0, h = 0, mw = 0, mh = 0; std::string lines; };
struct Job { Slot* slot; Frame f; ComPtr<ID3D12Fence> fence; uint64_t value; bool statistic; int mark; int index; settings::Values v; DXGI_FORMAT mv_format; };
Slot slots[4];
std::mutex work_lock;
std::condition_variable work;
std::deque<Job> jobs;
Sequence sequence;                      // under work_lock
std::atomic<int> sequence_left{0};
std::atomic<int> mark_wanted{0};
int marks = 0, sequences = 0;
ULONGLONG statistic_at = 0;
int statistic_step = 0;                 // 1: the second frame of a pair is due

ID3D12Resource* read_back(ID3D12Device* device, UINT64 bytes) {
    D3D12_HEAP_PROPERTIES h = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC d = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    ID3D12Resource* r = nullptr;
    device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r));
    return r;
}

std::vector<uint8_t> tight(ID3D12Resource* r, uint32_t w, uint32_t h, uint32_t pitch, uint32_t texel) {
    std::vector<uint8_t> d(size_t(w) * h * texel);
    uint8_t* p = nullptr;
    if (FAILED(r->Map(0, nullptr, reinterpret_cast<void**>(&p)))) return {};
    for (uint32_t y = 0; y < h; ++y) memcpy(d.data() + size_t(y) * w * texel, p + size_t(y) * pitch, size_t(w) * texel);
    const D3D12_RANGE none = {0, 0};
    r->Unmap(0, &none);
    return d;
}

void write_bmp(const std::wstring& path, const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    const uint32_t row = (w * 3 + 3) & ~3u, bytes = row * h;
    std::vector<uint8_t> f(54 + size_t(bytes));
    BITMAPFILEHEADER a = {0x4D42, DWORD(f.size()), 0, 0, 54};
    BITMAPINFOHEADER b = {40, LONG(w), -LONG(h), 1, 24, BI_RGB, bytes};
    memcpy(f.data(), &a, 14);
    memcpy(f.data() + 14, &b, 40);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t* s = &rgba[(size_t(y) * w + x) * 4];
            uint8_t* t = &f[54 + size_t(y) * row + x * 3];
            t[0] = s[2]; t[1] = s[1]; t[2] = s[0];
        }
    write_whole(path, f.data(), f.size());
}

// What the network does to a picture, on every second pixel of every second row: how much brighter, how much it changes,
// how much fine grain there is, how much is lost to black and white, and how much changes from one frame to the next.
struct Looks { double luma = 0, grain = 0, dark = 0, bright = 0; std::vector<uint8_t> y; };
Looks looks(const std::vector<uint8_t>& p, uint32_t w, uint32_t h) {
    Looks l;
    auto luma = [&](uint32_t x, uint32_t y) { const uint8_t* s = &p[(size_t(y) * w + x) * 4]; return (54 * s[0] + 183 * s[1] + 19 * s[2]) >> 8; };
    size_t n = 0;
    l.y.reserve(size_t(w / 2) * (h / 2));
    for (uint32_t y = 2; y + 2 < h; y += 2)
        for (uint32_t x = 2; x + 2 < w; x += 2) {
            const int c = luma(x, y);
            l.y.push_back(uint8_t(c));
            l.luma += c;
            l.grain += abs(4 * c - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1)) * 0.25;
            l.dark += c <= 2; l.bright += c >= 253;
            ++n;
        }
    if (n) { l.luma /= double(n); l.grain /= double(n); l.dark *= 100.0 / double(n); l.bright *= 100.0 / double(n); }
    return l;
}
double apart(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) return -1;
    uint64_t s = 0;
    for (size_t i = 0; i < a.size(); ++i) s += uint64_t(abs(int(a[i]) - int(b[i])));
    return double(s) / double(a.size());
}

void statistic(const std::vector<uint8_t>& in, const std::vector<uint8_t>& out, const Frame& f) {
    static Looks was_in, was_out;
    static uint64_t was = 0;    // the frame before, when it was the first of this pair
    Looks a = looks(in, f.width, f.height), b = looks(out, f.width, f.height);
    if (was && was + 1 == f.number) {
        last_picture = say("%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f", a.luma, b.luma, apart(a.y, b.y), a.grain, b.grain, apart(was_in.y, a.y), apart(was_out.y, b.y), b.bright - a.bright);
        was = 0;
    } else was = f.number;
    was_in = std::move(a);
    was_out = std::move(b);
}

// The sequence's two text files, as tools/replay/seqio.py reads them. Written behind the first frame and now and then, so
// that a game closed meanwhile leaves a sequence that says it is not complete. Under work_lock.
void sequence_files(const Sequence& s) {
    if (s.folder.empty()) return;
    write_whole(s.folder + L"\\frames.jsonl", s.lines.data(), s.lines.size());
    const std::string m = say("{\"width\":%u,\"height\":%u,\"mv_width\":%u,\"mv_height\":%u,\"mv_format\":\"rg16f\",\"frames\":%d,\"motion_sign\":1,\"split\":false,"
                              "\"notes\":\"dlss5-loader; the network's input and the vectors as the game made them\",\"lines\":%d,\"complete\":%s}",
                              s.w, s.h, s.mw, s.mh, s.written, s.written, s.written == s.length ? "true" : "false");
    write_whole(s.folder + L"\\meta.json", m.data(), m.size());
}

void run(Job& j) {
    HANDLE e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    bool there = SUCCEEDED(j.fence->SetEventOnCompletion(j.value, e)) && WaitForSingleObject(e, 5000) == WAIT_OBJECT_0;
    CloseHandle(e);
    if (there) {
        const Frame& f = j.f;
        const std::vector<uint8_t> in = tight(j.slot->in.Get(), f.width, f.height, f.pitch, 4);
        std::vector<uint8_t> out;
        if (j.statistic || j.mark) out = tight(j.slot->out.Get(), f.width, f.height, f.pitch, 4);
        if (j.index >= 0) {
            char name[32];
            sprintf_s(name, "\\f%04d", j.index);
            std::wstring folder;
            { std::lock_guard<std::mutex> g(work_lock); folder = sequence.folder; }
            const std::wstring at = folder + std::wstring(name, name + strlen(name));
            const bool motion = f.vectors != nullptr;
            bool ok = write_whole(at + L".in.rgba", in.data(), in.size());
            if (motion) {
                const std::vector<uint8_t> mv = tight(j.slot->mv.Get(), f.vectors_w, f.vectors_h, (f.vectors_w * 4 + 255) & ~255u, 4);
                ok &= write_whole(at + L".mv", mv.data(), mv.size());
            }
            uint32_t bx, by;
            memcpy(&bx, &f.scale_x, 4); memcpy(&by, &f.scale_y, 4);
            std::lock_guard<std::mutex> g(work_lock);
            if (ok) {
                sequence.written++;
                sequence.lines += say("{\"i\":%d,\"frame\":%llu,\"reset\":%s,\"motion\":%s,\"motion_scale_x\":%.9g,\"motion_scale_y\":%.9g,\"given\":%llu,\"motion_scale_x_bits\":%u,\"motion_scale_y_bits\":%u}\n",
                                      j.index, f.number, f.reset ? "true" : "false", motion ? "true" : "false", f.scale_x, f.scale_y, f.number, bx, by);
            }
            if (j.index % 10 == 0) sequence_files(sequence);
        }
        if (j.mark) {
            write_bmp(session + L"\\mark-" + std::to_wstring(j.mark) + L"-game.bmp", in, f.width, f.height);
            write_bmp(session + L"\\mark-" + std::to_wstring(j.mark) + L"-network.bmp", out, f.width, f.height);
        }
        if (j.statistic) statistic(in, out, f);
    }
    j.slot->busy = false;
    int written = -1;
    if (j.index >= 0) {
        std::lock_guard<std::mutex> g(work_lock);
        if (j.index + 1 == sequence.length) {
            sequence_files(sequence);
            written = sequence.written;
            sequence = Sequence();
        }
    }
    if (written >= 0) event("sequence written: %d frames", written);
}

DWORD WINAPI worker(void*) {
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    header();
    ULONGLONG lined = GetTickCount64();
    for (;;) {
        Job j = {};
        bool got = false;
        {
            std::unique_lock<std::mutex> l(work_lock);
            work.wait_for(l, std::chrono::milliseconds(500), [] { return !jobs.empty(); });
            if (!jobs.empty()) { j = std::move(jobs.front()); jobs.pop_front(); got = true; }
        }
        if (got) run(j);
        if (GetTickCount64() - lined >= 5000) { lined = GetTickCount64(); times_line(); }
        // The panel's actions from outside, for scripted runs: an empty file of that name in dlss5-loader\.
        if (!got) {
            if (DeleteFileW((base + L"do-mark").c_str())) mark("file");
            if (DeleteFileW((base + L"do-record").c_str())) record(FEW);
            if (DeleteFileW((base + L"do-record-long").c_str())) record(LONGER);
            if (DeleteFileW((base + L"do-report").c_str())) report();
        }
    }
}

// A copy of a text file without the names of this machine and its user in it.
void copy_clean(const std::wstring& from, const std::wstring& to) {
    HANDLE f = CreateFileW(from.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER size = {};
    GetFileSizeEx(f, &size);
    if (size.QuadPart > (8 << 20)) { LARGE_INTEGER at; at.QuadPart = size.QuadPart - (8 << 20); SetFilePointerEx(f, at, nullptr, FILE_BEGIN); size.QuadPart = 8 << 20; }
    std::string s(size_t(size.QuadPart), '\0');
    DWORD n = 0;
    ReadFile(f, &s[0], DWORD(s.size()), &n, nullptr);
    CloseHandle(f);
    s.resize(n);
    auto lower = [](std::string t) { for (char& c : t) c = char(tolower(static_cast<unsigned char>(c))); return t; };
    for (const char* variable : {"USERPROFILE", "USERNAME", "COMPUTERNAME", "USERDOMAIN"}) {
        char value[300] = "";
        if (GetEnvironmentVariableA(variable, value, sizeof value) < 3) continue;
        for (std::string what : {std::string(value), [&] { std::string t(value); std::replace(t.begin(), t.end(), '\\', '/'); return t; }()}) {
            const std::string small_what = lower(what);
            std::string small_s = lower(s);
            for (size_t at = 0; (at = small_s.find(small_what, at)) != std::string::npos;) { s.replace(at, what.size(), "<removed>"); small_s.replace(at, what.size(), "<removed>"); at += 9; }
        }
    }
    write_whole(to, s.data(), s.size());
}
}

void open(HMODULE self) {
    wchar_t path[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(self, path, ARRAYSIZE(path));
    wchar_t* cut = n && n < ARRAYSIZE(path) ? wcsrchr(path, L'\\') : nullptr;
    if (!cut) return;
    *cut = 0;
    QueryPerformanceFrequency(&rate);
    QueryPerformanceCounter(&begun);
    last_shown = begun;
    base = std::wstring(path) + L"\\dlss5-loader\\";
    SYSTEMTIME t;
    GetLocalTime(&t);
    stamp = say("%04d-%02d-%02d %02d:%02d:%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    const std::string name = say("session-%04d%02d%02d-%02d%02d%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
    CreateDirectoryW(base.c_str(), nullptr);
    CreateDirectoryW((base + L"reports").c_str(), nullptr);
    session = base + L"reports\\" + std::wstring(name.begin(), name.end());
    if (!CreateDirectoryW(session.c_str(), nullptr)) { logfile::line("diagnostics: no session folder (%lu)", GetLastError()); return; }
    events = make_file(session + L"\\session.txt");
    table = make_file(session + L"\\frames.csv");
    put(table, "time_s,pictures,fps,ms_median,ms_p95,ms_max,state,network_ms,network_frames,skipped,resets,card_memory_mb,card_budget_mb,intensity,style,tone,structure,skin,"
               "luma_game,luma_network,change,grain_game,grain_network,flicker_game,flicker_network,more_white_percent\r\n");
    if (HANDLE h = CreateThread(nullptr, 0, worker, nullptr, 0, nullptr)) CloseHandle(h);
}

void event(const char* format, ...) {
    char b[900];
    va_list a;
    va_start(a, format);
    _vsnprintf_s(b, sizeof b, _TRUNCATE, format, a);
    va_end(a);
    put(events, say("%8.1f s, frame %llu: %s\r\n", seconds(), frame_now.load(), b));
}

void presented() {
    LARGE_INTEGER n;
    QueryPerformanceCounter(&n);
    std::lock_guard<std::mutex> g(times_lock);
    if (times.size() < 20000) times.push_back(float(double(n.QuadPart - last_shown.QuadPart) * 1000.0 / double(rate.QuadPart)));
    last_shown = n;
}

// What the driver has free on the card, in MB, all programs counted (-1: not known). Of several cards the emptiest.
int free_on_card() {
    struct Memory { unsigned long long total, free, used; };
    static const HMODULE m = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    static const auto init = m ? reinterpret_cast<int (*)()>(GetProcAddress(m, "nvmlInit_v2")) : nullptr;
    static const auto count = m ? reinterpret_cast<int (*)(unsigned*)>(GetProcAddress(m, "nvmlDeviceGetCount_v2")) : nullptr;
    static const auto handle = m ? reinterpret_cast<int (*)(unsigned, void**)>(GetProcAddress(m, "nvmlDeviceGetHandleByIndex_v2")) : nullptr;
    static const auto memory = m ? reinterpret_cast<int (*)(void*, Memory*)>(GetProcAddress(m, "nvmlDeviceGetMemoryInfo")) : nullptr;
    static const bool ready = init && count && handle && memory && !init();
    unsigned n = 0;
    int best = -1;
    if (!ready || count(&n)) return -1;
    for (unsigned i = 0; i < n; ++i) {
        void* card = nullptr;
        Memory s = {};
        if (!handle(i, &card) && !memory(card, &s)) best = (std::max)(best, int(s.free >> 20));
    }
    return best;
}

// The smaller of what Windows still grants this program and what is really free: with other programs on the card the first
// said 2.4 GB where 600 MB were free (LarpMoreBetter 0.9.0).
int room(ID3D12Device* device) {
    card(device);
    DXGI_QUERY_VIDEO_MEMORY_INFO m = {};
    if (!adapter || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m))) return -1;
    const int granted = int((int64_t(m.Budget) - int64_t(m.CurrentUsage)) >> 20), really = free_on_card();
    return really >= 0 ? (std::min)(granted, really) : granted;
}

bool wants(const Frame& f) {
    frame_now = f.number;
    if (session.empty()) return false;
    if (sequence_left > 0 || mark_wanted > 0 || statistic_step) return true;
    return GetTickCount64() >= statistic_at;
}

void take(ID3D12Device* device, ID3D12GraphicsCommandList* list, const Frame& f, ID3D12Fence* fence, uint64_t value) {
    card(device);
    const bool recording = sequence_left > 0;
    Slot* s = nullptr;
    // A sequence has no gaps: the game waits for the disk. Anything else is let go when no buffer is free.
    for (int wait = 0; !s && wait < (recording ? 1500 : 1); ++wait) {
        for (Slot& x : slots) if (!x.busy) { s = &x; break; }
        if (!s && recording) Sleep(2);
    }
    if (!s) { statistic_step = 0; return; }
    const UINT64 bytes = UINT64(f.pitch) * f.height, mv_pitch = (f.vectors_w * 4 + 255) & ~255u, mv_bytes = mv_pitch * f.vectors_h;
    if (s->bytes < bytes) {
        s->in.Attach(read_back(device, bytes));
        s->out.Attach(read_back(device, bytes));
        s->bytes = s->in && s->out ? bytes : 0;
    }
    if (!s->bytes) return;
    DXGI_FORMAT mv_format = f.vectors ? f.vectors->GetDesc().Format : DXGI_FORMAT_UNKNOWN;
    Job j = {s, f, fence, value, false, 0, -1, settings::now(), mv_format};
    if (recording && f.vectors && mv_format != DXGI_FORMAT_R16G16_FLOAT) j.f.vectors = nullptr;
    list->CopyBufferRegion(s->in.Get(), 0, f.input, 0, bytes);
    list->CopyBufferRegion(s->out.Get(), 0, f.output, 0, bytes);
    if (recording && j.f.vectors) {
        if (s->mv_bytes < mv_bytes) { s->mv.Attach(read_back(device, mv_bytes)); s->mv_bytes = s->mv ? mv_bytes : 0; }
        if (!s->mv_bytes) return;
        D3D12_TEXTURE_COPY_LOCATION from = {f.vectors, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}, to = {s->mv.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        to.PlacedFootprint.Footprint = {mv_format, f.vectors_w, f.vectors_h, 1, UINT(mv_pitch)};
        const D3D12_BOX part = {0, 0, 0, f.vectors_w, f.vectors_h, 1};
        list->CopyTextureRegion(&to, 0, 0, 0, &from, &part);
    }
    std::lock_guard<std::mutex> g(work_lock);
    if (recording) {
        j.index = sequence.taken++;
        if (!j.index) { sequence.w = f.width; sequence.h = f.height; sequence.mw = f.vectors_w; sequence.mh = f.vectors_h; }
        sequence_left--;
    } else {
        // A pair of consecutive frames every ten seconds.
        if (statistic_step || GetTickCount64() >= statistic_at) {
            j.statistic = true;
            statistic_step = statistic_step ? 0 : 1;
            statistic_at = GetTickCount64() + 10000;
        }
        j.mark = mark_wanted.exchange(0);
    }
    s->busy = true;
    jobs.push_back(std::move(j));
    work.notify_one();
}

std::string mark(const char* from) {
    if (session.empty()) return "No session folder could be made";
    const network::Status s = network::status();
    const settings::Values v = settings::now();
    ++marks;
    std::string all;
    for (int i = 0; i < settings::ROWS; ++i) all += say(" %s=%g", settings::ranges[i].key, settings::value(v, i));
    event("MARK %d by the player (%s): %.2f ms,%s", marks, from, s.ms, all.c_str());
    if (s.state == network::Status::RUNNING) { mark_wanted = marks; return say("Mark %d is in the log, with the picture before and after the network", marks); }
    return say("Mark %d is in the log (the network is not running: no picture)", marks);
}

std::string record(int frames) {
    if (session.empty()) return "No session folder could be made";
    if (network::status().state != network::Status::RUNNING) return "The network is not running: nothing to record";
    std::lock_guard<std::mutex> g(work_lock);
    if (sequence_left > 0 || !sequence.folder.empty()) return "A sequence is being written already";
    ULARGE_INTEGER room = {};
    GetDiskFreeSpaceExW(session.c_str(), &room, nullptr, nullptr);
    if (room.QuadPart < 3ull << 30) return "Less than 3 GB free on this disk: not recorded";
    char name[48];
    sprintf_s(name, "\\%sseq-%06llu-%d", frames > FEW ? "long-" : "", frame_now.load() + 1, ++sequences);
    sequence = Sequence();
    sequence.folder = session + std::wstring(name, name + strlen(name));
    sequence.length = frames;
    CreateDirectoryW(sequence.folder.c_str(), nullptr);
    sequence_left = frames;
    return say("Recording %d frames (about %d MB)...", frames, frames * 11);
}

std::string report() {
    if (session.empty()) return "No session folder could be made";
    { std::lock_guard<std::mutex> g(work_lock); if (sequence_left > 0 || !sequence.folder.empty()) return "A sequence is still being written: try again in a moment"; }
    times_line();
    event("report made");
    const std::wstring root = base.substr(0, base.size() - 13);   // without "dlss5-loader\"
    copy_clean(root + L"dlss5-loader.log", session + L"\\loader.log");
    copy_clean(root + L"dlss5-loader.ini", session + L"\\settings.ini");
    copy_clean(std::wstring(network::engine_folder()) + L"compact_nr.log", session + L"\\engine.log");
    const std::wstring name = L"dlss5-report" + session.substr(session.rfind(L'-', session.rfind(L'-') - 1)) + L".zip";
    wchar_t system[MAX_PATH];
    GetSystemDirectoryW(system, MAX_PATH);
    // Windows' own tar writes zip files; started without a window, and not waited for.
    std::wstring command = std::wstring(L"\"") + system + L"\\tar.exe\" -a -c --exclude \"long-seq-*\" -f \"" + base + L"reports\\" + name + L"\" -C \"" + session + L"\" .";
    STARTUPINFOW si = {sizeof si};
    PROCESS_INFORMATION pi = {};
    if (!CreateProcessW(nullptr, &command[0], nullptr, nullptr, FALSE, CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, nullptr, &si, &pi)) return say("The report was not packed (%lu); its folder is there", GetLastError());
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return say("Report: dlss5-loader\\reports\\%ls", name.c_str());
}
}
