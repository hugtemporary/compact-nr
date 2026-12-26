// The engine's log file (NATIVE N14). One text file, appended to by every engine this DLL makes:
//   what was asked (weights, size), the card, the path the engine chose and why, the graph, every error, and the
//   network's time on the card (first frames one by one, then one line per 1000 frames, then a total).
// Where:  NR_LOG=<file>   that file
//         NR_LOG=0        no log, and no timing events around the frame
//         default         compact_nr.log next to this DLL; if that folder cannot be written, %TEMP%\compact_nr.log
// The file is started again when it has grown past 4 MB. Diagnostics that go to stderr (NR_PROFILE, NR_NODES,
// NR_V2_INFO, NR_STATS, ...) are copied into it (tee), so a tester can send one file.
#pragma once
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <algorithm>
#include <cwchar>
#include <mutex>
#include <string>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <share.h>
// Declared by hand: <windows.h> defines macros (near, far, ...) that the kernel sources use as names.
extern "C" __declspec(dllimport) int __stdcall GetModuleHandleExW(unsigned long flags, const wchar_t* address, void** module);
extern "C" __declspec(dllimport) unsigned long __stdcall GetModuleFileNameW(void* module, wchar_t* name, unsigned long size);
#endif

namespace nrlog {

inline std::mutex& guard() { static std::mutex m; return m; }

#ifdef _WIN32
inline std::wstring beside_dll() {
    void* module = nullptr;
    wchar_t path[1024];
    // 4: the module that holds this address; 2: without counting a reference
    if (!GetModuleHandleExW(4 | 2, reinterpret_cast<const wchar_t*>(&guard), &module)) return L"";
    const unsigned long n = GetModuleFileNameW(module, path, 1024);
    if (n == 0 || n >= 1024) return L"";
    std::wstring folder(path, n);
    const size_t slash = folder.find_last_of(L"\\/");
    return slash == std::wstring::npos ? L"" : folder.substr(0, slash + 1);
}
inline FILE* open_file(const std::wstring& path) {
    if (path.empty()) return nullptr;
    FILE* f = _wfsopen(path.c_str(), L"a", _SH_DENYNO);
    if (f && _filelengthi64(_fileno(f)) > (4ll << 20)) {   // start again
        std::fclose(f);
        f = _wfsopen(path.c_str(), L"w", _SH_DENYNO);
    }
    return f;
}
inline FILE* open_default() {
    if (const wchar_t* named = _wgetenv(L"NR_LOG")) {
        if (std::wcscmp(named, L"0") == 0) return nullptr;
        if (*named) return open_file(named);
    }
    if (FILE* f = open_file(beside_dll() + L"compact_nr.log")) return f;
    const wchar_t* temp = _wgetenv(L"TEMP");
    return temp && *temp ? open_file(std::wstring(temp) + L"\\compact_nr.log") : nullptr;
}
inline unsigned process_id() { return static_cast<unsigned>(_getpid()); }
#else
inline FILE* open_default() {
    const char* named = std::getenv("NR_LOG");
    if (named && std::strcmp(named, "0") == 0) return nullptr;
    return std::fopen(named && *named ? named : "compact_nr.log", "a");
}
inline unsigned process_id() { return 0; }
#endif

inline FILE* file() {
    static FILE* f = open_default();
    return f;
}
inline bool on() { return file() != nullptr; }

inline void stamp(FILE* f) {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const std::time_t seconds = system_clock::to_time_t(now);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &seconds);
#else
    localtime_r(&seconds, &local);
#endif
    const int ms = static_cast<int>(duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000);
    std::fprintf(f, "%04d-%02d-%02d %02d:%02d:%02d.%03d [%u] ", local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
                 local.tm_hour, local.tm_min, local.tm_sec, ms, process_id());
}

// One line with a time stamp. No newline in the format.
inline void line(const char* format, ...) {
    FILE* f = file();
    if (!f) return;
    std::lock_guard<std::mutex> lock(guard());
    stamp(f);
    va_list args;
    va_start(args, format);
    std::vfprintf(f, format, args);
    va_end(args);
    std::fputc('\n', f);
    std::fflush(f);
}

// What used to be std::fprintf(stderr, ...): to stderr as before, and the same text into the log.
inline void tee(const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
    FILE* f = file();
    if (!f) return;
    std::lock_guard<std::mutex> lock(guard());
    va_start(args, format);
    std::vfprintf(f, format, args);
    va_end(args);
    std::fflush(f);
}

// The NR_* variables this process was started with, on one line (the DLL sees those set before it was loaded).
inline std::string switches() {
    std::string all;
#ifdef _WIN32
    if (char** entry = _environ) {
        for (; *entry; ++entry) {
            if (std::strncmp(*entry, "NR_", 3) == 0) { all += all.empty() ? "" : " "; all += *entry; }
        }
    }
#endif
    return all.empty() ? "(none)" : all;
}

#ifdef __CUDACC__
// The network's time on the card, frame by frame, at no cost to the frame: two events on the engine's stream
// around the launch, read back (without waiting) when the next frame is submitted. A frame whose events have
// not completed by then is not sampled. The interval between submissions gives the host's rate.
struct FrameClock {
    cudaEvent_t first = nullptr, last = nullptr;
    bool pending = false, armed = false, failed = false;
    unsigned long long frames = 0, samples = 0, window_frames = 0, window_samples = 0;
    double sum = 0, low = 1e30, high = 0, window_sum = 0, window_low = 1e30, window_high = 0, window_host = 0;
    std::chrono::steady_clock::time_point previous{};

    void collect() {
        if (!pending) return;
        const cudaError_t state = cudaEventQuery(last);
        if (state == cudaErrorNotReady) { cudaGetLastError(); return; }
        pending = false;
        float ms = 0;
        if (state != cudaSuccess || cudaEventElapsedTime(&ms, first, last) != cudaSuccess) { cudaGetLastError(); return; }
        ++samples; ++window_samples;
        sum += ms; window_sum += ms;
        low = std::min<double>(low, ms); high = std::max<double>(high, ms);
        window_low = std::min<double>(window_low, ms); window_high = std::max<double>(window_high, ms);
        if (samples <= 5) line("frame %llu: network %.3f ms on the card", frames - 1, ms);
    }
    // Before the frame's first launch.
    void begin(cudaStream_t stream) {
        armed = false;
        if (!on() || failed) return;
        if (!first && (cudaEventCreate(&first) != cudaSuccess || cudaEventCreate(&last) != cudaSuccess)) {
            cudaGetLastError(); failed = true; return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (frames) window_host += std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
        collect();
        ++frames; ++window_frames;
        if (window_frames >= 1000) report(false);
        if (pending) return;   // the previous frame is still running: its events are in use
        armed = cudaEventRecord(first, stream) == cudaSuccess;
        if (!armed) cudaGetLastError();
    }
    // After the frame's last launch.
    void end(cudaStream_t stream) {
        if (!armed) return;
        pending = cudaEventRecord(last, stream) == cudaSuccess;
        if (!pending) cudaGetLastError();
    }
    void report(bool final) {
        if (!on() || !frames) return;
        if (final) {
            if (pending && cudaEventSynchronize(last) == cudaSuccess) collect();
            if (samples) line("engine closed: %llu frames, network on the card mean %.3f ms (min %.3f, max %.3f) over %llu sampled frames",
                              frames, sum / samples, low, high, samples);
            else line("engine closed: %llu frames, none sampled", frames);
            return;
        }
        const double period = window_frames > 1 ? window_host / window_frames : 0;
        if (window_samples) line("frames %llu to %llu: network on the card mean %.3f ms (min %.3f, max %.3f, %llu sampled); submitted every %.2f ms (%.1f a second)",
                                 frames - window_frames, frames - 1, window_sum / window_samples, window_low, window_high,
                                 window_samples, period, period > 0 ? 1000.0 / period : 0.0);
        else line("frames %llu to %llu: none sampled; submitted every %.2f ms", frames - window_frames, frames - 1, period);
        window_frames = window_samples = 0;
        window_sum = window_high = window_host = 0;
        window_low = 1e30;
    }
    ~FrameClock() {
        report(true);
        if (first) cudaEventDestroy(first);
        if (last) cudaEventDestroy(last);
    }
};
#endif

} // namespace nrlog
