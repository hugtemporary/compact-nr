#include "settings.h"
#include "log.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <atomic>
#include <mutex>
#include <string>

namespace settings {
const Range ranges[ROWS] = {
    {"enabled", "Neural rendering", 0, 1, 1, 1, true},
    {"split", "Compare (left: game, right: network)", 0, 1, 1, 0, true},
    {"fast", "Faster (reuses part of the last frame)", 0, 1, 1, 0, true},
    {"intensity", "Intensity", 0, 0.05f, 40, 1.25f, false},
    {"style", "Style", 0, 1, 2, 2, false},
    {"tone", "Local tone", 0, 0.05f, 40, 1, false},
    {"structure", "Structure", 0, 0.05f, 40, 1, false},
    {"skin", "Skin structure", -0.05f, 0.05f, 41, -0.05f, false},   // the step below 0: follows Structure
};

namespace {
std::mutex lock;
Values current = defaults();
std::atomic<uint64_t> changes{1};
std::atomic<int> key{VK_F2};
wchar_t path[MAX_PATH * 2] = L"";
FILETIME read_at = {};
ULONGLONG write_due = 0;

float snap(int row, float x) {
    const Range& r = ranges[row];
    if (!isfinite(x)) return r.normal;
    const float high = r.low + r.step * float(r.most);
    x = x < r.low ? r.low : x > high ? high : x;
    if (r.step == 1) return roundf(x);   // the switches, and the style: the model has three
    return roundf(x * 1000.0f) / 1000.0f;
}

bool stamp(FILETIME* t) {
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(path, GetFileExInfoStandard, &d)) return false;
    *t = d.ftLastWriteTime;
    return true;
}

void write_file(const Values& v) {
    std::string s = "; Compact neural rendering. Read again whenever it is saved; the panel in the game (key below) writes it too.\r\n"
                    "; Delete the file to get the defaults back.\r\n[panel]\r\n; F1 to F12, or a virtual key number\r\n";
    char b[200];
    const int k = key;
    if (k >= VK_F1 && k <= VK_F12) sprintf_s(b, "key = F%d\r\n\r\n[network]\r\n", k - VK_F1 + 1); else sprintf_s(b, "key = %d\r\n\r\n[network]\r\n", k);
    s += b;
    for (int i = 0; i < ROWS; ++i) {
        const Range& r = ranges[i];
        if (r.is_switch) sprintf_s(b, "; %s: 0 or 1 (%g)\r\n%s = %g\r\n", r.label, r.normal, r.key, v.v[i]);
        else if (i == SKIN) sprintf_s(b, "; %s (faces): 0 to 2, or -1: as structure (-1)\r\n%s = %g\r\n", r.label, r.key, value(v, i));
        else sprintf_s(b, "; %s: %g to %g (%g)\r\n%s = %g\r\n", r.label, r.low, r.low + r.step * float(r.most), r.normal, r.key, v.v[i]);
        s += b;
    }
    HANDLE f = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) { logfile::line("settings: the file cannot be written (%lu)", GetLastError()); return; }
    DWORD n = 0;
    WriteFile(f, s.data(), DWORD(s.size()), &n, nullptr);
    CloseHandle(f);
}

bool read_file(Values* v) {
    HANDLE f = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (f == INVALID_HANDLE_VALUE) return false;
    std::string s(16384, '\0');
    DWORD n = 0;
    const bool ok = ReadFile(f, &s[0], DWORD(s.size()), &n, nullptr);
    CloseHandle(f);
    if (!ok) return false;
    s.resize(n);
    *v = defaults();
    for (size_t at = 0; at < s.size();) {
        size_t end = s.find('\n', at);
        if (end == std::string::npos) end = s.size();
        std::string l = s.substr(at, end - at);
        at = end + 1;
        const size_t eq = l.find('=');
        size_t a = l.find_first_not_of(" \t\r");
        if (eq == std::string::npos || a == std::string::npos || l[a] == ';' || l[a] == '#') continue;
        const size_t z = l.find_last_not_of(" \t", eq ? eq - 1 : 0);
        const std::string name = l.substr(a, z - a + 1);
        size_t b = l.find_first_not_of(" \t", eq + 1);
        if (b == std::string::npos) continue;
        const char* value = l.c_str() + b;
        if (name == "key") {
            const int f_key = (*value == 'F' || *value == 'f') ? atoi(value + 1) : 0;
            const int k = f_key >= 1 && f_key <= 12 ? VK_F1 + f_key - 1 : atoi(value);
            if (k > 0 && k < 255) key = k;
            continue;
        }
        for (int i = 0; i < ROWS; ++i)
            if (name == ranges[i].key) v->v[i] = snap(i, float(atof(value)));
    }
    return true;
}
}

Values defaults() {
    Values v;
    for (int i = 0; i < ROWS; ++i) v.v[i] = ranges[i].normal;
    return v;
}

float value(const Values& v, int row) { return row == SKIN && v.v[row] < 0 ? -1.0f : v.v[row]; }

void open(HMODULE self) {
    const DWORD n = GetModuleFileNameW(self, path, ARRAYSIZE(path));
    wchar_t* cut = n && n < ARRAYSIZE(path) ? wcsrchr(path, L'\\') : nullptr;
    if (!cut || cut + 20 > path + ARRAYSIZE(path)) { path[0] = 0; return; }
    wcscpy_s(cut + 1, ARRAYSIZE(path) - (cut + 1 - path), L"dlss5-loader.ini");
    Values v;
    if (read_file(&v)) {
        std::lock_guard<std::mutex> g(lock);
        current = v;
    } else write_file(current);
    stamp(&read_at);
    changes++;
}

Values now() { std::lock_guard<std::mutex> g(lock); return current; }
uint64_t version() { return changes.load(std::memory_order_acquire); }

void set(const Values& v) {
    std::lock_guard<std::mutex> g(lock);
    for (int i = 0; i < ROWS; ++i) current.v[i] = snap(i, v.v[i]);
    write_due = GetTickCount64() + 600;
    changes++;
}

void poll() {
    if (!path[0]) return;
    Values v;
    bool write = false;
    {
        std::lock_guard<std::mutex> g(lock);
        if (write_due && GetTickCount64() >= write_due) { write = true; write_due = 0; v = current; }
        else if (write_due) return;
    }
    FILETIME t;
    if (write) { write_file(v); if (stamp(&t)) read_at = t; return; }
    if (!stamp(&t) || !CompareFileTime(&t, &read_at)) return;
    if (!read_file(&v)) return;   // an editor still holds it: the next round
    read_at = t;
    std::lock_guard<std::mutex> g(lock);
    if (write_due) return;        // the panel changed something meanwhile, and wins
    if (memcmp(&current, &v, sizeof v)) {
        current = v;
        changes++;
        logfile::line("settings: read again (intensity %g, style %g, tone %g, structure %g, skin %g, %s)", v.v[INTENSITY], v.v[STYLE], v.v[TONE], v.v[STRUCTURE], value(v, SKIN), v.v[ON] ? "on" : "off");
    }
}

int panel_key() { return key; }
}
