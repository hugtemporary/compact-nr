#include "log.h"
#include <stdarg.h>
#include <stdio.h>
#include <wchar.h>

namespace {
HANDLE file = INVALID_HANDLE_VALUE;
SRWLOCK lock = SRWLOCK_INIT;
LARGE_INTEGER start, rate;
}

namespace logfile {
void open(HMODULE self, const wchar_t* name) {
    wchar_t path[MAX_PATH * 2];
    const DWORD n = GetModuleFileNameW(self, path, ARRAYSIZE(path));
    if (!n || n >= ARRAYSIZE(path)) return;
    wchar_t* cut = wcsrchr(path, L'\\');
    if (!cut || (cut + 1 - path) + wcslen(name) + 1 > ARRAYSIZE(path)) return;
    wcscpy_s(cut + 1, ARRAYSIZE(path) - (cut + 1 - path), name);
    QueryPerformanceFrequency(&rate);
    QueryPerformanceCounter(&start);
    file = CreateFileW(path, GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}

void line(const char* format, ...) {
    if (file == INVALID_HANDLE_VALUE) return;
    char text[1200];
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    int n = _snprintf_s(text, _TRUNCATE, "%10.3f [%5lu] ", double(now.QuadPart - start.QuadPart) / double(rate.QuadPart),
                        GetCurrentThreadId());
    va_list args;
    va_start(args, format);
    int more = _vsnprintf_s(text + n, sizeof text - n - 2, _TRUNCATE, format, args);
    va_end(args);
    n = more < 0 ? int(strlen(text)) : n + more;
    text[n++] = '\r';
    text[n++] = '\n';
    AcquireSRWLockExclusive(&lock);
    DWORD written = 0;
    WriteFile(file, text, DWORD(n), &written, nullptr);
    ReleaseSRWLockExclusive(&lock);
}
}
