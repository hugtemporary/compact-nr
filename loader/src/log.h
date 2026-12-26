// The loader's log: a text file beside the DLL, one line at a time, flushed at each line so that a crash loses nothing.
// Only file names are written, never folders: the file is meant to be shared.
#pragma once
#include <windows.h>

namespace logfile {
void open(HMODULE self, const wchar_t* name);
void line(const char* format, ...);
}
