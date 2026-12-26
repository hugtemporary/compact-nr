// Taking a call over without touching a file on disk. Two ways: a pointer replaced in the host program's import table or
// in a virtual table of the process; or, for a function the host has looked up already, a jump written at its start in
// memory (MinHook, vendor/minhook).
#pragma once
#include <windows.h>
#include <atomic>

namespace hook {
// Replaces every entry named `name` in the ordinary import table of `module`, whatever DLL it is imported from.
// `original` gets the pointer that was there. Returns how many entries were replaced.
int import(HMODULE module, const char* name, void* replacement, void** original);

// The same in the delay-load table, for the entries that hold `address` already. An entry not bound yet is left alone:
// the delay-load helper asks GetProcAddress for it, which import() can take over. By address and not by name, since an
// import library may name a function by its ordinal (d3d12.lib does for D3D12CreateDevice).
int delay_import(HMODULE module, void* address, void* replacement);

// Replaces slot `index` of the virtual table of `object`. The table is shared by every object of the class, so one call
// is enough. Does nothing when the replacement is there already. `original` is written before the slot is.
bool table(void* object, size_t index, void* replacement, std::atomic<void*>& original);

// A jump at the start of `function`. `original` then calls the function as it was. Not from DllMain: it stops the
// other threads for a moment.
bool inside(void* function, void* replacement, std::atomic<void*>& original);
}
