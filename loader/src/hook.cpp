#include "hook.h"
#include <delayimp.h>
#include <string.h>
#include "../../vendor/minhook/include/MinHook.h"

namespace {
bool write_pointer(void** where, void* value) {
    DWORD before = 0;
    if (!VirtualProtect(where, sizeof(void*), PAGE_READWRITE, &before)) return false;
    InterlockedExchangePointer(where, value);
    DWORD ignored = 0;
    VirtualProtect(where, sizeof(void*), before, &ignored);
    return true;
}

const IMAGE_DATA_DIRECTORY* directory(BYTE* base, int which) {
    auto* dos = reinterpret_cast<IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return nullptr;
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return nullptr;
    auto* d = &nt->OptionalHeader.DataDirectory[which];
    return d->VirtualAddress && d->Size ? d : nullptr;
}

bool named(BYTE* base, const IMAGE_THUNK_DATA64* name, const char* wanted) {
    if (IMAGE_SNAP_BY_ORDINAL64(name->u1.Ordinal)) return false;
    auto* by = reinterpret_cast<IMAGE_IMPORT_BY_NAME*>(base + name->u1.AddressOfData);
    return strcmp(reinterpret_cast<const char*>(by->Name), wanted) == 0;
}
}

namespace hook {
int import(HMODULE module, const char* name, void* replacement, void** original) {
    auto* base = reinterpret_cast<BYTE*>(module);
    auto* d = directory(base, IMAGE_DIRECTORY_ENTRY_IMPORT);
    if (!d) return 0;
    int done = 0;
    for (auto* entry = reinterpret_cast<IMAGE_IMPORT_DESCRIPTOR*>(base + d->VirtualAddress); entry->Name; ++entry) {
        if (!entry->OriginalFirstThunk) continue;
        auto* names = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + entry->OriginalFirstThunk);
        auto* bound = reinterpret_cast<IMAGE_THUNK_DATA64*>(base + entry->FirstThunk);
        for (; names->u1.AddressOfData; ++names, ++bound) {
            if (!named(base, names, name)) continue;
            auto** where = reinterpret_cast<void**>(&bound->u1.Function);
            if (*where == replacement) continue;
            if (original && !*original) *original = *where;
            done += write_pointer(where, replacement);
        }
    }
    return done;
}

int delay_import(HMODULE module, void* address, void* replacement) {
    auto* base = reinterpret_cast<BYTE*>(module);
    auto* d = directory(base, IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT);
    if (!d || !address) return 0;
    int done = 0;
    for (auto* entry = reinterpret_cast<ImgDelayDescr*>(base + d->VirtualAddress); entry->rvaDLLName; ++entry) {
        if (!(entry->grAttrs & dlattrRva)) continue;
        for (auto** where = reinterpret_cast<void**>(base + entry->rvaIAT); *where; ++where)
            if (*where == address) done += write_pointer(where, replacement);
    }
    return done;
}

bool table(void* object, size_t index, void* replacement, std::atomic<void*>& original) {
    void** where = *reinterpret_cast<void***>(object) + index;
    void* now = *where;
    if (now == replacement) return true;
    void* none = nullptr;
    // One original per hook: a second class with another function in this slot is refused, not chained wrongly.
    if (!original.compare_exchange_strong(none, now) && none != now) return false;
    return write_pointer(where, replacement);
}

bool inside(void* function, void* replacement, std::atomic<void*>& original) {
    static const MH_STATUS ready = MH_Initialize();
    if (ready != MH_OK && ready != MH_ERROR_ALREADY_INITIALIZED) return false;
    void* before = nullptr;
    if (!function || MH_CreateHook(function, replacement, &before) != MH_OK) return false;
    original = before;
    return MH_EnableHook(function) == MH_OK;
}
}
