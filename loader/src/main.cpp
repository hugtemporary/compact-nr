// The loader's entry. The host loads this file by itself (LarpMoreBetter: its mods folder).
#include <windows.h>
#include "log.h"
#include "host.h"
#include "diag.h"
#include "network.h"
#include "panel.h"
#include "settings.h"

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, void*) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(self);
        // The host's calls will lead here until the process ends: this module must not go away.
        HMODULE pinned = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
                           reinterpret_cast<const wchar_t*>(&DllMain), &pinned);
#ifdef NR_WATCH_ONLY
        logfile::open(self, L"dlss5-probe.log");
#else
        logfile::open(self, L"dlss5-loader.log");
        // The LarpMoreBetter of host/larp-more-better runs the network itself (and loads this folder too): once is enough.
        wchar_t itself[8] = L"";
        if (GetEnvironmentVariableW(L"LARP_COMPACT_NR", itself, 8) && !wcscmp(itself, L"1")) {
            logfile::line("this host runs the network itself (LARP_COMPACT_NR=1): the loader does nothing");
            return TRUE;
        }
        settings::open(self);
        network::open(self);
        diag::open(self);
        panel::open();
#endif
        host::attach(self);
    }
    return TRUE;
}

#ifndef NR_WATCH_ONLY
// For test/mini_host.cpp: works the panel without a keyboard.
extern "C" __declspec(dllexport) void compact_nr_test_press(int key) { panel::press(key); }
#endif
