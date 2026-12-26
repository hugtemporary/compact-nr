// Stands in for NVIDIA's NGX core in mini_host.exe: the two entries the loader takes over, doing nothing.
#include <string.h>
struct Handle { unsigned id; };
extern "C" __declspec(dllexport) unsigned __cdecl NVSDK_NGX_D3D12_CreateFeature(void*, int, void*, Handle** out) {
    static Handle h[8];
    static unsigned n = 0;
    h[n % 8].id = n;
    *out = &h[n++ % 8];
    return 1;
}
extern "C" __declspec(dllexport) unsigned __cdecl NVSDK_NGX_D3D12_EvaluateFeature(void*, const void*, const void*, void*) {
    static volatile unsigned calls = 0;   // something for a jump to be written over
    calls = calls + 1;
    return 1;
}
