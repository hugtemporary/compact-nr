// What the loader takes over in the host program, and what it understands from it: the upscaler's call with its motion
// vectors, the list that shows the finished picture, the queue. Hands both to network.h; built with NR_WATCH_ONLY it only
// writes them down (dlss5-probe.dll).
#pragma once
#include <windows.h>
#include <stdint.h>

namespace host {
// From DllMain: replaces entries of the host's import tables only, loads and creates nothing.
void attach(HMODULE self);
uint32_t width();
uint32_t height();
}
