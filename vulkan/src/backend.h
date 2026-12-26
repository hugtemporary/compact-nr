// The choice of a path for a device, and the engine behind the C interfaces (api.cpp, adapter.cpp).
#pragma once
#include <memory>
#include <string>
#include "network.h"

namespace nrvk {
// The paths this device can run, best first, with the reasons for what is left out. NR_VK_PATH=matrix8, matrix16 or plain: that one
// first (and an error when the device cannot run it); NR_VK_SUBGROUP=32 or 64 asks for a subgroup size.
std::vector<Options> choices(const Caps& caps, std::string& reasons);
std::shared_ptr<Device> open_device(const uint8_t* luid);    // one per adapter while somebody holds it
// Makes the network on the first of the device's paths that can be made; `log` gets one line per attempt.
std::unique_ptr<Network> make_network(std::shared_ptr<Device> device, const wchar_t* weights, uint32_t width, uint32_t height, std::string& log);
}   // namespace nrvk
