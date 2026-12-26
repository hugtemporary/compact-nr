// The Direct3D 12 side of the Vulkan backend: the calls of native/vodka_bridge.h under names of its own. route.cpp gives them
// the exported names, alone (nr_vulkan.dll) or beside the CUDA engine's (the product DLL).
#pragma once
#include "../../native/vodka_bridge.h"

namespace nrvk {
const char* d3d12_error();
int d3d12_create(const wchar_t* weights, void* device, uint32_t width, uint32_t height, uint32_t guide_width, uint32_t guide_height, void** bridge);
void d3d12_destroy(void* bridge);
void* d3d12_input_fence(void* bridge);
void* d3d12_output_fence(void* bridge);
int d3d12_record_input(void* bridge, void* list, void* proxy, void* motion, uint32_t motion_width, uint32_t motion_height);
int d3d12_enqueue(void* bridge, uint64_t serial, uint32_t reset, float motion_scale_x, float motion_scale_y);
int d3d12_record_output(void* bridge, void* list, void* output);
int d3d12_record_input_copies(void* bridge, void* list, void* color, void* motion, uint32_t motion_width, uint32_t motion_height);
int d3d12_record_output_copy(void* bridge, void* list, void* output, uint32_t left);
void d3d12_set_intensity(void* bridge, float intensity);
int d3d12_set_params(void* bridge, const NrParams* params);
void* d3d12_buffer(void* bridge, uint32_t which, uint32_t* pitch);
int d3d12_engine_time(void* bridge, float* mean_ms, uint32_t* frames);
const char* d3d12_path(void* bridge);
}   // namespace nrvk
