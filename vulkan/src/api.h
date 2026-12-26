// The Vulkan backend with pictures in host memory, for the tools and the testers' kit (no Direct3D, no CUDA).
#pragma once
#include "../../native/nr.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct NrVkFrame {
    uint32_t size, flags;            // sizeof(NrVkFrame); nr.h: NR_RESET, NR_MOTION, NR_INTENSITY
    const void* input_rgba8;         // rows of width * 4 bytes
    void* output_rgba8;
    const void* motion_xy;           // rows of motion_width pairs of floats
    uint32_t motion_width, motion_height;
    float motion_scale_x, motion_scale_y, intensity;
    float gpu_ms;                    // out: the frame's time on the card
} NrVkFrame;
// guide_width x guide_height: the largest motion field a frame will bring (at least 1 x 1).
NR_API int nr_vk_create(const wchar_t* weights, uint32_t width, uint32_t height, uint32_t guide_width, uint32_t guide_height, void** engine);
NR_API void nr_vk_destroy(void* engine);
NR_API int nr_vk_frame(void* engine, NrVkFrame* frame);      // returns when the picture is there
NR_API int nr_vk_set_params(void* engine, const NrParams* params);
// `frames` frames back to back on the buffers of the last nr_vk_frame, with history: the time of each on the card.
NR_API int nr_vk_bench(void* engine, uint32_t frames, float* gpu_ms);
NR_API const char* nr_vk_error(void);
NR_API const char* nr_vk_path(void* engine);
NR_API uint32_t nr_vk_log(void* engine, char* text, uint32_t size);       // how the path was chosen, as text
NR_API int nr_vk_history_ok(void* engine);                   // 1: every value of the history is a number in [0, 1]
NR_API uint32_t nr_vk_profile(void* engine, char* text, uint32_t size);   // NR_VK_PROFILE=1: "pass|shader<tab>ms" lines of the last frame
NR_API uint32_t nr_vk_report(char* text, uint32_t size);     // every Vulkan device of the machine, as text
NR_API uint32_t nr_vk_validation(void);                      // messages of the validation layer so far (NR_VK_VALIDATE=1)
#ifdef __cplusplus
}
#endif
