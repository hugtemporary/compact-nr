#pragma once
// Minimal loader for dll/weights/manifest.json + weights.bin (nr-dropin-fp16-v1).
// Zero external JSON dependencies.

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct NrTensorEntry {
    std::string name;
    std::vector<uint32_t> shape;
    uint64_t offset = 0;
    uint64_t byte_length = 0;
};

// The five look settings the network was trained with. Read from runtimeParameters.controls of the weight manifest;
// the defaults are the training values of e2e_distill_0007000.pt and apply when a manifest has none.
struct NrControls {
    uint32_t style = 2;            // 0, 1, 2
    float local_tone = 1.0f;       // [0, 2]
    float structure = 1.0f;        // [0, 2]
    float skin_structure = -1.0f;  // -1 = same as structure, else [0, 2]
    uint32_t auto_mask = 1;
    bool from_manifest = false;
};

struct NrWeightsPack {
    std::vector<uint8_t> bin; // contiguous FP16 little-endian, 16-byte aligned
    std::unordered_map<std::string, NrTensorEntry> tensors;
    float rgb_divisor = 2.0f;
    float blend_scale = 0.76708984375f;
    NrControls controls;
    uint32_t width = 32;
    uint32_t depths[5] = {2, 2, 2, 2, 2};
    uint32_t bottleneck_depth = 8;

    const NrTensorEntry* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

bool nr_load_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err);
bool nr_load_e4m3_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err);
// INT8 pack (weights_i8.bin) of ptx_v2_k8_i8: "<w>" int8 in kernel order, "<w>.inv" f16 per input channel, "<w>.sw" f32 per output, the rest FP16.
bool nr_load_i8_weights_pack(const std::wstring& weights_dir, NrWeightsPack& out, std::string& err);
// Checks that every matmul / conv tensor is E4M3 (1 byte) and appends the row-Toeplitz fragments ("*.dwconv.toep").
bool nr_prepare_e4m3_pack(NrWeightsPack& pack, std::string& err);
uint16_t nr_half_from_float(float x);
// Adds the reordered and folded weights that the FP16 kernels read. The INT8 pack only needs those of its C = 32 blocks.
bool nr_prepare_fp16_pack(NrWeightsPack& pack, std::string& err, bool int8 = false, bool all_frags = false);
// float -> E4M3 code (round to nearest even, saturating at 448).
uint8_t nr_e4m3_from_float(float x);
