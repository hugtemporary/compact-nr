// The model file as the CUDA engine reads it (native/engine.cu, load): "CNRFP16", or "CNRE4M3" with tensors stored as bytes;
// from a path, or from the resources of the DLL when no file is there (native/embed.cuh).
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nrvk {

float half_to_float(uint16_t h);
uint16_t float_to_half(float f);            // to nearest, ties to even
float e4m3_to_float(uint8_t code);
uint8_t float_to_e4m3(float f);             // to nearest, ties to even, saturating at 448

struct Model {
    float controls[6]{};
    float divisor = 2.0f;
    std::unordered_map<std::string, std::vector<uint16_t>> tensors;   // FP16 bits
    std::string source;

    void load(const wchar_t* path);         // throws std::runtime_error
    const std::vector<uint16_t>& at(const std::string& name, size_t count) const;   // throws when absent or of another size
    bool has(const std::string& name) const { return tensors.count(name) != 0; }
};

}   // namespace nrvk
