#include "weights.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "../../native/embed.cuh"

namespace nrvk {

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, exponent = h >> 10 & 31, mantissa = h & 1023;
    uint32_t bits;
    if (exponent == 31) bits = sign | 0x7f800000u | mantissa << 13;
    else if (exponent) bits = sign | (exponent + 112) << 23 | mantissa << 13;
    else {
        const float f = std::ldexp(float(mantissa), -24);
        return sign ? -f : f;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = uint16_t(bits >> 16 & 0x8000u);
    const float a = std::fabs(f);
    if (a != a) return sign | 0x7e00;
    if (a >= 65520.0f) return sign | 0x7c00;
    if (a < 6.103515625e-05f) return uint16_t(sign | uint16_t(std::nearbyint(std::ldexp(a, 24))));    // subnormal; 1024 is the first normal
    int e;
    std::frexp(a, &e);                                                                                // a = m * 2^e, m in [0.5, 1)
    const int steps = int(std::nearbyint(std::ldexp(a, 11 - e)));                                     // 1024 .. 2048
    return uint16_t(sign | uint16_t(((e + 14) << 10) + (steps - 1024)));
}

float e4m3_to_float(uint8_t code) {
    const int e = code >> 3 & 15, m = code & 7;
    const float a = e ? std::ldexp(1.0f + float(m) / 8.0f, e - 7) : std::ldexp(float(m), -9);
    return code & 0x80 ? -a : a;
}

uint8_t float_to_e4m3(float f) {
    const uint8_t sign = std::signbit(f) ? 0x80 : 0;
    const float a = std::fabs(f);
    if (!(a < 448.0f)) return sign | 0x7e;
    if (a < 0.015625f) return uint8_t(sign | uint8_t(std::nearbyint(std::ldexp(a, 9))));
    int e;
    std::frexp(a, &e);
    const int steps = int(std::nearbyint(std::ldexp(a, 4 - e)));
    return uint8_t(sign | uint8_t(((e + 6) << 3) + (steps - 8)));
}

void Model::load(const wchar_t* path) {
    nrembed::Source file;
    if (nrembed::model_inside(path)) { file.resource(L"NR_MODEL"); source = "the model inside the DLL"; }
    else if (path && file.file(std::filesystem::path(path))) source = std::filesystem::path(path).filename().u8string();
    if (!file) throw std::runtime_error("cannot open the weights");
    auto read = [&](void* to, size_t bytes) {
        if (!file.read(static_cast<char*>(to), std::streamsize(bytes))) throw std::runtime_error("truncated weights");
    };
    struct { char magic[8]; uint32_t version, count; float controls[6], divisor; } header{};
    static_assert(sizeof(header) == 44, "model file header");
    read(&header, sizeof(header));
    const bool packed = !std::memcmp(header.magic, "CNRE4M3", 8);
    if (!packed && std::memcmp(header.magic, "CNRFP16", 8)) throw std::runtime_error("not a weights file of this engine");
    if (header.version != 2 || header.count != 358) throw std::runtime_error("the Vulkan backend runs the DWConv model only (weights file version 2)");
    if (!std::isfinite(header.divisor) || header.divisor <= 0) throw std::runtime_error("invalid weights header");
    std::memcpy(controls, header.controls, sizeof(controls));
    divisor = header.divisor;
    for (uint32_t i = 0; i < header.count; ++i) {
        uint32_t field[2]{};
        read(field, 8);
        if (!field[0] || field[0] > 120 || !field[1] || field[1] > 4u << 20) throw std::runtime_error("invalid tensor size in the weights");
        std::string name(field[0], '\0');
        read(&name[0], name.size());
        std::vector<uint16_t> values(field[1]);
        uint8_t form[2]{};
        if (packed) read(form, 2);
        if (form[0] == 1) {
            uint16_t table[256];
            for (int code = 0; code < 256; ++code) table[code] = float_to_half(std::ldexp(e4m3_to_float(uint8_t(code)), -int(int8_t(form[1]))));
            std::vector<uint8_t> bytes(field[1]);
            read(bytes.data(), bytes.size());
            for (size_t k = 0; k < bytes.size(); ++k) values[k] = table[bytes[k]];
        } else if (form[0] == 0) read(values.data(), values.size() * 2);
        else throw std::runtime_error("unknown tensor form in the weights");
        tensors.emplace(std::move(name), std::move(values));
    }
}

const std::vector<uint16_t>& Model::at(const std::string& name, size_t count) const {
    const auto found = tensors.find(name);
    if (found == tensors.end()) throw std::runtime_error("the weights have no tensor " + name);
    if (found->second.size() != count) throw std::runtime_error("the weights' tensor " + name + " has another size than the model's");
    return found->second;
}

}   // namespace nrvk
