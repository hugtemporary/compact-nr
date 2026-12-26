// The `.narrow` file (round 5, track `narrow`): the weights of the network's full-resolution ends in a state of 16 channels
// (narrow16.cuh, last16.cuh). Read once by the engine, for the FP8 and the FP16 path alike, before any path packs weights:
//   NR_NARROW unset: "<weights>.narrow" when that file exists;   NR_NARROW=0: never;   NR_NARROW=<file>: that one, or creation fails.
// The one-file DLL follows the same rule (nothing is embedded): no file beside it, no narrow network.
//
// Format: "CNRNARR\0", u32 version (1), u32 count (at most 256); per tensor u32 length of the name (at most 120), the name, u32 kind
// (0 float, 1 half, 2 E4M3 byte), u32 rows, u32 columns, the data row by row. Names a reader does not know are ignored.
//   Names of the FP8 path: E4M3 codes in the k order of the kernels' fragments, with their inverse scales (narrow_host.cuh reads them).
//   "fp16.*": the same blocks for the FP16 path, halves, [output][input] in natural channel order, no scale inside.
//   "model.down.0" [64][32]: a copy of the checkpoint's down.0.weight: which model the file was fitted to.
#pragma once
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nrnarrow {

struct Tensor { int kind = 0, rows = 0, columns = 0; std::vector<uint8_t> data; };

class File {
public:
    bool empty() const { return tensors_.empty(); }
    void clear() { tensors_.clear(); }
    size_t count() const { return tensors_.size(); }
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    // Any shape; throws when it is missing.
    const Tensor& at(const std::string& name) const {
        const auto found = tensors_.find(name);
        if (found == tensors_.end()) throw std::runtime_error("narrow weights: missing tensor " + name);
        return found->second;
    }
    const Tensor& get(const std::string& name, int kind, int rows, int columns) const {
        const Tensor& t = at(name);
        if (t.kind != kind || t.rows != rows || t.columns != columns) throw std::runtime_error("narrow weights: invalid tensor " + name);
        return t;
    }
    std::vector<Half> halves(const std::string& name, int rows, int columns) const {
        const Tensor& t = get(name, 1, rows, columns);
        std::vector<Half> out(static_cast<size_t>(rows) * columns);
        std::memcpy(out.data(), t.data.data(), t.data.size());
        return out;
    }
    // False: there is no such file. Throws when it is not a valid one.
    bool load(const std::filesystem::path& path) {
        std::ifstream file{path, std::ios::binary};
        if (!file) return false;
        auto take = [&](void* to, size_t bytes) {
            if (!file.read(static_cast<char*>(to), static_cast<std::streamsize>(bytes))) throw std::runtime_error("narrow weights: the file is too short");
        };
        struct { char magic[8]; uint32_t version, count; } header{};
        take(&header, sizeof(header));
        if (std::memcmp(header.magic, "CNRNARR", 8) || header.version != 1 || !header.count || header.count > 256) throw std::runtime_error("narrow weights: invalid header");
        std::unordered_map<std::string, Tensor> tensors;
        for (uint32_t i = 0; i < header.count; ++i) {
            uint32_t length = 0, shape[3]{};
            take(&length, 4);
            if (!length || length > 120) throw std::runtime_error("narrow weights: invalid tensor name");
            std::string name(length, '\0');
            take(name.data(), length);
            take(shape, sizeof(shape));
            if (shape[0] > 2 || !shape[1] || !shape[2] || shape[1] > 4096 || shape[2] > 4096) throw std::runtime_error("narrow weights: invalid tensor " + name);
            Tensor t{static_cast<int>(shape[0]), static_cast<int>(shape[1]), static_cast<int>(shape[2]), {}};
            t.data.resize(static_cast<size_t>(shape[1]) * shape[2] * (shape[0] == 0 ? 4 : shape[0] == 1 ? 2 : 1));
            take(t.data.data(), t.data.size());
            tensors[name] = std::move(t);
        }
        tensors_ = std::move(tensors);
        return true;
    }
private:
    std::unordered_map<std::string, Tensor> tensors_;
};

}   // namespace nrnarrow
