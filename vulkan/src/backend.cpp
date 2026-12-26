#include "backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace nrvk {

std::vector<Options> choices(const Caps& c, std::string& reasons) {
    auto why = [&](const std::string& text) { reasons += (reasons.empty() ? "" : "; ") + text; };
    auto text = [](const char* name) { const char* v = std::getenv(name); return std::string(v ? v : ""); };
    const std::string want = text("NR_VK_PATH"), subgroup = text("NR_VK_SUBGROUP"), profile = text("NR_VK_PROFILE");
    if (!want.empty() && want != "matrix8" && want != "matrix8-emulated" && want != "matrix16" && want != "plain")
        throw std::runtime_error("NR_VK_PATH is matrix8, matrix16, plain or (for tests) matrix8-emulated");

    // What the driver lists at subgroup scope, never what the card's name promises.
    auto listed = [&](uint32_t k, VkComponentTypeKHR operand, VkComponentTypeKHR sum) {
        for (const auto& s : c.shapes)
            if (s.m == 16 && s.n == 16 && s.k == k && s.a == operand && s.b == operand && s.c == sum && s.result == sum) return true;
        return false;
    };
    const auto f16 = VK_COMPONENT_TYPE_FLOAT16_KHR, f32 = VK_COMPONENT_TYPE_FLOAT32_KHR, e4 = VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT;
    // AMD: 32 lanes for the matrix shaders, the size its RDNA4 kernels are written for elsewhere (DLSSNR-AMD) and the machine code was
    // read at; the driver's own default may be 64.
    const uint32_t usual = c.vendor == 0x1002 && c.subgroup_min <= 32 && c.subgroup_max >= 32 ? 32 : c.subgroup;
    const uint32_t lanes = !subgroup.empty() ? uint32_t(std::atoi(subgroup.c_str())) : usual;
    std::string whole;      // why a workgroup cannot be one whole subgroup
    if (!c.matrix) whole = "no cooperative matrices";
    else if (!c.subgroup_control || !(c.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) || !c.full_subgroups || !c.maintenance4) whole = "no control over the subgroup size";
    else if (lanes < 16 || lanes < c.subgroup_min || lanes > c.subgroup_max) whole = "no subgroups of " + std::to_string(lanes);
    const std::string half = !whole.empty() ? "" : listed(16, f16, f16) ? "m_" : listed(16, f16, f32) ? "n_" : "";

    std::vector<Options> out;
    auto add = [&](Path path, std::vector<std::string> families, const char* tag) {
        Options o;
        o.path = path;
        for (auto& f : families) if (!f.empty()) o.families.insert(o.families.end() - 1, f);
        o.tag = tag;
        out.push_back(o);
    };
    if (want.empty() || want == "matrix8") {
        if (!whole.empty()) why("FP8 matrices: " + whole);
        else if (!c.float8 || !c.float8_matrix) why("FP8 matrices: no FP8 type");
        else if (half.empty()) why("FP8 matrices: no FP16 matrices of 16x16x16 beside them");      // activations are loaded and stored through those
        else if (listed(16, e4, f32)) add(Path::matrix8, {"e16_", half}, "matrices of 16x16x16");
        // NVIDIA's shape, for checking the FP8 types here; its FP16 loads of 16x32 are not among the shapes the driver lists, which the
        // validation layer says and the driver runs. An NVIDIA card has the CUDA engine in the product.
        else if (listed(32, e4, f32)) add(Path::matrix8, {"e32_", half}, "matrices of 16x16x32");
        else why("FP8 matrices: neither 16x16x16 nor 16x16x32 E4M3 with an FP32 sum is listed");
    }
    if (want == "matrix8-emulated") {
        if (half.empty() || !c.float8) why("needs FP16 matrices and the FP8 type");
        else add(Path::matrix8, {"q16_", half}, "emulated: FP16 matrices with rounded operands");
    }
    if (want.empty() || want == "matrix16") {
        if (!whole.empty()) why("FP16 matrices: " + whole);
        else if (half.empty()) why("FP16 matrices: 16x16x16 is not listed");
        else add(Path::matrix16, {half}, "matrices of 16x16x16");
    }
    if (want.empty() || want == "plain") add(Path::generic, {}, "");
    if (out.empty()) throw std::runtime_error("this device cannot run the path NR_VK_PATH names: " + reasons);
    for (auto& item : out) {
        item.half = text("NR_RESOLUTION") == "half";
        item.keep_edges = item.path == Path::matrix8 && text("NR_VK_EDGES") == "fp16";
        if (item.keep_edges) item.tag += ", 32-channel blocks in FP16";
        item.profile = !profile.empty() && profile != "0";
        // The plain shaders run at any size: one the card does not have is not asked for.
        if (item.path == Path::generic && (lanes < c.subgroup_min || lanes > c.subgroup_max || !c.subgroup_control)) continue;
        if (!subgroup.empty() || (item.path != Path::generic && usual != c.subgroup)) item.subgroup = lanes;
    }
    return out;
}

std::shared_ptr<Device> open_device(const uint8_t* luid) {
    static std::mutex lock;
    static std::map<std::string, std::weak_ptr<Device>> open;
    std::lock_guard<std::mutex> hold(lock);
    const std::string key = luid ? std::string(reinterpret_cast<const char*>(luid), 8) : std::string();
    if (auto known = open[key].lock()) return known;
    auto made = std::make_shared<Device>(luid);
    open[key] = made;
    return made;
}

namespace {
// Two frames of a built-in picture, the second with motion, through a small network on a path.
std::vector<uint32_t> small_run(const std::shared_ptr<Device>& device, const wchar_t* weights, Options options, bool* finite) {
    constexpr uint32_t n = 192;
    options.half = options.profile = false;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    Buffer in, out, motion;
    in.create(*device, n * n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
    out.create(*device, n * n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    motion.create(*device, 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
    Network network(device, weights, n, n, options);
    network.bind({in.buffer, out.buffer, motion.buffer, false, {}, {}});
    const float still[2] = {0.0f, 0.0f};
    std::memcpy(motion.mapped, still, 8);
    std::vector<uint32_t> result;
    for (uint32_t frame = 0; frame < 2; ++frame) {
        auto* p = static_cast<uint32_t*>(in.mapped);
        for (uint32_t y = 0; y < n; ++y) for (uint32_t x = 0; x < n; ++x) {
            // Gradients, edges and a little texture: what a picture has.
            const uint32_t u = x + 3 * frame, block = ((u / 24) ^ (y / 32)) & 1, grain = (u * 7 + y * 13) % 11;
            p[y * n + x] = (40 + u / 2 + block * 60 + grain) | (30 + y / 2 + block * 40 + grain) << 8 | (70 + (u + y) / 4 + grain * 2) << 16 | 255u << 24;
        }
        FrameIn f;
        f.reset = frame == 0; f.motion = frame == 1;
        f.in_pitch = f.out_pitch = n * 4;
        f.motion_w = f.motion_h = 1; f.motion_pitch = 8;
        network.submit(f, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0);
        network.finish();
        const auto* o = static_cast<const uint32_t*>(out.mapped);
        result.insert(result.end(), o, o + n * n);
    }
    *finite = network.history_is_finite();
    return result;
}

// A matrix path is taken only when it gives the picture of the plain shaders: the matrix shaders ask much more of a driver's
// compiler, and one that gets them wrong gives a wrong picture, not an error. Once per process, card and path. NR_VK_CHECK=0: no check.
void compare_with_plain(const std::shared_ptr<Device>& device, const wchar_t* weights, const Options& options, std::string& log) {
    const char* off = std::getenv("NR_VK_CHECK");
    if (options.path == Path::generic || (off && *off == '0')) return;
    static std::mutex lock;
    static std::map<std::string, std::string> known;       // what was found: empty, fine
    std::lock_guard<std::mutex> hold(lock);
    std::string key(reinterpret_cast<const char*>(device->caps.uuid), 16);
    for (const auto& f : options.families) key += f;
    key += std::to_string(options.subgroup) + (options.keep_edges ? "e" : "");
    auto found = known.find(key);
    if (found == known.end()) {
        Options plain;
        bool ok = false, plain_ok = false;
        const auto a = small_run(device, weights, options, &ok), b = small_run(device, weights, plain, &plain_ok);
        double sum = 0;
        int most = 0;
        for (size_t i = 0; i < a.size(); ++i) for (int c = 0; c < 24; c += 8) {
            const int d = int(a[i] >> c & 255) - int(b[i] >> c & 255);
            sum += double(d) * d;
            most = std::max(most, std::abs(d));
        }
        // NR_VK_FAULT=<family>, for tests: that family's picture is taken for wrong.
        const char* fault = std::getenv("NR_VK_FAULT");
        if (fault && options.families[0] == fault) sum += 1e9 * double(a.size());
        const double mse = sum / (double(a.size()) * 3 * 65025);
        // FP8 is 1e-4 from FP16 on pictures; the gate calls 2e-3 broken (docs/quality-gate.md). FP16 against FP16 is 1e-6.
        const double limit = options.path == Path::matrix8 ? 2e-3 : 1e-4;
        char text[160];
        std::snprintf(text, sizeof(text), "against the plain shaders on a test picture: MSE %.1e, at most %d codes%s", mse, most, ok ? "" : ", history not finite");
        log += std::string("self-check ") + text + "\n";
        found = known.emplace(key, mse <= limit && ok ? "" : std::string("this path gives a wrong picture on this driver, ") + text).first;
    }
    if (!found->second.empty()) throw std::runtime_error(found->second);
}
}   // namespace

std::unique_ptr<Network> make_network(std::shared_ptr<Device> device, const wchar_t* weights, uint32_t width, uint32_t height, std::string& log) {
    std::string reasons, last;
    const auto list = choices(device->caps, reasons);
    if (!reasons.empty()) log += "left out: " + reasons + "\n";
    for (const auto& options : list) {
        try {
            compare_with_plain(device, weights, options, log);
            auto network = std::make_unique<Network>(device, weights, width, height, options);
            log += "path: " + network->path_text() + "\n" + network->statistics();
            if (network->rounded_weights()) log += "weights not on the E4M3 grid, rounded: " + std::to_string(network->rounded_weights()) + "\n";
            return network;
        } catch (const std::exception& error) {
            last = error.what();
            log += "a path failed: " + last + "\n";
        }
    }
    throw std::runtime_error(last);
}

}   // namespace nrvk
