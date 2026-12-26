#include "api.h"

#include <cstdio>
#include <cstring>

#include "backend.h"

using namespace nrvk;

namespace {
thread_local std::string last_error, last_text;

template <class F> int attempt(F&& run) noexcept {
    try { last_error.clear(); run(); return 0; }
    catch (const std::exception& e) { last_error = e.what(); }
    catch (...) { last_error = "unknown failure of the Vulkan backend"; }
    return 1;
}

struct Session {
    std::shared_ptr<Device> device;
    Buffer input, output, motion;
    std::unique_ptr<Network> network;     // released first: it uses the buffers
    uint32_t width = 0, height = 0, guide_width = 0, guide_height = 0;
    FrameIn last;
    std::string log;
};

uint32_t give(const std::string& text, char* to, uint32_t size) {
    if (to && size) {
        const size_t n = text.size() < size - 1 ? text.size() : size - 1;
        std::memcpy(to, text.data(), n);
        to[n] = 0;
    }
    return uint32_t(text.size()) + 1;
}
}   // namespace

const char* nr_vk_error(void) { return last_error.c_str(); }

int nr_vk_create(const wchar_t* weights, uint32_t width, uint32_t height, uint32_t guide_width, uint32_t guide_height, void** engine) {
    if (engine) *engine = nullptr;
    return attempt([&] {
        if (!weights || !engine || !width || !height || !guide_width || !guide_height) throw std::runtime_error("invalid arguments");
        auto s = std::make_unique<Session>();
        s->device = open_device(nullptr);
        s->width = width; s->height = height; s->guide_width = guide_width; s->guide_height = guide_height;
        const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        // The card reads and writes these on every pixel: where it has memory of its own that the host can see, they go there.
        s->input.create(*s->device, VkDeviceSize(width) * height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        s->motion.create(*s->device, VkDeviceSize(guide_width) * guide_height * 8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        s->output.create(*s->device, VkDeviceSize(width) * height * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        s->network = make_network(s->device, weights, width, height, s->log);
        s->network->bind({s->input.buffer, s->output.buffer, s->motion.buffer, false, {}, {}});
        *engine = s.release();
    });
}

void nr_vk_destroy(void* engine) { attempt([&] { delete static_cast<Session*>(engine); }); }

int nr_vk_frame(void* engine, NrVkFrame* f) {
    return attempt([&] {
        if (!engine || !f || f->size != sizeof(NrVkFrame) || !f->input_rgba8) throw std::runtime_error("invalid frame");
        auto& s = *static_cast<Session*>(engine);
        const size_t picture = size_t(s.width) * s.height * 4;
        FrameIn in;
        in.reset = f->flags & NR_RESET;
        in.motion = f->flags & NR_MOTION;
        in.in_pitch = in.out_pitch = s.width * 4;
        if (f->flags & NR_INTENSITY) in.intensity = f->intensity;
        if (in.motion) {
            if (!f->motion_xy || f->motion_width > s.guide_width || f->motion_height > s.guide_height) throw std::runtime_error("invalid motion field");
            in.motion_w = f->motion_width; in.motion_h = f->motion_height; in.motion_pitch = f->motion_width * 8;
            in.scale_x = f->motion_scale_x; in.scale_y = f->motion_scale_y;
            std::memcpy(s.motion.mapped, f->motion_xy, size_t(f->motion_width) * f->motion_height * 8);
        }
        std::memcpy(s.input.mapped, f->input_rgba8, picture);
        s.network->submit(in, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0);
        s.network->finish();
        s.last = in;
        double sum = 0; uint32_t count = 0;
        if (s.network->take_times(&sum, &count) && count) f->gpu_ms = float(sum / count);
        if (f->output_rgba8) std::memcpy(f->output_rgba8, s.output.mapped, picture);
    });
}

int nr_vk_set_params(void* engine, const NrParams* params) {
    return attempt([&] { if (!engine) throw std::runtime_error("no engine"); static_cast<Session*>(engine)->network->set_params(params); });
}

int nr_vk_bench(void* engine, uint32_t frames, float* gpu_ms) {
    return attempt([&] {
        if (!engine || !gpu_ms) throw std::runtime_error("invalid arguments");
        auto& s = *static_cast<Session*>(engine);
        FrameIn in = s.last;
        if (!in.in_pitch) throw std::runtime_error("run a frame first");
        in.reset = false;
        double sum = 0; uint32_t count = 0;
        for (uint32_t i = 0; i < frames; ++i) {
            s.network->submit(in, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, 0);
            s.network->finish();
            s.network->take_times(&sum, &count);
            gpu_ms[i] = count ? float(sum / count) : 0.0f;
        }
    });
}

const char* nr_vk_path(void* engine) {
    last_text = engine ? static_cast<Session*>(engine)->network->path_text() : "";
    return last_text.c_str();
}

int nr_vk_history_ok(void* engine) {
    int ok = 0;
    attempt([&] { ok = engine && static_cast<Session*>(engine)->network->history_is_finite(); });
    return ok;
}

uint32_t nr_vk_profile(void* engine, char* text, uint32_t size) {
    std::string out;
    attempt([&] {
        char line[256];
        for (const auto& p : static_cast<Session*>(engine)->network->profile()) { std::snprintf(line, sizeof(line), "%s\t%.4f\n", p.name.c_str(), p.ms); out += line; }
    });
    return give(out, text, size);
}

uint32_t nr_vk_report(char* text, uint32_t size) {
    std::string out, problem;
    int i = 0;
    for (const auto& c : survey(problem)) out += "[" + std::to_string(i++) + "]\n" + describe(c);
    if (!problem.empty()) out += "problem: " + problem + "\n";
    return give(out, text, size);
}

uint32_t nr_vk_log(void* engine, char* text, uint32_t size) { return give(engine ? static_cast<Session*>(engine)->log : "", text, size); }

uint32_t nr_vk_validation(void) { return validation_messages(); }
