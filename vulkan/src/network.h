// The compact network on Vulkan: weights, the list of passes, memory, and the submission of a frame.
// The passes are recorded once; a frame sends a few hundred bytes ahead of them (FrameData, and the merge gains when they changed).
#pragma once
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../native/nr.h"
#include "vk.h"
#include "weights.h"

namespace nrvk {

enum class Path { generic, matrix16, matrix8 };   // plain FP16, FP16 cooperative matrices, FP8 cooperative matrices

struct Options {
    Path path = Path::generic;
    uint32_t subgroup = 0;       // required subgroup size, 0: the driver's choice
    std::vector<std::string> families{"g_"};   // prefixes of vulkan/shaders.py, in the order a shader is looked for
    bool keep_edges = false;     // FP8 paths: the six 32-channel blocks in FP16 (NR_VK_EDGES=fp16)
    bool half = false;           // the network on a picture of half the size (NR_RESOLUTION=half, native/halfres.cuh)
    bool profile = false;        // a timestamp behind every pass
    std::string tag;             // the matrices, for the path's text
};

struct Geometry { uint32_t w = 0, h = 0, pw = 0, ph = 0; };
Geometry working_extent(uint32_t w, uint32_t h);   // MODEL M5

struct FrameData {               // vulkan/shaders/frame.glsl
    uint32_t w, h, pw, ph, in_pitch, out_pitch, motion_w, motion_h, motion_pitch, motion_half, seed, use_history;
    float scale_x, scale_y, residual_scale, blend_cap, lanes[6], noise, pad0;
    uint32_t nw, nh, pad1, pad2;
};
static_assert(sizeof(FrameData) == 112, "frame.glsl");

struct FrameIn {
    bool reset = false, motion = false, motion_half = false;
    uint32_t in_pitch = 0, out_pitch = 0, motion_w = 0, motion_h = 0, motion_pitch = 0;   // bytes
    float scale_x = 0, scale_y = 0;
    float intensity = 1.0f;
};

struct Io {
    VkBuffer input, output, motion;
    bool external;                                    // the buffers belong to another API between the frames
    std::function<void(VkCommandBuffer)> before, after;   // commands ahead of and behind a frame (copies from and to shared textures)
};

struct PassTime { std::string name; double ms; };

class Network {
public:
    Network(std::shared_ptr<Device> device, const wchar_t* weights, uint32_t width, uint32_t height, const Options& options);
    ~Network();
    void bind(const Io& io);                          // once, before the first frame: writes the descriptors and records
    void set_params(const NrParams* params);          // nr.h
    // Submits one frame; returns at once unless `slots` frames are still on their way. The semaphores are timelines, or null.
    void submit(const FrameIn& frame, VkSemaphore wait, uint64_t wait_value, VkSemaphore signal, uint64_t signal_value);
    void finish();                                    // waits until everything submitted is done
    bool take_times(double* sum_ms, uint32_t* count); // of the frames finished since the last call
    std::vector<PassTime> profile();                  // after finish(), with Options::profile: the last frame's passes
    const std::string& statistics() const { return statistics_; }   // NR_VK_STATS=1: a line per shader
    const std::string& path_text() const { return text_; }
    const Geometry& geometry() const { return g_; }
    uint64_t rounded_weights() const { return rounded_; }     // FP8: values that were not on the grid
    uint64_t memory_used() const { return weight_buffer_.size + pool_.size; }
    bool history_is_finite();                         // reads the history back (tests)

private:
    struct Tensor { VkDeviceSize size = 0, offset = 0; int first = 1 << 30, last = -1; bool keep = false; };
    struct Binding { uint32_t slot; int tensor; };    // tensor < 0: input, output, motion (-1, -2, -3)
    struct Pass {
        std::string name, shader;
        uint32_t groups[3];
        std::vector<Binding> bindings;
        std::vector<uint32_t> push;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };
    struct Slot { VkCommandBuffer begin = VK_NULL_HANDLE, end = VK_NULL_HANDLE; uint64_t value = 0; bool timed = false; };
    struct Gain { uint32_t at; std::vector<uint16_t> values; float factor = 1.0f; };   // the merge gains, rewritten by apply_params

    struct Level { uint32_t w, h, bw, rows, c; };

    // building
    uint32_t put(const std::vector<uint16_t>& values);                                       // into the weight image; offset in groups of four
    // How the family that has a shader wants its weights: rows of 32 outputs (plain shaders, inner 0), or fragments of
    // 16 outputs x `inner`, FP16 or (bytes) E4M3.
    struct Form { std::string shader; uint32_t inner = 0; bool bytes = false; bool matrix() const { return inner != 0; } };
    struct Weights { uint32_t at = 0; float scale = 1.0f; };   // `at` in groups of eight bytes; a value is stored / scale
    Form form(const std::string& shader) const;
    Weights linear(const Form& form, const std::string& name, uint32_t n, uint32_t k, uint32_t parts = 1, bool heads_first = false);
    uint32_t gain(const Form& form, const std::string& name, uint32_t c);   // plain: as it is; matrix: 16 equal rows
    uint32_t vector(const std::string& name, uint32_t c);
    struct Gemm { const Level* to = nullptr; uint32_t source_blocks = 0; float qscale = 1.0f; bool heads_first = false; int residual = -1; std::string gain; };
    void gemm(const std::string& label, const std::string& kind, uint32_t rows, uint32_t n, uint32_t k, int in, int out, const std::string& weights, const Gemm& more);
    void gemm(const std::string& label, const std::string& kind, uint32_t rows, uint32_t n, uint32_t k, int in, int out, const std::string& weights) { gemm(label, kind, rows, n, k, in, out, weights, Gemm()); }
    uint32_t depthwise(const std::string& name, uint32_t c);
    int tensor(VkDeviceSize bytes, bool keep = false);
    void pass(const std::string& name, const std::string& shader, uint32_t gx, uint32_t gy, uint32_t gz, std::vector<Binding> bindings, std::vector<uint32_t> push);
    void rows_pass(const std::string& name, const Form& form, uint32_t rows, uint32_t gy, std::vector<Binding> bindings, std::vector<uint32_t> push);
    void build();
    int block32(const std::string& name, const std::string& mode, uint32_t level, int in, int skip, const std::string& skip_gain, const std::string& low_gain, bool last);
    int feed_forward(const std::string& name, uint32_t level, int x);
    int block(const std::string& name, uint32_t level, int x, int phase);
    int bottleneck(const std::string& name, int x);
    void place();
    void pipelines();
    void upload(const std::vector<uint8_t>& image);
    void record();
    VkCommandBuffer command();
    void apply_params(VkCommandBuffer cmd);
    void barrier(VkCommandBuffer cmd, VkPipelineStageFlags from, VkAccessFlags did, VkPipelineStageFlags to, VkAccessFlags will);
    void collect();

    std::shared_ptr<Device> device_;
    Options options_;
    Geometry g_;                                      // the network's
    uint32_t width_ = 0, height_ = 0;                 // the picture's
    Model model_;
    std::string text_, statistics_;
    std::vector<uint8_t> image_;                      // the weights as the shaders read them, until uploaded
    std::vector<Level> levels_;
    std::vector<Tensor> tensors_;
    std::vector<Pass> passes_;
    std::map<std::string, VkPipeline> pipelines_;
    std::map<std::string, Gain> gains_;
    int history_ = 0, warped_ = 0, dummy_ = 0;
    Buffer weight_buffer_, pool_, frame_buffer_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptors_ = VK_NULL_HANDLE;
    VkCommandPool commands_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    VkCommandBuffer main_ = VK_NULL_HANDLE;
    VkSemaphore done_ = VK_NULL_HANDLE;
    Io io_{};
    static constexpr uint32_t slots = 3;
    Slot ring_[slots];
    uint64_t submitted_ = 0;
    double time_sum_ = 0; uint32_t time_count_ = 0;
    uint32_t seed_ = 0;
    bool history_valid_ = false;
    NrParams defaults_{}, params_{};
    float lanes_[6]{};
    float cap_ = 0, cap_default_ = 0;
    bool params_changed_ = false;
    uint64_t rounded_ = 0;
    void destroy();
};

}   // namespace nrvk
