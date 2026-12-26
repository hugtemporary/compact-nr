// One neural-rendering feature: what NVSDK_NGX_D3D12_CreateFeature hands back.
#pragma once
#include "common.h"
#include <wrl/client.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

using Microsoft::WRL::ComPtr;
class SelfTune;   // selftune.h: a search of the plan while frames run (NR_SELFTUNE)

// The look controls of the original DLL as a host sends them. NR_NGX_CONTROLS=1: each one that is given, and whose
// CompactNR.* counterpart is not, sets the engine's parameter, every frame. Otherwise they are only written to the log.
struct HostControls {
    enum { STYLE, TONE, STRUCTURE, SKIN, AUTO_MASK, COUNT };
    uint32_t given = 0, bad = 0;   // one bit each: there; there and not finite (taken as not given)
    uint32_t beaten = 0;           // given, and so is the CompactNR.* counterpart, which wins
    float value[COUNT] = {};       // as sent
};

struct Inputs {
    ID3D12Resource* color = nullptr;
    ID3D12Resource* output = nullptr;
    ID3D12Resource* mvec = nullptr;
    ID3D12CommandQueue* queue = nullptr;
    DXGI_FORMAT color_view = DXGI_FORMAT_UNKNOWN, output_view = DXGI_FORMAT_UNKNOWN, mv_view = DXGI_FORMAT_UNKNOWN;
    uint32_t encoding = 0, out_encoding = 0;
    uint32_t color_base[2] = {0, 0}, out_base[2] = {0, 0}, mv_base[2] = {0, 0};
    uint32_t mv_width = 0, mv_height = 0;
    bool has_mv = false, reset = false, enabled = true;
    float scale_x = 0, scale_y = 0;  // current-to-previous UV per vector unit (nr.h)
    float intensity = 1.0f;          // the engine's scale, 0 to 2
    bool has_model = false;          // any CompactNR.* parameter given
    ModelParams model{};
    bool pass_only = false;          // this frame goes to the output as it came (the network is not for it)
};

class Feature {
public:
    NVSDK_NGX_Handle handle{};  // first member: the pointer the host holds

    static Feature* create(ID3D12Device* device, uint32_t width, uint32_t height, NgxResult* result);
    ~Feature();
    NgxResult evaluate(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Parameter* params);

    uint32_t width = 0, height = 0;

    // What a host can read back (INTEGRATION I19): written into `params` behind CreateFeature and every EvaluateFeature.
    //   CompactNR.Running         1: frames go through the network; 0: Output is the Color it was given
    //   CompactNR.Path            what the network runs on: 1 FP8, 2 FP16, 0 nothing (the engine could not be made, a frame
    //                             failed, or the engine's own chain, NR_FALLBACK, ended in a copy), -1 an engine that does
    //                             not say (one of before nr_d3d12_path)
    //   CompactNR.HalfResolution  1: the network runs at half resolution (NR_RESOLUTION=half, or a rung of NR_FALLBACK=2)
    // NR_NGX_REPORT=0: nothing is written.
    void report(const NVSDK_NGX_Parameter* params);

private:
    enum Rung { RUNG_UNKNOWN = -1, RUNG_NONE = 0, RUNG_FP8 = 1, RUNG_FP16 = 2 };
    enum { SLOTS = 3, RING = 64, TABLE = 7 };
    enum SlotState { FREE, RECORDED, DONE };
    struct Slot {
        ComPtr<ID3D12Resource> in, mv, out;
        SlotState state = FREE;
        uint64_t pinned_until = 0;  // marker of the last host list that reads this slot's result
    };
    struct Job {
        int slot;
        uint64_t marker;
        bool reset, has_mv;
        uint32_t mv_width, mv_height;
        float scale_x, scale_y, intensity;
        bool has_model;
        ModelParams model;
    };
    struct SyncPair {
        ComPtr<ID3D12CommandAllocator> alloc_a, alloc_b;
        ComPtr<ID3D12GraphicsCommandList> list_a, list_b;
        uint64_t last = 0;
    };

    Feature() = default;
    bool build(ID3D12Device* device, uint32_t w, uint32_t h, NgxResult* result);
    bool make_engine(NgxResult* result, std::string* why);
    void release_engine();
    NgxResult evaluate_frame(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Parameter* params, bool pass_only);
    bool read_inputs(const NVSDK_NGX_Parameter* params, Inputs& in, NgxResult* result);
    D3D12_GPU_DESCRIPTOR_HANDLE write_table(uint64_t entry, const Inputs& in, int capture, int shown);
    void record_encode(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE table, const Inputs& in, int slot);
    void record_resolve(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE table, const Inputs& in,
                        int shown, uint32_t mode);
    NgxResult evaluate_list(ID3D12GraphicsCommandList* list, const Inputs& in);
    NgxResult evaluate_sync(const Inputs& in);
    bool run_network(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list_a, int slot, bool has_mv,
                     uint32_t mvw, uint32_t mvh, bool reset, float sx, float sy, float intensity, const ModelParams* model);
    bool run_network_calls(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list_a, bool* closed, int slot, bool has_mv,
                           uint32_t mvw, uint32_t mvh, bool reset, float sx, float sy, float intensity, const ModelParams* model);
    void worker_main();
    int worker_job(const Job& job, HANDLE timer, double* ms);
    void watch(uint64_t serial);
    void watchdog_main();
    uint64_t marker_seen() const;
    void fail(const char* what);
    void read_controls(const NVSDK_NGX_Parameter* params, uint32_t compact, Inputs& in);
    void log_controls(const HostControls& now, bool act, const ModelParams& model);
    void read_path();   // asks the engine which path it runs; on the thread that enqueues

    const EngineApi* api = nullptr;
    void* bridge = nullptr;
    SelfTune* tune = nullptr;   // null unless NR_SELFTUNE=1; ended ahead of the engine
    // A structured exception came out of the engine: it is not called again, not even to release it.
    std::atomic<bool> poisoned{false};
    // The engine never signalled its output fence for a frame it was handed: the fence was signalled from here.
    std::atomic<bool> stalled{false};
    // The engine's path (nr_d3d12_path), read behind its creation and behind every frame handed to it.
    std::atomic<int> rung{RUNG_NONE};
    std::atomic<bool> half{false};
    // The engine's chain ended in a copy of the input: the network does not run, and the frames are passed through here
    // (same frame, also in list mode) instead of being handed to an engine that copies them.
    std::atomic<bool> copying{false};
    std::string path_text;                            // read_path's alone
    ComPtr<ID3D12Device> device;
    ID3D12Fence* in_fence = nullptr;   // borrowed from the adapter
    ID3D12Fence* out_fence = nullptr;  // borrowed from the adapter
    uint64_t bridge_serial = 0;

    // The passes recorded into the host's list.
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pso_encode, pso_resolve;
    ComPtr<ID3D12DescriptorHeap> heap;
    uint32_t descriptor_step = 0;
    ComPtr<ID3D12Resource> marker_upload, marker_readback;
    uint64_t* marker_values = nullptr;
    const volatile uint64_t* marker_now = nullptr;

    Slot slots[SLOTS];
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<Job> jobs;
    bool running_job = false;
    int newest = -1;
    uint64_t evaluations = 0;
    bool gap = true;  // the next frame given to the network starts its history anew
    std::atomic<bool> failed{false};
    std::atomic<bool> stop{false};
    int mode = 0;  // 0 undecided, 1 list (one frame late), 2 queue (same frame)
    bool said_first = false, said_format = false, said_stale = false, said_model = false, said_pass = false;
    HostControls logged_controls;      // log_controls' alone
    double logged_controls_ms = 0, asked_controls_ms = 0;
    int logged_controls_lines = 0;
    uint64_t done_jobs = 0, dropped = 0, shown_fresh = 0, shown_passthrough = 0;
    double job_ms_sum = 0;

    // The worker's own queue (list mode).
    std::thread worker;
    ComPtr<ID3D12CommandQueue> own_queue;
    ComPtr<ID3D12CommandAllocator> alloc_a, alloc_b;
    ComPtr<ID3D12GraphicsCommandList> list_a, list_b;
    ComPtr<ID3D12Fence> own_fence;
    HANDLE own_event = nullptr;
    uint64_t own_serial = 0;

    // Queue mode.
    SyncPair sync[4];
    ComPtr<ID3D12Fence> sync_fence;
    uint64_t sync_serial = 0;
    ComPtr<ID3D12CommandQueue> sync_queue;

    // Queue mode's watchdog: the host's queue waits for the engine's output fence. If the engine never signals
    // it, the watchdog does after NR_NGX_WATCHDOG_MS (10000; 0: no watchdog), so the host's queue goes on.
    std::thread watchdog;
    std::mutex watch_mutex;
    std::condition_variable watch_wake;
    uint64_t watch_serial = 0;   // the newest frame the host's queue waits for; 0: none
    HANDLE watch_event = nullptr;
};

// Tunables from the environment (read once).
float env_float(const wchar_t* name, float fallback);
bool env_on(const wchar_t* name);
