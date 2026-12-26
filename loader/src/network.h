// The network in the host's frame: the motion vectors taken where the host calls its upscaler, the finished picture
// re-rendered in place on the host's own queue, right before the list that shows it. Same frame, before the interface.
#pragma once
#include <windows.h>
#include <d3d12.h>
#include <stdint.h>

namespace network {
// How a texture stands when it is handed over: a layout of the enhanced barriers, a state of the older ones, or not known
// but readable by a copy (the host copies from it on the spot without a barrier).
struct Standing { enum Kind { UNKNOWN, LAYOUT, STATE } kind = UNKNOWN; uint32_t value = 0; };

struct Vectors {
    ID3D12Resource* texture = nullptr;
    Standing standing;
    float scale_x = 1, scale_y = 1;    // as NGX takes them: a texel times this is pixels of the render size, to where it was
    uint32_t render_w = 0, render_h = 0;
    bool reset = false;
};

void open(HMODULE self);
// The DLL with the network: compact-nr.dll beside this file, else one under NVIDIA's name for the feature, nvngx_dlssnr.dll.
// The folder ends in a backslash; the engine writes its log there.
const wchar_t* engine_folder();
const wchar_t* engine_name();
// While the host records its upscaler's call: a copy of the vectors is recorded into the same list.
void take_vectors(ID3D12GraphicsCommandList* list, const Vectors& v);
// The host submits lists: which of them carry vectors. Before the submission, on its thread.
void submitted(ID3D12CommandQueue* queue, UINT count, ID3D12CommandList* const* lists);
// The host is about to submit the list that shows `picture`. `submit` is the queue's own ExecuteCommandLists.
typedef void(STDMETHODCALLTYPE* Submit)(ID3D12CommandQueue*, UINT, ID3D12CommandList* const*);
void before_shown(ID3D12CommandQueue* queue, ID3D12Resource* picture, Standing standing, Submit submit);

struct Status {
    enum State { WAITING, CREATING, RUNNING, OFF, FAILED, NO_ROOM } state = WAITING;   // NO_ROOM: the card's memory is full
    char path[64] = "";          // what the engine runs on, in its own words
    char why[200] = "";          // why it failed or stands aside
    float ms = 0;                // the network's mean time on the card over the last frames
    uint64_t frames = 0, skipped = 0, resets = 0;
    uint32_t width = 0, height = 0;
};
Status status();
}
