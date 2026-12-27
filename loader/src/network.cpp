#include "network.h"
#include "diag.h"
#include "log.h"
#include "settings.h"
#include "../../native/nr.h"
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string.h>
#include <stdio.h>

using Microsoft::WRL::ComPtr;

namespace network {
namespace {
struct Api {
    int(__cdecl* create)(const wchar_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void**) = nullptr;
    void(__cdecl* destroy)(void*) = nullptr;
    void*(__cdecl* input_fence)(void*) = nullptr;
    void*(__cdecl* output_fence)(void*) = nullptr;
    int(__cdecl* copies_in)(void*, void*, void*, void*, uint32_t, uint32_t) = nullptr;
    int(__cdecl* copy_out)(void*, void*, void*, uint32_t) = nullptr;
    int(__cdecl* enqueue)(void*, uint64_t, uint32_t, float, float) = nullptr;
    void(__cdecl* set_intensity)(void*, float) = nullptr;
    int(__cdecl* set_params)(void*, const NrParams*) = nullptr;
    int(__cdecl* engine_time)(void*, float*, uint32_t*) = nullptr;
    const char*(__cdecl* path)(void*) = nullptr;
    void*(__cdecl* buffer)(void*, uint32_t, uint32_t*) = nullptr;
    const char*(__cdecl* error)() = nullptr;
    void(__cdecl* set_reuse)(int) = nullptr;   // nr_set_reuse; an engine without it has no faster mode
} api;

enum { SLOTS = 4, VECTORS = 6 };
struct Slot {
    ComPtr<ID3D12CommandAllocator> alloc[2];
    ComPtr<ID3D12GraphicsCommandList> list[2];
    ComPtr<ID3D12GraphicsCommandList7> list7[2];
    uint64_t used = 0;    // the value of `ours` behind its last use
};
struct Kept {             // a copy of one frame's vectors
    ComPtr<ID3D12Resource> texture;
    uint64_t used = 0;
    void* list = nullptr;  // the host's list it is recorded in, until that one is submitted
    Vectors v;
};

std::mutex lock;
wchar_t folder[MAX_PATH * 2] = L"";      // the engine's
bool other_name = false;
ComPtr<ID3D12Device> device;
void* bridge = nullptr;
ID3D12Fence *ready = nullptr, *done = nullptr;   // the engine's, borrowed
ComPtr<ID3D12Fence> ours;
uint64_t serial = 0, ours_value = 0;
Slot slots[SLOTS];
Kept kept[VECTORS];
int newest = -1;                 // the newest submitted vectors not used by a picture yet
unsigned kept_next = 0;
uint32_t made_w = 0, made_h = 0, made_vw = 0, made_vh = 0;
bool history = false, said_format = false, ever_vectors = false;
uint64_t told = 0;
ULONGLONG look_again = 0;        // NO_ROOM: when to look at the card's memory next
ULONGLONG patience = 5000;       // and how long after the next engine that finds no room: longer each time
Status now_status;
std::atomic<uint64_t> waiting_for{0};
std::atomic<ULONGLONG> waiting_since{0};

void fail(const char* format, const char* detail) {
    _snprintf_s(now_status.why, _TRUNCATE, format, detail ? detail : "");
    now_status.state = Status::FAILED;
    const HRESULT card = device ? device->GetDeviceRemovedReason() : S_OK;
    logfile::line("network: given up for this run: %s (device 0x%08lx)", now_status.why, card);
    diag::event("the network is given up for this run: %s (device 0x%08lx)", now_status.why, card);
}

D3D12_RESOURCE_BARRIER change(ID3D12Resource* r, UINT a, UINT b) {
    D3D12_RESOURCE_BARRIER t = {};
    t.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATES(a), D3D12_RESOURCE_STATES(b)};
    return t;
}

// The layouts a copy may read from (or write to) as they are.
bool holds(uint32_t layout, bool write) {
    if (layout == D3D12_BARRIER_LAYOUT_COMMON || layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON) return true;
    if (write) return layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST;
    return layout == D3D12_BARRIER_LAYOUT_GENERIC_READ || layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ ||
           layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE;
}

// Takes a texture of the host's from how it stands to readable (or writable) by a copy, and back.
bool move(ID3D12GraphicsCommandList* list, ID3D12GraphicsCommandList7* list7, ID3D12Resource* r, const Standing& s, bool write, bool back) {
    if (s.kind == Standing::UNKNOWN) return !write;
    if (s.kind == Standing::STATE) {
        const UINT want = write ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COPY_SOURCE;
        if (s.value == want) return true;
        if (!write && s.value && (s.value & want)) return true;   // a mix of read states that holds the copy's
        const auto t = back ? change(r, want, s.value) : change(r, s.value, want);
        list->ResourceBarrier(1, &t);
        return true;
    }
    if (!list7) return false;
    const UINT want = write ? D3D12_BARRIER_LAYOUT_COPY_DEST : D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    if (s.value == want || holds(s.value, write)) return true;
    D3D12_TEXTURE_BARRIER t = {};
    t.SyncBefore = t.SyncAfter = D3D12_BARRIER_SYNC_ALL;
    t.AccessBefore = t.AccessAfter = D3D12_BARRIER_ACCESS_COMMON;
    t.LayoutBefore = D3D12_BARRIER_LAYOUT(back ? want : s.value);
    t.LayoutAfter = D3D12_BARRIER_LAYOUT(back ? s.value : want);
    t.pResource = r;
    t.Subresources.IndexOrFirstMipLevel = 0xffffffff;
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &t;
    list7->Barrier(1, &g);
    return true;
}

bool load() {
    if (api.create) return true;
    wchar_t path[MAX_PATH * 2 + 40];
    swprintf_s(path, L"%s%s", folder, engine_name());
    HMODULE m = LoadLibraryExW(path, nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!m) {
        char b[64];
        sprintf_s(b, "Windows error %lu", GetLastError());
        fail("compact-nr.dll was not loaded (%s). It goes beside dlss5-loader.dll", b);
        return false;
    }
    Api a;
    bool all = true;
    auto take = [&](auto& f, const char* name) { f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(GetProcAddress(m, name)); if (!f) { all = false; logfile::line("network: the engine has no %s", name); } };
    take(a.destroy, "nr_d3d12_destroy"); take(a.input_fence, "nr_d3d12_input_fence"); take(a.output_fence, "nr_d3d12_output_fence");
    take(a.copies_in, "nr_d3d12_record_input_copies"); take(a.copy_out, "nr_d3d12_record_output_copy"); take(a.enqueue, "nr_d3d12_enqueue");
    take(a.set_intensity, "nr_d3d12_set_intensity"); take(a.set_params, "nr_d3d12_set_params"); take(a.engine_time, "nr_d3d12_engine_time");
    take(a.path, "nr_d3d12_path"); take(a.buffer, "nr_d3d12_buffer"); take(a.error, "nr_d3d12_error"); take(a.create, "nr_d3d12_create");
    if (!all) { fail("the engine beside this file is another version%s", ""); return false; }
    a.set_reuse = reinterpret_cast<decltype(a.set_reuse)>(GetProcAddress(m, "nr_set_reuse"));
    api = a;
    return true;
}

struct Want { ComPtr<ID3D12Device> device; uint32_t w, h, vw, vh; };

// The FP16 path on a card that has FP8 means that FP8 did not fit: the card is full then, FP16 takes 11 ms for 6, and the
// game itself is pushed into the PC's memory and falls to a few frames a second (seen with 113 MiB left). On a card without
// FP8, FP16 is its own path.
bool fp8_card() {
    static int known = -1;
    if (known >= 0) return known != 0;
    known = 0;
    HMODULE m = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);   // asked before the engine is loaded too; it stays
    if (auto init = m ? reinterpret_cast<int(__stdcall*)(unsigned)>(GetProcAddress(m, "cuInit")) : nullptr) init(0);
    auto count = m ? reinterpret_cast<int(__stdcall*)(int*)>(GetProcAddress(m, "cuDeviceGetCount")) : nullptr;
    auto attribute = m ? reinterpret_cast<int(__stdcall*)(int*, int, int)>(GetProcAddress(m, "cuDeviceGetAttribute")) : nullptr;
    int n = 0;
    if (!count || !attribute || count(&n)) return false;
    for (int i = 0; i < n; ++i) {
        int major = 0, minor = 0;
        if (!attribute(&major, 75, i) && !attribute(&minor, 76, i) && major * 10 + minor >= 89) known = 1;   // compute capability 8.9
    }
    return known != 0;
}
// MB free on the card before an engine is made: what it takes at most while it is made, with the CUDA context and the shared pictures
// (measured at 1920x1080 and 2560x1440: 490 and 650 on the FP8 path, 625 and 910 on the FP16 one), and 200 for the game to go on. One made on a
// full card pushes the game's own memory out.
int needed(uint32_t w, uint32_t h) {
    const double size = (std::max)(1.0, double(w) * h / (1920.0 * 1080.0));
    return fp8_card() ? int(450 + 230 * size) : int(460 + 360 * size);
}
uint32_t last_w = 0, last_h = 0;   // of the picture an engine was last wanted for
bool did_not_fit(ID3D12Device* d) {
    const int left = diag::room(d);
    return left >= 0 && left < 200 && fp8_card();
}

// The engine is made on a thread of its own: it takes seconds, and the game goes on meanwhile.
DWORD WINAPI make(void* p) {
    Want* want = static_cast<Want*>(p);
    const ULONGLONG begun = GetTickCount64();
    void* made = nullptr;
    int failed = 1;
    if (load()) {
        wchar_t weights[MAX_PATH * 2 + 40];   // a file there wins; else the model inside the DLL
        swprintf_s(weights, L"%smodel_dwconv.fp16", folder);
        if (api.set_reuse) api.set_reuse(settings::now().v[settings::FAST] >= 0.5f);   // before the engine is made: then it can be switched
        failed = api.create(weights, want->device.Get(), want->w, want->h, want->vw, want->vh, &made);
    }
    ComPtr<ID3D12Fence> fence;
    if (!failed) want->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
    std::lock_guard<std::mutex> g(lock);
    if (now_status.state == Status::FAILED) { delete want; return 0; }
    if (failed || !made || !fence) fail("the engine was not made: %s", api.error ? api.error() : "");
    else if (!strncmp(api.path(made), "none", 4) || (!strncmp(api.path(made), "V2", 2) && did_not_fit(want->device.Get()))) {
        // The engine's chain ended in a copy of the picture, nearly always because the card's memory is full: such an engine
        // is of no use here. It goes, and another is made when there is room again.
        logfile::line("network: does not run: %s", api.path(made));
        diag::event("the network does not run: %s", api.path(made));
        api.destroy(made);
        strcpy_s(now_status.why, "the card's memory is full. Lower the DLSS mode or the textures");
        now_status.state = Status::NO_ROOM;
        look_again = GetTickCount64() + patience;
        patience = (std::min)(patience * 2, ULONGLONG(120000));
    } else {
        patience = 5000;
        bridge = made;
        ready = static_cast<ID3D12Fence*>(api.input_fence(made));
        done = static_cast<ID3D12Fence*>(api.output_fence(made));
        ours = fence;
        serial = ours_value = 0;
        for (Slot& s : slots) s.used = 0;
        for (Kept& k : kept) k.used = 0;
        made_w = want->w; made_h = want->h; made_vw = want->vw; made_vh = want->vh;
        history = false;
        told = 0;
        now_status.state = Status::RUNNING;
        now_status.width = made_w; now_status.height = made_h;
        strncpy_s(now_status.path, api.path(made), _TRUNCATE);
        diag::event("engine made for %ux%u, vectors up to %ux%u, in %llu ms; path: %s", made_w, made_h, made_vw, made_vh, GetTickCount64() - begun, now_status.path);
        logfile::line("network: engine made for %ux%u, vectors up to %ux%u, in %llu ms; path: %s", made_w, made_h, made_vw, made_vh, GetTickCount64() - begun, now_status.path);
    }
    delete want;
    return 0;
}

// The engine's fence never came: the host's queue stands and waits for it. It is signalled from here, once.
DWORD WINAPI watchdog(void*) {
    for (;;) {
        Sleep(250);
        const uint64_t v = waiting_for.load();
        const ULONGLONG since = waiting_since.load();
        if (!v || !since || GetTickCount64() - since < 3000) continue;
        std::lock_guard<std::mutex> g(lock);
        if (!done || waiting_for.load() != v) continue;
        if (done->GetCompletedValue() >= v) { waiting_since = 0; continue; }
        done->Signal(v);
        fail("the engine did not finish a frame within 3 s%s", "");
        return 0;
    }
}

bool ready_slot(Slot& s) {
    for (int i = 0; i < 2; ++i) {
        if (!s.alloc[i]) {
            if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&s.alloc[i]))) ||
                FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s.alloc[i].Get(), nullptr, IID_PPV_ARGS(&s.list[i])))) return false;
            s.list[i].As(&s.list7[i]);
        } else if (FAILED(s.alloc[i]->Reset()) || FAILED(s.list[i]->Reset(s.alloc[i].Get(), nullptr))) return false;
    }
    return true;
}

void tell_settings() {
    const uint64_t v = settings::version();
    if (v == told) return;
    told = v;
    const settings::Values s = settings::now();
    api.set_intensity(bridge, s.v[settings::INTENSITY]);
    static int fast_was = -1;
    if (const int fast = s.v[settings::FAST] >= 0.5f; fast != fast_was) {
        if (api.set_reuse) api.set_reuse(fast);
        diag::event("faster mode %s%s", fast ? "on" : "off", api.set_reuse ? "" : ": this engine has none");
        fast_was = fast;
    }
    NrParams p = {sizeof p};
    p.style = s.v[settings::STYLE]; p.tone = s.v[settings::TONE]; p.structure = s.v[settings::STRUCTURE];
    p.skin = settings::value(s, settings::SKIN);
    // The rest of NrParams is the engine's own and stays as the model was made (docs/DECISIONS.md D55).
    p.auto_mask = 1;
    p.noise = p.blend = p.main_gain = p.full_skip = 1;
    for (float& x : p.skip) x = 1;
    if (api.set_params(bridge, &p)) logfile::line("network: the engine refused the parameters: %s", api.error());
}
}

void open(HMODULE self) {
    const DWORD n = GetModuleFileNameW(self, folder, ARRAYSIZE(folder));
    wchar_t* cut = n && n < ARRAYSIZE(folder) ? wcsrchr(folder, L'\\') : nullptr;
    if (!cut || cut + 60 > folder + ARRAYSIZE(folder)) { folder[0] = 0; return; }
    wcscpy_s(cut + 1, 60, L"compact-nr.dll");
    other_name = GetFileAttributesW(folder) == INVALID_FILE_ATTRIBUTES;
    cut[1] = 0;
}

const wchar_t* engine_folder() { return folder; }
const wchar_t* engine_name() { return other_name ? L"nvngx_dlssnr.dll" : L"compact-nr.dll"; }

void take_vectors(ID3D12GraphicsCommandList* list, const Vectors& v) {
    if (!list || !v.texture) return;
    std::lock_guard<std::mutex> g(lock);
    if (now_status.state == Status::FAILED) return;
    const D3D12_RESOURCE_DESC d = v.texture->GetDesc();
    if (d.Format != DXGI_FORMAT_R16G16_FLOAT && d.Format != DXGI_FORMAT_R32G32_FLOAT) return;
    const uint64_t passed = ours ? ours->GetCompletedValue() : 0;
    // Any copy that no list holds and the card is done with, in turn: first one whose texture is right, so that only as many are made as
    // frames are under way, then an empty one, and one of another size last: the card may still be copying into that.
    auto rank = [&](const Kept& c) {
        if (!c.texture) return 1;
        const D3D12_RESOURCE_DESC has = c.texture->GetDesc();
        return has.Width == d.Width && has.Height == d.Height && has.Format == d.Format ? 0 : 2;
    };
    Kept* k = nullptr;
    for (int wanted = 0; wanted < 3 && !k; ++wanted)
        for (unsigned i = 0; i < VECTORS && !k; ++i) {
            const unsigned at = (kept_next + i) % VECTORS;
            if (int(at) != newest && !kept[at].list && kept[at].used <= passed && rank(kept[at]) == wanted) { k = &kept[at]; kept_next = at + 1; }
        }
    if (!k) { k = &kept[kept_next++ % VECTORS]; if (k->used > passed) return; }   // a list never submitted: its copy is taken over
    if (int(k - kept) == newest) newest = -1;
    if (k->texture) {
        const D3D12_RESOURCE_DESC had = k->texture->GetDesc();
        if (had.Width != d.Width || had.Height != d.Height || had.Format != d.Format) k->texture.Reset();
    }
    if (!k->texture) {
        ComPtr<ID3D12Device> own;
        if (FAILED(v.texture->GetDevice(IID_PPV_ARGS(&own)))) return;
        D3D12_HEAP_PROPERTIES h = {D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC t = {};
        t.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        t.Width = d.Width; t.Height = d.Height; t.DepthOrArraySize = 1; t.MipLevels = 1; t.Format = d.Format; t.SampleDesc.Count = 1;
        if (FAILED(own->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&k->texture)))) return;
    }
    ComPtr<ID3D12GraphicsCommandList7> list7;
    list->QueryInterface(IID_PPV_ARGS(&list7));
    if (!move(list, list7.Get(), v.texture, v.standing, false, false)) return;
    auto b = change(k->texture.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION from = {v.texture}, to = {k->texture.Get()};
    from.Type = to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    b = change(k->texture.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
    list->ResourceBarrier(1, &b);
    move(list, list7.Get(), v.texture, v.standing, false, true);
    k->list = list;
    k->v = v;
    ever_vectors = true;
}

void submitted(ID3D12CommandQueue*, UINT count, ID3D12CommandList* const* lists) {
    std::lock_guard<std::mutex> g(lock);
    for (UINT i = 0; i < count; ++i)
        for (Kept& k : kept)
            if (k.list && k.list == lists[i]) { k.list = nullptr; newest = int(&k - kept); }
}

void before_shown(ID3D12CommandQueue* queue, ID3D12Resource* picture, Standing standing, Submit submit) {
    std::lock_guard<std::mutex> g(lock);
    if (now_status.state == Status::FAILED || now_status.state == Status::CREATING || !folder[0]) return;
    const settings::Values set = settings::now();
    static ULONGLONG off_since = 0;
    if (set.v[settings::ON] < 0.5f) {
        history = false;
        newest = -1;
        if (now_status.state != Status::OFF) { now_status.state = Status::OFF; now_status.why[0] = 0; off_since = GetTickCount64(); }
        // Off for good and not for a comparison: the engine's memory, about 1 GB, goes back to the game.
        if (bridge && GetTickCount64() - off_since > 5000 && ours->GetCompletedValue() >= ours_value) {
            api.destroy(bridge);
            bridge = nullptr;
            made_w = 0;
            waiting_for = 0;
            diag::event("switched off: the engine's memory is given back");
        }
        return;
    }
    if (now_status.state == Status::OFF) now_status.state = bridge ? Status::RUNNING : Status::WAITING;
    if (now_status.state == Status::NO_ROOM) {
        history = false;
        newest = -1;
        now_status.skipped++;
        if (GetTickCount64() < look_again) return;
        look_again = GetTickCount64() + 5000;
        if (diag::room(device.Get()) < needed(last_w, last_h)) return;
        diag::event("room on the card again (%d MB): the engine is made anew", diag::room(device.Get()));
        now_status.state = Status::WAITING;
        return;
    }
    const D3D12_RESOURCE_DESC d = picture->GetDesc();
    if (d.Format < DXGI_FORMAT_R8G8B8A8_TYPELESS || d.Format > DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) {
        if (!said_format) { said_format = true; logfile::line("network: stands aside: the picture's format is %d, only 8-bit RGBA is taken (HDR output off?)", int(d.Format)); diag::event("stands aside: the picture's format is %d", int(d.Format)); }
        strcpy_s(now_status.why, "the game's picture is not 8-bit (HDR output?)");
        history = false;
        return;
    }
    const uint32_t w = uint32_t(d.Width), h = d.Height;
    // Without new vectors the title shows a menu or a loading screen (or its upscaler is not DLSS): its picture stays.
    if (newest < 0) {
        history = false;
        now_status.skipped++;
        if (!ever_vectors) strcpy_s(now_status.why, "no motion vectors yet (needs DLSS on in the game)");
        return;
    }
    if (now_status.state != Status::FAILED) now_status.why[0] = 0;
    const Kept* k = &kept[newest];
    const D3D12_RESOURCE_DESC vd = k->texture->GetDesc();
    // Room for vectors of the picture's size from the start: a change of the DLSS mode then needs no other engine, which a
    // card full by then might not hold.
    const uint32_t vw = (std::max)(uint32_t(vd.Width), w), vh = (std::max)(uint32_t(vd.Height), h);
    if (!bridge || made_w != w || made_h != h || made_vw < vw || made_vh < vh) {
        if (bridge) {
            // Another size: the frames under way are let finish, then the engine is made again.
            if (ours->GetCompletedValue() < ours_value) return;
            api.destroy(bridge);
            bridge = nullptr;
            waiting_for = 0;
        }
        if (!device && FAILED(queue->GetDevice(IID_PPV_ARGS(&device)))) { fail("the queue gives no device%s", ""); return; }
        // Before the first engine too: one made on a full card pushes the game's own memory out, and the game stays slow after it is gone.
        const int left = diag::room(device.Get());
        const int need = needed(w, h);
        last_w = w; last_h = h;
        if (left >= 0 && left < need) {
            logfile::line("network: not made: %d MB free on the card, %d needed", left, need);
            diag::event("the network is not made: %d MB free on the card, %d needed", left, need);
            strcpy_s(now_status.why, "the card's memory is full. Lower the DLSS mode or the textures");
            now_status.state = Status::NO_ROOM;
            look_again = GetTickCount64() + 5000;
            return;
        }
        Want* want = new Want{device, w, h, vw, vh};
        now_status.state = Status::CREATING;
        if (HANDLE t = CreateThread(nullptr, 0, make, want, 0, nullptr)) CloseHandle(t); else { delete want; fail("no thread%s", ""); }
        static bool watched = false;
        if (!watched) { watched = true; if (HANDLE t = CreateThread(nullptr, 0, watchdog, nullptr, 0, nullptr)) CloseHandle(t); }
        return;
    }
    if (standing.kind == Standing::UNKNOWN) { now_status.skipped++; history = false; return; }   // it could be read, not written
    Slot& s = slots[ours_value % SLOTS];
    if (s.used > ours->GetCompletedValue() || !ready_slot(s)) { now_status.skipped++; history = false; return; }
    tell_settings();

    // 1. The picture and the vectors into the engine's buffers.
    ID3D12GraphicsCommandList* a = s.list[0].Get();
    ID3D12Resource* motion = k ? k->texture.Get() : nullptr;
    uint32_t used_w = 0, used_h = 0;
    if (k) {
        // At the render size, or at the output size where the host's upscaler takes them there.
        used_w = k->v.render_w && k->v.render_w <= vd.Width ? k->v.render_w : uint32_t(vd.Width);
        used_h = k->v.render_h && k->v.render_h <= vd.Height ? k->v.render_h : vd.Height;
        const auto b = change(motion, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        a->ResourceBarrier(1, &b);
    }
    bool ok = move(a, s.list7[0].Get(), picture, standing, false, false);
    ok = ok && !api.copies_in(bridge, a, picture, motion, used_w, used_h);
    ok = ok && move(a, s.list7[0].Get(), picture, standing, false, true);
    if (k) {
        const auto b = change(motion, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        a->ResourceBarrier(1, &b);
    }
    // 2. The engine's picture back into the same texture.
    ID3D12GraphicsCommandList* c = s.list[1].Get();
    ok = ok && move(c, s.list7[1].Get(), picture, standing, true, false);
    ok = ok && !api.copy_out(bridge, c, picture, set.v[settings::SPLIT] >= 0.5f ? w / 2 : 0);
    ok = ok && move(c, s.list7[1].Get(), picture, standing, true, true);
    // A texel times the host's scale is pixels of the render size, from a pixel to where it was: over that size, the
    // picture's uv, which is what the engine adds.
    const float scale_x = k && used_w ? (k->v.scale_x == 0 ? 1 : k->v.scale_x) / float(used_w) : 0;
    const float scale_y = k && used_h ? (k->v.scale_y == 0 ? 1 : k->v.scale_y) / float(used_h) : 0;
    const bool reset = !history || (k && k->v.reset);
    diag::Frame seen;
    seen.number = now_status.frames + 1;
    seen.reset = reset;
    seen.scale_x = scale_x; seen.scale_y = scale_y;
    seen.width = w; seen.height = h; seen.vectors_w = used_w; seen.vectors_h = used_h;
    seen.vectors = motion;
    if (ok && diag::wants(seen)) {
        uint32_t out_pitch = 0;
        seen.input = static_cast<ID3D12Resource*>(api.buffer(bridge, 0, &seen.pitch));
        seen.output = static_cast<ID3D12Resource*>(api.buffer(bridge, 1, &out_pitch));
        if (seen.input && seen.output && seen.pitch == out_pitch) diag::take(device.Get(), c, seen, ours.Get(), ours_value + 1);
    }
    const HRESULT ca = a->Close(), cc = c->Close();
    if (!ok || FAILED(ca) || FAILED(cc)) { fail("a frame could not be recorded: %s", api.error()); return; }
    const uint64_t n = ++serial;
    ID3D12CommandList* l = a;
    submit(queue, 1, &l);
    queue->Signal(ready, n);
    if (api.enqueue(bridge, n, reset ? 1u : 0u, scale_x, scale_y)) { fail("a frame was not taken: %s", api.error()); return; }
    waiting_for = n;
    waiting_since = GetTickCount64();
    queue->Wait(done, n);
    l = c;
    submit(queue, 1, &l);
    queue->Signal(ours.Get(), ++ours_value);
    s.used = ours_value;
    if (k) kept[newest].used = ours_value;
    newest = -1;
    history = true;
    now_status.frames++;
    now_status.resets += reset;
    if (n == 1) diag::event("first frame evaluated: %ux%u, vectors %ux%u", w, h, used_w, used_h);
    if (n == 1) logfile::line("network: the first frame was evaluated; the network's picture is the one shown (%ux%u, vectors %ux%u, scale %g %g)", w, h, used_w, used_h, scale_x, scale_y);
    if (n % 60 == 0 || n < 3) {
        float ms = 0;
        uint32_t frames = 0;
        if (!api.engine_time(bridge, &ms, &frames) && frames) now_status.ms = ms;
        const char* p = api.path(bridge);
        if (!strncmp(p, "none", 4)) {
            // Frames failed until the engine's chain ended in a copy: one more engine, then no more (DECISIONS D42).
            static int again = 0;
            logfile::line("network: the engine stopped: %s", p);
            diag::event("the engine stopped: %s", p);
            if (again++) { fail("the engine stopped twice%s", ""); return; }
            made_w = 0;
        }
        if (strncmp(p, now_status.path, sizeof now_status.path - 1)) { strncpy_s(now_status.path, p, _TRUNCATE); logfile::line("network: path: %s", p); diag::event("path: %s", p); }
    }
    if (n % 1200 == 0) logfile::line("network: %llu frames, %llu skipped, %llu resets, %.2f ms a frame on the card", now_status.frames, now_status.skipped, now_status.resets, now_status.ms);
}

Status status() { std::lock_guard<std::mutex> g(lock); return now_status; }
}
