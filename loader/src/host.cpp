// What the loader has to know of a host before it can run the network in it, found by watching:
//   - the upscaler's NGX call: which feature, the motion vectors, their size, format, scale, layout, the reset;
//   - the list that puts the title's finished picture into the window: the copy (or draw) of the picture, the layout
//     the picture rests in, and how many planes are drawn over it afterwards (the interface);
//   - the queue that runs that list, and the presents behind it (generated frames show up there).
// The two events go to network.h. Each different case is written to the log once, with its count now and then.
#include "host.h"
#include <d3d12.h>
#include <dxgi1_4.h>
#include <intrin.h>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <set>
#include "../../ngx/src/ngx_abi.h"
#include "hook.h"
#include "log.h"
#include "diag.h"
#include "network.h"
#include "panel.h"
#include "settings.h"
#include "slots.h"

namespace {
using logfile::line;

std::atomic<void*> o_targets, o_copy, o_barrier, o_barrier7, o_close, o_reset, o_make_view, o_execute, o_make_chain, o_present, o_present1, o_resize;
void* o_get_proc = nullptr;
void* o_create_device = nullptr;
void* o_factory2 = nullptr;
void* o_key = nullptr;
std::atomic<void*> o_ngx_create, o_ngx_evaluate;

std::atomic<uint32_t> shown_w{0}, shown_h{0}, shown_format{0};
std::atomic<uint64_t> presents{0}, picture_lists{0};
std::atomic<bool> tables_done{false};
std::atomic<int> open_records{0};
// How often each call came through, for the heartbeat: a zero says which part of the watching does not work.
std::atomic<uint64_t> n_copy{0}, n_targets{0}, n_barrier{0}, n_barrier7{0}, n_close{0}, n_execute{0}, n_evaluate{0};

// --- What a thread did just before: the last changes of layout, to say what state a resource is handed over in.
struct Change { void* resource; uint32_t before, after; bool enhanced; void* list; };
struct Recent {
    Change ring[32] = {};
    unsigned next = 0;
    void add(const Change& c) { ring[next++ % 32] = c; }
    const Change* last(void* resource, void* list) const {
        for (unsigned i = 0; i < 32; ++i) {
            const Change& c = ring[(next - 1 - i) % 32];
            if (c.resource == resource && c.list == list) return &c;
        }
        return nullptr;
    }
};
thread_local Recent recent;

// --- A list that writes the title's picture into the window's surface.
// How each texture of interest (the pictures, the vectors) stands, in the order the host SUBMITS its lists. It records
// them on several threads, in any order, so what a list does to a texture is kept with the list until it is submitted.
struct Watched { std::atomic<void*> resource{nullptr}; network::Standing standing; };   // standing: under layouts_lock
Watched watched[32];
Watched* watch(void* resource, bool add) {
    for (Watched& w : watched) {
        void* now = w.resource.load(std::memory_order_acquire);
        if (now == resource) return &w;
        if (!now) {
            if (!add) return nullptr;
            void* none = nullptr;
            if (w.resource.compare_exchange_strong(none, resource) || none == resource) return &w;
        }
    }
    return nullptr;
}
struct InList { void* list; Watched* what; network::Standing first, last; };
std::mutex layouts_lock;
std::vector<InList> in_lists;
std::atomic<int> in_lists_count{0};
std::atomic<uint64_t> wrong_guesses{0};    // a list that found a texture otherwise than the lists before it left it

#ifdef NR_WATCH_ONLY
// The life of the first pictures' textures over a few frames, call by call.
std::atomic<int> trace_left{0};
#define TRACE(...) do { if (trace_left > 0 && trace_left-- > 0) logfile::line(__VA_ARGS__); } while (0)
#else
#define TRACE(...) do { } while (0)
#endif

void note_change(void* list, Watched* w, network::Standing::Kind kind, uint32_t before, uint32_t after) {
    std::lock_guard<std::mutex> g(layouts_lock);
    if (w - watched < 4) TRACE("trace: list %p: texture %d %u -> %u", list, int(w - watched), before, after);
    for (InList& e : in_lists)
        if (e.list == list && e.what == w) { e.last = {kind, after}; return; }
    in_lists.push_back({list, w, {kind, before}, {kind, after}});
    in_lists_count = int(in_lists.size());
}
// The list is recorded anew: what it did before never happened.
void forget_list(void* list) {
    if (!in_lists_count.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> g(layouts_lock);
    for (size_t i = in_lists.size(); i--;) if (in_lists[i].list == list) TRACE("trace: list %p: RESET, texture %d %u -> %u forgotten", list, int(in_lists[i].what - watched), in_lists[i].first.value, in_lists[i].last.value);
    for (size_t i = in_lists.size(); i--;) if (in_lists[i].list == list) in_lists.erase(in_lists.begin() + i);
    in_lists_count = int(in_lists.size());
}
// The list is submitted now.
void commit_list(void* list) {
    if (!in_lists_count.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> g(layouts_lock);
    for (size_t i = in_lists.size(); i--;) {
        if (in_lists[i].list != list) continue;
        network::Standing& s = in_lists[i].what->standing;
        TRACE("trace: list %p: submitted, texture %d was %u, %u -> %u", list, int(in_lists[i].what - watched), s.value, in_lists[i].first.value, in_lists[i].last.value);
        const network::Standing& first = in_lists[i].first;
        if (s.kind == first.kind && s.value != first.value && first.value != ~0u && wrong_guesses++ < 10)
            logfile::line("state: texture %d was left in %d by the lists submitted before, this one takes it from %d (to %d)", int(in_lists[i].what - watched), int(s.value), int(first.value), int(in_lists[i].last.value));
        s = in_lists[i].last;
        in_lists.erase(in_lists.begin() + i);
    }
    in_lists_count = int(in_lists.size());
}
// How the texture stands where `list` begins, every list before it being submitted.
network::Standing standing_at(void* resource, void* list) {
    const Watched* w = watch(resource, false);
    if (!w) return {};
    std::lock_guard<std::mutex> g(layouts_lock);
    for (const InList& e : in_lists) if (e.list == list && e.what == w) return e.first;
    return w->standing;
}
std::string say(network::Standing s) {
    if (s.kind == network::Standing::UNKNOWN) return "not known";
    return (s.kind == network::Standing::LAYOUT ? "layout " : "state ") + std::to_string(int(s.value));
}

struct Picture {
    std::string what;
    ID3D12Resource* texture = nullptr;      // null: the picture is drawn, and its texture was not seen
    ID3D12Resource* surface = nullptr;      // the window's
    unsigned laid_over = 0;    // planes drawn over the picture on the same list
};
std::mutex records_lock;
std::map<void*, Picture> pictures;           // by command list, until it is submitted
std::map<void*, std::string> evaluates;      // the same for a list with the upscaler's call
thread_local bool wants_texture = false;    // the armed list draws its picture: the next view this thread makes names it
thread_local void* armed = nullptr;          // the list of this thread whose planes are counted

// The different cases, numbered in the order they came; each is written whole once, then by its number.
struct Cases {
    struct Case { unsigned number; uint64_t count = 0; };
    std::map<std::string, Case> seen;
    // The case's number the first time, else 0.
    unsigned count(const std::string& s) {
        auto it = seen.find(s);
        const bool fresh = it == seen.end();
        if (fresh) it = seen.emplace(s, Case{unsigned(seen.size()) + 1}).first;
        it->second.count++;
        return fresh ? it->second.number : 0;
    }
    std::string counts() const {
        std::map<unsigned, uint64_t> by;
        for (auto& c : seen) by[c.second.number] = c.second.count;
        std::string s;
        for (auto& c : by) s += " #" + std::to_string(c.first) + ":" + std::to_string(c.second);
        return s;
    }
};
Cases picture_cases, evaluate_cases;
uint64_t evaluates_since = 0, evaluates_per_picture[4] = {}, presents_at_summary = 0;
std::set<void*> picture_textures, window_textures, odd_tables;

std::string text(const char* format, ...) {
    char b[700];
    va_list a;
    va_start(a, format);
    _vsnprintf_s(b, sizeof b, _TRUNCATE, format, a);
    va_end(a);
    return b;
}

std::string texture(ID3D12Resource* r) {
    if (!r) return "none";
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    return text("%llux%u format %d flags 0x%x mips %u", d.Width, d.Height, int(d.Format), unsigned(d.Flags), d.MipLevels);
}

std::string state(void* resource, void* list) {
    const Change* c = recent.last(resource, list);
    if (!c) return "no barrier seen on this list";
    return text("%s %u -> %u", c->enhanced ? "layout" : "state", c->before, c->after);
}

// How a texture stands at this point of a list being recorded: its last barrier there. Without one it is not known, but
// the host is about to have it read.
network::Standing standing_now(void* resource, void* list) {
    network::Standing s;
    if (const Change* c = recent.last(resource, list)) {
        s.kind = c->enhanced ? network::Standing::LAYOUT : network::Standing::STATE;
        s.value = c->after;
    }
    return s;
}

// Who called: only the host's own calls show the title's picture. A frame generator between the host and the window makes
// the same copies for its generated frames and for the whole window, interface included.
bool from_host(void* caller) {
    HMODULE m = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<const wchar_t*>(caller), &m)) return true;
    static std::mutex lock;
    static std::map<HMODULE, bool> known;
    std::lock_guard<std::mutex> g(lock);
    auto it = known.find(m);
    if (it != known.end()) return it->second;
    wchar_t path[MAX_PATH] = L"";
    GetModuleFileNameW(m, path, MAX_PATH);
    const wchar_t* base = wcsrchr(path, L'\\');
    base = base ? base + 1 : path;
    bool host = true;
    for (const wchar_t* other : {L"sl.", L"nvngx", L"_nvngx", L"amd_fidelityfx", L"libxe", L"dxgi", L"d3d12", L"nvapi", L"nvwgf"})
        if (!_wcsnicmp(base, other, wcslen(other))) host = false;
    known[m] = host;
    line("pictures shown by %ls: %s", base, host ? "the host's" : "left alone (a frame generator or a system part)");
    return host;
}

bool window_sized(const D3D12_RESOURCE_DESC& d) {
    return d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && shown_w && d.Width == shown_w && d.Height == shown_h;
}

// --- Command lists.
void open_picture(void* list, const std::string& what, ID3D12Resource* surface, ID3D12Resource* from = nullptr) {
    std::lock_guard<std::mutex> g(records_lock);
    auto made = pictures.insert_or_assign(list, Picture{what, from, surface});
    if (made.second) open_records++;
    armed = list;
    wants_texture = !from;
}

void STDMETHODCALLTYPE on_copy(ID3D12GraphicsCommandList* list, ID3D12Resource* to, ID3D12Resource* from) {
    reinterpret_cast<decltype(&on_copy)>(o_copy.load())(list, to, from);
    n_copy.fetch_add(1, std::memory_order_relaxed);
    if (!to || !from || !shown_w) return;
    // The window's surface comes from PRESENT (0) to COPY_DEST in the same list, just before.
    const Change* c = recent.last(to, list);
    if (!c || c->enhanced || c->before != 0 || c->after != D3D12_RESOURCE_STATE_COPY_DEST) return;
    const D3D12_RESOURCE_DESC d = to->GetDesc();
    if (!window_sized(d) || !(d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) || !from_host(_ReturnAddress())) return;
    {
        std::lock_guard<std::mutex> g(records_lock);
        if (picture_textures.size() < 16 && picture_textures.insert(from).second) line("picture texture %zu: %s", picture_textures.size(), texture(from).c_str());
        if (window_textures.size() < 16 && window_textures.insert(to).second) line("window surface %zu: %s", window_textures.size(), texture(to).c_str());
    }
    if (!watch(from, false))
        if (Watched* w = watch(from, true))
            // First seen here: this list's barrier on it, if any, came before the watching.
            if (const Change* first = recent.last(from, list))
                note_change(list, w, first->enhanced ? network::Standing::LAYOUT : network::Standing::STATE, first->before, first->after);
    open_picture(list, "COPY picture [" + texture(from) + "] " + state(from, list) + " into surface [" + texture(to) + "]", to, from);
}

// The host shows a picture whose shape is not the window's by drawing it (black bars around), one plane after the other,
// and makes each plane's view right before its draw: the first view behind the surface's barrier is the picture's.
void STDMETHODCALLTYPE on_make_view(ID3D12Device* device, ID3D12Resource* resource, const D3D12_SHADER_RESOURCE_VIEW_DESC* d, D3D12_CPU_DESCRIPTOR_HANDLE at) {
    reinterpret_cast<decltype(&on_make_view)>(o_make_view.load())(device, resource, d, at);
    if (!wants_texture || !armed || !resource) return;
    wants_texture = false;
    const D3D12_RESOURCE_DESC r = resource->GetDesc();
    if (r.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || r.Width < 640 || r.Height < 360) return;
    watch(resource, true);
    std::lock_guard<std::mutex> g(records_lock);
    auto it = pictures.find(armed);
    if (it == pictures.end()) return;
    it->second.texture = resource;
    it->second.what = "DRAW picture [" + texture(resource) + "] " + state(resource, armed) + " into surface [" + texture(it->second.surface) + "]";
    if (picture_textures.size() < 16 && picture_textures.insert(resource).second) line("picture texture %zu: %s", picture_textures.size(), texture(resource).c_str());
}

// Each plane the host lays over the picture sets the window's surface as its target once. (Its draws cannot be counted:
// recent versions of Direct3D let them go from the list's table straight to the driver.)
void STDMETHODCALLTYPE on_targets(ID3D12GraphicsCommandList* list, UINT n, const D3D12_CPU_DESCRIPTOR_HANDLE* t, BOOL range, const D3D12_CPU_DESCRIPTOR_HANDLE* depth) {
    reinterpret_cast<decltype(&on_targets)>(o_targets.load())(list, n, t, range, depth);
    n_targets.fetch_add(1, std::memory_order_relaxed);
    if (armed != list) return;
    std::lock_guard<std::mutex> g(records_lock);
    auto it = pictures.find(list);
    if (it != pictures.end()) it->second.laid_over++;
}

void STDMETHODCALLTYPE on_barrier(ID3D12GraphicsCommandList* list, UINT n, const D3D12_RESOURCE_BARRIER* b) {
    reinterpret_cast<decltype(&on_barrier)>(o_barrier.load())(list, n, b);
    n_barrier.fetch_add(1, std::memory_order_relaxed);
    for (UINT i = 0; b && i < n; ++i) {
        if (b[i].Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) continue;
        const auto& t = b[i].Transition;
        recent.add({t.pResource, uint32_t(t.StateBefore), uint32_t(t.StateAfter), false, list});
        if (Watched* w = watch(t.pResource, false)) note_change(list, w, network::Standing::STATE, uint32_t(t.StateBefore), uint32_t(t.StateAfter));
        // A surface taken straight from PRESENT to RENDER_TARGET: the picture is drawn there, not copied.
        if (t.StateBefore == 0 && t.StateAfter == D3D12_RESOURCE_STATE_RENDER_TARGET && t.pResource && shown_w) {
            const D3D12_RESOURCE_DESC d = t.pResource->GetDesc();
            if (window_sized(d) && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) && armed != list && from_host(_ReturnAddress()))
                open_picture(list, "DRAW into surface [" + texture(t.pResource) + "]", t.pResource);
        }
    }
}

void STDMETHODCALLTYPE on_barrier7(ID3D12GraphicsCommandList7* list, UINT32 groups, const D3D12_BARRIER_GROUP* g) {
    reinterpret_cast<decltype(&on_barrier7)>(o_barrier7.load())(list, groups, g);
    n_barrier7.fetch_add(1, std::memory_order_relaxed);
    for (UINT32 i = 0; g && i < groups; ++i) {
        if (g[i].Type != D3D12_BARRIER_TYPE_TEXTURE) continue;
        for (UINT32 k = 0; k < g[i].NumBarriers; ++k) {
            const auto& t = g[i].pTextureBarriers[k];
            recent.add({t.pResource, uint32_t(t.LayoutBefore), uint32_t(t.LayoutAfter), true, list});
            if (Watched* w = watch(t.pResource, false)) note_change(list, w, network::Standing::LAYOUT, uint32_t(t.LayoutBefore), uint32_t(t.LayoutAfter));
        }
    }
}

HRESULT STDMETHODCALLTYPE on_close(ID3D12GraphicsCommandList* list);

// A list being recorded works through another table than a closed one: Direct3D keeps several, with the driver's own
// functions in them, and those made before this file came do not have our entries. Each is adopted the first time a
// list is opened with it.
void adopt(ID3D12GraphicsCommandList* list) {
    void** t = *reinterpret_cast<void***>(list);
    if (t[slot::list_barrier_enhanced] == reinterpret_cast<void*>(&on_barrier7) && t[slot::list_barrier_legacy] == reinterpret_cast<void*>(&on_barrier) &&
        t[slot::list_close] == reinterpret_cast<void*>(&on_close)) return;
    static std::atomic<int> adopted{0};
    bool ok = hook::table(list, slot::list_barrier_legacy, reinterpret_cast<void*>(&on_barrier), o_barrier);
    ok &= hook::table(list, slot::list_close, reinterpret_cast<void*>(&on_close), o_close);
    if (o_barrier7) ok &= hook::table(list, slot::list_barrier_enhanced, reinterpret_cast<void*>(&on_barrier7), o_barrier7);
    const D3D12_COMMAND_LIST_TYPE type = list->GetType();
    if (type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
        ok &= hook::table(list, slot::list_copy_resource, reinterpret_cast<void*>(&on_copy), o_copy);
        ok &= hook::table(list, slot::list_set_targets, reinterpret_cast<void*>(&on_targets), o_targets);
    }
    if (adopted++ < 12) line("Direct3D: another table of lists (type %d) %s", int(type), ok ? "adopted" : "NOT adopted whole");
}

HRESULT STDMETHODCALLTYPE on_reset(ID3D12GraphicsCommandList* list, ID3D12CommandAllocator* allocator, ID3D12PipelineState* state) {
    forget_list(list);
    const HRESULT r = reinterpret_cast<decltype(&on_reset)>(o_reset.load())(list, allocator, state);
    if (SUCCEEDED(r)) adopt(list);
    return r;
}

HRESULT STDMETHODCALLTYPE on_close(ID3D12GraphicsCommandList* list) {
    n_close.fetch_add(1, std::memory_order_relaxed);
    if (armed == list) { armed = nullptr; wants_texture = false; }
    return reinterpret_cast<decltype(&on_close)>(o_close.load())(list);
}

void summary() {
    line("--- summary: %llu picture lists, %llu presents since the last one; upscaler calls between two pictures: 0:%llu 1:%llu 2:%llu more:%llu",
         picture_lists.load(), presents.load() - presents_at_summary, evaluates_per_picture[0], evaluates_per_picture[1],
         evaluates_per_picture[2], evaluates_per_picture[3]);
    presents_at_summary = presents.load();
    line("    picture cases%s; upscaler cases%s; states guessed wrong %llu", picture_cases.counts().c_str(), evaluate_cases.counts().c_str(), wrong_guesses.load());
}

void write_down_execute(ID3D12CommandQueue* queue, UINT n, ID3D12CommandList* const* lists, UINT i) {
    auto e = evaluates.find(lists[i]);
    if (e != evaluates.end()) {
        evaluates_since++;
        const std::string s = e->second + text("; queue type %d", int(queue->GetDesc().Type));
        if (evaluate_cases.seen.size() < 200)
            if (const unsigned k = evaluate_cases.count(s)) line("NEW upscaler case #%u at picture %llu: %s", k, picture_lists.load(), s.c_str());
        evaluates.erase(e);
        open_records--;
    }
}

void write_down_picture(const Picture& p, network::Standing standing, ID3D12CommandQueue* queue, UINT i, UINT n) {
    const uint64_t at = ++picture_lists;
#ifdef NR_WATCH_ONLY
    if (at == 300 || at == 1500) trace_left = 120;
#endif
    TRACE("trace: --- picture %llu shown: texture %d, stands in %s", at, p.texture && watch(p.texture, false) ? int(watch(p.texture, false) - watched) : -1, say(standing).c_str());
    const std::string s = p.what + "; stands in " + say(standing) + text("; laid over it: %u; queue type %d, list %u of %u", p.laid_over, int(queue->GetDesc().Type), i + 1, n);
    if (picture_cases.seen.size() < 200)
        if (const unsigned k = picture_cases.count(s)) line("NEW picture case #%u at picture %llu: %s", k, at, s.c_str());
    evaluates_per_picture[evaluates_since < 3 ? evaluates_since : 3]++;
    evaluates_since = 0;
    if (at % 1800 == 0) summary();
}

void STDMETHODCALLTYPE on_execute(ID3D12CommandQueue* queue, UINT n, ID3D12CommandList* const* lists) {
    const auto submit = reinterpret_cast<network::Submit>(o_execute.load());
    n_execute.fetch_add(1, std::memory_order_relaxed);
    // A list of a class whose table is not ours would go unseen: said, since the loader must not miss any.
    if (picture_lists < 4000) {
        for (UINT i = 0; lists && i < n; ++i) {
            void** t = *reinterpret_cast<void***>(lists[i]);
            if (lists[i]->GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT && t[slot::list_copy_resource] != reinterpret_cast<void*>(&on_copy)) {
                std::lock_guard<std::mutex> g(records_lock);
                if (odd_tables.size() < 8 && odd_tables.insert(t).second) line("WARNING: a direct list of another class (table not taken over)");
            }
        }
    }
#ifdef NR_WATCH_ONLY
    // Which entries of each list's table are ours, for the first lists of the title.
    static std::set<void*> seen_lists;
    if (lists && picture_lists > 250 && picture_lists < 700 && seen_lists.size() < 60) {
        for (UINT i = 0; i < n; ++i) {
            if (!seen_lists.insert(lists[i]).second) continue;
            void** t = *reinterpret_cast<void***>(lists[i]);
            ID3D12GraphicsCommandList7* l7 = nullptr;
            lists[i]->QueryInterface(IID_PPV_ARGS(&l7));
            void** t7 = l7 ? *reinterpret_cast<void***>(l7) : nullptr;
            line("table: list %p type %d table %p; as list7 %p table %p; ours: close %d reset %d copy %d legacy barrier %d barrier7 %d targets %d", lists[i], int(lists[i]->GetType()), t, l7, t7,
                 t[slot::list_close] == reinterpret_cast<void*>(&on_close), t[slot::list_reset] == reinterpret_cast<void*>(&on_reset), t[slot::list_copy_resource] == reinterpret_cast<void*>(&on_copy),
                 t[slot::list_barrier_legacy] == reinterpret_cast<void*>(&on_barrier), t7 && t7[slot::list_barrier_enhanced] == reinterpret_cast<void*>(&on_barrier7), t[slot::list_set_targets] == reinterpret_cast<void*>(&on_targets));
            if (l7) l7->Release();
        }
    }
#endif
    if (!lists || (open_records.load(std::memory_order_relaxed) <= 0 && in_lists_count.load(std::memory_order_relaxed) <= 0)) return submit(queue, n, lists);
    UINT sent = 0;
    ID3D12Resource* surface = nullptr;
    for (UINT i = 0; i < n; ++i) {
        Picture p;
        bool shows = false;
        network::Standing standing;
        {
            std::lock_guard<std::mutex> g(records_lock);
            write_down_execute(queue, n, lists, i);
            auto it = pictures.find(lists[i]);
            if (it != pictures.end()) {
                p = it->second;
                shows = true;
                if (p.texture) standing = standing_at(p.texture, lists[i]);
                write_down_picture(p, standing, queue, i, n);
                pictures.erase(it);
                open_records--;
            }
        }
#ifndef NR_WATCH_ONLY
        network::submitted(queue, 1, lists + i);
        if (shows) surface = p.surface;
        if (shows && p.texture) {
            // The lists before this one finish the picture: they go first, then the network, then the list that shows it.
            if (i > sent) submit(queue, i - sent, lists + sent);
            sent = i;
            network::before_shown(queue, p.texture, standing, submit);
        }
#endif
        commit_list(lists[i]);
    }
    if (n > sent || !n) submit(queue, n - sent, lists + sent);
#ifndef NR_WATCH_ONLY
    if (surface) {
        diag::presented();
        panel::draw(queue, surface, submit);
    }
#endif
}

void take_tables(IUnknown* any);

// --- The window.
HRESULT STDMETHODCALLTYPE on_present(IDXGISwapChain* chain, UINT sync, UINT flags) {
    if (!(flags & DXGI_PRESENT_TEST)) presents++;
    return reinterpret_cast<decltype(&on_present)>(o_present.load())(chain, sync, flags);
}
HRESULT STDMETHODCALLTYPE on_present1(IDXGISwapChain1* chain, UINT sync, UINT flags, const DXGI_PRESENT_PARAMETERS* p) {
    if (!(flags & DXGI_PRESENT_TEST)) presents++;
    return reinterpret_cast<decltype(&on_present1)>(o_present1.load())(chain, sync, flags, p);
}
HRESULT STDMETHODCALLTYPE on_resize(IDXGISwapChain* chain, UINT count, UINT w, UINT h, DXGI_FORMAT f, UINT flags) {
    const HRESULT r = reinterpret_cast<decltype(&on_resize)>(o_resize.load())(chain, count, w, h, f, flags);
    DXGI_SWAP_CHAIN_DESC d = {};
    if (SUCCEEDED(r) && SUCCEEDED(chain->GetDesc(&d))) {
        shown_w = d.BufferDesc.Width; shown_h = d.BufferDesc.Height; shown_format = d.BufferDesc.Format;
            line("window resized: %ux%u format %d, %u buffers", d.BufferDesc.Width, d.BufferDesc.Height, int(d.BufferDesc.Format), d.BufferCount);
    }
    return r;
}
HRESULT STDMETHODCALLTYPE on_make_chain(IDXGIFactory2* factory, IUnknown* device, HWND window, const DXGI_SWAP_CHAIN_DESC1* d,
                                        const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* full, IDXGIOutput* output, IDXGISwapChain1** out) {
    const HRESULT r = reinterpret_cast<decltype(&on_make_chain)>(o_make_chain.load())(factory, device, window, d, full, output, out);
    if (FAILED(r) || !out || !*out || !d) { line("swap chain: creation failed 0x%08lx", r); return r; }
    ID3D12CommandQueue* queue = nullptr;
    int type = -1;
    if (device && SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&queue)))) {
        type = int(queue->GetDesc().Type);
        // The device of the queue the window is made for: the host's own, on the card it runs on.
        ID3D12Device* own = nullptr;
        if (SUCCEEDED(queue->GetDevice(IID_PPV_ARGS(&own)))) { take_tables(own); own->Release(); }
        queue->Release();
    }
    DXGI_SWAP_CHAIN_DESC1 now = {};
    (*out)->GetDesc1(&now);
    shown_w = now.Width; shown_h = now.Height; shown_format = now.Format;
    line("swap chain: %ux%u format %d, %u buffers, flags 0x%x, queue type %d, streamline %s", now.Width, now.Height, int(now.Format),
         now.BufferCount, now.Flags, type, GetModuleHandleW(L"sl.interposer.dll") ? "loaded" : "absent");
#ifndef NR_WATCH_ONLY
    diag::event("swap chain %ux%u format %d, %u buffers, streamline %s", now.Width, now.Height, int(now.Format), now.BufferCount, GetModuleHandleW(L"sl.interposer.dll") ? "loaded" : "absent");
#endif
    bool ok = hook::table(*out, slot::swap_present, reinterpret_cast<void*>(&on_present), o_present);
    ok &= hook::table(*out, slot::swap_present1, reinterpret_cast<void*>(&on_present1), o_present1);
    ok &= hook::table(*out, slot::swap_resize, reinterpret_cast<void*>(&on_resize), o_resize);
    if (!ok) line("WARNING: the swap chain's table was not taken over whole");
    return r;
}

// --- NGX.
struct Made { void* handle; int feature; };
Made made[32] = {};
std::atomic<unsigned> made_count{0};

int feature_of(const void* handle) {
    for (const Made& m : made) if (m.handle == handle && handle) return m.feature;
    return -1;
}

template <class T> bool get(const NVSDK_NGX_Parameter* p, const char* name, T* v) {
    __try { return ngx_ok(p->Get(name, v)); }
    __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}

NgxResult __cdecl on_ngx_create(ID3D12GraphicsCommandList* list, int feature, NVSDK_NGX_Parameter* p, NVSDK_NGX_Handle** out) {
    const NgxResult r = reinterpret_cast<decltype(&on_ngx_create)>(o_ngx_create.load())(list, feature, p, out);
    unsigned w = 0, h = 0, ow = 0, oh = 0;
    if (p) { get(p, "Width", &w); get(p, "Height", &h); get(p, "OutWidth", &ow); get(p, "OutHeight", &oh); }
    line("NGX create: feature %d -> 0x%08x, %ux%u to %ux%u", feature, r, w, h, ow, oh);
#ifndef NR_WATCH_ONLY
    diag::event("the host made NGX feature %d (0x%08x), %ux%u to %ux%u", feature, r, w, h, ow, oh);
#endif
    if (ngx_ok(r) && out && *out) made[made_count++ % 32] = {*out, feature};
    return r;
}

std::string describe_evaluate(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Handle* handle, const NVSDK_NGX_Parameter* p) {
    ID3D12Resource *mv = nullptr, *color = nullptr, *output = nullptr, *depth = nullptr;
    float sx = 0, sy = 0;
    int reset = 0;
    unsigned rw = 0, rh = 0;
    get(p, "MotionVectors", &mv); get(p, "Color", &color); get(p, "Output", &output); get(p, "Depth", &depth);
    get(p, "MV.Scale.X", &sx); get(p, "MV.Scale.Y", &sy); get(p, "Reset", &reset);
    get(p, "DLSS.Render.Subrect.Dimensions.Width", &rw); get(p, "DLSS.Render.Subrect.Dimensions.Height", &rh);
    return text("NGX evaluate feature %d; vectors [", feature_of(handle)) + texture(mv) + "] " + state(mv, list) +
           text(", scale %g %g, reset %d, render %ux%u; colour [", sx, sy, reset, rw, rh) + texture(color) + "]; output [" + texture(output) +
           "]; depth [" + texture(depth) + "]";
}

NgxResult __cdecl on_ngx_evaluate(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Handle* handle, const NVSDK_NGX_Parameter* p, void* progress) {
    n_evaluate.fetch_add(1, std::memory_order_relaxed);
    if (list && p) {
        ID3D12Resource* watched_vectors = nullptr;
        if (get(p, "MotionVectors", &watched_vectors) && watched_vectors) watch(watched_vectors, true);
        const std::string s = describe_evaluate(list, handle, p);
        std::lock_guard<std::mutex> g(records_lock);
        if (evaluates.insert_or_assign(list, s).second) open_records++;
    }
#ifndef NR_WATCH_ONLY
    const int feature = feature_of(handle);
    // Super resolution (1) or ray reconstruction (13), not frame generation (11). A handle made before this file came
    // has no known number; only the two upscalers name their vectors this way beside a Color and an Output.
    if (list && p && (feature == 1 || feature == 13 || feature == -1)) {
        network::Vectors v;
        ID3D12Resource *color = nullptr, *output = nullptr;
        int reset = 0;
        get(p, "Color", &color); get(p, "Output", &output);
        if (color && output && get(p, "MotionVectors", &v.texture) && v.texture) {
            get(p, "MV.Scale.X", &v.scale_x); get(p, "MV.Scale.Y", &v.scale_y); get(p, "Reset", &reset);
            get(p, "DLSS.Render.Subrect.Dimensions.Width", &v.render_w); get(p, "DLSS.Render.Subrect.Dimensions.Height", &v.render_h);
            v.reset = reset != 0;
            v.standing = standing_now(v.texture, list);
            network::take_vectors(list, v);
        }
    }
#endif
    return reinterpret_cast<decltype(&on_ngx_evaluate)>(o_ngx_evaluate.load())(list, handle, p, progress);
}

// The host may have looked the two functions up before this file came: the jump is inside the NGX core itself.
void take_ngx(HMODULE core) {
    static std::mutex once;
    static bool done = false;
    std::lock_guard<std::mutex> g(once);
    if (done || !core) return;
    done = true;
    const bool a = hook::inside(reinterpret_cast<void*>(GetProcAddress(core, "NVSDK_NGX_D3D12_CreateFeature")), reinterpret_cast<void*>(&on_ngx_create), o_ngx_create);
    const bool b = hook::inside(reinterpret_cast<void*>(GetProcAddress(core, "NVSDK_NGX_D3D12_EvaluateFeature")), reinterpret_cast<void*>(&on_ngx_evaluate), o_ngx_evaluate);
    line("NGX core: CreateFeature %s, EvaluateFeature %s", a ? "taken over" : "NOT taken over", b ? "taken over" : "NOT taken over");
}

// --- The device: its lists share one table, its queues another. The table belongs to the device (it holds functions of
// the card's driver), so it is taken from objects made on the host's own device, and released.
void take_tables(IUnknown* any) {
    ID3D12Device* device = nullptr;
    if (tables_done || !any || FAILED(any->QueryInterface(IID_PPV_ARGS(&device)))) return;
    ID3D12CommandQueue* queue = nullptr;
    D3D12_COMMAND_QUEUE_DESC q = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    bool ok = SUCCEEDED(device->CreateCommandQueue(&q, IID_PPV_ARGS(&queue)));
    if (ok) ok = hook::table(queue, slot::queue_execute, reinterpret_cast<void*>(&on_execute), o_execute);
    if (queue) queue->Release();
    ok &= hook::table(device, slot::device_make_view, reinterpret_cast<void*>(&on_make_view), o_make_view);
    // A table per kind of list: a picture may be finished by a compute list.
    for (const D3D12_COMMAND_LIST_TYPE type : {D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY}) {
        ID3D12CommandAllocator* allocator = nullptr;
        ID3D12GraphicsCommandList* list = nullptr;
        ID3D12GraphicsCommandList7* list7 = nullptr;
        bool good = SUCCEEDED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator))) &&
                    SUCCEEDED(device->CreateCommandList(0, type, allocator, nullptr, IID_PPV_ARGS(&list)));
        if (good) {
            list->Close();
            good &= hook::table(list, slot::list_barrier_legacy, reinterpret_cast<void*>(&on_barrier), o_barrier);
            good &= hook::table(list, slot::list_close, reinterpret_cast<void*>(&on_close), o_close);
            good &= hook::table(list, slot::list_reset, reinterpret_cast<void*>(&on_reset), o_reset);
            if (SUCCEEDED(list->QueryInterface(IID_PPV_ARGS(&list7)))) good &= hook::table(list7, slot::list_barrier_enhanced, reinterpret_cast<void*>(&on_barrier7), o_barrier7);
            else line("enhanced barriers: this Direct3D has no such list");
            if (type == D3D12_COMMAND_LIST_TYPE_DIRECT) {
                good &= hook::table(list, slot::list_copy_resource, reinterpret_cast<void*>(&on_copy), o_copy);
                good &= hook::table(list, slot::list_set_targets, reinterpret_cast<void*>(&on_targets), o_targets);
            }
        }
        if (!good) line("Direct3D: lists of type %d NOT taken over whole", int(type));
        if (type == D3D12_COMMAND_LIST_TYPE_DIRECT) ok &= good;
        if (list7) list7->Release();
        if (list) list->Release();
        if (allocator) allocator->Release();
    }
    tables_done = ok;
    line("Direct3D: calls of lists and queues %s", ok ? "taken over" : "NOT taken over whole");
    device->Release();
}

HRESULT WINAPI on_create_device(IUnknown* adapter, D3D_FEATURE_LEVEL level, REFIID id, void** out) {
    const HRESULT r = reinterpret_cast<decltype(&on_create_device)>(o_create_device)(adapter, level, id, out);
    line("D3D12CreateDevice -> 0x%08lx", r);
    if (SUCCEEDED(r) && out && *out) take_tables(static_cast<IUnknown*>(*out));
    return r;
}

HRESULT WINAPI on_factory2(UINT flags, REFIID id, void** out) {
    const HRESULT r = reinterpret_cast<decltype(&on_factory2)>(o_factory2)(flags, id, out);
    IDXGIFactory2* f = nullptr;
    if (SUCCEEDED(r) && out && *out && SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&f)))) {
        if (!o_make_chain) line("DXGI factory: %s", hook::table(f, slot::factory_swap_chain_hwnd, reinterpret_cast<void*>(&on_make_chain), o_make_chain) ? "taken over" : "NOT taken over");
        f->Release();
    }
    return r;
}

FARPROC real_create_device() {
    static std::atomic<FARPROC> known{nullptr};
    FARPROC f = known;
    if (!f)
        if (HMODULE d3d12 = GetModuleHandleW(L"d3d12.dll")) known = f = GetProcAddress(d3d12, "D3D12CreateDevice");
    return f;
}

// While the panel is open the host does not see the keys it is worked with; every other key stays the game's.
SHORT WINAPI on_key(int key) {
    const SHORT s = reinterpret_cast<decltype(&on_key)>(o_key)(key);
    return panel::takes(key) ? 0 : s;
}

// Every function the host looks up by name comes through here; the interesting DLLs are written down.
FARPROC WINAPI on_get_proc(HMODULE module, LPCSTR name) {
    const FARPROC found = reinterpret_cast<decltype(&on_get_proc)>(o_get_proc)(module, name);
    if (!found || !module) return found;
    // By its address: the delay-load helper may ask for it by ordinal.
    if (found == real_create_device()) {
        o_create_device = reinterpret_cast<void*>(found);
        line("looked up: D3D12CreateDevice  (taken over)");
        return reinterpret_cast<FARPROC>(&on_create_device);
    }
    if (!(reinterpret_cast<ULONG_PTR>(name) >> 16)) return found;
    wchar_t path[MAX_PATH];
    if (!GetModuleFileNameW(module, path, MAX_PATH)) return found;
    const wchar_t* base = wcsrchr(path, L'\\');
    base = base ? base + 1 : path;
    const bool ngx = !_wcsicmp(base, L"_nvngx.dll") || !_wcsicmp(base, L"nvngx.dll");
    if (ngx) take_ngx(module);
    if (ngx || !_wcsnicmp(base, L"sl.", 3) || !_wcsnicmp(base, L"amd_fidelityfx", 14) || !_wcsicmp(base, L"d3d12.dll") || !_wcsnicmp(base, L"libxe", 5)) {
        static std::mutex lock;
        static std::set<std::string> said;
        const std::string s = text("%ls!%s", base, name);
        std::lock_guard<std::mutex> g(lock);
        if (said.size() < 300 && said.insert(s).second) line("looked up: %s", s.c_str());
    }
    return found;
}

// What cannot be done from DllMain, then the heartbeat.
DWORD WINAPI watcher(void*) {
    take_ngx(GetModuleHandleW(L"_nvngx.dll"));
    uint64_t shown = 0;
    for (int beat = 0;; ++beat) {
#ifdef NR_WATCH_ONLY
        Sleep(10000);
#else
        for (int i = 0; i < 40; ++i) { Sleep(250); settings::poll(); }
#endif
        if (beat >= 30) continue;
        line("heartbeat: calls so far: execute %llu, close %llu, copy %llu, targets %llu, barrier %llu, barrier7 %llu, NGX evaluate %llu; "
             "picture lists %llu, presents %llu (+%llu), tables %s",
             n_execute.load(), n_close.load(), n_copy.load(), n_targets.load(), n_barrier.load(), n_barrier7.load(), n_evaluate.load(),
             picture_lists.load(), presents.load(), presents.load() - shown, tables_done ? "taken" : "not taken");
        shown = presents.load();
    }
    return 0;
}
}

namespace host {
uint32_t width() { return shown_w; }
uint32_t height() { return shown_h; }

void attach(HMODULE) {
    HMODULE host = GetModuleHandleW(nullptr);
    // LarpMoreBetter 0.9.0: the program is the converted game, the host's code is this DLL, which makes the calls taken over below.
    if (HMODULE runtime = GetModuleHandleW(L"larp_runtime.dll")) host = runtime;
    wchar_t path[MAX_PATH] = L"";
    GetModuleFileNameW(host, path, MAX_PATH);
    const wchar_t* base = wcsrchr(path, L'\\');
    auto* nt = reinterpret_cast<IMAGE_NT_HEADERS64*>(reinterpret_cast<BYTE*>(host) + reinterpret_cast<IMAGE_DOS_HEADER*>(host)->e_lfanew);
    line("dlss5-loader, built %s; host %ls, image time %08lx, size %lu", __DATE__ " " __TIME__, base ? base + 1 : L"?",
         nt->FileHeader.TimeDateStamp, nt->OptionalHeader.SizeOfImage);
    for (const wchar_t* m : {L"d3d12.dll", L"D3D12Core.dll", L"dxgi.dll", L"_nvngx.dll", L"sl.interposer.dll", L"nvapi64.dll"})
        line("  %ls: %s", m, GetModuleHandleW(m) ? "already loaded" : "not loaded yet");
    const int a = hook::import(host, "GetProcAddress", reinterpret_cast<void*>(&on_get_proc), &o_get_proc);
    const int b = hook::import(host, "CreateDXGIFactory2", reinterpret_cast<void*>(&on_factory2), &o_factory2);
#ifndef NR_WATCH_ONLY
    if (!hook::import(host, "GetAsyncKeyState", reinterpret_cast<void*>(&on_key), &o_key)) line("the host does not read keys through its imports: the panel's keys reach the game too");
#endif
    o_create_device = reinterpret_cast<void*>(real_create_device());
    const int c = hook::delay_import(host, o_create_device, reinterpret_cast<void*>(&on_create_device));
    line("imports taken over: GetProcAddress %d, CreateDXGIFactory2 %d, D3D12CreateDevice bound already %d", a, b, c);
    if (HANDLE t = CreateThread(nullptr, 0, watcher, nullptr, 0, nullptr)) CloseHandle(t);
}
}
