#include "panel.h"
#include "diag.h"
#include "log.h"
#include "network.h"
#include "settings.h"
#include <wrl/client.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>
#include <math.h>
#include <stdio.h>

using Microsoft::WRL::ComPtr;
using namespace settings;

namespace panel {
namespace {
std::atomic<bool> shown{false};
std::atomic<ULONGLONG> closing{0};       // the keys stay ours until they are let go
std::atomic<uint32_t> surface_h{1080};

// The image, BGRA, made by the panel's thread.
std::mutex lock;
std::vector<uint32_t> image;
int image_w = 0, image_h = 0;
uint64_t image_version = 0;

// --- The rows: the settings, then the actions.
enum { MARK_ROW = 1000, RECORD_ROW, REPORT_ROW };
const int rows[] = {ON, INTENSITY, SPLIT, FAST, STYLE, TONE, STRUCTURE, SKIN, MARK_ROW, RECORD_ROW, REPORT_ROW};
const int ROW_COUNT = int(sizeof rows / sizeof *rows);
int chosen = 0;
std::atomic<int> pressed[4]{};            // keys of press(), taken in turn
std::string note;                        // the answer to an action, shown for a while
ULONGLONG note_until = 0;

bool ours() {
    DWORD process = 0;
    GetWindowThreadProcessId(GetForegroundWindow(), &process);
    return process == GetCurrentProcessId();
}
bool down(int key) { return (GetAsyncKeyState(key) & 0x8000) != 0; }

void change(int row, int steps, bool toggle) {
    Values v = now();
    if (row >= MARK_ROW) {
        if (!toggle) return;
        note = row == MARK_ROW ? diag::mark("panel") : row == RECORD_ROW ? diag::record(diag::FEW) : diag::report();
        note_until = GetTickCount64() + 9000;
        return;
    }
    const Range& r = ranges[row];
    if (r.is_switch) v.v[row] = toggle ? 1.0f - v.v[row] : steps > 0 ? 1.0f : 0.0f;
    else if (steps) v.v[row] = r.low + r.step * float(std::clamp(int(lroundf((v.v[row] - r.low) / r.step)) + steps, 0, r.most));
    else return;
    set(v);
}

// --- Drawing, on the panel's thread.
struct Canvas {
    HDC dc = nullptr;
    HBITMAP bitmap = nullptr;
    uint32_t* pixels = nullptr;
    HFONT text = nullptr, bold = nullptr, small_text = nullptr;
    int w = 0, h = 0;
    float scale = 0;

    void make(float s) {
        if (s == scale) return;
        if (dc) { DeleteObject(bitmap); DeleteObject(text); DeleteObject(bold); DeleteObject(small_text); DeleteDC(dc); }
        scale = s;
        w = int(470 * s) & ~7;
        h = int((74 + ROW_COUNT * 25 + 3 * 12 + 66) * s);
        BITMAPINFO b = {};
        b.bmiHeader = {sizeof(BITMAPINFOHEADER), w, -h, 1, 32, BI_RGB};
        dc = CreateCompatibleDC(nullptr);
        bitmap = CreateDIBSection(dc, &b, DIB_RGB_COLORS, reinterpret_cast<void**>(&pixels), nullptr, 0);
        SelectObject(dc, bitmap);
        auto font = [&](int px, int weight) {
            return CreateFontW(-int(px * s), 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, L"Segoe UI");
        };
        text = font(15, FW_NORMAL); bold = font(17, FW_SEMIBOLD); small_text = font(13, FW_NORMAL);
        SetBkMode(dc, TRANSPARENT);
    }
    void box(int x, int y, int ww, int hh, COLORREF c) {
        const RECT r = {x, y, x + ww, y + hh};
        SetDCBrushColor(dc, c);
        FillRect(dc, &r, static_cast<HBRUSH>(GetStockObject(DC_BRUSH)));
    }
    void write(int x, int y, int ww, const std::string& s, HFONT f, COLORREF c, UINT align = DT_LEFT) {
        RECT r = {x, y, x + ww, y + int(26 * scale)};
        SelectObject(dc, f);
        SetTextColor(dc, c);
        const std::wstring t(s.begin(), s.end());
        DrawTextW(dc, t.c_str(), -1, &r, align | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | DT_NOPREFIX);
    }
};

std::string number(float x, int digits) { char b[32]; sprintf_s(b, "%.*f", digits, x); return b; }

void paint(Canvas& c) {
    const Values v = now();
    const network::Status s = network::status();
    const auto px = [&](float x) { return int(x * c.scale); };
    const COLORREF back = RGB(18, 20, 26), line = RGB(48, 53, 66), light = RGB(232, 235, 242), dim = RGB(150, 157, 172), accent = RGB(118, 185, 0), pick = RGB(38, 43, 56);
    c.box(0, 0, c.w, c.h, back);
    c.box(0, 0, c.w, px(3), accent);
    c.write(px(16), px(10), c.w - px(32), "DLSS 5 loader - Compact Neural Rendering", c.bold, light);
    static const char* const states[] = {"waiting", "starting...", "running", "off", "not running", "NOT RUNNING"};
    std::string status = states[s.state];
    if (s.state == network::Status::RUNNING) {
        char b[160];
        sprintf_s(b, "running, %ux%u, %.2f ms on the card, %.40s", s.width, s.height, s.ms, s.path);
        status = b;
    } else if (s.why[0]) status += std::string(": ") + s.why;
    c.write(px(16), px(36), c.w - px(32), status, c.small_text, s.state == network::Status::FAILED || s.state == network::Status::NO_ROOM ? RGB(255, 120, 90) : dim);
    int y = px(68);
    for (int i = 0; i < ROW_COUNT; ++i) {
        const int row = rows[i];
        if (row == STYLE || row == MARK_ROW) { c.box(px(16), y + px(5), c.w - px(32), 1, line); y += px(12); }
        if (i == chosen) { c.box(px(8), y, c.w - px(16), px(25), pick); c.box(px(8), y, px(3), px(25), accent); }
        const COLORREF ink = i == chosen ? light : RGB(200, 205, 216);
        const char* label = row == MARK_ROW ? "Mark this moment in the log" : row == RECORD_ROW ? "Record a few frames (flicker, trails)" :
                            row == REPORT_ROW ? "Make a report file to share" : ranges[row].label;
        c.write(px(20), y, px(270), label, c.text, ink);
        const int right = c.w - px(20);
        if (row >= MARK_ROW) c.write(px(300), y, right - px(300), "Enter", c.small_text, dim, DT_RIGHT);
        else if (ranges[row].is_switch) c.write(px(300), y, right - px(300), v.v[row] >= 0.5f ? "On" : "Off", c.text, v.v[row] >= 0.5f ? accent : dim, DT_RIGHT);
        else {
            const Range& r = ranges[row];
            const float span = r.step * float(r.most), at = (v.v[row] - r.low) / span, normal = (r.normal - r.low) / span;
            const int x = px(268), ww = px(120), my = y + px(11);
            c.box(x, my, ww, px(3), line);
            c.box(x, my, int(float(ww) * at), px(3), accent);
            c.box(x + int(float(ww) * normal), my - px(3), px(1) + 1, px(9), dim);   // where the default is
            c.write(px(392), y, right - px(392), row == SKIN && v.v[row] < 0 ? "follows" : number(v.v[row], r.step == 1 ? 0 : 2), c.text, fabsf(v.v[row] - r.normal) > 0.002f ? light : dim, DT_RIGHT);
        }
        y += px(25);
    }
    y += px(10);
    c.box(px(16), y, c.w - px(32), 1, line);
    y += px(4);
    const bool answer = GetTickCount64() < note_until;
    c.write(px(16), y, c.w - px(32), answer ? note : "Up/Down choose   Left/Right change (Shift: x5)   Enter switch", c.small_text, answer ? accent : dim);
    y += px(20);
    char keys[80];
    const int k = panel_key();
    sprintf_s(keys, "Backspace default   %s%d or Esc close", k >= VK_F1 && k <= VK_F12 ? "F" : "key ", k >= VK_F1 && k <= VK_F12 ? k - VK_F1 + 1 : k);
    c.write(px(16), y, c.w - px(32), keys, c.small_text, dim);
    GdiFlush();
    std::lock_guard<std::mutex> g(lock);
    image.assign(c.pixels, c.pixels + size_t(c.w) * c.h);
    image_w = c.w; image_h = c.h;
    ++image_version;
}

DWORD WINAPI thread(void*) {
    Canvas canvas;
    struct Held { int key; bool was = false; ULONGLONG next = 0; } held[] = {{VK_UP}, {VK_DOWN}, {VK_LEFT}, {VK_RIGHT}, {VK_RETURN}, {VK_BACK}, {VK_ESCAPE}};
    bool opener_was = false;
    ULONGLONG painted = 0;
    uint64_t painted_version = 0;
    for (;;) {
        Sleep(shown ? 8 : 20);
        const ULONGLONG t = GetTickCount64();
        const bool front = ours();
        int test = 0;
        for (auto& p : pressed) if ((test = p.exchange(0)) != 0) break;
        const bool opener = (front && down(panel_key()) && !down(VK_MENU) && !down(VK_CONTROL) && !down(VK_SHIFT)) || (test && test == panel_key());
        bool dirty = false;
        if (opener && !opener_was) { shown = !shown; dirty = true; closing = shown ? 0 : t + 3000; }
        opener_was = opener;
        if (!shown) {
            for (Held& h : held) h.was = down(h.key);
            if (closing && std::none_of(std::begin(held), std::end(held), [](const Held& h) { return h.was; })) closing = 0;
            if (!dirty) continue;
        }
        for (Held& h : held) {
            const bool now_down = (front && down(h.key)) || test == h.key;
            const bool first = now_down && !h.was;
            const bool repeat = now_down && h.was && t >= h.next && h.key != VK_RETURN && h.key != VK_BACK && h.key != VK_ESCAPE;
            h.was = now_down;
            if (!shown || !(first || repeat)) continue;
            h.next = t + (first ? 350 : 55);
            const int steps = down(VK_SHIFT) ? 5 : 1;
            dirty = true;
            switch (h.key) {
            case VK_UP: chosen = (chosen + ROW_COUNT - 1) % ROW_COUNT; break;
            case VK_DOWN: chosen = (chosen + 1) % ROW_COUNT; break;
            case VK_LEFT: change(rows[chosen], -steps, false); break;
            case VK_RIGHT: change(rows[chosen], steps, false); break;
            case VK_RETURN: change(rows[chosen], 0, true); break;
            case VK_BACK: if (rows[chosen] < ROWS) { Values v = now(); v.v[rows[chosen]] = ranges[rows[chosen]].normal; set(v); } break;
            case VK_ESCAPE: shown = false; closing = t + 3000; break;
            }
        }
        if (!shown) continue;
        if (dirty || t - painted > 400 || painted_version != version()) {
            painted = t;
            painted_version = version();
            canvas.make(std::clamp(float(surface_h.load()) / 1080.0f, 0.66f, 3.0f));
            if (canvas.pixels) paint(canvas);
        }
    }
}

// --- Into the window's surface, on the thread that submits.
uint16_t half(float f) {
    if (f <= 0) return 0;
    int e;
    const float m = frexpf(f, &e);
    if (e < -13) return 0;
    return uint16_t(((e + 14) << 10) + int((m * 2 - 1) * 1024));
}
int texel(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_TYPELESS: return 4;
    case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: return 8;
    default: return 0;
    }
}
void convert(uint8_t* to, const uint32_t* from, int n, DXGI_FORMAT f) {
    for (int i = 0; i < n; ++i) {
        const uint32_t p = from[i], b = p & 255, g = (p >> 8) & 255, r = (p >> 16) & 255;
        if (texel(f) == 8) {
            const uint16_t v[4] = {half(powf(float(r) / 255, 2.2f)), half(powf(float(g) / 255, 2.2f)), half(powf(float(b) / 255, 2.2f)), half(1)};
            memcpy(to + i * 8, v, 8);
            continue;
        }
        uint32_t v = r | g << 8 | b << 16 | 255u << 24;
        if (f >= DXGI_FORMAT_B8G8R8A8_UNORM) v = b | g << 8 | r << 16 | 255u << 24;
        else if (f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R10G10B10A2_TYPELESS) v = r * 2 | (g * 2) << 10 | (b * 2) << 20 | 3u << 30;   // PQ: about 200 nits at white
        memcpy(to + i * 4, &v, 4);
    }
}

struct Slot {
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    uint64_t used = 0;
};
struct Upload { ComPtr<ID3D12Resource> buffer; uint64_t used = 0, version = 0; UINT64 bytes = 0; DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN; int w = 0, h = 0; };
Slot slots[6];
Upload uploads[3];
int upload_now = 0;
ComPtr<ID3D12Device> device;
ComPtr<ID3D12Fence> fence;
uint64_t value = 0;
bool broken = false;
}

void open() { if (HANDLE t = CreateThread(nullptr, 0, thread, nullptr, 0, nullptr)) CloseHandle(t); }
bool visible() { return shown; }
void press(int key) { for (auto& p : pressed) { int none = 0; if (p.compare_exchange_strong(none, key)) return; } }

bool takes(int key) {
    if (!shown && !closing) return false;
    return key == VK_UP || key == VK_DOWN || key == VK_LEFT || key == VK_RIGHT || key == VK_RETURN || key == VK_BACK || key == VK_ESCAPE;
}

void draw(ID3D12CommandQueue* queue, ID3D12Resource* surface, Submit submit) {
    if (!surface) return;
    const D3D12_RESOURCE_DESC d = surface->GetDesc();
    surface_h = d.Height;
    if (!shown || broken) return;
    const int size = texel(d.Format);
    if (!size) return;
    if (!device && (FAILED(surface->GetDevice(IID_PPV_ARGS(&device))) || FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))))) { broken = true; return; }
    const uint64_t passed = fence->GetCompletedValue();
    const UINT pitch_of = 256;
    {
        std::lock_guard<std::mutex> g(lock);
        if (!image_w) return;
        Upload* u = &uploads[upload_now];
        if (u->version != image_version || u->format != d.Format) {
            Upload* next = &uploads[(upload_now + 1) % 3];
            if (next->used <= passed) {
                const UINT pitch = (UINT(image_w * size) + pitch_of - 1) & ~(pitch_of - 1);
                const UINT64 bytes = UINT64(pitch) * image_h;
                if (next->bytes < bytes) {
                    next->buffer.Reset();
                    D3D12_HEAP_PROPERTIES h = {D3D12_HEAP_TYPE_UPLOAD};
                    D3D12_RESOURCE_DESC b = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
                    if (FAILED(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &b, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&next->buffer)))) { broken = true; return; }
                    next->bytes = bytes;
                }
                uint8_t* p = nullptr;
                const D3D12_RANGE none = {0, 0};
                if (FAILED(next->buffer->Map(0, &none, reinterpret_cast<void**>(&p)))) return;
                for (int y = 0; y < image_h; ++y) convert(p + size_t(y) * pitch, image.data() + size_t(y) * image_w, image_w, d.Format);
                next->buffer->Unmap(0, nullptr);
                next->version = image_version; next->format = d.Format; next->w = image_w; next->h = image_h;
                upload_now = (upload_now + 1) % 3;
            }
        }
    }
    Upload& u = uploads[upload_now];
    if (!u.buffer || u.format != d.Format) return;
    Slot& s = slots[value % 6];
    if (s.used > passed) return;
    if (!s.alloc) {
        if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&s.alloc))) ||
            FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s.alloc.Get(), nullptr, IID_PPV_ARGS(&s.list)))) { broken = true; return; }
    } else if (FAILED(s.alloc->Reset()) || FAILED(s.list->Reset(s.alloc.Get(), nullptr))) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Transition = {surface, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST};
    s.list->ResourceBarrier(1, &b);
    D3D12_TEXTURE_COPY_LOCATION from = {u.buffer.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, to = {surface, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    from.PlacedFootprint.Footprint = {d.Format, UINT(u.w), UINT(u.h), 1, (UINT(u.w * size) + pitch_of - 1) & ~(pitch_of - 1)};
    const UINT x = UINT(d.Height / 40), y = x;
    if (x < d.Width && y < d.Height) {
        const D3D12_BOX part = {0, 0, 0, (std::min)(UINT(u.w), UINT(d.Width) - x), (std::min)(UINT(u.h), d.Height - y), 1};
        s.list->CopyTextureRegion(&to, x, y, 0, &from, &part);
    }
    std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
    s.list->ResourceBarrier(1, &b);
    if (FAILED(s.list->Close())) { broken = true; return; }
    ID3D12CommandList* l = s.list.Get();
    submit(queue, 1, &l);
    queue->Signal(fence.Get(), ++value);
    s.used = u.used = value;
}
}
