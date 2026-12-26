// A small Direct3D 12 program that presents the way LarpMoreBetter 0.8.1 does (host.rs, present_plain): the finished
// picture is copied into the window's surface by a list that takes the surface from PRESENT to COPY_DEST, then a second
// plane (the interface) is blended over it by one full-screen triangle. d3d12.dll is loaded late, as there.
//   mini_host.exe <loader dll> [frames] [planes over the picture]
//   mini_host.exe <loader dll> <frames> <planes> <sequence folder> <engine dll> [intensity]
// The second form plays a captured sequence (tools/replay/seqio.py) as the title's pictures, calls the upscaler through
// the stand-in NGX core with its motion vectors, and compares every picture the window is given with the engine driven
// directly (nr_d3d12_*, the older entries) on the same frames: the loader has to give the same bytes.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <d3dcompiler.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>
#include "../../ngx/src/param_map.h"

// As larp.exe: the Direct3D of the folder D3D12 beside the program, of this version. Without the folder: Windows' own.
extern "C" __declspec(dllexport) UINT D3D12SDKVersion = 620;
extern "C" __declspec(dllexport) const char* D3D12SDKPath = ".\\D3D12\\";

#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("failed 0x%08lx: %s\n", hr_, #x); exit(1); } } while (0)
static UINT W = 1280, H = 720;
static const UINT N = 3;

static D3D12_RESOURCE_BARRIER to(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER t = {};
    t.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
    return t;
}
static void layout(ID3D12GraphicsCommandList7* list, ID3D12Resource* r, D3D12_BARRIER_LAYOUT a, D3D12_BARRIER_LAYOUT b) {
    D3D12_TEXTURE_BARRIER t = {D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COMMON, a, b, r, {0xffffffff}};
    D3D12_BARRIER_GROUP g = {D3D12_BARRIER_TYPE_TEXTURE, 1};
    g.pTextureBarriers = &t;
    list->Barrier(1, &g);
}

static std::vector<unsigned char> file(const std::wstring& path) {
    std::vector<unsigned char> d;
    FILE* f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"rb") || !f) { printf("cannot read %ls\n", path.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); d.resize(ftell(f)); fseek(f, 0, SEEK_SET);
    fread(d.data(), 1, d.size(), f); fclose(f);
    return d;
}
static double number(const std::string& t, const char* key) {
    const size_t at = t.find("\"" + std::string(key) + "\":");
    return at == std::string::npos ? 0 : atof(t.c_str() + at + strlen(key) + 3);
}

int wmain(int argc, wchar_t** argv) {
    if (GetFileAttributesW(L"D3D12\\D3D12Core.dll") == INVALID_FILE_ATTRIBUTES) D3D12SDKVersion = 1;   // read when d3d12.dll is loaded
    // MINI_FIRST=<dll>: the other DLL of the mods folder, which a host that goes by the alphabet loads before the loader.
    wchar_t before[MAX_PATH] = L"";
    if (GetEnvironmentVariableW(L"MINI_FIRST", before, MAX_PATH) && !LoadLibraryW(before)) { printf("the first DLL did not load: %lu\n", GetLastError()); return 1; }
    if (argc > 1 && !LoadLibraryW(argv[1])) { printf("the loader did not load: %lu\n", GetLastError()); return 1; }
    const int frames = argc > 2 ? _wtoi(argv[2]) : 700, planes = argc > 3 ? _wtoi(argv[3]) : 1;
    const std::wstring seq = argc > 5 ? argv[4] : L"";
    UINT VW = 0, VH = 0;
    std::vector<std::string> lines;
    if (!seq.empty()) {
        auto m = file(seq + L"\\meta.json"), l = file(seq + L"\\frames.jsonl");
        const std::string meta(m.begin(), m.end()), all(l.begin(), l.end());
        W = UINT(number(meta, "width")); H = UINT(number(meta, "height")); VW = UINT(number(meta, "mv_width")); VH = UINT(number(meta, "mv_height"));
        for (size_t at = 0; at < all.size();) { size_t e = all.find('\n', at); if (e == std::string::npos) e = all.size(); if (e > at) lines.push_back(all.substr(at, e - at)); at = e + 1; }
    }
    WNDCLASSW c = {};
    c.lpfnWndProc = DefWindowProcW; c.hInstance = GetModuleHandleW(nullptr); c.lpszClassName = L"mini_host";
    RegisterClassW(&c);
    HWND window = CreateWindowW(c.lpszClassName, L"mini host", WS_OVERLAPPEDWINDOW, 50, 50, W, H, nullptr, nullptr, c.hInstance, nullptr);
    ShowWindow(window, SW_SHOWNOACTIVATE);

    IDXGIFactory2* factory; CHECK(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)));
    IDXGIAdapter1* card = nullptr;   // NVIDIA's, where there are several
    for (UINT i = 0; factory->EnumAdapters1(i, &card) == S_OK; ++i) { DXGI_ADAPTER_DESC1 a; card->GetDesc1(&a); if (a.VendorId == 0x10DE) break; card = nullptr; }
    if (GetEnvironmentVariableA("NR_TEST_DEBUG_LAYER", nullptr, 0)) { ID3D12Debug* debug; if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) { debug->EnableDebugLayer(); printf("debug layer on\n"); } }
    ID3D12Device* device; CHECK(D3D12CreateDevice(card, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));
    D3D12_COMMAND_QUEUE_DESC qd = {D3D12_COMMAND_LIST_TYPE_DIRECT};
    ID3D12CommandQueue* queue; CHECK(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
    DXGI_SWAP_CHAIN_DESC1 sd = {W, H, DXGI_FORMAT_R8G8B8A8_UNORM, FALSE, {1, 0}, DXGI_USAGE_RENDER_TARGET_OUTPUT, N, DXGI_SCALING_STRETCH, DXGI_SWAP_EFFECT_FLIP_DISCARD};
    IDXGISwapChain1* chain1; CHECK(factory->CreateSwapChainForHwnd(queue, window, &sd, nullptr, nullptr, &chain1));
    IDXGISwapChain3* chain; CHECK(chain1->QueryInterface(IID_PPV_ARGS(&chain)));

    D3D12_DESCRIPTOR_HEAP_DESC hd = {D3D12_DESCRIPTOR_HEAP_TYPE_RTV, N + 1};
    ID3D12DescriptorHeap* heap; CHECK(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)));
    const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    auto view = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = heap->GetCPUDescriptorHandleForHeapStart(); h.ptr += SIZE_T(i) * step; return h; };
    ID3D12Resource* back[N];
    for (UINT i = 0; i < N; ++i) { CHECK(chain->GetBuffer(i, IID_PPV_ARGS(&back[i]))); device->CreateRenderTargetView(back[i], nullptr, view(i)); }
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC rd = back[0]->GetDesc();
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ID3D12Resource* picture; CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&picture)));
    device->CreateRenderTargetView(picture, nullptr, view(N));

    static const char source[] = "float4 vs(uint i : SV_VertexID) : SV_Position { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }"
                                 "float4 ps(float4 p : SV_Position) : SV_Target { return p.y < 40 ? float4(0.9, 0.9, 0.1, 1) : float4(0, 0, 0, 0); }";
    ID3DBlob *vs, *ps, *sig, *err = nullptr;
    CHECK(D3DCompile(source, sizeof source, nullptr, nullptr, nullptr, "vs", "vs_5_1", 0, 0, &vs, &err));
    CHECK(D3DCompile(source, sizeof source, nullptr, nullptr, nullptr, "ps", "ps_5_1", 0, 0, &ps, &err));
    D3D12_ROOT_SIGNATURE_DESC sg = {};
    CHECK(D3D12SerializeRootSignature(&sg, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err));
    ID3D12RootSignature* root; CHECK(device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&root)));
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = root;
    pd.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    pd.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    pd.BlendState.RenderTarget[0] = {TRUE, FALSE, D3D12_BLEND_ONE, D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD, D3D12_LOGIC_OP_NOOP, 15};
    pd.SampleMask = ~0u;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1; pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM; pd.SampleDesc.Count = 1;
    ID3D12PipelineState* pipe; CHECK(device->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pipe)));

    // MINI_DRAW: the picture is drawn into the surface instead of copied, its view made right before, as LarpMoreBetter does
    // when the window has another shape than the picture (planes.rs, record).
    const bool draws = GetEnvironmentVariableA("MINI_DRAW", nullptr, 0) != 0;
    static const char pic[] = "Texture2D<float4> t : register(t0); float4 ps(float4 p : SV_Position) : SV_Target { return t.Load(int3(p.xy, 0)); }";
    ID3DBlob* ps2; CHECK(D3DCompile(pic, sizeof pic, nullptr, nullptr, nullptr, "ps", "ps_5_1", 0, 0, &ps2, &err));
    D3D12_DESCRIPTOR_RANGE range = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    D3D12_ROOT_PARAMETER par = {}; par.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; par.DescriptorTable = {1, &range};
    D3D12_ROOT_SIGNATURE_DESC sg2 = {1, &par};
    CHECK(D3D12SerializeRootSignature(&sg2, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &err));
    ID3D12RootSignature* root2; CHECK(device->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&root2)));
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd2 = pd; pd2.pRootSignature = root2; pd2.PS = {ps2->GetBufferPointer(), ps2->GetBufferSize()}; pd2.BlendState.RenderTarget[0].BlendEnable = FALSE;
    ID3D12PipelineState* pipe2; CHECK(device->CreateGraphicsPipelineState(&pd2, IID_PPV_ARGS(&pipe2)));
    D3D12_DESCRIPTOR_HEAP_DESC vd = {D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
    ID3D12DescriptorHeap* views; CHECK(device->CreateDescriptorHeap(&vd, IID_PPV_ARGS(&views)));

    ID3D12CommandAllocator* alloc; CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
    ID3D12GraphicsCommandList* list; CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc, nullptr, IID_PPV_ARGS(&list)));
    ID3D12GraphicsCommandList7* list7; CHECK(list->QueryInterface(IID_PPV_ARGS(&list7)));
    ID3D12Fence* fence; CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
    UINT64 value = 0;
    auto run = [&] {
        CHECK(list->Close());
        ID3D12CommandList* l = list;
        queue->ExecuteCommandLists(1, &l);
        CHECK(queue->Signal(fence, ++value));
        CHECK(fence->SetEventOnCompletion(value, nullptr));
        CHECK(alloc->Reset());
        CHECK(list->Reset(alloc, nullptr));
    };
    // The sequence: upload and read-back buffers, the vectors' texture, the stand-in for the upscaler.
    auto buffer = [&](UINT64 bytes, D3D12_HEAP_TYPE type) {
        D3D12_HEAP_PROPERTIES h = {type};
        D3D12_RESOURCE_DESC b = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
        ID3D12Resource* r;
        CHECK(device->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &b, type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r)));
        return r;
    };
    auto rows = [&](ID3D12Resource* b, DXGI_FORMAT f, UINT w, UINT h) { D3D12_TEXTURE_COPY_LOCATION l = {b, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; l.PlacedFootprint.Footprint = {f, w, h, 1, (w * 4 + 255) & ~255u}; return l; };
    auto whole = [&](ID3D12Resource* t) { D3D12_TEXTURE_COPY_LOCATION l = {t, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}; return l; };
    auto fill = [&](ID3D12Resource* b, const std::vector<unsigned char>& d, UINT w, UINT h) {
        unsigned char* p; CHECK(b->Map(0, nullptr, (void**)&p));
        for (UINT y = 0; y < h; ++y) memcpy(p + size_t(y) * ((w * 4 + 255) & ~255u), d.data() + size_t(y) * w * 4, w * 4);
        b->Unmap(0, nullptr);
    };
    auto take = [&](ID3D12Resource* b) {
        std::vector<unsigned char> d(size_t(W) * H * 4);
        unsigned char* p; CHECK(b->Map(0, nullptr, (void**)&p));
        for (UINT y = 0; y < H; ++y) memcpy(d.data() + size_t(y) * W * 4, p + size_t(y) * ((W * 4 + 255) & ~255u), W * 4);
        b->Unmap(0, nullptr);
        return d;
    };
    ID3D12Resource *up = nullptr, *upv = nullptr, *down = nullptr, *vectors = nullptr, *up2 = nullptr;
    unsigned(__cdecl * evaluate)(void*, const void*, const void*, void*) = nullptr;
    NVSDK_NGX_Handle* handle = nullptr;
    ParamMap map;
    std::vector<std::vector<unsigned char>> shown;
    if (!seq.empty()) {
        up = buffer(UINT64((W * 4 + 255) & ~255u) * H, D3D12_HEAP_TYPE_UPLOAD); down = buffer(UINT64((W * 4 + 255) & ~255u) * H, D3D12_HEAP_TYPE_READBACK);
        up2 = buffer(UINT64((W * 4 + 255) & ~255u) * H, D3D12_HEAP_TYPE_READBACK);
        upv = buffer(UINT64((VW * 4 + 255) & ~255u) * VH, D3D12_HEAP_TYPE_UPLOAD);
        D3D12_RESOURCE_DESC v = rd; v.Width = VW; v.Height = VH; v.Format = DXGI_FORMAT_R16G16_FLOAT; v.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &v, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&vectors)));
        HMODULE ngx = LoadLibraryW(L"_nvngx.dll");
        auto create = (unsigned(__cdecl*)(void*, int, void*, NVSDK_NGX_Handle**))GetProcAddress(ngx, "NVSDK_NGX_D3D12_CreateFeature");
        evaluate = (decltype(evaluate))GetProcAddress(ngx, "NVSDK_NGX_D3D12_EvaluateFeature");
        create(list, 1, static_cast<NVSDK_NGX_Parameter*>(&map), &handle);
    }
    const D3D12_VIEWPORT vp = {0, 0, float(W), float(H), 0, 1};
    const D3D12_RECT sc = {0, 0, LONG(W), LONG(H)};
    layout(list7, picture, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
    const bool tables = GetEnvironmentVariableA("MINI_TABLES", nullptr, 0) != 0;
    auto show_table = [&](const char* when) {
        void** t = *reinterpret_cast<void***>(list);
        HMODULE m = nullptr; char name[MAX_PATH] = "";
        GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)t, &m); GetModuleFileNameA(m, name, MAX_PATH);
        printf("  %-28s table %p in %s; draw %p, copy %p, barrier %p\n", when, (void*)t, m ? strrchr(name, '\\') + 1 : "heap", t[12], t[17], t[26]);
        // Which slots lead out of the runtime (to the driver, or to the loader).
        std::string out;
        for (int i = 0; i < 90; ++i) {
            HMODULE o = nullptr; char n[MAX_PATH] = "";
            if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)t[i], &o)) break;
            GetModuleFileNameA(o, n, MAX_PATH);
            const char* b = strrchr(n, '\\') + 1;
            if (_stricmp(b, "D3D12Core.dll")) out += " " + std::to_string(i) + ":" + b;
        }
        printf("    slots outside the runtime:%s\n", out.c_str());
    };
    // MINI_PACE=<ms>: that long between two frames, to change dlss5-loader.ini meanwhile.
    char pace_text[16] = "0"; GetEnvironmentVariableA("MINI_PACE", pace_text, sizeof pace_text);
    const int pace = atoi(pace_text);
    for (int f = 0; f < frames; ++f) {
        if (pace && !shown.empty()) Sleep(pace);
        if (tables && f == 2) show_table("recording, nothing set");
        MSG m;
        while (PeekMessageW(&m, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&m);
        // The title's frame.
        const float colour[4] = {0.2f, 0.3f + 0.2f * float(f % 60) / 60, 0.5f, 1};
        size_t at = 0;
        if (seq.empty()) list->ClearRenderTargetView(view(N), colour, 0, nullptr);
        else {
            // Until the engine is there (it is made behind the first pictures) the first frame is shown again and again.
            at = shown.size();
            char name[32]; sprintf_s(name, "\\f%04zu", at);
            const std::wstring base = seq + std::wstring(name, name + strlen(name));
            fill(up, file(base + L".in.rgba"), W, H); fill(upv, file(base + L".mv"), VW, VH);
            layout(list7, picture, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_DEST);
            auto s1 = rows(up, DXGI_FORMAT_R8G8B8A8_UNORM, W, H), d1 = whole(picture), s2 = rows(upv, DXGI_FORMAT_R16G16_FLOAT, VW, VH), d2 = whole(vectors);
            list->CopyTextureRegion(&d1, 0, 0, 0, &s1, nullptr);
            layout(list7, picture, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
            layout(list7, vectors, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_COPY_DEST);
            list->CopyTextureRegion(&d2, 0, 0, 0, &s2, nullptr);
            layout(list7, vectors, D3D12_BARRIER_LAYOUT_COPY_DEST, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
            map.Set("MotionVectors", vectors); map.Set("Color", picture); map.Set("Output", picture);
            map.Set("MV.Scale.X", float(number(lines[at], "motion_scale_x") * VW)); map.Set("MV.Scale.Y", float(number(lines[at], "motion_scale_y") * VH));
            map.Set("DLSS.Render.Subrect.Dimensions.Width", VW); map.Set("DLSS.Render.Subrect.Dimensions.Height", VH);
            map.Set("Reset", number(lines[at], "reset") != 0 || lines[at].find("\"reset\":true") != std::string::npos ? 1 : 0);
            evaluate(list, handle, static_cast<const NVSDK_NGX_Parameter*>(&map), nullptr);
            layout(list7, vectors, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_LAYOUT_COMMON);
        }
        run();
        // The host's present.
        const UINT i = chain->GetCurrentBackBufferIndex();
        const auto target = view(i);
        D3D12_RESOURCE_BARRIER b;
        if (draws) {
            layout(list7, picture, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_GENERIC_READ);
            b = to(back[i], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET); list->ResourceBarrier(1, &b);
            device->CreateShaderResourceView(picture, nullptr, views->GetCPUDescriptorHandleForHeapStart());
            list->SetDescriptorHeaps(1, &views); list->SetGraphicsRootSignature(root2); list->SetPipelineState(pipe2);
            list->SetGraphicsRootDescriptorTable(0, views->GetGPUDescriptorHandleForHeapStart());
            list->OMSetRenderTargets(1, &target, FALSE, nullptr); list->RSSetViewports(1, &vp); list->RSSetScissorRects(1, &sc);
            list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST); list->DrawInstanced(3, 1, 0, 0);
        } else {
            layout(list7, picture, D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
            b = to(back[i], D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST); list->ResourceBarrier(1, &b);
            list->CopyResource(back[i], picture);
        }
        if (!seq.empty()) { auto s1 = whole(picture), d1 = rows(down, DXGI_FORMAT_R8G8B8A8_UNORM, W, H); list->CopyTextureRegion(&d1, 0, 0, 0, &s1, nullptr); }
        if (!draws) { b = to(back[i], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET); list->ResourceBarrier(1, &b); }
        for (int p = 0; p < planes; ++p) {
            list->SetGraphicsRootSignature(root); list->SetPipelineState(pipe);
            if (tables && f == 2) show_table("pipeline set");
            const auto t = view(i);
            list->OMSetRenderTargets(1, &t, FALSE, nullptr); list->RSSetViewports(1, &vp); list->RSSetScissorRects(1, &sc);
            list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST); list->DrawInstanced(3, 1, 0, 0);
            if (tables && f == 2) show_table("behind a draw");
        }
        layout(list7, picture, draws ? D3D12_BARRIER_LAYOUT_GENERIC_READ : D3D12_BARRIER_LAYOUT_COPY_SOURCE, D3D12_BARRIER_LAYOUT_RENDER_TARGET);
        b = to(back[i], D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT); list->ResourceBarrier(1, &b);
        run();
        // MINI_PANEL=<file.bmp>: opens the panel, walks through it and its actions, and saves the window's surface.
        static char bmp[MAX_PATH] = "";
        static const bool panel = GetEnvironmentVariableA("MINI_PANEL", bmp, MAX_PATH) != 0;
        if (panel && !shown.empty()) {
            static auto press = (void (*)(int))GetProcAddress(GetModuleHandleW(L"dlss5-loader.dll"), "compact_nr_test_press");
            static const int keys[] = {VK_F2, VK_DOWN, VK_RIGHT, VK_RIGHT, VK_RIGHT, VK_RIGHT, VK_RIGHT, VK_UP, VK_UP, VK_UP, VK_UP, VK_RETURN, VK_DOWN, VK_RETURN,
                                       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, VK_DOWN, VK_RETURN};   // the frames are written, then the report
            static size_t k = 0;
            if (k < sizeof keys / sizeof *keys) { press(keys[k++]); Sleep(40); }
            if (shown.size() == 16 || shown.size() + 1 == size_t(frames)) {
                const auto target_ = back[i];
                b = to(target_, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE); list->ResourceBarrier(1, &b);
                auto s1 = whole(target_), d1 = rows(up2, DXGI_FORMAT_R8G8B8A8_UNORM, W, H); list->CopyTextureRegion(&d1, 0, 0, 0, &s1, nullptr);
                b = to(target_, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT); list->ResourceBarrier(1, &b);
                run();
                auto p = take(up2);
                for (size_t q = 0; q < p.size(); q += 4) std::swap(p[q], p[q + 2]);
                BITMAPFILEHEADER h1 = {0x4D42, DWORD(54 + p.size()), 0, 0, 54}; BITMAPINFOHEADER h2 = {40, LONG(W), -LONG(H), 1, 32, BI_RGB};
                std::string n = std::string(bmp) + (shown.size() == 16 ? "-1.bmp" : "-2.bmp");
                FILE* o = nullptr; if (!fopen_s(&o, n.c_str(), "wb") && o) { fwrite(&h1, 1, 14, o); fwrite(&h2, 1, 40, o); fwrite(p.data(), 1, p.size(), o); fclose(o); }
            }
        }
        CHECK(chain->Present(0, 0));
        if (!seq.empty()) {
            auto got = take(down);
            char name[32]; sprintf_s(name, "\\f%04zu.in.rgba", at);
            const bool untouched = got == file(seq + std::wstring(name, name + strlen(name)));
            if (shown.empty() && untouched) {
                static int waited = 0;
                if (++waited > 600) { printf("RESULT the network never ran\n"); fflush(stdout); ExitProcess(1); }
                Sleep(50);
                --f;
                continue;
            }
            shown.push_back(got);
            if (shown.size() >= lines.size() || int(shown.size()) >= frames) break;
        }
    }
    int bad = 0;
    if (!seq.empty()) {
        // The same frames through the engine alone.
        HMODULE e = LoadLibraryW(argv[5]);
        auto fn = [&](const char* n) { auto p = GetProcAddress(e, n); if (!p) { printf("the engine has no %s\n", n); exit(1); } return p; };
        auto e_create = (int (*)(const wchar_t*, void*, UINT, UINT, UINT, UINT, void**))fn("nr_d3d12_create");
        auto e_in = (int (*)(void*, void*, void*, void*, UINT, UINT))fn("nr_d3d12_record_input");
        auto e_out = (int (*)(void*, void*, void*))fn("nr_d3d12_record_output");
        auto e_enqueue = (int (*)(void*, UINT64, UINT, float, float))fn("nr_d3d12_enqueue");
        auto e_ready = (void* (*)(void*))fn("nr_d3d12_input_fence"), e_done = (void* (*)(void*))fn("nr_d3d12_output_fence");
        void* engine = nullptr;
        if (e_create(L"none", device, W, H, VW, VH, &engine)) { printf("the reference engine was not made: %s\n", ((const char* (*)())fn("nr_d3d12_error"))()); exit(1); }
        ((void (*)(void*, float))fn("nr_d3d12_set_intensity"))(engine, argc > 6 ? float(_wtof(argv[6])) : 1.25f);
        ID3D12Resource *in, *out;
        D3D12_RESOURCE_DESC t = rd; t.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&in)));
        CHECK(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &t, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out)));
        size_t same = 0, worst = 0;
        for (size_t i = 0; i < shown.size(); ++i) {
            char name[32]; sprintf_s(name, "\\f%04zu", i);
            const std::wstring base = seq + std::wstring(name, name + strlen(name));
            fill(up, file(base + L".in.rgba"), W, H); fill(upv, file(base + L".mv"), VW, VH);
            auto s1 = rows(up, DXGI_FORMAT_R8G8B8A8_UNORM, W, H), d1 = whole(in), s2 = rows(upv, DXGI_FORMAT_R16G16_FLOAT, VW, VH), d2 = whole(vectors);
            list->CopyTextureRegion(&d1, 0, 0, 0, &s1, nullptr);
            auto b = to(vectors, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST); list->ResourceBarrier(1, &b);
            list->CopyTextureRegion(&d2, 0, 0, 0, &s2, nullptr);
            b = to(vectors, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); list->ResourceBarrier(1, &b);
            b = to(in, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE); list->ResourceBarrier(1, &b);
            if (e_in(engine, list, in, vectors, VW, VH)) { printf("reference: record_input failed\n"); exit(1); }
            b = to(vectors, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON); list->ResourceBarrier(1, &b);
            b = to(in, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST); list->ResourceBarrier(1, &b);
            run();
            CHECK(queue->Signal((ID3D12Fence*)e_ready(engine), i + 1));
            const float sx = float(number(lines[i], "motion_scale_x") * VW) / float(VW), sy = float(number(lines[i], "motion_scale_y") * VH) / float(VH);
            if (e_enqueue(engine, i + 1, i == 0 || lines[i].find("\"reset\":true") != std::string::npos, sx, sy)) { printf("reference: enqueue failed\n"); exit(1); }
            CHECK(queue->Wait((ID3D12Fence*)e_done(engine), i + 1));
            if (e_out(engine, list, out)) { printf("reference: record_output failed\n"); exit(1); }
            b = to(out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); list->ResourceBarrier(1, &b);
            auto s3 = whole(out), d3 = rows(down, DXGI_FORMAT_R8G8B8A8_UNORM, W, H);
            list->CopyTextureRegion(&d3, 0, 0, 0, &s3, nullptr);
            b = to(out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); list->ResourceBarrier(1, &b);
            run();
            const auto want = take(down);
            size_t differ = 0;
            for (size_t p = 0; p < want.size(); p += 4) differ += memcmp(&want[p], &shown[i][p], 3) != 0;
            same += differ == 0;
            if (differ > worst) worst = differ;
        }
        printf("RESULT the loader's pictures against the engine alone: %zu of %zu identical, most differing pixels %zu\n", same, shown.size(), worst);
        bad = same != shown.size();
    }
    ID3D12InfoQueue* messages = nullptr;
    if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&messages)))) {
        int errors = 0;
        for (UINT64 i = 0; i < messages->GetNumStoredMessages(); ++i) {
            SIZE_T size = 0; messages->GetMessage(i, nullptr, &size);
            std::vector<char> raw(size); auto* m = reinterpret_cast<D3D12_MESSAGE*>(raw.data());
            if (SUCCEEDED(messages->GetMessage(i, m, &size)) && m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR && ++errors <= 6) printf("  debug layer: %s\n", m->pDescription);
        }
        printf("debug layer: %d errors\n", errors);
        bad |= errors != 0;
    }
    printf("%d frames, device %s\n", frames, SUCCEEDED(device->GetDeviceRemovedReason()) ? "fine" : "REMOVED");
    fflush(stdout);
    ExitProcess(bad);
}
