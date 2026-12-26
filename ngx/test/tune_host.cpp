// A host that runs for minutes at a fixed rate, for the search inside the DLL (ngx/src/selftune.h): what the frame's thread and
// the picture's time feel of it, and whether every picture is the one it is without the search.
//   tune_host --dll <nvngx_dlssnr.dll> --weights <file> --seq <folder> --frames n --fps f [--mode queue|list] [--hashes file]
//             [--compare file]   the pictures' hashes against those of another run (queue mode: list mode shows a frame late)
//             [--until-done]     ends when the search says so in the layer's log (NR_NGX_LOG), at most --frames
//             [--again n]        behind frame n the feature is released and made again, as at a resize (the size stays)
//             [--may-pass]       pictures passed through are no failure (a fault is injected)
//             [--remove n]       behind frame n the device is removed
// The host's own times: `evaluate`, the call; `picture`, from its beginning until Output is there; `release`, the release call.
#define main test_host_main
#include "test_host.cpp"
#undef main
#include <timeapi.h>
#include <algorithm>

static uint64_t hash_of(const uint8_t* p, uint32_t w, uint32_t h, uint32_t pitch) {
    uint64_t a = 1469598103934665603ull;
    for (uint32_t y = 0; y < h; ++y) {
        const uint64_t* q = (const uint64_t*)(p + size_t(y) * pitch);
        for (uint32_t x = 0; x < w / 2; ++x) a = (a ^ q[x]) * 1099511628211ull;
    }
    return a;
}
static void show(const char* name, std::vector<double> v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
    size_t over = 0;
    for (double x : v) over += x > at(0.5) + 4.0;
    printf("%-9s n %6zu  median %7.3f  p99 %7.3f  p99.9 %7.3f  max %7.3f ms; %zu more than 4 ms over the median\n", name, v.size(), at(0.5), at(0.99), at(0.999), v.back(), over);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string dll_path, weights, folder, hashes, against, mode = "queue";
    size_t frames = 600, again = 0, remove = 0;
    double fps = 60;
    bool until = false, may_pass = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { CHECK(i + 1 < argc); return std::string(argv[++i]); };
        if (a == "--dll") dll_path = next(); else if (a == "--weights") weights = next(); else if (a == "--seq") folder = next();
        else if (a == "--frames") frames = strtoul(next().c_str(), nullptr, 10); else if (a == "--fps") fps = atof(next().c_str());
        else if (a == "--mode") mode = next(); else if (a == "--hashes") hashes = next(); else if (a == "--compare") against = next();
        else if (a == "--again") again = strtoul(next().c_str(), nullptr, 10); else if (a == "--remove") remove = strtoul(next().c_str(), nullptr, 10);
        else if (a == "--until-done") until = true; else if (a == "--may-pass") may_pass = true; else { printf("unknown argument %s\n", a.c_str()); return 2; }
    }
    SetEnvironmentVariableA("NR_NGX_WEIGHTS", weights.c_str());
    timeBeginPeriod(1);
    Gpu gpu;
    gpu.init();
    const Sequence seq = load_sequence(folder, 60);
    std::vector<std::vector<uint8_t>> inputs, motions;
    for (size_t i = 0; i < seq.frames.size(); ++i) { inputs.push_back(read_file(seq.name(i, "in.rgba"))); motions.push_back(seq.frames[i].motion ? read_file(seq.name(i, "mv")) : std::vector<uint8_t>()); }
    Surfaces tex;
    tex.init(gpu, seq);
    const HMODULE dll = LoadLibraryExW(wide(dll_path).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    CHECK(dll);
    auto init_ext = (InitExtFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Init_Ext");
    auto create = (CreateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_CreateFeature");
    auto evaluate = (EvaluateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto release = (ReleaseFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_ReleaseFeature");
    auto shutdown1 = (ShutdownFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Shutdown1");
    wchar_t temp[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    CHECK(ngx_ok(init_ext(1, temp, gpu.device.Get(), NGX_API_VERSION, nullptr)));
    ParamMap params;
    params.Set("DLSSNR.Width", seq.width);
    params.Set("DLSSNR.Height", seq.height);
    NVSDK_NGX_Handle* handle = nullptr;
    auto make = [&] {
        const double t = now_ms();
        gpu.begin();
        const NgxResult r = create(gpu.list.Get(), NGX_FEATURE_NEURAL_RENDERING, &params, &handle);
        printf("CreateFeature: 0x%x in %.0f ms\n", r, now_ms() - t);
        CHECK(ngx_ok(r) && handle);
        gpu.submit();
        gpu.wait();
    };
    make();
    const bool queue_mode = mode == "queue";
    wchar_t log_name[1024];
    const DWORD named = GetEnvironmentVariableW(L"NR_NGX_LOG", log_name, 1024);
    std::string narrow_name;
    for (DWORD i = 0; i < named && i < 1024; ++i) narrow_name += char(log_name[i]);
    std::vector<uint64_t> seen;
    std::vector<double> calls, pictures;
    size_t passed = 0;
    double next = now_ms();
    bool removed = false;
    for (size_t n = 0; n < frames; ++n) {
        while (now_ms() < next) if (next - now_ms() > 1.5) Sleep(1);
        next = std::max(next + 1000.0 / fps, now_ms());
        const size_t k = n % inputs.size();
        gpu.begin();
        tex.record_frame(inputs[k], motions[k]);
        set_evaluate(params, tex, seq.frames[k].sx * float(seq.mv_width), seq.frames[k].sy * float(seq.mv_height), n == 0, 1.0f, false);
        if (queue_mode) {
            params.Set("DLSSNR.Queue", (void*)gpu.queue.Get());
            gpu.submit();
        }
        const double t = now_ms();
        const NgxResult r = evaluate(queue_mode ? nullptr : gpu.list.Get(), handle, &params, nullptr);
        calls.push_back(now_ms() - t);
        if (!ngx_ok(r)) printf("frame %zu: evaluate 0x%x\n", n, r);
        if (removed) break;
        if (queue_mode) {   // the first list has been taken in: wait for it before the allocator is used again
            gpu.wait();
            gpu.begin();
        }
        tex.record_readback();
        gpu.submit();
        gpu.wait();
        pictures.push_back(now_ms() - t);
        seen.push_back(hash_of(tex.map_back, tex.w, tex.h, pitch_of(tex.w, 4)));
        passed += !memcmp(tex.map_back + size_t(tex.h / 2) * pitch_of(tex.w, 4), &inputs[k][size_t(tex.h / 2) * tex.w * 4], tex.w * 4);
        if (again && n + 1 == again) {
            const double a = now_ms();
            CHECK(ngx_ok(release(handle)));
            printf("ReleaseFeature behind frame %zu: %.0f ms\n", n, now_ms() - a);
            make();
            next = now_ms();
        }
        if (remove && n + 1 == remove) {
            ComPtr<ID3D12Device5> five;
            HR(gpu.device.As(&five));
            five->RemoveDevice();
            printf("device removed behind frame %zu\n", n);
            removed = true;
        }
        if (until && named && n % 60 == 0) {
            const auto text = read_file(narrow_name, false);
            const std::string s(text.begin(), text.end());
            if (s.find("self-tuning: while it did nothing") != std::string::npos) break;
        }
    }
    const double a = now_ms();
    const NgxResult r = release(handle);
    printf("ReleaseFeature: 0x%x in %.0f ms\n", r, now_ms() - a);
    shutdown1(gpu.device.Get());
    show("evaluate", calls);
    show("picture", pictures);
    printf("slow pictures (serial:ms):");
    for (size_t i = 0, said = 0; i < pictures.size() && said < 120; ++i) if (pictures[i] > 13.0) { printf(" %zu:%.0f", i + 1, pictures[i]); ++said; }
    printf("\n");
    if (!hashes.empty()) write_file(hashes, seen.data(), seen.size() * 8);
    bool same = true;
    if (!against.empty()) {
        const auto raw = read_file(against);
        const size_t n = std::min(seen.size(), raw.size() / 8);
        size_t other = 0;
        for (size_t i = 0; i < n; ++i) other += ((const uint64_t*)raw.data())[i] != seen[i];
        printf("pictures: %zu of %zu differ from %s\n", other, n, folder_of(against) == "." ? against.c_str() : "the other run");
        same = !other && n;
    }
    const bool good = removed || (same && (may_pass || passed <= (queue_mode ? 0u : 2u)));   // list mode shows the first frames as they came
    printf("%s: %zu frames, %zu passed through\n", good ? "PASS" : "DIFFERENT", seen.size(), passed);
    return good ? 0 : 1;
}
