// The self-test (nr_self_test, nr.h; the merge with nr-dropin, DECISIONS D28 step 7). Included behind fallback.cuh; outside the frame's
// path: nothing here runs unless the export is called.
//
// For each path this DLL has on the card (FP8 where the card has it, then FP16; the FP16 path alone on an RTX 20 or 30, or in the
// SM75-only DLL) it makes an engine from the weights, as nr_create would with the same switches, and runs a built-in moving picture
// through it with history (options.cuh, test_picture: the same bytes on every machine). It reports, per path:
//   - which path ran, and how long the engine took to make;
//   - a hash of every output byte of the run (FNV-1a, 64 bits). The same DLL, weights, size and frame count give the same hash in every
//     process on one card; whether another card gives it too is not known from here for any other card than the one it was recorded on;
//   - "the same picture twice": the run again on the same engine, from a reset and the first noise seed, byte for byte;
//   - the history after the last frame: no value that is not a number, none outside [0, 1]; the alpha of every pixel kept;
//   - the mean change against the input (a network that does nothing, or one that gives garbage, shows here);
//   - the frame's time on the card (CUDA events around a frame, frames back to back with history).
// and, when both paths ran, the FP8 output against the FP16 output frame by frame, with the bounds of the quality gate's FAIL rule
// (docs/quality-gate.md): frame MSE 2e-3, mean signed difference 5 codes, a pixel 128 codes, a 64x64 tile MSE 5e-2.
// Result: 0 every check passed, 1 a check failed or a path could not be made, 2 nothing ran.

struct SelfTest {
    static uint64_t fnv(uint64_t h, const std::vector<uint8_t>& bytes) {
        for (uint8_t b : bytes) h = (h ^ b) * 0x100000001b3ull;
        return h;
    }

    struct Distance { double mse = 0, signed_mean = 0, tile = 0; int largest = 0; };
    // a against b (FP8 against FP16), RGB.
    static Distance distance(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int width, int height) {
        Distance d;
        const int tiles_x = (width + 63) / 64, tiles_y = (height + 63) / 64;
        std::vector<unsigned long long> tile(size_t(tiles_x) * tiles_y);
        std::vector<unsigned> count(tile.size());
        unsigned long long squares = 0;
        long long sum = 0;
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const size_t i = (size_t(y) * width + x) * 4, t = size_t(y / 64) * tiles_x + x / 64;
                for (int k = 0; k < 3; ++k) {
                    const int e = static_cast<int>(a[i + k]) - static_cast<int>(b[i + k]);
                    sum += e;
                    tile[t] += static_cast<unsigned>(e * e);
                    d.largest = std::max(d.largest, std::abs(e));
                }
                count[t] += 3;
            }
        }
        for (size_t t = 0; t < tile.size(); ++t) {
            squares += tile[t];
            d.tile = std::max(d.tile, static_cast<double>(tile[t]) / count[t] / (255.0 * 255.0));
        }
        const double n = 3.0 * width * height;
        d.mse = static_cast<double>(squares) / n / (255.0 * 255.0);
        d.signed_mean = static_cast<double>(sum) / n;
        return d;
    }

    struct Run {
        Choice choice;
        std::string name;
        bool made = false;
        std::vector<std::vector<uint8_t>> out;
    };

    // One line of the report, and the same into the engine's log.
    struct Report {
        std::string text;
        void operator()(const char* format, ...) {
            char line[1024];
            va_list args;
            va_start(args, format);
            std::vsnprintf(line, sizeof line, format, args);
            va_end(args);
            text += line;
            text += "\n";
            nrlog::line("self-test: %s", line);
        }
    };

    static int run(const wchar_t* weights, int device, unsigned width, unsigned height, unsigned frames, char* report, uint32_t size) {
        Report say;
        std::string& text = say.text;
        int result = 0;
        size_t made = 0;
        try {
            if (!weights) throw std::runtime_error("missing arguments");
            frames = std::min(std::max(frames ? frames : 8u, 3u), 64u);
            check(cudaSetDevice(device), "select CUDA device");
            cudaDeviceProp props{};
            check(cudaGetDeviceProperties(&props, device), "query CUDA device");
            int driver = 0;
            cudaDriverGetVersion(&driver);
            const int sm = props.major * 10 + props.minor;
            say("card: %s, compute capability %d.%d, %d SMs, CUDA driver %d.%d", props.name, props.major, props.minor, props.multiProcessorCount, driver / 1000, driver % 1000 / 10);
            say("engine: built %s %s, %s; weights %s; switches: %s", __DATE__, __TIME__,
#ifdef NR_SM75_ONLY
                "SM75-only",
#else
                "multi-architecture",
#endif
                std::filesystem::path(weights).filename().u8string().c_str(), nrlog::switches().c_str());
            say("test: %ux%u, %u frames of the built-in picture, moving %d by %d pixels a frame, history from the second frame on", width, height, frames, test_dx, test_dy);
            std::vector<Run> runs;
            runs.push_back(Run{});
#ifndef NR_SM75_ONLY
            {
                const char* fp16 = std::getenv("NR_FP16");
                if (sm >= 89 && !(fp16 && std::strcmp(fp16, "1") == 0)) {
                    runs.push_back(Run{});
                    runs.back().choice.fp16 = true;
                }
            }
#endif
            (void)sm;
            std::vector<uint8_t> picture, out;
            for (Run& r : runs) {
                r.name = r.choice.fp16 ? "the FP16 path of this card's image" : "the card's best path";
                try {
                    const auto started = std::chrono::steady_clock::now();
                    auto engine = std::make_unique<Engine>(device);
                    engine->initialize(weights, width, height, r.choice);
                    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                    r.name = engine->path();
                    size_t free_bytes = 0, total_bytes = 0;
                    const bool crowded = card_memory(free_bytes, total_bytes) && free_bytes < memory_floor;
                    engine->clock_.failed = true;   // the engine's own frame lines would count the read-backs' gaps
                    TestRig rig(static_cast<int>(width), static_cast<int>(height));
                    uint64_t hash = 0xcbf29ce484222325ull;
                    double change = 0;
                    size_t alpha = 0, unchanged = 0;
                    for (unsigned t = 0; t < frames; ++t) {
                        test_picture(static_cast<int>(width), static_cast<int>(height), static_cast<int>(t), picture);
                        rig.send(picture);
                        rig.step(*engine, t == 0);
                        rig.fetch(*engine, out);
                        hash = fnv(hash, out);
                        const PictureCheck seen = compare_to_input(picture, out);
                        change += seen.mean_abs / frames;
                        alpha += seen.alpha;
                        unchanged += seen.changed == 0;
                        r.out.push_back(out);
                    }
                    size_t not_numbers = 0, outside = 0;
                    Fallback::history_state(*engine, not_numbers, outside);
                    // Again, from the first noise seed.
                    engine->seed_ = 0;
                    engine->history_valid_ = false;
                    size_t differing = 0;
                    for (unsigned t = 0; t < frames; ++t) {
                        test_picture(static_cast<int>(width), static_cast<int>(height), static_cast<int>(t), picture);
                        rig.send(picture);
                        rig.step(*engine, t == 0);
                        rig.fetch(*engine, out);
                        differing += out != r.out[t];
                    }
                    // Time: frames back to back on the last picture, with history; the first ones warm the card's clock.
                    std::vector<float> times;
                    for (int t = 0; t < 20 + 60; ++t) {
                        float ms = 0;
                        rig.step(*engine, false, &ms);
                        if (t >= 20) times.push_back(ms);
                    }
                    std::sort(times.begin(), times.end());
                    r.made = true;
                    ++made;
                    const bool sane = !not_numbers && !outside && !alpha && !unchanged && change <= self_check_codes && !differing;
                    say("path: %s. Engine made in %.1f s. Hash %016llx. The same picture twice: %s. History: %zu values that are not numbers, %zu outside [0, 1]. "
                        "Alpha changed in %zu pixels. Mean change against the input %.2f codes%s. Frame on the card: median %.3f ms, fastest %.3f, slowest %.3f (%zu frames). %s",
                        r.name.c_str(), seconds, static_cast<unsigned long long>(hash), differing ? "NO" : "yes", not_numbers, outside, alpha, change,
                        unchanged ? " (a frame came out as it went in)" : "", times[times.size() / 2], times.front(), times.back(), times.size(), sane ? "SANE" : "NOT SANE");
                    if (differing) say("  %zu of %u frames differ in the second run", differing, frames);
                    if (crowded) say("  NOTE: the card's memory was exhausted behind this engine's creation (%zu of %zu MiB free). The driver then keeps part of the engine in "
                                     "system memory: the time above is not this card's. Close what else uses the card and run again.", free_bytes >> 20, total_bytes >> 20);
                    if (!sane) result = 1;
                } catch (const std::exception& error) {
                    cudaGetLastError();
                    say("path: %s. FAILED: %s", r.name.c_str(), error.what());
                    result = 1;
                }
            }
            if (runs.size() == 2 && runs[0].made && runs[1].made) {
                Distance worst;
                double mean = 0;
                unsigned worst_frame = 0;
                for (unsigned t = 0; t < frames; ++t) {
                    const Distance d = distance(runs[0].out[t], runs[1].out[t], static_cast<int>(width), static_cast<int>(height));
                    mean += d.mse / frames;
                    if (d.mse > worst.mse) { worst.mse = d.mse; worst_frame = t; }
                    if (std::fabs(d.signed_mean) > std::fabs(worst.signed_mean)) worst.signed_mean = d.signed_mean;
                    worst.tile = std::max(worst.tile, d.tile);
                    worst.largest = std::max(worst.largest, d.largest);
                }
                const bool within = worst.mse <= 2e-3 && std::fabs(worst.signed_mean) <= 5 && worst.largest <= 128 && worst.tile <= 5e-2;
                say("FP8 against FP16 on the same frames: MSE mean %.2e, worst frame %.2e (frame %u; bound 2e-3); mean signed difference at most %+.2f codes (bound 5); "
                    "largest difference %d codes (bound 128); worst 64x64 tile %.2e (bound 5e-2). %s",
                    mean, worst.mse, worst_frame, worst.signed_mean, worst.largest, worst.tile, within ? "WITHIN THE BOUNDS" : "OUTSIDE THE BOUNDS");
                if (!within) result = 1;
            } else if (runs.size() == 2) {
                say("FP8 against FP16: not compared, one of the two did not run");
            }
            if (!made) result = 2;
        } catch (const std::exception& error) {
            cudaGetLastError();
            say("FAILED: %s", error.what());
            result = 2;
        } catch (...) {
            say("FAILED: an exception that is not std::exception");
            result = 2;
        }
        say("RESULT: %s", result == 0 ? "OK" : result == 1 ? "A CHECK FAILED" : "NOTHING RAN");
        if (report && size) {
            const size_t n = std::min<size_t>(size - 1, text.size());
            std::memcpy(report, text.data(), n);
            report[n] = 0;
        }
        return result;
    }
};
