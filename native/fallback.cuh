// The fallback chain inside the engine (NR_FALLBACK; the merge with nr-dropin, DECISIONS D28 step 7: "never crash the host"). Included
// behind the engine's class; `Fallback` is its friend. Off (NR_FALLBACK absent or 0), nr_create and nr_enqueue are those of before.
//
// Creation (NR_FALLBACK=1): the card's best path first (FP8 on SM 8.9 and newer, else the image's FP16 path); if that engine cannot be
// made, or does not pass the check below, the FP16 path on a card whose best was FP8; then an engine without a network, whose every
// frame is a copy of the input. NR_FALLBACK=2 also tries each path at half resolution (halfres.cuh; a quarter of the working memory)
// before it leaves it. Every rung left writes its reason into the log; nr_path() names the rung that runs. Only when not even a stream
// can be made on the device does nr_create fail as before.
// The check behind creation: two frames of a built-in picture, the second with history. What comes out must be a picture (alpha kept, the
// history finite and inside [0, 1], the output within self_check_codes of the input on average and not the input itself). It costs two
// frames, an upload and two read-backs once; the engine is then put back to its first frame (noise seed, history), so what it gives
// the host is the same bit for bit as without the chain.
// A frame (nr_enqueue): one that throws ends in a copy of the input on the engine's stream, and nr_enqueue returns 0; the next frame
// runs without history. Three frames in a row that fail behind the argument checks turn the engine into the last rung for good. A frame
// whose addresses cannot be copied either, or a CUDA context that no longer works, still returns 1: there is nothing left to give.
// Memory on Windows: when the card's memory is full the driver does not refuse an allocation, it keeps it in system memory, and the
// engine then runs several times slower with the right picture (measured: 36 ms a frame instead of 6, REPORT.md). So an engine behind
// whose creation the card has less than memory_floor free did not fit, and the chain leaves that rung as it leaves one whose
// allocation was refused (where the driver does refuse: "allocate device memory: out of memory").
// What this does not catch: a kernel that faults asynchronously (the context is lost with it), a processor exception that is not a
// C++ exception (the DLL's boundary, track t4), memory that runs out after creation (the game's own allocations then go to system
// memory, or the engine's do: frames get slower, nothing fails).

constexpr double self_check_codes = 48;   // mean |output - input| a picture may have, in 8-bit codes (measured: 12 to 14 on the built-in picture)

// Device buffers for frames of the built-in picture at an engine's size, and one motion vector for the whole of it.
struct TestRig {
    int width, height;
    uint8_t *input = nullptr, *output = nullptr;
    float2* motion = nullptr;
    cudaEvent_t first = nullptr, last = nullptr;
    NrFrame frame{};
    TestRig(int w, int h) : width(w), height(h) {
        try {
            const size_t bytes = size_t(w) * h * 4;
            check(cudaMalloc(reinterpret_cast<void**>(&input), bytes), "allocate the test picture");
            check(cudaMalloc(reinterpret_cast<void**>(&output), bytes), "allocate the test output");
            check(cudaMalloc(reinterpret_cast<void**>(&motion), sizeof(float2)), "allocate the test motion");
            check(cudaEventCreate(&first), "create an event");
            check(cudaEventCreate(&last), "create an event");
            const float2 vector = make_float2(static_cast<float>(test_dx), static_cast<float>(test_dy));
            check(upload(motion, &vector, sizeof vector), "upload the test motion");
        } catch (...) {
            release();
            throw;
        }
        frame.size = sizeof frame;
        frame.input_rgba8 = reinterpret_cast<uint64_t>(input);
        frame.output_rgba8 = reinterpret_cast<uint64_t>(output);
        frame.motion_xy = reinterpret_cast<uint64_t>(motion);
        frame.input_pitch = frame.output_pitch = static_cast<uint32_t>(w) * 4;
        frame.motion_width = frame.motion_height = 1;
        frame.motion_pitch = sizeof(float2);
        frame.motion_scale_x = 1.f / w;
        frame.motion_scale_y = 1.f / h;
    }
    TestRig(const TestRig&) = delete;
    ~TestRig() { release(); }
    void release() {
        if (first) cudaEventDestroy(first);
        if (last) cudaEventDestroy(last);
        for (void* p : {static_cast<void*>(input), static_cast<void*>(output), static_cast<void*>(motion)}) if (p) cudaFree(p);
        first = last = nullptr;
        input = output = nullptr;
        motion = nullptr;
    }
    void send(const std::vector<uint8_t>& picture) { check(upload(input, picture.data(), picture.size()), "upload the test picture"); }
    // One frame of what `send` put there; `ms`: its time on the card.
    template<class E> void step(E& engine, bool reset, float* ms = nullptr) {
        frame.flags = reset ? NR_RESET : NR_MOTION;
        if (ms) check(cudaEventRecord(first, engine.stream()), "record an event");
        engine.enqueue(frame);
        if (ms) {
            check(cudaEventRecord(last, engine.stream()), "record an event");
            check(cudaEventSynchronize(last), "wait for the test frame");
            check(cudaEventElapsedTime(ms, first, last), "time the test frame");
        }
    }
    template<class E> void fetch(E& engine, std::vector<uint8_t>& out) {
        check(cudaStreamSynchronize(engine.stream()), "complete the test frame");
        out.resize(size_t(width) * height * 4);
        check(cudaMemcpy(out.data(), output, out.size(), cudaMemcpyDeviceToHost), "read the test output");
    }
};

// An output against its input.
struct PictureCheck { double mean_abs = 0; size_t changed = 0, alpha = 0; };
inline PictureCheck compare_to_input(const std::vector<uint8_t>& in, const std::vector<uint8_t>& out) {
    PictureCheck c;
    unsigned long long sum = 0;
    for (size_t i = 0; i + 3 < in.size(); i += 4) {
        for (int k = 0; k < 3; ++k) {
            const int d = std::abs(static_cast<int>(out[i + k]) - static_cast<int>(in[i + k]));
            sum += static_cast<unsigned>(d);
            c.changed += d != 0;
        }
        c.alpha += out[i + 3] != in[i + 3];
    }
    c.mean_abs = in.empty() ? 0.0 : static_cast<double>(sum) / (in.size() / 4 * 3);
    return c;
}

struct Fallback {
    static int level() {
        const char* v = std::getenv("NR_FALLBACK");
        return v ? std::max(0, std::atoi(v)) : 0;
    }

    // Values of an FP16 field [count] that are not numbers, and values outside [0, 1] (the history: r, g, b, 0 per pixel).
    static void history_state(const Engine& e, size_t& not_numbers, size_t& outside) {
        not_numbers = outside = 0;
        if (!e.history_) return;
        std::vector<uint16_t> values(size_t(e.picture_.width) * e.picture_.height * 4);
        check(cudaStreamSynchronize(e.stream()), "complete the frame");
        check(cudaMemcpy(values.data(), e.history_, values.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read the history");
        for (uint16_t v : values) {
            not_numbers += (v & 0x7c00u) == 0x7c00u;
            outside += (v & 0x7fffu) > 0x3c00u || (v > 0x8000u);   // above 1, or below 0
        }
    }

    // Two frames of the built-in picture through a new engine; throws when what comes out is not a picture. The engine is left as new.
    static void self_check(Engine& e) {
        if (e.choice_.hooks && e.choice_.rung < fail_at("check")) throw std::runtime_error("self-check: forced failure (NR_FAIL_AT=check)");
        const int w = e.picture_.width, h = e.picture_.height;
        std::vector<uint8_t> picture, out;
        PictureCheck seen;
        size_t not_numbers = 0, outside = 0;
        float ms = 0;
        const bool clock_off = e.clock_.failed;
        e.clock_.failed = true;   // these two frames are not the host's: no timing lines in the log for them
        try {
            TestRig rig(w, h);
            for (int t = 0; t < 2; ++t) {
                test_picture(w, h, t, picture);
                rig.send(picture);
                rig.step(e, t == 0, &ms);
            }
            rig.fetch(e, out);
            seen = compare_to_input(picture, out);
            history_state(e, not_numbers, outside);
        } catch (...) {
            e.clock_.failed = clock_off;
            throw;
        }
        e.clock_.failed = clock_off;
        e.seed_ = 0;
        e.history_valid_ = false;
        e.frames_seen_ = 0;
        char text[256];
        std::snprintf(text, sizeof text, "mean change against the input %.2f codes, %zu of %zu channels changed, %zu alphas changed, history: %zu values that are not numbers, %zu outside [0, 1]; second frame %.2f ms",
                      seen.mean_abs, seen.changed, picture.size() / 4 * 3, seen.alpha, not_numbers, outside, ms);
        if (seen.alpha || not_numbers || outside || seen.mean_abs > self_check_codes || !seen.changed) throw std::runtime_error(std::string("self-check: not a picture: ") + text);
        nrlog::line("self-check passed: %s", text);
    }

    // Throws when the engine just made did not fit on the card (see the header).
    static void fits() {
        size_t free_bytes = 0, total_bytes = 0;
        if (card_memory(free_bytes, total_bytes) && free_bytes < memory_floor) {
            throw std::runtime_error("the card's memory is exhausted (" + std::to_string(free_bytes >> 20) + " of " + std::to_string(total_bytes >> 20) +
                                     " MiB free behind creation): the driver keeps part of this engine in system memory and its frames would take several times longer");
        }
    }

    // The last rung: an engine that owns a stream and nothing else.
    static void pass_through(Engine& e, unsigned width, unsigned height, const std::string& why) {
        if (width == 0 || height == 0 || width > 8192 || height > 8192) throw std::runtime_error("unsupported output dimensions");
        check(cudaSetDevice(e.resources_.device), "select CUDA device");
        if (!e.resources_.stream) check(cudaStreamCreateWithFlags(&e.resources_.stream, cudaStreamNonBlocking), "create CUDA stream");
        const int w = static_cast<int>(width), h = static_cast<int>(height);
        e.picture_ = e.geometry_ = {w, h, w, h};
        e.through_ = true;
        e.through_why_ = why;
    }

    static std::string name(const Choice& c, bool best_fp8) {
        return std::string(!c.fp16 && best_fp8 ? "the FP8 path" : "the FP16 path") + (c.no_int8 ? " without INT8" : "") + (c.half ? " at half resolution" : "");
    }

    // nr_create with NR_FALLBACK: the first rung that can be made.
    static std::unique_ptr<Engine> create(const wchar_t* weights, int device, unsigned width, unsigned height, int level, const char* plan = nullptr) {
        bool best_fp8 = false, int8 = false;   // int8: the FP16 path runs stages on INT8 by default (int8_host.cuh)
#ifndef NR_SM75_ONLY
        {
            cudaDeviceProp props{};
            const char* fp16 = std::getenv("NR_FP16");
            best_fp8 = cudaGetDeviceProperties(&props, device) == cudaSuccess && props.major * 10 + props.minor >= 89 && !(fp16 && std::strcmp(fp16, "1") == 0);
            const char* asked = std::getenv("NR_INT8");
            int8 = asked ? std::atoi(asked) != 0 : props.major * 10 + props.minor >= 80 && props.major * 10 + props.minor < 89;
            cudaGetLastError();
        }
#endif
        const char* resolution = std::getenv("NR_RESOLUTION");
        const bool halves = level >= 2 && width >= 640 && height >= 360 && !(resolution && std::strcmp(resolution, "half") == 0);
        std::vector<Choice> rungs;
        for (int path = 0; path < (best_fp8 ? 2 : 1); ++path) {
            rungs.push_back(Choice{path == 1, false});
            if (int8 && (path == 1 || !best_fp8)) { rungs.push_back(Choice{path == 1, false}); rungs.back().no_int8 = true; }
            if (halves) rungs.push_back(Choice{path == 1, true});
        }
        std::string reasons;
        {
            size_t free_bytes = 0, total_bytes = 0;
            if (card_memory(free_bytes, total_bytes)) nrlog::line("fallback: NR_FALLBACK=%d, %zu rungs; %zu of %zu MiB free on the card before creation", level, rungs.size() + 1, free_bytes >> 20, total_bytes >> 20);
        }
        for (size_t r = 0; r < rungs.size(); ++r) {
            Choice choice = rungs[r];
            choice.rung = static_cast<int>(r);
            choice.hooks = true;
            choice.plan = plan;
            std::string why;
            try {
                auto owned = std::make_unique<Engine>(device);
                owned->fallback_ = true;
                owned->initialize(weights, width, height, choice);
                fits();
                self_check(*owned);
                owned->fail_frame_ = fail_at("frame");
                owned->fail_frames_ = fail_at("frames");
                if (r) nrlog::line("fallback: rung %zu of %zu runs, %s", r + 1, rungs.size() + 1, name(choice, best_fp8).c_str());
                return owned;
            } catch (const std::exception& error) {
                why = error.what();
            } catch (...) {
                why = "an exception that is not std::exception";
            }
            cudaGetLastError();   // the runtime keeps the last error for the next call that asks
            nrlog::line("fallback: rung %zu of %zu, %s, left: %s", r + 1, rungs.size() + 1, name(choice, best_fp8).c_str(), why.c_str());
            reasons += (reasons.empty() ? "" : "; ") + name(choice, best_fp8) + ": " + why;
        }
        auto owned = std::make_unique<Engine>(device);
        owned->fallback_ = true;
        pass_through(*owned, width, height, reasons);
        nrlog::line("fallback: rung %zu of %zu runs, no network: every frame is a copy of the input", rungs.size() + 1, rungs.size() + 1);
        return owned;
    }

    // A frame that threw: its output becomes its input. True: the host has a picture.
    static bool rescue(Engine& e, const NrFrame& frame, const char* why) {
        if (!e.fallback_ || !e.resources_.stream) return false;
        try {
            cudaGetLastError();
            copy_picture(frame, e.picture_.width, e.picture_.height, e.stream());
            e.history_valid_ = false;
            ++e.failed_frames_;
            if (e.frame_checked_ && !e.through_ && ++e.failures_in_a_row_ >= 3) {
                e.through_ = true;
                e.through_why_ = std::string("three frames in a row failed: ") + why;
                nrlog::line("fallback: frame %u ended in a copy of the input (%s); three in a row: every frame is a copy of the input from here on", e.frames_seen_, why);
            } else if (e.failed_frames_ <= 20) {
                nrlog::line("fallback: frame %u ended in a copy of the input: %s%s", e.frames_seen_, why, e.failed_frames_ == 20 ? " (further ones are not logged)" : "");
            }
            return true;
        } catch (...) {
            cudaGetLastError();
            return false;
        }
    }
};
