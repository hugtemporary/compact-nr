// The INT8 path's host side (int8.cuh; included in the body of Engine). NR_INT8, a mask of the stages whose products run on s8 operands
// where the FP16 path runs m16n8k16 (sm_80 and newer): 1 the global blocks, 2, 4, 8, 16 the levels of 512, 256, 128 and 64 channels, 32 the
// half-resolution blocks but encoder.0.1, 64 `first` and `last` (onepass32_i8.cuh). The default on an RTX 30 (sm_80 to sm_88) is
// i8_default, elsewhere 0. It needs the scales of <weights>.i8cal (NR_I8CAL=<file> another one): without
// them, or on an sm_75 image, every stage stays FP16 and the log says so; the FP8 path never looks at it. A stage outside the mask runs the FP16 kernels.
    static constexpr int i8_stages = 127;    // the stages that have kernels
    static constexpr int i8_default = 111;   // without 64 channels: 0.03 ms on machine A, most of the error, and FAIL at the gate (QUANTIZATION Q6)

    void int8_setup(const wchar_t* weights) {
        const char* named_mask = plan_.env("NR_INT8");
        int asked = named_mask ? std::atoi(named_mask) : sm_ >= 80 && sm_ < 89 ? i8_default : 0;
        if (!std::getenv("NR_INT8")) asked &= i8_default;   // a plan chooses among the stages that passed the gate (DECISIONS D58)
        if (choice_.no_int8) asked = 0;   // the chain's rung behind an INT8 engine that failed
        if (!asked || fp8_) return;
        std::string why;
#ifdef NR_SM75_ONLY
        why = "this DLL has Turing's instructions only";
#else
        if (sm_ < 80) why = "the card has no s8 m16n8k32";
#endif
        if (why.empty() && (!g16_ || ptx_stage_ || !bilinear_)) why = "another switch asks for other kernels";
        if (why.empty()) {
            const char* named = std::getenv("NR_I8CAL");
            nrembed::Source file;
            if (!named && nrembed::model_inside(weights)) file.resource(L"NR_I8CAL");
            else file.file(named ? std::filesystem::path(named) : std::filesystem::path(weights).concat(L".i8cal"));
            if (!file || !i8_scales_.read(file)) why = "no scales (.i8cal) for these weights";
            // A file of another network costs the speed, not the picture. (A wrong channel count that divides still stops creation: the chain's next rung.)
            else for (const auto& entry : weights_) {
                const std::string& name = entry.first;
                if (name.size() < 7 || name.find(".weight") == std::string::npos || name.find("dwconv") != std::string::npos ||
                    (name.find(".ffn.") == std::string::npos && name.find(".attn.") == std::string::npos && name.rfind("down.", 0) && name.rfind("up.", 0))) continue;
                auto at = i8_scales_.step.find(name);
                if (at == i8_scales_.step.end() || entry.second.count % at->second.size()) { why = "the .i8cal file is not for these weights: " + name; break; }
            }
        }
        if (!why.empty()) { nrlog::line("WARNING: NR_INT8=%d not used, every stage in FP16: %s", asked, why.c_str()); return; }
        int8_ = asked & i8_stages;
        if ((int8_ & 64) && !half_) edge16_ = 3;   // `first` and `last` exist in this form only (int8_32_host.cuh): the same picture whatever NR_V2_EDGE says
        // NR_I8_SHAPE=e:c:q:p, launch shapes of the global products (i8_dense): 0 to 6. Same bytes whatever the shape.
        if (const char* v = plan_.env("NR_I8_SHAPE")) std::sscanf(v, "%d:%d:%d:%d", &i8_shape_[0], &i8_shape_[1], &i8_shape_[2], &i8_shape_[3]);
    }

    const std::vector<float>& i8_step(const std::string& name, int channels) const {
        auto at = i8_scales_.step.find(name);
        if (at == i8_scales_.step.end() || at->second.size() != size_t(channels)) throw std::runtime_error("the .i8cal file does not fit the model: " + name);
        return at->second;
    }
    // 1 / (254 step) of the operand of product `name`, for the epilogue that writes it.
    const Half* i8_inverse(const std::string& name, int channels) {
        const std::vector<float>& step = i8_step(name, channels);
        std::vector<Half> host(channels);
        for (int i = 0; i < channels; ++i) host[i] = __float2half(1.f / (254.f * step[i]));
        Half* data = resources_.allocate<Half>(channels);
        check(upload(data, host.data(), channels * sizeof(Half)), "upload INT8 scales");
        return data;
    }
    // A product's weights as s8, in natural order in i8_natural_ (valid until the next call), with their scale. `source`: FP16 on the
    // card; a matrix that load() kept as codes comes from those.
    const float* i8_quantize(const std::string& name, const Half* source, int n, int k) {
        const size_t count = size_t(n) * k;
        if (!i8_natural_) {
            EngineResources::Passing passing(resources_);
            i8_natural_ = resources_.allocate<Byte>(size_t(4096) * 1024);
            i8_codes_ = resources_.allocate<Byte>(size_t(4096) * 1024);
            i8_steps_ = resources_.allocate<float>(4096);
        }
        check(cudaStreamSynchronize(stream()), "wait for the matrix before");   // its kernels read the three buffers
        check(upload(i8_steps_, i8_step(name, k).data(), k * sizeof(float)), "upload INT8 scales");
        float factor = 1.f;
        const Byte* codes = nullptr;
        if (auto at = global_codes_.find(name); at != global_codes_.end()) {
            if (at->second.codes.size() != count) throw std::runtime_error("invalid model tensor: " + name);
            check(upload(i8_codes_, at->second.codes.data(), count), "upload E4M3 weights");
            factor = std::ldexp(1.f, -at->second.exponent);
            codes = i8_codes_;
            source = nullptr;
            std::vector<uint8_t>().swap(at->second.codes);
        }
        float* scale = resources_.allocate<float>(n);
        i8_pack<<<n, 32, 0, stream()>>>(source, codes, factor, i8_steps_, i8_natural_, scale, k);
        check(cudaGetLastError(), "round weights to INT8");
        return scale;
    }
    // ... in the order of the global kernels, B-FM (global_fm.cuh).
    I8W i8_global(const std::string& name, const Half* source, int n, int k) {
        I8W out;
        out.scale = i8_quantize(name, source, n, k);
        Byte* data = resources_.allocate<Byte>(size_t(n) * k);
        global_weights_fm<<<blocks(n * k), threads, 0, stream()>>>(i8_natural_, data, n * k, k, true);
        check(cudaGetLastError(), "reorder INT8 weights");
        out.w = data;
        return out;
    }
    void i8_global_layer(Layer& out, const std::string& prefix, int c) {
        const int block = prefix.back() - '0';
        const std::string next = "bottleneck." + std::to_string(std::min(block + 1, 7));   // behind the last block nobody reads the image
        out.i8.expand = i8_global(prefix + ".ffn.expand.weight", out.expand, 4 * c, c);
        out.i8.contract = i8_global(prefix + ".ffn.contract.weight", out.contract, c, 4 * c);
        out.i8.qkv = i8_global(prefix + ".attn.qkv.weight", out.qkv, 3 * c, c);
        out.i8.project = i8_global(prefix + ".attn.project.weight", out.project, c, c);
        out.i8.entry = block ? nullptr : i8_inverse(prefix + ".ffn.expand.weight", c);
        out.i8.hidden = i8_inverse(prefix + ".ffn.contract.weight", 4 * c);
        out.i8.middle = i8_inverse(prefix + ".attn.qkv.weight", c);
        out.i8.attended = i8_inverse(prefix + ".attn.project.weight", c);
        out.i8.next = i8_inverse(next + ".ffn.expand.weight", c);
    }

    template<int MODE, bool BALANCED> void i8_dense(int shape, const Byte* a, int tiles, int k, int n, const I8W& w, const Global8& args) {
        switch (shape) {
            case 1: return i8_launch<4, 1, 1, MODE, BALANCED>(a, tiles, k, n, w, args);
            case 2: return i8_launch<3, 1, 1, MODE, BALANCED>(a, tiles, k, n, w, args);
            case 3: return i8_launch<3, 1, 2, MODE, BALANCED>(a, tiles, k, n, w, args);
            case 4: return i8_launch<4, 2, 1, MODE, BALANCED>(a, tiles, k, n, w, args);
            case 5: return i8_launch<6, 2, 1, MODE, BALANCED>(a, tiles, k, n, w, args);
            case 6: return i8_launch<4, 2, 2, MODE, BALANCED>(a, tiles, k, n, w, args);
            default: return i8_launch<5, 1, 1, MODE, BALANCED>(a, tiles, k, n, w, args);
        }
    }
    template<int MT, int P, int NB, int MODE, bool BALANCED> void i8_launch(const Byte* a, int tiles, int k, int n, const I8W& w, const Global8& args) {
        constexpr int bytes = global8_bytes<MT, P, NB>;
        if constexpr (BALANCED) {
            cudaFuncAttributes attributes{};
            check(cudaFuncGetAttributes(&attributes, global_dense_i8<MT, P, NB, MODE, true>), "query a kernel");
            const int registers = std::max(1, ((attributes.numRegs + 7) & ~7) * 32 * P);
            const GlobalJobs jobs = global_jobs(n / 32 / NB, tiles, NB, MT, registers_per_sm_ / registers);
            if (jobs.table) {
                global_dense_i8<MT, P, NB, MODE, true><<<jobs.ctas, 32 * P, bytes, stream()>>>(a, tiles, k, n, w, args, jobs.table);
                return;
            }
        }
        global_dense_i8<MT, P, NB, MODE, false><<<dim3(n / 32 / NB, blocks(tiles, MT)), 32 * P, bytes, stream()>>>(a, tiles, k, n, w, args, nullptr);
    }
    // One global block. State and Q, K, V are the FP16 path's; the image and the hidden tensor share g16_hidden_, half of which each needs.
    void transform_global8(int tokens, const Layer& layer) {
        const int c = layer.channels, tiles = blocks(tokens, 16);
        Byte* const hidden = reinterpret_cast<Byte*>(g16_hidden_);
        Byte* const image = hidden + static_cast<size_t>(tiles) * 16 * 4 * c;
        Byte* const attended = reinterpret_cast<Byte*>(g16_attended_);
        if (layer.i8.entry) global_image8<<<blocks(c * tiles), threads, 0, stream()>>>(g16_state_, image, layer.i8.entry, tiles, c);
        Global8 args{};
        args.image = hidden; args.inverse = layer.i8.hidden;
        i8_dense<G16_EXPAND, false>(i8_shape_[0], image, tiles, c, 4 * c, layer.i8.expand, args);
        args = {};
        args.image = image; args.inverse = layer.i8.middle; args.g.state = g16_state_; args.g.gain = layer.ffn_gain;
        i8_dense<G16_CONTRACT, true>(i8_shape_[1], hidden, tiles, 4 * c, c, layer.i8.contract, args);
        mark("global c=1024 ffn");
        args = {};
        args.g.q = g16_qkv_[0]; args.g.k = g16_qkv_[1]; args.g.v = g16_qkv_[2]; args.g.temperature = layer.temperature;
        i8_dense<G16_QKV, false>(i8_shape_[2], image, tiles, c, 3 * c, layer.i8.qkv, args);
        constexpr int warps = G16Shape::ATT_WARPS, mt = G16Shape::ATT_MT;
        global_attention_i8<warps, mt><<<dim3(blocks(tiles, warps * mt), c / 32), 32 * warps, 0, stream()>>>(g16_qkv_[0], g16_qkv_[1], g16_qkv_[2], attended, layer.i8.attended, tokens, tiles);
        args = {};
        args.image = image; args.inverse = layer.i8.next; args.g.state = g16_state_; args.g.gain = layer.attention_gain;
        i8_dense<G16_PROJECT, true>(i8_shape_[3], attended, tiles, c, c, layer.i8.project, args);
        mark("global c=1024 attention");
    }

    int int8_ = 0, i8_shape_[4] = {0, 1, 0, 1};   // the fastest of the seven on machine A, both images (2026-12-27)
    I8Scales i8_scales_;
    Byte *i8_natural_ = nullptr, *i8_codes_ = nullptr;   // in the memory of drop_passing
    float* i8_steps_ = nullptr;
