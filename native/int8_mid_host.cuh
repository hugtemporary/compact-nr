// Host side of mid_i8.cuh, the levels of 64 to 512 channels on s8 operands (included in the body of Engine, behind int8_host.cuh).
// NR_INT8 bits 2, 4, 8, 16: 512, 256, 128, 64 channels, each level alone. Needs the folds of NR_MID16=31.
    struct Mid8Level { Mid8Block block; Mid8Attn attn; Mid8Tail tail; Mid8Dw dw; const Half* dw_gain; };

    bool i8_mid(int c) const { return c >= 64 && c <= 512 && (int8_ & (1024 / c)); }
    void int8_mid_setup() {
        if ((int8_ & 30) && (mid16_ != 31 || pair16_stop_ || rs_old_ || std::getenv("NR_MID16_FOLD"))) {
            nrlog::line("WARNING: NR_INT8=%d: the levels of 64 to 512 channels stay in FP16, another switch asks for other kernels there", int8_);
            int8_ &= ~30;
        }
        // NR_I8_MID=a:b:c:d, launch shapes of window_pair_i8 at 64, 128, 256 and 512 channels (Mid8Shape): 0 to 2. Same bytes whatever the shape.
        if (const char* v = plan_.env("NR_I8_MID")) std::sscanf(v, "%d:%d:%d:%d", &i8_mid_shape_[0], &i8_mid_shape_[1], &i8_mid_shape_[2], &i8_mid_shape_[3]);
    }

    // [32 n] in channel order -> the order of the lanes, [unit][j][column tile][2] (mid_i8.cuh).
    template<class T> const T* i8_lanes(const std::vector<T>& from) {
        std::vector<T> to(from.size());
        for (size_t i = 0; i < from.size(); ++i) to[i / 32 * 32 + i % 8 / 2 * 8 + i % 32 / 8 * 2 + i % 2] = from[i];
        T* data = resources_.allocate<T>(to.size());
        check(upload(data, to.data(), to.size() * sizeof(T)), "upload INT8 scales");
        return data;
    }
    const Half* i8_lane_gain(const Half* gain, int c) {
        std::vector<Half> host;
        for (float v : read_host(gain, c)) host.push_back(__float2half(v));
        return i8_lanes(host);
    }
    // Inverse steps of a product's operand in lane order; `groups` > 0: of the products name0, name1, ... side by side.
    const Half* i8_lane_inverse(const std::string& name, int channels, int groups = 0) {
        std::vector<Half> host;
        for (int g = 0; g < std::max(groups, 1); ++g)
            for (float step : i8_step(groups ? name + std::to_string(g) : name, channels)) host.push_back(__float2half(1.f / (254.f * step)));
        return i8_lanes(host);
    }
    // A product's weights in unit order 8, [groups][n][k] with the steps of each group's operand.
    I8U i8_unit(const std::string& name, const Half* source, int n, int k, int groups = 0) {
        const int parts = std::max(groups, 1), count = n * k;
        Byte* data = resources_.allocate<Byte>(size_t(parts) * count);
        std::vector<float> scales;
        for (int g = 0; g < parts; ++g) {
            const float* scale;
            {
                EngineResources::Passing passing(resources_);
                scale = i8_quantize(groups ? name + std::to_string(g) : name, source + size_t(g) * count, n, k);
            }
            repack_units8<<<blocks(count), threads, 0, stream()>>>(i8_natural_, data + size_t(g) * count, count, k);
            check(cudaGetLastError(), "repack INT8 weights");
            std::vector<float> host(n);
            check(cudaStreamSynchronize(stream()), "wait for INT8 weights");
            check(cudaMemcpy(host.data(), scale, n * sizeof(float), cudaMemcpyDeviceToHost), "read INT8 scales");
            scales.insert(scales.end(), host.begin(), host.end());
        }
        for (float& s : scales) { uint32_t u; std::memcpy(&u, &s, 4); u &= ~15u; std::memcpy(&s, &u, 4); }   // unit8_ (mid_i8.cuh)
        return {data, i8_lanes(scales)};
    }
    Mid8W i8_mid_ffn(const std::string& prefix, const Layer& layer, int c) {
        const bool split = c == 512;
        const int groups = split ? 8 : c / 32;
        Mid8W w{};
        w.expand = i8_unit(prefix + ".ffn.expand.weight", layer.expand, split ? c : 4 * c, c);
        if (split) {
            w.grouped = i8_unit(prefix + ".ffn.expand_grouped.weight", layer.expand_grouped, 256, 64, groups);
            w.in_grouped = i8_lane_inverse(prefix + ".ffn.expand_grouped.weight", 64, groups);
        }
        w.mid = i8_unit(prefix + ".ffn.mid.weight", layer.mid, split ? 64 : 32, split ? 256 : 128, groups);
        w.in_mid = i8_lane_inverse(prefix + ".ffn.mid.weight", split ? 256 : 128, groups);
        w.contract = i8_unit(prefix + ".ffn.contract.weight", layer.contract, c, c);
        w.in_contract = i8_lane_inverse(prefix + ".ffn.contract.weight", c);
        w.gain = i8_lane_gain(layer.ffn_gain, c);
        return w;
    }
    // Behind prepare_resample: the matrices in natural order are all still there.
    void prepare_mid8() {
        for (int l = 1; l < levels; ++l) for (int side = 0; side < 2; ++side) {
            const int c = 32 << l;
            if (!i8_mid(c)) continue;
            const auto& level = side ? dec_[l] : enc_[l];
            if (!can_pair16(level) || (!side && !expand_down_natural_[l])) throw std::runtime_error("NR_INT8: this model's levels are not those of mid_i8.cuh");
            const std::string at = (side ? "decoder." : "encoder.") + std::to_string(l), window = at + ".0", conv = at + ".1", below = std::to_string(l - 1);
            Mid8Level& m = mid8_[side][l];
            m = {};
            m.block.ffn = i8_mid_ffn(window, level[0], c);
            if (side) m.block.entry = i8_inverse(window + ".ffn.expand.weight", c);
            else {
                m.block.ffn.expand = i8_unit("down." + below + ".weight", expand_down_natural_[l], c == 512 ? c : 4 * c, c / 2);
                m.block.down = i8_unit("down." + below + ".weight", down_[l - 1], c, c / 2);
                m.block.entry = i8_inverse("down." + below + ".weight", c / 2);
            }
            m.block.in_qkv = i8_lane_inverse(window + ".attn.qkv.weight", c);
            m.attn.qkv = i8_unit(window + ".attn.qkv.weight", level[0].qkv, 3 * c, c);
            m.attn.project = i8_unit(window + ".attn.project.weight", level[0].project, c, c);
            m.attn.temperature = level[0].temperature;
            m.attn.bias = level[0].wbias;
            m.attn.in_project = i8_lane_inverse(window + ".attn.project.weight", c);
            m.attn.gain = i8_lane_gain(level[0].attention_gain, c);
            m.attn.in_next = i8_lane_inverse(conv + ".ffn.expand.weight", c);
            m.tail.ffn = i8_mid_ffn(conv, level[1], c);
            m.tail.in_value = i8_lane_inverse(conv + ".attn.value.weight", c);
            m.tail.value = i8_unit(conv + ".attn.value.weight", level[1].value, c, c);
            m.dw.project = i8_unit(conv + ".attn.project.weight", level[1].project, c, c);
            m.dw.in_project = i8_inverse(conv + ".attn.project.weight", c);
            m.dw_gain = i8_lane_gain(level[1].attention_gain, c);
            if (side) {
                m.dw.up = i8_unit("up." + below + ".weight", up_[l - 1], c / 2, c);
                m.dw.in_up = i8_lane_inverse("up." + below + ".weight", c);
            }
        }
    }

    // False: not this launch, the FP16 kernel takes it.
    template<int C> bool launch_pair_i8(int l, int w, int h, const Layer& win, int head, bool pooled) {
        if (!i8_mid(C) || (head != 1 && head != 3)) return false;
        const int side = head == 3;
        const Mid8Level& m = mid8_[side][l];
        const int ys[] = {0, 4, 0, 4}, xs[] = {0, 4, 4, 0}, top = ys[win.phase], left = xs[win.phase];
        const Windows geometry{w, h, blocks(w + left, 8), top, left};
        const int n = geometry.columns * blocks(h + top, 8);
        const Pair16Head from{side ? up_scratch_ : pooled ? pool_ : states_[l - 1], nullptr, skip_gain_[l], nullptr, 0, !side && pooled};
        Mid8Tail tail = m.tail;
        tail.out = dw_a_;
        auto launch = [&](auto form) {
            using F = decltype(form);
            constexpr int bytes = mid8_bytes<C, F::heads, F::loc, F::windows>;
            auto run = [&](auto kernel) {
                if (bytes > 48 * 1024) check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "configure window shared memory");
                kernel<<<blocks(n, F::windows), 32 * F::warps, bytes, stream()>>>(states_[l], geometry, m.block, m.attn, from, tail, pair16_scratch_, n);
            };
            if (side) run(window_pair_i8<C, F::warps, F::rows, F::qrows, F::frows, F::heads, 3, F::loc, F::windows>);
            else run(window_pair_i8<C, F::warps, F::rows, F::qrows, F::frows, F::heads, 5, F::loc, F::windows>);
        };
        switch (i8_mid_shape_[l - 1]) {
            case 1: launch(Mid8Shape<C, 1>{}); break;
            case 2: launch(Mid8Shape<C, 2>{}); break;
            default: launch(Mid8Shape<C, 0>{});
        }
        return true;
    }
    template<int C> bool launch_dw_i8(int l, int w, int h, const Layer& layer, bool up) {
        if (!i8_mid(C)) return false;
        const int side = &layer == &dec_[l][1];
        if (up && !side) return false;
        const Mid8Level& m = mid8_[side][l];
        using Shape = Dw16Shape<C>;
        auto run = [&](auto kernel) {
            kernel<<<blocks(w * h, 16 * Shape::rows * Shape::units), 32 * Shape::groups * Shape::units, 0, stream()>>>(
                states_[l], dw_a_, w, h, layer.taps, m.dw, m.dw_gain, nullptr, up_scratch_, 0);
        };
        if (up) run(dw_i8<C, Shape::rows, Shape::units, true>); else run(dw_i8<C, Shape::rows, Shape::units, false>);
        return true;
    }

    Mid8Level mid8_[2][levels]{};   // [encoder, decoder][level]
    int i8_mid_shape_[4] = {0, 0, 0, 1};   // the fastest on machine A at 1080p (2026-12-27); 0 and 1 are close at 256 channels, 0 leaves the scratch buffer alone
