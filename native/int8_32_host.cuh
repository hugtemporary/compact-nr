// Host side of onepass32_i8.cuh (included in the body of Engine): the 32-channel blocks that NR_INT8 bits 32 and 64 put on s8 operands.
    static float round16(float v) {   // 16 bits of mantissa (onepass32_i8.cuh: the epilogue's fma)
        int e = 0;
        const float m = std::frexp(v, &e);
        return std::ldexp(std::nearbyint(m * 65536.f) / 65536.f, e);
    }
    // [n][k] halves -> s8 codes of w * step, one scale per row.
    std::vector<signed char> i8_rows(const std::vector<uint16_t>& w, const std::vector<float>& step, int n, int k, std::vector<float>& scale) {
        std::vector<signed char> code(size_t(n) * k);
        scale.resize(n);
        for (int r = 0; r < n; ++r) {
            float peak = 0.f;
            for (int c = 0; c < k; ++c) peak = std::max(peak, std::fabs(raw_float(w[size_t(r) * k + c]) * step[c]));
            scale[r] = round16(std::max(peak, 1e-20f) / 127.f);
            for (int c = 0; c < k; ++c) {
                const float v = std::nearbyint(raw_float(w[size_t(r) * k + c]) * step[c] / scale[r]);
                code[size_t(r) * k + c] = static_cast<signed char>(std::max(-127.f, std::min(127.f, v)));
            }
        }
        return code;
    }
    // An s8 state's steps, moved so that step * gain has 7 bits, and that product: what the state's reader multiplies the codes by.
    static std::vector<Half> i8_read(std::vector<float>& step, const std::vector<uint16_t>& gain) {
        std::vector<Half> read(step.size());
        for (size_t i = 0; i < step.size(); ++i) {
            const float g = raw_float(gain[i]);
            int e = 0;
            const float m = std::frexp(step[i] * g, &e), s = std::ldexp(std::nearbyint(m * 128.f) / 128.f, e);
            read[i] = __float2half(s);
            if (std::fabs(g) > 1e-3f) step[i] = s / g;
        }
        return read;
    }
    static std::vector<Half> i8_write(const std::vector<float>& step) {
        std::vector<Half> inverse(step.size());
        for (size_t i = 0; i < step.size(); ++i) inverse[i] = __float2half(1.f / (254.f * step[i]));
        return inverse;
    }
    std::vector<uint16_t> raw_halves(const char* name) { return read_raw(weight(name, 32), 32); }
    const Half* upload_halves(const std::vector<Half>& values) {
        if (values.empty()) return nullptr;
        Half* data = resources_.allocate<Half>(values.size());
        check(upload(data, values.data(), values.size() * sizeof(Half)), "upload INT8 scales");
        return data;
    }
    // The steps of the skip `first` -> `last`, for the skip gain in `gain`: what `first` writes with and what `last` reads with. No product reads
    // the skip as it is. Its pooled field is encoder.0.0's operand, whose steps leave room for twice the peak; the skip's peaks are 1 to
    // 2.1 times those (20 calibration frames).
    void i8_skip(const std::vector<uint16_t>& gain, std::vector<Half>& write, std::vector<Half>& read) {
        std::vector<float> step = i8_step("encoder.0.0.ffn.expand.weight", 32);
        for (float& v : step) v *= 1.5f;
        read = i8_read(step, gain);
        write = i8_write(step);
    }
    // nr_set_params changed the full skip's gain: both sides follow, in the memory the captured graph reads.
    void ends8_skip(const std::vector<Half>& gain) {
        if (!first_.ends8.table || !last_.ends8.table) return;
        std::vector<uint16_t> raw(gain.size());
        std::memcpy(raw.data(), gain.data(), raw.size() * sizeof(uint16_t));
        std::vector<Half> write, read;
        i8_skip(raw, write, read);
        check(cudaMemcpyAsync(const_cast<Half*>(first_.ends8.out_inverse), write.data(), write.size() * sizeof(Half), cudaMemcpyHostToDevice, stream()), "write INT8 skip steps");
        check(cudaMemcpyAsync(const_cast<Half*>(last_.ends8.read), read.data(), read.size() * sizeof(Half), cudaMemcpyHostToDevice, stream()), "write INT8 skip steps");
    }
    void pack_block32i(Layer& out, const std::string& prefix) {
        const bool full = prefix == "first" || prefix == "last";
        if (!(int8_ & (full ? 64 : 32)) || prefix == "encoder.0.1") return;
        const std::string expand_name = prefix + ".ffn.expand.weight", contract_name = prefix + ".ffn.contract.weight";
        const std::vector<float>& hidden = i8_step(contract_name, 128);
        std::vector<float> expand_scale, contract_scale;
        std::vector<float> state = i8_step(expand_name, 32);
        std::vector<Half> read, write, pool;
        if (!full && prefix != "decoder.0.0") read = i8_read(state, read_raw(out.ffn_gain, 32));   // rounds `state`
        if (prefix == "decoder.0.0") {
            std::vector<float> step = i8_step("decoder.0.1.ffn.expand.weight", 32);
            i8_read(step, raw_halves("decoder.0.1.ffn_gain"));
            write = i8_write(step);
        }
        if (prefix == "first" || prefix == "last") {
            std::vector<Half> gain;
            i8_skip(raw_halves("full_skip_gain"), write, gain);
            if (prefix == "first") {
                std::vector<float> step = i8_step("encoder.0.0.ffn.expand.weight", 32);
                i8_read(step, raw_halves("encoder.0.0.ffn_gain"));
                pool = i8_write(step);
            } else { read = gain; write.clear(); }
        }
        const auto expand = i8_rows(read_raw(out.expand, 128 * 32), state, 128, 32, expand_scale);
        const auto contract = i8_rows(read_raw(out.contract, 32 * 128), hidden, 32, 128, contract_scale);
        const std::vector<uint16_t> value = read_raw(out.value, 32 * 32), project = read_raw(out.project, 32 * 32);
        std::vector<unsigned> table(24 * 32 * 4);
        // Entry: two row tiles; words 2t, 2t + 1: the lane's bytes 4j.. of the two halves of a k step that starts at channel k0.
        auto entry = [&](int at, const std::vector<signed char>& code, int k, int tile, int k0) {
            for (int lane = 0; lane < 32; ++lane) for (int i = 0; i < 4; ++i) {
                const signed char* p = code.data() + size_t(8 * (tile + i / 2) + lane / 4) * k + k0 + 16 * (i % 2) + 2 * (lane % 4);
                unsigned word = 0;
                for (int b = 0; b < 4; ++b) word |= static_cast<unsigned>(static_cast<unsigned char>(p[8 * (b / 2) + b % 2])) << 8 * b;
                table[(size_t(at) * 32 + lane) * 4 + i] = word;
            }
        };
        for (int e = 0; e < 8; ++e) entry(e, expand, 32, 2 * e, 0);
        for (int e = 0; e < 8; ++e) entry(8 + e, contract, 128, 2 * (e % 2), 32 * (e / 2));
        for (int q = 0; q < 4; ++q) {
            table_entry(table, 16 + q, [&](int i) { return TableSource{&value, 32, q, i}; });
            table_entry(table, 20 + q, [&](int i) { return TableSource{&project, 32, q, i}; });
        }
        constexpr float c2 = 0.89453125f;   // the SiLU's factor, as pack_block16
        auto word_of = [](float v) { unsigned w; std::memcpy(&w, &v, 4); return w; };
        std::vector<unsigned> numbers(numbers32i * 4 * 4);
        for (int j = 0; j < 4; ++j) {
            for (int t = 0; t < 16; ++t) {
                unsigned bend = 0, back = 0;
                for (int i = 0; i < 2; ++i) {
                    const int c = 8 * t + 2 * j + i;
                    const float scale = prefix == "first" ? 1.f : 16.f * expand_scale[c];
                    bend |= static_cast<unsigned>(float_raw(-0.25f * scale)) << 16 * i;
                    back |= static_cast<unsigned>(float_raw(std::min(65504.f, scale * c2 / (254.f * hidden[c])))) << 16 * i;
                }
                numbers[(t / 2 * 4 + j) * 4 + 2 * (t % 2)] = bend;
                numbers[(t / 2 * 4 + j) * 4 + 2 * (t % 2) + 1] = back;
            }
            for (int q = 0; q < 4; ++q) for (int i = 0; i < 2; ++i) numbers[((8 + q / 2) * 4 + j) * 4 + 2 * (q % 2) + i] = word_of(contract_scale[8 * q + 2 * j + i]);
        }
        out.ends8 = Block32I{upload_words(table), out.ffn_gain, out.attention_gain, out.taps, nullptr, nullptr,
                             reinterpret_cast<const float*>(upload_words(numbers)), upload_halves(i8_write(state)), upload_halves(write), upload_halves(pool), upload_halves(read)};
    }

    // One block; the arguments of onepass32h, whose launches of the default frame are the only ones here. false: it runs in FP16.
    bool onepass32i(Half*& state, Half*& spare, int w, int h, const Layer& layer, Half* head, Half* pooled, const Half* lift, Merge32 merge,
                    int needed, int order, Compose32 compose) {
        const int mode = head ? 1 : lift ? 3 : 0;
        const bool merges = merge.low != nullptr;
        // The s8 states (onepass32_i8.cuh): 0 the skip of `first`, 1 its pooled field, 2 decoder.0.0's output. true: written by the launch
        // before, and the launch now is its reader; with none there the reader takes FP16.
        const int source = mode == 1 ? 0 : mode || merges ? -1 : &layer == &enc_[0][0] ? 1 : &layer == &dec_[0][1] ? 2 : -1;
        const bool written = source >= 0 && ends8_state_[source];
        if (source >= 0) ends8_state_[source] = false;
        using Kernel = void (*)(const Half*, Half*, Half*, int, int, int, Block32I, Merge32, int, Compose32);
        Kernel kernel = nullptr;
        if (layer.ends8.table && !narrow16_on_ && !(v2_benching_ && v2_place_ >= 0) && (!pooled || lift) && (written || source != 0) && (written || source != 2)) {   // NR_V2_BENCH: a placement means FP16
            if (mode == 3 && compose.slot && order == 0 && composed16() && last_.ends8.table) kernel = enc_[0][0].ends8.table ? onepass32_i<4, 3, 0, 0, 11> : onepass32_i<4, 3, 0, 0, 9>;
            if (mode == 1 && compose.slot && merge.low && merge.up_gain && order == 0) kernel = onepass32_i<4, 1, 0, 0, 9>;
            if (mode == 0 && !merge.low && order == 0) kernel = written ? onepass32_i<4, 0, 0, 0, 5> : onepass32_i<4, 0, 0, 0, 1>;
            if (mode == 0 && merge.low && !merge.up_gain && order == 32 && dec_[0][1].ends8.table) kernel = onepass32_i<4, 0, 0, 0, 3>;
        }
        if (!kernel && written) throw std::runtime_error("INT8: no kernel reads the s8 state in this launch");
        if (!kernel) return false;
        if (lift) { ends8_state_[0] = true; ends8_state_[1] = enc_[0][0].ends8.table != nullptr; }
        if (mode == 0 && merges) ends8_state_[2] = true;
        Block32I block = layer.ends8;
        block.head_table = layer.one16.head_table;
        block.lift_table = layer.one16.lift_table;
        int resident = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, 128, 0), "occupancy");
        const int strips = blocks(w, pooled ? 60 : 62), rows = needed > 0 && needed < h && !pooled && onepass_rows_ ? needed : h;
        const int band = v2_band_ > 0 ? (rows < h ? (rows + blocks(rows, v2_band_) - 1) / blocks(rows, v2_band_) : v2_band_)
                                      : band16(rows, strips, std::max(1, resident), pooled != nullptr);
        if (v2_info_ && !profiling_ && !v2_benching_) {
            cudaFuncAttributes a{};
            check(cudaFuncGetAttributes(&a, kernel), "query a kernel");
            nrlog::tee("one-pass s8 launch mode %d order %d %dx%d: grid %dx%d, band %d, %d registers, %zu bytes, %d CTAs per SM\n",
                       mode, order, w, h, strips, blocks(rows, band), band, a.numRegs, a.sharedSizeBytes, resident);
        }
        kernel<<<dim3(strips, blocks(rows, band)), 128, 0, stream()>>>(lift ? lift : state, head ? head : spare, pooled, w, h, band, block, merge, order, compose);
        std::swap(state, spare);
        mark("dwconv c=32 one pass s8 " + std::to_string(w) + "x" + std::to_string(h) + (merge.low ? " + merge" : "") + (head ? " + head + compose" : lift ? " + lift, pool" : ""));
        return true;
    }
    bool ends8_state_[3] = {};
