// The host side of the narrow network on the FP8 path (V1): the .narrow file (narrow_file.cuh) checked and packed for the kernels of
// narrow16.cuh and last16.cuh and for the readers of their states, the run-time parameters folded into those weights, and the launch.
// Included inside the engine's class (engine.cu), whose members it uses; round 5, from round 4's tracks `prune` and `narrow`.
// Without a file every flag stays false and nothing of the frame changes. NR_NARROW_LATE=0: only `first`, encoder.0.0 and encoder.0.1.
    template<class T> T* narrow_upload(const T* data, size_t count) {
        T* target = resources_.allocate<T>(count);
        check(cudaMemcpyAsync(target, data, count * sizeof(T), cudaMemcpyHostToDevice, stream()), "upload narrow weights");
        check(cudaStreamSynchronize(stream()), "upload narrow weights");
        return target;
    }
    // E4M3 [n][k] in fragment k order -> B registers {b0, b1} per (MMA, lane), k step by k step, n tiles inside.
    static void narrow_words(const uint8_t* w, int n, int k, std::vector<unsigned>& out) {
        for (int s = 0; s < k / 32; ++s) for (int tile = 0; tile < n / 8; ++tile) for (int lane = 0; lane < 32; ++lane) for (int half = 0; half < 2; ++half) {
            unsigned word;
            std::memcpy(&word, w + static_cast<size_t>(8 * tile + lane / 4) * k + 32 * s + 16 * half + 4 * (lane % 4), 4);
            out.push_back(word);
        }
    }
    static Half narrow_half(const nrnarrow::Tensor& t, int i) {
        float v;
        std::memcpy(&v, t.data.data() + 4 * i, 4);
        return __float2half(v);
    }
    // The words of `first`: its features hold the conditioning lanes as one constant (features16.cuh), so the weights of that
    // k follow the lanes (apply_params).
    std::vector<unsigned> narrow_first_words() const {
        std::vector<uint8_t> expand = narrow_tensor("first.expand", 2, 48, 32).data, contract = narrow_tensor("first.contract", 2, 16, 64).data;
        const auto& inverse = narrow_tensor("first.inverse", 0, 1, 4);
        bool standard = true;
        for (int i = 0; i < 6; ++i) standard = standard && __half2float(conditioning_.lanes[i]) == __half2float(default_lanes_[i]);
        if (!standard) {
            auto bias = [&](const nrnarrow::Tensor& t, int row) {
                float w[16], sum;
                std::memcpy(w, t.data.data() + 64 * row, 64);
                sum = w[3];
                for (int i = 0; i < 6; ++i) sum += w[10 + i] * __half2float(conditioning_.lanes[i]);
                return sum;
            };
            const auto &e = narrow_tensor("first.expand.float", 0, 48, 16), &l = narrow_tensor("first.linear.float", 0, 16, 16);
            for (int n = 0; n < 48; ++n) {
                const float v = bias(e, n) / __half2float(narrow_half(inverse, 0));
                expand[n * 32 + 15] = encode_e4m3(v);
                expand[n * 32 + 31] = encode_e4m3(v - decode_e4m3(expand[n * 32 + 15]));
            }
            for (int n = 0; n < 16; ++n) contract[n * 64 + 63] = encode_e4m3(bias(l, n) / __half2float(narrow_half(inverse, 1)));
        }
        std::vector<unsigned> words;
        narrow_words(expand.data(), 48, 32, words);
        narrow_words(contract.data(), 16, 64, words);
        narrow_words(narrow_tensor("first.value", 2, 16, 32).data.data(), 16, 32, words);
        narrow_words(narrow_tensor("first.project", 2, 16, 32).data.data(), 16, 32, words);
        return words;
    }
    const nrnarrow::Tensor& narrow_tensor(const std::string& name, int kind, int rows, int columns) const { return narrow_file_.get(name, kind, rows, columns); }
    // What is wrong with the file for the FP8 path, "" when nothing is: checked before anything is replaced.
    std::string narrow_fault() const {
        try {
            for (const std::string p : {"first", "encoder.0.0", "encoder.0.1"}) {
                narrow_tensor(p + ".expand", 2, 48, 32); narrow_tensor(p + ".contract", 2, 16, 64);
                narrow_tensor(p + ".value", 2, 16, 32); narrow_tensor(p + ".project", 2, 16, 32);
                narrow_tensor(p + ".inverse", 0, 1, 4); narrow_tensor(p + ".taps", 1, 9, 16);
                narrow_tensor(p + ".gain", 1, 1, 16); narrow_tensor(p + ".gain2", 1, 1, 16);
            }
            narrow_tensor("first.expand.float", 0, 48, 16); narrow_tensor("first.linear.float", 0, 16, 16);
            for (const std::string p : {"last.skip", "decoder.0.0.skip"}) { narrow_tensor(p, 2, 32, 32); narrow_tensor(p + ".inverse", 0, 1, 1); }
            narrow_tensor("down.0", 1, 64, 16);
            if (narrow_file_.has("decoder.0.1.out")) {
                const int units = narrow_file_.at("last.expand").rows;
                if (units != 64 && units != 96) return "no kernel for `last` with " + std::to_string(units) + " hidden units";
                narrow_tensor("last.expand", 2, units, 32); narrow_tensor("last.contract", 2, 16, units + 32);
                narrow_tensor("last.value", 2, 16, 32); narrow_tensor("last.project", 2, 8, 64);
                narrow_tensor("last.inverse", 0, 1, 4); narrow_tensor("last.taps", 1, 9, 16);
                narrow_tensor("last.gain", 1, 1, 16); narrow_tensor("last.gain2", 1, 1, 16);
                narrow_tensor("decoder.0.1.out", 2, 16, 96); narrow_tensor("decoder.0.1.out.inverse", 0, 1, 1);
                if (narrow_file_.has("up.0")) narrow_tensor("up.0", 1, 32, 64);
            }
        } catch (const std::exception& error) { return error.what(); }
        return "";
    }
    // Fills narrow_file_ for both paths, before they pack weights (narrow_file.cuh: which file, and the format). A file that was named and
    // does not fit is an error; one that merely lies beside the weights is left out, and the log says so.
    void load_narrow(const wchar_t* weights) {
        const char* named = std::getenv("NR_NARROW");
        if (named && std::strcmp(named, "0") == 0) return;
        std::string fault;
        try {
            const std::filesystem::path path = named ? std::filesystem::path(named) : std::filesystem::path(weights).concat(L".narrow");
            if (!narrow_file_.load(path)) {
                if (named) throw std::runtime_error("cannot open the narrow weights named by NR_NARROW");
                return;
            }
            if (!weights_.count("decoder.0.1.attn.dwconv.weight")) fault = "the weights are not the DWConv model";
            if (fault.empty() && narrow_file_.has("model.down.0")) {
                const std::vector<Half> theirs = narrow_file_.halves("model.down.0", 64, 32);
                std::vector<Half> ours(theirs.size());
                check(cudaMemcpyAsync(ours.data(), weight("down.0.weight", ours.size()), ours.size() * sizeof(Half), cudaMemcpyDeviceToHost, stream()), "read down.0");
                check(cudaStreamSynchronize(stream()), "read down.0");
                double off = 0, all = 0;   // the checkpoints of one training run differ by 3e-7 or less, other models by 1.3e-4 or more
                for (size_t i = 0; i < ours.size(); ++i) {
                    const double x = __half2float(ours[i]), y = __half2float(theirs[i]);
                    off += (x - y) * (x - y);
                    all += y * y;
                }
                if (!(off <= 2e-5 * all)) fault = "it was made for another model file";
            }
            if (fault.empty() && fp8_) fault = narrow_fault();
            if (fault.empty() && !fp8_ && !narrow_file_.has("fp16.first.expand")) {   // else its presence alone would cost the INT8 ends and the small memory layout
                nrlog::line("narrow blocks: not used, the .narrow file has no weights for the FP16 path");
                narrow_file_.clear();
                return;
            }
        } catch (const std::exception& error) {
            if (named) throw;
            fault = error.what();
        }
        if (fault.empty()) return;
        if (named) throw std::runtime_error("the narrow weights named by NR_NARROW: " + fault);
        nrlog::line("WARNING: the .narrow file beside the weights is not used: %s", fault.c_str());
        narrow_file_.clear();
    }
    // Uploads the FP8 path's weights and switches it to the narrow blocks.
    void prepare_narrow() {
        if (narrow_file_.empty()) return;
        // The kernels around them are the default ones: with any of these off, the blocks run in 32 channels.
        const bool possible = first_.one.lift_table && last_.one.head_table && last_.terms32 == 111 && dec_[0][0].terms32 == 111 && onepass_order_ &&
            onepass_merge_ && onepass_pool_ && onepass_skip8_ && !onepass_compose_ && !rs_old_ && (pair_ & 35) == 35 && can_pair(enc_[1]);
        if (!possible) {
            nrlog::line("narrow early blocks: not used, a switch turned a kernel they need off");
            return;
        }
        if (const char* pair = plan_.env("NR_NARROW_PAIR")) narrow_pair_ = std::strcmp(pair, "0") != 0;
        if (const char* band = std::getenv("NR_NARROW_BAND")) narrow_band_ = std::atoi(band) & ~1;
        const char* names[3] = {"first", "encoder.0.0", "encoder.0.1"};
        for (int b = 0; b < 3; ++b) {
            const std::string p = names[b];
            std::vector<unsigned> words;
            if (b == 0) words = narrow_first_words();
            else for (const char* layer : {".expand", ".contract", ".value", ".project"}) {
                const int n = layer[1] == 'e' ? 48 : 16, k = layer[1] == 'c' ? 64 : 32;
                narrow_words(narrow_tensor(p + layer, 2, n, k).data.data(), n, k, words);
            }
            Narrow16& out = narrow_[b];
            out.table = narrow_upload(words.data(), words.size());
            narrow_constants(p, out);
        }
        // The readers: the skip matrices of `last` and of decoder.0.0 with their factor (nr_set_params), the down linear.
        const char* readers[2] = {"last.skip", "decoder.0.0.skip"};
        for (int i = 0; i < 2; ++i) {
            std::vector<unsigned> words;
            narrow_words(narrow_tensor(readers[i], 2, 32, 32).data.data(), 32, 32, words);
            narrow_skip_[i] = narrow_upload(words.data(), words.size());
            if (i == 1) {   // duo32_e4: lane j of a warp holds channels 8 q + 2 j where onepass32_e4 has 8 j + 2 q
                const std::vector<uint8_t>& from = narrow_tensor(readers[i], 2, 32, 32).data;
                std::vector<uint8_t> rows(from.size());
                for (int r = 0; r < 32; ++r) std::memcpy(rows.data() + 32 * r, from.data() + 32 * (r / 2 % 4 * 8 + r / 8 * 2 + r % 2), 32);
                std::vector<unsigned> fm;
                narrow_words(rows.data(), 32, 32, fm);
                narrow_skip_duo_ = narrow_upload(fm.data(), fm.size());
            }
            Gain gain{i == 0 ? -1 : 0};
            gain.values.assign(32, narrow_half(narrow_tensor(std::string(readers[i]) + ".inverse", 0, 1, 1), 0));
            gain.device = narrow_upload(gain.values.data(), 32);
            narrow_gain_[i] = gain.device;
            gains_.push_back(std::move(gain));
        }
        // Down linear (pair.cuh, IN 5): 32 k of operand (the state's two terms) against the first term of the weights, then the
        // same 32 k against the rest of them.
        const Half* down = reinterpret_cast<const Half*>(narrow_tensor("down.0", 1, 64, 16).data.data());
        float largest = 0;
        for (int i = 0; i < 64 * 16; ++i) largest = std::max(largest, std::fabs(__half2float(down[i])));
        const int e = 4 - static_cast<int>(std::floor(std::log2(largest)));
        std::vector<Byte> wide(64 * 64);
        for (int n = 0; n < 64; ++n) for (int p = 0; p < 32; ++p) {
            const float v = std::ldexp(__half2float(down[n * 16 + p % 16]), p < 16 ? e : e - 4);
            wide[n * 64 + p] = encode_e4m3(v);
            wide[n * 64 + 32 + p] = encode_e4m3(v - decode_e4m3(wide[n * 64 + p]));
        }
        narrow_down_ = repack(QW{narrow_upload(wide.data(), wide.size()), __float2half(std::ldexp(1.f / state_scale, -e)), nullptr}, 64 * 64, 64, true);
        narrow_on_ = true;
        // The decoder's 32-channel blocks and `last` (narrow16_e4 MODE 4, 0, 5), when the file has them. NR_NARROW_LATE=0: not used.
        const char* late = std::getenv("NR_NARROW_LATE");
        if (narrow_file_.has("decoder.0.1.out") && !(late && std::strcmp(late, "0") == 0) && dec_[0][1].terms32 == 111 && (pair_ & 4) && two_up(0)) {
            {
                const std::string p = "last";
                const std::vector<unsigned> words = narrow_last_words();
                Narrow16& out = narrow_[3];
                out.table = narrow_upload(words.data(), words.size());
                narrow_constants(p, out);
                narrow_tiles_[3] = narrow_file_.at(p + ".expand").rows / 8;
                // last16_e4 takes the taps by value, times the value rows' inverse scale.
                const Half* taps = reinterpret_cast<const Half*>(narrow_tensor(p + ".taps", 1, 9, 16).data.data());
                for (int k = 0; k < 9; ++k) for (int i = 0; i < 16; ++i) {
                    reinterpret_cast<Half*>(&narrow_taps_.v[k][i % 8 / 2].v[i / 8])[i % 2] = __float2half(__half2float(taps[k * 16 + i]) * __half2float(out.value_inverse));
                }
            }
            // decoder.0.1 writes the 16 channels itself (onepass32_e4 MODE 4).
            std::vector<unsigned> words;
            narrow_words(narrow_tensor("decoder.0.1.out", 2, 16, 96).data.data(), 16, 96, words);
            dec_[0][1].one.head_table = narrow_upload(words.data(), words.size());
            dec_[0][1].one.head_inverse = narrow_half(narrow_tensor("decoder.0.1.out.inverse", 0, 1, 1), 0);
            // The up linear in front of the decoder: the model's, times the fit's 32 x 32 correction of what the FP8 path hands it.
            if (narrow_file_.has("up.0")) {
                const QW q = quantize_host(narrow_upload(reinterpret_cast<const Half*>(narrow_tensor("up.0", 1, 32, 64).data.data()), 32 * 64), 32, 64, 1, 1.f);
                const int count = 32 * 64;
                Byte* fm = resources_.allocate<Byte>(2 * count);
                reorder_fm<<<blocks(count), threads, 0, stream()>>>(q.w, fm, count, 64);
                reorder_fm<<<blocks(count), threads, 0, stream()>>>(q.second, fm + count, count, 64);
                check(cudaGetLastError(), "reorder the narrow file's up linear");
                fup_[0] = QW{fm, q.inverse, fm + count};
                if (wup_[0].w) {   // dw_b reads the same matrix in unit order
                    wup_[0] = repack(q, count, 64, true);
                    wup2_[0] = repack(QW{q.second, q.inverse, nullptr}, count, 64, true);
                }
            }
            narrow_late_ = true;
        }
        nrlog::line("narrow blocks: `first`, encoder.0.0 and encoder.0.1%s in a 16-channel state", narrow_late_ ? " and `last`" : "");
    }
    // Scales, gains and taps of a narrow block.
    void narrow_constants(const std::string& p, Narrow16& out) {
        const auto& inverse = narrow_tensor(p + ".inverse", 0, 1, 4);
        out.expand_inverse = narrow_half(inverse, 0);
        out.contract_inverse = narrow_half(inverse, 1);
        out.value_inverse = narrow_half(inverse, 2);
        out.project_inverse = narrow_half(inverse, 3);
        const float s = __half2float(out.expand_inverse);
        out.silu[0] = __float2half(4.f / s);
        out.silu[1] = __float2half(-s * s / 16.f);
        out.silu[2] = __float2half(s / 2.f);
        auto halves = [&](const std::string& name, int rows) {
            return narrow_upload(reinterpret_cast<const Half*>(narrow_tensor(name, 1, rows, 16).data.data()), rows * 16);
        };
        out.gain = halves(p + ".gain", 1);
        out.gain2 = halves(p + ".gain2", 1);
        out.taps = halves(p + ".taps", 9);
    }
    // The words of `last`. The merge gains are inside its weights, so the run-time factors (nr_set_params) are applied to
    // the columns that read each input: main_gain and full_skip_gain.
    std::vector<unsigned> narrow_last_words() const {
        const std::string p = "last";
        std::vector<unsigned> words;
        auto add = [&](const std::string& name, int columns, int first, float low, float high) {
            const nrnarrow::Tensor& t = narrow_file_.at(name);
            if (t.kind != 2 || t.rows % 8 || t.columns % 32 || (columns && t.columns != columns)) throw std::runtime_error("narrow weights: invalid tensor " + name);
            std::vector<uint8_t> w = t.data;
            const int n = t.rows, k = t.columns;
            if (low != 1.f || high != 1.f) {
                const int start = first < 0 ? k + first : first;
                for (int i = 0; i < n; ++i) for (int c = start; c < start + 32; ++c) {
                    uint8_t& code = w[i * k + c];
                    code = encode_e4m3(decode_e4m3(code) * (c - start < 16 ? low : high));
                }
            }
            narrow_words(w.data(), n, k, words);
        };
        const float low = params_.main_gain, high = params_.full_skip;
        add(p + ".expand", 32, 0, low, high);
        add(p + ".contract", 0, -32, low, high);
        add(p + ".value", 32, 0, 1.f, 1.f);
        add(p + ".project", 64, 0, 1.f, 1.f);
        return words;
    }
    // One narrow block. mode 3: src the feature field, dst E4M3; 0 and 2: FP16 states.
    // 4: the decoder's first block, `low` the up linear's output; 5: `last`, `low` the decoder's state, dst the head. `needed`: rows to
    // compute (0: all).
    void launch_narrow(int index, int mode, const void* src, void* dst, Half* pooled, int w, int h, const Half* low = nullptr, int needed = 0) {
        constexpr int W = 4;
        const bool pool = mode == 2 || mode == 3;
        const int inner = 16 * W - (pool ? 4 : 2), most = narrow_band_ ? narrow_band_ : mode == 2 ? 72 : 36;
        const int rows = needed > 0 && needed < h && !pool ? needed : h, bands = blocks(rows, most), band = pool ? most : (rows + bands - 1) / bands;
        auto run = [&](auto kernel) {
            kernel<<<dim3(blocks(w, inner), bands), 32 * W, 0, stream()>>>(
                static_cast<const Byte*>(src), static_cast<Byte*>(dst), pooled, low, w, h, band, narrow_[index], 0);
        };
        switch (mode * 100 + narrow_tiles_[index]) {
            case 306: run(narrow16_e4<W, 6, 3>); break;
            case 206: run(narrow16_e4<W, 6, 2>); break;
            case 6: run(narrow16_e4<W, 6, 0>); break;
            case 508: run(narrow16_e4<W, 8, 5>); break;
            case 512: run(narrow16_e4<W, 12, 5>); break;
            default: throw std::runtime_error("no narrow kernel of this hidden size");
        }
        const char* what[6] = {"", "", " + pool", " first + pool", " + merge", " last + merge + head"};
        mark("narrow c=16 " + std::to_string(w) + "x" + std::to_string(h) + what[mode]);
    }
    // encoder.0.0 and encoder.0.1 with the pooling in one kernel (enc16.cuh), from `state` into `spare`; the pointers are then exchanged.
    void launch_narrow_pair(Half*& state, Half*& spare, Half* pooled, int w, int h) {
        constexpr int W = 4;
        const auto kernel = enc16_e4<W, 6>;
        int resident = 0, sms = 0;
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, 32 * W, 0), "occupancy");
        check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, resources_.device), "query the SM count");
        const int strips = blocks(w, 16 * W - 4);
        int each = std::max(1, resident);                    // as duo32: what the card holds at once, at least 16 rows each on average
        while (each > 1 && strips * h < 16 * each * sms) --each;
        const int jobs = std::max(1, std::min(each * sms, strips * h / 2)), round = std::min(jobs, sms);
        kernel<<<jobs, 32 * W, 0, stream()>>>(resources_.texture(state, size_t(w) * h * 32, 2), spare, pooled, w, h, h, jobs, round, narrow_[1], narrow_[2], 0, nullptr, 0);
        std::swap(state, spare);
        mark("narrow c=16 two blocks " + std::to_string(w) + "x" + std::to_string(h) + " + pool");
    }
