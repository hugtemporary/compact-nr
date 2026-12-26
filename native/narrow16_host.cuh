// The host side of the narrow network on the FP16 path (V2): the "fp16.*" tensors of the .narrow file (narrow_file.cuh) packed for
// narrow16_h (narrow16_f16.cuh) and for the two decoder blocks of onepass32_h between 16-channel fields, the run-time parameters
// folded into those weights, and the launch. Included inside the engine's class (engine.cu), whose members it uses; round 5, track h32.
// Without a file, or with one that has no such tensors, narrow16_on_ stays false and nothing of the frame changes.
    // Tiles of 8 hidden units: 6 in the first three blocks, 12 or 8 in `last`, as the file has them.
    int narrow16_tiles(bool last) const { return last ? narrow_file_.at("fp16.last.expand").rows / 8 : 6; }
    Matrix16 narrow16_matrix(const std::string& name, int rows, int columns) const {
        const std::vector<Half> raw = narrow_file_.halves("fp16." + name, rows, columns);
        Matrix16 m{rows, columns, {}};
        for (const Half v : raw) m.v.push_back(__half2float(v));
        return m;
    }
    // [m | m'] with the diagonal `gain` (16 values, "" for none) added to the first 16 columns of m.
    Matrix16 narrow16_linear(const std::string& name, int columns, const std::string& gain) const {
        Matrix16 m = narrow16_matrix(name, 16, columns);
        if (!gain.empty()) {
            const Matrix16 d = narrow16_matrix(gain, 1, 16);
            for (int i = 0; i < 16; ++i) m.v[static_cast<size_t>(i) * columns + i] += d.v[i];
        }
        return m;
    }
    // Block 0 to 2: `first`, encoder.0.0, encoder.0.1; 3: `last`, whose input columns take the factors main_gain (the decoder's state)
    // and full_skip (the output of `first`) of nr_set_params.
    std::vector<unsigned> narrow16_words(int block) const {
        static const char* const names[4] = {"first", "encoder.0.0", "encoder.0.1", "last"};
        const std::string p = names[block];
        const bool last = block == 3;
        const int ht = narrow16_tiles(last), in = last ? 32 : 16;
        Matrix16 expand = narrow16_matrix(p + ".expand", 8 * ht, in), linear = narrow16_linear(p + ".linear", in, block ? p + ".gain" : "");
        if (last) {
            for (Matrix16* m : {&expand, &linear}) {
                for (size_t i = 0; i < m->v.size(); ++i) m->v[i] *= i % 32 < 16 ? params_.main_gain : params_.full_skip;
            }
        }
        const Matrix16 contract = beside(narrow16_matrix(p + ".contract", 16, 8 * ht), linear, 0.89453125f);   // the SiLU's c2
        return narrow16h_table(last, ht, expand, contract, narrow16_matrix(p + ".value", 16, 16),
                               last ? narrow16_matrix("last.head", 4, 32) : beside(narrow16_matrix(p + ".project", 16, 16), narrow16_linear(p + ".linear2", 16, p + ".gain2")));
    }
    // decoder.0.0's skip matrix [32][16] for onepass32_h EDGE 2: output tile q, k chunk c at word 2q + c.
    std::vector<unsigned> narrow16_skip_words() const {
        Matrix16 m = narrow16_matrix("decoder.0.0.skip", 32, 16);
        for (float& v : m.v) v *= params_.skip[0];
        std::vector<unsigned> words(2 * 32 * 4);
        for (int lane = 0; lane < 32; ++lane) for (int i = 0; i < 8; ++i) words[(i / 4 * 32 + lane) * 4 + i % 4] = narrow16h_word(m, i / 2, i % 2, lane);
        return words;
    }
    // Before prepare_resample: the down linear of level 0 is replaced by the file's, for whichever kernel reads the pooled field.
    void prepare_narrow16() {
        if (!narrow_file_.has("fp16.first.expand")) {
            nrlog::line("narrow blocks: not used, the .narrow file has no weights for the FP16 path");
            return;
        }
        if (const int tiles = narrow16_tiles(true); tiles != 8 && tiles != 12) throw std::runtime_error("narrow weights: no FP16 kernel for `last` with " + std::to_string(8 * tiles) + " hidden units");
        const int w = geometry_.padded_width, h = geometry_.padded_height;
        const bool near_padding = w - 1 <= 2 * (geometry_.width - 1) && h - 1 <= 2 * (geometry_.height - 1);   // as pipeline() asks for features_h16
        const bool possible = onepass16_ && !half_ && !rs_old_ && (edge16_ & 3) == 3 && near_padding && edge16_shape() && first_.one16.lift_table &&
            last_.one16.head_table && enc_[0][0].one16.table && enc_[0][1].one16.table && dec_[0][0].one16.table && dec_[0][1].one16.table &&
            onepass_order_ && onepass_merge_ && onepass_pool_ && !(ptx32_stage_ & 192) && !ptx_level(1);
        if (!possible) {
            nrlog::line("narrow blocks: not used, a switch turned a kernel they need off or replaced it (NR_PTX, NR_ONEPASS_*, NR_V2_*)");
            return;
        }
        for (int b = 0; b < 4; ++b) {
            static const char* const names[4] = {"first", "encoder.0.0", "encoder.0.1", "last"};
            const Matrix16 taps = narrow16_matrix(std::string(names[b]) + ".taps", 16, 9);
            std::vector<uint16_t> raw(9 * 16);
            for (int t = 0; t < 9; ++t) for (int c = 0; c < 16; ++c) raw[t * 16 + c] = float_raw(taps.at(c, t));
            Half* device = resources_.allocate<Half>(raw.size());
            check(upload(device, raw.data(), raw.size() * sizeof(uint16_t)), "upload narrow taps");
            narrow16_[b] = Narrow16H{upload_words(narrow16_words(b)), device};
        }
        narrow16_skip_ = upload_words(narrow16_skip_words());
        // decoder.0.1 with the 16-channel output: its table with entries 32 to 35 (the project) replaced.
        const Matrix16 out = narrow16_matrix("decoder.0.1.out", 16, 64);
        std::vector<unsigned> table(40 * 32 * 4);
        check(cudaStreamSynchronize(stream()), "synchronize before reading weights");
        check(cudaMemcpy(table.data(), dec_[0][1].one16.table, table.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "read weights");
        for (int K = 0; K < 2; ++K) for (int q = 0; q < 2; ++q) for (int lane = 0; lane < 32; ++lane) for (int c = 0; c < 4; ++c) {
            table[((32 + 2 * K + q) * 32 + lane) * 4 + c] = narrow16h_word(out, q, 4 * K + c, lane);
        }
        dec_[0][1].one16.table = upload_words(table);
        // The pooled field holds the 16 channels in the kernels' chunk order, then 16 zeros.
        const Matrix16 down = narrow16_matrix("down.0", 64, 16);
        std::vector<uint16_t> wide(64 * 32, 0);
        for (int r = 0; r < 64; ++r) for (int i = 0; i < 16; ++i) wide[r * 32 + i] = float_raw(down.at(r, narrow16h_slot(i)));
        Half* device = resources_.allocate<Half>(wide.size());
        check(upload(device, wide.data(), wide.size() * sizeof(uint16_t)), "upload the narrow down linear");
        down_[0] = device;
        // NR_V2_NARROW, a mask: 1 the encoder's two blocks in one launch (enc16_h) instead of two of narrow16_h;
        // 2 `first` makes its features from the picture and the warped history (warp_h) instead of reading a feature field. The same bits.
        if (const char* v = plan_.env("NR_V2_NARROW")) narrow16_mask_ = std::atoi(v);
        if (const char* band = std::getenv("NR_NARROW_BAND")) narrow16_band_ = std::max(2, std::atoi(band) & ~1);
        narrow16_factors_ = {params_.main_gain, params_.full_skip, params_.skip[0]};
        narrow16_on_ = true;
        nrlog::line("narrow blocks: `first`, encoder.0.0, encoder.0.1 and `last` in a 16-channel state (FP16)");
    }
    // apply_params: the merge gains are inside the weights.
    void narrow16_params() {
        const std::array<float, 3> now = {params_.main_gain, params_.full_skip, params_.skip[0]};
        if (!narrow16_on_ || now == narrow16_factors_) return;
        const std::vector<unsigned> last = narrow16_words(3), skip = narrow16_skip_words();
        narrow16_factors_ = now;
        check(cudaMemcpyAsync(const_cast<unsigned*>(narrow16_[3].table), last.data(), last.size() * 4, cudaMemcpyHostToDevice, stream()), "write narrow weights");
        check(cudaMemcpyAsync(const_cast<unsigned*>(narrow16_skip_), skip.data(), skip.size() * 4, cudaMemcpyHostToDevice, stream()), "write narrow weights");
    }
    // encoder.0.0, encoder.0.1 and the pooling: states_[0] to states_[0] and pool_.
    void encode_narrow16(int w, int h) {
        if (!(narrow16_mask_ & 1)) {
            launch_narrow16(1, 0, states_[0], alt0_, nullptr, nullptr, w, h, h);
            launch_narrow16(2, 2, alt0_, states_[0], pool_, nullptr, w, h, h);
            return;
        }
        constexpr int W = 4;
        const int band = narrow16_band_ ? narrow16_band_ : 48;
        enc16_h<W><<<dim3(blocks(w, 16 * W - 4), blocks(h, band)), 32 * W, v2_pad_, stream()>>>(states_[0], alt0_, pool_, w, h, band, Encoder16H{{narrow16_[1], narrow16_[2]}}, 0);
        std::swap(states_[0], alt0_);
        mark("narrow c=16 " + std::to_string(w) + "x" + std::to_string(h) + " two blocks + pool");
    }
    // mode as narrow16_h; `rows`: rows of the result that are wanted.
    void launch_narrow16(int block, int mode, const Half* src, Half* dst, Half* pooled, const Half* low, int w, int h, int rows) {
        constexpr int W = 4;
        const int most = narrow16_band_ ? narrow16_band_ : 48, inner = 16 * W - (mode >= 2 ? 4 : 2), bands = blocks(rows, most);
        const int band = mode >= 2 ? most : (blocks(rows, bands) + 1) & ~1;
        const Compose32 io{frame_, geometry_, conditioning_, warped_, history_};
        auto run = [&](auto kernel) {
            kernel<<<dim3(blocks(w, inner), blocks(rows, band)), 32 * W, v2_pad_, stream()>>>(src, dst, pooled, low, w, h, band, narrow16_[block], 0, io);
        };
        if (mode == 3 && direct16_) run(narrow16_h<W, 6, 3, 1>);
        else if (mode == 3) run(narrow16_h<W, 6, 3>);
        else if (mode == 2) run(narrow16_h<W, 6, 2>);
        else if (mode == 1 && narrow16_tiles(true) == 8) run(narrow16_h<W, 8, 1>);
        else if (mode == 1) run(narrow16_h<W, 12, 1>);
        else run(narrow16_h<W, 6, 0>);
        const char* what[4] = {"", " last + merge + head + compose", " + pool", " first + pool"};
        mark("narrow c=16 " + std::to_string(w) + "x" + std::to_string(h) + what[mode]);
    }
