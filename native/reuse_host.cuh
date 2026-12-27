// The host side of reuse.cuh (NR_REUSE=1), included inside the engine's class.
    // Which engines can: the global stage in one state from its down linear to its up linear, on this project's kernels.
    void reuse_setup(int tokens) {
        const char* on = std::getenv("NR_REUSE");
        if (!on || std::atoi(on) == 0) return;
        const bool fm = global_e4_ && global_fm_ && global_folded(), half = !fp8_ && g16_ && g16_down_[levels - 1] && g16_up_[levels - 1];
        if (!(fm || half) || ptx_stage_ || ptx8_stage_ || ptx_natural_ || stats_ || global_skip_ || global_.size() != 8) {
            nrlog::line("NR_REUSE: not used, a switch replaced the global blocks' kernels");
            return;
        }
        const size_t cells = static_cast<size_t>(blocks(tokens, 16)) * 16 * 1024;
        reuse_entry_ = resources_.allocate<Half>(cells);
        for (int half_of = 0; half_of < 2; ++half_of) {
            reuse_delta_[half_of] = resources_.allocate<Half>(cells);
            std::vector<float> product(1024, 1.f);
            for (int b = 4 * half_of; b < 4 * half_of + 4; ++b) for (const Half* gain : {global_[b].ffn_gain, global_[b].attention_gain}) {
                std::vector<Half> values(1024);
                check(cudaMemcpyAsync(values.data(), gain, values.size() * sizeof(Half), cudaMemcpyDeviceToHost, stream()), "read a gain");
                check(cudaStreamSynchronize(stream()), "read a gain");
                for (int c = 0; c < 1024; ++c) product[c] *= __half2float(values[c]);
            }
            float* device = resources_.allocate<float>(1024);
            check(upload(device, product.data(), product.size() * sizeof(float)), "upload the gains' product");
            reuse_gain_[half_of] = device;
        }
        reuse_on_ = true;
    }
    // store, apply: -1, or which four blocks' D.
    void reuse_step(int tokens, int store, int apply, bool keep) {
        const int tiles = blocks(tokens, 16);
        Reuse r{fp8_ ? global_state_fm_ : g16_state_, fp8_ ? global_state8_ : nullptr, reuse_entry_, store < 0 ? nullptr : reuse_delta_[store], store < 0 ? nullptr : reuse_gain_[store],
                apply < 0 ? nullptr : reuse_delta_[apply], apply < 0 ? nullptr : reuse_gain_[apply], keep};
        if (fp8_) global_reuse<true><<<blocks(tiles * 1024), threads, 0, stream()>>>(r, tiles, 1024);
        else global_reuse<false><<<blocks(tiles * 2048), threads, 0, stream()>>>(r, tiles, 1024);
        mark("global c=1024 reuse");
    }
    void global_blocks(int w, int h) {
        const int tokens = w * h;
        auto run = [&](int from) { for (int b = from; b < from + 4; ++b) transform(states_[levels], w, h, global_[b]); };
        if (!reuse_on_) { for (const auto& block : global_) transform(states_[levels], w, h, block); return; }
        if (reuse_phase_ == 2) {
            reuse_step(tokens, -1, 0, true);
            // INT8: the image that block 3's last epilogue would have written.
            if (!fp8_ && (int8_ & 1)) {
                const int tiles = blocks(tokens, 16);
                global_image8<<<blocks(1024 * tiles), threads, 0, stream()>>>(g16_state_, reinterpret_cast<Byte*>(g16_hidden_) + static_cast<size_t>(tiles) * 16 * 4 * 1024, global_[3].i8.next, tiles, 1024);
            }
            run(4);
            reuse_step(tokens, 1, -1, false);
            return;
        }
        reuse_step(tokens, -1, -1, true);
        run(0);
        if (reuse_phase_ == 1) { reuse_step(tokens, 0, 1, false); return; }
        reuse_step(tokens, 0, -1, true);
        run(4);
        reuse_step(tokens, 1, -1, false);
    }
    // Behind the capture of the full frame: the same for the other two.
    void reuse_capture() {
        if (!reuse_on_) return;
        cudaGraph_t full = resources_.graph;
        cudaGraphExec_t replay = resources_.replay;
        reuse_replay_[0] = replay;
        for (int phase = 1; phase < 3; ++phase) {
            reuse_phase_ = phase;
            check(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeThreadLocal), "begin CUDA graph capture");
            cudaGraph_t made = nullptr;
            try { pipeline(); } catch (...) { cudaStreamEndCapture(stream(), &made); throw; }
            check(cudaStreamEndCapture(stream(), &made), "end CUDA graph capture");
            resources_.more_graphs.push_back(made);
            resources_.graph = made;
            resources_.replay = nullptr;
            if (!flow_replay()) check(cudaGraphInstantiate(&resources_.replay, made, nullptr, nullptr, 0), "instantiate CUDA graph");
            reuse_replay_[phase] = resources_.replay;
            resources_.more_replays.push_back(resources_.replay);
            resources_.graph = full;
            resources_.replay = replay;
        }
        reuse_phase_ = 0;
        reuse_full_ = 2;
        nrlog::line("NR_REUSE: half of the global blocks each frame, the other half from the frame before; the first two frames after a reset or a change of parameters in full");
    }
    // The graph of this frame. `history`: the frame has one.
    cudaGraphExec_t reuse_pick(bool history) {
        if (!reuse_on_) return resources_.replay;
        if (!history) reuse_full_ = 2;   // the first frame, and the next, whose input is the first with a history
        if (reuse_full_ > 0) { --reuse_full_; return reuse_replay_[0]; }
        reuse_odd_ = !reuse_odd_;
        return reuse_replay_[reuse_odd_ ? 2 : 1];
    }
    bool reuse_on_ = false, reuse_odd_ = false;
    int reuse_phase_ = 0, reuse_full_ = 0;   // the pass that is recorded: 0 full, 1 even, 2 odd; full frames still to come
    Half *reuse_entry_ = nullptr, *reuse_delta_[2] = {};
    float* reuse_gain_[2] = {};
    cudaGraphExec_t reuse_replay_[3] = {};
