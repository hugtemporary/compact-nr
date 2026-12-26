// NR_GDIAG=<mask>: diagnostics of the global stage (1024 channels) built from the captured CUDA graph, on stderr at
// creation (swarm/r3/global/REPORT.md). Diagnostic only, like NR_NODES: the state buffers hold garbage afterwards.
// Every time is the difference of two graphs with different numbers of copies of a node sequence, launched in
// alternation, so the cost of a graph launch and the drift of the machine cancel.
//   1  the stage's nodes: each alone with the same weights (as NR_NODES), each kind as a chain of its eight
//      launches (eight weight sets, as in a frame), the 40 in frame order, the 40 as plain stream launches
//   2  the whole frame with and without the stage's nodes
//   4  one copy of the stage after an idle gap of 0, 2, 8, 30 ms (clock and power state)
//   8  the stage's nodes grouped by kind (eight expands, eight contracts, ...) against frame order
//  16  the frame without the stage, then the stage, as two launches (does the stage pay for what runs before it)

inline void global_diag(cudaGraph_t captured, cudaStream_t on, int mask) {
    auto ok = [](CUresult r, const char* what) {
        if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("global diag: ") + what + " (" + std::to_string(r) + ")");
    };
    CUgraph graph = reinterpret_cast<CUgraph>(captured);
    CUstream stream = reinterpret_cast<CUstream>(on);
    size_t count = 0;
    ok(cuGraphGetNodes(graph, nullptr, &count), "count");
    std::vector<CUgraphNode> nodes(count);
    ok(cuGraphGetNodes(graph, nodes.data(), &count), "list");
    std::unordered_map<CUgraphNode, CUgraphNode> next;
    CUgraphNode head = nullptr;
    for (CUgraphNode node : nodes) {
        size_t n = 0;
        ok(cuGraphNodeGetDependencies(node, nullptr, nullptr, &n), "dependencies");
        if (n == 0) { head = node; continue; }
        if (n > 1) throw std::runtime_error("global diag: the graph is not a chain");
        CUgraphNode before = nullptr;
        CUgraphEdgeData edge{};
        ok(cuGraphNodeGetDependencies(node, &before, &edge, &n), "dependency");
        next.emplace(before, node);
    }
    std::vector<CUgraphNode> ordered;
    for (CUgraphNode at = head; at; ) {
        ordered.push_back(at);
        auto it = next.find(at);
        at = it == next.end() ? nullptr : it->second;
    }
    if (ordered.size() != nodes.size()) throw std::runtime_error("global diag: the graph is not a chain");
    // kind: 0 other stage, 1 expand, 2 contract, 3 qkv, 4 attention, 5 project, 6 pool, 7 down, 8 up
    struct Entry { CUgraphNodeType type; std::string name; CUDA_KERNEL_NODE_PARAMS kernel{}; CUDA_MEMSET_NODE_PARAMS set{}; CUDA_MEMCPY3D copy{}; int kind = 0; };
    std::vector<Entry> entries(count);
    static const char* kinds[] = {"other", "expand", "contract", "qkv", "attention", "project", "pool", "down", "up"};
    for (size_t i = 0; i < count; ++i) {
        Entry& e = entries[i];
        ok(cuGraphNodeGetType(ordered[i], &e.type), "type");
        if (e.type == CU_GRAPH_NODE_TYPE_KERNEL) {
            ok(cuGraphKernelNodeGetParams(ordered[i], &e.kernel), "kernel parameters");
            const char* name = nullptr;
            e.name = cuFuncGetName(&name, e.kernel.func) == CUDA_SUCCESS && name ? name : "?";
            size_t at = e.name.find("global_dense_e4I");
            if (e.name.find("global_attention_fm") != std::string::npos) e.kind = 4;
            else if (e.name.find("global_pool_fm") != std::string::npos) e.kind = 6;
            else if (e.name.find("global_stage") != std::string::npos) e.kind = 1;   // fused forms: counted with the blocks
            else if (at != std::string::npos) {
                int values[5] = {0, 0, 0, 0, 0}, n = 0;
                for (size_t p = at + 16; n < 5 && e.name.compare(p, 2, "Li") == 0; ++n) {
                    p += 2;
                    while (std::isdigit(static_cast<unsigned char>(e.name[p]))) values[n] = values[n] * 10 + (e.name[p++] - '0');
                    ++p;
                }
                static const int of_mode[] = {1, 2, 3, 5, 7, 8, 0};
                e.kind = of_mode[std::min(values[2], 6)];
            }
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMSET) {
            ok(cuGraphMemsetNodeGetParams(ordered[i], &e.set), "memset parameters");
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMCPY) {
            ok(cuGraphMemcpyNodeGetParams(ordered[i], &e.copy), "memcpy parameters");
        }
    }
    CUevent events[2];
    for (CUevent& event : events) ok(cuEventCreate(&event, CU_EVENT_DEFAULT), "event");
    CUcontext context = nullptr;
    ok(cuCtxGetCurrent(&context), "context");
    using Seq = std::vector<int>;
    auto make = [&](const Seq& seq, int copies) {
        CUgraph g = nullptr;
        ok(cuGraphCreate(&g, 0), "create");
        CUgraphNode last = nullptr;
        for (int k = 0; k < copies; ++k) {
            for (int i : seq) {
                const Entry& e = entries[i];
                CUgraphNode node = nullptr;
                if (e.type == CU_GRAPH_NODE_TYPE_KERNEL) ok(cuGraphAddKernelNode(&node, g, &last, last ? 1 : 0, &e.kernel), "add kernel");
                else if (e.type == CU_GRAPH_NODE_TYPE_MEMSET) ok(cuGraphAddMemsetNode(&node, g, &last, last ? 1 : 0, &e.set, context), "add memset");
                else if (e.type == CU_GRAPH_NODE_TYPE_MEMCPY) ok(cuGraphAddMemcpyNode(&node, g, &last, last ? 1 : 0, &e.copy, context), "add memcpy");
                else ok(cuGraphAddEmptyNode(&node, g, &last, last ? 1 : 0), "add empty");
                last = node;
            }
        }
        CUgraphExec exec = nullptr;
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
        cuGraphDestroy(g);
        return exec;
    };
    auto once = [&](CUgraphExec exec) {
        ok(cuEventRecord(events[0], stream), "record");
        ok(cuGraphLaunch(exec, stream), "launch");
        ok(cuEventRecord(events[1], stream), "record");
        ok(cuEventSynchronize(events[1]), "synchronize");
        float t = 0;
        ok(cuEventElapsedTime(&t, events[0], events[1]), "elapsed");
        return t;
    };
    auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    int repeats = 9;
    if (const char* r = std::getenv("NR_GDIAG_REPEAT")) repeats = std::max(1, std::atoi(r));
    // ms per copy of the sequence inside a graph
    auto per_copy = [&](const Seq& seq, int low, int high) {
        CUgraphExec a = make(seq, low), b = make(seq, high);
        std::vector<float> ta, tb;
        once(a); once(b);
        for (int r = 0; r < repeats; ++r) { ta.push_back(once(a)); tb.push_back(once(b)); }
        cuGraphExecDestroy(a); cuGraphExecDestroy(b);
        return (median(tb) - median(ta)) / (high - low);
    };
    auto stream_copies = [&](const Seq& seq, int copies) {
        ok(cuEventRecord(events[0], stream), "record");
        for (int k = 0; k < copies; ++k) {
            for (int i : seq) {
                const CUDA_KERNEL_NODE_PARAMS& p = entries[i].kernel;
                ok(cuLaunchKernel(p.func, p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX, p.blockDimY, p.blockDimZ, p.sharedMemBytes, stream, p.kernelParams, p.extra), "launch kernel");
            }
        }
        ok(cuEventRecord(events[1], stream), "record");
        ok(cuEventSynchronize(events[1]), "synchronize");
        float t = 0;
        ok(cuEventElapsedTime(&t, events[0], events[1]), "elapsed");
        return t;
    };
    Seq stage, blocks_only, rest, all;
    std::array<Seq, 9> of_kind;
    for (size_t i = 0; i < count; ++i) {
        all.push_back(static_cast<int>(i));
        of_kind[entries[i].kind].push_back(static_cast<int>(i));
        if (entries[i].kind) stage.push_back(static_cast<int>(i)); else rest.push_back(static_cast<int>(i));
        if (entries[i].kind >= 1 && entries[i].kind <= 5) blocks_only.push_back(static_cast<int>(i));
    }
    nrlog::tee("NR_GDIAG %zu nodes, %zu of the global stage (%zu in the blocks); median of %d\n", count, stage.size(), blocks_only.size(), repeats);
    if (mask & 1) {
        double hot_sum = 0, cold_sum = 0;
        for (int kind = 1; kind < 9; ++kind) {
            const Seq& s = of_kind[kind];
            if (s.empty()) continue;
            std::vector<float> hot;
            for (int i : s) hot.push_back(per_copy({i}, 4, 20));
            float cold = per_copy(s, 2, 6) / s.size();
            float mean = 0;
            for (float t : hot) mean += t / hot.size();
            const CUDA_KERNEL_NODE_PARAMS& p = entries[s[0]].kernel;
            nrlog::tee("  %-9s x%zu grid %4ux%-3u block %3u: same weights %.4f ms (min %.4f max %.4f), chain of the kind %.4f ms\n", kinds[kind], s.size(),
                         p.gridDimX, p.gridDimY, p.blockDimX, mean, *std::min_element(hot.begin(), hot.end()), *std::max_element(hot.begin(), hot.end()), cold);
            hot_sum += mean * s.size();
            cold_sum += cold * s.size();
        }
        float order = per_copy(stage, 2, 6), blocks = per_copy(blocks_only, 2, 6);
        std::vector<float> few, many;
        stream_copies(stage, 1);
        for (int r = 0; r < repeats; ++r) { few.push_back(stream_copies(stage, 2)); many.push_back(stream_copies(stage, 6)); }
        nrlog::tee("  stage: sum of nodes alone %.3f ms, sum of kind chains %.3f ms, frame order in a graph %.3f ms (blocks only %.3f), frame order as stream launches %.3f ms\n",
                     hot_sum, cold_sum, order, blocks, (median(many) - median(few)) / 4);
    }
    if (mask & 2) {
        CUgraphExec with = make(all, 1), without = make(rest, 1), alone = make(stage, 1);
        std::vector<float> a, b, c;
        once(with); once(without); once(alone);
        for (int r = 0; r < 3 * repeats; ++r) { a.push_back(once(with)); b.push_back(once(without)); c.push_back(once(alone)); }
        nrlog::tee("  frame %.3f ms, frame without the stage %.3f ms: the stage costs %.3f ms inside the frame; alone as one graph launch %.3f ms\n",
                     median(a), median(b), median(a) - median(b), median(c));
        float f2 = per_copy(all, 1, 3), r2 = per_copy(rest, 1, 3);
        nrlog::tee("  by copies: frame %.3f ms, without the stage %.3f ms, stage %.3f ms\n", f2, r2, f2 - r2);
        cuGraphExecDestroy(with); cuGraphExecDestroy(without); cuGraphExecDestroy(alone);
    }
    if (mask & 4) {
        CUgraphExec alone = make(stage, 1), expand = make({of_kind[1][0]}, 1);
        once(alone);
        for (int gap : {0, 1, 2, 4, 8, 16, 30, 100}) {
            std::vector<float> t, u;
            for (int r = 0; r < 2 * repeats; ++r) {
                if (gap) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
                t.push_back(once(alone));
                if (gap) std::this_thread::sleep_for(std::chrono::milliseconds(gap));
                u.push_back(once(expand));
            }
            std::sort(t.begin(), t.end());
            nrlog::tee("  idle %3d ms before: stage as one launch %.3f ms (min %.3f, max %.3f); one expand %.4f ms\n", gap, median(t), t.front(), t.back(), median(u));
        }
        cuGraphExecDestroy(alone); cuGraphExecDestroy(expand);
    }
    if (mask & 8) {
        Seq grouped;
        for (int kind = 1; kind <= 5; ++kind) grouped.insert(grouped.end(), of_kind[kind].begin(), of_kind[kind].end());
        float a = per_copy(blocks_only, 2, 6), b = per_copy(grouped, 2, 6);
        nrlog::tee("  blocks in frame order %.3f ms, grouped by kind %.3f ms\n", a, b);
    }
    if (mask & 16) {
        // the nodes before the stage, then the stage: one launch each, the stage timed by its own events
        Seq before;
        for (size_t i = 0; i < count && entries[i].kind == 0; ++i) before.push_back(static_cast<int>(i));
        CUgraphExec first = make(before, 1), alone = make(stage, 1);
        std::vector<float> cold, warm;
        once(alone);
        for (int r = 0; r < 2 * repeats; ++r) {
            ok(cuGraphLaunch(first, stream), "launch");
            cold.push_back(once(alone));
            warm.push_back(once(alone));
        }
        nrlog::tee("  stage as one launch right after the %zu nodes before it %.3f ms, right after itself %.3f ms\n", before.size(), median(cold), median(warm));
        cuGraphExecDestroy(first); cuGraphExecDestroy(alone);
    }
    if (mask & 32) {
        // T(n) of n copies in one graph launch: the fixed cost of a launch and any ramp show as a curve that is not a line
        auto curve = [&](const char* what, const Seq& seq) {
            nrlog::tee("  T(n), %s:", what);
            float last = 0; int last_n = 0;
            for (int n : {1, 2, 4, 8, 16, 32, 64, 128}) {
                int copies = std::max(1, n / static_cast<int>(seq.size()));
                CUgraphExec x = make(seq, copies);
                std::vector<float> t;
                once(x);
                for (int r = 0; r < repeats; ++r) t.push_back(once(x));
                cuGraphExecDestroy(x);
                int total = copies * static_cast<int>(seq.size());
                if (total == last_n) continue;
                nrlog::tee(" %d: %.3f (%.4f)", total, median(t), last_n ? (median(t) - last) / (total - last_n) : 0.f);
                last = median(t); last_n = total;
            }
            nrlog::tee("\n");
        };
        curve("expand 0", {of_kind[1][0]});
        curve("expand 7", {of_kind[1][7]});
        curve("expands in rotation", of_kind[1]);
        curve("expand 0, 1 alternating", {of_kind[1][0], of_kind[1][1]});
        curve("contract 0", {of_kind[2][0]});
        curve("contracts in rotation", of_kind[2]);
        curve("expand 0, contract 0", {of_kind[1][0], of_kind[2][0]});
        curve("qkv 0", {of_kind[3][0]});
        curve("qkvs in rotation", of_kind[3]);
        curve("project 0", {of_kind[5][0]});
        curve("projects in rotation", of_kind[5]);
        curve("attention 0", {of_kind[4][0]});
        curve("attentions in rotation", of_kind[4]);
        curve("blocks in frame order", blocks_only);
    }
    if (mask & 64) {
        // The frame as one graph launch against the same nodes cut into several graphs launched back to back
        // (swarm/r3/global/probe/stall.cu: a graph launch that runs longer than about 0.6 ms loses 0.18 ms once).
        using Parts = std::vector<CUgraphExec>;
        auto cut = [&](const Seq& seq, const std::vector<int>& ends) {
            Parts parts;
            int at = 0;
            for (int end : ends) { parts.push_back(make(Seq(seq.begin() + at, seq.begin() + end), 1)); at = end; }
            return parts;
        };
        auto by_count = [&](const Seq& seq, int c) {
            std::vector<int> ends;
            for (int end = c; end < static_cast<int>(seq.size()); end += c) ends.push_back(end);
            ends.push_back(static_cast<int>(seq.size()));
            return ends;
        };
        std::vector<float> cost(count);
        for (size_t i = 0; i < count; ++i) cost[i] = per_copy({static_cast<int>(i)}, 2, 6);
        auto by_time = [&](const Seq& seq, float limit) {
            std::vector<int> ends;
            float sum = 0;
            for (int i = 0; i < static_cast<int>(seq.size()); ++i) {
                if (sum > 0 && sum + cost[seq[i]] > limit) { ends.push_back(i); sum = 0; }
                sum += cost[seq[i]];
            }
            ends.push_back(static_cast<int>(seq.size()));
            return ends;
        };
        struct Variant { std::string name; Parts parts; std::vector<float> gpu, host; };
        std::vector<Variant> variants;
        auto add = [&](const std::string& name, const Seq& seq, const std::vector<int>& ends) {
            variants.push_back({name + " (" + std::to_string(ends.size()) + " launches)", cut(seq, ends), {}, {}});
        };
        for (const auto* which : {&all, &stage}) {
            const char* tag = which == &all ? "frame" : "stage";
            add(std::string(tag) + ", one graph", *which, {static_cast<int>(which->size())});
            for (int c : {1, 2, 4, 8, 16}) add(std::string(tag) + ", graphs of " + std::to_string(c) + " nodes", *which, by_count(*which, c));
            for (float limit : {0.15f, 0.3f, 0.45f, 0.6f, 1.0f, 2.0f}) {
                char text[64]; std::snprintf(text, sizeof text, "%s, graphs of at most %.2f ms", tag, limit);
                add(text, *which, by_time(*which, limit));
            }
        }
        for (int r = 0; r < repeats + 1; ++r) {
            for (Variant& v : variants) {
                ok(cuEventRecord(events[0], stream), "record");
                auto start = std::chrono::steady_clock::now();
                for (CUgraphExec part : v.parts) ok(cuGraphLaunch(part, stream), "launch");
                float host = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
                ok(cuEventRecord(events[1], stream), "record");
                ok(cuEventSynchronize(events[1]), "synchronize");
                float t = 0;
                ok(cuEventElapsedTime(&t, events[0], events[1]), "elapsed");
                if (r) { v.gpu.push_back(t); v.host.push_back(host); }
            }
        }
        for (Variant& v : variants) {
            std::vector<float> g = v.gpu; std::sort(g.begin(), g.end());
            nrlog::tee("  %-52s %.3f ms (quartiles %.3f %.3f, min %.3f); host time of the launches %.3f ms\n", v.name.c_str(), median(v.gpu),
                         g[g.size() / 4], g[3 * g.size() / 4], g[0], median(v.host));
            for (CUgraphExec part : v.parts) cuGraphExecDestroy(part);
        }
    }
    for (CUevent event : events) cuEventDestroy(event);
}
