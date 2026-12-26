// NR_NODES=1: a table of every node of the captured CUDA graph with its GPU time, on stderr at creation.
// Each node is timed alone: a graph of 20 chained copies and one of 4, launched and timed with events; the
// difference over 16 is the node's time inside a graph, free of host submission gaps and of the launch cost.
// (Replaying the nodes one by one on the stream with an event after each measured 41.7 ms for a 33 ms graph: the
// host cannot submit 377 launches as fast as the GPU runs the small ones.)
// NR_NODES_REPEAT=n: timed launches per chain (default 5, median).
// Diagnostic only: the copies run the in-place kernels many times over, so the state buffers hold garbage
// afterwards (the first real frame must be a reset frame, as in smoke.py).

inline void dump_graph_nodes(cudaGraph_t captured, cudaStream_t on) {
    auto ok = [](CUresult r, const char* what) {
        if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("graph nodes: ") + what + " (" + std::to_string(r) + ")");
    };
    CUgraph graph = reinterpret_cast<CUgraph>(captured);
    CUstream stream = reinterpret_cast<CUstream>(on);
    size_t count = 0;
    ok(cuGraphGetNodes(graph, nullptr, &count), "count");
    std::vector<CUgraphNode> nodes(count);
    ok(cuGraphGetNodes(graph, nodes.data(), &count), "list");
    // Order along the chain (one captured stream: every node has at most one dependency).
    std::unordered_map<CUgraphNode, CUgraphNode> next;
    CUgraphNode head = nullptr;
    bool chain = true;
    for (CUgraphNode node : nodes) {
        size_t n = 0;
        ok(cuGraphNodeGetDependencies(node, nullptr, nullptr, &n), "dependencies");
        if (n == 0) { if (head) chain = false; head = node; continue; }
        if (n > 1) { chain = false; continue; }
        CUgraphNode before = nullptr;
        CUgraphEdgeData edge{};
        ok(cuGraphNodeGetDependencies(node, &before, &edge, &n), "dependency");
        if (!next.emplace(before, node).second) chain = false;
    }
    if (chain && head) {
        std::vector<CUgraphNode> ordered;
        for (CUgraphNode at = head; at; ) {
            ordered.push_back(at);
            auto it = next.find(at);
            at = it == next.end() ? nullptr : it->second;
        }
        if (ordered.size() == nodes.size()) nodes = ordered; else chain = false;
    }
    struct Entry {
        CUgraphNodeType type; std::string name; CUDA_KERNEL_NODE_PARAMS kernel{}; CUDA_MEMSET_NODE_PARAMS set{};
        CUDA_MEMCPY3D copy{}; std::vector<float> ms;
    };
    std::vector<Entry> entries(count);
    for (size_t i = 0; i < count; ++i) {
        Entry& e = entries[i];
        ok(cuGraphNodeGetType(nodes[i], &e.type), "type");
        if (e.type == CU_GRAPH_NODE_TYPE_KERNEL) {
            ok(cuGraphKernelNodeGetParams(nodes[i], &e.kernel), "kernel parameters");
            const char* name = nullptr;
            e.name = cuFuncGetName(&name, e.kernel.func) == CUDA_SUCCESS && name ? name : "?";
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMSET) {
            ok(cuGraphMemsetNodeGetParams(nodes[i], &e.set), "memset parameters");
            e.name = "memset";
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMCPY) {
            ok(cuGraphMemcpyNodeGetParams(nodes[i], &e.copy), "memcpy parameters");
            e.name = "memcpy";
        } else {
            e.name = "other(" + std::to_string(static_cast<int>(e.type)) + ")";
        }
    }
    int repeats = 5;
    if (const char* r = std::getenv("NR_NODES_REPEAT")) repeats = std::max(1, std::atoi(r));
    CUevent events[2];
    for (CUevent& event : events) ok(cuEventCreate(&event, CU_EVENT_DEFAULT), "event");
    CUcontext context = nullptr;
    ok(cuCtxGetCurrent(&context), "context");
    // One node, `copies` times in a chain, as its own graph: the time of a launch.
    auto chain_of = [&](const Entry& e, int copies) {
        CUgraph g = nullptr;
        ok(cuGraphCreate(&g, 0), "create");
        CUgraphNode last = nullptr;
        for (int k = 0; k < copies; ++k) {
            CUgraphNode node = nullptr;
            if (e.type == CU_GRAPH_NODE_TYPE_KERNEL) ok(cuGraphAddKernelNode(&node, g, &last, last ? 1 : 0, &e.kernel), "add kernel");
            else if (e.type == CU_GRAPH_NODE_TYPE_MEMSET) ok(cuGraphAddMemsetNode(&node, g, &last, last ? 1 : 0, &e.set, context), "add memset");
            else if (e.type == CU_GRAPH_NODE_TYPE_MEMCPY) ok(cuGraphAddMemcpyNode(&node, g, &last, last ? 1 : 0, &e.copy, context), "add memcpy");
            else ok(cuGraphAddEmptyNode(&node, g, &last, last ? 1 : 0), "add empty");
            last = node;
        }
        CUgraphExec exec = nullptr;
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
        std::vector<float> ms;
        for (int repeat = 0; repeat < repeats + 1; ++repeat) {
            ok(cuEventRecord(events[0], stream), "record");
            ok(cuGraphLaunch(exec, stream), "launch");
            ok(cuEventRecord(events[1], stream), "record");
            ok(cuEventSynchronize(events[1]), "synchronize");
            float t = 0;
            ok(cuEventElapsedTime(&t, events[0], events[1]), "elapsed");
            if (repeat) ms.push_back(t);
        }
        cuGraphExecDestroy(exec);
        cuGraphDestroy(g);
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    // (20 copies - 4 copies) / 16 removes the fixed cost of a graph launch.
    // Any submission that keeps the card busy for more than about 0.6 ms loses 0.17 ms once (measured on the RTX
    // 5060 Laptop, driver 621.47: swarm/r3/global/REPORT.md, probe/stall.cu). A node of 0.03 to 0.14 ms has its
    // chain of 4 below that length and its chain of 20 above it, and read 0.011 ms too long. Both chains are
    // therefore kept on the same side: short ones as they are, the others long enough to be past it.
    // NR_NODES_ONLY=text (diagnostic): only the nodes whose kernel name contains the text are timed; the others read 0.
    const char* only = std::getenv("NR_NODES_ONLY");
    for (Entry& e : entries) {
        if (only && e.name.find(only) == std::string::npos) { e.ms.push_back(0.f); continue; }
        float guess = std::max(0.f, (chain_of(e, 20) - chain_of(e, 4)) / 16);
        if (20 * guess < 0.45f) { e.ms.push_back(guess); continue; }
        int low = std::max(4, static_cast<int>(std::ceil(0.9f / guess)));
        e.ms.push_back(std::max(0.f, (chain_of(e, low + 16) - chain_of(e, low)) / 16));
    }
    for (CUevent event : events) cuEventDestroy(event);
    std::vector<float> totals{0.f};
    auto median = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto shorten = [](std::string name) {
        // Demangled enough to read: keep the mangled name but cut the parameter list of long templates.
        if (name.rfind("_ZN", 0) == 0) {
            size_t at = 3, length = 0;
            while (at < name.size() && std::isdigit(static_cast<unsigned char>(name[at]))) length = length * 10 + (name[at++] - '0');
            if (name.compare(at, 11, "_GLOBAL__N_") == 0 && at + length < name.size()) name = name.substr(at + length);
        }
        if (name.size() > 56) name.resize(56);
        return name;
    };
    nrlog::tee("NR_NODES %zu nodes%s; each node timed alone as a chain of copies in its own graph, median of %d\n", count,
                 chain ? "" : " (not a simple chain: listed in creation order)", repeats);
    nrlog::tee("  %4s %9s %7s  %-14s %5s %7s  %s\n", "node", "ms", "cum", "grid", "block", "dynshm", "kernel");
    double sum = 0;
    std::map<std::string, std::pair<int, double>> by_name;
    for (size_t i = 0; i < count; ++i) {
        const Entry& e = entries[i];
        float ms = median(e.ms);
        sum += ms;
        char grid[40] = "-";
        if (e.type == CU_GRAPH_NODE_TYPE_KERNEL) {
            std::snprintf(grid, sizeof grid, "%ux%ux%u", e.kernel.gridDimX, e.kernel.gridDimY, e.kernel.gridDimZ);
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMSET) {
            std::snprintf(grid, sizeof grid, "%zuB", e.set.width * e.set.height * e.set.elementSize);
        } else if (e.type == CU_GRAPH_NODE_TYPE_MEMCPY) {
            std::snprintf(grid, sizeof grid, "%zuB", e.copy.WidthInBytes * std::max<size_t>(1, e.copy.Height));
        }
        nrlog::tee("  %4zu %9.4f %7.3f  %-14s %5u %7u  %s\n", i, ms, sum, grid,
                     e.type == CU_GRAPH_NODE_TYPE_KERNEL ? e.kernel.blockDimX * e.kernel.blockDimY * e.kernel.blockDimZ : 0,
                     e.type == CU_GRAPH_NODE_TYPE_KERNEL ? e.kernel.sharedMemBytes : 0, shorten(e.name).c_str());
        auto& total = by_name[shorten(e.name)];
        ++total.first;
        total.second += ms;
    }
    nrlog::tee("NR_NODES by kernel (count, total ms):\n");
    std::vector<std::pair<double, std::string>> ranked;
    for (auto& entry : by_name) ranked.push_back({entry.second.second, entry.first});
    std::sort(ranked.rbegin(), ranked.rend());
    for (auto& entry : ranked) {
        nrlog::tee("  %4d %9.3f  %s\n", by_name[entry.second].first, entry.first, entry.second.c_str());
    }
}

// NR_NODES=2: the time of every node inside the running frame, from an event record node behind each one in a copy of the
// captured chain. It holds what NR_NODES=1 leaves out: operands that have to come from memory, another kernel's cache
// lines, and the 0.17 ms that a stretch of more than about 0.65 ms without a hand-over loses (`first` and `last` read that
// much too long here: the record behind every node starts a new stretch). The cost of a record is taken off.
inline void dump_node_stamps(cudaGraph_t captured, cudaStream_t stream) {
    auto ok = [](CUresult r, const char* what) {
        if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("node stamps: ") + what + " (" + std::to_string(r) + ")");
    };
    const std::vector<flow::Kernel> chain = flow::read_chain(reinterpret_cast<CUgraph>(captured), {});
    if (chain.empty()) { nrlog::tee("NR_NODES=2: the graph is not a chain of kernels\n"); return; }
    // ms behind each kernel of `kernels`; `each` false: one record at the very end.
    auto stamped = [&](const std::vector<flow::Kernel>& kernels, bool each) {
        std::vector<CUevent> events(each ? kernels.size() + 1 : 2);
        for (CUevent& e : events) ok(cuEventCreate(&e, CU_EVENT_DEFAULT), "event");
        CUgraph g = nullptr;
        ok(cuGraphCreate(&g, 0), "create");
        CUgraphNode last = nullptr;
        ok(cuGraphAddEventRecordNode(&last, g, nullptr, 0, events[0]), "add event");
        for (size_t i = 0; i < kernels.size(); ++i) {
            CUgraphNode node = nullptr;
            ok(cuGraphAddKernelNode(&node, g, &last, 1, &kernels[i].params), "add kernel");
            last = node;
            if (!each && i + 1 < kernels.size()) continue;
            ok(cuGraphAddEventRecordNode(&node, g, &last, 1, events[each ? i + 1 : 1]), "add event");
            last = node;
        }
        CUgraphExec exec = nullptr;
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
        std::vector<std::vector<float>> times(events.size() - 1);
        for (int pass = 0; pass < 16; ++pass) {
            ok(cuGraphLaunch(exec, stream), "launch");
            ok(cuStreamSynchronize(stream), "synchronize");
            for (size_t i = 0; pass && i < times.size(); ++i) {
                float ms = 0;
                ok(cuEventElapsedTime(&ms, events[i], events[i + 1]), "elapsed");
                times[i].push_back(ms);
            }
        }
        cuGraphExecDestroy(exec);
        cuGraphDestroy(g);
        for (CUevent e : events) cuEventDestroy(e);
        std::vector<float> middle;
        for (auto& t : times) { std::sort(t.begin(), t.end()); middle.push_back(t[t.size() / 2]); }
        return middle;
    };
    const std::vector<float> ms = stamped(chain, true);
    const std::vector<flow::Kernel> twenty(20, chain[std::min_element(ms.begin(), ms.end()) - ms.begin()]);
    float record = -stamped(twenty, false)[0];   // the shortest node twenty times, with and without a record behind each
    for (float t : stamped(twenty, true)) record += t;
    record = std::max(0.f, record / 20);
    double sum = 0;
    nrlog::tee("NR_NODES=2 %zu nodes, time inside the frame, less %.4f ms for each record\n", chain.size(), record);
    for (size_t i = 0; i < chain.size(); ++i) {
        const float t = std::max(0.f, ms[i] - record);
        std::string name = chain[i].name;
        if (const size_t at = name.find("engine_cu_"); at != std::string::npos) name.erase(0, name.find_first_not_of("0123456789", at + 10));
        nrlog::tee("  %4zu %9.4f %7.3f  %ux%u  %.60s\n", i, t, sum += t, chain[i].params.gridDimX, chain[i].params.gridDimY, name.c_str());
    }
}

// NR_NODES=3 (merge with nr-dropin, track t8): what bands of rows could gain on this path, before building them. A part of the
// captured chain is launched once, and twice in one graph with no edge between the two copies: the second copy can only
// use what the first leaves idle on the card (the tails of its launches, CTAs that wait). If two copies take twice the time
// of one, there is nothing to overlap. The copies write the same buffers: the results are garbage, only the time counts.
inline void dump_overlap(cudaGraph_t captured, cudaStream_t stream) {
    auto ok = [](CUresult r, const char* what) {
        if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("overlap: ") + what + " (" + std::to_string(r) + ")");
    };
    const std::vector<flow::Kernel> chain = flow::read_chain(reinterpret_cast<CUgraph>(captured), {});
    if (chain.empty()) { nrlog::tee("NR_NODES=3: the graph is not a chain of kernels\n"); return; }
    auto timed = [&](size_t from, size_t to, int copies) {
        CUevent events[2];
        for (CUevent& e : events) ok(cuEventCreate(&e, CU_EVENT_DEFAULT), "event");
        CUgraph g = nullptr;
        ok(cuGraphCreate(&g, 0), "create");
        CUgraphNode first = nullptr;
        ok(cuGraphAddEventRecordNode(&first, g, nullptr, 0, events[0]), "add event");
        std::vector<CUgraphNode> ends;
        for (int c = 0; c < copies; ++c) {
            CUgraphNode last = first;
            for (size_t i = from; i < to; ++i) {
                CUgraphNode node = nullptr;
                ok(cuGraphAddKernelNode(&node, g, &last, 1, &chain[i].params), "add kernel");
                last = node;
            }
            ends.push_back(last);
        }
        CUgraphNode done = nullptr;
        ok(cuGraphAddEventRecordNode(&done, g, ends.data(), ends.size(), events[1]), "add event");
        CUgraphExec exec = nullptr;
        ok(cuGraphInstantiate(&exec, g, 0), "instantiate");
        std::vector<float> times;
        for (int pass = 0; pass < 12; ++pass) {
            ok(cuGraphLaunch(exec, reinterpret_cast<CUstream>(stream)), "launch");
            ok(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)), "synchronize");
            float ms = 0;
            ok(cuEventElapsedTime(&ms, events[0], events[1]), "elapsed");
            if (pass >= 2) times.push_back(ms);
        }
        cuGraphExecDestroy(exec);
        cuGraphDestroy(g);
        for (CUevent e : events) cuEventDestroy(e);
        std::sort(times.begin(), times.end());
        return times[times.size() / 2];
    };
    size_t g0 = chain.size(), g1 = 0;   // the global stage: the first and the last kernel whose name holds "global"
    for (size_t i = 0; i < chain.size(); ++i) {
        if (chain[i].name.find("global") == std::string::npos) continue;
        g0 = std::min(g0, i);
        g1 = i + 1;
    }
    if (g0 > g1) g0 = g1 = chain.size();
    struct Part { const char* name; size_t from, to; };
    const Part parts[] = {{"whole frame", 0, chain.size()}, {"in front of the global stage", 0, g0}, {"global stage", g0, g1}, {"behind the global stage", g1, chain.size()}};
    nrlog::tee("NR_NODES=3 %zu kernels: a part of the chain once, twice side by side, and what one copy costs beside the other\n", chain.size());
    for (int round = 0; round < 2; ++round) {
        for (const Part& part : parts) {
            if (part.from >= part.to) continue;
            const float one = timed(part.from, part.to, 1), two = timed(part.from, part.to, 2), three = timed(part.from, part.to, 3);
            nrlog::tee("  %-30s nodes %2zu..%2zu  once %7.3f ms  twice %7.3f (%.3f each, %+.3f)  three %7.3f (%.3f each)\n", part.name, part.from, part.to, one, two, two / 2,
                       two / 2 - one, three, three / 3);
        }
    }
}

// NR_MEM_INFO=1: the engine's allocations, by the line of engine.cu that made them, with the kernels of the captured chain whose
// arguments point into each (a pointer anywhere in an argument, or a texture over it). None: nothing in a frame uses it, unless its
// address stands in the frame slot or in a table on the card. Two that never meet in a stretch of kernels can share their memory.
template<class Blocks, class Textures> void dump_memory(cudaGraph_t captured, const Blocks& blocks, const Textures& textures) {
    const std::vector<flow::Kernel> chain = flow::read_chain(reinterpret_cast<CUgraph>(captured), {});
    std::vector<std::vector<int>> users(blocks.size());
    for (size_t k = 0; k < chain.size(); ++k) {
        nrlog::tee("  kernel %2zu %.150s\n", k, chain[k].name.c_str());
        size_t offset = 0, size = 0;
        for (size_t a = 0; cuFuncGetParamInfo(chain[k].params.func, a, &offset, &size) == CUDA_SUCCESS; ++a) {
            for (size_t at = 0; at + 8 <= size; at += 8) {
                unsigned long long value;
                std::memcpy(&value, static_cast<const char*>(chain[k].params.kernelParams[a]) + at, 8);
                for (const auto& texture : textures) if (value == texture.object) value = reinterpret_cast<unsigned long long>(texture.data);
                for (size_t b = 0; b < blocks.size(); ++b) {
                    const auto base = reinterpret_cast<unsigned long long>(blocks[b].at);
                    if (value < base || value >= base + blocks[b].bytes) continue;
                    if (users[b].empty() || users[b].back() != int(k)) users[b].push_back(int(k));
                }
            }
        }
    }
    double sum = 0, small = 0, idle = 0;
    std::map<int, double> nobody;   // of which no argument points into, by line
    for (size_t b = 0; b < blocks.size(); ++b) {
        const double mb = blocks[b].bytes / 1048576.0;
        sum += mb;
        if (users[b].empty()) idle += mb;
        if (users[b].empty()) nobody[blocks[b].line] += mb;
        if (mb < 0.5) { small += mb; continue; }
        std::string list;
        for (int k : users[b]) list += " " + std::to_string(k);
        nrlog::tee("  %8.2f MB  line %4d  kernels:%s\n", mb, blocks[b].line, list.empty() ? " none" : list.c_str());
    }
    nrlog::tee("  %.1f MB in %zu allocations; %.1f in those under 0.5 MB; %.1f that no argument points into\n", sum, blocks.size(), small, idle);
    for (const auto& line : nobody) nrlog::tee("    line %4d  %.2f MB\n", line.first, line.second);
}
