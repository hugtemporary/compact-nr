// Track selftune (round 5): the driver calls of an engine that is made or released beside a running one wait for a quiet moment.
// The CUDA context has one lock; a call of the creating thread that holds it for long, or waits for the card with it, holds up the
// launch of the frame's thread (measured: tools/selftune/calls.cu, docs/reports/round5/selftune.md). nr_create_like sets a step
// for its own thread; every other thread has none, and step() is then a test of one thread-local pointer.
// The worst calls are the allocations and releases (up to 126 ms at the release of one engine): so such an engine takes its memory
// from a pool, which keeps it for the next one.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace nrpace {
// Device memory kept between engines: best fit, neighbours joined again, blocks of 64 MiB and more asked from the driver.
// Also the arena of one engine (EngineResources::arena): smaller blocks, 512 bytes apart, with `tail` bytes that nothing is given
// (kernels read a little past the end of a buffer) and in the driver's own steps of 2 MiB.
class Pool {
public:
    explicit Pool(size_t block = size_t(64) << 20, size_t unit = 4096, size_t tail = 0) : block_(block), unit_(unit), tail_(tail) {}
    size_t room() {
        std::lock_guard<std::mutex> lock(guard_);
        size_t sum = 0;
        for (const auto& f : free_) sum += f.second.size;
        return sum;
    }
    bool fits(size_t bytes) {   // without asking the driver
        std::lock_guard<std::mutex> lock(guard_);
        bytes = round(bytes);
        return std::any_of(free_.begin(), free_.end(), [&](const auto& f) { return f.second.size >= bytes; });
    }
    ~Pool() { for (void* p : chunks_) cudaFree(p); }
    template<class F> void* take(size_t bytes, F&& before_the_driver) {
        std::lock_guard<std::mutex> lock(guard_);
        bytes = round(bytes);
        auto best = free_.end();
        for (auto it = free_.begin(); it != free_.end(); ++it)
            if (it->second.size >= bytes && (best == free_.end() || it->second.size < best->second.size)) best = it;
        if (best == free_.end()) {
            before_the_driver();
            void* chunk = nullptr;
            size_t size = std::max(bytes + tail_, block_);
            if (tail_) size = (size + (size_t(2) << 20) - 1) & ~((size_t(2) << 20) - 1);
            const cudaError_t made = cudaMalloc(&chunk, size);
            if (made != cudaSuccess) throw std::runtime_error(std::string("allocate device memory: ") + cudaGetErrorString(made));
            chunks_.push_back(chunk);
            total_ += size;
            best = free_.emplace(static_cast<char*>(chunk), Block{size - tail_, chunks_.size()}).first;
        }
        char* const at = best->first;
        const Block block = best->second;
        free_.erase(best);
        if (block.size > bytes) free_.emplace(at + bytes, Block{block.size - bytes, block.chunk});
        used_[at] = {bytes, block.chunk};
        return at;
    }
    bool give(void* pointer) {   // false: not a block of this pool
        std::lock_guard<std::mutex> lock(guard_);
        const auto it = used_.find(static_cast<char*>(pointer));
        if (it == used_.end()) return false;
        auto now = free_.emplace(it->first, it->second).first;
        used_.erase(it);
        if (const auto next = std::next(now); next != free_.end() && next->second.chunk == now->second.chunk && now->first + now->second.size == next->first) {
            now->second.size += next->second.size;
            free_.erase(next);
        }
        if (now != free_.begin()) {
            const auto before = std::prev(now);
            if (before->second.chunk == now->second.chunk && before->first + before->second.size == now->first) {
                before->second.size += now->second.size;
                free_.erase(now);
            }
        }
        return true;
    }
    size_t total() const { return total_; }
    bool idle() { std::lock_guard<std::mutex> lock(guard_); return used_.empty(); }
    void* pop() {   // one block of the driver's, for a release one by one (of a pool nobody uses)
        if (chunks_.empty()) return nullptr;
        void* p = chunks_.back();
        chunks_.pop_back();
        return p;
    }
private:
    struct Block { size_t size; size_t chunk; };
    size_t round(size_t bytes) const { return (std::max<size_t>(bytes, 1) + unit_ - 1) & ~(unit_ - 1); }
    const size_t block_, unit_, tail_;
    std::mutex guard_;
    std::map<char*, Block> free_, used_;
    std::vector<void*> chunks_;
    size_t total_ = 0;
};

struct Pace { int (*step)(void*) = nullptr; void* context = nullptr; std::shared_ptr<Pool> pool; };   // step not 0: the creation is to be given up
inline Pace& current() { static thread_local Pace p; return p; }
inline bool on() { return current().step != nullptr; }
inline void step() {
    const Pace& p = current();
    if (p.step && p.step(p.context)) throw std::runtime_error("given up: the search was asked to stop");
}
inline void rest() noexcept { const Pace& p = current(); if (p.step) p.step(p.context); }   // for a release, which goes on
struct Scope {
    Pace before;
    explicit Scope(const Pace& p) : before(current()) { current() = p; }
    ~Scope() { current() = before; }
};
}   // namespace nrpace
