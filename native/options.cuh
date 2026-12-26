// What the fallback chain (fallback.cuh) and the self-test (selftest.cuh) need before the engine's class: what one engine is asked to be,
// the forced failures that test the chain, the plain copy of a frame, and a built-in picture. Included after the kernels' headers.

// What one engine is asked to be beyond the environment's switches. The default is the engine of before: the card's best path.
struct Choice {
    bool fp16 = false;    // the FP16 path on a card that has the FP8 path (what NR_FP16=1 asks for)
    bool half = false;    // half resolution (what NR_RESOLUTION=half asks for)
    int rung = 0;         // its place in the chain
    bool hooks = false;   // the forced failures of NR_FAIL_AT apply to it (engines made by the chain only)
    bool no_int8 = false; // every stage of the FP16 path in FP16 (what NR_INT8=0 asks for)
    const char* plan = nullptr;   // a plan as text in place of the file (nr_create_ex); read once, at the start of creation
};

// NR_FAIL_AT=<step>[:<n>][,<step>[:<n>]...]: forced failures, to test the fallback chain (NR_FALLBACK). Steps of creation, where n is the
// number of rungs of the chain, from the first, in which the step fails (no n: in every rung that runs the network):
//   load      the weights file cannot be read
//   module    a kernel module does not load (where the PTX modules of track t1 are loaded)
//   memory    the engine's 20th device allocation asks for 4 TiB: the driver's own out-of-memory answer
//   capture   an error while the frame's graph is captured
//   check     the self-check behind creation says no
// Steps of a frame, where n is the frame's number in the engine's life, from 1:
//   frame:n   that frame fails as a failed launch would
//   frames:n  that frame and every one behind it
// Returns n, a number above every rung and frame when the step is named without one, 0 when it is not named.
inline int fail_at(const char* step) {
    const char* text = std::getenv("NR_FAIL_AT");
    const size_t length = std::strlen(step);
    while (text && *text) {
        const char* end = std::strchr(text, ',');
        const size_t size = end ? static_cast<size_t>(end - text) : std::strlen(text);
        if (size >= length && std::strncmp(text, step, length) == 0 && (size == length || text[length] == ':')) {
            return size == length ? 1 << 30 : std::max(0, std::atoi(text + length + 1));
        }
        text = end ? end + 1 : nullptr;
    }
    return 0;
}

// Free bytes on the card behind an engine's creation below which the engine did not fit (fallback.cuh: on Windows the driver keeps what
// does not fit in system memory instead of refusing it).
constexpr size_t memory_floor = size_t(32) << 20;

// Free and total memory on the card in bytes; false when the driver does not say.
inline bool card_memory(size_t& free_bytes, size_t& total_bytes) {
    free_bytes = total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes) return true;
    cudaGetLastError();
    return false;
}

// The last rung of the chain, and what a failed frame ends in: the input as it came, on the engine's stream. Throws when the frame's
// addresses or pitches cannot be copied either.
inline void copy_picture(const NrFrame& frame, int width, int height, cudaStream_t stream) {
    if (!frame.input_rgba8 || !frame.output_rgba8 || frame.input_pitch < 4u * width || frame.output_pitch < 4u * width ||
        frame.input_pitch > 65536 || frame.output_pitch > 65536) {
        throw std::runtime_error("invalid frame addresses or pitches");
    }
    if (frame.input_rgba8 == frame.output_rgba8 && frame.input_pitch == frame.output_pitch) return;
    const cudaError_t copied = cudaMemcpy2DAsync(reinterpret_cast<void*>(frame.output_rgba8), frame.output_pitch, reinterpret_cast<const void*>(frame.input_rgba8),
                                                 frame.input_pitch, size_t(4) * width, height, cudaMemcpyDeviceToDevice, stream);
    if (copied != cudaSuccess) throw std::runtime_error(std::string("copy the frame: ") + cudaGetErrorString(copied));
}

// A picture from integer arithmetic alone, the same bytes on every machine: eight bands of rows with gradients, hard edges, diagonals,
// soft waves and fine grain. Frame t is frame 0 moved by (test_dx, test_dy) pixels a frame, wrapping, so one motion vector describes it.
constexpr int test_dx = 2, test_dy = 1;
inline void test_picture(int width, int height, int t, std::vector<uint8_t>& out) {
    out.resize(size_t(width) * height * 4);
    auto wave = [](int v, int period) { const int p = v % period; return 255 * (p < period / 2 ? p : period - p) / (period / 2); };   // a triangle, 0 to 255
    auto grain = [](unsigned x, unsigned y) { unsigned v = x * 0x9E3779B1u ^ y * 0x85EBCA77u; v ^= v >> 15; v *= 0x2C1B3C6Du; v ^= v >> 12; return static_cast<int>(v & 15u) - 8; };
    auto byte = [](int v) { return static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v); };
    for (int y = 0; y < height; ++y) {
        const int v = (y + test_dy * t) % height, band = v * 8 / height;
        uint8_t* row = out.data() + size_t(y) * width * 4;
        for (int x = 0; x < width; ++x) {
            const int u = (x + test_dx * t) % width;
            int r, g, b;
            switch (band) {
                case 0: r = u * 255 / width; g = 200 - r / 2; b = 40 + v * 4 % 160; break;                                    // a gradient
                case 1: r = g = b = ((u / 16 + v / 16) % 2 ? 190 : 50) + grain(u, v); break;                                   // a checker with grain
                case 2: r = wave(u + v, 96); g = wave(u + 2 * v, 160); b = wave(3 * u + v, 240); break;                        // soft diagonal waves
                case 3: r = (u / 3 + v) % 23 < 2 ? 235 : 70; g = r * 3 / 4 + 20; b = 90 + grain(u, v) * 2; break;              // thin diagonal lines
                case 4: r = 128 + grain(u, v) * 6; g = 128 + grain(v, u) * 6; b = 128 + grain(u + 7, v + 3) * 6; break;        // noise around grey
                case 5: r = wave(u, 512) / 4; g = wave(u, 512) / 5; b = wave(u, 512) / 3 + grain(u, v) / 2; break;             // a dark gradient
                case 6: r = 255 - wave(u, 640) / 6; g = 250 - wave(v + u / 4, 64) / 8; b = 240 + grain(u, v); break;           // near white
                default: r = (u / 64 % 2) * 200 + 20; g = (v / 8 % 2) * 180 + 30; b = ((u / 64 + v / 8) % 3) * 100 + 20; break; // blocks of colour
            }
            row[4 * x] = byte(r);
            row[4 * x + 1] = byte(g);
            row[4 * x + 2] = byte(b);
            row[4 * x + 3] = 255;
        }
    }
}
