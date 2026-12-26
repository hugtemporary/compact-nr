// Built-in plans per card family (DECISIONS D45, step 1): launch settings for cards that nobody has tuned, chosen at creation from the
// compute capability, the SM count and the picture's size. Every line is one of the switches of `allowed` (plan.cuh) that give the same
// bytes. The environment goes before it, and any plan file, a plan in memory or NR_PLAN=0 turns it off (Plan::load).
// NOT MEASURED ON THIS FAMILY. A line is there when tools/turing/plan.py computes that the fullest SM gets fewer row tiles and no more
// CTAs than with the default launch, and the stand-in for a Turing SM (tools/turing/) was faster at a size with a like load per SM
// (docs/measurements/2026-12-27.md; for the two lines "0:3:0:3": the table of global_jobs against its plain grid, at three CTAs an SM).
// Sizes and SM counts without a line keep the defaults.
// NR_PLAN_SMS=<n>, development only: creation takes the card for an RTX 20 with n SMs, here and in every launch geometry computed
// from the SM count, so that each line can be run for its bytes on another card.
#pragma once
#include <cstdlib>
#include <string>

namespace nrplan {

struct Builtin { int sms_from, sms_to; unsigned width, height; const char* name; const char* value; };
// RTX 20, compute capability 7.5: 30 (2060), 34 (2060 Super), 36 (2070), 40 (2070 Super), 46 (2080), 48 (2080 Super), 68 (2080 Ti), 72 (Titan) SMs.
inline const Builtin* builtin_lines(int& count) {
    static const Builtin lines[] = {
        // Global contract and project: 16 column groups by row tiles, for which global_jobs finds no table. Row tiles of the fullest SM:
        {34, 46, 1280, 720, "NR_G16_CUT", "0:2:0:2"},    // 48 CTAs, two on some SMs: 10 -> 8 (34, 36), 7 (40), 6 (46)
        {46, 46, 1920, 1080, "NR_G16_CUT", "0:3:0:3"},   // 96 CTAs, three on four SMs: 16 -> 12
        {68, 72, 1920, 1080, "NR_G16_CUT", "0:2:0:2"},   // 96 CTAs, two on 28 or 24 SMs: 12 -> 8
        {72, 72, 2560, 1440, "NR_G16_CUT", "0:3:0:3"},   // 160 CTAs, three on 16 SMs: 16 -> 13
        // The 512-channel level, one CTA a window of four row tiles: fewer windows than SMs, or two on a few SMs.
        {30, 72, 1280, 720, "NR_V2_ROWS", "8"},          // 18 and 24 windows: 4 -> 1 to 3 (30 SMs: only the 18, 4 -> 3)
        {30, 36, 1920, 1080, "NR_V2_ROWS", "8"},         // 40 windows, two on 4 to 10 SMs: 8 -> 6
        {68, 72, 1920, 1080, "NR_V2_ROWS", "8"},         // 40 windows on 68 or 72 SMs: 4 -> 3
        {46, 48, 2560, 1440, "NR_V2_ROWS", "8"},         // 60 and 77 windows: 8 -> 6 for the 60
    };
    count = static_cast<int>(sizeof lines / sizeof *lines);
    return lines;
}

// The SM count to assume (NR_PLAN_SMS), or 0.
inline int assumed_sms() {
    const char* v = std::getenv("NR_PLAN_SMS");
    const int n = v ? std::atoi(v) : 0;
    return n > 0 && n <= 256 ? n : 0;
}

// The lines for a card as a plan's text; empty: none.
inline std::string builtin_plan(int capability, int sms, unsigned width, unsigned height) {
    std::string text;
    int count = 0;
    const Builtin* lines = builtin_lines(count);
    for (int i = 0; capability == 75 && i < count; ++i) {
        const Builtin& b = lines[i];
        if (sms >= b.sms_from && sms <= b.sms_to && width == b.width && height == b.height) text += std::string(b.name) + "=" + b.value + "\n";
    }
    return text;
}

}   // namespace nrplan
