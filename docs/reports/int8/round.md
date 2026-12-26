# INT8 round, 2026-12-27: what each track did, tried and dropped

Goal (user): an RTX 3060 at about 10 ms a frame at 1080p (15.5 before), some tenths on the RTX 20. One pilot, three tracks of 50 minutes, a reviewer who
only read, a tester, one integrator. Numbers with their conditions: `docs/measurements/2026-12-27.md`. Machine A only: **no RTX 30 and no RTX 20 has run any of it.**

## Pilot: the global blocks (`int8.cuh`, `global_i8.cuh`, `int8_host.cuh`, `tools/qcal/int8cal.py`)

- s8 `m16n8k32` with s32 sums; state, Q, K, V and attention FP16; an s8 image of the state written by the epilogue that updates it.
- The quantiser is nr-dropin's (two packed FMAs). Sums that start at the bits of 1.5 * 2^23 need no conversion to float: allowed for K <= 256 only, where they cannot
  overflow; on the widest product it gains nothing measurable (0.065 to 0.069 ms both ways, FP16 0.128).
- The error was clipping, not rounding: steps at the calibration peak gave 4.6e-5 of MSE on a game the calibration had not seen, at three times the peak 5.3e-6.
  Clips below the peak chosen for the least squared error (what the emulation of round 5 did) were worse still.
- Seven launch shapes raced; (5,1,1) for expand and QKV, (4,1,1) for contract and project.

## Track mid: 64 to 512 channels (`mid_i8.cuh`, `int8_mid_host.cuh`)

- One window kernel with X in FP16 and its s8 image, attention products FP16; at 128 and 256 channels no tile in the global scratch buffer any more.
- 64 channels gain 0.03 ms and carry most of the error of the levels (mostly `down.0`; rounding, not clipping: room 1.4 there, 1.2 for `down.0`, chosen on the
  gate's own sets). What bounds that kernel was not found; it does not look like the MMAs.
- Dropped: three CTAs an SM (80 registers), slower at 64 and 128; more room at 64 (worse), at 256 and 512 (nothing).

## Track ends: 32 channels (`onepass32_i8.cuh`, `int8_32_host.cuh`)

- Expand and contract on s8 (64 of 80 MMAs), value and project FP16: s8 would save four MMAs each and cost as much in conversions. `first` has its contract only.
- `encoder.0.1` stays FP16: 1.1e-4 of added MSE in the emulation, the other three half-resolution blocks 1.3e-6 to 3.4e-6.
- Three states whose writer and reader are both ours became codes, half the bytes: the full-resolution skip, the pooled field of `first`, decoder.0.0 to decoder.0.1.
- Dropped: the activation in FP32 (847 instructions a step against 629), a fourth CTA for decoder.0.0, `encoder.0.1`'s output as codes (1.9e-5 to 8.2e-5).
- Not tried: two half-resolution blocks in one kernel, the lever left against the memory traffic that bounds them.

## Track fp16: the RTX 20 (`builtin_plan.cuh`, `tools/turing/plan.py`)

- A built-in plan by SM count and size, same bytes, computed and timed on the stand-in.
- Dropped: expand and QKV as one CTA an SM (+0.08 to +0.33 ms on A), contract and project for shorter jobs (within noise).

## Review and corrections (integrator)

The reviewer found, by reading, what tests at default settings could not show: the player's full-skip setting had no effect with `last` on INT8 (its gain is baked into
the steps; now rewritten with it); `NR_V2_ROWS` left the small memory layout, so the RTX 20 plan would have doubled the card memory (now inside it); the tuner checked
no bytes when the INT8 stages differed (now against an engine with those stages alone, and row by row against the incumbent); no rung without INT8 behind an INT8
engine that fails (now there is); INT8 at 64 channels with a `.narrow` file read another tensor's steps (now off there).
