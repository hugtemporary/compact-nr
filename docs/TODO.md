# What is left

Work that is decided or waiting, with the place that holds the detail. An item that is done leaves this file; its
result goes to the owning document and the ledger. An open item says enough to be picked up cold.
Decisions: [DECISIONS.md](DECISIONS.md).

## Order of work (DECISIONS §D54)

1. **The weights**: the one we ship or `checkpoint_0000750`, trained further from it (MODEL §M7), first in the user's blind duels
   and calibrated for FP8 (ledger, 2026-12-26). Waits for the votes of several people on both in FP8:
   `python tools/params/duel.py tally native/out/weights_cmp/share <votes>`.
2. **The five settings** (§D55), to be fixed as soon as possible (§D61), on those weights, with the user: sheets of style × local tone × structure, then blind
   pairs. Gives the default preset (§D47).
3. **QAT** at that preset: first the calibration as §Q4 has it (history, three sizes), then training for this engine's
   rounding (§D29, §D49), judged on both paths and by eye: the user preferred FP8's texture to FP16's; then the 16-channel network (§D46, §O20).
4. **AMD**, in the background: the Vulkan backend is in the DLL (VULKAN, §D56) and has run on no AMD card.

## The loader (INTEGRATION §I20, DECISIONS §D50, §D52)

It runs in the released LarpMoreBetter 0.9.0 (pre-release `v0.2.0-test3`) and ran in 0.8.1. Left:

- Playing the package `v0.2.0-test3` (INT8, the faster mode): it has run its offline tests only.
- Reading testers' reports.
- A change of the DLSS mode during play leaves the game at 5 to 7 fps on machine A until it is restarted, network on or off
  (ledger, 2026-12-25). The user saw it without ours too: the host's. Not measured without the loader
  (`run.ps1 -NoMods`); the testers' notice says to restart.
- Vectors from FSR and XeSS (`ffxDispatch`, `xessD3D12Execute`), for a host or a card without DLSS; HDR10 output.
- One file: the loader linked into the network's DLL, so that a single one goes into `mods` (§D41, §D53).
- A mouse and a gamepad on the panel. A second host: Vodka loads a `mods` folder too.
- Why frame generation generates in some runs and not in others on machine A (§I11).

## To build (decided)

| What | Where it is decided | Notes |
|---|---|---|
| One retry after a failed frame in the NGX layer, then pass-through for the session | DECISIONS §D42 | `ngx/src`; the fault tests of `ngx/run_tests.sh` |
| Default intensity 1.25 in the DLL itself | §D47 | the loader sets it; the `.qcal`, the gate and the examples at that intensity |
| Plans per card family inside the DLL, chosen at creation | §D45, step 1 | presupposed from SM count and architecture until a card of the family has measured; say so in the plan |
| The search of the plan inside the DLL: a prototype, off (NATIVE §N17) | §D45, step 2 | open: two late pictures at each creation; a run beside a game |
| The hosts show whether the network runs and on which path | INTEGRATION §I19 | `CompactNR.Running`, `CompactNR.Path` are written by the layer; no host reads them |
| The release of the feature in a game | INTEGRATION §I19 | both sessions of 2026-12-25 ended on the host's timeout, without `ReleaseFeature` or `Shutdown1` |

## Waiting for the user

- **The faster mode on by default or not** (§D62, `NR_REUSE`, the panel's "Faster"): to be judged in the game (package `v0.2.0-test3`, installed in the user's 0.9.0 copy) and on `native/out/examples_cache/`
  (`all_side_by_side.mp4`: left without, right with). Found on stills: a patch of paler skin for one frame while the camera turns, walk clip, 1.2 s.
- **Two decisions of round 5** (NATIVE §N21): the 16-channel ends (§O20) and small padding (§O29). New for the first (lab round, `reports/lab/2-results.md`): joined
  with INT8 it gives 7.15 ms against 8.3 on machine A, closer to FP16 than the FP8 path is, and it no longer costs card memory. Sheets: `native/out/examples_lab/`.
- Sending `native/out/kit_rtx20.zip` to the tester with the RTX 2080 Ti, when he is available (§O22).

## Waiting for hardware

- **A Turing card**: this engine's FP16 path against nr-dropin's and the bar of about 8 ms (§D30, §O22); which stages go
  onto nr-dropin's kernels there (§D33, §D38; first `NR_PTX=12`, §O27); launch geometry for many SMs (§D40);
  the tuners on the card they were made for (§D35); the built-in plan against `NR_PLAN=0` (NATIVE §N17; `card.py` runs with `NR_PLAN=0`, its run `tuned` without). How to read the tester's files: `reports/merge/handoff.md`, section 6.
- **An RTX 30**: an RTX 3060 ran the quick card test in FP16 (15.5 ms, NATIVE §N20); INT8 has run on none (aim: about 10 ms). To ask of it: `python card_test.py` without
  `--quick` (variants and tuner), and the game. **An RTX 40**: never run. The kit: `native/out/kit_cards.zip`
  (`sh tools/make_kit.sh --cards`; NATIVE §N16), also the folder `card-test` of the pre-release's package.
- **AMD cards**, one per generation (§D26, §O13). Kit: `sh tools/make_kit.sh --amd`; then §D56's open points.

## Open questions

§O5 (what a host's 0 to 1 intensity means on our 0 to 2 scale) and §O18 (same-frame output where the host gives a
command list), both for a host that makes the NGX calls itself; the loader has neither problem.

## Not started

- **Caching more** (`reports/lab/cache.md`), once the faster mode is accepted: the 512-channel level (0.41 ms on FP8) in the same rotation; thirds of the global blocks in turn instead of halves (at most 0.97 ms
  instead of 0.73, twice the error). Caching only the blocks that change least is worse than both.
- **The faster mode, checks not made**: the race checkers on its two extra graphs, half resolution, the pictures with the 16-channel ends as well.
- A `.narrow` file in the released DLL: it is read from a file only, not from the resources of `embed.cuh`.
- `m16n8k16` at 720p (§N21): a register limit by size, or `NR_V2_ROWS=12`.
- Why the FP8 path's bytes differ between the merged weights and model + `.qcal` (§D49).
- `native/out/compact_nr.dll` and the SM75-only DLL predate `embed.cuh` and the byte form: rebuild them. The self-test
  has no recorded hashes for the merged weights.
- Card memory, about 25 MB more at 1080p on FP8 and 34 on FP16: two more overlays between bands (end of `measurements/2026-12-27.md`).
- INT8 (KERNELS §K9), left: what bounds the 64-channel window kernel (nothing gained there); two half-resolution blocks in one kernel; the shift of
  0.4 codes; a check that a `.i8cal` belongs to its weights (steps that are wrong but plausible pass the self-check).
- For the author: 2:4 sparse weights, FP4 in the global blocks (`reports/round5/scout.md`, sections 3 and 4).
