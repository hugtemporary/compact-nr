# Reports of the work rounds

The reports the tracks of each round wrote, as they were written. They are the detail behind `docs/NATIVE.md`,
`docs/INTEGRATION.md` and the ledger rows that cite them; what was tried and dropped is only here.

| Folder | Round | Tracks |
|---|---|---|
| `round1/` | first optimization round (NATIVE §N10): 31.6 to 10.7 ms | `n32`, `window`, `mid`, `global`, `resample`, `dwmma` |
| `round2/` | second optimization round (NATIVE §N11): 10.7 to 7.95 ms | `n32`, `midwin`, `global`, `quant` |
| `round3/` | in-game diagnosis (INTEGRATION §I13): `audit`, `replay`, `seqdump`. Third optimization round (NATIVE §N12, INTEGRATION §I14 to §I16): `n32`, `midwin`, `global`, `intensity`, `host`, `ngx` (with `ngx-analysis.md`), `ngxroute`, `gate`, `toggle`; `rules.md` is the brief the tracks shared |
| `v2/` | round v2 (NATIVE §N13): the V2 path (FP16) on kernels of ours, 37.6 to 18.0 ms for the SM75-only DLL | `n32`, `midwin`, `global`; `integ.md` is the integrator's |
| `round4/` | round 4 (NATIVE §N15): the V1 frame from 8.0 to 6.4 ms, bit-identical | `flow`, `edges`, `half`, `mid`, `global` (merged), `prune`, `quant` (not merged); `integ.md` is the merge's; `rules.md` and `notes.md` are what the tracks shared |
| `merge/` | the merge with nr-dropin (DECISIONS §D28), started 2026-12-24; its swarm of the same day (NATIVE §N17): the FP16 frame 1.0 to 1.5 ms faster, nr-dropin's kernels in the engine, the plan file and tuners, the options, the one-file DLL | `handoff.md`: what the first session did and what is left; `t1` (loader), `t3` (tuner), `t4` (dropin), `t5` (options), `t8` (fp16), as written; `integ.md` is the integrator's; `rules.md` and `notes.md` are the swarm's. Merge swarm 2 (2026-12-25, NATIVE §N18): nr-dropin's whole FP16 path in the engine and two stages of its FP8 path, all off by default; `p16`, `p32`, `p8`, `f16`, `pack`, `integ2.md` the integrator's, `rules2.md` and `notes2.md` |
| `round5/` | round 5 (2026-12-26, NATIVE §N21): bit-identical work on the three paths, the 16-channel ends in the engine (off), nr-dropin's kernels in the bands (off), a new engine tuner and a prototype inside the DLL | `integ.md` is the integrator's, first; `meas` (lock, paced frames), `verify` (checkers and an independent repeat of every claim), `v1`, `narrow`, `h32`, `hmid`, `tune-core`, `tune-var`, `selftune`, `proxy`, `scout`, `tune-run` (the tuner on the joined engine, last); `rules.md` and `notes.md` are what the tracks shared; `amd` (the Vulkan backend for AMD cards, VULKAN; its own branch, merged after the join) |
| `int8/` | the INT8 round (2026-12-27, KERNELS §K9): INT8 products for the RTX 30, a built-in plan for the RTX 20 | `round.md`: every track, the review and what was dropped |
| `lab/` | exploration on the branch `lab` (2026-12-27) | `1-state.md`: the original brief against what exists; `2-results.md`: what was found, first; `reuse`, `controls`, `amd-hip`, `lora`: the tracks; `cache`: caching the deep blocks, on eight gameplay clips |

**Paths under `swarm/` in these reports** (and in a few ledger rows) point at the tracks' scratch folders: copies
of the engine, logs, probes, intermediate builds. They were not kept. What was worth keeping moved: the NGX DLL to
`ngx/`, the interleaved timing tool to `tools/bench/ab.py`, the GPU lock to `tools/gpu.sh`, the gate's note to
`docs/quality-gate.md`. Numbers quoted from a scratch log are in the ledger with their conditions.
