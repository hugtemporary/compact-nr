# Round 4: the merge of `flow`, `edges`, `global`, `half` and `mid` (integrator)

2026-12-23, evening, to 2026-12-24, 00:30. Sandbox `swarm/r4/integ/`. Base: `native/out/compact_nr.dll` (sha a864906076b2). RTX 5060 Laptop GPU
(SM 12.0, 26 SMs), driver 621.47, DWConv model with `.qcal` and `.gcal`, V1 FP8 path, 1920x1080 unless stated, every GPU command under
the lock. `prune` and `quant` are not in it.

## Result

**About 1.6 ms less per frame at 1080p: 7.9 to 8.1 ms become 6.3 to 6.4 ms.**

| `tools/bench/ab.py`, base and merged in turn, two engines, three runs each | Base, median, ms | Merged, median, ms | Paired difference, ms |
|---|---|---|---|
| 1920x1080, `merged.dll`, last run of the session (00:34), 60 rounds | 8.141, 7.969, 7.974 | 6.388, 6.409, 6.410 | **-1.734, -1.577, -1.563** |
| 1920x1080, `merged_full.dll` (four images, 00:37) | 8.037, 8.065, 7.707 | 6.391, 6.445, 6.129 | -1.626, -1.632, -1.579 |
| 1920x1080, the same kernels before two fixes that touch no frame at the defaults (23:15) | 7.961, 7.861, 7.880 | 6.415, 6.277, 6.335 | -1.606, -1.585, -1.606 |
| 1280x720, `merged.dll` (00:35) | 4.497, 4.394, 4.447 | 3.670, 3.585, 3.588 | **-0.894, -0.827, -0.866** |
| 2560x1440, `merged.dll` (00:36), 40 rounds | 13.687, 13.524, 12.960 | 11.231, 11.229, 10.620 | **-2.477, -2.263, -2.346** |

No build ran during these.

**Output bit-identical to the base**: full gate PASS, 154 of 154 frames on the seven sets, second run identical, FP16 path identical.

Two things to know before it ships:
1. **The base engine is not always the same itself** (section 5): a fresh process with `native/out/compact_nr.dll` now and then (1 of 145 counted) gives a
   slightly different picture for its whole life. Found through this merge, not caused by it. Not explained.
2. `level_e4` (CTAs that wait for each other) is worth **0.07 to 0.10 ms** here, and only at 512 channels. Section 3 has what that risk buys.

## 1. The frame after each step

1080p. "Saturated": `tools/bench/ab.py`, 60 rounds, three runs, paired difference to the base. "Paused": `work/abp.py`, the same script with 3 ms
of idle card in front of every frame and a rotating order of the engines; in the session of this table (23:15 to 23:20) it repeated to about 0.02 ms, mostly, so the steps are
judged on it. An hour later the same script spread over 0.6 ms (`logs/last_abp.txt`: base 7.74 to 8.37 ms, merged 6.04 to 6.37), so compare only within a session.

| State | Saturated, against the base, ms | Paused, median, ms | Paused, against the step before, ms | Quick gate |
|---|---|---|---|---|
| base | 0 (7.97 to 8.17) | 7.630, 7.631, 7.635 | | |
| 1. `flow` + `edges` (= `fe.dll`) | -1.166, -1.205, -1.197 | 6.609, 6.525, 6.503 | | same 54/54 |
| 2. + `global` | -1.244, -1.126, -1.198 | 6.422, 6.435, 6.422 | -0.091, -0.099, -0.074 | same 54/54 |
| 3. + `half`, pairs fused **and in bands** | -1.548, -1.415, -1.532 | 6.228, 6.224, 6.222 | -0.171, -0.183, -0.195 | same 54/54 |
| 4. + `mid`, `NR_LEVEL=8` (`merged.dll`) | -1.629, -1.532, -1.595 | 6.061, 6.059, 6.072 | -0.157, -0.170, -0.150 | same 54/54 |

Rows 1 and 2, and rows 3 and 4, were measured in the same runs (three engines each); the saturated differences between neighbouring rows are
inside the noise. `global` alone, two engines, 90 rounds, saturated: -0.094, -0.094, -0.120 ms.

## 2. What each track is worth in the merged frame

One switch at a time taken out of `merged.dll`, 1080p, paused, 45 rounds, three runs (`logs/q_abl.txt`); difference of the medians, run by run:

| Taken out | The frame gets slower by, ms | The track had reported |
|---|---|---|
| `flow` (`NR_FLOW=0`) | 0.36, 0.38, 0.39 | about 0.7 alone. **Half of it is gone**: the other tracks removed most of the tails the bands hid |
| `edges` (`NR_EDGE=0`) | 0.43, 0.45, 0.45 | 0.40 to 0.46 on `flow`; 0.56 to 0.60 alone |
| `half` (`NR_DUO=0`) | 0.21, 0.18, 0.19 | 0.34 to 0.58 alone |
| `mid`, all (`NR_LEVEL=0,NR_DWB=0`) | 0.15, 0.19, 0.16 | 0.12 to 0.17 on `flow` |
| of it `level_e4` at 512 (`NR_LEVEL=0`) | 0.08, 0.08, 0.09 | |
| of it `dw_b` (`NR_DWB=0`) | 0.10, 0.06, 0.09 | |
| `global` (`NR_GLOBAL_TEAMS=0`) | 0.09, 0.07, 0.06 | 0.05 to 0.09 |

**Questions the brief left open:**
- **Fused pairs: bands or whole?** Bands. Saturated, against the unfused blocks in bands (`logs/ab_m3_forms.txt`): fused in bands -0.253, -0.343, -0.287 ms,
  fused whole -0.176, -0.151, -0.177 ms. In the final frame, paused, whole is 0.04 to 0.06 ms slower than bands (difference of medians).
- **`dw_b` or `dw_g` in front of the decoder pair?** `dw_b` with the new fragment-order option: `dw_g` there (`NR_DWB=2`) is 0.04 to 0.05 ms slower.
- **`level_e4` at 256 channels does not pay on top of the bands** (`NR_LEVEL=12`): 0.05 to 0.07 ms slower than 512 alone. It stays in the sources, off:
  **`NR_LEVEL` now defaults to 8.** This contradicts `mid/REPORT.md`, which asks for 12: there both levels were measured with the unfused blocks.
- Number of bands (3 to 12), CTAs per row and shares of the pairs: all within about 0.05 ms, no setting better in every run. Defaults kept.

### Nodes, each alone (`nodes.py`, three runs, minimum / median, ms; `logs/nodes_1080.txt`)

| | Base | Merged |
|---|---|---|
| features | 0.201 / 0.203 | 0.186 / 0.198 |
| `first` | 0.914 / 0.919 | 0.738 / 0.744 |
| encoder.0.* | 0.489 / 0.504 | 0.364 / 0.365 |
| encoder 64 to 512 | 1.379 / 1.401 | 1.184 / 1.200 |
| global stage (43) | 1.375 / 1.394 | 1.372 / 1.394 |
| decoder 64 to 512 | 1.295 / 1.299 | 1.157 / 1.168 |
| decoder.0.* | 0.459 / 0.461 | 0.313 / 0.319 |
| `last` + compose | 1.005 / 1.078 | 0.669 / 0.696 |
| **sum** (67 and 62 nodes) | **7.118 / 7.288** | **5.981 / 6.115** |

The frame (6.06 ms paused) is now as long as the sum of its nodes. (The global stage's gain does not show in single nodes: `global/REPORT.md` §3.)

## 3. `level_e4`: what its risk buys

At the default it is two cooperative launches a frame (512 channels, one per direction) instead of four. Worth 0.07 to 0.10 ms at 1080p.
- What is documented: a graph node can be a cooperative launch, "with exactly the same usage and semantics of `cuLaunchCooperativeKernel`"
  (`cuda.h`, `CU_LAUNCH_ATTRIBUTE_COOPERATIVE`, "Valid for graph nodes, launches"); `cuGraphKernelNodeCopyAttributes` copies the attribute to
  the node of the banded graph. `flow.cuh` does that for every node.
- The race checker confirms that each level launch is ordered against every other launch, so two never overlap in a frame.
- The watchdog is kept as `mid` made it (2^27 cycles; at two launches, about 0.2 s for a frame at worst). It was forced in `mid`'s bench only.
  4000 frames in one engine: no release logged (`logs/soak.log`).
- `NR_LEVEL=0` takes the kernel out, bit for bit the same picture, for those 0.07 to 0.10 ms.

## 4. What changed against the tracks' sources

`merge.diff` is the difference to `native/` for the changed files; `steps/` holds the sources of every state (`s7_upload` = `native/`).

| File | From | Changed in the merge |
|---|---|---|
| `flow.cuh` | `edges`, `mid/merge` | kinds for `duo32_e4` (its reach of two rows, one more row fetched and dropped, bands of rows with their own number of parts, a new texture for the moved up field) and `dw_b`; attributes copied to every node; regions of the up field on 512 bytes (texture alignment); **the fix below** |
| `duo32.cuh` | `half` | last argument `start`, the first row. Registers 156 and 168 as before |
| `dwb.cuh` | `mid` | template parameter `FM`: the up linear's result in fragment order, as `half` did for `dw_g`. 127 registers, no spills |
| `mid.cuh` | `flow` + `half` | both edits, merged by `git merge-file` |
| `engine.cu` | all | three-way merge; `EngineResources::texture()` is `edges`' version, with the capture guard; `NR_LEVEL` 8; `NR_FLOW_DUO=<bands>:<share>:<skew>` for measurements; uploads complete before use (section 5) |
| `level.cuh`, `edges32.cuh`, `feat32.cuh`, `global_fm.cuh`, `global_plan.cuh`, `onepass32.cuh`, `features16.cuh`, `resample.cuh`, `nodes.cuh` | tracks | nothing |
| `build.ps1` | sandbox | **do not copy to `native/`** |

**A bug of `flow` found and fixed.** `separate()` moved the up field of a level even when the kernel behind it was one it does not know and
therefore cannot re-point. Wrong picture with `NR_ONEPASS_MERGE=0` (max 141 codes at 720p; also in `flow` + `edges` alone) and, by the same
rule, `dw_g` in front of `level_e4` with `NR_LEVEL=4` or `36`. No default setting was concerned. Now such a writer keeps its place and is
launched whole.

**Race checker** (`probe/verify.cpp`, access model extended to `duo32_e4` and `dw_b`, plus a check that the up field is written where it is
read): 66 plans at each of 1920x1080, 1280x720 and 2560x1440, no conflict (`logs/verify_final.txt`). It does see mistakes: three put in on
purpose (halo of the pairs, the texture's shift, `need()` of the depthwise blocks) gave 15, 4 and 42 conflicts.

The log line to expect at the defaults: **62 kernels, 17 of them in up to 6 bands, 142 launches at 1080p** (`flow/REPORT.md` says 24, for the kernels of then).

## 5. The base is not always bit-identical to itself

One comparison of the first switch matrix differed (`NR_EDGE=0,NR_DUO=0`, max 39 codes, MSE 1.6e-5) and not again when repeated. What I
found, in order:
- **The base does it by itself.** Of 50 fresh processes with `native/out/compact_nr.dll` one gave a picture with the same figures, max 39 and MSE 1.6e-5,
  in all six frames (`logs/fresh2.txt`, frames kept in `logs/odd_*.npz`). In another run a base engine disagreed with three others in all of its 2400
  frames (`logs/upload2.txt`). So it is an engine that was *created* differently, and it is not the merge. Which side was odd in the first event is not known.
- The difference is spread evenly over the picture (no rows, columns or tiles stand out, mean -0.2 to +0.1 code): like slightly other weights.
- Not the test's upload just before `nr_enqueue`, which `edges` reported. That effect is real (I saw it at 640x360: base 74, merged 55 of 6000 frames,
  0 when synchronised), but a stale picture gives a maximum of 222 to 255 codes here, not 39 (`work/causes.py`).
- Not memory the engine reads before writing it: five fill values for every allocation, old and new kernels, no difference (`logs/fill.txt`).
- Not a calibration file that failed to load: other pictures (`work/which.py`).
- **A real fault on the way, fixed here, but not shown to be the cause.** The engine uploads its weights with `cudaMemcpy` from pageable memory. That
  may return before the data is on the card (CUDA driver API, "API synchronization behavior"), and the engine's stream is non-blocking, so it does not wait
  for the default stream that carries the copy ("Stream synchronization behavior"). A stand-alone test reads stale data in 5221 of 6000 tries at 128 KB,
  5870 of 6000 at 1 MB, 92 of 400 at 8 MB, 0 at 32 KB and below, and 0 everywhere with `cudaDeviceSynchronize` behind the copy (`work/race.cu`,
  `logs/race.txt`). All eleven uploads now go through `upload()`, which does that. It costs nothing per frame.
- **Does the fix cure it? Not known.** Fresh processes at 1080p, six frames each: base 1 odd of 145, merged with the fix 0 of 120, merged before it 0 of 16; at
  256x144 none of 130 each (base, before, after). At that rate 120 clean ones prove nothing. Creating engines under a saturated bus did not provoke it (0 of 24).

What it means for the gates: a single difference in a comparison of fresh processes can be this. Repeat it before looking for a bug, and look at which side moved.
Next step for whoever takes it: a checksum of every device allocation at the end of `initialize`, printed per process, until an odd one shows up; the
allocation that differs names the tensor.

## 6. Checks

| Check | Result |
|---|---|
| Full gate, `merged.dll` (`logs/gate_final_full.txt`) | PASS, 154/154 identical, second run identical, FP16 path identical |
| Switches and sizes against the base with the same switches, synchronised upload (`logs/switches_s6.txt`) | 66 of 66 identical: every switch alone, all off, `NR_EDGE` 0 to 7 with `NR_DUO` 0 and 1, `NR_LEVEL` 0, 4, 12, 24, 36, the older `NR_PAIR`, `NR_ONEPASS_*`, `NR_QCAL=0`; 1080p, 720p, 1440p, 1366x768, 640x360, 256x144, 1080x1920, 3440x1440 |
| Live parameters (`nr_set_params`) and intensity changed every frame (`work/params_check.py`) | identical in all nine frames. None of the five merged tracks' reports mentions this check |
| `merged_sm75.dll` against `compact_nr_sm75.dll` | identical, 720p and 1080p, six frames |
| `merged_full.dll` (four images) | quick gate PASS, 54/54 identical; 720p default, `NR_FP16=1` and `NR_FP16=1,NR_V2=0` identical (`logs/gate_full4.txt`, `logs/full4.txt`) |
| Direct3D 12 test host | `merged_full.dll`, queue mode, 20 frames: PASS, 20 of 20 frames the same through our NGX DLL and through `nr_d3d12_*`. On the card, by the engine's log: 6.29 and 6.03 ms; the base in the same session 7.71 and 7.66 ms. The weights have to lie beside the engine DLL (`work/d3d.sh`) |
| Registers (`work/regs.py`) | `duo32_e4` 156 and 168, `last32_e4` 128, `first32_e4` 126, `dw_b` at most 128, `level_e4` at 512 at most 254, no spills in these |

The matrix was run on the build before the upload fix (`s6`); the final build repeated six of its settings, the gate, the parameters and the race check.

## 7. Switches

| Switch | Default | Off |
|---|---|---|
| `NR_FLOW` | 6 bands | 0: the captured chain |
| `NR_EDGE` | 7 (1 features, 2 `first`, 4 `last` + compose). 8 is not bit-identical: leave it | 0 |
| `NR_GLOBAL_TEAMS` | 3 | 0 |
| `NR_DUO` | 1 | 0 |
| `NR_LEVEL` | **8** (512 channels). 4: 256 channels, slower here | 0 |
| `NR_DWB` | 3 (1: 64, 2: 128 channels) | 0 |

All six at 0 is the base's output, bit for bit, at the base's speed.

## 8. To bring it into `native/`

Copy from `swarm/r4/integ/native/`: `engine.cu`, `features16.cuh`, `global_fm.cuh`, `mid.cuh`, `nodes.cuh`, `onepass32.cuh`, `resample.cuh` (changed) and `duo32.cuh`, `dwb.cuh`,
`edges32.cuh`, `feat32.cuh`, `flow.cuh`, `global_plan.cuh`, `level.cuh` (new). Not `build.ps1`. Then `tools/engine_patch.py make`. The base's DLLs should be
kept as the `before` build. Nothing outside `swarm/r4/integ/` was changed.

Reproduce: `sh swarm/r4/tools/build.sh integ merged.dll`; `sh tools/gpu.sh sh swarm/r4/integ/work/ab.sh <log> 3 60 1920x1080 <dlls>`; `abp.sh` with
`AB_PAUSE=3`; `work/switches.sh merged <log>`; `python work/rep.py <log>` prints a log short.

## 9. Not verified

In game, with or without frame generation; any other card (`sm_80` and `sm_89` are compiled, not run; six bands and `NR_LEVEL=8` were chosen on this one);
the watchdog inside the engine; the cause of the odd base engines; 4K; whether the paused or the saturated figure is nearer to a game's (in a game the
card is busy with other work between two frames). `NR_LEVEL=4` was timed before the `separate()` fix, when by the rule above its picture was wrong (not looked at then; identical now).
The 4000-frame run, the step table, the ablations and the node times were made with the build of 23:15, before the two fixes; the kernels are the same.

## 10. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-24 | native, V1 FP8, `compact_nr.dll` (base of round 4) | DWConv, `.qcal` | A, native | 1920x1080 | 8.141, 7.969, 7.974 ms | `ab.py` 60 rounds, three runs, two engines interleaved, no other job on the machine | swarm/r4/integ |
| 2026-12-24 | native, V1 FP8, merge of round 4 (`flow`, `edges`, `global`, `half`, `mid`; `NR_LEVEL=8`), development build | DWConv, `.qcal` | A, native | 1920x1080 | **6.388, 6.409, 6.410 ms** | same runs; paired -1.734, -1.577, -1.563 ms; bit-identical, full gate PASS | swarm/r4/integ |
| 2026-12-24 | the same, four-image build | DWConv, `.qcal` | A, native | 1920x1080 | 6.391, 6.445, 6.129 ms (base 8.037, 8.065, 7.707) | paired -1.626, -1.632, -1.579 ms | swarm/r4/integ |
| 2026-12-24 | base / merge | DWConv, `.qcal` | A, native | 1280x720 | 4.497, 4.394, 4.447 / 3.670, 3.585, 3.588 ms | `ab.py` 60 rounds; paired -0.894, -0.827, -0.866 ms | swarm/r4/integ |
| 2026-12-24 | base / merge | DWConv, `.qcal` | A, native | 2560x1440 | 13.687, 13.524, 12.960 / 11.231, 11.229, 10.620 ms | `ab.py` 40 rounds; paired -2.477, -2.263, -2.346 ms | swarm/r4/integ |
| 2026-12-23 | base / merge, 3 ms of idle card in front of every frame | DWConv, `.qcal` | A, native | 1920x1080 | 7.630, 7.631, 7.635 / 6.066, 6.064, 6.073 ms | `swarm/r4/integ/work/abp.py`, `AB_PAUSE=3`, 60 rounds; an hour later 8.370, 8.156, 7.740 / 6.343, 6.372, 6.040 | swarm/r4/integ |
| 2026-12-23 | sum of the graph's nodes, base / merge | DWConv, `.qcal` | A, native | 1920x1080 | 7.118 / 5.981 ms (minimum), 7.288 / 6.115 (median) | `nodes.py`, three runs, 67 and 62 nodes | swarm/r4/integ |
| 2026-12-24 | base / merge through the Direct3D 12 test host, queue mode, 20 frames | DWConv, `.qcal` | A, native | 1920x1080 | 7.709, 7.660 / 6.289, 6.032 ms (means, engine's log: NGX route, direct route) | one run each, not interleaved | swarm/r4/integ |

## 11. Left behind

- `tools/bench/ab.py` never manages to delete the copies it makes for switches (`native/out/_ab<n>_<pid>.dll`): the DLL is still loaded when it tries. I removed mine;
  those of the other tracks are still there, several GB. They can go once no track runs.
- `swarm/r4/integ/native/out/cublas*.dll` are hard links to the files in `native/out/`.
- `m1.dll` to `m4.dll` are the merge states of section 1.
