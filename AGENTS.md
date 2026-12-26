# DLSS5 — drop-in DLL for the distilled compact DLSS-NR model

This file is the entry point for anyone, human or agent, who works in this repository: what the project is, the
rules, how the repository is laid out and where each subject is documented. It holds no status and no plan: those
are in the documents of §5. Building and running: [README.md](README.md).

## 1. The project on one page

We build a **DLL that replaces `nvngx_dlssnr.dll`** (DLSS 5 Neural Rendering). The end user puts one file into their
game, emulator or wrapper and it works, on **NVIDIA RTX 20 and newer** and on **AMD RDNA 2, 3 and 4** (RX 6000,
7000 and 9000).

The network is not NVIDIA's as shipped. It is a **distilled "compact" checkpoint**, trained in FP16, with three
changes from the original (MODEL §M):

1. **Output intensity**: the head divides by 2 instead of 4, and is tunable.
2. **Bilinear upsampling** instead of nearest neighbour.
3. **DWConv instead of attention** in 14 blocks: V projection → 3×3 depthwise conv → output projection.

Four execution variants, selected at run time from the hardware:

| Variant | Hardware | Precision | Key instruction |
|---|---|---|---|
| **V1 NVIDIA** | SM ≥ 89 (RTX 40/50) | FP8 E4M3 end to end, FP16 accumulation | `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` |
| **V2 NVIDIA** | SM 75 to 87 (RTX 20/30) | FP16; on SM80–87 INT8 products by stage (KERNELS §K9) | `m16n8k8…f16` on SM75; `m16n8k32…s8`, `m16n8k16…f16` on SM80–87 |
| **V1 AMD** | RDNA4 (RX 9000) | quantized fast path | `VK_KHR_cooperative_matrix` |
| **V2 AMD** | RDNA3 (RX 7000) and RDNA2 (RX 6000) | FP16 fallback | AMD-specific kernels where they exist |

**Performance target: ≤ 8 ms a frame at 1080p on the development machine** (RTX 5060 Laptop GPU, ARCHITECTURE §A6).
Throughput comes before numerical exactness.

## 2. Rules that are not up for debate

These come from repeated corrections by the model's author and the user. Breaking them wastes everyone's time.

- **R1 — Modify the PTX kernels, do not replace them.** The fast path is PTX. Adapt those kernels; do not rewrite
  them as high-level CUDA C or generic cuBLAS calls (KERNELS §K1).
- **R2 — Use exactly the prescribed MMA instructions** (KERNELS §K2). No "temporary" FMA variant: the memory layout
  depends on the instruction and would have to be redone.
- **R3 — FP16 accumulation everywhere.** Never an FP32 DWConv. V1 is FP8 end to end. One exception: the s32 sums of the
  RTX 30's INT8 products (DECISIONS §D57).
- **R4 — Throughput first.** Do not chase bit-exact parity. Tolerance is an output MSE around 0.01, plus example
  frames given to the user for a perceptual check (QUANTIZATION §Q5).
- **R5 — V2 uses only operations Turing supports.** V1 may use anything SM89+ offers.
- **R6 — Do what was asked, directly.** No scenic route and no stop-gap "for now". If you disagree on a technical
  point, say so in one sentence with a measurement, then apply the decision.
- **R7 — Measure before claiming.** Every performance or quality claim cites a measurement: GPU, resolution,
  variant, method (CONVENTIONS §C4).
- **R8 — No weights, no datasets, no NVIDIA binaries in git** (CONVENTIONS §C2).
- **R9 — Every measurement goes into the ledger.** Read [docs/measurements/README.md](docs/measurements/README.md)
  before measuring and append to it after, in the same session, with full conditions. Never overwrite an old row.

## 3. Where to find what

| Document | Content | Prefix |
|---|---|---|
| [README.md](README.md) | What the project is for, build, install and run; what a machine needs that is not in git | — |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | DLL layout, backend selection, toolchain, the repository path by path (§A8) | §A |
| [docs/MODEL.md](docs/MODEL.md) | Compact network, the three changes, inputs and outputs, checkpoints | §M |
| [docs/KERNELS.md](docs/KERNELS.md) | PTX, MMA instructions, DWConv, resampling, time budget | §K |
| [docs/QUANTIZATION.md](docs/QUANTIZATION.md) | FP8 and INT8 calibration, QAT, dataset, acceptance criteria | §Q |
| [docs/INTEGRATION.md](docs/INTEGRATION.md) | The one-file DLL and the NGX interface, the loader, the hosts, the signature problem | §I |
| [docs/NATIVE.md](docs/NATIVE.md) | The engine in `native/` as it is: files, build, the paths, every switch (§N19), current timings (§N20) | §N |
| [docs/VULKAN.md](docs/VULKAN.md) | The Vulkan backend for AMD cards: files, paths, layout, switches, how it is checked | §V |
| [docs/measurements/README.md](docs/measurements/README.md) | **Measurement ledger**: every number, the reference points, how to reproduce; dated notes beside it | — |
| [docs/quality-gate.md](docs/quality-gate.md) | How picture quality is judged (`tools/quality/gate.py`, QUANTIZATION §Q8) | — |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Decision log and open questions | §D, §O |
| [docs/TODO.md](docs/TODO.md) | **What is left**: decided and to build, waiting for the user or for hardware, not started | — |
| [docs/CONVENTIONS.md](docs/CONVENTIONS.md) | Hygiene: git, measurements, kernels, docs (§C6), the user's installs (§C8) | §C |
| [docs/REFERENCES.md](docs/REFERENCES.md) | Reference repositories and what we take from each | §R |
| [docs/reports/](docs/reports/README.md) | What each track of each round wrote, as written: the archive behind the other documents | — |
| [vendor/nr-dropin/README.md](vendor/nr-dropin/README.md) | What this repository carries of nr-dropin, from which archives, with which changes | — |

Every paragraph has a stable identifier (`§K2`, `§Q3`, …). Cite these in commits, code comments and discussion.
**An identifier is never renumbered.** A superseded paragraph is marked "replaced by §X" and kept.

## 4. The repository

| Path | What it is |
|---|---|
| `native/` | The engine (`compact_nr.dll`): the model author's CUDA engine, not tracked (put in place by `tools/engine_patch.py`, NATIVE §N1), with this project's kernels on top |
| `ngx/` | Our `nvngx_dlssnr.dll`: the NGX exports on the engine, alone or with the engine inside (INTEGRATION §I14, §I19) |
| `vulkan/` | The Vulkan backend (VULKAN §V1): the same network for cards that are not NVIDIA's, inside the product DLL |
| `loader/` | `dlss5-loader.dll`: brings the network into a host from outside, no file of the host changed (INTEGRATION §I20) |
| `vendor/nr-dropin/` | nr-dropin's kernel generators, autotuner and weight-pack loader, MIT (REFERENCES §R6) |
| `host/larp-more-better/` | Patches against LarpMoreBetter v0.8.1 and the scripts that build and deploy it (INTEGRATION §I10) |
| `tools/` | Build helpers, timing, the quality gate, replay, calibration, tuners, in-game scripts |
| `docs/` | Design, decisions, the measurement ledger, the rounds' reports |
| `native/out/`, `third_party/`, `local/`, `swarm/` | Untracked: build output and weights, external checkouts, local settings, scratch kept from the rounds |

File by file: ARCHITECTURE §A8.

## 5. State and next work

This file does not hold them (the former §4b, a status, and the former order of work are replaced by this section).

- **What is left, and who or what it waits for**: [docs/TODO.md](docs/TODO.md). Start there when picking up work.
- **Where the project stands**: "Where it stands" in [README.md](README.md); current timings in NATIVE §N20; every
  number in the ledger.
- **What was decided and why, and what is open**: [docs/DECISIONS.md](docs/DECISIONS.md).

## 6. How to work here

- **Language**: everything written to the repository is in English (CONVENTIONS §C1).
- **Before measuring or changing a kernel**: the ledger (R9), CONVENTIONS §C4 and §C5.
- **Git**: one logical change per commit, at the end of each finished step; never push without the user's agreement
  (CONVENTIONS §C3).
- **The user's installs**: test in a copy, no system-wide change without a go-ahead (CONVENTIONS §C8).
- **When a piece of work is finished**: the ledger, then the document that owns the subject, then `docs/TODO.md`
  (a done item leaves it). A decision made or reversed gets an entry in `docs/DECISIONS.md`, and the affected
  document is fixed in the same commit.
- **Docs do not pile up** (CONVENTIONS §C6): one fact, one place, in the document of §3 that owns it; a change of
  state rewrites the sentence that held the old state. `python tools/docs_check.py` holds a size budget per file and
  must pass before a commit that touches a doc.
- **This file stays an entry point**: rules, layout, pointers. No status, no task list, no measurement. It is the
  only tracked instruction file; a local `CLAUDE.md` or similar only points here.
