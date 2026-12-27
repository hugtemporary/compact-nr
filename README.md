# Compact neural rendering for DLSS 5

DLSS 5 Neural Rendering takes a frame a game has already drawn and re-renders it with a neural network, at the same
resolution: it is not an upscaler. NVIDIA's network is heavy. This project runs a **smaller,
distilled version of that network** fast enough for a mid-range laptop card, and packs it as **one DLL** that takes
the place of `nvngx_dlssnr.dll`.

The goal is a file you drop into a folder and that works by itself on NVIDIA RTX 20 and newer, later on AMD RX 6000
and newer, at **8 ms a frame or less at 1080p** on the development machine.

## Where it stands

Developed and measured on one machine, a laptop with an RTX 5060 (8 GB); testers have timed it on two other cards.

| What | Result at 1080p | Where |
|---|---|---|
| Fast path, FP8 (RTX 40 and 50) | **6.06 to 6.08 ms** a frame; 6.0 to 6.1 ms inside a game; since round 5 about 0.1 ms less with the RTX 50 kernels, 0.06 with the RTX 40 ones, both measured on this RTX 5060 | the development machine |
| RTX 30 path before INT8 | **15.5 ms** (15.0 ms with a smaller border) | a tester's RTX 3060 12 GB, an earlier release, not tuned |
| RTX 30 path, its kernels: INT8 products where they are faster, else FP16 | **8.4 to 8.6 ms**, 11.3 all in FP16 in the same runs | the development machine; INT8 has run on no RTX 30 |
| The same two with the "Faster" mode, off by default: half of the deepest blocks reused from the last frame | **about 0.7 and 0.8 ms less** | the development machine; not yet judged in a game |
| FP16 path with the kernels for RTX 20 | 15.85 ms | the development machine |
| FP16 path, RTX 20, an engine of a few days earlier | 10.24 ms | a tester's RTX 2080 Ti |
| NVIDIA's full network in an open reference engine, for comparison | 20.3 ms | the development machine |

- **Picture**: on the model's exact weights the FP16 path equals the PyTorch model within one 8-bit code. The DLL of
  the releases runs one set of weights rounded for FP8 on every card; an automatic gate checks it against the exact
  model on sequences captured in a game, and it passes on the FP8 path.
- **In a game**: a small loader brings the DLL into the released LarpMoreBetter 0.9.0 with no change to it, with a panel of
  its own (F2: the faster mode, intensity, style, local tone, structure, skin structure) and a log a tester can send. It has also run in a host that loads it itself.
- **Not there yet**: the RTX 20 and 30 path is above the target, no RTX 40 has run it, no RTX 20 or 30 has run it in a game, and
  nothing runs on AMD.

Every number with its conditions: [docs/measurements/README.md](docs/measurements/README.md). What is left to
do: [docs/TODO.md](docs/TODO.md).

## What is planned

- The DLL tunes itself to the card it finds, with nothing to start by hand.
- It never fails: FP16 when the fast path cannot run, the untouched picture when nothing can.
- The RTX 20 path at about 8 ms on a Turing card.
- A lighter variant of the network, about 0.7 ms faster, if its picture is judged good enough.
- AMD: RX 9000 first, then RX 7000 and 6000.

The working list is [docs/TODO.md](docs/TODO.md).

## One limit to know

A game that asks NVIDIA's own loader for the feature will not take this DLL: that loader only accepts files signed by
NVIDIA. The DLL runs where the host program loads it itself, or where `loader/` brings it in from outside: today that is
LarpMoreBetter 0.9.0, and other hosts need a small adaptation ([docs/INTEGRATION.md](docs/INTEGRATION.md) §I20).

## What you need that is not in this repository

No weights, no dataset, no game file and no NVIDIA binary is tracked. A built `nvngx_dlssnr.dll` **with the model
inside** is in the test package of this repository's releases (as `compact-nr.dll`), with the agreement of the model's author. To
build and run from source you bring:

| Needed for | What | Notes |
|---|---|---|
| Building the engine | The model author's CUDA engine archive, `sm75_mixed_int8_phase2.zip` | This repository holds a patch for it and this project's kernels, not the author's files |
| Running anything | The compact model's checkpoint, `e2e_distill_0007000.pt`, or a weight pack of the same model | Exported once to `model_dwconv.fp16` |
| The FP8 path at full quality and speed | Calibration frames: pairs of consecutive frames with motion vectors | They make two calibration files beside the weights; without them the path runs, slower and less exact |
| Comparing with the reference | The author's PyTorch definition of the model | Only for that comparison |
| Playing | A host program that loads the DLL, and your own copy of a game | See "Into a game" |

Tools: Windows 11, an NVIDIA RTX card, Visual Studio 2022 with the C++ build tools, CUDA Toolkit 13.5, Git for
Windows, Python 3.11.

## Build and run

From the repository root, in PowerShell, in a fresh clone:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'

# the engine's sources: the author's archive plus this project's patch
.venv\Scripts\python tools\engine_patch.py apply <path>\sm75_mixed_int8_phase2.zip
# the weights
mkdir -Force native\out | Out-Null
.venv\Scripts\python native\export.py <path>\e2e_distill_0007000.pt native\out\model_dwconv.fp16

# the engine alone, and a timing without any game
powershell -ExecutionPolicy Bypass -File native\build.ps1
.venv\Scripts\python native\smoke.py --weights native\out\model_dwconv.fp16 --width 1920 --height 1080 --frames 200

# the product: one nvngx_dlssnr.dll with the engine inside; it needs only the weights beside it
# (a release also holds the kernel variants a tuner's plan may name: before it,
#  python tools\ptx\pack_variants.py native\out\pack_rtx20.zip native\build\kit_variants
#  $env:NR_PTX_VARIANTS = (Resolve-Path native\build\kit_variants).Path)
powershell -ExecutionPolicy Bypass -File ngx\build.ps1 -OneFile
# the same with the model inside, once the calibration files exist: one weight file for every card, then the link
python tools\qcal\merge.py native\out\model_dwconv.fp16 native\out\model_q8 --bytes
powershell -ExecutionPolicy Bypass -File ngx\build.ps1 -OneFile -Relink -Weights native\out\model_q8\model_dwconv.fp16
```

The engine picks its path from the card. Its log, `compact_nr.log` beside the DLL, says which path ran and how long
each frame took; send it with any report. The rest is in [docs/NATIVE.md](docs/NATIVE.md): every build (§N5), the
calibration files (§N11), how to read the log (§N14), every switch (§N19).

**Testing a card without a toolkit and without a game**: `python tools\card_test.py` needs only Python and the display
driver. It checks the picture, times the frame at 1080p, runs the autotuner and writes one text file to send
back. `sh tools/make_kit.sh --cards` makes the folder to give to a tester, around the released DLL with the model
inside: no weights file to add (§N16).

## Into a game

**LarpMoreBetter 0.9.0 as released**: the test package goes into its `mods` folder; its `README.txt` says
the rest. It is in this repository's releases (pre-release `v0.2.0-test3`); to build it: `loader\build.ps1`, then `loader\package.ps1`.

In other hosts the DLL goes where the host loads it; one built without the model needs `model_dwconv.fp16` and its
calibration files beside it.
[docs/INTEGRATION.md](docs/INTEGRATION.md) has the steps for each host (§I17, §I19, §I20), what proves that the network
ran, and the patches and scripts that build a host from source (`host/`, §I10).

## Checking a change

```powershell
# picture: PASS, WORSE or FAIL against the DLL of before the change (docs/quality-gate.md)
.venv\Scripts\python tools\quality\gate.py native\out\compact_nr.dll --quick --base <the DLL of before>
```
```sh
# speed: both DLLs interleaved in one process
sh tools/gpu.sh .venv/Scripts/python.exe tools/bench/ab.py 90 <base> <candidate>
```

Every measurement goes into the ledger, and the documentation is kept short by rule
([docs/CONVENTIONS.md](docs/CONVENTIONS.md) §C4, §C6).

## Licences

GNU General Public License v3 ([LICENSE](LICENSE)). The patches in `host/` are changes to a GPL v3 program. The patch
in `native/patches/` applies to the model author's files, which are not distributed here. `ngx/` was written from
NVIDIA's public headers and contains no NVIDIA code. `vendor/nr-dropin/` (MIT) and `vendor/minhook/` (BSD) are
third-party code, with their notices in those folders. This project is not affiliated with NVIDIA or with the authors of the hosts.
