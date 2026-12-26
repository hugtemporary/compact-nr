# Lab, track 2: the original DLL's look controls act on our network (2026-12-27)

Row 9 of `1-state.md`: a host that drives `DLSSNR.Style`, `.LocalToneStrength`, `.LocalStructureStrength`, `.SkinStructureStrength` and
`.UseAutoMask` can now move our network with them, live. **Behind a switch, off by default**: `NR_NGX_CONTROLS=1` in the host's environment. Only
`ngx/` changed; the engine did not.

## What it does

- **On**: every frame, each control the host gives sets the engine's parameter. A `CompactNR.*` value the host also gives wins over its
  counterpart, one by one. A control that is absent, or not finite, leaves the model's own value (style 2, tone 1, structure 1, skin -1, mask on).
- **Off**: the pictures of before, byte for byte.
- **Both**: the layer's log says what the host sends and whether it acts, at the first frame and when it changes (at most one line a second, 200
  in all). With the switch off the host's map is asked for them once a second only (review). A line from a run: `host controls: Style 0, LocalToneStrength 0, LocalStructureStrength 1, SkinStructureStrength -1, UseAutoMask 1; they
  do not act (NR_NGX_CONTROLS=1 makes them)`. A tester's log therefore tells what an unknown host sends.

| Host's name | Read as, in this order | Range (outside: nearest end) | Engine (`NrParams`) | Wins over it |
|---|---|---|---|---|
| `DLSSNR.Style` | int, unsigned, float (fraction cut) | 0 to 2 | `style` | `CompactNR.Style` |
| `DLSSNR.LocalToneStrength` | float, int, unsigned | 0 to 2 | `tone` | `CompactNR.Tone` |
| `DLSSNR.LocalStructureStrength` | float, int, unsigned | 0 to 2 | `structure` | `CompactNR.Structure` |
| `DLSSNR.SkinStructureStrength` | float, int, unsigned | 0 to 2; negative: follows the structure | `skin` | `CompactNR.Skin` |
| `DLSSNR.UseAutoMask` | int, unsigned, float (fraction cut) | 0, or anything else for 1 | `auto_mask` | `CompactNR.AutoMask` |

The ranges are `set_controls`' in the PyTorch definition, and DLSSNR-AMD's. What NVIDIA's DLL does outside them is unknown. DLSSNR-AMD keeps a
control given at creation when a frame lacks it; here only the frame's map counts (every host whose source we have sends all five each frame). A
number set as a double, in a map that does not convert, is not seen.

## Proof

`sh ngx/run_tests.sh 60 <engine dll> "" controls` (new group, 20 runs; `controls_one` runs it on the one-file DLL): the engine built 2026-12-27, RTX
5060 Laptop, 1920x1080, `seq-004102`, 12 frames, intensity 1. Each run must equal, bit for bit, the engine driven directly with the values that ought to act.

| Case | Result |
|---|---|
| Switch absent, or 0; controls sent | the model as it is, 12 of 12; same hash as the unmodified DLL given the same controls (queue and list mode) |
| Switch on, LarpMoreBetter's values (with style 1), queue mode and list mode, FP8; queue mode, FP16 | 12 of 12 each; the FP8 hashes equal that of the same values sent as `CompactNR.*`, to this DLL and to the unmodified one |
| Vodka's values and types | 12 of 12 |
| int, unsigned, float, in a map that converts and in one that refuses the wrong type | 12 of 12 each |
| `CompactNR.*` against `DLSSNR.*`, switch on and off | 12 of 12 each |
| None sent; one sent; NaN and infinity in all five; values far outside the ranges, both ends | 12 of 12 each |
| Changes at frames 4, 7 and 9, two controls taken away at 9; queue mode and list mode; the same with the switch off | 12 of 12 each |

The existing groups, on the relinked one-file DLL (`one`, `alone`, `missing`, `path`, `faults`; `model` with the weights inside) and on the two-file
DLL (`two`, `path`, `faults`): everything passes but one run. `list_debug_layer` stores 11 or 12 Direct3D debug-layer errors, its pictures identical;
the unmodified two-file DLL fails it the same way (INTEGRATION §I14 knows it). `path_missing` also fails on the two-file DLL, changed or not: the
case does not apply there (the DLL finds the weights beside the engine it is pointed at); it passes on the one-file DLL.

Not proven: any real host or game; the Vulkan backend, which takes the same `NrParams`; the RTX 20 and 30; how a real NGX core's map answers a
wrong type.

## The default: a question for the user

What the hosts' fixed values do to the picture (same runs; mean MSE of output against input, how much the network changes at all):

| Values in effect | MSE | Strength of the change (root, today = 1) |
|---|---|---|
| The model's own, which is today's picture | 1.40e-3 | 1 |
| Vodka's (style 0, tone 0, structure 1, skin -1) | 3.75e-4 | 0.52 |
| LarpMoreBetter's defaults (style 2, tone 0.16, structure 0.26, skin 0.18) | 1.69e-4 | 0.35 |

- **For on**: it is what the brief asks; a host's own sliders work with no variable to set; a drop-in should obey the interface it replaces.
- **For off**: a host whose user touched nothing loses half to two thirds of the effect, through values chosen for NVIDIA's network. The DLL cannot
  tell a default from a choice.
- **Who is concerned**: the patched LarpMoreBetter and the Vodka fork give all `CompactNR.*` values every frame, so those win and the switch changes
  nothing there. The loader does not go through NGX. That leaves hosts that are not ours, and builds of ours from before `CompactNR.*`.

**Recommendation: keep it off for now**, name the switch in the release notes, and read the new log line in testers' logs. Turn it on once a host
with real sliders is seen in use. Considered and dropped: letting a control act only after it has moved. A setting saved by the host would then be
ignored at every start, and the picture would jump at the first touch.

## Text proposed for the other documents

- **INTEGRATION §I14**, in place of "The `DLSSNR.*` look parameters ... would change the picture unasked": "The original's controls (`DLSSNR.Style`,
  `LocalToneStrength`, `LocalStructureStrength`, `SkinStructureStrength`, `UseAutoMask`) act with `NR_NGX_CONTROLS=1` only, on the engine's `style`,
  `tone`, `structure`, `skin` and `auto_mask`; a `CompactNR.*` value wins over its counterpart. Off by default: hosts send them unasked, with values
  meant for another network (Vodka's halve the effect). The log says what a host sends, in both states." And `NR_NGX_CONTROLS` in its list of
  variables.
- **INTEGRATION §I19**, list of test groups: "`controls`, the original's look controls against the engine told directly (`controls_one`: on the one-file DLL)".
- **NATIVE**: nothing; the engine is unchanged. **MODEL §M9**, last item: "or the host's `DLSSNR.*` controls (INTEGRATION §I14)".
- **DECISIONS**: the default, once the user has chosen.
