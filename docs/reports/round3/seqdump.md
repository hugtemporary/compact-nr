# Sequence dump for offline replay (round 3, track `seqdump`)

Date: 2026-12-22. Goal: capture N consecutive in-game frames given to the network, with everything needed to replay
them offline, to settle whether the speckle and wash-out of INTEGRATION §I12 come from the history path.

**State: built, deployed, writer unit-tested. Never run in game; the GPU read-back path is unverified.**

## What changed

`third_party/larp-more-better` (branch `compact-nr-direct`, working tree only, nothing committed):

- `crates/larp-gpu/src/compactnr.rs` (+527 lines)
  - Header comment: the three new settings and a section "A sequence written out" with the on-disk layout.
  - `Settings`: `seq`, `seq_frames`, `seq_at`.
  - New section "a sequence of consecutive frames written out": `SeqItem`, `SeqMeta`, `Seq`, static `SEQ`,
    `vector_texel`, `vector_rows`, `json_text`, `json_f32`, `seq_meta`, `seq_line`, `tight`, `seq_writer`,
    `seq_asked`, `seq_start`, `seq_end`, `seq_frame`, `seq_take`, `seq_skipped`.
  - `present` is now a thin wrapper around `present_frame` (the old body). The wrapper compares the given-frame
    counter before and after: a present that was not given to the network while a sequence is under way writes a
    `skipped` line, whatever the reason (menu, no vectors, engine being remade, pass given up).
  - `present_frame`: the scale handed to `nr_d3d12_enqueue` is computed once (`handed`) and the same two `f32`
    go to the engine and to `frames.jsonl`. The output list gets three more copies when the frame belongs to a
    sequence (input proxy, network output, used part of the motion-vector copy). After the list is submitted,
    `seq_take` waits for the fence behind it, maps the three buffers, strips the row padding and hands the bytes
    to the writer thread.
  - A `#[cfg(test)]` test of the writer.
- `crates/larp-gpu/src/host.rs`: one line, `compactnr::present(self, shown, over.len(), frame)` (passes the host
  frame number).

In this repository:

- `tools/ingame/run.ps1`: `-Seq <folder>`, `-SeqFrames <n>`, `-SeqAt <n>`. `-Seq` makes the folder, turns the
  path absolute, deletes a stale `go`, and leaves the path in `logs\compactnr-seq.dir`.
- `tools/ingame/seq-go.ps1` (new): the hand trigger with a countdown (see below).

Deployed to `<test copy>` (the test copy, nothing else touched):

- `bin\larp.exe`: the new build (SHA-256 `e9d41635...30dac`). The previous one is `bin\larp-before-seq.exe`
  (SHA-256 `2b24bbcf...cd15`).
- `compactnr-tools\run.ps1` and `compactnr-tools\seq-go.ps1`: byte-identical to `tools/ingame/`.

## Final on-disk format

As specified, with these clarifications. Everything added is an extra key; no specified key changed meaning.

```
<folder>/seq-<host frame number of the first frame, 6 digits>/     ("-2", "-3", ... appended if it exists)
  meta.json     {"width","height","mv_width","mv_height","mv_format":"rg16f"|"rg32f","frames","motion_sign",
                 "split","notes","lines","complete"}
  frames.jsonl  {"i","frame","reset","motion","motion_scale_x","motion_scale_y",
                 "given","motion_scale_x_bits","motion_scale_y_bits"}     or     {"i":k,"skipped":true}
  f0000.in.rgba, f0000.out.rgba, f0000.mv
```

- **`mv_width`, `mv_height` are the used part of the motion-vector texture**, the `motion_width`/`motion_height`
  handed to `nr_d3d12_record_input` (top-left region; the render size, or the upscale size when the title's
  vectors are at output size), not the texture's allocated size. That region is what the engine maps to uv 0..1
  (`vodka_bridge.cpp` copies exactly that region). `.mv` holds that region only.
- **`.mv` is the title's texture as the title made it**: raw texel values, no scale, no sign applied.
  `motion_scale_x/y` are exactly the two `f32` handed to `nr_d3d12_enqueue`: title `MV.Scale` (0 read as 1)
  × `motion_sign` ÷ render size. So `motion_sign` in `meta.json` is informative only; it is already in the scales.
- `frames` in `meta.json` counts frames with files; `lines` counts lines of `frames.jsonl` (frames + skipped);
  `complete` is true only if the sequence reached its length and every file was written. `meta.json` is written
  at the start with `frames: 0, complete: false` and rewritten at the end, so a crash leaves a readable folder.
- `LARP_COMPACT_NR_SEQ_FRAMES` counts **presents** (lines), skipped ones included. File indices follow `i`, so
  after a skipped line `k` there is no `f<k>.*`.
- `frame` is the host's frame number (the `frame` of `Host::present`). `given` is the count of frames given to
  the network (the number the BMP dump uses, and the one `LARP_COMPACT_NR_SEQ_AT` refers to).
- `motion` is true when the adapter was handed a vector texture with a non-empty used region. It is false for
  every frame under `LARP_COMPACT_NR_MOTION=0` (then no `.mv` files; the scales are still recorded).
- `reset` is the flag handed to the engine. **The first frame of a hand-triggered sequence normally has
  `reset:false`**: the engine had history from before the capture. The replay cannot reproduce frame 0; it should
  seed its history from frame 0's `.in.rgba`/`.out.rgba` and compare from frame 1 on. The capture does not force
  a reset (it would change the thing being observed).
- Floats are printed with Rust's shortest round-trip form (`0.00089285715`, `1` for 1.0, never an exponent);
  parsed as a double and cast to float32 they give back the exact bits, which are also there as `*_bits` (u32).
- `.out.rgba` is copied from the engine's output texture, so it is the whole network picture under
  `LARP_COMPACT_NR_SPLIT=1` too. `.in.rgba` is our proxy texture: the picture exactly as the adapter read it.
- A sequence ends early, with the reason in `notes` and `complete:false`, if the picture size, the vector texture
  or its used region changes (dynamic resolution, a settings change), if a read-back does not finish within 5 s,
  or if a buffer cannot be mapped.

## How to trigger a capture

From the deployed copy (`<test copy>`):

```powershell
# start the game with the capture armed (nothing is written until triggered)
.\compactnr-tools\run.ps1 -Seq <GAMES>\seqdump -SeqFrames 60
# stand at the canal, alt-tab, then:
.\compactnr-tools\seq-go.ps1            # counts down 8 s (-After <s>), beeps, makes <folder>\go
```

- Go back into the game during the countdown. The game looks for `go` (or `go.txt`) four times a second on frames
  given to the network, deletes it and starts. A second `go` after the first sequence has ended starts another.
- Any other way of creating an empty file named `go` in the folder works too.
- Scripted: `run.ps1 -Seq <folder> -SeqAt 900` starts at the 900th frame given to the network.
- Log lines in `logs\play.log.err`: `compact NR: sequence: started` and `compact NR: sequence: written`
  (with `frames`, `lines`, `complete`, `failures`).
- The game stalls during the capture: each frame is read back before the next is recorded, and the present
  waits when the writer is 8 frames behind. Expect a few frames a second, so move the camera slowly or let the
  water do the moving. Frame generation: leave it off for the capture (not tested with it).
- Do not combine with `-Split` unless wanted: the captured data is the same, but the picture on screen is not.

Disk: a 1080p frame at DLSS balanced is 8.29 + 8.29 + 2.80 MB = 19.4 MB, so 60 frames are 1.16 GB. `C:` had
**44 GB free** at the end of this work (not "a few GB"); that is room for about 35 sequences of 60. Nothing in the
code checks free space; a full disk shows as `FILES MISSING` in `notes` and `complete:false`.

## Verified

- `cargo build --release -p larp` passes; no warning from `compactnr.rs` (the 31 warnings of `larp-gpu` and 5 of
  `larp` are in other files and were there before).
- Unit test `compactnr::tests::a_sequence_is_written_as_the_replay_reads_it`
  (`cargo test --release -p larp-gpu --lib a_sequence_is_written`): passes. It drives the real writer thread
  with made-up frames (one with vectors, one skipped, one without vectors) and checks file names, sizes, absence
  of files for the skipped index and for `motion:false`, that row padding is stripped and rows stay in order
  (pitch 256, width 20 bytes), the exact text of the lines and of `meta.json`, and JSON string escaping.
- The files that test left were parsed with Python's `json`: both files are valid JSON, and the printed scales
  cast to float32 give the recorded bits.
- Both PowerShell scripts parse without errors (parser only; not executed).
- The game was not running when `larp.exe` was replaced.

## Not verified (the game was not run, the GPU was not used)

- **Everything on the card**: that the three copies record and execute without a debug-layer or driver error,
  that the read-back contents are right, that waiting for the fence on the present thread works as intended.
- The trigger in a real run (`go` file seen and deleted, `-SeqAt`), the folder naming, the stall behaviour,
  several sequences in one run.
- `seq-go.ps1` and the new `run.ps1` switches were never executed.
- That `.mv` values are what the engine saw. The file comes from our copy of the title's texture
  (`Inputs.vectors`), the same resource handed to the adapter, not from the adapter's shared buffer; an error
  inside the adapter's own copy or conversion would not show in the dump.
- The `rg32f` path (GTA VI's vectors were reported as a 16-bit format so far; check `mv_format` in `meta.json`).

## Risks, most likely first

1. **Motion texture state.** The copy is recorded as `NON_PIXEL_SHADER_RESOURCE → COPY_SOURCE → back` with
   legacy barriers on our own ring texture, which is the state the adapter itself assumes. If that assumption is
   wrong the debug layer complains or the copy reads garbage; the adapter would have the same problem today.
2. **Row pitch.** Read-back footprints use `RowPitch = align(width × texel bytes, 256)`, the same rule as the
   existing BMP dump (which works in game for the pictures). For the vectors it is new: footprint format is the
   texture's typed format (R16G16_FLOAT or R32G32_FLOAT), copied with a source box of the used region. Check on
   the first capture that `.mv` has plausible values (small near-zero numbers when standing still, smooth
   fields when panning) and no shear.
3. **Waiting on the present thread.** `seq_take` holds the engine lock while it polls our output fence (up to
   5 s). The fence depends only on the engine's CUDA stream and the graphics queue, not on this thread, so it
   should pass within a frame. While it waits, the worker's 3 s watchdog cannot take the lock; if the engine
   hangs, the capture gives up after 5 s and the watchdog acts at the next tick.
4. **Timing changes the content.** The stall lowers the frame rate during capture, so per-frame motion is
   larger than in normal play and the game's own temporal effects behave differently. The replay is exact for
   what was captured, but the captured sequence is not a normal-speed one.
5. **History at frame 0** is not captured (see `reset` above).
6. **Memory.** Up to 8 frames (155 MB) wait in the channel, plus three read-back buffers (19 MB) on the card's
   shared memory side. The buffers live until the sequence ends.
7. **Size changes** end the sequence rather than being written, because `meta.json` has one size.
8. `go` is only looked for on frames given to the network. Triggered in a menu, nothing happens until the game
   is back; `seq-go.ps1` says so after 10 s and leaves the file.

## Text for the shared docs (not edited by this track)

INTEGRATION §I9, settings list: add

> - `LARP_COMPACT_NR_SEQ=<folder>`, `LARP_COMPACT_NR_SEQ_FRAMES` (60), `LARP_COMPACT_NR_SEQ_AT=<n>`: writes a
>   sequence of consecutive frames for offline replay (input, output, motion vectors, the reset flag and the
>   scales handed to `nr_d3d12_enqueue`). Starts when a file `go` appears in the folder
>   (`compactnr-tools\seq-go.ps1`) or at the n-th given frame. The game stalls while it writes; 19.4 MB a frame
>   at 1080p. Layout: header of `crates/larp-gpu/src/compactnr.rs`. `run.ps1 -Seq/-SeqFrames/-SeqAt`.

INTEGRATION §I12, check 3 (history and motion): "a sequence dump exists for this (`-Seq`), built and deployed
2026-12-22, not yet run in game."

AGENTS.md §4 table, `tools/` row: `tools/ingame/seq-go.ps1`. Deployed copy: `bin\larp-before-seq.exe` is the
build of before this change.

No measurement was made, so there is nothing for the ledger.
