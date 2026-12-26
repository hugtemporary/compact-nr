# Round 3, track `toggle`: the network switched off and on from the F10 menu

2026-12-22 23:35 to 2026-12-23 00:15 local. Machine A (RTX 5060 Laptop GPU 8 GB, driver 621.47). GTA VI in the
LarpMoreBetter test copy `<test copy>`, 1920×1080, DLSS balanced
(render 1120×624), bench runs with a still camera over the canal (`swarm/r3/toggle/work/route-still.txt`, 40 s),
engine `compactnr\compact_nr.dll` as deployed (not changed). Four game starts, each through `sh tools/gpu.sh`.
No game is left running.

## 1. Result first

- **The row is there and the switch works on both routes.** F10, Graphics, **"Compact NR"** (Off / On), directly
  above "Compact NR intensity". It calls the new `larp_gpu::compactnr::set_enabled(bool)`. Off: the present is
  left as the title made it (nothing recorded, no engine frame, no copy); the engine and its memory stay. On: the
  very next present is given to the network, with the history reset. Starts On, session only, not saved to
  `lmb.toml`, locked ("Locked by launch flag") when the game was not started with `LARP_COMPACT_NR=1`. The
  intensity row stays operable while Off.
- **The same switch by a file**: `LARP_COMPACT_NR_ENABLED_FILE` (`run.ps1` names `compactnr\enabled.txt` outside
  a bench run), `on` / `off`, read four times a second; `compactnr-tools\set-enabled.ps1 on|off` writes it. Last
  writer wins against the menu; the menu shows the state in effect.
- **Verified in game through the file, direct route and NGX route** (§3): while off, zero frames reach the engine
  (no timing line, the adapter's serial numbers and the fence values go on without a hole across 6.7 to 11.7 s
  and 191 to 312 presents), the card's utilisation falls from 96–98 % to 65–85 %, its memory does not move, and
  the lift the network adds is gone from the presented picture; on again, the first frame carries the reset
  (`reset=1` in the adapter's own log, on both routes); no "given up", no error. Dumps, the split, the timing
  file and sequences keep working after a switch.
- **Not verified: the F10 row operated in the running game.** A scripted run has no overlay. What is verified
  of the menu is its code path in a unit test. **The user has to try the row by hand** (§4).
- **Not proven pixel for pixel: "the shown picture equals the title's picture" while off.** It holds by
  construction (the pass returns before any list of ours is recorded, so nothing of ours can write the picture)
  and the captured pictures agree with it (the network's lift is absent), but no byte comparison was made: with
  nothing recorded there is no second picture to compare with.
- **One of the four starts was wasted** by a mistake in my run script (`t2`, §3.4): its switches fell in the
  loading screen. It still shows that switching before the engine exists does no harm.
- **Not exercised in game: a sequence that is being written when the switch goes off** (the 12-frame sequence
  meant for it ended 1.9 s before the switch was taken). That case goes through the code every not-given present
  already uses (`skipped` lines).

## 2. What changed, by file and function

Copies of the files as found: `swarm/r3/toggle/before/` (and `larp-before-toggle.diff`, the working tree's diff
against the branch before this track).

### Host (`third_party/larp-more-better`, branch `compact-nr-direct`, working tree, not committed)

**`crates/larp-gpu/src/compactnr.rs`**

- New: `static ENABLED`, **`pub fn set_enabled(on: bool)`**, **`pub fn enabled() -> bool`**, `switch_of`
  (what a switch file may say), `enabled_file` (the quarter-second poll, the same pattern as `intensity_file`),
  `Settings::enabled_file` read from `LARP_COMPACT_NR_ENABLED_FILE` in `settings()`, the reason `SWITCHED_OFF`
  with its log line in `shown_as_it_is`.
- `present_frame()`: `enabled_file(settings)` at the top (so the file is read on every present, also in menus
  and while off); behind the check that an engine of the right size exists and before the `IDLE` check and the
  branch to the NGX route: `if !enabled() { return shown_as_it_is(Some(engine), SWITCHED_OFF) }`. That clears
  `engine.history`, so the first frame after is handed `reset` on either route by the code that was there
  (`let reset = !engine.history || inputs.reset`); a log line "switched on again … reset=true" says so.
  Because the check sits behind the engine's making, the engine is made (or remade for another size) on the
  worker even while off, so switching on never waits for it.
- Timing file: `Stamped::follows` (the present before was given); `Stamps::written` writes `period_us` 0 for a
  frame that does not follow one. Before, the first line after any stretch of presents not given carried the
  whole stretch as its period.
- Header: the setting, and a section "The switch".
- Unit test `the_switch_reads_on_and_off`.

**Menu** (the same four files the slider touched):

- `crates/larp-ingame-ui/src/settings.rs`: `SettingId::CompactNr` (before `CompactNrIntensity` in the enum, in
  `SettingId::ALL` and in `CATALOG`), `SETTING_COUNT` 205, its `SettingSpec`: `Control::Toggle`, `OFF_ON`,
  default `value::ON`, `When::Now`, as the menu's other on/off rows are written.
- `crates/larp-ingame-ui/src/canon.rs`: the test list `ROWS_OUTSIDE_LMB_CANON`.
- `crates/larp-hle/src/settings/overlay.rs`: `Link::CompactNrSwitch` and its arm in `link`, `apply`
  (`set_enabled(v == value::ON)`, anything above On refused), `persist` (nothing), `shown` (`enabled()`),
  `lock_reason` (`!wanted()` → `LockReason::Launch`, as the intensity row), `timing` (`Takes::Now`),
  `stage_lmb_persist` (nothing).
- `crates/larp-hle/src/settings/overlay/tests.rs`: assertions added to
  `raw_rows_templates_and_exports_round_trip_through_lmb_toml`.

### Tools (`tools/ingame/`, identical copies in the test copy's `compactnr-tools\`)

- New `set-enabled.ps1 on|off [-File <file>]`.
- `run.ps1`: `-EnabledFile <file>` (outside a `-Bench` run `compactnr\enabled.txt` is watched without it); **the
  file is removed at every start**, so a game always starts with the network on (session only). `-Capture
  <folder>` hands `LARP_CAPTURE` on (the host's own frame capture: a file `now` in the folder saves the
  presented picture at half size), used by this track's checks.
- `bench.ps1`: passes both on.

### Choices to know

- **Captures and dumps while off: nothing is recorded.** No dump pair (the frame count does not advance), no
  timing line. A sequence asked for while off (`go`) waits and starts with the first frame after the switch,
  whose line says `reset: true` (seen in game). A sequence being written when the switch goes off gets a
  `{"i":k,"skipped":true}` line a present and ends at its length, as for any present not given (not seen in
  game).
- **The file's meaning**: `on`/`1`/`true`/`yes`, `off`/`0`/`false`/`no`; no file or an empty one: on; anything
  else: a warning and no change. It is acted on only when its content changes. A file that says `off` when the
  game starts makes it start off: that is why `run.ps1` removes it.
- **`set_enabled` without the pass** (`LARP_COMPACT_NR` not 1) only stores the flag; nothing reads it.
- Not changed: `native/`, `ngx/`, the NGX DLL, `docs/`, `AGENTS.md`, the ledger. No commit.

## 3. What was verified, and how

### 3.1 Unit tests (all pass)

- `cargo test --release -p larp-hle raw_rows_templates_and_exports_round_trip_through_lmb_toml`: with the pass
  asked for, the row is not locked, shows On, takes "Now"; `apply_live_setting(CompactNr, OFF)` makes
  `larp_gpu::compactnr::enabled()` false and the row shows Off; the intensity row is still unlocked and sets
  0.6 while off; after another writer (`set_enabled`) the row shows that state; On through the row sets it
  back; value 2 is refused; `lmb.toml` is unchanged.
- `cargo test --release -p larp-ingame-ui`: 193 passed (count, order, blurb width of the catalogue).
- `cargo test --release -p larp-gpu compactnr`: 3 passed (`the_switch_reads_on_and_off`, the NGX map, the
  sequence writer).

### 3.2 In game, direct route (`t1-direct`)

`sh swarm/r3/toggle/work/toggle.sh t1-direct plain -Dump … -DumpEvery 150 -DumpCheck`: `bench.ps1 -NR on -Route
route-still.txt -EnabledFile <copy>\compactnr\enabled-test.txt -Capture … -Timing … -AdapterLog`; while the
camera stood, `set-enabled.ps1 off`, `on`, `off`, `on`, and a capture of the presented picture in each state.
Summary by `work/analyze.py` in `logs/t1-direct.analysis.txt`.

| | First off time | Second off time |
|---|---|---|
| Host log: "switched off" to "switched on again" | 9.94 s | 6.67 s |
| Timing lines (frames given) in between | **0** | **0** |
| Presents not given | 297 (host frames 9099 to 9395) | 191 |
| Adapter serial / fence value before and after | 1002 → 1003 | 1198 → 1199 |
| First frame after, adapter's log | `serial=1003 flags=0x3 (reset=1 …)`, then `serial=1004 … reset=0` | `serial=1199 … reset=1`, then 1200 `reset=0` |
| First timing line after | `period_us` 0 | `period_us` 0 |
| Card utilisation, one sample a second | 97 % → 72 to 83 % → 97 % | 96 % → 70 to 80 % → 97 % |

- Card memory: 7.60 to 7.77 GB through the whole run, no step at a switch: the engine stays.
- The switch is taken within the quarter second: the file written, the log line 0.2 s later at most (the
  script's own time stamps are taken after PowerShell has started, so they run late).
- No "given up", no error line. After the switches, dumps with the check go on: 11 pairs in the run, **input =
  title's picture and shown = output, maximum difference 0 on all** (`logs/t1-direct.dumpcheck.txt`), the
  network's time unchanged (median 8.36 ms before, 8.42 and 8.47 ms after).
- Presents per second while off: 29.8 and 28.5, against 26.4 to 28.5 on: this place is processor-limited (the
  card is at 72 to 83 % while off), so it says little about what Off gains where the card limits.
- Captured pictures (whole frame, half size): mean 65.06 and 65.10 on, 60.39, 58.94, 59.53 off. Boats sail
  through the view (the third "on" capture reads 57.06 with a dark yacht in it), so the split run below is the
  cleaner reading.

### 3.3 In game, NGX route with the split (`t3-ngx-split`)

The same with `-Via ngx -Split`. `logs/t3-ngx-split.analysis.txt`.

| | First off time | Second off time |
|---|---|---|
| "switched off" to "switched on again" | 10.39 s | 7.23 s |
| Timing lines in between | **0** | **0** |
| Presents not given | 312 | 217 |
| Fence value / adapter serial (the DLL's adapter) | 935 → 936 | 1126 → 1127 |
| First frame after (`DLSSNR.Reset` → the adapter's log) | `serial=936 flags=0x7 (reset=1 …)` | `serial=1127 … reset=1` |
| Card utilisation | 97 % → 78 to 85 % → 97 % | 96 % → 78 to 88 % → 97 % |

Presented picture, mean code by part (rows 30 to 510 of 540). With the split the left half is always the
title's and the right half the network's while on:

| Capture | State | Left quarter | Third quarter (right of the middle) |
|---|---|---|---|
| frame 1761 | on | 34.67 | **111.18** |
| frame 1936 | off | 35.62 | **100.45** |
| frame 2040, 2048 | off | 36.31, 35.87 | **100.05, 99.10** |
| frame 2244 | on again | 35.65 | **110.53** |
| frame 2474 | off | 36.49 | **99.60** |
| frame 2682 | on again | 35.73 | **110.73** |

The title's side does not move (34.7 to 36.5); the network's side loses its lift of about 10.5 codes while off
and has it back when on. No "given up", no error, nothing in the DLL's log but its usual lines. Ten dump pairs
through the run: input = title's picture, shown = output, left half = title's, maximum difference 0.

### 3.4 `t2-ngx` (wasted) and `t4-direct-split-seq`

- **`t2-ngx`**: my script took the previous run's log for this run's and switched during the loading screen
  (fixed in `toggle.sh` afterwards). What it shows: off, on, off, on before any engine exists changes nothing
  that follows; the pass then ran 2048 frames on the NGX route, clean. Kept as `logs/t2-ngx-mistimed.*`.
- **`t4-direct-split-seq`** (direct, `-Split -Seq … -SeqFrames 12`, mode `seq`): one off time of 11.67 s, 305
  presents, 0 timing lines, serial 1150 → 1151 with `reset=1`, card 97 % → 65 to 77 %; 26.0 presents a second while off (a capture fell in it). Third quarter of the
  picture 111.69 and 111.14 on, 99.52 off, 110.36 on again; left quarter 35.5 to 36.4.
  Sequences: one before the switch (12 frames, all `reset:false`); **one asked for while off: it started with
  the first frame after the switch (host frame 2454, the frame the timing file resumes with), line 0
  `"reset":true`, the other eleven `false`, complete**. The one meant to straddle the switch had ended before it.
  The frames were deleted; `meta.json` and `frames.jsonl` are kept in `run-t4-direct-split-seq/seq/`.

### 3.5 Not verified

- The F10 row by hand (§4). The row's place in the tab and its look were not seen.
- Byte equality of the shown picture with the title's while off (§1).
- A sequence straddling a switch; the legacy path (`LARP_COMPACT_NR_PATH=legacy`) and `ngx-list` with the
  switch (the check sits before all three paths branch); frame generation with the switch; a change of
  resolution while off; a long off time (longest: 11.7 s).
- What Off gains in frame rate where the card limits (this place is processor-limited).

## 4. What the user has to try by hand

1. `Play - compact NR ON.cmd` in the test copy, into the world.
2. F10, Graphics, last two rows: **"Compact NR"** (On) above "Compact NR intensity".
3. Set it to Off: the picture should lose the network's brightening at once, with no hitch; On: it comes back at
   once (the first frame has no history; say if a flash or a pop is visible there).
4. While Off, move the intensity slider, then switch On: the new intensity should be in effect.
5. Close and reopen the menu: the row shows the state in effect. Restart the game: it starts On.
6. `Play - compact NR OFF.cmd`: both rows are shown locked ("Locked by launch flag").
7. Optional, the same from outside: `compactnr-tools\set-enabled.ps1 off` / `on` while the game runs.
   The same on `Play - compact NR via NGX DLL.cmd`.

## 5. Deployed, and how to go back

In the test copy only:

| File | State |
|---|---|
| `bin\larp.exe` | this track's build (44,403,712 bytes, SHA-256 `90479854…`, built 2026-12-23 00:00) |
| `bin\larp-before-toggle.exe` | the `ngxroute` track's build that was `larp.exe` (SHA-256 `686c8105…`) |
| `compactnr-tools\run.ps1`, `bench.ps1` | replaced (identical to `tools/ingame/`); the ones of before: `swarm/r3/toggle/before/` |
| `compactnr-tools\set-enabled.ps1` | new |
| `logs\bench-t1-direct.*`, `-t2-ngx.*`, `-t3-ngx-split.*`, `-t4-direct-split-seq.*` | this track's runs |
| `compactnr\` | untouched (`enabled-test.txt` of the runs is removed) |

To go back: copy `bin\larp-before-toggle.exe` over `bin\larp.exe`, delete `compactnr-tools\set-enabled.ps1`,
copy `run.ps1` and `bench.ps1` of `swarm/r3/toggle/before/` into `compactnr-tools\` and `tools\ingame\` and delete
`tools\ingame\set-enabled.ps1`. Source tree: the five files of `swarm/r3/toggle/before/` over theirs
(`overlay-tests.rs` is `crates/larp-hle/src/settings/overlay/tests.rs`).

Build: `cargo build --release -p larp` in `third_party/larp-more-better` (5.5 minutes here after the tests).

Kept in `swarm/r3/toggle/` (18 MB): `logs/`, `work/` (`toggle.sh`, `analyze.py`, `route-still.txt`), for each
run its timing file, host log, card samples and captured pictures. Dumps and sequence frames are deleted.

## 6. Ledger rows (ready to paste)

```
| 2026-12-23 | in game, **the network switched off and on while running** (`LARP_COMPACT_NR_ENABLED_FILE`, `set-enabled.ps1`; the F10 row "Compact NR" calls the same `set_enabled`), still camera over the canal (`swarm/r3/toggle/work/route-still.txt`), direct route (`t1`, `t4` with split) and NGX route with split (`t3`), 00:01 to 00:12 local; timing file, adapter log, the host's frame capture | DWConv, `.qcal` and `.gcal` present | A, native (FP8) | 1920×1080 | n/a (function) | Five off times of 6.7 to 11.7 s (191 to 312 presents): **0 frames given to the engine in each** (no timing line; adapter serial and fence value go on without a hole), card utilisation 96–98 % → 65–88 %, card memory unchanged (7.5 to 7.8 GB: the engine stays). **First frame after each: `reset=1` in the adapter's log on both routes**, `period_us` 0. Split view, mean code right of the middle: 110.4 to 111.7 on, 99.1 to 100.5 off; left quarter (title's) 34.7 to 36.5 throughout. Network's time after the switches as before (net median 8.3 to 8.5 ms). No give-up, no error; 21 dump pairs with check: max difference 0. The place is processor-limited: presents per second 26.0 to 29.9 off against 24.8 to 28.5 on, not a measure of what Off gains. The F10 row itself was not operated | [docs/reports/round3/toggle.md](../../docs/reports/round3/toggle.md) |
```

## 7. Proposed doc text

**`docs/INTEGRATION.md` §I16, add at the end of the list (or as §I17 "The F10 on/off row", 2026-12-23):**

> - **F10, Graphics, "Compact NR"** (Off / On), above the intensity row (track `toggle`,
>   `docs/reports/round3/toggle.md`): `larp_gpu::compactnr::set_enabled`. **Off is a bypass with the engine kept**:
>   the present is left as the title made it, nothing is recorded, no frame reaches the engine, and the engine,
>   the weights and about 1 GB of card memory stay, so that On takes effect on the next present. That frame is
>   handed the history reset (`NR_RESET` to the adapter, `DLSSNR.Reset` to the NGX DLL). Starts On; session
>   only, not saved to `lmb.toml`; locked when the game was not started with `LARP_COMPACT_NR=1`; the intensity
>   row stays operable while Off. Both routes, and the split.
> - **The same switch from outside**: `LARP_COMPACT_NR_ENABLED_FILE=<file>` (`on` / `off`, read four times a
>   second, acted on when its content changes; no file: on). `run.ps1` watches `compactnr\enabled.txt` outside a
>   bench run and removes it at every start; `compactnr-tools\set-enabled.ps1 on|off` writes it. File and menu:
>   the last writer wins, and the menu shows the state in effect.
> - **While off** no dump pair and no timing line is written; a sequence asked for starts with the first frame
>   after (its first line says `reset: true`); a sequence being written gets `skipped` lines. In the timing file
>   `period_us` is now 0 for every frame that does not follow a given one.
> - **Measured in game** (2026-12-23, both routes): 0 engine frames over five off times of 6.7 to 11.7 s, card
>   utilisation 96–98 % → 65–88 %, card memory unchanged, `reset=1` on the first frame after, the network's lift
>   gone from the presented picture while off and back after; log clean. **Not yet tried: the row itself in
>   the running game**; not compared byte for byte: the shown picture against the title's while off (it holds
>   by construction: nothing is recorded).

**`docs/INTEGRATION.md` §I9, "Settings"**: add `LARP_COMPACT_NR_ENABLED_FILE`. **§I10**:
`bin\larp-before-toggle.exe`, `compactnr-tools\set-enabled.ps1`, `run.ps1 -EnabledFile`, `-Capture`.

**`AGENTS.md` §4b**, in "It runs in game": "The F10 menu has a "Compact NR" on/off row above the intensity row:
Off bypasses the pass at once and keeps the engine loaded, On resumes on the next frame with the history reset
(INTEGRATION §I16); verified through its file twin `set-enabled.ps1`, not yet tried by hand."

**`docs/measurements/README.md`, "How to reproduce"**:

```
# the network switched off and on while the game runs (still camera; timing, adapter log, captures)
sh swarm/r3/toggle/work/toggle.sh <tag> plain [-Via ngx] [-Split]
.venv/Scripts/python.exe swarm/r3/toggle/work/analyze.py <tag> [split]
```
