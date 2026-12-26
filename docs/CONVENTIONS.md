# Conventions

## C1. Language
English everywhere in the repository: docs, code, comments, commit messages.

## C2. What never goes into git
- Weights and checkpoints: `weights/`, `model/`, any `*.pt`, `*.bin`, `*.safetensors`.
- Datasets: `pair_*/`, `*.zip`, `*.npy`, calibration frames.
- NVIDIA binaries and anything extracted from them: `nvngx_*.dll`, extracted weight files.
- Build output: `build/`, `*.spv`, generated `*.ptx`, `*.dll`, `*.exe`, `*.obj`, `*.lib`.
- Logs and captures, unless a small one is the evidence for a decision.

`.gitignore` enforces this. A release may carry a built DLL with the model inside (DECISIONS §D49); git does not. Generated PTX is build output: the generator is the source.

Third-party source that the build uses is tracked under `vendor/<name>/`, with its licence and notices, written by a
script from an archive named by its SHA-256 (`tools/vendor_nr_dropin.py`); the script's `check` lists every file that
differs from the archive, and `vendor/<name>/README.md` says why. `third_party/` stays what it was: untracked checkouts.

## C3. Git
- One logical change per commit. The subject says what changed; the body says why and cites the paragraph it
  implements or changes, for example `KERNELS §K4`.
- A commit that changes behaviour described in `docs/` updates the doc in the same commit.
- Commit at the end of each finished step, on the working branch (user, 2026-12-25; before that: only when asked).
  A track of a swarm commits on its own branch; the integrator merges.
- Never push without the user's agreement: propose it, name the branch and the commits, wait for the answer.

## C4. Measurements
A number without its conditions is not a measurement. Every timing states:

- GPU, driver version, and backend (V1 or V2, NVIDIA or AMD);
- resolution, and whether history was used;
- what was timed (network only, or ingest + network + composite);
- the statistic (minimum or median over N frames) after warm-up;
- back to back or paced (`ab.py --fps 0,<n>`: paced only if the frame is shorter than 1/n s).

Every timing gets a row in the ledger, `docs/measurements/README.md`, and its detail in a dated note beside it
(AGENTS.md R9). Compare with the baseline re-measured in the same run.

Image quality is reported as output MSE against the FP16 PyTorch model, with at least three example frames saved
for the user to look at (QUANTIZATION §Q5).

## C5. Kernels
- Change the generator, never the generated file.
- One kernel change at a time, each followed by a timing and an image check. A change that is slower is reverted,
  not kept "for later tuning".
- Any deviation from the prescribed instructions (KERNELS §K2) needs a decision entry first.
- Kernel comments explain the memory layout and the register assignment, since those are what the next reader
  cannot recover from the code.

## C6. Docs
- Each paragraph has an identifier: a letter for the file and a number. Identifiers are stable; never renumber.
- A paragraph that is no longer true is corrected, or marked "replaced by §X". It is not left to rot.
- Distinguish what was measured, what was read in a source, and what is assumed. Name the source and the date for
  anything read from an external project.
- Unknowns go to "Open questions" in `DECISIONS.md` with enough context to answer them cold.

**Keeping them short** (user, 2026-12-25). The files that are read often, by people and by agents, say how things are
today and nothing else.

- **Rewrite, do not append.** A change of state replaces the sentence that described the old state. No "update",
  "since round N", "now also" paragraph under an older one; a date stands only beside a measurement or a decision.
- **History has four homes and no other**: git, the reports in `docs/reports/` (written once by whoever did the work,
  not edited afterwards), the ledger and its dated notes (rows are added, never changed), and `DECISIONS.md`.
  What was tried and dropped and numbers that a later one replaced go there or nowhere.
- **One fact, one place**: the document that owns the subject (AGENTS.md §3). Elsewhere, a pointer of a line.
- **`README.md` is for someone who arrives**: what the project is for, where it stands, what is planned, what is
  missing from the repository, how to build, the results. No list of switches, no account of a round, no detail of
  a third party or of one card.
- `AGENTS.md` stays an entry point (its §6); `docs/TODO.md` loses an item when it is done.
- **`DECISIONS.md`** is a log and grows, by one entry of a few lines per decision: what, who, when, why. The detail
  goes to the owning document. An answered question keeps its heading and gets the number of the decision.
- **Budgets.** `python tools/docs_check.py` holds a size budget for each of these files and checks that every cited
  paragraph exists. Run it before a commit that touches a doc. A file over its budget is condensed in that commit;
  a budget is raised only with the user's agreement.
- **The clean-up is part of the work.** Whoever finishes a step leaves the docs it touched within budget and free of
  the step's story; an integrator does the same for the whole set before a round is called done.

## C7. Working with the model author
- Ask when something is needed: more calibration data, the conversion script, a clarification of a term.
- Do not ask for more than the task needs. 150 pairs is the stated dataset; ask for more only with evidence.
- When an instruction looks wrong, say so once, briefly, with a measurement or a reference. Then follow the
  decision that comes back.

## C8. Safety around the user's installs
- Test in a copy of a game or emulator folder, never the one the user plays on.
- No registry change, driver setting or system-wide change without an explicit go-ahead for that change.
- Files downloaded from community sources are treated as untrusted: checked by hash where one is published, and
  never executed from the folder they were unpacked into.
