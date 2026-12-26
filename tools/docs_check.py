"""Keep the documentation from piling up (docs/CONVENTIONS.md C6). Standard library only.

usage:  python tools/docs_check.py

Checks, on the files that describe the present state (not the reports, not the dated measurement notes):
  1. size: each file against its budget in BUDGET_KB below;
  2. references: every paragraph cited as a section sign plus letter and number exists as a heading of its file.
Exit code 1 when a check fails. A file over its budget is condensed, the budget is not raised without the user.
"""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# kB of UTF-8 text. Set a little above the size after the clean-up of 2026-12-25.
BUDGET_KB = {
    "README.md": 9, "AGENTS.md": 11, "docs/CONVENTIONS.md": 6, "docs/ARCHITECTURE.md": 11,
    "docs/KERNELS.md": 7, "docs/QUANTIZATION.md": 9, "docs/REFERENCES.md": 10, "docs/MODEL.md": 14,
    "docs/quality-gate.md": 13, "docs/INTEGRATION.md": 55, "docs/NATIVE.md": 85,
    "docs/VULKAN.md": 8,
    "docs/TODO.md": 12,   # room for each item to be understood cold (user, 2026-12-27): done items leave, open ones are not cut to fit
    "docs/DECISIONS.md": 70,   # a log: it grows by one short entry per decision (C6)
}
OWNER = {"A": "docs/ARCHITECTURE.md", "M": "docs/MODEL.md", "K": "docs/KERNELS.md", "Q": "docs/QUANTIZATION.md",
         "I": "docs/INTEGRATION.md", "N": "docs/NATIVE.md", "R": "docs/REFERENCES.md", "C": "docs/CONVENTIONS.md",
         "V": "docs/VULKAN.md", "D": "docs/DECISIONS.md", "O": "docs/DECISIONS.md"}


def main():
    bad = 0
    text = {name: (ROOT / name).read_text(encoding="utf-8") for name in BUDGET_KB}
    for name, budget in BUDGET_KB.items():
        kb = len(text[name].encode("utf-8")) / 1000
        if kb > budget:
            bad += 1
            print(f"OVER BUDGET  {name}: {kb:.1f} kB, budget {budget} kB: condense it (CONVENTIONS C6)")
    known = set()
    for letter, name in OWNER.items():
        known |= {letter + n for n in re.findall(rf"^#{{2,3}} {letter}(\d+[a-z]?)\.", text[name], re.M)}
    for name, body in text.items():
        cited = {letter + number for letter, number in re.findall(r"§([A-Z])(\d+[a-z]?)", body)}
        for ref in sorted(cited - known, key=lambda r: (r[0], int(re.sub(r"\D", "", r)))):
            if ref[0] in OWNER:
                bad += 1
                print(f"NO SUCH PARAGRAPH  {name} cites §{ref}")
    print("docs_check: " + ("FAILED" if bad else f"OK, {len(text)} files, {len(known)} paragraphs"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
