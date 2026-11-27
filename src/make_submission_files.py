"""Extract the separately-uploaded submission files and check them against venue limits.

Ocean Engineering takes the highlights as their own editable file rather than
reading them out of the manuscript, and enforces limits that are easy to breach
during revision -- a highlight creeps past 85 characters, a keyword gets added,
the abstract grows while a result is being corrected. Everything here is derived
from `paper/manuscript.tex`, so the uploaded files cannot drift from the source
and the limits are checked mechanically rather than by eye.

Exits non-zero when a hard limit is breached, so it can be run before a build.

Limits encoded (Elsevier / Ocean Engineering author guidance):
  highlights   3 to 5 bullets, 85 characters each including spaces
  keywords     at most 6, single concepts, no "and"/"of" constructions
  abstract     Ocean Engineering asks for roughly 200 words; Elsevier's general
               ceiling is 250. Both are reported; 250 is the hard failure.

Usage:
    python src/make_submission_files.py
"""
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER = REPO_ROOT / "paper"

MAX_HIGHLIGHT_CHARS = 85
HIGHLIGHT_RANGE = (3, 5)
MAX_KEYWORDS = 6
ABSTRACT_TARGET = 200
ABSTRACT_HARD = 250


def detex(s):
    """Rendered length is what the limit applies to, not the source length."""
    s = re.sub(r"\\citep?\[[^\]]*\]\{[^}]*\}", "", s)
    s = re.sub(r"\\citep?\{[^}]*\}", "", s)
    s = s.replace("$\\sim$", "~").replace("$\\times$", "x")
    s = re.sub(r"\$\\pm\$", "+/-", s)
    s = re.sub(r"\\,", " ", s)
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    s = s.replace("--", "-").replace("~", " ")
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", s)
    s = re.sub(r"[{}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def block(tex, env):
    m = re.search(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (env, env), tex, re.S)
    if not m:
        raise SystemExit(f"no {env} environment in manuscript.tex")
    return m.group(1)


def main():
    tex = (PAPER / "manuscript.tex").read_text()
    problems, warnings = [], []

    items = [detex(i) for i in block(tex, "highlights").split("\\item") if i.strip()]
    if not HIGHLIGHT_RANGE[0] <= len(items) <= HIGHLIGHT_RANGE[1]:
        problems.append(f"{len(items)} highlights; the limit is "
                        f"{HIGHLIGHT_RANGE[0]}-{HIGHLIGHT_RANGE[1]}")
    print(f"Highlights ({len(items)}):")
    for i, h in enumerate(items, 1):
        over = len(h) - MAX_HIGHLIGHT_CHARS
        flag = f"  <-- {over} OVER" if over > 0 else ""
        print(f"  {i}. [{len(h):3d}] {h}{flag}")
        if over > 0:
            problems.append(f"highlight {i} is {len(h)} characters "
                            f"({MAX_HIGHLIGHT_CHARS} allowed)")

    kws = [detex(k) for k in block(tex, "keywords").split("\\sep") if k.strip()]
    print(f"\nKeywords ({len(kws)}): " + "; ".join(kws))
    if len(kws) > MAX_KEYWORDS:
        problems.append(f"{len(kws)} keywords; at most {MAX_KEYWORDS}")
    for k in kws:
        if re.search(r"\b(and|of)\b", k):
            warnings.append(f'keyword "{k}" joins concepts with and/of')

    abstract = detex(block(tex, "abstract"))
    n_words = len(abstract.split())
    print(f"\nAbstract: {n_words} words")
    if n_words > ABSTRACT_HARD:
        problems.append(f"abstract is {n_words} words; the ceiling is {ABSTRACT_HARD}")
    elif n_words > ABSTRACT_TARGET:
        warnings.append(f"abstract is {n_words} words; Ocean Engineering asks for "
                        f"about {ABSTRACT_TARGET}")

    (PAPER / "highlights.txt").write_text("\n".join(items) + "\n")
    (PAPER / "abstract.txt").write_text(abstract + "\n")
    print(f"\nwrote paper/highlights.txt, paper/abstract.txt")

    for w in warnings:
        print(f"WARNING: {w}")
    for p in problems:
        print(f"FAIL: {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
