"""Grep-based convention checks for typed nf-core module ports: check(dir) -> list of failed rules.

Copied from the corpus's data/nf-core-modules/convention_check.py at the pinned snapshot (corpus_pin.json); only this
docstring differs. Rules: singularity, versions, meta-field, meta-read, prefix-style, input record shape,
duplicate-tag, error-text, script executable bit.

usage: python3 -I convention_check.py [--summary] DIR [DIR ...]   (each DIR holds a module's main.nf)
Prints one TSV row per DIR: dir, fail rules. --summary appends per-rule counts. Exit codes: 0 when every DIR passes;
1 when any DIR has a failed rule or an unreadable main.nf; 2 on a usage error.
"""
import collections, os, re, sys
from pathlib import Path

SECTION = re.compile(r"^\s*(input|output|stage|script|stub|exec|shell|when|topic):\s*$")
LINE_RULES = [  # (rule, regex, applies to text with comments stripped)
    ("singularity", r"workflow\.containerEngine|https://depot\.galaxyproject\.org/singularity|community-cr-prod\.seqera\.io/docker/registry|\bcontainer\b[^\n]*['\"]https://"),
    ("versions", r"(?<![\w.-])versions\.yml|END_VERSIONS|^\s*versions\s*:|emit:\s*versions"),
    ("meta-field", r"(?<![\w.$'\"-])meta\d*\s*:"),  # a meta field or argument, whatever its type or value
    ("meta-read", r"\bmeta\d*\.\w"),
    ("prefix-style", r"output_prefix\s*\?:\s*\"\$\{id\}\""),
]
# A module with no inputs reads only task.ext values (args, prefix): its fields are those optional strings, with no id.
_EXT = r"(?:\w+_args\d*|output_\w+)\s*:\s*String\?"
ARGS_ONLY = re.compile(rf"record\(\s*{_EXT}(?:\s*,\s*{_EXT})*\s*,?\s*\)")
ERROR_TEXT = re.compile(r"Input and output names are the same(?![^\n]*output_prefix)")


def strip_comments(text):
    return "\n".join(re.sub(r"(?<!:)//.*", "", l) for l in text.splitlines())


def input_block(text):
    """Lines of the first process input: section, up to the next section label."""
    out, on = [], False
    for l in text.splitlines():
        m = SECTION.match(l)
        if m:
            if on:
                break
            on = m.group(1) == "input"
            continue
        if on:
            out.append(l)
    return "\n".join(out).strip() if on else None


def record_only(block):
    """True when the block is exactly one record(...) with balanced parens."""
    if not block.startswith("record("):
        return False
    depth = 0
    for i, ch in enumerate(block):
        depth += ch == "("
        depth -= ch == ")"
        if ch == ")" and depth == 0:
            return not block[i + 1:].strip()
    return False


def check(d):
    d = Path(d)
    raw = (d / "main.nf").read_text()
    text = strip_comments(raw)
    fails = []
    for rule, rx in LINE_RULES:
        if re.search(rx, text, re.M):
            fails.append(rule)
    if len(re.findall(r"^\s*tag\s+[\"']", text, re.M)) > len(re.findall(r"^\s*process\b", text, re.M)):
        fails.append("duplicate-tag")
    blk = input_block(text)
    if blk is not None and not record_only(blk):
        fails.append("input-not-single-record")
    elif blk is not None and not re.search(r"\bid\s*:\s*String\b", blk) and not ARGS_ONLY.fullmatch(blk):
        fails.append("record-without-id")
    if ERROR_TEXT.search(raw):
        fails.append("error-text")
    for m in re.finditer(r"stageAs\s+file\(\"\$\{moduleDir\}/scripts/([^\"]+)\"", text):
        s = d / "scripts" / m.group(1)
        if not s.is_file() or not os.access(s, os.X_OK):
            fails.append("script-missing-or-not-executable")
    return sorted(set(fails))


def main(argv):
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__.strip())
        return 0
    bad = [a for a in argv if a.startswith("-") and a != "--summary"]
    args = [a for a in argv if not a.startswith("-")]
    if bad or not args:
        print(f"unknown option: {bad[0]}" if bad else "no DIR given", file=sys.stderr)
        print(__doc__.strip(), file=sys.stderr)
        return 2
    counts = collections.Counter()
    failed = False
    print("dir\tconv_fail")
    for a in args:
        try:
            f = check(a)
        except OSError as e:
            f = ["unreadable-main-nf"]
            print(f"{a}: {e.strerror or e}", file=sys.stderr)
        failed |= bool(f)
        counts.update(f)
        print(f"{Path(a).resolve()}\t{','.join(f)}")
    if "--summary" in argv:
        print(f"\nmodules\t{len(args)}")
        for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
            print(f"{k}\t{v}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
