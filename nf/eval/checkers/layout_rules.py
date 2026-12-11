"""The layout rule of typed workflow files and launchers: layout(dir) -> first violated rule for dir/main.nf, or ''.

Copied from the corpus's data/nf-core-subworkflows/verify_workflow.py at the pinned snapshot (corpus_pin.json): its
`layout` function and the three tables it uses, unchanged. main.nf starts with a licence comment, then
`nextflow.enable.types = true`, includes, the workflow, processes, `def` functions and `record` types, in that order.
"""

import re
from pathlib import Path

RANK = {"types": 0, "include": 1, "workflow": 2, "process": 3, "def": 4, "record": 5}
ITEM = re.compile(r"^(nextflow\.enable\.types\b|include\b|workflow\b|process\b|def\b|record\b|enum\b)")
ITEM_KIND = {"nextflow.enable.types": "types", "enum": "record"}


def layout(d):
    """First violated layout rule for d/main.nf, or ''."""
    lines = (Path(d) / "main.nf").read_text().splitlines()
    head = []
    for l in lines:
        if not l.startswith(("//", "/*", " *", "*/")):
            break
        head.append(l)
    if not head or not head[0].startswith(("//", "/*")) or not re.search(r"copyright|licen[sc]e", "\n".join(head), re.I):
        return "no-licence"
    items, in_triple = [], False
    for n, l in enumerate(lines, 1):
        if not in_triple:
            m = ITEM.match(l)
            if m:
                kind = ITEM_KIND.get(m.group(1), m.group(1))
                if kind != "types" or re.match(r"nextflow\.enable\.types\s*=\s*true", l):
                    items.append((n, kind))
        if l.count('"""') % 2 or l.count("'''") % 2:
            in_triple = not in_triple
    if not any(k == "types" for _, k in items):
        return "no-types-flag"
    if items[0][1] != "types":
        return f"{items[0][1]}-before-types-flag"
    top = 0
    for n, k in items:
        if RANK[k] < top:
            prev = next(name for name, r in RANK.items() if r == top)
            return f"{k}-after-{prev} (line {n})"
        top = RANK[k]
    return ""
