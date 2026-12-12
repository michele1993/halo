"""Keep the tasks of some kinds from a pool task JSONL (the `run_eval.py run --tasks` format), lines unchanged.

    python3 -I nf/rejection_sampling/pool_subset.py --tasks pool_tasks_v10.jsonl --kinds workflow pipeline_hidden \
        --out weak_pool_tasks.jsonl

EXP-008 resampled only the workflow and pipeline_hidden pool tasks (64 of 124): the kinds where checkpoint-66 fails
most; the module and pipeline_registry pool tasks already had verified successes from EXP-006's 8 seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--kinds", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    lines = [ln for ln in a.tasks.read_text().splitlines(keepends=True) if ln.strip()]
    kept = [ln for ln in lines if json.loads(ln)["kind"] in a.kinds]
    a.out.write_text("".join(kept))
    print("%d of %d tasks kept (%s)" % (len(kept), len(lines), ", ".join(a.kinds)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
