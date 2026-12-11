"""Compare the last num_unmasked_output_tokens_seen a Halo run logged with the expectation subset_bake.py wrote.

    python3 -I smoke_check.py --log <run.log or W&B export> --subset-report <subset report json>

The value is the number of label tokens that reached the loss over the whole run (Halo's DistributedSFTTrainer sums
labels != -100 per training micro-batch). When the run consumed a whole number of passes over the subset, it must
equal passes x the subset's trained tokens; with masking applied, a wrong turn that still trained would raise it.
Standard library only.
"""

import argparse
import json
import re
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--subset-report", required=True)
    a = ap.parse_args()
    with open(a.subset_report) as fh:
        want = json.load(fh).get("expected_num_unmasked_output_tokens_seen")
    if want is None:
        sys.exit("FAIL: the subset report has no exact expectation (steps x batch not a multiple of the rows)")
    with open(a.log, errors="replace") as fh:
        seen = re.findall(r"num_unmasked_output_tokens_seen['\"]?\s*[:=]\s*([0-9.]+)", fh.read())
    if not seen:
        sys.exit("FAIL: no num_unmasked_output_tokens_seen in the log")
    got = int(float(seen[-1]))
    verdict = "OK" if got == want else "FAIL"
    print(json.dumps({"verdict": verdict, "logged": got, "expected": want}))
    sys.exit(0 if got == want else 1)


if __name__ == "__main__":
    main()
