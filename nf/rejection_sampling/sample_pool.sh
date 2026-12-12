#!/bin/bash
# Sample a merged checkpoint on pool tasks with the eval's agent loop and scorer (EXP-006/EXP-008), one Modal app
# (1xH100, vLLM) per call; episodes, tools and scoring run on this machine. Retries a failed run once.
#
#   NF_RS_MODEL=<merged BF16 folder on the Volume> NF_RS_BASE=<BF16 base folder on the Volume> \
#     bash nf/rejection_sampling/sample_pool.sh <app suffix> <temperature> <tasks.jsonl> <out dir> <seed> [seed ...]
#
# EXP-008 (12-12): NF_RS_MODEL=/mnt/halo/checkpoints/EXP-005/michelegaribbo-20261211-141459-full-phase1/merged-checkpoint-66-bf16
# NF_RS_BASE=/mnt/halo/models/devstral-small-2-24b-instruct-2512-bf16; temperature 0.5 (seeds 8-12), 0.9 (13-17),
# 1.0 (18-22) on the 64 weak pool tasks; top_p 0.95 always. Run from the repo root. The app stops when the run
# ends; confirm with `modal app list`.
set -u
if [ $# -lt 5 ]; then
  sed -n '2,11p' "$0"
  exit 2
fi
: "${NF_RS_MODEL:?set NF_RS_MODEL}" "${NF_RS_BASE:?set NF_RS_BASE}"
TAG=$1; T=$2; TASKS=$3; OUT=$4; shift 4
TOP_P=${NF_RS_TOP_P:-0.95}
JOBS=${NF_RS_JOBS:-8}

run() {
  NF_EVAL_APP="nf-rs-$TAG" NF_EVAL_SERVED_NAME="${NF_RS_SERVED_NAME:-rs-model}" NF_EVAL_MODEL="$NF_RS_MODEL" \
  NF_EVAL_PARAMS_FROM="$NF_RS_BASE" \
    uv run --project nf python nf/eval/serve_modal.py --run-eval -- --tasks "$TASKS" --seeds "$@" \
      --temperature "$T" --top-p "$TOP_P" --out "$OUT" --jobs "$JOBS"
}

run "$@" > "$OUT.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "$(date '+%F %T') $TAG rc=$rc, retrying once" >&2
  OUT="$OUT-retry"
  run "$@" > "$OUT.log" 2>&1
  rc=$?
fi
echo "$(date '+%F %T') $TAG rc=$rc out=$OUT"
exit $rc
