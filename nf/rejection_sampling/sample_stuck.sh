#!/bin/bash
# Resample stuck points (EXP-009) with a merged checkpoint: one Modal app (1xH100, vLLM) per call; prefix replay,
# continuations, tools and scoring run on this machine. No automatic retry.
#
#   NF_RS_MODEL=<merged BF16 folder on the Volume> NF_RS_BASE=<BF16 base folder on the Volume> \
#     bash nf/rejection_sampling/sample_stuck.sh <app suffix> <temperature> <stuck_points.jsonl> <out dir> \
#       <gold_refs dir> <jobs> <k> [k ...] [-- extra continue_episodes.py args]
#
# EXP-009 (12-12): checkpoint-66 (NF_RS_MODEL as in sample_pool.sh), temperature 0.7 for k 0-2 and 1.0 for k 3-4,
# top_p 0.95. Run from the repo root with the eval's Nextflow environment (AGENT_ENV_SH) and NF_SFT_CORPUS set.
set -u
if [ $# -lt 7 ]; then
  sed -n '2,10p' "$0"
  exit 2
fi
: "${NF_RS_MODEL:?set NF_RS_MODEL}" "${NF_RS_BASE:?set NF_RS_BASE}"
TAG=$1; T=$2; POINTS=$3; OUT=$4; REFS=$5; JOBS=$6; shift 6
KS=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do KS+=("$1"); shift; done
[ $# -gt 0 ] && shift
NF_EVAL_APP="nf-stuck-$TAG" NF_EVAL_SERVED_NAME="${NF_RS_SERVED_NAME:-exp005-ckpt66}" NF_EVAL_MODEL="$NF_RS_MODEL" \
NF_EVAL_PARAMS_FROM="$NF_RS_BASE" \
  uv run --project nf python nf/eval/serve_modal.py --run-eval --runner nf/rejection_sampling/continue_episodes.py -- \
    --points "$POINTS" --ks "${KS[@]}" --temperature "$T" --top-p "${NF_RS_TOP_P:-0.95}" --out "$OUT" \
    --gold-refs "$REFS" --jobs "$JOBS" "$@"
