#!/usr/bin/env bash
# Dry run of the BF16 conversion procedure on a tiny FP8 checkpoint in Devstral Small 2's release layout, then the
# whole bake pipeline and Halo's sft.py (LoRA, CPU) on the converted checkpoint. Runs inside the Halo image (CPU).
# Driven by modal/modal_convert.py dryrun.
#   UPSTREAM    the upstream non-weight files at the pinned revision (tokenizer, template, configs)
#   S           this scripts folder;  HALO_TESTS  folder holding Halo's tests/ package;  OUT  output folder
set -euo pipefail
: "${UPSTREAM:?}" "${S:?}" "${HALO_TESTS:?}" "${OUT:?}"
T=/tmp/conv
R=$OUT/reports
mkdir -p "$T" "$R"
export WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="" HALO_DATASET_NUM_PROC=1
cd /workspace

echo "== 1. tiny FP8 checkpoint in the release layout"
PYTHONPATH=/workspace:$HALO_TESTS python "$S/build_tiny.py" "$UPSTREAM" "$T/tiny_ref"
python "$S/make_tiny_fp8.py" "$T/tiny_ref" "$UPSTREAM" "$T/tiny_fp8" | tee "$R/tiny_fp8.json"

echo "== 2. convert_mistral4_bf16.py, exactly as for the real checkpoint"
python scripts/before_training/convert_mistral4_bf16.py --model_id "$T/tiny_fp8" --output_dir "$T/tiny_bf16" \
  2>&1 | tee "$R/convert.log"
ls -la "$T/tiny_bf16" | tee "$R/tiny_bf16_ls.txt"

echo "== 3. checks on the converted checkpoint"
python "$S/check_bf16_checkpoint.py" --source "$T/tiny_fp8" --output "$T/tiny_bf16" \
  --oracle "$T/tiny_fp8_oracle.safetensors" --report "$R/check_bf16.json"
python -I "$S/tokenizer_guard.py" --model "$T/tiny_bf16" --check-upstream --same-as "$UPSTREAM" \
  | tee "$R/tokenizer_guard.txt"
python "$S/load_check.py" "$T/tiny_bf16" "$T/tiny_fp8_oracle.safetensors" 2>&1 | tail -3 | tee "$R/load_check.txt"

echo "== 4. bake + mask + verify + Halo sft.py on the converted checkpoint (its own files as the bake's model files)"
ROWS_TRAIN=/setup/fixtures/rows_train.jsonl ROWS_TEST=/setup/fixtures/rows_test.jsonl MODEL_FILES="$T/tiny_bf16" \
CHECKPOINT="$T/tiny_bf16" OUT="$OUT/bake" LOSS_CHECK=1 LOSS_MODEL="$T/tiny_bf16" \
TRAIN_CONFIG=/setup/configs/devstral-step1-mock-lora.yaml bash "$S/bake_pipeline.sh"
echo CONVERT_DRYRUN_OK
