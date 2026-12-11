#!/usr/bin/env bash
# Rows JSONL -> raw DatasetDict -> Halo offline bake -> per-turn mask -> checks. Runs inside the Halo image (CPU is
# enough; the bake imports triton, so it does not run on macOS). Driven by modal/modal_bake.py, or by hand in the image.
#
# Environment (all paths inside the container):
#   ROWS_TRAIN     space-separated train JSONL files (plan section 9 rows)
#   ROWS_TEST      space-separated test JSONL files
#   MODEL_FILES    folder with config.json, generation_config.json and the tokenizer/template files of the checkpoint
#                  that will be trained (the BF16 conversion's, i.e. upstream's, copied unchanged)
#   OUT            output folder: raw/, baked/, masked/, reports/
#   S              this scripts folder
#   MAX_LENGTH     default 32768 (must equal the training config's max_length)
#   CHECKPOINT     optional: the BF16 checkpoint folder; its tokenizer/template files must equal MODEL_FILES'
#   LOSS_CHECK     1 = also run Halo's real sft.py (LoRA, tiny random mistral3, CPU) on a subset of the masked bake
#                  and compare the labels that reach compute_loss with the dataset (the 12-09 trial's method)
#   TRAIN_CONFIG   the real training YAML the loss check derives its config from (needed with LOSS_CHECK=1)
#   HALO_TESTS     folder holding Halo's tests/ package (tiny model helpers), for LOSS_CHECK=1
#   LOSS_MODEL     optional: the tiny checkpoint the loss check trains (default: build one from MODEL_FILES)
set -euo pipefail
: "${ROWS_TRAIN:?}" "${ROWS_TEST:?}" "${MODEL_FILES:?}" "${OUT:?}" "${S:?}"
MAX_LENGTH=${MAX_LENGTH:-32768}
R=$OUT/reports
mkdir -p "$R"
export HALO_DATASET_NUM_PROC=${HALO_DATASET_NUM_PROC:-1} WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=""
cd /workspace

pip list 2>/dev/null | grep -iE "^(halo|trl|transformers|datasets|torch|peft|tokenizers) " | tee "$R/versions.txt" || true

echo "== 1. tokenizer guard"
python -I "$S/tokenizer_guard.py" --model "$MODEL_FILES" --check-upstream ${CHECKPOINT:+--same-as "$CHECKPOINT"} \
  | tee "$R/tokenizer_guard.txt"

echo "== 2. raw dataset (json builder, train/test, all-masked rows dropped)"
# shellcheck disable=SC2086
python -I "$S/build_dataset.py" --train $ROWS_TRAIN --test $ROWS_TEST --out "$OUT/raw" --report "$R/build_report.json"

echo "== 3. Halo offline bake (unpacked, unsharded)"
rm -rf "$OUT/baked"
halo run prepare-dataset -- --input "$OUT/raw" --output "$OUT/baked" --model_name_or_path "$MODEL_FILES" \
  --max_length "$MAX_LENGTH" --conversation_field messages --tools_field tools --assistant_message_template "[/INST]" \
  --num_proc "$HALO_DATASET_NUM_PROC" 2>&1 | tee "$R/bake.log"
grep -h "Filtered out" "$R/bake.log" | tee "$R/filtered_out.txt"
for split in train test; do
  grep -q "tokenization of '$split'" "$R/filtered_out.txt" || { echo "FAIL: no 'Filtered out' line for $split"; exit 1; }
done
cp "$OUT/baked/metadata.json" "$R/metadata.json"

echo "== 4. per-turn mask (rows matched by input_ids)"
python "$S/mask_turns.py" --baked "$OUT/baked" --source "$OUT/raw" --out "$OUT/masked" --report "$R/mask_report.json"

echo "== 5. dataset-level verification of the mask"
python "$S/verify_mask.py" --baked "$OUT/baked" --masked "$OUT/masked" --source "$OUT/raw" \
  --mask-report "$R/mask_report.json" --tokenizer "$MODEL_FILES" --report "$R/verify_report.json"
python "$S/dump_labels.py" --tokenizer "$MODEL_FILES" --dataset "$OUT/masked" > "$R/dump_masked.txt"

if [ "${LOSS_CHECK:-0}" = 1 ]; then
  : "${TRAIN_CONFIG:?}" "${HALO_TESTS:?}"
  echo "== 6. loss check: real sft.py + LoRA on a tiny mistral3 (CPU), labels captured at compute_loss"
  NTRAIN=$(python -c "import json;print(min(8, json.load(open('$R/mask_report.json'))['baked_rows']['train']))")
  NTEST=$(python -c "import json;print(min(4, json.load(open('$R/mask_report.json'))['baked_rows']['test']))")
  python "$S/subset_bake.py" --masked "$OUT/masked" --mask-report "$R/mask_report.json" --out "$OUT/loss_subset" \
    --train-rows "$NTRAIN" --test-rows "$NTEST" --steps "$NTRAIN" --effective-batch 1 --report "$R/loss_subset.json"
  if [ -z "${LOSS_MODEL:-}" ]; then
    LOSS_MODEL=/tmp/tiny
    PYTHONPATH=/workspace:$HALO_TESTS python "$S/build_tiny.py" "$MODEL_FILES" "$LOSS_MODEL"
  fi
  python "$S/make_cpu_config.py" "$TRAIN_CONFIG" "$R/sft_cpu.yaml" --model "$LOSS_MODEL" --dataset "$OUT/loss_subset" \
    --output_dir /tmp/sft_cpu > /dev/null
  python "$S/run_sft_dump.py" "$R/sft_cpu.yaml" "$OUT/batches.jsonl" > "$R/sft_cpu.log" 2>&1 \
    || { tail -80 "$R/sft_cpu.log"; exit 1; }
  python -I "$S/smoke_check.py" --log "$R/sft_cpu.log" --subset-report "$R/loss_subset.json" | tee "$R/tokens_seen_check.txt"
  python "$S/dump_labels.py" --tokenizer "$MODEL_FILES" --batches "$OUT/batches.jsonl" > "$R/dump_batches.txt"
  python "$S/check_batches.py" --dataset "$OUT/loss_subset" --batches "$OUT/batches.jsonl" | tee "$R/check_batches.txt"
fi
echo PIPELINE_OK
