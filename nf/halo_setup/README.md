# halo_setup: BF16 base, dataset push, bake and per-turn masking, adapter merge

Everything between the trajectory rows and a Halo LoRA run of Devstral Small 2 24B, and from the trained adapter to a
servable model. The rows themselves are built outside this repo; the training recipes are in `nf/configs/`.

Run every command from the repo root with the `nf` uv project (Modal workspace `michele-garibbo-78352`). The Modal
drivers copy this checkout's `halo/` and `scripts/` over the image's `/workspace`, as the team launcher does, so they
run the same Halo code as training. Logs and reports go to `results/` (not committed).

## Layout

| Path | What |
|---|---|
| `pins.json` | Upstream model and revision, Hub blob hashes of its tokenizer/template files, the corrected Split regex, Halo image, Volume paths, HF repo names and pushed revisions |
| `modal/modal_convert.py` | `dryrun` (tiny FP8 fake in the release layout) and `real --approved` (the 24B FP8 → BF16 conversion into the Volume) |
| `modal/push_to_hf.py` | Push rows, or the BF16 checkpoint, to `halo-nf-org`; dry run unless `--push` |
| `modal/modal_bake.py` | `e2e` (fixture rows, ephemeral) and `volume` (a bake into the Volume) |
| `modal/modal_merge.py` | Merge a LoRA adapter into the BF16 base for serving |
| `scripts/validate_rows.py` | The row format rules (stdlib) |
| `scripts/build_dataset.py` | Rows → validated → all-masked rows dropped → `json` builder → train/test `save_to_disk` → round-trip check |
| `scripts/bake_pipeline.sh` | In the Halo image: guard → build → `halo run prepare-dataset` → `Filtered out` check → mask → verify → (optional) loss check |
| `scripts/mask_turns.py` | Sets `labels = -100` on the turns a row lists in `masked_assistant_turns` (rows matched by `input_ids`) |
| `scripts/verify_mask.py` | Independent dataset-level check of the mask against the bake |
| `scripts/subset_bake.py` | Row subset of a masked bake, for the loss check and the smoke run |
| `scripts/make_cpu_config.py`, `build_tiny.py`, `run_sft_dump.py`, `check_batches.py`, `dump_labels.py` | Loss check: Halo's real `sft.py` + LoRA on a tiny mistral3 (CPU), labels captured at `compute_loss` |
| `scripts/smoke_check.py` | Compares the last logged `num_unmasked_output_tokens_seen` with the expectation |
| `scripts/tokenizer_guard.py` | Split regex = the corrected pattern; files equal upstream; files equal between two folders |
| `scripts/make_tiny_fp8.py`, `check_bf16_checkpoint.py`, `load_check.py`, `convert_dryrun.sh` | Conversion dry run and the post-conversion checks |
| `fixtures/rows_*.jsonl` | Rows with real tool results (two with a masked turn) for the end-to-end test |

## BF16 base (CPU, once; 25 GB download, 48 GB written to the Volume)

```bash
uv run --project nf python nf/halo_setup/modal/modal_convert.py dryrun
uv run --project nf python nf/halo_setup/modal/modal_convert.py real --approved
```
`real` downloads `mistralai/Devstral-Small-2-24B-Instruct-2512@d9ff3a2e…` into `/mnt/halo/hf-src/…`, runs the
tokenizer guard, runs Halo's `scripts/before_training/convert_mistral4_bf16.py` unchanged into
`/mnt/halo/models/devstral-small-2-24b-instruct-2512-bf16`, checks the result (all BF16, same tensors and shapes,
`quantization_config` gone, tokenizer/template files byte-identical) and runs the guard again. transformers'
"incorrect regex pattern" warning in later logs is a known false positive. To publish the result:
`uv run --project nf python nf/halo_setup/modal/push_to_hf.py model --push`.

## Dataset push

```bash
python3 nf/halo_setup/modal/push_to_hf.py dataset --name full --train <train.jsonl> --test <test.jsonl>   # dry run
op run --env-file=~/.config/claude/secrets.env -- uv run --project nf python nf/halo_setup/modal/push_to_hf.py \
    dataset --name full --train <train.jsonl> --test <test.jsonl> --push
```
It validates every row, uploads `train.jsonl` and `test.jsonl` byte for byte plus `manifest.json` and a dataset card
in one commit, and records the commit in `pins.json` (`hf_revisions`).

## Training data: Hub rows or a masked bake

- **No row has a masked turn** (phase 1 of the full run): the config's `dataset:` is the Hub id
  (`halo-nf-org/nf-sft-full`) and Halo tokenizes the rows at load. Halo reads the repo's `main`, so a dataset repo
  gets no further revision once a config points at it.
- **Rows with masked turns** (error → fix rows): Halo has no per-turn mask, so bake and mask first, then point
  `dataset:` at the `masked/` folder:
  ```bash
  uv run --project nf python nf/halo_setup/modal/modal_bake.py volume --name <name> \
      --hf-repo halo-nf-org/<name> --hf-revision <full sha>
  ```
  It writes `raw/`, `baked/`, `masked/` and `reports/` to `/mnt/halo/datasets/<name>/rev-<sha12>/`. Read
  `reports/filtered_out.txt` (rows over 32,768 tokens are dropped, not truncated) and `reports/verify_report.json`.

## Merge for serving

```bash
uv run --project nf modal run nf/halo_setup/modal/modal_merge.py --adapter /mnt/halo/checkpoints/<EXP>/<run>/checkpoint-N
```
Runs Halo's `scripts/after_training/merge_peft_adapters.py --streaming` unchanged and checks the result against the
BF16 base (same tensor names and shapes, all BF16).

## Tests

```bash
uv run --project nf python nf/halo_setup/modal/modal_bake.py e2e         # ~10 min CPU
uv run --project nf python nf/halo_setup/modal/modal_convert.py dryrun   # ~10 min CPU
```
