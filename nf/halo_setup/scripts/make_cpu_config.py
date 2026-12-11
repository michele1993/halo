"""Derive the CPU loss-check config from a real training YAML, so the check runs the recipe's own keys through Halo's
parser (Halo refuses a key no config declares) and its data path (load, verify_preprocessed_dataset, collate).

    python -I make_cpu_config.py <real.yaml> <out.yaml> --model /tmp/tiny --dataset <subset dir> --output_dir <dir>

Only what a CPU run on a tiny random model needs changes: the model, the dataset, the output dir, CPU and fp32,
no saving, no logging service, no efficiency callback, one epoch, gradient accumulation 1. Everything that decides
which labels reach the loss (render settings, max_length, packing, completion masking) stays the recipe's.
"""

import argparse

import yaml

CPU_OVERRIDES = {
    "use_cpu": True,
    "bf16": False,
    "report_to": "none",
    "save_strategy": "no",
    "enable_efficiency_metrics": False,
    "dataloader_num_workers": 0,
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 1,
}
DROP = ("max_steps", "save_steps", "save_only_model")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output_dir", required=True)
    a = ap.parse_args()
    with open(a.config) as fh:
        cfg = yaml.safe_load(fh)
    for key in DROP:
        cfg.pop(key, None)
    cfg.update(CPU_OVERRIDES, model_name_or_path=a.model, dataset=a.dataset, output_dir=a.output_dir)
    with open(a.out, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main()
