"""Run Halo's own scripts/training/sft.py unchanged, recording every batch that reaches the loss.

    cd /workspace && python run_sft_dump.py <sft config.yaml> <batches.jsonl>

The only change is a wrapper around the trainer's compute_loss that writes each row's input_ids, labels and
attention_mask (train and eval batches) before calling the original. Halo code is not edited.
"""

import json
import runpy
import sys

import halo.model_loading.parallel.loader as loader
from halo.trainers.sft import DistributedSFTTrainer

# CPU-only harness: the checkpoint loader maps the model onto GPU <local rank>; send it to CPU instead.
# Only device placement changes; the data path (load, verify, collate) is Halo's own.
loader.get_local_rank = lambda: "cpu"

cfg, dump_path = sys.argv[1], sys.argv[2]
dump = open(dump_path, "w")
original = DistributedSFTTrainer.compute_loss


def compute_loss(self, model, inputs, *args, **kwargs):
    am = inputs.get("attention_mask")
    for i in range(inputs["input_ids"].shape[0]):
        dump.write(
            json.dumps(
                {
                    "training": bool(model.training),
                    "input_ids": inputs["input_ids"][i].tolist(),
                    "labels": inputs["labels"][i].tolist(),
                    "attention_mask": am[i].tolist() if am is not None else None,
                }
            )
            + "\n"
        )
    dump.flush()
    return original(self, model, inputs, *args, **kwargs)


DistributedSFTTrainer.compute_loss = compute_loss
sys.argv = ["scripts/training/sft.py", cfg]
runpy.run_path("scripts/training/sft.py", run_name="__main__")
