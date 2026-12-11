"""The converted checkpoint, in the release's tensor names, loads in transformers as Mistral3ForConditionalGeneration
with no missing or unexpected key, and every loaded parameter equals the oracle (dry run only).

    cd /workspace && python load_check.py <bf16 checkpoint> <oracle safetensors>
"""

import json
import os
import sys

import torch
from safetensors import safe_open
from transformers import Mistral3ForConditionalGeneration

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tiny_fp8 import release_name  # noqa: E402


def main() -> None:
    ckpt, oracle_path = sys.argv[1:3]
    model, info = Mistral3ForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16,
                                                                   output_loading_info=True)
    bad = {k: v for k, v in info.items() if v}
    assert not bad, f"loading info not clean: {bad}"
    with safe_open(oracle_path, framework="pt") as r:
        oracle = {k: r.get_tensor(k) for k in r.keys()}  # noqa: SIM118
    state = model.state_dict()
    checked = set()
    for name, value in state.items():
        key = release_name(name)
        tied = value.data_ptr() == model.get_input_embeddings().weight.data_ptr()
        if key not in oracle and name == "lm_head.weight" and tied:
            key = "language_model.model.embed_tokens.weight"  # the tiny model ties its head (Devstral does not)
        assert torch.equal(value, oracle[key]), f"{name} differs from the oracle"
        checked.add(key)
    assert checked == set(oracle), f"oracle tensors never loaded: {sorted(set(oracle) - checked)[:5]}"
    print(json.dumps({"loaded": type(model).__name__, "parameters_checked": len(state), "loading_info": "clean",
                      "verdict": "OK"}))


if __name__ == "__main__":
    main()
