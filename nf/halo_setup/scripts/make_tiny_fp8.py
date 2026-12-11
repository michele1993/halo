"""A tiny FP8 checkpoint in Devstral Small 2's release layout, for a dry run of convert_mistral4_bf16.py.

    cd /workspace && python make_tiny_fp8.py <tiny bf16 checkpoint> <upstream files dir> <out dir>

Starts from Halo's tiny random mistral3 (build_tiny.py) and rewrites it the way the release stores its weights
(read from the Hub at d9ff3a2e: model.safetensors.index.json and a shard header):
- tensor names in the release's spelling: language_model.model.layers.N..., language_model.lm_head, vision_tower...,
  multi_modal_projector...;
- every language-model attention/MLP projection as float8_e4m3fn with a BF16 scalar `weight_scale_inv` and a BF16
  scalar `activation_scale` beside it; everything else BF16;
- config.json with the release's quantization_config (fp8, static activations, weight_block_size null);
- the upstream non-weight files (tokenizer, template, generation config, params, tekken) copied unchanged.
It also writes <out>/oracle.safetensors: what each tensor must dequantize to (fp8 x scale, rounded once to bf16).
"""

import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PROJ = re.compile(r"^language_model\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)\.weight$")
RELEASE_QUANT = {"activation_scheme": "static", "dequantize": False,
                 "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"],
                 "quant_method": "fp8", "weight_block_size": None}
NON_WEIGHT = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
              "processor_config.json", "params.json", "tekken.json")


def release_name(name: str) -> str:
    """The release's spelling of a tensor name; names already in that spelling pass unchanged."""
    if name.startswith(("language_model.", "vision_tower.", "multi_modal_projector.")):
        return name
    for new, old in (("model.language_model.", "language_model.model."), ("lm_head.", "language_model.lm_head."),
                     ("model.vision_tower.", "vision_tower."), ("model.multi_modal_projector.", "multi_modal_projector.")):
        if name.startswith(new):
            return old + name[len(new):]
    raise ValueError(f"unexpected tensor {name}")


def main() -> None:
    src, upstream, out = sys.argv[1:4]
    tensors = {}
    for f in sorted(os.listdir(src)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(src, f), framework="pt") as r:
                for k in r.keys():  # noqa: SIM118
                    tensors[release_name(k)] = r.get_tensor(k)
    stored, oracle = {}, {}
    for name, t in sorted(tensors.items()):
        if PROJ.match(name):
            w = t.float()
            scale = (w.abs().max() / 448.0).to(torch.bfloat16)
            q = (w / scale.float()).clamp(-448, 448).to(torch.float8_e4m3fn)
            stored[name] = q
            stored[name + "_scale_inv"] = scale.reshape(())
            stored[name.removesuffix(".weight") + ".activation_scale"] = torch.tensor(1.0, dtype=torch.bfloat16)
            oracle[name] = (q.float() * scale.float()).to(torch.bfloat16)
        else:
            stored[name] = t.to(torch.bfloat16) if t.is_floating_point() else t
            oracle[name] = stored[name]
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    names = sorted(stored)
    half = len(names) // 2
    weight_map, total = {}, 0
    for i, part in enumerate((names[:half], names[half:]), start=1):
        fname = f"model-0000{i}-of-00002.safetensors"
        save_file({k: stored[k].contiguous() for k in part}, os.path.join(out, fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in part})
        total += sum(stored[k].numel() * stored[k].element_size() for k in part)
    with open(os.path.join(out, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, fh, indent=2)
    with open(os.path.join(src, "config.json")) as fh:
        config = json.load(fh)
    config["quantization_config"] = RELEASE_QUANT
    config["dtype"] = "bfloat16"
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    for f in NON_WEIGHT:
        if os.path.isfile(os.path.join(upstream, f)):
            shutil.copy2(os.path.join(upstream, f), os.path.join(out, f))
    save_file({k: v.contiguous() for k, v in oracle.items()}, os.path.join(os.path.dirname(out.rstrip("/")),
                                                                         "tiny_fp8_oracle.safetensors"))
    n_fp8 = sum(1 for k in stored if stored[k].dtype == torch.float8_e4m3fn)
    print(json.dumps({"out": out, "tensors": len(stored), "fp8_weights": n_fp8, "sidecars": len(stored) - len(oracle)}))


if __name__ == "__main__":
    main()
