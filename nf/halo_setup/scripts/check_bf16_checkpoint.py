"""Check a BF16 checkpoint written by convert_mistral4_bf16.py against the FP8 release it came from.

    python -I check_bf16_checkpoint.py --source <fp8 release dir> --output <bf16 dir> [--oracle <safetensors>]
        [--report F]

Headers only (no tensor data) unless --oracle is given, so it is cheap on the real 24B checkpoint:
- every tensor of the output is BF16 (integer tensors excepted); no float8 tensor and no `*_scale_inv` /
  `*activation_scale` sidecar is left;
- the output holds exactly the source's tensors minus the sidecars, with the same shapes;
- config.json has no quantization_config and says dtype bfloat16, and is otherwise the source's;
- the tokenizer and template files are byte-identical to the source's (the converter copies them unchanged).
With --oracle (the dry run), every output tensor must equal the oracle exactly.
Run tokenizer_guard.py on the output as well (bake_pipeline.sh and the README do).
"""

import argparse
import hashlib
import json
import os

from safetensors import safe_open

SIDE = ("_scale_inv", "activation_scale")
FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "params.json",
    "tekken.json",
)


def headers(d):
    index = os.path.join(d, "model.safetensors.index.json")
    if os.path.isfile(index):
        with open(index) as fh:
            shards = sorted(set(json.load(fh)["weight_map"].values()))
    else:  # one shard: a checkpoint under max_shard_size is written as model.safetensors with no index
        shards = ["model.safetensors"]
    out = {}
    for s in shards:
        with safe_open(os.path.join(d, s), framework="pt") as r:
            for k in r.keys():  # noqa: SIM118
                sl = r.get_slice(k)
                out[k] = (sl.get_dtype(), tuple(sl.get_shape()), s)
    return out


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--oracle")
    ap.add_argument("--report")
    a = ap.parse_args()
    src, out = headers(a.source), headers(a.output)
    want = {k: v for k, v in src.items() if not k.endswith(SIDE)}
    assert set(out) == set(want), (
        f"tensor sets differ: missing {sorted(set(want) - set(out))[:5]}, extra {sorted(set(out) - set(want))[:5]}"
    )
    for k, (dtype, shape, _) in out.items():
        assert shape == want[k][1], f"{k}: shape {shape} != source {want[k][1]}"
        assert dtype == "BF16" or dtype.startswith(("I", "U", "BOOL")), f"{k}: dtype {dtype}"
    with open(os.path.join(a.source, "config.json")) as fh:
        cs = json.load(fh)
    with open(os.path.join(a.output, "config.json")) as fh:
        co = json.load(fh)
    assert "quantization_config" not in co and co.get("dtype") == "bfloat16", "config still quantized"
    cs.pop("quantization_config", None)
    diff = sorted(k for k in set(cs) | set(co) if k not in ("dtype", "transformers_version") and cs.get(k) != co.get(k))
    assert not diff, f"config.json keys changed beyond quantization_config/dtype: {diff}"
    files = {}
    for f in FILES:
        ps, po = os.path.join(a.source, f), os.path.join(a.output, f)
        if os.path.isfile(ps):
            assert os.path.isfile(po) and sha(ps) == sha(po), f"{f} not copied unchanged"
            files[f] = "identical"
    report = {
        "tensors": len(out),
        "dropped_sidecars": len(src) - len(want),
        "fp8_source_tensors": sum(v[0] == "F8_E4M3" for v in src.values()),
        "all_bf16": True,
        "config": "quantization_config removed, dtype bfloat16",
        "files": files,
    }
    if a.oracle:
        import torch

        with safe_open(a.oracle, framework="pt") as r:
            oracle = {k: r.get_tensor(k) for k in r.keys()}  # noqa: SIM118
        assert set(oracle) == set(out), "oracle and output tensor sets differ"
        for k, (_, _, shard) in out.items():
            with safe_open(os.path.join(a.output, shard), framework="pt") as r:
                assert torch.equal(r.get_tensor(k), oracle[k]), f"{k} differs from the oracle"
        report["oracle"] = "every tensor equals fp8 x scale rounded once to bf16"
    report["verdict"] = "OK"
    text = json.dumps(report, indent=2)
    print(text)
    if a.report:
        with open(a.report, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
