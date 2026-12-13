"""Serve Devstral with vLLM on Modal (OpenAI-compatible API), and optionally run the eval against it.

NOTHING HERE RUNS A GPU UNTIL YOU CALL IT. A GPU run needs the user's OK (plan section 0, steps 14/17-19).

Image: the team's Halo vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-<halo version>` (vLLM 0.32.0).
Volume: `halo-runs` at /mnt/halo (HF cache shared with training jobs, checkpoints). Secret: `huggingface-secret`.

vLLM flags (plan sections 13 and 14):
  --tokenizer-mode mistral           set explicitly (`auto` falls back to hf for an HF-format checkpoint)
  --config-format mistral            vLLM applies Devstral's long-context query scaling only with it (beyond 8k)
  --load-format mistral              the hub checkpoint's consolidated weights (base); `auto` for a merged HF dir
  --enable-auto-tool-choice --tool-call-parser mistral
  --max-model-len 32768              = training max_length (Mistral's card serves 262144; we never need more)
  --seed 0

Models (NF_EVAL_MODEL). The reported base-vs-tuned comparison is BF16 vs BF16, both on the Mistral-format route
(plan section 13; checked 12-10 on 1xH100: BF16 matches the FP8 release within 0.03 nats/token past 8k, the scale on):
  base-bf16  NF_EVAL_MODEL=/mnt/halo/models/devstral-small-2-24b-instruct-2512-bf16
             NF_EVAL_PARAMS_FROM=/mnt/halo/models/devstral-small-2-24b-instruct-2512-bf16
  tuned      NF_EVAL_MODEL=<merged checkpoint on the Volume> (LoRA merged into the BF16 conversion with Halo's
             merge_peft_adapters.py), NF_EVAL_PARAMS_FROM=<the BF16 conversion, as above>
  base-fp8   the default: mistralai/Devstral-Small-2-24B-Instruct-2512 (the FP8 Hub release; the reported base is base-bf16,
             on the Hub as halo-nf-org/devstral-small-2-24b-instruct-2512-bf16)
  Never `--config-format hf` for these: vLLM 0.32 then applies no >8k query scale (Halo's
  agent-docs/infrastructure/rollout-servers.md, "Dense mistral3 towers"), and with --tokenizer-mode mistral it
  does not even start (multimodal placeholder error, seen 12-10).
  NF_EVAL_LORA=<adapter dir on the Volume> instead serves base + adapter with vLLM's --enable-lora. UNVERIFIED:
         a Halo/PEFT adapter names HF modules (language_model.layers.N.self_attn.q_proj) while the mistral load
         format names them layers.N.attention.wq, so this path likely needs `--config-format hf --load-format auto`
         on the BF16 HF checkpoint, which loses the >8k query scaling. Prefer the merged checkpoint.

Run (from the repo root, with the team's Modal credentials; the nf venv has `modal`):

  # serve only (ephemeral; stops on Ctrl-C):
  NF_EVAL_SERVED_NAME=devstral-base uv run --project nf modal serve nf/eval/serve_modal.py

  # serve, wait until ready, run the eval locally against it, then stop the GPU (one command):
  uv run --project nf python nf/eval/serve_modal.py --run-eval -- --seeds 0 1 2 --out nf/eval/out/RUN --jobs 8

The eval itself (tools, Nextflow, scoring) runs locally with `python3 -I nf/eval/run_eval.py run --backend openai`.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

HALO_VERSION = os.environ.get("NF_HALO_VERSION", "1.3.0")
IMAGE = os.environ.get("NF_EVAL_VLLM_IMAGE", f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}")
MODEL = os.environ.get("NF_EVAL_MODEL", "mistralai/Devstral-Small-2-24B-Instruct-2512")
SERVED_NAME = os.environ.get("NF_EVAL_SERVED_NAME", "devstral-base")
LORA = os.environ.get("NF_EVAL_LORA", "")  # adapter dir on the Volume (unverified path, see above)
FORMAT = os.environ.get("NF_EVAL_FORMAT", "mistral")  # mistral | hf
# BF16 route (checked 12-10 on 1xH100, plan section 13): a model dir on the Volume with HF-format weights (the BF16
# conversion, or a merged tuned checkpoint) is served through the Mistral-format config, the only route on which vLLM
# 0.32 applies Devstral's >8k query scale. NF_EVAL_PARAMS_FROM names the dir whose params.json (minus its FP8
# `quantization` key) and tekken.json are used; the container serves a /tmp folder of symlinks to NF_EVAL_MODEL's
# files plus that params.json, so the Volume is never written. It changes how the model loads, not what it computes.
PARAMS_FROM = os.environ.get("NF_EVAL_PARAMS_FROM", "")
LOAD_FORMAT = os.environ.get(
    "NF_EVAL_LOAD_FORMAT", "safetensors" if PARAMS_FROM else "mistral" if FORMAT == "mistral" else "auto"
)
GPU = os.environ.get("NF_EVAL_GPU", "H100")
N_GPU = int(os.environ.get("NF_EVAL_N_GPU", "1"))
MAX_MODEL_LEN = int(os.environ.get("NF_EVAL_MAX_MODEL_LEN", "32768"))
MAX_NUM_SEQS = int(os.environ.get("NF_EVAL_MAX_NUM_SEQS", "16"))
KEY_SECRET = os.environ.get("NF_EVAL_KEY_SECRET", "")  # optional Modal secret holding VLLM_API_KEY
VOLUME = os.environ.get("NF_MODAL_VOLUME", "halo-runs")
MNT = "/mnt/halo"
PORT = 8000
TIMEOUT_H = float(os.environ.get("NF_EVAL_TIMEOUT_H", "4"))  # >4 h needs the user's OK (plan section 15)

image = (
    # The vLLM image has python3 (3.12, system dist-packages) but no bare `python`, which Modal needs to detect
    # the image's Python (ConflictError otherwise, seen 12-10); the link changes nothing vLLM runs.
    # Modal then did not provide its client's dependencies (container startup: "No module named 'grpclib'", 12-10),
    # so the client (same version as the local one) goes into its own folder, put LAST on sys.path by a .pth file:
    # on any shared package (protobuf, ...) vLLM's own version wins, and the image's PYTHONPATH is left alone.
    modal.Image.from_registry(
        IMAGE,
        setup_dockerfile_commands=[
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
            f'RUN python3 -m pip install --no-cache-dir --target /opt/modal_client "modal=={modal.__version__}" '
            "&& echo /opt/modal_client > \"$(python3 -c 'import site; print(site.getsitepackages()[0])')/zz_modal_client.pth\"",
        ],
    )
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{MNT}/hf",
            "HF_HUB_ENABLE_HF_TRANSFER": "0",
            "VLLM_NO_USAGE_STATS": "1",
            # Modal re-imports this file in the container: the settings travel in the image env so both sides agree
            "NF_EVAL_MODEL": MODEL,
            "NF_EVAL_SERVED_NAME": SERVED_NAME,
            "NF_EVAL_LORA": LORA,
            "NF_EVAL_FORMAT": FORMAT,
            "NF_EVAL_LOAD_FORMAT": LOAD_FORMAT,
            "NF_EVAL_GPU": GPU,
            "NF_EVAL_N_GPU": str(N_GPU),
            "NF_EVAL_MAX_MODEL_LEN": str(MAX_MODEL_LEN),
            "NF_EVAL_MAX_NUM_SEQS": str(MAX_NUM_SEQS),
            "NF_EVAL_KEY_SECRET": KEY_SECRET,
            "NF_EVAL_TIMEOUT_H": str(TIMEOUT_H),
            "NF_EVAL_PARAMS_FROM": PARAMS_FROM,
            "NF_EVAL_APP": os.environ.get("NF_EVAL_APP", "nf-eval-vllm"),
        }
    )
)
volume = modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)
secrets = [modal.Secret.from_name("huggingface-secret")]
if KEY_SECRET:
    secrets.append(modal.Secret.from_name(KEY_SECRET))

# NF_EVAL_APP: a second name lets two servers run at once (the web URL is derived from the app name)
app = modal.App(
    os.environ.get("NF_EVAL_APP", "nf-eval-vllm"),
    tags={"who": os.environ.get("NF_WHO", "michele"), "exp": "eval-step13"},
)


def model_dir_with_params(model: str, params_from: str, dest: str = "/tmp/nf_eval_model") -> str:
    """A folder of symlinks to `model`'s files, with params.json taken from `params_from` minus `quantization`, and
    tekken.json from `params_from` when `model` has none (a Halo export ships config.json alone)."""
    import json

    os.makedirs(dest, exist_ok=True)
    for f in os.listdir(model):
        if f != "params.json" and not os.path.lexists(os.path.join(dest, f)):
            os.symlink(os.path.join(model, f), os.path.join(dest, f))
    params = json.load(open(os.path.join(params_from, "params.json")))
    params.pop("quantization", None)
    with open(os.path.join(dest, "params.json"), "w") as fh:
        json.dump(params, fh, indent=1)
    if not os.path.lexists(os.path.join(dest, "tekken.json")):
        os.symlink(os.path.join(params_from, "tekken.json"), os.path.join(dest, "tekken.json"))
    return dest


def vllm_command() -> list[str]:
    model = model_dir_with_params(MODEL, PARAMS_FROM) if PARAMS_FROM else MODEL
    if PARAMS_FROM and FORMAT != "mistral":
        raise ValueError("NF_EVAL_PARAMS_FROM is the Mistral-format route: leave NF_EVAL_FORMAT at mistral")
    cmd = [
        "vllm",
        "serve",
        model,
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        FORMAT,
        "--load-format",
        LOAD_FORMAT,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--tensor-parallel-size",
        str(N_GPU),
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        "0",
    ]
    if LORA:
        cmd += ["--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{SERVED_NAME}-lora={LORA}"]
    if os.environ.get("VLLM_API_KEY"):
        cmd += ["--api-key", os.environ["VLLM_API_KEY"]]  # from the Modal secret; never printed
    return cmd


@app.function(
    image=image,
    gpu=GPU if N_GPU == 1 else f"{GPU}:{N_GPU}",
    volumes={MNT: volume},
    secrets=secrets,
    timeout=int(TIMEOUT_H * 3600),
    scaledown_window=300,
    max_containers=1,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=45 * 60)
def serve():
    cmd = vllm_command()
    print(
        "vllm:", " ".join(c for c in cmd if not c.startswith("sk-") and c != os.environ.get("VLLM_API_KEY")), flush=True
    )
    subprocess.Popen(cmd)


def wait_ready(url: str, timeout_s: int = 45 * 60) -> None:
    headers = {"Authorization": "Bearer " + os.environ["VLLM_API_KEY"]} if os.environ.get("VLLM_API_KEY") else {}
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            req = urllib.request.Request(url + "/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001 - still starting (weights download, compile)
            pass
        time.sleep(20)
    raise TimeoutError("vLLM did not become ready in %ds" % timeout_s)


def main(argv: list[str]) -> int:
    """`--run-eval -- <run_eval.py run args>`: start the app, wait for vLLM, run the eval locally, stop.
    `--run-eval --runner SCRIPT -- <args>` runs `SCRIPT --base-url URL --model NAME <args>` instead."""
    if "--run-eval" not in argv:
        print(__doc__)
        return 2
    head = argv[: argv.index("--")] if "--" in argv else argv
    rest = argv[argv.index("--") + 1 :] if "--" in argv else []
    runner = head[head.index("--runner") + 1] if "--runner" in head[:-1] else None
    here = Path(__file__).resolve().parent
    with modal.enable_output(), app.run():
        url = serve.get_web_url().rstrip("/")
        print("serving", SERVED_NAME, "at", url, flush=True)
        wait_ready(url)
        if runner:
            cmd = ["python3", "-I", runner, "--base-url", url, "--model", SERVED_NAME, *rest]
        else:
            cmd = [
                "python3",
                "-I",
                str(here / "run_eval.py"),
                "run",
                "--backend",
                "openai",
                "--base-url",
                url,
                "--model",
                SERVED_NAME,
                *rest,
            ]
        print("eval:", " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
