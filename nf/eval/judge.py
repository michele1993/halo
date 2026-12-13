#!/usr/bin/env python3
"""Score one model with the eval, in one command (standard library only).

Fetches the pinned Java + Nextflow toolchain and the pinned eval corpus (public downloads, no token), serves the
model with vLLM, runs the episodes for every seed, scores them and writes the five-score summary, then stops the
server. Outputs go to --out, outside the repository.

    # base: the BF16 conversion of Mistral's release that the tuned model was merged into, at the pinned revision
    python3 nf/eval/judge.py --model halo-nf-org/devstral-small-2-24b-instruct-2512-bf16 --out /tmp/nf-eval/base
    # tuned, compared with the base run (paired bootstrap CIs per score)
    python3 nf/eval/judge.py --model <tuned repo or dir> --out /tmp/nf-eval/tuned --compare-to /tmp/nf-eval/base
    # fresh items (fresh.py) instead of the 109 eval tasks
    python3 nf/eval/judge.py --model <...> --tasks fresh.jsonl --out /tmp/nf-eval/fresh
    # plus real runs of five pipelines (real_run.py; docker), reported beside the five scores
    python3 nf/eval/judge.py --model <...> --out /tmp/nf-eval/tuned --real-runs

Serving (--serve): `docker` runs Halo's public vLLM image with `docker run --gpus`; `local` runs a `vllm` already on
PATH (for example inside that image); `auto` takes local when `vllm` is on PATH, else docker. --base-url skips serving
and uses a server that is already running (it must be started with the flags `vllm_serve_args` gives).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fetch_corpus  # noqa: E402
import fetch_toolchain  # noqa: E402

BASE_MODEL = "mistralai/Devstral-Small-2-24B-Instruct-2512"
BASE_REVISION = "d9ff3a2e073c5593f4d4fef4513eb067e862839f"  # the release the tuned model was converted from
# the base the eval reports: BASE_MODEL at BASE_REVISION converted to BF16, the weights the tuned model was merged into
BASE_BF16_MODEL = "halo-nf-org/devstral-small-2-24b-instruct-2512-bf16"
BASE_BF16_REVISION = "4ac780376f4a5e79aeffcf6e8adc318a76b681a7"
PINNED_REVISIONS = {BASE_MODEL: BASE_REVISION, BASE_BF16_MODEL: BASE_BF16_REVISION}
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # Halo's vLLM image for base_commit's release
SERVED_NAME = "devstral"
CONTAINER_PORT = 8000
CONTAINER_HF_HOME = "/hf"
READY_TIMEOUT_S = 45 * 60  # first start downloads ~25-50 GB of weights
# The Mistral-format route: vLLM 0.32 applies Devstral's >8k query scale only with --config-format mistral, so a
# HF-format checkpoint (a merged fine-tune) is served with the base's params.json (minus its FP8 `quantization` key)
# and tekken.json beside its weights. Same flags as serve_modal.py, which every reported run used.
MAX_MODEL_LEN = 32768
MAX_NUM_SEQS = 16


def _hub_request(url: str) -> urllib.request.Request:
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):  # only while a repo is private; never needed for public repos
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return req


def _hub_files(model: str, revision: str | None) -> list[str]:
    url = "https://huggingface.co/api/models/%s" % model + ("/revision/%s" % revision if revision else "")
    try:
        with urllib.request.urlopen(_hub_request(url), timeout=60) as r:
            return [s["rfilename"] for s in json.load(r).get("siblings", [])]
    except urllib.error.HTTPError as e:
        raise SystemExit(
            "cannot list %s on the HF Hub (HTTP %d): is the repo public and the id right?" % (model, e.code)
        ) from e
    except urllib.error.URLError as e:
        raise SystemExit("cannot reach the HF Hub to list %s: %s" % (model, e.reason)) from e


def _hub_file(model: str, revision: str, name: str, dest: Path) -> Path:
    url = "https://huggingface.co/%s/resolve/%s/%s" % (model, revision, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # fetch_corpus's opener drops the token when HF redirects to its CDN
    opener = urllib.request.build_opener(fetch_corpus.DropAuthOnRedirect)
    with opener.open(_hub_request(url), timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    return dest


def base_params_dir(cache: Path) -> Path:
    """params.json and tekken.json of the base release at BASE_REVISION, downloaded once into `cache`."""
    d = cache / ("devstral-params-%s" % BASE_REVISION[:12])
    for name in ("params.json", "tekken.json"):
        if not (d / name).is_file():
            _hub_file(BASE_MODEL, BASE_REVISION, name, d / name)
    return d


def model_dir_with_params(model: Path, params_from: Path, dest: Path) -> Path:
    """A folder of symlinks to `model`'s files, with params.json taken from `params_from` minus `quantization`, and
    tekken.json from `params_from` when `model` has none. Nothing under `model` is written."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for f in os.listdir(model):
        if f != "params.json":
            (dest / f).symlink_to(model / f)
    params = json.loads((params_from / "params.json").read_text())
    params.pop("quantization", None)
    (dest / "params.json").write_text(json.dumps(params, indent=1))
    if not (dest / "tekken.json").exists():
        (dest / "tekken.json").symlink_to(params_from / "tekken.json")
    return dest


def _link_targets(folder: Path) -> list[Path]:
    """Folders that `folder`'s symlinked files resolve into (a HF cache snapshot links into ../../blobs): the
    container needs them at the same paths."""
    return sorted({Path(os.path.realpath(folder / f)).parent for f in os.listdir(folder)} - {folder})


def _has_consolidated(files: list[str]) -> bool:
    """A Mistral-format release: consolidated.safetensors, or its shards consolidated-NNNNN-of-NNNNN.safetensors."""
    return any(f.startswith("consolidated") and f.endswith(".safetensors") for f in files)


def resolve_model(model: str, revision: str | None, cache: Path) -> dict:
    """How vLLM loads `model` (a local folder or a HF Hub id) on the Mistral-format route.

    Returns {"model", "load_format", "revision", "mounts"}. A Mistral release (consolidated safetensors) loads with
    `--load-format mistral`; a HF-format checkpoint loads its safetensors with params.json without `quantization`.
    A local folder missing that params.json gets it from the base release (a symlink folder; the model is not
    written). A Hub repo must ship it: the error says so.
    """
    local = Path(model).expanduser()
    if local.is_dir():
        if revision:
            raise SystemExit("--revision applies to a Hub id, not to the local folder %s" % local)
        local = local.resolve()
        files = os.listdir(local)
        links = _link_targets(local)
        if _has_consolidated(files):
            return {"model": str(local), "load_format": "mistral", "revision": None, "mounts": [local, *links]}
        params = json.loads((local / "params.json").read_text()) if "params.json" in files else None
        if params is not None and "quantization" not in params and "tekken.json" in files:
            return {"model": str(local), "load_format": "safetensors", "revision": None, "mounts": [local, *links]}
        pdir = base_params_dir(cache)
        # one folder per model path and process: two runs never share or delete each other's folder
        key = "%s-%s-%d" % (local.name, hashlib.sha256(str(local).encode()).hexdigest()[:8], os.getpid())
        served = model_dir_with_params(local, pdir, cache / ("served-" + key))
        mounts = [local, *links, pdir, served]
        return {"model": str(served), "load_format": "safetensors", "revision": None, "mounts": mounts}
    if revision is None:
        revision = PINNED_REVISIONS.get(model)
    files = _hub_files(model, revision)
    if _has_consolidated(files):
        return {"model": model, "load_format": "mistral", "revision": revision, "mounts": []}
    if "params.json" not in files or "tekken.json" not in files:
        raise SystemExit(
            "%s has no params.json/tekken.json: vLLM's Mistral-format route needs them beside HF-format weights. Ship "
            "the base release's params.json (minus its `quantization` key) and tekken.json in the repo, or pass a "
            "local download of it as --model." % model
        )
    rev = revision or "main"
    params = json.loads(_hub_file(model, rev, "params.json", cache / "hub-params" / model / "params.json").read_text())
    if "quantization" in params:
        raise SystemExit(
            "%s ships HF-format weights with a params.json that declares FP8 `quantization`: remove that key." % model
        )
    return {"model": model, "load_format": "safetensors", "revision": revision, "mounts": []}


def vllm_serve_args(resolved: dict, *, port: int, tensor_parallel: int) -> list[str]:
    """The arguments after `vllm serve`."""
    args = [
        resolved["model"],
        "--served-model-name",
        SERVED_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--tokenizer-mode",
        "mistral",
        "--config-format",
        "mistral",
        "--load-format",
        resolved["load_format"],
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "mistral",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--tensor-parallel-size",
        str(tensor_parallel),
        "--gpu-memory-utilization",
        "0.90",
        "--seed",
        "0",
    ]
    if resolved["revision"]:
        args += ["--revision", resolved["revision"], "--tokenizer-revision", resolved["revision"]]
    return args


def docker_command(resolved: dict, *, name: str, image: str, gpus: str, host_port: int, hf_home: Path, tp: int) -> list:
    cmd = ["docker", "run", "-d", "--name", name, "--gpus", gpus, "--ipc=host"]
    cmd += ["-p", "127.0.0.1:%d:%d" % (host_port, CONTAINER_PORT), "-v", "%s:%s" % (hf_home, CONTAINER_HF_HOME)]
    cmd += ["-e", "HF_HOME=" + CONTAINER_HF_HOME, "-e", "VLLM_NO_USAGE_STATS=1"]
    if os.environ.get("HF_TOKEN"):
        cmd += ["-e", "HF_TOKEN"]  # passed by name: the value never appears in the command line
    for m in dict.fromkeys(resolved["mounts"]):
        cmd += ["-v", "%s:%s:ro" % (m, m)]
    return cmd + [
        "--entrypoint",
        "vllm",
        image,
        "serve",
        *vllm_serve_args(resolved, port=CONTAINER_PORT, tensor_parallel=tp),
    ]


def _docker_running(name: str) -> bool:
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == "true"


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_ready(base_url: str, alive, timeout_s: int = READY_TIMEOUT_S) -> None:
    """Poll /v1/models until the server answers; raise if the server process died or the timeout passed."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(base_url + "/v1/models", timeout=30) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass  # still loading weights or compiling
        if not alive():
            raise SystemExit("the vLLM server exited before it was ready: see its log in --out (vllm.log)")
        time.sleep(15)
    raise SystemExit("vLLM was not ready after %d s" % timeout_s)


def ensure_toolchain(env: dict, dest: Path) -> None:
    """Set AGENT_ENV_SH in `env` unless Nextflow and Java are already configured."""
    if env.get("AGENT_ENV_SH") or all(env.get(k) for k in ("NF_26107", "JAVA_HOME", "NXF_HOME")):
        return
    env["AGENT_ENV_SH"] = str(fetch_toolchain.fetch(dest))


def ensure_corpus(env: dict, dest: Path) -> None:
    """Set NF_SFT_CORPUS in `env` to the pinned corpus, fetching it unless it is already configured."""
    if env.get("NF_SFT_CORPUS"):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    env["NF_SFT_CORPUS"] = str(fetch_corpus.fetch(dest))


def eval_command(a, base_url: str) -> list[str]:
    cmd = [sys.executable, "-I", str(HERE / "run_eval.py"), "run", "--backend", "openai"]
    cmd += ["--base-url", base_url, "--model", SERVED_NAME, "--out", str(a.out), "--jobs", str(a.jobs)]
    cmd += ["--seeds", *map(str, a.seeds)]
    if a.tasks:
        cmd += ["--tasks", str(a.tasks.resolve())]
    return cmd


def real_run_commands(a, work: Path) -> tuple[list[str], list[str]]:
    """(fetch the inputs and images, check the run's episodes) with real_run.py."""
    base = [sys.executable, "-I", str(HERE / "real_run.py")]
    inputs = ["--inputs", str(work / "real-inputs")]
    scratch = work / "real-scratch"
    return [*base, "fetch", *inputs], [*base, "check", "--run", str(a.out), *inputs, "--scratch", str(scratch)]


def pick_serve(serve: str) -> str:
    if serve != "auto":
        return serve
    if shutil.which("vllm"):
        return "local"
    if shutil.which("docker"):
        return "docker"
    raise SystemExit("no `vllm` and no `docker` on PATH: start a server yourself and pass --base-url")


def _exit_on_signal(signum, frame) -> None:
    raise SystemExit(128 + signum)  # runs main's cleanup: the server never outlives judge.py


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", help="HF Hub id or local folder of the model to score (not needed with --base-url)")
    ap.add_argument("--revision", help="Hub revision (default: pinned for the two base repos, else main)")
    ap.add_argument("--out", type=Path, required=True, help="run folder (put it outside the repository)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tasks", type=Path, help="JSONL of tasks, e.g. fresh.py's output (default: the 109 eval tasks)")
    ap.add_argument("--compare-to", type=Path, help="a base run folder: adds tuned - base with bootstrap CIs")
    ap.add_argument("--jobs", type=int, default=8, help="episodes in flight (the server batches up to 16)")
    ap.add_argument("--serve", choices=("auto", "docker", "local"), default="auto")
    ap.add_argument("--base-url", help="an OpenAI-compatible server already serving the model as `devstral`")
    ap.add_argument("--image", default=VLLM_IMAGE)
    ap.add_argument("--gpus", default="all", help="docker --gpus value")
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--hf-home", type=Path, default=Path(os.environ.get("HF_HOME", "~/.cache/huggingface")))
    ap.add_argument(
        "--work",
        type=Path,
        default=Path(tempfile.gettempdir()) / "nf-eval-judge",
        help="toolchain, corpus and model-folder cache",
    )
    ap.add_argument(
        "--real-runs",
        action="store_true",
        help="also run five pipelines for real on nf-core test inputs (docker; real_run.py), reported apart",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the serve and eval commands; starts nothing (a local HF-format folder still gets its params folder)",
    )
    a = ap.parse_args(argv)
    if not a.base_url and not a.model:
        ap.error("--model is required unless --base-url is given")
    a.out = a.out.resolve()
    work = a.work.expanduser().resolve()
    env = dict(os.environ)
    proc = None
    container = None
    if a.base_url:
        base_url = a.base_url.rstrip("/")
        serve = None
    else:
        serve = pick_serve(a.serve)
        resolved = resolve_model(a.model, a.revision, work / "models")
        base_url = "http://127.0.0.1:%d" % a.port
        if serve == "docker":
            container = "nf-eval-vllm-%d" % os.getpid()
            hf_home = a.hf_home.expanduser().resolve()
            serve_cmd = docker_command(
                resolved,
                name=container,
                image=a.image,
                gpus=a.gpus,
                host_port=a.port,
                hf_home=hf_home,
                tp=a.tensor_parallel,
            )
        else:
            serve_cmd = ["vllm", "serve", *vllm_serve_args(resolved, port=a.port, tensor_parallel=a.tensor_parallel)]
    real_fetch, real_check = real_run_commands(a, work)
    if a.dry_run:
        if serve:
            print("serve:", " ".join(serve_cmd))
        print("eval: ", " ".join(eval_command(a, base_url)))
        if a.real_runs:
            print("real: ", " ".join(real_fetch))
            print("real: ", " ".join(real_check))
        return 0
    if (a.out / "scores.jsonl").exists() or (a.out / "trajectories.jsonl").exists():
        raise SystemExit("%s holds an earlier run (run_eval.py appends to it): pass a new --out" % a.out)
    if serve and port_in_use(a.port):
        raise SystemExit("port %d is in use (an earlier server?): stop it or pass --port" % a.port)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _exit_on_signal)
    ensure_toolchain(env, work / "toolchain")
    ensure_corpus(env, work / "corpus")
    if a.real_runs:
        if not shutil.which("docker"):
            raise SystemExit("--real-runs needs `docker` on PATH")
        (work / "real-scratch").mkdir(parents=True, exist_ok=True)
        subprocess.run(real_fetch, env=env, cwd=HERE, check=True)
    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / "vllm.log"
    try:
        if serve == "docker":
            hf_home.mkdir(parents=True, exist_ok=True)
            print("serve:", " ".join(serve_cmd), flush=True)
            subprocess.run(serve_cmd, check=True, stdout=subprocess.DEVNULL)
            wait_ready(base_url, lambda: _docker_running(container))
        elif serve == "local":
            print("serve:", " ".join(serve_cmd), flush=True)
            serve_env = {k: v for k, v in env.items() if k != "VLLM_API_KEY"}  # the eval sends no key
            proc = subprocess.Popen(serve_cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=serve_env)
            wait_ready(base_url, lambda: proc.poll() is None)
        cmd = eval_command(a, base_url)
        print("eval:", " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, env=env, cwd=HERE).returncode
        if rc == 0 and a.compare_to:
            summary = [sys.executable, "-I", str(HERE / "run_eval.py"), "summary", "--out", str(a.out)]
            rc = subprocess.run([*summary, "--base", str(a.compare_to.resolve())], env=env, cwd=HERE).returncode
    finally:
        if container:
            with open(log, "w") as fh:
                subprocess.run(["docker", "logs", container], stdout=fh, stderr=subprocess.STDOUT)
            subprocess.run(["docker", "rm", "-f", container], capture_output=True)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if rc == 0 and a.real_runs:  # after the server stopped: the real runs need no model
        print("real:", " ".join(real_check), flush=True)
        rc = subprocess.run(real_check, env=env, cwd=HERE).returncode
        base_md = a.compare_to.resolve() / "real_runs.md" if a.compare_to else None
        if base_md and base_md.is_file():
            print("\nbase (%s):\n%s" % (a.compare_to, base_md.read_text()))
    return rc


if __name__ == "__main__":
    sys.exit(main())
