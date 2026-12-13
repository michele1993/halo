"""Tests for judge.py (the one-command eval) and fresh.py (fresh eval items). No network, GPU or Nextflow.

python3 -I -m unittest discover -s nf/eval/tests
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import fresh as F  # noqa: E402
import judge as J  # noqa: E402
import tasks as T  # noqa: E402

TOKEN = "hf_not_a_real_token_0123456789"


def _serve_modal_command() -> list:
    """serve_modal.vllm_command's base list: string literals as they are, any computed element as None."""
    tree = ast.parse((EVAL / "serve_modal.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "vllm_command")
    lst = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign) and n.targets[0].id == "cmd")
    return [e.value if isinstance(e, ast.Constant) else None for e in lst.elts]


def _serve_modal_default(name: str) -> str:
    m = re.search(
        r'^%s = int\(os\.environ\.get\("\w+", "(\d+)"\)\)' % name, (EVAL / "serve_modal.py").read_text(), re.M
    )
    return m.group(1)


class TestJudgeServing(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.cache = self.tmp / "cache"
        # the base release's params.json and tekken.json, as base_params_dir would download them
        self.pdir = pdir = self.cache / ("devstral-params-%s" % J.BASE_REVISION[:12])
        pdir.mkdir(parents=True)
        (pdir / "params.json").write_text(json.dumps({"dim": 5120, "quantization": {"qformat_weight": "fp8_e4m3"}}))
        (pdir / "tekken.json").write_text("{}")

    def _model(self, files: dict) -> Path:
        d = self.tmp / "model"
        d.mkdir()
        for name, text in files.items():
            (d / name).write_text(text)
        return d

    def test_flags_match_serve_modal(self):
        """judge.py serves with exactly the flags of serve_modal.py, which every reported number used."""
        resolved = {"model": "M", "load_format": "mistral", "revision": None, "mounts": []}
        ours = ["vllm", "serve", *J.vllm_serve_args(resolved, port=8000, tensor_parallel=1)]
        theirs = _serve_modal_command()
        self.assertEqual(len(ours), len(theirs))
        for i, (a, b) in enumerate(zip(ours, theirs)):
            if b is not None:
                self.assertEqual(a, b, "argument %d" % i)
        flag_value = dict(zip(ours, ours[1:]))
        self.assertEqual(flag_value["--config-format"], "mistral")
        self.assertEqual(flag_value["--max-model-len"], _serve_modal_default("MAX_MODEL_LEN"))
        self.assertEqual(flag_value["--max-num-seqs"], _serve_modal_default("MAX_NUM_SEQS"))

    def test_hf_format_folder_gets_base_params_without_quantization(self):
        model = self._model({"config.json": "{}", "model-00001-of-00002.safetensors": ""})
        r = J.resolve_model(str(model), None, self.cache)
        self.assertEqual(r["load_format"], "safetensors")
        served = Path(r["model"])
        self.assertNotEqual(served, model)
        self.assertEqual(json.loads((served / "params.json").read_text()), {"dim": 5120})
        self.assertTrue((served / "tekken.json").is_file())
        self.assertEqual((served / "config.json").resolve(), (model / "config.json").resolve())
        self.assertEqual(sorted(os.listdir(model)), ["config.json", "model-00001-of-00002.safetensors"])
        self.assertEqual(set(r["mounts"]), {model.resolve(), served, self.pdir})

    def test_hf_cache_snapshot_mounts_its_blobs(self):
        """A HF cache snapshot's files are relative links into ../../blobs: the container needs that folder too."""
        blobs, snap = self.tmp / "hub" / "blobs", self.tmp / "hub" / "snapshots" / "abc"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)
        for name, text in {"params.json": json.dumps({"dim": 1}), "tekken.json": "{}", "model.safetensors": ""}.items():
            (blobs / ("h-" + name)).write_text(text)
            (snap / name).symlink_to(Path("../..") / "blobs" / ("h-" + name))
        r = J.resolve_model(str(snap), None, self.cache)
        self.assertEqual(r["model"], str(snap.resolve()))
        self.assertIn(blobs.resolve(), r["mounts"])

    def test_two_folders_with_one_name_get_two_served_folders(self):
        a, b = self.tmp / "a" / "model", self.tmp / "b" / "model"
        for d in (a, b):
            d.mkdir(parents=True)
            (d / "config.json").write_text("{}")
        self.assertNotEqual(
            J.resolve_model(str(a), None, self.cache)["model"], J.resolve_model(str(b), None, self.cache)["model"]
        )

    def test_folder_with_quantized_params_is_rewritten_not_modified(self):
        model = self._model({"params.json": json.dumps({"dim": 1, "quantization": {}}), "tekken.json": "{}"})
        r = J.resolve_model(str(model), None, self.cache)
        self.assertNotIn("quantization", json.loads((Path(r["model"]) / "params.json").read_text()))
        self.assertIn("quantization", json.loads((model / "params.json").read_text()))

    def test_ready_folder_is_served_as_is(self):
        model = self._model({"params.json": json.dumps({"dim": 1}), "tekken.json": "{}"})
        r = J.resolve_model(str(model), None, self.cache)
        self.assertEqual((r["model"], r["load_format"]), (str(model.resolve()), "safetensors"))

    def test_mistral_release_shards_load_as_mistral(self):
        model = self._model({"consolidated-00001-of-00002.safetensors": "", "params.json": "{}"})
        self.assertEqual(J.resolve_model(str(model), None, self.cache)["load_format"], "mistral")

    def test_base_hub_id_pins_the_revision(self):
        with mock.patch.object(J, "_hub_files", return_value=["consolidated-00001-of-00002.safetensors"]) as hub:
            r = J.resolve_model(J.BASE_MODEL, None, self.cache)
        hub.assert_called_once_with(J.BASE_MODEL, J.BASE_REVISION)
        args = J.vllm_serve_args(r, port=8000, tensor_parallel=1)
        self.assertEqual(args[args.index("--revision") + 1], J.BASE_REVISION)

    def test_bf16_base_hub_id_pins_its_revision(self):
        files = ["model.safetensors", "params.json", "tekken.json"]
        params = self.tmp / "hub-params.json"
        params.write_text(json.dumps({"dim": 5120}))
        with (
            mock.patch.object(J, "_hub_files", return_value=files) as hub,
            mock.patch.object(J, "_hub_file", return_value=params) as get,
        ):
            r = J.resolve_model(J.BASE_BF16_MODEL, None, self.cache)
        hub.assert_called_once_with(J.BASE_BF16_MODEL, J.BASE_BF16_REVISION)
        self.assertEqual(get.call_args.args[1], J.BASE_BF16_REVISION)
        self.assertEqual((r["load_format"], r["revision"]), ("safetensors", J.BASE_BF16_REVISION))

    def test_hub_repo_without_params_is_refused(self):
        with (
            mock.patch.object(J, "_hub_files", return_value=["config.json", "model.safetensors"]),
            self.assertRaisesRegex(SystemExit, "params.json"),
        ):
            J.resolve_model("someone/tuned", None, self.cache)

    def test_docker_command_never_carries_the_token(self):
        model = self._model({"params.json": json.dumps({"dim": 1}), "tekken.json": "{}"})
        r = J.resolve_model(str(model), None, self.cache)
        with mock.patch.dict(os.environ, {"HF_TOKEN": TOKEN}):
            cmd = J.docker_command(r, name="x", image=J.VLLM_IMAGE, gpus="all", host_port=8000, hf_home=self.tmp, tp=1)
        self.assertNotIn(TOKEN, " ".join(cmd))
        self.assertIn("HF_TOKEN", cmd)
        self.assertIn("%s:%s:ro" % (model.resolve(), model.resolve()), cmd)

    def _main_refuses(self, argv: list[str], message: str) -> None:
        with (
            mock.patch.object(J.subprocess, "run") as run,
            mock.patch.object(J.subprocess, "Popen") as popen,
            mock.patch.object(J, "ensure_toolchain") as tool,
            self.assertRaisesRegex(SystemExit, message),
        ):
            J.main(argv)
        run.assert_not_called()
        popen.assert_not_called()
        tool.assert_not_called()

    def test_refuses_an_out_folder_with_an_earlier_run(self):
        out = self.tmp / "out"
        out.mkdir()
        (out / "scores.jsonl").write_text("{}\n")
        self._main_refuses(["--base-url", "http://127.0.0.1:9", "--out", str(out)], "earlier run")

    def test_refuses_a_port_already_in_use(self):
        model = self._model({"params.json": json.dumps({"dim": 1}), "tekken.json": "{}"})
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen()
            port = srv.getsockname()[1]
            argv = ["--model", str(model), "--out", str(self.tmp / "o"), "--serve", "docker", "--port", str(port)]
            self._main_refuses(argv, "port %d is in use" % port)

    def test_container_is_removed_when_the_server_never_gets_ready(self):
        model = self._model({"params.json": json.dumps({"dim": 1}), "tekken.json": "{}"})
        argv = ["--model", str(model), "--out", str(self.tmp / "o"), "--serve", "docker", "--port", "1"]
        with (
            mock.patch.object(J.subprocess, "run") as run,
            mock.patch.object(J, "ensure_toolchain"),
            mock.patch.object(J, "ensure_corpus"),
            mock.patch.object(J, "port_in_use", return_value=False),
            mock.patch.object(J, "wait_ready", side_effect=SystemExit("not ready")),
            mock.patch("builtins.print"),
            self.assertRaises(SystemExit),
        ):
            J.main(argv)
        calls = [c.args[0][:3] for c in run.call_args_list]
        self.assertEqual(calls[0][:2], ["docker", "run"])
        self.assertIn(["docker", "rm", "-f"], calls)

    def test_dry_run_runs_nothing(self):
        model = self._model({"params.json": json.dumps({"dim": 1}), "tekken.json": "{}"})
        with (
            mock.patch.object(J.subprocess, "run") as run,
            mock.patch.object(J.subprocess, "Popen") as popen,
            mock.patch("builtins.print"),
        ):
            rc = J.main(["--model", str(model), "--out", str(self.tmp / "out"), "--serve", "docker", "--dry-run"])
        self.assertEqual(rc, 0)
        run.assert_not_called()
        popen.assert_not_called()
        self.assertFalse((self.tmp / "out").exists())


class TestFresh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = T.load_split()
        cls.entries = F.load_entries()
        cls.cands = F.candidates(cls.split, cls.entries)

    def test_no_eval_task_and_only_held_out_workflows(self):
        eval_ids = {t.task_id for t in T.val_tasks()}
        val = set(self.split["workflows"]["val"])
        for kind, item, hidden in self.cands:
            t = T.EvalTask(suite="fresh", kind=kind, item=item, hidden=hidden, request="x")
            self.assertNotIn(t.task_id, eval_ids)
            self.assertIn(item, val)
            self.assertLessEqual(len(hidden), F.MAX_HIDDEN)
            self.assertTrue(set(hidden) <= set(self.split["hideable_all"][item]))
        self.assertEqual(len(self.cands), len(set(self.cands)))

    def test_every_hidden_module_is_detailed(self):
        for kind, item, hidden in self.cands:
            if not hidden:
                continue
            req = F.render(kind, item, hidden, 0, self.entries)
            for h in hidden:
                self.assertIn(F.card(h)["command"], req, "%s %s %s" % (kind, item, h))

    def test_pool_size(self):
        """118 fresh tasks: the README and the writeup quote this number."""
        self.assertEqual(len(self.cands), 118)

    def test_draw_is_seeded_and_covers_every_group(self):
        a = F.draw(self.cands, 20, 1)
        self.assertEqual(a, F.draw(self.cands, 20, 1))
        self.assertNotEqual(a, F.draw(self.cands, 20, 2))
        groups = {(k, len(h)) for k, _, h in self.cands}
        self.assertEqual({(k, len(h)) for k, _, h in a}, groups)
        self.assertEqual(sorted(F.draw(self.cands, None, 3)), sorted(self.cands))

    def test_output_loads_as_tasks(self):
        out = Path(tempfile.mkdtemp()) / "fresh.jsonl"
        with mock.patch("builtins.print"):
            F.main(["draw", "--seed", "4", "--n", "6", "--out", str(out)])
        tasks = T.load_tasks_file(out)
        self.assertEqual(len(tasks), 6)
        self.assertTrue(all(t.request and t.request_source == "fresh:seed=4" for t in tasks))

    def test_eval_requests_are_rendered_the_same_way(self):
        """Each of the 109 eval requests, before rewording, is reproduced byte for byte (sha256 of the originals)."""
        want = json.loads((Path(__file__).parent / "render_sha256.json").read_text())
        got = {}
        for kind, item, hidden in T.default_val_specs(self.split):
            text = F.render(kind, item, tuple(hidden), 0, self.entries).strip()
            got["%s:%s:%s" % (kind, item, "+".join(hidden))] = hashlib.sha256(text.encode()).hexdigest()
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
