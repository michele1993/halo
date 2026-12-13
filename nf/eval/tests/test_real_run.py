"""Tests for real_run.py (real runs of five pipelines). No network or docker, except the end-to-end class, which runs
only with NF_REAL_SCRATCH set to a folder the docker VM shares and NF_REAL_INPUTS to `real_run.py fetch`'s folder.

python3 -I -m unittest discover -s nf/eval/tests
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import eval_common as C  # noqa: E402
import fresh as F  # noqa: E402
import judge as J  # noqa: E402
import real_run as R  # noqa: E402
import score as S  # noqa: E402
import tasks as T  # noqa: E402

HAS_CORPUS = (C.CORPUS / "data").is_dir()


def _ref(files: dict, unstable=(), ok=True) -> dict:
    return {"task_id": "t", "ok": ok, "files": files, "unstable_files": sorted(unstable), "error": ""}


def _got(files: dict, ok=True, error="") -> dict:
    return {"ok": ok, "files": files, "error": error}


class TestPassRule(unittest.TestCase):
    def test_same_paths_and_content_pass(self):
        self.assertTrue(R.compare(_ref({"a": "1", "b": "2"}), _got({"a": "1", "b": "2"}))["pass"])

    def test_failed_run_fails(self):
        r = R.compare(_ref({"a": "1"}), _got({}, ok=False, error="bedtools: not found"))
        self.assertFalse(r["pass"])
        self.assertIn("bedtools: not found", r["why"])

    def test_missing_unexpected_or_different_file_fails(self):
        ref = _ref({"a": "1", "b": "2"})
        self.assertEqual(R.compare(ref, _got({"a": "1"}))["missing"], ["b"])
        self.assertEqual(R.compare(ref, _got({"a": "1", "b": "2", "c": "3"}))["unexpected"], ["c"])
        self.assertEqual(R.compare(ref, _got({"a": "1", "b": "X"}))["differ"], ["b"])
        for got in ({"a": "1"}, {"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "X"}):
            self.assertFalse(R.compare(ref, _got(got))["pass"])

    def test_file_unstable_in_gold_is_compared_by_path_only(self):
        ref = _ref({"a": "1", "b": "2"}, unstable=["b"])
        self.assertTrue(R.compare(ref, _got({"a": "1", "b": "X"}))["pass"])
        self.assertFalse(R.compare(ref, _got({"a": "1"}))["pass"])

    def test_index_follows_its_decoded_data_file(self):
        ref = _ref({"r/x.cram": "reads", "r/x.cram.crai": "i1", "r/y.bam": "reads", "r/y.bai": "i1"})
        self.assertTrue(
            R.compare(ref, _got({"r/x.cram": "reads", "r/x.cram.crai": "i2", "r/y.bam": "reads", "r/y.bai": "i2"}))[
                "pass"
            ]
        )
        r = R.compare(ref, _got({"r/x.cram": "other", "r/x.cram.crai": "i1", "r/y.bam": "reads", "r/y.bai": "i1"}))
        self.assertEqual(r["differ"], ["r/x.cram"])
        self.assertFalse(r["pass"])
        r = R.compare(ref, _got({"r/x.cram": "reads", "r/y.bam": "reads", "r/y.bai": "i1"}))
        self.assertEqual(r["missing"], ["r/x.cram.crai"])  # its path is still required

    def test_index_without_its_data_file_is_compared_by_content(self):
        ref = _ref({"r/z.bam.bai": "i1"})
        self.assertEqual(R.compare(ref, _got({"r/z.bam.bai": "i2"}))["differ"], ["r/z.bam.bai"])

    def test_undecodable_candidate_file_fails_as_differ(self):
        task = T.EvalTask(suite="s1", kind="pipeline_registry", item="bam_applybqsr", hidden=(), request="x")
        ep = Path(tempfile.mkdtemp())
        try:
            (ep / "changes.json").write_text("{}")
            with (
                mock.patch.object(R.S, "rebuild", return_value=(ep, [], [])),
                mock.patch.object(R, "overlay_inputs"),
                mock.patch.object(R, "_run", side_effect=R.DecodeError("r/x.cram does not decode: EOF")),
            ):
                r = R.check_episode(task, ep, _ref({"r/x.cram": "reads"}), Path("."), ep)
        finally:
            shutil.rmtree(ep)
        self.assertFalse(r["pass"])
        self.assertTrue(r["why"].startswith("differ: r/x.cram does not decode"))

    def test_task_whose_gold_fails_is_unscorable_and_runs_nothing(self):
        task = T.EvalTask(suite="s1", kind="pipeline_registry", item="bed_scatter_bedtools", hidden=(), request="x")
        with mock.patch.object(R.S, "rebuild") as rebuild, mock.patch.object(R, "_run") as run:
            r = R.check_episode(task, Path("/nonexistent"), _ref({}, ok=False), Path("."), Path("."))
        self.assertFalse(r["scorable"])
        self.assertIsNone(r["pass"])
        rebuild.assert_not_called()
        run.assert_not_called()

    def test_summary_counts_passes_per_seed_and_leaves_unscorable_out(self):
        res = [
            {"seed": 0, "pass": True, "scorable": True},
            {"seed": 0, "pass": False, "scorable": True},
            {"seed": 1, "pass": None, "scorable": False},
            {"seed": 1, "pass": True, "scorable": True},
        ]
        lines = R.summary_lines(res)
        self.assertIn("| 0 | 1 | 2 | 0 |", lines)
        self.assertIn("| 1 | 1 | 1 | 1 |", lines)
        self.assertIn("| all | 2 | 3 | 1 |", lines)


class TestPin(unittest.TestCase):
    def test_every_image_is_pinned_by_digest(self):
        for name, p in R.PIN["processes"].items():
            self.assertRegex(p["container"], r"@sha256:[0-9a-f]{64}$", name)

    def test_every_input_is_pinned_and_every_overlay_names_one(self):
        files = R.PIN["test_datasets"]["files"]
        self.assertRegex(R.PIN["test_datasets"]["url"], r"/[0-9a-f]{40}/data/$")
        for rel, sha in files.items():
            self.assertRegex(sha, r"^[0-9a-f]{64}$", rel)
        for item, overlay in R.PIN["pipelines"].items():
            for name, rel in overlay.items():
                self.assertIn(rel, files, "%s: %s" % (item, name))

    def test_cram_references_are_overlaid_inputs_and_the_decoder_is_pinned(self):
        self.assertIn(R.DECODER, R.PIN["processes"])
        for item, ref in R.PIN["cram_reference"].items():
            self.assertIn(ref, R.PIN["pipelines"][item], item)

    def test_config_names_each_image_and_an_impossible_one_for_the_rest(self):
        d = Path(tempfile.mkdtemp())
        try:
            text = R.write_config(
                d / "real.config", {"GAWK": "img@sha256:1", "GAWK_FILTER": "img@sha256:1"}
            ).read_text()
        finally:
            shutil.rmtree(d)
        self.assertIn("docker.enabled = true", text)
        self.assertIn("    container = '%s'" % R.NO_IMAGE, text)
        self.assertIn("withName: 'GAWK' { container = 'img@sha256:1' }", text)
        self.assertIn("withName: 'GAWK_FILTER' { container = 'img@sha256:1' }", text)

    @unittest.skipUnless(HAS_CORPUS, "needs the corpus (NF_SFT_CORPUS)")
    def test_pins_cover_every_process_with_the_corpus_conda_packages(self):
        entries = F.load_entries()

        def processes(path: str) -> set[str]:
            e = entries[path]
            if e["kind"] == "process":
                return {path}
            return set().union(*(processes(p) for p in e.get("includes", [])))

        by_name = {}
        for item in R.PIN["pipelines"]:
            self.assertTrue(entries[item].get("pipeline"), item)
            for path in processes(item):
                by_name[entries[path]["name"]] = path
        self.assertEqual(set(by_name), set(R.PIN["processes"]))
        for name, path in by_name.items():
            env = (C.CORPUS / "data" / "nf-core-typed" / "modules" / "nf-core" / path / "environment.yml").read_text()
            deps = re.findall(r"^\s*-\s*\"?(\w[\w-]*::\S+?)\"?\s*$", env, re.M)
            self.assertEqual(sorted(R.PIN["processes"][name]["conda"].split()), sorted(deps), name)
            self.assertEqual(R.PIN["processes"][name]["module"], path)

    @unittest.skipUnless(HAS_CORPUS, "needs the corpus (NF_SFT_CORPUS)")
    def test_real_tasks_are_the_five_pipelines_in_both_kinds(self):
        tasks = [t for t in T.val_tasks() if R.is_real_task(t)]
        self.assertEqual(len(tasks), 10)
        self.assertEqual({t.item for t in tasks}, set(R.PIN["pipelines"]))
        self.assertEqual({t.kind for t in tasks}, {"pipeline_registry", "pipeline_hidden"})

    @unittest.skipUnless(HAS_CORPUS, "needs the corpus (NF_SFT_CORPUS)")
    def test_overlay_replaces_existing_fixtures_only(self):
        d = Path(tempfile.mkdtemp())
        try:
            for item, overlay in R.PIN["pipelines"].items():
                spec = S.agent_ws.TaskSpec("pipeline_registry", item, ())
                ws = S.agent_ws.build_workspace(spec, d / item / "ws", corpus=C.CORPUS, index=C.INDEX)
                before = {p.name for p in ws.root.iterdir()}
                self.assertLessEqual(set(overlay), before, item)  # params.yaml names these files
                inputs = d / item / "in"
                for name, rel in overlay.items():
                    (inputs / rel).parent.mkdir(parents=True, exist_ok=True)
                    (inputs / rel).write_text("real " + rel)
                R.overlay_inputs(ws.root, item, inputs)
                self.assertEqual({p.name for p in ws.root.iterdir()}, before)
                for name, rel in overlay.items():
                    self.assertEqual((ws.root / name).read_text(), "real " + rel)
        finally:
            shutil.rmtree(d)


BEDTOOLS = next(p["container"] for p in R.PIN["processes"].values() if p["conda"] == "bioconda::bedtools=2.31.1")
ENV = "channels:\n  - conda-forge\n  - bioconda\ndependencies:\n  - %s\n"
MODULE = 'process %s {\n    conda "${moduleDir}/environment.yml"\n    script:\n    """\n    true\n    """\n}\n'


class TestImageLookup(unittest.TestCase):
    """Each process gets the pinned image whose packages equal its declared ones: exact versions, any name."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)

    def _module(self, rel: str, name: str, env: str | None, conda: str | None = None) -> None:
        d = self.root / rel
        d.mkdir(parents=True)
        text = MODULE % name
        if conda is not None:
            text = text.replace('"${moduleDir}/environment.yml"', conda)
        (d / "main.nf").write_text(text)
        if env is not None:
            (d / "environment.yml").write_text(ENV % env)

    def _main(self, *includes: str) -> None:
        (self.root / "main.nf").write_text("".join("include { %s } from '%s'\n" % i for i in includes))

    def test_any_process_name_gets_the_image_of_its_packages(self):
        self._module("modules/local/my/split", "MY_OWN_SPLIT", "bioconda::bedtools=2.31.1")
        self._main(("MY_OWN_SPLIT", "./modules/local/my/split"))
        self.assertEqual(R.assign_images(self.root), ({"MY_OWN_SPLIT": BEDTOOLS}, []))

    def test_channel_is_ignored_and_an_inline_conda_line_counts(self):
        self._module("m/a", "A", "conda-forge::bedtools=2.31.1")
        self._module("m/b", "B", None, conda="'bedtools=2.31.1'")
        self._main(("A", "./m/a"), ("B", "./m/b"))
        self.assertEqual(R.assign_images(self.root), ({"A": BEDTOOLS, "B": BEDTOOLS}, []))

    def test_another_version_or_an_extra_package_gets_no_image(self):
        self._module("m/a", "A", "bioconda::bedtools=2.30.0")
        self._module("m/b", "B", "bioconda::bedtools=2.31.1\n  - conda-forge::pigz=2.8")
        self._main(("A", "./m/a"), ("B", "./m/b"))
        names, problems = R.assign_images(self.root)
        self.assertEqual(names, {})
        self.assertEqual(len(problems), 2)
        self.assertIn("A: declares bedtools=2.30.0, which no pinned image provides", problems)

    def test_missing_environment_file_or_conda_line_is_a_problem(self):
        self._module("m/a", "A", None)
        self._module("m/b", "B", None, conda=None)
        (self.root / "m/b/main.nf").write_text(MODULE.replace('    conda "${moduleDir}/environment.yml"\n', "") % "B")
        self._main(("A", "./m/a"), ("B", "./m/b"))
        names, problems = R.assign_images(self.root)
        self.assertEqual(names, {})
        self.assertTrue(any("A: its environment file environment.yml is missing" in p for p in problems), problems)
        self.assertTrue(any("B: no conda line" in p for p in problems), problems)

    def test_aliases_through_a_subworkflow_get_the_image_and_unreached_modules_are_ignored(self):
        self._module("m/tool", "TOOL", "bioconda::bedtools=2.31.1")
        self._module("m/unused", "UNUSED", "bioconda::nothing=1")
        (self.root / "m/wf").mkdir(parents=True)
        (self.root / "m/wf/main.nf").write_text("include { TOOL as TOOL_A } from '../tool'\n")
        self._main(("WF", "./m/wf"))
        self.assertEqual(R.assign_images(self.root), ({"TOOL": BEDTOOLS, "TOOL_A": BEDTOOLS}, []))

    def test_nested_pip_items_are_not_dependencies(self):
        env = "name: x\ndependencies:\n  - bioconda::a=1\n  - pip:\n    - b==2\n  - c=3\nchannels:\n  - bioconda\n"
        self.assertEqual(R.env_dependencies(env), ["bioconda::a=1", "c=3"])

    def test_a_run_with_unmapped_processes_fails_without_running(self):
        self._module("m/a", "A", "bioconda::bedtools=9")
        self._main(("A", "./m/a"))
        with mock.patch.object(R.S, "run_target") as run:
            r = R._run(self.root, self.root, "bed_scatter_bedtools")
        run.assert_not_called()
        self.assertFalse(r["ok"])
        self.assertIn("A: declares bedtools=9", r["error"])

    @unittest.skipUnless(HAS_CORPUS, "needs the corpus (NF_SFT_CORPUS)")
    def test_every_gold_process_maps_to_its_pinned_image(self):
        for t in (t for t in T.val_tasks() if R.is_real_task(t)):
            spec = S.agent_ws.TaskSpec(t.kind, t.item, tuple(t.hidden))
            ws = S.agent_ws.build_workspace(spec, self.root / t.safe_id, corpus=C.CORPUS, index=C.INDEX)
            S.write_gold_with_modes(S.gold_files(spec, ws), ws.root)
            names, problems = R.assign_images(ws.root)
            self.assertEqual(problems, [], t.task_id)
            for name, image in names.items():
                pinned = R.PIN["processes"].get(name)
                self.assertTrue(pinned is None or pinned["container"] == image, (t.task_id, name))


class TestRunModes(unittest.TestCase):
    def _cmd(self, **kw) -> tuple[list[str], dict]:
        with (
            mock.patch.object(C.subprocess, "run") as run,
            mock.patch.object(C.nextflow_tools, "toolchain", return_value={"NF_26107": "nextflow"}),
            mock.patch.object(C.shutil, "which", return_value="/opt/bin/docker"),
        ):
            run.return_value = mock.Mock(returncode=1, stdout="", stderr="")
            C.nextflow_run(Path("."), ["-params-file", "params.yaml"], **kw)
        return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_stub_run_is_unchanged(self):
        cmd, env = self._cmd()
        self.assertIn("-stub", cmd)
        self.assertNotIn("-c", cmd)
        self.assertTrue(env["PATH"].startswith(str(C.STANDINS)))

    def test_real_run_drops_stub_adds_config_and_docker(self):
        cmd, env = self._cmd(real_config=Path("/x/real.config"))
        self.assertNotIn("-stub", cmd)
        self.assertEqual(cmd[cmd.index("-c") + 1], "/x/real.config")
        self.assertTrue(env["PATH"].startswith("/opt/bin"))
        self.assertNotIn(str(C.STANDINS), env["PATH"])
        self.assertIn("DOCKER_CONFIG", env)

    def test_real_run_error_keeps_the_task_stderr(self):
        out = (
            "ERROR ~ Error executing process > 'X'\n\nCaused by:\n  Process `X` terminated\n\n"
            "Command error:\n  bedtools: unknown option -z\n\nWork dir:\n  /w/ab/cd\n\nTip: rerun\n"
        )
        r = C.RunResult(False, 1, out, "", {}, {})
        with mock.patch.object(S.C, "nextflow_run", return_value=r):
            got = S.run_target(Path("."), "pipeline", Path("."), real_config=Path("c"))
            stub = S.run_target(Path("."), "pipeline", Path("."))
        self.assertIn("unknown option -z", got["error"])
        self.assertNotIn("Tip", got["error"])
        self.assertIn("Tip", stub["error"])  # stub runs report as before


class TestDecode(unittest.TestCase):
    """BAM/CRAM digests come from the decoded records samtools prints, not from the file's bytes."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _digests(self, published: dict[str, bytes], decoded: bytes, item: str = "bam_applybqsr"):
        r = C.RunResult(True, 0, "", "", published, {})
        with (
            mock.patch.object(S.C, "nextflow_run", return_value=r),
            mock.patch.object(R, "_docker", return_value=mock.Mock(returncode=0, stdout=decoded, stderr=b"")) as dk,
            mock.patch.object(R, "assign_images", return_value=({}, [])),
        ):
            files = R._run(self.tmp / "ws", self.tmp, item)["files"]
        return files, [c.args[2] for c in dk.call_args_list]

    def test_same_reads_in_different_bytes_give_one_digest(self):
        a, _ = self._digests({"o/x.cram": b"header-1 bytes", "o/t.txt": b"t"}, b"read1\nread2\n")
        b, _ = self._digests({"o/x.cram": b"header-2 other", "o/t.txt": b"t"}, b"read1\nread2\n")
        self.assertEqual(a, b)

    def test_different_reads_give_different_digests(self):
        a, _ = self._digests({"o/x.bam": b"same bytes"}, b"read1\n")
        b, _ = self._digests({"o/x.bam": b"same bytes"}, b"read1-changed\n")
        self.assertNotEqual(a["o/x.bam"], b["o/x.bam"])

    def test_other_files_keep_their_byte_digest(self):
        files, calls = self._digests({"o/t.txt": b"text"}, b"ignored")
        self.assertEqual(files["o/t.txt"], S._digest("o/t.txt", b"text"))
        self.assertEqual(calls, [])

    def test_cram_is_decoded_against_the_pipeline_reference_and_bam_without(self):
        _, calls = self._digests({"o/x.cram": b"c", "o/y.bam": b"b"}, b"r")
        by_file = {Path(args[-1]).name: args for args in calls}
        self.assertEqual(by_file["x.cram"][:4], ["samtools", "view", "-T", str(self.tmp / "ws" / "ref.fa")])
        self.assertEqual(by_file["y.bam"][:2], ["samtools", "view"])
        self.assertNotIn("-T", by_file["y.bam"])

    def test_cram_of_a_pipeline_without_reference_fails_loud(self):
        with self.assertRaises(SystemExit):
            self._digests({"o/x.cram": b"c"}, b"r", item="bed_scatter_bedtools")

    def test_decoder_failure_raises_decode_error(self):
        r = C.RunResult(True, 0, "", "", {"o/x.bam": b"junk"}, {})
        with (
            mock.patch.object(S.C, "nextflow_run", return_value=r),
            mock.patch.object(R, "_docker", return_value=mock.Mock(returncode=1, stdout=b"", stderr=b"EOF marker")),
            mock.patch.object(R, "assign_images", return_value=({}, [])),
            self.assertRaises(R.DecodeError),
        ):
            R._run(self.tmp / "ws", self.tmp, "bam_applybqsr")


class TestJudgeRealRuns(unittest.TestCase):
    def test_dry_run_prints_the_real_run_commands_and_runs_nothing(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            with (
                mock.patch.object(J.subprocess, "run") as run,
                mock.patch("builtins.print") as pr,
            ):
                rc = J.main(
                    [
                        "--base-url",
                        "http://x:1",
                        "--out",
                        str(tmp / "out"),
                        "--work",
                        str(tmp),
                        "--real-runs",
                        "--dry-run",
                    ]
                )
            printed = [" ".join(map(str, c.args)) for c in pr.call_args_list]
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(rc, 0)
        run.assert_not_called()
        self.assertTrue(any("real_run.py fetch" in p for p in printed))
        check = next(p for p in printed if "real_run.py check" in p)
        self.assertIn("--run %s" % (tmp / "out").resolve(), check)
        self.assertIn("--scratch %s" % (tmp.resolve() / "real-scratch"), check)

    def test_real_runs_are_checked_after_the_server_stops(self):
        tmp = Path(tempfile.mkdtemp())
        order = []
        try:

            def fake_run(cmd, **kw):
                order.append(" ".join(map(str, cmd[:4])))
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(J.subprocess, "run", side_effect=fake_run),
                mock.patch.object(J, "ensure_toolchain"),
                mock.patch.object(J, "ensure_corpus"),
                mock.patch.object(J.shutil, "which", return_value="/usr/bin/docker"),
                mock.patch("builtins.print"),
            ):
                rc = J.main(["--base-url", "http://x:1", "--out", str(tmp / "out"), "--work", str(tmp), "--real-runs"])
        finally:
            shutil.rmtree(tmp)
        self.assertEqual(rc, 0)
        steps = [
            "fetch" if "real_run.py fetch" in o else "check" if "real_run.py check" in o else "eval" for o in order
        ]
        self.assertEqual(steps, ["fetch", "eval", "check"])


@unittest.skipUnless(
    os.environ.get("NF_REAL_SCRATCH") and os.environ.get("NF_REAL_INPUTS") and HAS_CORPUS,
    "end to end: set NF_REAL_SCRATCH (a folder docker shares) and NF_REAL_INPUTS (real_run.py fetch's folder)",
)
class TestEndToEnd(unittest.TestCase):
    """Real runs with docker: gold passes, a hidden module whose script is broken fails, and one that changes the
    reads (not only the bytes) of a CRAM fails as `differ`."""

    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(prefix="real-test-", dir=os.environ["NF_REAL_SCRATCH"]))
        self.inputs = Path(os.environ["NF_REAL_INPUTS"])
        R.verify_docker_sees(self.scratch)

    def tearDown(self):
        shutil.rmtree(self.scratch, ignore_errors=True)

    def _episode(self, task, module: str, edit=None) -> Path:
        spec = S.agent_ws.TaskSpec(task.kind, task.item, tuple(task.hidden))
        ws_dir = Path(tempfile.mkdtemp(prefix="gold-ws-", dir=self.scratch)) / "ws"
        ws = S.agent_ws.build_workspace(spec, ws_dir, corpus=C.CORPUS, index=C.INDEX)
        ep = Path(tempfile.mkdtemp(prefix="ep-", dir=self.scratch))
        S.write_gold_with_modes(S.gold_files(spec, ws), ep / "files")
        if edit:
            f = ep / "files" / S.LOCAL / module / "main.nf"
            text = f.read_text()
            self.assertNotEqual(edit(text), text)
            f.write_text(edit(text))
        (ep / "changes.json").write_text(json.dumps({"deleted": []}))
        return ep

    def _check(self, task_id: str, module: str, edit) -> tuple[dict, dict]:
        task = next(t for t in T.val_tasks() if t.task_id == task_id)
        ref = R.reference(task, self.inputs, None, self.scratch)
        self.assertTrue(ref["ok"], ref["error"])
        good = R.check_episode(task, self._episode(task, module), ref, self.inputs, self.scratch)
        self.assertTrue(good["pass"], good["why"])
        changed = self._episode(task, module, edit)
        return ref, R.check_episode(task, changed, ref, self.inputs, self.scratch)

    def test_gold_passes_and_a_broken_script_fails(self):
        _, broken = self._check(
            "pipeline_hidden:bed_scatter_bedtools:k1+bedtools/split",
            "bedtools/split",
            lambda t: t.replace("split \\\\", "splitt \\\\", 1),
        )
        self.assertFalse(broken["pass"])
        self.assertIn("run failed", broken["why"])

    def test_changed_reads_in_a_cram_fail_as_differ(self):
        ref, changed = self._check(
            "pipeline_hidden:bam_applybqsr:k1+gatk4/applybqsr",
            "gatk4/applybqsr",
            lambda t: t.replace("${args} | samtools", "--static-quantized-quals 10 ${args} | samtools", 1),
        )
        crams = [p for p in ref["files"] if p.endswith(".cram")]
        self.assertTrue(crams)
        self.assertFalse(set(crams) & set(ref["unstable_files"]))  # decoded reads are stable across gold runs
        self.assertFalse(changed["pass"])
        self.assertEqual(sorted(changed["differ"]), sorted(crams))


if __name__ == "__main__":
    unittest.main()
