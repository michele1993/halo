"""Tests for workspace.py and gold.py on the real corpus (skipped when the pinned worktree is absent).

Run: python3 -I -m unittest discover agent_env/tests
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

AGENT_ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ENV))

import gold as G  # noqa: E402
import registry as R  # noqa: E402
from workspace import TaskSpec, build_workspace, hidden_closure, module_includes  # noqa: E402

CORPUS = Path(os.environ.get("NF_SFT_CORPUS", Path(__file__).resolve().parents[2] / "corpus")).expanduser()
HAVE_CORPUS = (CORPUS / R.MODULES_REL).is_dir()
MROOT = CORPUS / R.MODULES_REL


class TestStrip(unittest.TestCase):
    HDR = (
        "// Copyright (c) the nf-core community under an open-source MIT license.\n"
        "// See https://github.com/nf-core/modules for full license, file patching instructions and upstream contributing.\n"
    )

    def test_strip(self):
        self.assertEqual(
            G.strip_copyright(self.HDR + "\nnextflow.enable.types = true\n"), "nextflow.enable.types = true\n"
        )
        self.assertEqual(G.strip_copyright(self.HDR + "\n\nx\n"), "x\n")
        self.assertEqual(G.strip_copyright(self.HDR + "\n//\n// Desc\n//\n\nx\n"), "//\n// Desc\n//\n\nx\n")
        self.assertEqual(G.strip_copyright(self.HDR + "//\n\nx\n"), "x\n")
        self.assertEqual(
            G.strip_copyright("x\n    // See https://github.com/nf-core/modules/pull/1\n"),
            "x\n    // See https://github.com/nf-core/modules/pull/1\n",
        )
        self.assertEqual(G.strip_copyright("no header\n"), "no header\n")


class TestRewrite(unittest.TestCase):
    def test_paths(self):
        written = {"samtools/sort", "fastp", "wf"}
        loc = lambda p: ("modules/local/" if p in written else "modules/nf-core/") + p  # noqa: E731
        src = "include { A } from '../samtools/sort'\ninclude { B } from '../samtools/index'\ninclude {\n    C;\n    Rec\n} from '../fastp'\n"
        out = G.rewrite_includes(src, lambda p: R.resolve_include("wf", p), "modules/local/wf", loc)
        self.assertEqual(
            out,
            "include { A } from '../samtools/sort'\ninclude { B } from '../../nf-core/samtools/index'\n"
            "include {\n    C;\n    Rec\n} from '../fastp'\n",
        )
        h = "include { X } from '../../../../../nf-core-typed/modules/nf-core/samtools/sort'\n"
        self.assertEqual(
            G.rewrite_includes(h, G._harness_target, "tests/samtools/sort", loc),
            "include { X } from '../../../modules/local/samtools/sort'\n",
        )
        h = "include { X } from '../../../../nf-core-typed/modules/nf-core/fastp'\n"
        self.assertEqual(
            G.rewrite_includes(h, G._harness_target, "tests/fastp", loc),
            "include { X } from '../../modules/local/fastp'\n",
        )
        h = "include { X } from '../../../../nf-core-typed/modules/nf-core/other'\n"
        self.assertEqual(
            G.rewrite_includes(h, G._harness_target, "tests/other", loc),
            "include { X } from '../../modules/nf-core/other'\n",
        )
        p = "include { WF } from './modules/nf-core/wf'\n"
        self.assertEqual(
            G.rewrite_includes(p, G._pipeline_target, ".", loc), "include { WF } from './modules/local/wf'\n"
        )
        p = "include { V } from './modules/nf-core/v'\n"
        self.assertEqual(G.rewrite_includes(p, G._pipeline_target, ".", loc), p)


@unittest.skipUnless(HAVE_CORPUS, "pinned corpus not found")
class TestWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="ws_test_"))
        cls.index = cls.tmp / "index.jsonl"
        if (CORPUS / R.UPSTREAM_REL).is_dir():
            R.write_index(R.build_index(CORPUS), cls.index)
        else:  # the eval's corpus subset has no upstream/: use the shipped index
            shutil.copyfile(AGENT_ENV.parent / "data" / "registry_index.jsonl", cls.index)
        cls.entries = {e["path"]: e for e in R.load_index(cls.index)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def build(self, spec, name):
        return build_workspace(spec, self.tmp / name, corpus=CORPUS, index=self.index)

    def test_validation(self):
        bad = [
            TaskSpec("pipeline_registry", "bam_sort_stats_samtools", ("samtools/sort",)),
            TaskSpec("module", "bam_sort_stats_samtools"),
            TaskSpec("workflow", "samtools/sort"),
            TaskSpec("workflow", "no_such_wf"),
            TaskSpec("workflow", "bam_sort_stats_samtools", ("no/such",)),
            TaskSpec("other", "bam_sort_stats_samtools"),
        ]
        for i, spec in enumerate(bad):
            with self.assertRaises(ValueError, msg=str(spec)):
                self.build(spec, "bad%d" % i)

    def test_hidden_closure(self):
        h = hidden_closure(TaskSpec("workflow", "fastq_align_bwa", ("samtools/stats",)), self.entries)
        self.assertIn("fastq_align_bwa", h)
        self.assertIn("bam_stats_samtools", h)  # includes samtools/stats
        self.assertIn("bam_sort_stats_samtools", h)  # includes bam_stats_samtools
        for p in h:
            if p not in ("fastq_align_bwa", "samtools/stats"):
                self.assertEqual(self.entries[p]["kind"], "workflow")
        self.assertEqual(
            hidden_closure(TaskSpec("pipeline_registry", "bam_sort_stats_samtools"), self.entries), frozenset()
        )
        self.assertIn("samtools/stats", module_includes(self.entries, "bam_sort_stats_samtools"))

    def test_workflow_workspace_and_gold(self):
        spec = TaskSpec("workflow", "bam_sort_stats_samtools", ("samtools/stats",))
        ws = self.build(spec, "wf")
        root = ws.root
        self.assertEqual(sorted(os.listdir(root)), ["modules"])
        self.assertEqual(os.listdir(root / "modules/local"), [])
        reg = root / "modules/nf-core"
        for p in ws.hidden_paths:
            self.assertFalse((reg / p / "main.nf").exists(), p)
        self.assertTrue((reg / "samtools/sort/main.nf").exists())
        self.assertTrue((reg / "samtools/sort/.conda-lock").is_dir())
        # copies, not links: no symlink anywhere, and no inode shared with the corpus
        src = MROOT / "samtools/sort/main.nf"
        dst = reg / "samtools/sort/main.nf"
        self.assertEqual(src.read_bytes(), dst.read_bytes())
        self.assertNotEqual(os.stat(src).st_ino, os.stat(dst).st_ino)
        self.assertEqual(os.stat(dst).st_nlink, 1)
        for r, ds, fs in os.walk(root):
            for x in ds + fs:
                self.assertFalse(os.path.islink(os.path.join(r, x)))
        # every visible workflow's includes are present
        for p in ws.visible():
            for inc in self.entries[p].get("includes", []):
                self.assertTrue((reg / inc / "main.nf").exists(), (p, inc))
        # search never shows a hidden entry
        txt = ws.search_modules("samtools stats flagstat idxstats bam", 20)
        for h in ws.hidden_paths:
            self.assertNotIn("modules/nf-core/%s\n" % h, txt + "\n")
        self.assertEqual(ws.written_paths(), ["bam_sort_stats_samtools", "bam_stats_samtools", "samtools/stats"])

        g = G.gold_files(spec, ws)
        self.assertIn("modules/local/samtools/stats/main.nf", g)
        self.assertIn("modules/local/samtools/stats/environment.yml", g)
        self.assertIn("tests/samtools/stats/main.nf", g)
        self.assertIn("tests/bam_stats_samtools/main.nf", g)
        self.assertNotIn("main.nf", g)
        self.assertFalse(any(".conda-lock" in p for p in g))
        wf = g["modules/local/bam_sort_stats_samtools/main.nf"]
        self.assertIn("from '../../nf-core/samtools/sort'", wf)
        self.assertIn("from '../bam_stats_samtools'", wf)
        self.assertIn("from '../samtools/stats'", g["modules/local/bam_stats_samtools/main.nf"])
        self.assertIn("from '../../../modules/local/samtools/stats'", g["tests/samtools/stats/main.nf"])
        self.assertIn("from '../../modules/local/bam_sort_stats_samtools'", g["tests/bam_sort_stats_samtools/main.nf"])
        for p, text in g.items():
            self.assertNotIn("Copyright (c) the nf-core community", text, p)
        self.assertTrue(wf.startswith("nextflow.enable.types = true"))
        # only include paths differ from the corpus
        src = G.strip_copyright((MROOT / "bam_sort_stats_samtools/main.nf").read_text())
        self.assertEqual(
            G.normalise_includes(src, lambda p: R.resolve_include("bam_sort_stats_samtools", p)),
            G.normalise_includes(wf, G._ws_resolver("modules/local/bam_sort_stats_samtools")),
        )
        # registry copies keep the header
        self.assertIn("Copyright (c) the nf-core community", (reg / "samtools/sort/main.nf").read_text())

    def test_pipeline_tasks(self):
        ws = self.build(TaskSpec("pipeline_registry", "bam_sort_stats_samtools"), "pr")
        names = sorted(os.listdir(ws.root))
        self.assertEqual(
            names, ["genome.fa", "genome.fa.fai", "modules", "params.yaml", "samplesheet.yaml", "test.bam"]
        )
        self.assertFalse((ws.root / "modules").is_symlink())
        g = G.gold_files(ws.spec, ws)
        self.assertEqual(list(g), ["main.nf"])
        self.assertIn("from './modules/nf-core/bam_sort_stats_samtools'", g["main.nf"])
        self.assertEqual(g["main.nf"], (CORPUS / R.PIPELINES_REL / "bam_sort_stats_samtools/main.nf").read_text())

        ws = self.build(TaskSpec("pipeline_hidden", "bam_sort_stats_samtools"), "ph")
        g = G.gold_files(ws.spec, ws)
        self.assertIn("from './modules/local/bam_sort_stats_samtools'", g["main.nf"])
        self.assertEqual(
            sorted(p for p in g if p.endswith("main.nf")),
            ["main.nf", "modules/local/bam_sort_stats_samtools/main.nf", "tests/bam_sort_stats_samtools/main.nf"],
        )

    def test_module_task(self):
        ws = self.build(TaskSpec("module", "fastp"), "mod")
        self.assertFalse((ws.root / "modules/nf-core/fastp/main.nf").exists())
        g = G.gold_files(ws.spec, ws)
        self.assertEqual(
            sorted(p for p in g if not p.startswith("tests/fastp/") or p.endswith("main.nf")),
            ["modules/local/fastp/environment.yml", "modules/local/fastp/main.nf", "tests/fastp/main.nf"],
        )
        self.assertIn("from '../../modules/local/fastp'", g["tests/fastp/main.nf"])
        self.assertTrue(g["modules/local/fastp/main.nf"].startswith("nextflow.enable.types = true\n"))

    def test_fixture_placeholders(self):
        d = self.tmp / "fx"
        d.mkdir()
        import gzip

        (d / "a.txt").write_text("id,x\n")
        (d / "b.fq.gz").write_bytes(gzip.compress(b"@r\nACGT\n"))
        (d / "c.bin").write_bytes(b"\x00\x01\x02")
        self.assertEqual(G.fixture_content(d / "a.txt"), "id,x\n")
        self.assertEqual(G.fixture_content(d / "b.fq.gz"), "")
        self.assertEqual(G.fixture_content(d / "c.bin"), "x")

    def test_dest_must_be_empty(self):
        d = self.tmp / "nonempty"
        d.mkdir()
        (d / "x").write_text("x")
        with self.assertRaises(FileExistsError):
            self.build(TaskSpec("module", "fastp"), "nonempty")


if __name__ == "__main__":
    unittest.main()
