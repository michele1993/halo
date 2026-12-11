"""Tests for registry.py: meta.yml reading, interface parsing, BM25 search and the result text.

Run: python3 -I -m unittest discover agent_env/tests
The tests on the real corpus are skipped when the pinned corpus worktree is absent.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

AGENT_ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ENV))

import registry as R  # noqa: E402

CORPUS = Path(os.environ.get("NF_SFT_CORPUS", Path(__file__).resolve().parents[2] / "corpus")).expanduser()
HAVE_CORPUS = (CORPUS / R.MODULES_REL).is_dir()

META = """# yaml-language-server: $schema=x
name: "samtools_sort"
description: |
  Sort SAM/BAM/CRAM
  file
keywords:
  - sort
  - "bam"
tools:
  - samtools:
      description: |
        SAMtools is a set of utilities
      homepage: http://www.htslib.org/
      args_id: "$args"
  - htslib:
      description: x
input:
  - - meta:
        type: map
"""

PROCESS = '''nextflow.enable.types = true

process SAMTOOLS_SORT {
    tag id
    conda "${moduleDir}/environment.yml"

    input:
    record(
        id: String,
        // a comment, with a comma
        bam: List<Path>,
        opts: Map<String, String>?,
        samtools_sort_args: String?
    )

    stage:
    stageAs bam, "?/*"

    output:
    record(
        id: id,
        bam: file("${prefix}.bam", optional: true),
        index: file("${prefix}.{bai,csi}"),
        log: flag ? file('x.log') : null,
    )

    script:
    """
    samtools sort
    """
}
'''

WORKFLOW = """nextflow.enable.types = true

include { SAMTOOLS_SORT } from '../samtools/sort'

workflow BAM_SORT {
    take:
    ch_bam: Channel<BamIn>
    // a comment
    args: SortArgs

    main:
    sorted = SAMTOOLS_SORT(ch_bam.map { r -> record(id: r.id) })

    emit:
    samples: Channel<Sorted> = sorted
        .map { r -> record(id: r.id) }
    raw = sorted
}

record BamIn {
    id: String
    bam: List<Path>
}

record SortArgs {
    samtools_sort_args: String?
}

record Sorted {
    id: String
    inner: Inner
}

record Inner {
    x: Path?
}

record Unused {
    y: Path
}
"""


def entry(path, kind="process", name=None, desc="", keywords=(), tools=()):
    e = {
        "path": path,
        "dir": "modules/nf-core/" + path,
        "kind": kind,
        "name": name or path.upper().replace("/", "_"),
        "meta_name": path.replace("/", "_"),
        "description": desc,
        "keywords": list(keywords),
        "tools": list(tools),
    }
    if kind == "process":
        e.update(input=[["id", "String"], ["bam", "Path"]], output=[["id", False], ["out", True]])
    else:
        e.update(
            take=[["ch", "Channel<A>"]],
            emit=[["out", "Channel<B>"]],
            records={"A": [["id", "String"]]},
            includes=[],
            component_tools=[],
        )
    return e


class TestMeta(unittest.TestCase):
    def test_fields(self):
        m = R.parse_meta(META)
        self.assertEqual(m["meta_name"], "samtools_sort")
        self.assertEqual(m["description"], "Sort SAM/BAM/CRAM file")
        self.assertEqual(m["keywords"], ["sort", "bam"])
        self.assertEqual(m["tools"], ["samtools", "htslib"])

    def test_quoted_and_plain_multiline(self):
        m = R.parse_meta(
            'name: x\ndescription: "A quoted\n  description"\nkeywords: [a, "b"]\ntools:\n  - "t1":\n      x: 1\n'
        )
        self.assertEqual(m["description"], "A quoted description")
        self.assertEqual(m["keywords"], ["a", "b"])
        self.assertEqual(m["tools"], ["t1"])
        m = R.parse_meta("description:\n  plain text\n  on two lines\nkeywords:\n- a\n- b\n")
        self.assertEqual(m["description"], "plain text on two lines")
        self.assertEqual(m["keywords"], ["a", "b"])


class TestInterface(unittest.TestCase):
    def test_process(self):
        p = R.parse_process(PROCESS, "SAMTOOLS_SORT")
        self.assertEqual(
            p["input"],
            [
                ["id", "String"],
                ["bam", "List<Path>"],
                ["opts", "Map<String, String>?"],
                ["samtools_sort_args", "String?"],
            ],
        )
        self.assertEqual(p["output"], [["id", False], ["bam", True], ["index", False], ["log", True]])

    def test_workflow(self):
        w = R.parse_workflow(WORKFLOW, "BAM_SORT")
        self.assertEqual(w["take"], [["ch_bam", "Channel<BamIn>"], ["args", "SortArgs"]])
        self.assertEqual(w["emit"], [["samples", "Channel<Sorted>"], ["raw", ""]])
        self.assertEqual(list(w["records"]), ["BamIn", "SortArgs", "Sorted", "Inner"])
        self.assertEqual(w["records"]["Inner"], [["x", "Path?"]])

    def test_resolve_include(self):
        self.assertEqual(R.resolve_include("bam_sort", "../samtools/sort"), "samtools/sort")
        self.assertEqual(R.resolve_include("deepvariant", "./makeexamples"), "deepvariant/makeexamples")
        self.assertEqual(R.resolve_include("x", "../fastp/main.nf"), "fastp")


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.entries = [
            entry("samtools/sort", desc="Sort SAM/BAM/CRAM file", keywords=["sort", "bam"], tools=["samtools"]),
            entry("samtools/index", desc="Index SAM/BAM/CRAM file", keywords=["index", "bam"], tools=["samtools"]),
            entry("bwa/mem", desc="Performs fastq alignment to a fasta reference", keywords=["align"], tools=["bwa"]),
            entry("bam_sort", kind="workflow", name="BAM_SORT", desc="Sort and index BAM files", keywords=["sort"]),
            entry("aaa/x", desc="identical"),
            entry("bbb/x", desc="identical"),
        ]

    def test_ranking(self):
        reg = R.Registry(self.entries)
        self.assertEqual(reg.search("samtools sort")[0][1]["path"], "samtools/sort")
        self.assertEqual(reg.search("aligning reads with bwa")[0][1]["path"], "bwa/mem")
        self.assertEqual(reg.search("nothing matches zzz"), [])

    def test_tie_break_and_determinism(self):
        hits = R.Registry(self.entries).search("identical")
        self.assertEqual([e["path"] for _, e in hits], ["aaa/x", "bbb/x"])
        hits2 = R.Registry(list(reversed(self.entries))).search("identical")
        self.assertEqual([e["path"] for _, e in hits2], ["aaa/x", "bbb/x"])
        q = "sort bam index"
        self.assertEqual(R.search_text(R.Registry(self.entries), q), R.search_text(R.Registry(self.entries[::-1]), q))

    def test_limit(self):
        reg = R.Registry(self.entries)
        self.assertEqual(R.search_text(reg, "bam", 1).count("modules/nf-core/"), 1)
        self.assertLessEqual(
            R.search_text(reg, "sort bam index samtools bwa identical", 100).count("\n\nmodules/"), R.MAX_LIMIT
        )
        for bad in (0, -1, True, "3"):
            with self.assertRaises(ValueError):
                R.search_text(reg, "bam", bad)
        for bad in ("", "   ", None):
            with self.assertRaises(ValueError):
                R.search_text(reg, bad)

    def test_result_text(self):
        txt = R.search_text(R.Registry(self.entries), "samtools sort", 1)
        self.assertEqual(
            txt,
            '1 hit for "samtools sort":\n\n'
            "modules/nf-core/samtools/sort\n"
            "  process SAMTOOLS_SORT: Sort SAM/BAM/CRAM file\n"
            "  input: record(id: String, bam: Path)\n"
            "  output: record(id, out?)",
        )
        wf = R.format_hit(self.entries[3])
        self.assertIn("  workflow BAM_SORT: Sort and index BAM files", wf)
        self.assertIn("  take: ch: Channel<A>", wf)
        self.assertIn("  record A(id: String)", wf)
        self.assertTrue(R.search_text(R.Registry(self.entries), "zzz").startswith('No modules match "zzz"'))

    def test_hidden_never_appear(self):
        visible = [e for e in self.entries if e["path"] != "samtools/sort"]
        txt = R.search_text(R.Registry(visible), "samtools sort", 20)
        self.assertNotIn("samtools/sort", txt)
        self.assertNotIn("SAMTOOLS_SORT", txt)

    def test_one_line(self):
        d = "word " * 60
        s = R.one_line(d)
        self.assertLessEqual(len(s), R.DESCRIPTION_CHARS)
        self.assertTrue(s.endswith("..."))
        self.assertEqual(R.one_line("a\n  b"), "a b")

    def test_schema(self):
        f = R.SEARCH_MODULES_SCHEMA["function"]
        self.assertEqual(R.SEARCH_MODULES_SCHEMA["type"], "function")
        self.assertEqual(f["name"], "search_modules")
        self.assertEqual(f["parameters"]["required"], ["query"])
        self.assertEqual(set(f["parameters"]["properties"]), {"query", "limit"})
        self.assertEqual(f["parameters"]["properties"]["limit"]["type"], "integer")
        json.dumps(R.SEARCH_MODULES_SCHEMA)

    def test_stem(self):
        self.assertEqual(R.tokenize("Sorting sorted sorts"), ["sort", "sort", "sort"])
        self.assertEqual(R.tokenize("trimming adapters alignment"), ["trim", "adapter", "align"])
        self.assertEqual(R.tokenize("bwa-mem2 the BAM"), ["bwa", "mem2", "bam"])


# Rebuilding the index needs the corpus's upstream meta.yml files, which the eval's corpus subset leaves out.
@unittest.skipUnless(HAVE_CORPUS and (CORPUS / R.UPSTREAM_REL).is_dir(), "corpus upstream/ not found")
class TestRealIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = R.build_index(CORPUS)

    def test_counts_and_fields(self):
        kinds = [e["kind"] for e in self.entries]
        self.assertEqual(kinds.count("process"), 2040)
        self.assertEqual(kinds.count("workflow"), 116)
        self.assertEqual(sum(e.get("pipeline", False) for e in self.entries), 116)
        for e in self.entries:
            self.assertTrue(e["description"], e["path"])
            self.assertIn("main.nf", e["files"])
            self.assertEqual(e["dir"], "modules/nf-core/" + e["path"])
        by = {e["path"]: e for e in self.entries}
        self.assertEqual(by["samtools/sort"]["input"][0], ["id", "String"])
        self.assertEqual(
            by["bam_sort_stats_samtools"]["includes"], ["bam_stats_samtools", "samtools/index", "samtools/sort"]
        )
        # a module dir that is the parent of other modules lists only its own files
        self.assertNotIn("makeexamples/main.nf", by["deepvariant"]["files"])
        self.assertEqual(by["raxmlng"]["files"], ["environment.yml", "main.nf"])

    def test_index_roundtrip_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "i.jsonl"
            R.write_index(self.entries, p)
            a = p.read_bytes()
            R.write_index(R.build_index(CORPUS), p)
            self.assertEqual(a, p.read_bytes())
            self.assertEqual(R.load_index(p), self.entries)

    def test_real_queries(self):
        reg = R.Registry(self.entries)
        top = lambda q: reg.search(q, 3)[0][1]["path"]  # noqa: E731
        self.assertEqual(top("samtools sort"), "samtools/sort")
        self.assertEqual(top("trim adapters fastp"), "fastp")
        self.assertEqual(top("bwa mem"), "bwa/mem")
        self.assertEqual(top("sort index and stats of bam files"), "bam_sort_stats_samtools")


if __name__ == "__main__":
    unittest.main()
