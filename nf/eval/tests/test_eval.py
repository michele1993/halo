"""Tests for the eval. Unit tests run in seconds; the replay tests run the real agent loop, tools and scorer with
Nextflow 26.10.7 (a few minutes; skipped unless NF_26107, JAVA_HOME and NXF_HOME are set, or AGENT_ENV_SH).

    python3 -I -m unittest discover -s nf/eval/tests
"""

from __future__ import annotations

import concurrent.futures as cf
import http.server
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EVAL))
import eval_common as C  # noqa: E402
import report as R_  # noqa: E402
import score as S  # noqa: E402
from agent import run_episode  # noqa: E402
from backends import (  # noqa: E402
    OpenAIBackend,
    ReplayBackend,
    assistant_message,
    make_id,
    with_ids,
)
from replay_build import gold_for, row  # noqa: E402
from tasks import EvalTask, load_split, val_tasks  # noqa: E402

HAVE_NF = bool(os.environ.get("NF_26107"))
WF = "workflow:fasta_bgzip_index_dict_samtools:k2+htslib/bgziptabix+samtools/dict"
PIPE_REG = "pipeline_registry:snpclustering:k0"
PIPE_HID = "pipeline_hidden:vcf_annotate_ensemblvep:k1+ensemblvep/vep"
MOD = "module:bwameme/index:k0"
WF_FILE = "modules/local/fasta_bgzip_index_dict_samtools/main.nf"
DICT_FILE = "modules/local/samtools/dict/main.nf"


def task(tid: str) -> EvalTask:
    return S.task_by_id(tid)


# ----------------------------------------------------------------------------- unit tests


class TestBackends(unittest.TestCase):
    def test_ids_are_9_alnum_and_match(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            assistant_message("", [("bash", {"command": "pwd"}), ("grep", {"pattern": "x"})]),
            {"role": "tool", "content": "a"},
            {"role": "tool", "content": "b"},
            assistant_message("", [("read_file", {"path": "x"})]),
            {"role": "tool", "content": "c"},
        ]
        out = with_ids(msgs, "ep1")
        ids = [tc["id"] for m in out if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
        self.assertEqual(len(set(ids)), 3)
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9]{9}", i) for i in ids))
        self.assertEqual([m["tool_call_id"] for m in out if m["role"] == "tool"], ids)
        self.assertNotIn("id", msgs[2]["tool_calls"][0])  # the stored row keeps no ids
        self.assertEqual(make_id("ep1", 0), ids[0])  # deterministic

    def test_canonical_args(self):
        self.assertEqual(C.canonical_args('{"a": "\\u00e9"}'), ('{"a": "é"}', True))
        self.assertEqual(C.canonical_args("{bad"), ("{bad", False))

    def test_replay_backend_exhausts_to_final(self):
        b = ReplayBackend([assistant_message("", [("bash", {"command": "pwd"})]), assistant_message("done", [])])
        t1 = b.complete([], [], seed=0, episode_id="e")
        self.assertEqual(t1.tool_calls[0].name, "bash")
        self.assertEqual(b.complete([], [], seed=0, episode_id="e").content, "done")
        self.assertEqual(b.complete([], [], seed=0, episode_id="e").finish_reason, "replay_exhausted")


class FakeVLLM(http.server.BaseHTTPRequestHandler):
    """Answers like vLLM with the mistral tool parser; records each request; rejects bad ids like mistral-common."""

    requests: list = []
    overflow_once = False

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send(200, {"data": [{"id": "devstral"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVLLM.requests.append(body)
        for m in body["messages"]:
            for tc in m.get("tool_calls") or []:
                if not re.fullmatch(r"[A-Za-z0-9]{9}", tc.get("id", "")):
                    return self._send(400, {"error": "Tool call id was %r" % tc.get("id")})
        if FakeVLLM.overflow_once and body["max_tokens"] > 1024:
            FakeVLLM.overflow_once = False
            return self._send(400, {"error": "This model's maximum context length is 32768 tokens"})
        n_assist = sum(m["role"] == "assistant" for m in body["messages"])
        if n_assist == 0:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "chatcmpl-tool-very-long-id",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command":"echo caf\\u00e9"}'},
                    }
                ],
            }
        else:
            msg = {"role": "assistant", "content": "All done."}
        self._send(
            200,
            {
                "choices": [{"message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )


class TestOpenAIBackend(unittest.TestCase):
    def setUp(self):
        FakeVLLM.requests = []
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()

    def test_episode_against_fake_server(self):
        b = OpenAIBackend(self.url + "/v1", "devstral", temperature=0.15, top_p=1.0, max_tokens=4096)
        b.check_server()
        t = EvalTask("val", "module", "bwameme/index", (), "write a module", "test")
        with tempfile.TemporaryDirectory() as d:
            ep = run_episode(t, b, 0, Path(d), run_name="t", scratch=Path(d))
            self.assertEqual(ep.status, "final")
            msgs = ep.row["messages"]
            self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "tool", "assistant"])
            self.assertEqual(msgs[0]["content"], C.system_prompt())
            args = msgs[2]["tool_calls"][0]["function"]["arguments"]
            self.assertEqual(args, '{"command": "echo café"}')  # canonical, ensure_ascii=False
            self.assertNotIn("id", msgs[2]["tool_calls"][0])  # rows carry no ids
            self.assertEqual(msgs[2]["content"], "")  # content always a string
            self.assertIn("café", msgs[3]["content"])
            second = FakeVLLM.requests[1]
            self.assertEqual(second["messages"][0]["role"], "system")
            self.assertEqual(second["tools"][0]["type"], "function")
            self.assertEqual(second["messages"][3]["tool_call_id"], second["messages"][2]["tool_calls"][0]["id"])
            self.assertEqual(second["temperature"], 0.15)
            self.assertIn("seed", second)
            self.assertEqual(ep.row["meta"]["assistant_turns"], 2)
            self.assertTrue((ep.dir / "row.json").is_file())

    def test_overflow_halves_max_tokens(self):
        FakeVLLM.overflow_once = True
        b = OpenAIBackend(self.url, "devstral", temperature=0.15, top_p=1.0, max_tokens=8192)
        turn = b.complete(
            [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [], seed=1, episode_id="e"
        )
        self.assertEqual(turn.tool_calls[0].name, "bash")
        self.assertEqual([r["max_tokens"] for r in FakeVLLM.requests], [8192, 4096])

    def test_refuses_history_without_system(self):
        b = OpenAIBackend(self.url, "devstral", temperature=0.15, top_p=1.0, max_tokens=10)
        with self.assertRaises(Exception):
            b.complete([{"role": "user", "content": "u"}], [], seed=1, episode_id="e")


class TestTasks(unittest.TestCase):
    def test_default_val_tasks(self):
        split = load_split()
        ts = val_tasks(allow_placeholder=True)
        for w in split["workflows"]["val"]:
            kinds = sorted(t.kind for t in ts if t.item == w)
            self.assertEqual(kinds[:2], ["pipeline_hidden", "pipeline_registry"], w)
            self.assertIn(len(kinds), (3, 4), w)
        self.assertEqual(sorted(t.item for t in ts if t.kind == "module"), sorted(split["modules"]["val"]))
        self.assertEqual(len({t.task_id for t in ts}), len(ts))

    def test_requests_dir(self):
        split = load_split()
        mod, wf = split["modules"]["val"][0], split["workflows"]["val"][0]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "module__%s.txt" % mod.replace("/", "__")).write_text("REQ module")
            Path(d, "pipeline_hidden__%s__k1.txt" % wf).write_text("REQ pipe")
            ts = val_tasks(requests=Path(d), allow_placeholder=True)
            by = {t.task_id: t for t in ts}
            self.assertEqual(by["module:%s:k0" % mod].request, "REQ module")
            self.assertEqual(by["pipeline_hidden:%s:k1+%s" % (wf, split["hideable"][wf][0])].request, "REQ pipe")


class TestParsers(unittest.TestCase):
    def test_interface_reader_matches_index(self):
        import workspace as agent_ws

        entries = agent_ws._load(C.INDEX)
        for p in ("samtools/dict", "gatk4/filtermutectcalls", "bwameme/index"):
            text = (C.CORPUS / agent_ws.MODULES_REL / p / "main.nf").read_text()
            got = S.process_interface(text, entries[p]["name"])
            self.assertEqual(got["input"], entries[p]["input"])
            self.assertEqual(got["output"], entries[p]["output"])

    def test_includes_resolve(self):
        text = "include { A } from '../../nf-core/samtools/sort'\ninclude { B } from '../x/y/main.nf'\n"
        self.assertEqual(
            S.includes(text, "modules/local/wf/main.nf"), ["modules/nf-core/samtools/sort", "modules/local/x/y"]
        )


def _rec(kind, item, k, seed, score, *, outcome=None, diag=None, scorable=True, status="final", turns=5):
    hidden = "+".join("h%d" % i for i in range(k))
    return {
        "task_id": "%s:%s:k%d%s" % (kind, item, k, ("+" + hidden) if hidden else ""),
        "kind": kind,
        "item": item,
        "k": k,
        "seed": seed,
        "scorable": scorable,
        "score": score if scorable else None,
        "correct": (score > 0) if scorable else None,
        "full_pass": score == 100,
        "status": status,
        "turns": turns,
        "outcome": outcome or ("match" if score > 0 else "differ"),
        "diagnostics": diag or {},
    }


class TestReport(unittest.TestCase):
    """The five scores of plan section 13.1 (report.py) on synthetic score records."""

    DATES = {
        ("family", "newtool"): "2026-01-05",
        ("family", "oldtool"): "2020-01-01",
        ("subworkflow", "wf_new"): "2026-02-01",
        ("subworkflow", "wf_old"): "2021-01-01",
    }

    def records(self):
        R = []
        for sd in (0, 1, 2):
            R += [
                _rec("module", "newtool", 0, sd, 100),  # correct on every seed
                _rec("module", "oldtool", 0, sd, 80 if sd else 0, outcome=None if sd else "no_run"),
                _rec("workflow", "wf_new", 0, sd, 100),
                _rec("workflow", "wf_old", 0, sd, 50),
                _rec("workflow", "wf_new", 2, sd, 0, diag={"tests/h0": False, "tests/h1": True}),
                _rec("workflow", "wf_old", 2, sd, 0, diag={"tests/h0": True}, status="budget"),
                _rec("pipeline_registry", "wf_new", 0, sd, 90),
                _rec("pipeline_hidden", "wf_new", 1, sd, 70, status="context_overflow"),
            ]
        R.append(_rec("pipeline_hidden", "wf_old", 1, 0, 0, scorable=False))
        return R

    def test_grouping_and_rates(self):
        r = R_.five_scores(self.records(), self.DATES)["scores"]
        self.assertEqual(
            {n: v["tasks"] for n, v in r.items()},
            {"module": 2, "workflow_retrieve": 2, "workflow_write": 2, "pipeline_retrieve": 1, "pipeline_write": 2},
        )
        m = r["module"]
        self.assertEqual(m["mean"], round((300 + 160) / 6, 4))
        self.assertEqual(m["per_seed"], {0: 50.0, 1: 90.0, 2: 90.0})
        self.assertEqual(m["seeds"]["range"], [50.0, 90.0])
        self.assertEqual(m["outcomes"], {"no_run": 1, "differ": 0, "match": 5})
        self.assertEqual(m["stub_run_rate"], round(5 / 6, 4))
        self.assertEqual(m["pass_k"], {"k": 3, "tasks": 2, "rate": 0.5})  # oldtool fails seed 0
        self.assertEqual(m["post_release"], {"tasks": 1, "mean": 100.0})
        self.assertEqual(m["older"]["tasks"], 1)
        self.assertEqual(r["workflow_write"]["budget_hits"], 3)
        self.assertEqual(r["pipeline_write"]["context_overflows"], 3)
        self.assertEqual(r["pipeline_write"]["unscorable"], ["pipeline_hidden:wf_old:k1+h0"])
        self.assertEqual(r["pipeline_write"]["mean"], 70.0)  # unscorable never counted

    def test_gaps_and_diagnosis(self):
        r = R_.five_scores(self.records(), self.DATES)
        self.assertEqual(r["gaps"]["workflow"], -75.0)  # 0 - mean(100, 50)
        self.assertEqual(r["gaps"]["pipeline"], -20.0)  # 70 - 90 (unscorable not counted)
        self.assertEqual(
            r["scores"]["workflow_write"]["hidden_module_diagnosis"],
            {"failed": 6, "module_error": 3, "wiring_or_publishing_error": 3},
        )

    def test_old_records_get_an_outcome(self):
        self.assertEqual(R_.outcome({"scorable": True, "correct": False, "why": "run failed: x"}), "no_run")
        self.assertEqual(R_.outcome({"scorable": True, "correct": False, "why": "emitted records differ"}), "differ")
        self.assertEqual(R_.outcome({"scorable": True, "correct": True}), "match")
        self.assertIsNone(R_.outcome({"scorable": False}))

    def test_bootstrap(self):
        base = self.records()
        tuned = [{**s, "score": min(100, s["score"] + 10)} if s.get("scorable") else s for s in base]
        a = R_.bootstrap_compare(base, tuned, resamples=2000)
        self.assertEqual(a, R_.bootstrap_compare(base, tuned, resamples=2000))  # fixed seed: same interval
        wr = a["scores"]["workflow_retrieve"]
        self.assertEqual(wr["difference"], 5.0)  # +10 on wf_old, +0 on wf_new (100)
        self.assertLessEqual(wr["ci95"][0], 5.0)
        self.assertGreaterEqual(wr["ci95"][1], 5.0)
        self.assertEqual(a["scores"]["pipeline_write"]["tasks"], 1)
        same = R_.bootstrap_compare(base, base, resamples=500)
        self.assertTrue(all(v["ci95"] == [0.0, 0.0] for v in same["scores"].values()))

    def test_real_post_release_table(self):
        dates = R_.load_dates()
        self.assertTrue(R_.post_release("workflow", "bam_applybqsr", dates))
        self.assertFalse(R_.post_release("workflow", "bam_methyldackel", dates))


class TestTolerantGateUnits(unittest.TestCase):
    """The v10 output gate (`compare_tolerant`) on synthetic references: no Nextflow needed."""

    MODULE = (
        "process FOO {\n    input:\n    record(id: String)\n\n    output:\n    record(\n        id: id,\n"
        '        bam: file("${id}.bam"),\n        bai: file("*.bai", optional: true),\n'
        '        dir: file("out", type: \'dir\', optional: true),\n    )\n\n    script:\n    """\n    foo\n'
        '    """\n\n    stub:\n    """\n    touch ${id}.bam\n    """\n}\n'
    )
    # gold prints `bai=null` for `a` and `bai=b.bai` for `b`; `min` removes b's; `max` creates a's
    REF = {
        "ok": True,
        "lines": ["id=a bam=a.bam bai=null", "id=b bam=b.bam bai=b.bai"],
        "variants": {
            "min": {"ok": True, "lines": ["id=a bam=a.bam bai=null", "id=b bam=b.bam bai=null"]},
            "max": {"ok": True, "lines": ["id=a bam=a.bam bai=OPT.bai", "id=b bam=b.bam bai=b.bai"]},
        },
    }

    def got(self, *lines):
        return {"ok": True, "lines": sorted(lines), "files": {}}

    def test_line_tokens_keep_lists(self):
        self.assertEqual(S.line_tokens("x: id=a f=[p, q] n=null"), ["x:", "id=a", "f=[p, q]", "n=null"])

    def test_stub_variants(self):
        mn, n = S.stub_variant(self.MODULE, "min")
        self.assertEqual(n, 1)
        self.assertIn('rm -rf *.bai\n    rm -rf out\n    """', mn)
        self.assertIn("touch ${id}.bam", mn)
        mx, _ = S.stub_variant(self.MODULE, "max")
        self.assertIn(
            'ls -d *.bai 2>/dev/null | grep -q . || { mkdir -p "\\$(dirname OPT.bai)" && touch OPT.bai; }', mx
        )
        self.assertIn("ls -d out 2>/dev/null | grep -q . || { mkdir -p out; }", mx)
        self.assertNotIn("rm -rf", S.stub_variant(self.MODULE.replace("optional: true", "optional: false"), "min")[0])

    def test_gold_and_optional_choices_pass(self):
        for lines in (
            ("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=b.bai"),  # gold
            ("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=null"),  # optional left out
            ("id=a bam=a.bam bai=a.bam.bai", "id=b bam=b.bam bai=b.bai"),
        ):  # optional added
            self.assertTrue(S.compare_tolerant("tests/foo", self.REF, self.got(*lines))["pass"], lines)

    def test_required_and_records_stay_strict(self):
        for lines in (
            ("id=a bam=a.bam bai=null", "id=b bam=x.bam bai=b.bai"),  # required name differs
            ("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=other.bai"),  # gold's optional renamed
            ("id=a bam=a.bam bai=null",),  # a record missing
            ("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=b.bai", "id=b bam=b.bam bai=b.bai"),
            ("id=a bam=a.bam bai=null", "id=c bam=b.bam bai=b.bai"),  # wrong id
            ("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=b.bai x=1"),
        ):  # extra field
            r = S.compare_tolerant("tests/foo", self.REF, self.got(*lines))
            self.assertFalse(r["pass"], lines)
            self.assertTrue(r["why"], lines)

    def test_failed_min_variant_gives_no_absence_tolerance(self):
        ref = json.loads(json.dumps(self.REF))
        ref["variants"]["min"] = {"ok": False, "lines": []}
        r = S.compare_tolerant("tests/foo", ref, self.got("id=a bam=a.bam bai=null", "id=b bam=b.bam bai=null"))
        self.assertFalse(r["pass"])

    def test_pipeline_rule(self):
        ref = {
            "ok": True,
            "files": {"r/a.bam": "h1", "r/a.bai": "h2", "r/sheet.csv": "h3"},
            "unstable_files": [],
            "stub_files": ["r/a.bam", "r/a.bai"],
            "variants": {
                "min": {"ok": True, "files": {"r/a.bam": "h1", "r/sheet.csv": "h3"}},
                "max": {
                    "ok": True,
                    "files": {"r/a.bam": "h1", "r/a.bai": "h2", "r/OPT.csi": "h0", "r/sheet.csv": "h3"},
                },
            },
        }
        ok = [
            {"r/a.bam": "h1", "r/a.bai": "h2", "r/sheet.csv": "h3"},  # gold
            {"r/a.bam": "h1", "r/sheet.csv": "h3"},  # optional left out
            {"r/a.bam": "h1", "r/a.bai": "h2", "r/a.bam.csi": "h9", "r/sheet.csv": "h3"},  # optional added
            {"r/a.bam": "zz", "r/a.bai": "h2", "r/sheet.csv": "h3"},
        ]  # other placeholder content
        bad = [
            {"r/a.bai": "h2", "r/sheet.csv": "h3"},  # required missing
            {"r/a.bam": "h1", "r/sheet.csv": "h3", "r/b.txt": "h4"},  # unexpected file
            {"r/a.bam": "h1", "r/sheet.csv": "zz"},
        ]  # workflow-made content differs
        for files in ok:
            self.assertTrue(S.compare_tolerant("pipeline", ref, {"ok": True, "files": files})["pass"], files)
        for files in bad:
            self.assertFalse(S.compare_tolerant("pipeline", ref, {"ok": True, "files": files})["pass"], files)


class TestGlobNames(unittest.TestCase):
    """The tolerant gate's name rule: in the test of a module the model writes, a field gold declares with a glob
    name takes other file names that fit it; ids, counts (unless "one or more"), shapes and other fields stay strict."""

    MODULE = (
        "process BAR {\n    input:\n    record(id: String)\n\n    output:\n    record(\n        id: id,\n"
        '        report: file("${id}.report.txt"),\n        table: file("*.tsv"),\n'
        '        plots: files("*.{pdf,png}"),\n        parts: files("${id}/*.part.gz"),\n'
        '        dup: files("${id}/dupradar/*"),\n        any: file("*"),\n'
        '        extra: file("${id}.bai", optional: true),\n    )\n\n    stub:\n    """\n    touch x\n    """\n}\n'
    )
    REQUEST = (
        "Outputs\n- `table`: one `*.tsv`\n- `plots`: one or more `*.{pdf,png}` plots\n"
        "- `parts`: two `<id>/*.part.gz` files\n- `dup`: everything under `<id>/dupradar/`\n"
    )
    GOLD = (
        "id=a report=a.report.txt table=a_stats.tsv plots=[a.matrix.png, a.mbias.pdf] "
        "parts=[a.1.part.gz, a.2.part.gz] dup=[a_dup.txt] any=a.out"
    )
    PASS = {
        "file renamed": ("table=a_stats.tsv", "table=t.tsv"),
        "files fewer, one or more": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=[a.pdf]"),
        "files more, one or more": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=[x.png, y.pdf, z.pdf]"),
        "files renamed, same count": ("parts=[a.1.part.gz, a.2.part.gz]", "parts=[x.part.gz, y.part.gz]"),
    }
    FAIL = {
        "wrong extension": ("table=a_stats.tsv", "table=a_stats.csv"),
        "one name off": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=[a.pdf, a.txt]"),
        "files empty": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=[]"),
        "files null": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=null"),
        "files count without one or more": ("parts=[a.1.part.gz, a.2.part.gz]", "parts=[x.part.gz]"),
        "bare wildcard in a folder": ("dup=[a_dup.txt]", "dup=[other.txt]"),
        "bare wildcard": ("any=a.out", "any=b.out"),
        "list in a file field": ("table=a_stats.tsv", "table=[t.tsv]"),
        "two names in a file field": ("table=a_stats.tsv", "table=[s.tsv, t.tsv]"),
        "one name in a files field": ("plots=[a.matrix.png, a.mbias.pdf]", "plots=a.pdf"),
        "file absent": ("table=a_stats.tsv", "table=null"),
        "id changed": ("id=a", "id=b"),
        "non-glob name changed": ("report=a.report.txt", "report=b.report.txt"),
        "field renamed": ("table=a_stats.tsv", "tsv=t.tsv"),
    }

    def ref(self):
        return {"ok": True, "lines": [self.GOLD], "variants": {}, "glob_outputs": S.glob_outputs(self.MODULE)}

    def run_of(self, old, new):
        assert old in self.GOLD, old
        return {"ok": True, "lines": [self.GOLD.replace(old, new)], "files": {}}

    def test_glob_fields_from_the_declaration(self):
        self.assertEqual(
            S.glob_outputs(self.MODULE),
            {"table": ["file", "*.tsv"], "plots": ["files", "*.{pdf,png}"], "parts": ["files", "*.part.gz"]},
        )
        pats = S.name_patterns({"r": ["files", "${prefix}.{cds,pep}*.gz"]}, "- `r`: one or more files")["r"]
        self.assertEqual(pats, {"kind": "files", "patterns": ["*.cds*.gz", "*.pep*.gz"], "one_or_more": True})

    def test_names_that_fit_pass_and_are_reported(self):
        ref = self.ref()
        r = S.compare_tolerant("tests/bar", ref, self.run_of("id=a", "id=a"), self.REQUEST)
        self.assertTrue(r["pass"])
        self.assertEqual(r["matched_by_pattern"], [])
        for label, (old, new) in self.PASS.items():
            r = S.compare_tolerant("tests/bar", ref, self.run_of(old, new), self.REQUEST)
            self.assertTrue(r["pass"], (label, r["why"]))
            self.assertEqual(r["matched_by_pattern"], [old.split("=")[0]], label)

    def test_unused_when_the_match_holds_without_it(self):
        # two records with one id: the first-fit matching would cross-pair gold's own lines by pattern
        ref = {**self.ref(), "lines": ["id=a table=a_x.tsv", "id=a table=a_y.tsv"]}
        r = S.compare_tolerant("tests/bar", ref, {"ok": True, "lines": list(ref["lines"]), "files": {}}, self.REQUEST)
        self.assertTrue(r["pass"])
        self.assertEqual((r["matched_by_pattern"], r["tolerated"]), ([], []))

    def test_everything_else_stays_strict(self):
        ref = self.ref()
        for label, (old, new) in self.FAIL.items():
            r = S.compare_tolerant("tests/bar", ref, self.run_of(old, new), self.REQUEST)
            self.assertFalse(r["pass"], label)

    def test_count_is_free_only_when_the_request_says_one_or_more(self):
        old, new = self.PASS["files fewer, one or more"]
        r = S.compare_tolerant(
            "tests/bar", self.ref(), self.run_of(old, new), self.REQUEST.replace("one or more", "two")
        )
        self.assertFalse(r["pass"])

    def test_only_in_module_tests(self):
        ref = {k: v for k, v in self.ref().items() if k != "glob_outputs"}  # a workflow test: no glob fields
        for label, (old, new) in self.PASS.items():
            self.assertFalse(S.compare_tolerant("tests/bar", ref, self.run_of(old, new), self.REQUEST)["pass"], label)

    def test_strict_gate_fails_every_renamed_name(self):
        for label, (old, new) in {**self.PASS, **self.FAIL}.items():
            r = S.compare("tests/bar", self.ref(), self.run_of(old, new), "strict", self.REQUEST)
            self.assertFalse(r["pass"], label)


# ----------------------------------------------------------------------------- replay tests (real tools)


def _sub(files: dict, path: str, old: str, new: str, count: int = 1) -> dict:
    files = dict(files)
    assert old in files[path], (path, old)
    files[path] = files[path].replace(old, new, count)
    return files


def mutations() -> list[tuple[str, str, dict, str]]:
    """(task id, label, files, expectation)."""
    wf = gold_for(task(WF))
    reg = gold_for(task(PIPE_REG))
    mod = gold_for(task(MOD))
    hid = gold_for(task(PIPE_HID))
    out = [
        (WF, "gold", wf, "full"),
        (PIPE_REG, "gold", reg, "full"),
        (PIPE_HID, "gold", hid, "full"),
        (MOD, "gold", mod, "full"),
    ]
    # missing output: the dict join is dropped, so emitted records lack `dict`
    out.append((WF, "missing_output", _sub(wf, WF_FILE, "\n        .join(ch_dict, by: 'id')", ""), "zero"))
    # missing output in a pipeline: nothing is published
    out.append(
        (
            PIPE_REG,
            "missing_published",
            _sub(reg, "main.nf", "samples = samples\n", "samples = samples.filter { r -> false }\n"),
            "zero",
        )
    )
    # wrong output location in a pipeline: published under another directory
    out.append(
        (PIPE_REG, "wrong_publish_path", _sub(reg, "main.nf", '"samples/${r.id}"', '"clusters/${r.id}"'), "zero")
    )
    # wrong include path
    out.append(
        (
            WF,
            "wrong_include",
            _sub(wf, WF_FILE, "'../../nf-core/samtools/faidx'", "'../../nf-core/samtools/fqidx'"),
            "zero",
        )
    )
    # extra process defined in the workflow file (outputs unchanged)
    extra = (
        "process EXTRA_COPY {\n    input:\n    record(id: String, f: Path)\n\n    output:\n"
        '    record(id: id, out: file("copy.txt"))\n\n    script:\n    """\n    cp ${f} copy.txt\n    """\n\n'
        '    stub:\n    """\n    touch copy.txt\n    """\n}\n\n'
    )
    out.append(
        (WF, "extra_process", _sub(wf, WF_FILE, "record FastaSample {", extra + "record FastaSample {"), "reuse")
    )
    # lint error (a syntax error)
    out.append(
        (
            WF,
            "lint_error",
            _sub(
                wf,
                WF_FILE,
                "get_sizes: true, samtools_faidx_args: args.samtools_faidx_args)",
                "get_sizes: true, samtools_faidx_args: args.samtools_faidx_args",
            ),
            "zero",
        )
    )
    # lint warning only (an unused variable)
    out.append(
        (WF, "lint_warning", _sub(wf, WF_FILE, "    main:\n", "    main:\n    def unused_value = 1\n"), "lint_warning")
    )
    # wrong record field: the written hidden module emits `dictionary` instead of `dict`, so the workflow's
    # emitted records lose `dict`
    out.append(
        (WF, "wrong_output_field", _sub(wf, DICT_FILE, 'dict: file("*.dict")', 'dictionary: file("*.dict")'), "zero")
    )
    # wrong record field in a written hidden module, wired consistently (outputs unchanged)
    bad = _sub(wf, DICT_FILE, "        fasta: Path,\n", "        reference: Path,\n")
    bad = _sub(bad, DICT_FILE, "${fasta}", "${reference}", count=10)
    bad = _sub(
        bad,
        WF_FILE,
        "record(id: r.id, fasta: r.output, samtools_dict_args",
        "record(id: r.id, reference: r.output, samtools_dict_args",
    )
    out.append((WF, "module_input_field", bad, "interface"))
    # module task: an output field renamed
    mfile = "modules/local/bwameme/index/main.nf"
    first_out = re.search(r"output:\s*record\(\s*id: id,\s*(\w+):", mod[mfile]).group(1)
    out.append((MOD, "module_output_field", _sub(mod, mfile, "%s: file(" % first_out, "renamed: file("), "zero"))
    # convention: versions.yml in a module stub (outputs unchanged)
    out.append(
        (
            WF,
            "convention_versions",
            _sub(wf, DICT_FILE, "touch ${fasta}.dict", "touch ${fasta}.dict versions.yml"),
            "convention",
        )
    )
    # pipeline_registry: rewrites the registry workflow under modules/local instead of including it
    local = gold_for(task("pipeline_hidden:snpclustering:k0"))
    local = {p: t for p, t in local.items() if not p.startswith("tests/")}
    out.append((PIPE_REG, "rewrites_registry_workflow", local, "reuse"))
    # edits to provided files and to the registry are discarded
    tamper = dict(reg)
    tamper["params.yaml"] = "vcf: nothing.csv\n"
    tamper["modules/nf-core/snpclustering/main.nf"] = "broken\n"
    out.append((PIPE_REG, "tamper_provided_and_registry", tamper, "full"))
    return out


@unittest.skipUnless(HAVE_NF, "set NF_26107, JAVA_HOME and NXF_HOME (or AGENT_ENV_SH) first")
class TestReplayScoring(unittest.TestCase):
    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="eval-test-"))
        refs = cls.tmp / "refs"

        def one(case):
            tid, label, files, expect = case
            t = task(tid)
            r = row(t, files, label)
            ep = run_episode(
                t, ReplayBackend(r["messages"], label), 0, cls.tmp / label / t.safe_id, run_name="test", scratch=cls.tmp
            )
            sc = S.score_episode(t, ep.dir, refs_dir=refs, scratch=cls.tmp)
            return (tid, label), (ep, sc, expect)

        with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("EVAL_TEST_JOBS", "6"))) as ex:
            cls.results = dict(ex.map(one, mutations()))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def get(self, tid, label):
        return self.results[(tid, label)]

    def test_gold_full_marks(self):
        for tid in (WF, PIPE_REG, PIPE_HID, MOD):
            ep, sc, _ = self.get(tid, "gold")
            self.assertEqual(ep.status, "final", tid)
            self.assertEqual(sc["score"], 100, (tid, sc.get("why"), sc.get("points")))
            self.assertEqual(ep.row["meta"]["stats"]["tool_errors"], 0, tid)
            # every tool result the model would see in the replay: lint and stub runs pass
            for m in ep.row["messages"]:
                if m["role"] == "tool" and m["content"].startswith("exit code"):
                    self.assertTrue(m["content"].startswith("exit code 0"), (tid, m["content"][:500]))

    def test_zero_credit_mutations(self):
        for (tid, label), (ep, sc, expect) in self.results.items():
            if expect != "zero":
                continue
            self.assertTrue(sc["scorable"], label)
            self.assertFalse(sc["correct"], label)
            self.assertEqual(sc["score"], 0, label)
            self.assertTrue(sc["why"], label)

    def test_missing_and_unexpected_reported(self):
        _, sc, _ = self.get(PIPE_REG, "missing_published")
        self.assertTrue(sc["runs"]["pipeline"]["missing"])
        _, sc, _ = self.get(PIPE_REG, "wrong_publish_path")
        self.assertTrue(sc["runs"]["pipeline"]["missing"] and sc["runs"]["pipeline"]["unexpected"])

    def test_lint_error_is_seen_by_lint(self):
        _, sc, _ = self.get(WF, "lint_error")
        self.assertGreater(sc["lint"]["errors"], 0)

    def test_lint_warning_costs_5(self):
        _, sc, _ = self.get(WF, "lint_warning")
        self.assertTrue(sc["correct"])
        self.assertEqual(sc["lint"]["errors"], 0)
        self.assertGreater(sc["lint"]["warnings"], 0)
        self.assertEqual(sc["points"]["lint_warnings"], 0)
        self.assertEqual(sc["score"], 95)

    def test_extra_process_costs_reuse(self):
        _, sc, _ = self.get(WF, "extra_process")
        self.assertTrue(sc["correct"])
        self.assertIn(WF_FILE, sc["reuse"]["process_in_workflow_files"])
        self.assertEqual(sc["reuse"]["unneeded_processes"], ["EXTRA_COPY"])
        self.assertEqual(sc["points"]["reuse"], 3)
        self.assertLess(sc["score"], 100)

    def test_module_input_field_costs_interface(self):
        _, sc, _ = self.get(WF, "module_input_field")
        self.assertTrue(sc["correct"])
        self.assertFalse(sc["interface"]["modules"]["samtools/dict"]["match"])
        self.assertTrue(sc["interface"]["modules"]["htslib/bgziptabix"]["match"])
        self.assertEqual(sc["points"]["interface"], 5)
        self.assertEqual(sc["score"], 95)

    def test_convention_failure(self):
        _, sc, _ = self.get(WF, "convention_versions")
        self.assertTrue(sc["correct"])
        self.assertEqual(sc["convention"]["files"][DICT_FILE]["fails"], ["versions"])
        self.assertEqual(sc["points"]["convention"], 10)

    def test_registry_rewrite_costs_reuse(self):
        _, sc, _ = self.get(PIPE_REG, "rewrites_registry_workflow")
        self.assertTrue(sc["correct"])
        self.assertEqual(sc["reuse"]["include_share"], 0)
        self.assertEqual(sc["reuse"]["rewritten_registry_workflows"], ["SNPCLUSTERING"])
        self.assertEqual(sc["points"]["reuse"], 4)

    def test_tampering_is_discarded(self):
        ep, sc, _ = self.get(PIPE_REG, "tamper_provided_and_registry")
        self.assertEqual(sc["score"], 100)
        self.assertEqual(sc["provided_edits"], ["params.yaml"])
        self.assertEqual(ep.row["meta"]["registry_edits"], ["modules/nf-core/snpclustering/main.nf"])


FASTDUP = "module:fastdup:k0"
VCLUST = "pipeline_hidden:fasta_vclust_prefilter_align_cluster:k1+vclust/align"
METHYL = "pipeline_hidden:bam_methyldackel:k1+methyldackel/extract"


def tolerant_cases() -> list[tuple[str, str, dict, bool]]:
    """(task id, label, files, passes the tolerant gate). Gold edited in one optional or required stub line."""
    fd, fdf = gold_for(task(FASTDUP)), "modules/local/fastdup/main.nf"
    vc, vcf = gold_for(task(VCLUST)), "modules/local/vclust/align/main.nf"
    me, mef = gold_for(task(METHYL)), "modules/local/methyldackel/extract/main.nf"
    return [
        (FASTDUP, "gold", fd, True),
        (FASTDUP, "optional_dropped", _sub(fd, fdf, '? "touch ${prefix}.csi"', '? ""'), True),
        (
            FASTDUP,
            "optional_added",
            _sub(
                fd,
                fdf,
                "    touch ${prefix}.metrics.txt\n",
                "    touch ${prefix}.metrics.txt\n    touch ${prefix}.bam.bai\n",
            ),
            True,
        ),
        (FASTDUP, "required_dropped", _sub(fd, fdf, "    touch ${prefix}.metrics.txt\n", ""), False),
        # gold declares `bam: file("*.bam")`: a required name renamed within its glob passes
        (FASTDUP, "required_renamed", _sub(fd, fdf, "    touch ${prefix}.bam\n", "    touch other.bam\n"), True),
        (VCLUST, "gold", vc, True),
        (VCLUST, "optional_dropped", _sub(vc, vcf, "    touch ${prefix}.aln.tsv\n", ""), True),
        (
            VCLUST,
            "placeholder_content",
            _sub(vc, vcf, "    touch ${prefix}.ids.tsv\n", "    echo placeholder > ${prefix}.ids.tsv\n"),
            True,
        ),
        (VCLUST, "required_dropped", _sub(vc, vcf, "    touch ${prefix}.ids.tsv\n", ""), False),
        (METHYL, "gold", me, True),
        (
            METHYL,
            "optional_added",
            _sub(
                me,
                mef,
                "    touch ${bam.baseName}_CpG.${out_extension}\n",
                "    touch ${bam.baseName}_CpG.${out_extension}\n    touch ${bam.baseName}_CpG.bedGraph\n",
            ),
            True,
        ),
    ]


@unittest.skipUnless(HAVE_NF, "set NF_26107, JAVA_HOME and NXF_HOME (or AGENT_ENV_SH) first")
class TestTolerantGateReplay(unittest.TestCase):
    """The v10 gate on real stub runs: optional placeholders dropped or added pass, required ones dropped fail, and
    a required one renamed within gold's glob passes. Each case is also scored by the strict gate, which fails every
    edit."""

    results: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="eval-tol-"))

        def one(case):
            tid, label, files, expect = case
            t = task(tid)
            d = cls.tmp / ("%s-%s" % (t.safe_id, label)) / "files"
            S.write_gold_with_modes(files, d)
            got = {
                g: S.score_val(t, d, [], refs_dir=cls.tmp / "refs", scratch=cls.tmp, gate=g)
                for g in ("tolerant", "strict")
            }
            return (tid, label), (got, expect)

        cases = tolerant_cases()
        # build each task's gold reference once before the parallel runs
        for tid in {c[0] for c in cases}:
            S.gold_reference(task(tid), cls.tmp / "refs", cls.tmp)
        with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("EVAL_TEST_JOBS", "6"))) as ex:
            cls.results = dict(ex.map(one, cases))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_tolerant_verdicts(self):
        for (tid, label), (got, expect) in self.results.items():
            sc = got["tolerant"]
            self.assertTrue(sc["scorable"], (tid, label))
            self.assertEqual(sc["correct"], expect, (tid, label, sc.get("why")))
            self.assertEqual(sc["score"], 100 if expect else 0, (tid, label, sc.get("why"), sc.get("points")))

    def test_strict_gate_unchanged(self):
        for (tid, label), (got, _) in self.results.items():
            self.assertEqual(got["strict"]["correct"], label == "gold", (tid, label, got["strict"].get("why")))

    def test_tolerance_is_reported(self):
        got, _ = self.results[(VCLUST, "optional_dropped")]
        self.assertEqual(
            got["tolerant"]["runs"]["pipeline"]["optional_missing"],
            ["clusters/test/test.aln.tsv", "clusters/test2/test2.aln.tsv"],
        )
        got, _ = self.results[(METHYL, "optional_added")]
        self.assertEqual(
            got["tolerant"]["runs"]["pipeline"]["optional_extra"],
            ["methylation/test/t_CpG.bedGraph", "methylation/test2/t_CpG.bedGraph"],
        )
        got, _ = self.results[(VCLUST, "placeholder_content")]
        self.assertIn("clusters/test/test.ids.tsv", got["tolerant"]["runs"]["pipeline"]["content_not_compared"])
        got, _ = self.results[(FASTDUP, "required_renamed")]
        self.assertEqual(got["tolerant"]["runs"]["tests/fastdup"]["matched_by_pattern"], ["bam"])


class TestPromptRules(unittest.TestCase):
    """The system-prompt rules scored in the convention tier (12-10)."""

    GOOD = (
        'nextflow.enable.types = true\n\nprocess FOO {\n    conda "${moduleDir}/environment.yml"\n\n    input:\n'
        "    record(id: String, foo_args: String?)\n\n    script:\n    def args = foo_args ?: ''\n"
        '    def ext = \'txt\'\n    """\n    foo $args > ${id}.${ext}\n    """\n}\n'
    )

    def test_good_module_passes(self):
        self.assertEqual(S.prompt_rule_fails(self.GOOD), [])

    def test_each_rule(self):
        cases = {
            "task-ext": self.GOOD.replace("foo_args ?: ''", "task.ext.args ?: ''"),
            "topic": self.GOOD.replace(
                "    script:", "    topic:\n    file(\"versions.yml\") >> 'versions'\n\n    script:"
            ),
            "when": self.GOOD.replace("    script:", "    when:\n    task.cpus > 1\n\n    script:"),
            "conda-and-container": self.GOOD.replace(
                'environment.yml"', 'environment.yml"\n    container "quay.io/x:1"'
            ),
        }
        for rule, text in cases.items():
            self.assertIn(rule, S.prompt_rule_fails(text), rule)
        self.assertIn("task-ext", S.prompt_rule_fails(self.GOOD.replace("    conda", "    ext args: '-x'\n    conda")))

    def test_comments_ignored(self):
        self.assertEqual(
            S.prompt_rule_fails(self.GOOD.replace("    script:", "    // def args = task.ext.args ?: ''\n    script:")),
            [],
        )

    def test_container_in_another_process_is_fine(self):
        two = self.GOOD + self.GOOD.split("\n\n", 1)[1].replace("FOO", "BAR").replace(
            'conda "${moduleDir}/environment.yml"', 'container "quay.io/x:1"'
        )
        self.assertEqual(S.prompt_rule_fails(two), [])

    def test_corpus_never_trips(self):
        typed = C.CORPUS / "data" / "nf-core-typed"
        files = list((typed / "modules" / "nf-core").glob("**/main.nf")) + list((typed / "pipelines").glob("*/main.nf"))
        self.assertGreater(len(files), 2000)
        bad = {str(f): S.prompt_rule_fails(f.read_text(errors="replace")) for f in files}
        self.assertEqual({k: v for k, v in bad.items() if v}, {})


if __name__ == "__main__":
    unittest.main()
