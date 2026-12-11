"""Tests for tools.py, vibe_tools/ and nextflow_tools.py.

Run:  python3 -I -m unittest discover -s nf/eval/agent_env/tests

The Nextflow tests need Nextflow 26.10.7 (NF_26107, or AGENT_ENV_SH) and the pinned corpus
(NF_SFT_CORPUS, default nf/eval/corpus/);
they are skipped when either is missing. The corpus is only read: modules are copied into scratch.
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

AGENT_ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_ENV))

import nextflow_tools  # noqa: E402
import tools  # noqa: E402
from vibe_tools import DISPLAY_ROOT  # noqa: E402

PROMPT_V10 = AGENT_ENV.parent / "data" / "system_prompt_v10.txt"
CORPUS = Path(os.environ.get("NF_SFT_CORPUS", AGENT_ENV.parent / "corpus")).expanduser()
TYPED = CORPUS / "data" / "nf-core-typed"


class FakeWorkspace:
    """The Workspace protocol: a root and search_modules."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.queries: list[tuple] = []

    def search_modules(self, query: str, limit: int | None = None) -> str:
        if not query.strip():
            raise ValueError("empty query")
        self.queries.append((query, limit))
        return f"1 hit for {query!r}"


def nextflow_available() -> bool:
    try:
        return Path(nextflow_tools.toolchain()["NF_26107"]).exists()
    except Exception:
        return False


class ScratchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="agent-env-test-"))
        self.root = self.tmp / "ws"
        self.root.mkdir()
        self.ws = FakeWorkspace(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, name, **args):
        return tools.run_tool(name, args, self.ws)

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return p


# ----------------------------------------------------------------------------- schemas

# Output of pydantic's model_json_schema() (titles removed, as Vibe does) for Vibe v1.0.6's args models.
PYDANTIC_PARAMETERS = {
    "bash": '{"properties": {"command": {"type": "string"}, "timeout": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null, "description": "Override the default command timeout."}}, "required": ["command"], "type": "object"}',
    "grep": '{"properties": {"pattern": {"type": "string"}, "path": {"default": ".", "type": "string"}, "max_matches": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null, "description": "Override the default maximum number of matches."}, "use_default_ignore": {"default": true, "description": "Whether to respect .gitignore and .ignore files.", "type": "boolean"}}, "required": ["pattern"], "type": "object"}',
    "read_file": '{"properties": {"path": {"type": "string"}, "offset": {"default": 0, "description": "Line number to start reading from (0-indexed, inclusive).", "type": "integer"}, "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": null, "description": "Maximum number of lines to read."}}, "required": ["path"], "type": "object"}',
    "search_replace": '{"properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"], "type": "object"}',
    "write_file": '{"properties": {"path": {"type": "string"}, "content": {"type": "string"}, "overwrite": {"default": false, "description": "Must be set to true to overwrite an existing file.", "type": "boolean"}}, "required": ["path", "content"], "type": "object"}',
}
VIBE_DESCRIPTIONS = {
    "bash": "Run a one-off bash command and capture its output.",
    "grep": "Recursively search files for a regex pattern using ripgrep (rg) or grep. Respects .gitignore and .codeignore files by default when using ripgrep.",
    "read_file": "Read a UTF-8 file, returning content from a specific line range. Reading is capped by a byte limit for safety.",
    "search_replace": "Replace sections of files using SEARCH/REPLACE blocks. Supports fuzzy matching and detailed error reporting. Format: <<<<<<< SEARCH\\n[text]\\n=======\\n[replacement]\\n>>>>>>> REPLACE",
    "write_file": "Create or overwrite a UTF-8 file. Fails if file exists unless 'overwrite=True'.",
}


class TestSchemas(unittest.TestCase):
    def test_eight_tools_sorted(self):
        names = [s["function"]["name"] for s in tools.TOOL_SCHEMAS]
        self.assertEqual(
            names,
            [
                "bash",
                "grep",
                "nextflow_lint",
                "nextflow_run",
                "read_file",
                "search_modules",
                "search_replace",
                "write_file",
            ],
        )
        for s in tools.TOOL_SCHEMAS:
            self.assertEqual(list(s), ["type", "function"])
            self.assertEqual(list(s["function"]), ["name", "description", "parameters"])

    def test_vibe_schemas_exact(self):
        by_name = {s["function"]["name"]: s["function"] for s in tools.TOOL_SCHEMAS}
        for name, params in PYDANTIC_PARAMETERS.items():
            self.assertEqual(json.dumps(by_name[name]["parameters"]), params, name)
            self.assertEqual(by_name[name]["description"], VIBE_DESCRIPTIONS[name], name)

    def test_search_modules_from_registry(self):
        import registry

        self.assertFalse(tools.SEARCH_MODULES_PLACEHOLDER)
        self.assertIn(registry.SEARCH_MODULES_SCHEMA, tools.TOOL_SCHEMAS)

    def test_argument_names_match_prompt_v7(self):
        """Every argument the v7 guides name exists in the schema (and the other way round for ours)."""
        props = {s["function"]["name"]: set(s["function"]["parameters"]["properties"]) for s in tools.TOOL_SCHEMAS}
        self.assertEqual(props["nextflow_lint"], {"paths"})
        self.assertEqual(props["nextflow_run"], {"args", "cwd"})
        self.assertEqual(props["search_modules"], {"query", "limit"})
        self.assertEqual(props["write_file"], {"path", "content", "overwrite"})
        self.assertEqual(props["search_replace"], {"file_path", "content"})
        self.assertLessEqual({"path", "offset", "limit"}, props["read_file"])
        self.assertLessEqual({"pattern", "path"}, props["grep"])

    def test_arguments_json_canonical(self):
        """The row builder's assertion holds for the schemas' own JSON."""
        for s in tools.TOOL_SCHEMAS:
            text = json.dumps(s, ensure_ascii=False)
            self.assertEqual(text, json.dumps(json.loads(text), ensure_ascii=False))


# ----------------------------------------------------------------------------- dispatcher and validation


class TestDispatcher(ScratchCase):
    def test_unknown_tool(self):
        self.assertEqual(
            self.call("list_files", path="."), "<tool_error>list_files: Unknown tool 'list_files'</tool_error>"
        )

    def test_missing_argument(self):
        self.assertEqual(
            self.call("read_file"),
            "<tool_error>read_file: Invalid arguments: 1 validation error for ReadFileArgs\npath\n"
            "  Field required [type=missing, input_value={}, input_type=dict]\n"
            "    For further information visit https://errors.pydantic.dev/2.12/v/missing</tool_error>",
        )

    def test_two_errors_and_types(self):
        out = tools.run_tool("write_file", {"content": 3}, self.ws)
        self.assertEqual(
            out,
            "<tool_error>write_file: Invalid arguments: 2 validation errors for WriteFileArgs\npath\n"
            "  Field required [type=missing, input_value={'content': 3}, input_type=dict]\n"
            "    For further information visit https://errors.pydantic.dev/2.12/v/missing\ncontent\n"
            "  Input should be a valid string [type=string_type, input_value=3, input_type=int]\n"
            "    For further information visit https://errors.pydantic.dev/2.12/v/string_type</tool_error>",
        )

    def test_lax_coercion_like_pydantic(self):
        self.write("a.txt", "".join(f"{i}\n" for i in range(1, 11)))
        self.assertIn("content: 3\n4\n", self.call("read_file", path="a.txt", offset="2", limit=2.0))
        out = self.call("read_file", path="a.txt", offset="ten")
        self.assertIn(
            "Input should be a valid integer, unable to parse string as an integer "
            "[type=int_parsing, input_value='ten', input_type=str]",
            out,
        )
        out = self.call("read_file", path="a.txt", offset=1.5)
        self.assertIn("got a number with a fractional part [type=int_from_float", out)
        out = self.call("write_file", path="b.txt", content="x", overwrite="maybe")
        self.assertIn("Input should be a valid boolean, unable to interpret input [type=bool_parsing", out)
        self.assertIn("file_existed: False", self.call("write_file", path="b.txt", content="x", overwrite="no"))
        long = "y" * 60
        out = self.call("read_file", path="a.txt", limit=long)
        self.assertIn("input_value='yyyyyyyyyyyyyyyyyyyyyyyy...yyyyyyyyyyyyyyyyyyyyyyy'", out)

    def test_list_and_model_errors(self):
        out = self.call("nextflow_lint", paths="main.nf")
        self.assertEqual(
            out,
            "<tool_error>nextflow_lint: Invalid arguments: 1 validation error for NextflowLintArgs\npaths\n"
            "  Input should be a valid list [type=list_type, input_value='main.nf', input_type=str]\n"
            "    For further information visit https://errors.pydantic.dev/2.12/v/list_type</tool_error>",
        )
        out = tools.run_tool("nextflow_lint", {"paths": ["a", 3]}, self.ws)
        self.assertIn(
            "paths.1\n  Input should be a valid string [type=string_type, input_value=3, input_type=int]", out
        )
        out = tools.run_tool("bash", ["ls"], self.ws)
        self.assertIn(
            "1 validation error for BashArgs\n  Input should be a valid dictionary or instance of BashArgs "
            "[type=model_type, input_value=['ls'], input_type=list]",
            out,
        )

    def test_json_string_arguments(self):
        self.write("a.txt", "hello\n")
        self.assertIn("content: hello", tools.run_tool("read_file", '{"path": "a.txt"}', self.ws))
        self.assertIn("Field required", tools.run_tool("read_file", "{not json", self.ws))

    def test_extra_arguments_ignored(self):
        self.write("a.txt", "hello\n")
        self.assertIn("content: hello", self.call("read_file", path="a.txt", encoding="latin-1"))

    def test_search_modules(self):
        self.assertEqual(self.call("search_modules", query="samtools sort", limit=3), "1 hit for 'samtools sort'")
        self.assertEqual(self.ws.queries, [("samtools sort", 3)])
        self.assertEqual(self.call("search_modules", query=" "), "Error: ValueError: empty query")

    def test_never_raises(self):
        class Broken(FakeWorkspace):
            def search_modules(self, query, limit=None):
                raise RuntimeError("index missing")

        out = tools.run_tool("search_modules", {"query": "x"}, Broken(self.root))
        self.assertEqual(out, "Error: RuntimeError: index missing")
        for name in tools.TOOL_NAMES:
            for bad in (
                None,
                5,
                "x",
                {
                    "path": None,
                    "paths": None,
                    "args": None,
                    "query": None,
                    "command": None,
                    "pattern": None,
                    "file_path": None,
                    "content": None,
                },
            ):
                self.assertIsInstance(tools.run_tool(name, bad, self.ws), str)

    def test_real_root_never_shown(self):
        out = self.call("bash", command="pwd; echo $HOME; ls /workspace")
        self.assertTrue(out.startswith(f"stdout: {DISPLAY_ROOT}\n{DISPLAY_ROOT}\n"), out)
        self.assertNotIn(str(self.tmp), out)


# ----------------------------------------------------------------------------- read_file


class TestReadFile(ScratchCase):
    def setUp(self):
        super().setUp()
        self.write("big.txt", "".join(f"line {i}\n" for i in range(1, 301)))

    def test_whole_file(self):
        self.write("a.nf", "one\ntwo\n")
        self.assertEqual(
            self.call("read_file", path="a.nf"),
            f"path: {DISPLAY_ROOT}/a.nf\ncontent: one\ntwo\n\nlines_read: 2\nwas_truncated: False",
        )

    def test_offset_is_zero_based_lines_to_skip(self):
        out = self.call("read_file", path="big.txt", offset=99, limit=101)  # sed -n '100,200p'
        self.assertIn("content: line 100\n", out)
        self.assertIn("line 200\n\nlines_read: 101\n", out)
        self.assertNotIn("line 99\n", out)
        self.assertNotIn("line 201", out)
        out = self.call("read_file", path="big.txt", offset=0, limit=1)
        self.assertIn("content: line 1\n\nlines_read: 1", out)

    def test_offset_past_end(self):
        self.assertIn(
            "content: \nlines_read: 0\nwas_truncated: False", self.call("read_file", path="big.txt", offset=1000)
        )

    def test_byte_cap_truncates(self):
        self.write("huge.txt", ("x" * 99 + "\n") * 1000)  # 100,000 bytes
        out = self.call("read_file", path="huge.txt")
        self.assertIn("lines_read: 640\nwas_truncated: True", out)

    def test_errors(self):
        self.assertEqual(
            self.call("read_file", path=" "), "<tool_error>read_file failed: Path cannot be empty</tool_error>"
        )
        self.assertEqual(
            self.call("read_file", path="big.txt", offset=-1),
            "<tool_error>read_file failed: Offset cannot be negative</tool_error>",
        )
        self.assertEqual(
            self.call("read_file", path="big.txt", limit=0),
            "<tool_error>read_file failed: Limit, if provided, must be a positive number</tool_error>",
        )
        self.assertEqual(
            self.call("read_file", path="nope.nf"),
            f"<tool_error>read_file failed: File not found at: {DISPLAY_ROOT}/nope.nf</tool_error>",
        )
        (self.root / "d").mkdir()
        self.assertEqual(
            self.call("read_file", path="d"),
            f"<tool_error>read_file failed: Path is a directory, not a file: {DISPLAY_ROOT}/d</tool_error>",
        )

    def test_outside_workspace(self):
        for p in ("../secret.txt", "/etc/passwd", "~/.ssh/id_rsa", "a/../../x"):
            out = self.call("read_file", path=p)
            self.assertIn("Security error: Cannot read path", out, p)
            self.assertIn(f"outside of the project directory '{DISPLAY_ROOT}'", out)
        self.assertIn("content: line 1", self.call("read_file", path=f"{DISPLAY_ROOT}/big.txt", limit=1))


# ----------------------------------------------------------------------------- write_file


class TestWriteFile(ScratchCase):
    def test_create_and_parents(self):
        out = self.call("write_file", path="tests/x/main.nf", content="é\n")
        self.assertEqual(
            out, f"path: {DISPLAY_ROOT}/tests/x/main.nf\nbytes_written: 3\nfile_existed: False\ncontent: é\n"
        )
        self.assertEqual((self.root / "tests/x/main.nf").read_text(), "é\n")

    def test_exists_and_overwrite(self):
        self.write("a.txt", "old")
        self.assertEqual(
            self.call("write_file", path="a.txt", content="new"),
            f"<tool_error>write_file failed: File '{DISPLAY_ROOT}/a.txt' exists. Set overwrite=True to replace.</tool_error>",
        )
        self.assertIn("file_existed: True", self.call("write_file", path="./a.txt", content="new", overwrite=True))
        self.assertEqual((self.root / "a.txt").read_text(), "new")

    def test_outside_and_limits(self):
        self.assertEqual(
            self.call("write_file", path="../x.txt", content="x"),
            "<tool_error>write_file failed: Cannot write outside project directory: /x.txt</tool_error>",
        )
        self.assertFalse((self.tmp / "x.txt").exists())
        self.assertEqual(
            self.call("write_file", path="a.txt", content="x" * 64_001),
            "<tool_error>write_file failed: Content exceeds 64000 bytes limit</tool_error>",
        )

    def test_symlink_out_refused(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        os.symlink(outside, self.root / "link")
        out = self.call("write_file", path="link/x.txt", content="x")
        self.assertIn("Cannot write outside project directory", out)
        self.assertFalse((outside / "x.txt").exists())


# ----------------------------------------------------------------------------- search_replace

SR = "<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE"


class TestSearchReplace(ScratchCase):
    def setUp(self):
        super().setUp()
        self.f = self.write("main.nf", 'process A {\n    script:\n    """\n    tool \\\n        --x\n    """\n}\n')

    def test_replace(self):
        content = SR.format("    tool \\\n        --x", "    tool \\\n        --y")
        out = self.call("search_replace", file_path="main.nf", content=content)
        self.assertEqual(
            out, f"file: {DISPLAY_ROOT}/main.nf\nblocks_applied: 1\nlines_changed: 0\ncontent: {content}\nwarnings: []"
        )
        self.assertIn("--y", self.f.read_text())

    def test_blocks_in_order_and_fenced(self):
        content = (
            "```\n"
            + SR.format("process A {", "process B {")
            + "\n```\n\n```\n"
            + SR.format("process B {", "process C {\n    // c")
            + "\n```"
        )
        out = self.call("search_replace", file_path="main.nf", content=content)
        self.assertIn("blocks_applied: 2\nlines_changed: 1\n", out)
        self.assertTrue(self.f.read_text().startswith("process C {\n    // c\n"))

    def test_duplicate_is_a_warning_not_an_error(self):
        self.write("d.txt", "x\nx\n")
        out = self.call("search_replace", file_path="d.txt", content=SR.format("x", "y"))
        self.assertIn(
            "warnings: ['Search text in block 1 appears 2 times in the file. Only the first occurrence "
            "will be replaced. Consider making your search pattern more specific to avoid unintended changes.']",
            out,
        )
        self.assertEqual((self.root / "d.txt").read_text(), "y\nx\n")

    def test_not_found_message(self):
        out = self.call("search_replace", file_path="main.nf", content=SR.format("    tool \\\n        --z", "q"))
        self.assertTrue(
            out.startswith(
                "<tool_error>search_replace failed: SEARCH/REPLACE blocks failed:\n"
                f"SEARCH/REPLACE block 1 failed: Search text not found in {DISPLAY_ROOT}/main.nf\n"
                "Search text was:\n'    tool \\\\\\n        --z'\nContext analysis:\n\n"
                "Potential match area around line 4:\n"
            ),
            out,
        )
        # Vibe builds the diff with lineterm='', so its header lines run together: kept as Vibe prints it
        self.assertIn(
            "Closest fuzzy match (similarity 95.5%) at lines 4–5:\n```diff\n--- SEARCH+++ CLOSEST MATCH"
            + "=" * 67
            + "\n@@ -1,2 +1,2 @@     tool \\\n-        --z\n+        --x\n```\n",
            out,
        )
        self.assertTrue(out.endswith("4. Check for typos or case sensitivity issues</tool_error>"))

    def test_errors(self):
        self.assertEqual(
            self.call("search_replace", file_path="main.nf", content="  "),
            "<tool_error>search_replace failed: Empty content provided</tool_error>",
        )
        self.assertEqual(
            self.call("search_replace", file_path="nope.nf", content="x"),
            f"<tool_error>search_replace failed: File does not exist: {DISPLAY_ROOT}/nope.nf</tool_error>",
        )
        self.assertIn(
            "No valid SEARCH/REPLACE blocks found in content.\nExpected format:\n<<<<<<< SEARCH\n",
            self.call("search_replace", file_path="main.nf", content="replace foo with bar"),
        )
        self.assertIn(
            "Cannot edit outside project directory", self.call("search_replace", file_path="/etc/hosts", content="x")
        )


# ----------------------------------------------------------------------------- grep


class TestGrep(ScratchCase):
    def setUp(self):
        super().setUp()
        self.write("main.nf", 'include { SAMTOOLS_SORT } from "./modules/nf-core/samtools/sort"\n')
        self.write("modules/nf-core/samtools/sort/main.nf", "process SAMTOOLS_SORT {\n    samtools sort\n}\n")
        self.write("modules/local/b/main.nf", "SAMTOOLS_SORT(x)\nsamtools_sort_args\n")
        self.write("work/ab/123/.command.sh", "SAMTOOLS_SORT\n")
        self.write(".nextflow/history", "SAMTOOLS_SORT\n")
        self.write(".hidden.nf", "SAMTOOLS_SORT\n")
        self.write("tests/x/work/y.nf", "SAMTOOLS_SORT\n")
        (self.root / "bin.dat").write_bytes(b"SAMTOOLS_SORT\x00\n")

    def test_ripgrep_format_sorted(self):
        out = self.call("grep", pattern="SAMTOOLS_SORT")
        self.assertEqual(
            out,
            'matches: ./main.nf:1:include { SAMTOOLS_SORT } from "./modules/nf-core/samtools/sort"\n'
            "./modules/local/b/main.nf:1:SAMTOOLS_SORT(x)\n"
            "./modules/nf-core/samtools/sort/main.nf:1:process SAMTOOLS_SORT {\n"
            "match_count: 3\nwas_truncated: False",
        )

    def test_paths(self):
        self.assertIn(
            "matches: modules/local/b/main.nf:1:", self.call("grep", pattern="SAMTOOLS_SORT", path="modules/")
        )
        self.assertIn(
            "matches: 1:process SAMTOOLS_SORT {",
            self.call("grep", pattern="SAMTOOLS_SORT", path="modules/nf-core/samtools/sort/main.nf"),
        )
        self.assertIn(
            f"matches: {DISPLAY_ROOT}/modules/", self.call("grep", pattern="SAMTOOLS", path=f"{DISPLAY_ROOT}/modules")
        )

    def test_smart_case(self):
        self.assertIn("match_count: 5", self.call("grep", pattern="samtools.sort"))  # lower case: insensitive
        self.assertIn("match_count: 1", self.call("grep", pattern="samtools sort"))
        self.assertIn("match_count: 0", self.call("grep", pattern="Samtools sort"))  # upper case: sensitive
        self.assertIn("match_count: 4", self.call("grep", pattern=r"samtools_sor\B"))  # `\B` is not upper case

    def test_truncation(self):
        out = self.call("grep", pattern="SAMTOOLS_SORT", max_matches=2)
        self.assertTrue(out.endswith("match_count: 2\nwas_truncated: True"))

    def test_errors(self):
        self.assertEqual(
            self.call("grep", pattern=" "), "<tool_error>grep failed: Empty search pattern provided.</tool_error>"
        )
        self.assertEqual(
            self.call("grep", pattern="x", path="nope"),
            "<tool_error>grep failed: Path does not exist: nope</tool_error>",
        )
        self.assertIn("grep error: rg: regex parse error:", self.call("grep", pattern="("))
        self.assertIn("Security error: Cannot search path", self.call("grep", pattern="x", path=".."))


# ----------------------------------------------------------------------------- bash


class TestBash(ScratchCase):
    def test_success(self):
        self.assertEqual(
            self.call("bash", command="echo hi; echo err >&2"), "stdout: hi\n\nstderr: err\n\nreturncode: 0"
        )

    def test_failure(self):
        self.assertEqual(
            self.call("bash", command="echo out; echo bad >&2; exit 2"),
            "<tool_error>bash failed: Command failed: 'echo out; echo bad >&2; exit 2'\nReturn code: 2\n"
            "Stderr: bad\n\nStdout: out</tool_error>",
        )

    def test_timeout(self):
        self.assertEqual(
            self.call("bash", command="sleep 5", timeout=1),
            "<tool_error>bash failed: Command timed out after 1s: 'sleep 5'</tool_error>",
        )

    def test_clean_environment(self):
        out = self.call("bash", command="env")
        for leaked in ("CLAUDECODE", "AI_AGENT", "NF_26107", "TOKEN"):
            self.assertNotIn(leaked, out)
        self.assertIn("NO_COLOR=1", out)

    def test_output_cap(self):
        out = self.call("bash", command="printf '%020000d' 0")
        self.assertEqual(len(out.split("\n")[0]), len("stdout: ") + 16_000)


# ----------------------------------------------------------------------------- normalisation (no Nextflow)


class TestNormalise(unittest.TestCase):
    ERR_A = (
        "N E X T F L O W  ~  version 26.10.7\nLaunching `main.nf` [peaceful_turing] - revision: f9c5ce5d5f\n"
        "[20/f646a1] Submitted process > WF:SORT (b)\n[5e/707810] Submitted process > WF:SORT (a)\n"
        "[1e/0731a4] Submitted process > WF:INDEX (a)\nERROR ~ Error executing process > 'WF:INDEX (a)'\n\n"
        "Command output:\n  out1\n\nCommand error:\n  out1\n  err1\n\nWork dir:\n"
        "  /tmp/nextflow/work/1e/0731a4c372df1c5242064a42f821be\n\nTip: when you have fixed the problem ...\n\n"
        " -- Check '/tmp/nextflow/nextflow.log' file for details\nWARN: Killing running tasks (2)\n"
    )
    ERR_B = (
        "N E X T F L O W  ~  version 26.10.7\nLaunching `main.nf` [sad_curie] - revision: f9c5ce5d5f\n"
        "[aa/111111] Submitted process > WF:SORT (a)\n[bb/222222] Submitted process > WF:INDEX (a)\n"
        "[cc/333333] Submitted process > WF:SORT (b)\nERROR ~ Error executing process > 'WF:INDEX (a)'\n\n"
        "Command output:\n  out1\n\nCommand error:\n  err1\n  out1\n\nWork dir:\n"
        "  /tmp/nextflow/work/bb/2222220000000000000000000000ff\n\nTip: view the complete command output ...\n\n"
        " -- Check '/tmp/nextflow/nextflow.log' file for details\n"
    )

    def test_two_timings_same_text(self):
        order = {"WF:SORT": 0, "WF:INDEX": 1}
        a = nextflow_tools.normalise_run_output("x=2\nx=1\n", self.ERR_A, order=order)
        b = nextflow_tools.normalise_run_output("x=1\nx=2\n", self.ERR_B, order=order)
        self.assertEqual(a, b)
        self.assertIn("Launching `main.nf` [nf_run] - revision: f9c5ce5d5f\n", a)
        self.assertNotIn("Tip:", a)
        self.assertNotIn("Killing", a)
        idx = nextflow_tools._fake_hash("WF:INDEX (a)")
        self.assertIn(f"[{idx[:2]}/{idx[2:8]}] Submitted process > WF:INDEX (a)", a)
        self.assertIn(f"/tmp/nextflow/work/{idx[:2]}/{idx[2:]}", a)
        lines = a.split("\n")
        self.assertLess(
            lines.index(next(x for x in lines if x.endswith("WF:SORT (b)"))),
            lines.index(next(x for x in lines if x.endswith("WF:INDEX (a)"))),
        )
        self.assertIn("x=1\nx=2\nERROR ~", a)
        self.assertIn("Command error:\n  err1\n  out1\n", a)

    def test_outputs_block_kept(self):
        out = "\nOutputs:\n\n  /tmp/nextflow/results\n\n  samples:\n    - {id: b}\n    - {id: a}\n"
        self.assertEqual(
            nextflow_tools.normalise_run_output(out, ""),
            "\nOutputs:\n\n  /tmp/nextflow/results\n\n  samples:\n    - {id: a}\n    - {id: b}\n",
        )

    def test_file_lists_sorted(self):
        a = "id=x k2d=[taxo.k2d, hash.k2d, opts.k2d] map=null\n\nOutputs:\n\n  db:\n    - {id: x, files: [b/2, a/1]}\n"
        b = "id=x k2d=[hash.k2d, opts.k2d, taxo.k2d] map=null\n\nOutputs:\n\n  db:\n    - {id: x, files: [a/1, b/2]}\n"
        self.assertEqual(nextflow_tools.normalise_run_output(a, ""), nextflow_tools.normalise_run_output(b, ""))
        self.assertIn("k2d=[hash.k2d, opts.k2d, taxo.k2d]", nextflow_tools.normalise_run_output(a, ""))
        # lists of records or nested lists are left as printed
        self.assertEqual(
            nextflow_tools._sort_file_lists("[{id: b}, {id: a}] [[b], [a]]"), "[{id: b}, {id: a}] [[b], [a]]"
        )

    def test_truncation(self):
        text = nextflow_tools._result(0, "a" * 3000 + "b" * 2000, 180)
        self.assertEqual(text, "exit code 0\n[... truncated ...]\n" + "a" * 2000 + "b" * 2000)
        self.assertEqual(nextflow_tools._result(None, "x\n", 180), "timed out after 180s\nx\n")


# ----------------------------------------------------------------------------- Nextflow, end to end


def v7_test_entry() -> str:
    """The worked test entry from the system prompt (v7 and v10 carry it unchanged), verbatim (de-indented)."""
    text = PROMPT_V10.read_text()
    m = re.search(r"`tests/bam_sort_stats_samtools/main.nf`:\n\n  ```groovy\n(.*?)\n  ```", text, re.S)
    return "\n".join(line[2:] for line in m.group(1).split("\n")) + "\n"


def leftovers(root: Path) -> list[str]:
    """Run folders or logs anywhere in the workspace."""
    bad = []
    for d, dirs, files in os.walk(root):
        for name in dirs + files:
            if name in ("work", "results") or name.startswith(".nextflow"):
                bad.append(os.path.relpath(os.path.join(d, name), root))
    return bad


@unittest.skipUnless(nextflow_available() and TYPED.is_dir(), "needs Nextflow 26.10.7 and the corpus")
class TestNextflowEndToEnd(ScratchCase):
    MODULES = [
        "samtools/sort",
        "samtools/index",
        "samtools/stats",
        "samtools/flagstat",
        "samtools/idxstats",
        "bam_stats_samtools",
    ]

    def setUp(self):
        super().setUp()
        src = TYPED / "modules" / "nf-core"
        for m in self.MODULES:
            shutil.copytree(src / m, self.root / "modules" / "nf-core" / m)
        wf = self.root / "modules" / "local" / "bam_sort_stats_samtools"
        shutil.copytree(src / "bam_sort_stats_samtools", wf)
        text = (wf / "main.nf").read_text()
        (wf / "main.nf").write_text(re.sub(r"from '\.\./", "from '../../nf-core/", text))

    def test_write_lint_stub_run(self):
        entry = "tests/bam_sort_stats_samtools"
        out = self.call("write_file", path=f"{entry}/main.nf", content=v7_test_entry())
        self.assertIn("file_existed: False", out)
        for fx in ("test.bam", "genome.fa", "genome.fa.fai"):
            self.assertIn("bytes_written: 1", self.call("write_file", path=f"{entry}/{fx}", content="x"))

        lint = self.call("nextflow_lint", paths=[f"{entry}/main.nf", "modules/local/bam_sort_stats_samtools/main.nf"])
        self.assertTrue(lint.startswith("exit code 0\nLinting Nextflow code..\n"), lint)
        self.assertIn("files had no errors", lint)

        run = self.call("nextflow_run", args="main.nf -stub", cwd=entry)
        self.assertTrue(
            run.startswith(
                "exit code 0\nN E X T F L O W  ~  version 26.10.7\nLaunching `main.nf` [nf_run] - revision: "
            ),
            run,
        )
        self.assertEqual(run.count("Submitted process >"), 10)
        self.assertIn(
            "id=test bam=test.bam index=test.bam.bai stats=test.stats flagstat=test.flagstat "
            "idxstats=test.idxstats\nid=test2 bam=test2.bam",
            run,
        )
        self.assertEqual(leftovers(self.root), [])
        self.assertNotIn(str(self.tmp), run)

        again = self.call("nextflow_run", args="main.nf -stub", cwd=entry)
        self.assertEqual(run, again)

        # all lint (no paths) covers every .nf file in the workspace
        lint_all = self.call("nextflow_lint")
        self.assertTrue(lint_all.startswith("exit code 0\n"), lint_all)
        self.assertEqual(lint_all.count("\nLinting: "), 8)

    def test_lint_errors_and_bad_calls(self):
        self.call("write_file", path="bad.nf", content="workflow {\n    x = channel.of(1).map { it * 2 \n}\n")
        out = self.call("nextflow_lint", paths=["bad.nf"])
        self.assertTrue(out.startswith("exit code 1\n"), out)
        self.assertIn("Error bad.nf:", out)
        self.assertEqual(
            self.call("nextflow_run", args="main.nf -stub", cwd="../elsewhere"),
            "Error: ValueError: cwd is outside the working directory: '../elsewhere'",
        )
        self.assertEqual(
            self.call("nextflow_run", args="main.nf -stub", cwd="tests/none"),
            "Error: FileNotFoundError: cwd is not a directory in the working directory: 'tests/none'",
        )
        self.assertEqual(self.call("nextflow_run", args='main.nf "-stub'), "Error: ValueError: No closing quotation")

    def test_failing_stub_is_deterministic(self):
        self.write(
            "tests/boom/main.nf",
            "nextflow.enable.types = true\n\nprocess BOOM {\n    input:\n    x: String\n    output:\n"
            "    y: Path = file('y.txt')\n    script:\n    \"echo hi\"\n    stub:\n"
            "    \"echo stub out; echo stub err >&2; exit 3\"\n}\n\nworkflow {\n    BOOM(channel.of('a'))\n}\n",
        )
        runs = {self.call("nextflow_run", args="main.nf -stub", cwd="tests/boom") for _ in range(3)}
        self.assertEqual(len(runs), 1, runs)
        out = runs.pop()
        self.assertTrue(out.startswith("exit code 1\n"), out)
        self.assertIn("ERROR ~ Error executing process > 'BOOM (1)'", out)
        self.assertIn("Command error:\n  stub err\n  stub out\n", out)
        self.assertIn("Work dir:\n  /tmp/nextflow/work/", out)
        self.assertEqual(leftovers(self.root), [])


@unittest.skipUnless(nextflow_available() and TYPED.is_dir(), "needs Nextflow 26.10.7 and the corpus")
class TestNextflowPipeline(ScratchCase):
    def test_pipeline_stub_run(self):
        src = TYPED / "pipelines" / "bam_sort_stats_samtools"
        for entry in sorted(os.listdir(src)):
            if entry in ("modules", "results") or entry.startswith(".nextflow") or entry == "work":
                continue
            s = src / entry
            (shutil.copytree if s.is_dir() else shutil.copyfile)(s, self.root / entry)
        shutil.copytree(TYPED / "modules" / "nf-core", self.root / "modules" / "nf-core")  # replaces the symlink
        before = sorted(os.listdir(self.root))
        out = self.call("nextflow_run", args="main.nf -params-file params.yaml -stub")
        self.assertTrue(out.startswith("exit code 0\n"), out)
        self.assertEqual(out.count("Submitted process >"), 5)
        self.assertIn(
            "\nOutputs:\n\n  /tmp/nextflow/results\n\n  samples:\n    - {id: test, bam: samples/test/test.bam", out
        )
        self.assertEqual(sorted(os.listdir(self.root)), before)
        self.assertEqual(leftovers(self.root), [])
        self.assertEqual(out, self.call("nextflow_run", args="main.nf -params-file params.yaml -stub"))


if __name__ == "__main__":
    unittest.main()
