#!/usr/bin/env python3
"""Fetch the corpus subset the eval reads into nf/eval/corpus/ (standard library only).

The subset is the files of the typed nf-core corpus, at the snapshot in corpus_pin.json, that the scorer
reads: the typed nf-core modules and pipelines and the stub-run harnesses, with their licence files. No code
of the eval: the checkers it runs are in checkers/. It is one tarball in the HF dataset named in corpus_pin.json, fetched at a pinned
revision and checked against its sha256. While the dataset is private, set HF_TOKEN (via `op run`); once it is
public, no token is needed.

    python3 -I nf/eval/fetch_corpus.py                 # into nf/eval/corpus/
    python3 -I nf/eval/fetch_corpus.py --dest DIR      # elsewhere; then NF_SFT_CORPUS=DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = json.loads((HERE / "corpus_pin.json").read_text())
TOP = "nf-eval-corpus"  # the tarball's top folder
MARKER = ".nf-eval-corpus.sha256"


def url() -> str:
    return "https://huggingface.co/datasets/%s/resolve/%s/%s" % (PIN["hf_dataset"], PIN["hf_revision"], PIN["file"])


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """HF redirects to a CDN with a signed URL: the token goes to huggingface.co only (as curl and huggingface_hub do)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def download(dest: Path) -> None:
    req = urllib.request.Request(url())
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    h = hashlib.sha256()
    opener = urllib.request.build_opener(_DropAuthOnRedirect)
    with opener.open(req, timeout=300) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 16):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != PIN["sha256"]:
        raise SystemExit("sha256 mismatch for %s: got %s, pinned %s" % (PIN["file"], h.hexdigest(), PIN["sha256"]))


def fetch(dest: Path) -> Path:
    marker = dest / MARKER
    if marker.is_file() and marker.read_text().strip() == PIN["sha256"]:
        print("corpus already at %s (%s)" % (dest, PIN["commit"]))
        return dest
    if not PIN.get("hf_revision"):
        raise SystemExit("corpus_pin.json has no hf_revision yet")
    if dest.is_symlink() or dest.is_file():
        raise SystemExit("%s exists and is not a fetched corpus: remove it first" % dest)
    if dest.exists():
        shutil.rmtree(dest)
    with tempfile.TemporaryDirectory(prefix="nf-eval-corpus-", dir=dest.parent) as tmp:
        tgz = Path(tmp) / PIN["file"]
        print("fetching", url(), flush=True)
        download(tgz)
        with tarfile.open(tgz) as t:
            t.extractall(tmp, filter="data")
        (Path(tmp) / TOP).rename(dest)
    marker.write_text(PIN["sha256"] + "\n")
    print("corpus %s at %s" % (PIN["commit"], dest))
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", type=Path, default=HERE / "corpus")
    a = ap.parse_args(argv)
    fetch(a.dest.resolve() if not a.dest.is_symlink() else a.dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
