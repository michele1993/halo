#!/usr/bin/env python3
"""Fetch the eval's Nextflow toolchain without root or installs (standard library only).

Downloads a portable JDK (Temurin) and the self-contained Nextflow launcher at the versions and sha256 pinned in
toolchain_pin.json, unpacks them under --dest, and writes <dest>/env.sh exporting NF_26107, JAVA_HOME and NXF_HOME.
Point the eval at it with AGENT_ENV_SH=<dest>/env.sh. A second call with the same pins reuses what is there.

    python3 -I nf/eval/fetch_toolchain.py                  # into $TMPDIR/nf-eval-toolchain
    python3 -I nf/eval/fetch_toolchain.py --dest DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = json.loads((HERE / "toolchain_pin.json").read_text())
MARKER = ".nf-eval-toolchain.json"


def platform_key() -> str:
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        machine = "arm64" if sys.platform == "darwin" else "aarch64"
    elif machine == "amd64":
        machine = "x86_64"
    return "%s-%s" % ("darwin" if sys.platform == "darwin" else "linux", machine)


def download(url: str, sha256: str, dest: Path) -> None:
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 16):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest() != sha256:
        raise SystemExit("sha256 mismatch for %s: got %s, pinned %s" % (url, h.hexdigest(), sha256))


def java_home(jdk_root: Path) -> Path:
    """The folder holding bin/java inside an unpacked Temurin archive (macOS nests it under Contents/Home)."""
    for cand in (jdk_root, jdk_root / "Contents" / "Home"):
        if (cand / "bin" / "java").is_file():
            return cand
    raise SystemExit("no bin/java under %s" % jdk_root)


def fetch(dest: Path) -> Path:
    key = platform_key()
    jdk = PIN["jdk"]["platforms"].get(key)
    if jdk is None:
        raise SystemExit("no JDK pinned for %s (toolchain_pin.json has %s)" % (key, sorted(PIN["jdk"]["platforms"])))
    want = {"platform": key, "jdk": jdk["sha256"], "nextflow": PIN["nextflow"]["sha256"]}
    marker = dest / MARKER
    if marker.is_file() and json.loads(marker.read_text()) == want:
        print("toolchain already at %s" % dest)
        return dest / "env.sh"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="nf-eval-toolchain-", dir=dest.parent) as tmp:
        tgz = Path(tmp) / "jdk.tar.gz"
        print("fetching", jdk["url"], flush=True)
        download(jdk["url"], jdk["sha256"], tgz)
        with tarfile.open(tgz) as t:
            tops = {m.name.split("/")[0] for m in t.getmembers()}
            if len(tops) != 1:
                raise SystemExit("unexpected JDK archive layout: %s" % sorted(tops))
            t.extractall(tmp, filter="data")
        (Path(tmp) / tops.pop()).rename(dest / "jdk")
    nf = dest / "nextflow"
    print("fetching", PIN["nextflow"]["url"], flush=True)
    download(PIN["nextflow"]["url"], PIN["nextflow"]["sha256"], nf)
    nf.chmod(nf.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    home = java_home(dest / "jdk")
    (dest / "nxf-home").mkdir()
    env_sh = dest / "env.sh"
    env_sh.write_text("export NF_26107=%s\nexport JAVA_HOME=%s\nexport NXF_HOME=%s\n" % (nf, home, dest / "nxf-home"))
    out = subprocess.run(
        [str(nf), "-version"],
        capture_output=True,
        text=True,
        timeout=300,
        env={"PATH": "/usr/bin:/bin", "HOME": str(dest), "JAVA_HOME": str(home), "NXF_HOME": str(dest / "nxf-home")},
    )
    if out.returncode != 0 or PIN["nextflow"]["version"] not in out.stdout:
        raise SystemExit("nextflow -version failed:\n%s%s" % (out.stdout, out.stderr))
    marker.write_text(json.dumps(want) + "\n")
    print("Nextflow %s with %s at %s" % (PIN["nextflow"]["version"], PIN["jdk"]["version"], dest))
    print("AGENT_ENV_SH=%s" % env_sh)
    return env_sh


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    default = Path(os.environ.get("TMPDIR") or tempfile.gettempdir()) / "nf-eval-toolchain"
    ap.add_argument("--dest", type=Path, default=default)
    a = ap.parse_args(argv)
    fetch(a.dest.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
