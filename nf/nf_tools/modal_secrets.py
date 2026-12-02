"""Creates (or replaces) the team's Modal secrets from environment variables, so keys never pass through a
command line or a file. Run it under `op run` (see nf/secrets.op.env); variables that are unset are skipped."""

from __future__ import annotations

import os
import subprocess
import tempfile

from nf_tools import settings as S

GROUPS = {
    S.HF_SECRET: ["HF_TOKEN"],
    S.WANDB_SECRET: ["WANDB_API_KEY"],
    S.LLM_SECRET: ["OPENROUTER_API_KEY", "NEBIUS_API_KEY", "OPENAI_API_KEY", "WHITECIRCLE_API_KEY"],
}


def main() -> None:
    for name, keys in GROUPS.items():
        values = {k: os.environ[k] for k in keys if os.environ.get(k)}
        if not values:
            print(f"skip {name}: none of {keys} set")
            continue
        # A private temp dotenv file, deleted on exit, keeps the values out of the process list.
        with tempfile.NamedTemporaryFile("w", suffix=".env", delete=True) as fh:
            os.chmod(fh.name, 0o600)
            fh.write("".join(f"{k}={v}\n" for k, v in values.items()))
            fh.flush()
            subprocess.run(["modal", "secret", "create", "--force", name, "--from-dotenv", fh.name], check=True)
        print(f"set {name}: {sorted(values)}")


if __name__ == "__main__":
    main()
