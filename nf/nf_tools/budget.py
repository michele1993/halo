"""Budget report: estimated Modal spend (from the cost the launcher writes into every W&B run) and the Modal apps
still running. Modal's own billing API needs a Team plan, so this is our estimate; the Usage page of the workspace
is the authoritative number, and the workspace budget is the hard stop."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
from collections import defaultdict
from datetime import UTC, datetime, timedelta

from nf_tools import settings as S


def _wandb_costs() -> tuple[float, float, dict[str, float]]:
    import wandb

    runs = wandb.Api().runs(f"{S.WANDB_ENTITY}/{S.WANDB_PROJECT}", filters={"summary_metrics.cost/usd_est": {"$gt": 0}})
    since = datetime.now(UTC) - timedelta(hours=24)
    total = last_24h = 0.0
    by_person: dict[str, float] = defaultdict(float)
    for run in runs:
        usd = float(run.summary.get("cost/usd_est", 0) or 0)
        total += usd
        created = datetime.fromisoformat(run.created_at.replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        if created >= since:
            last_24h += usd
        by_person[run.name.split("-")[2] if run.name.count("-") >= 2 else "?"] += usd
    return total, last_24h, dict(by_person)


def _running_apps() -> list[dict]:
    out = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, check=True).stdout
    apps = json.loads(out or "[]")
    return [a for a in apps if str(a.get("State", a.get("state", ""))).lower() in {"deployed", "ephemeral", "running"}]


def report(post_to_slack: bool = False) -> str:
    lines = ["*Halo budget check*"]
    try:
        total, day, by_person = _wandb_costs()
        pct = 100 * total / S.MODAL_BUDGET_USD
        lines.append(
            f"Modal spend (estimate): ${total:,.0f} of ${S.MODAL_BUDGET_USD:,.0f} ({pct:.0f}%), last 24 h ${day:,.0f}"
        )
        lines.append("By person: " + ", ".join(f"{k} ${v:,.0f}" for k, v in sorted(by_person.items())))
        if pct >= 80:
            lines.append(":warning: over 80% of the pooled Modal credits")
    except Exception as exc:  # noqa: BLE001 - a report must not crash on one source
        lines.append(f"Could not read W&B costs: {exc}")
    try:
        apps = _running_apps()
        if apps:
            lines.append(f"{len(apps)} Modal app(s) still running:")
            lines += [
                f"  - {a.get('Description', a.get('description', '?'))} ({a.get('App ID', a.get('app_id', ''))})"
                for a in apps
            ]
        else:
            lines.append("No Modal apps running.")
    except Exception as exc:  # noqa: BLE001 - a report must not crash on one source
        lines.append(f"Could not list Modal apps: {exc}")

    text = "\n".join(lines)
    print(text)
    webhook = os.environ.get("NF_SLACK_WEBHOOK_URL")
    if post_to_slack and webhook:
        req = urllib.request.Request(
            webhook, data=json.dumps({"text": text}).encode(), headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=10)
    return text
