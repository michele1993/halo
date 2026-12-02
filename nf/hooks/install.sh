#!/usr/bin/env bash
# Installs the team pre-push hook into this clone. Leaves Halo's own pre-commit setup (.pre-commit-config.yaml)
# alone: it only writes .git/hooks/pre-push.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
hooks=$(git -C "$root" rev-parse --git-path hooks)
case "$hooks" in /*) ;; *) hooks="$root/$hooks" ;; esac
mkdir -p "$hooks"
if [ -e "$hooks/pre-push" ] && ! grep -q "Team pre-push guard" "$hooks/pre-push"; then
  echo "A different pre-push hook exists at $hooks/pre-push; not overwriting it." >&2
  exit 1
fi
cp "$root/nf/hooks/pre-push" "$hooks/pre-push"
chmod +x "$hooks/pre-push"
echo "Installed $hooks/pre-push"
command -v gitleaks >/dev/null 2>&1 || echo "Tip: brew install gitleaks, so pushes are also scanned for secrets."
