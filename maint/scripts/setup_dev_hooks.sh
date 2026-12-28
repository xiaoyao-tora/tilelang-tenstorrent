#!/usr/bin/env bash
# Install the hooks configured for this checkout, or inspect them without changes.
set -euo pipefail

if (( $# > 1 )) || [[ $# == 1 && $1 != --check ]]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ ! -e .git ]]; then
    echo "Run this script from a Git checkout of TileLang." >&2
    exit 1
fi
if git config --get core.hooksPath >/dev/null; then
    echo "A custom core.hooksPath is active. Check it with git config --show-origin --get core.hooksPath." >&2
    exit 1
fi

if ! python -m pre_commit --version; then
    echo "Activate the development environment and run python -m pip install -r requirements-dev.txt." >&2
    exit 1
fi
python -m pre_commit validate-config

if [[ $# == 0 ]]; then
    # Fetch hook environments before changing any existing Git hooks.
    python -m pre_commit install-hooks
    python -m pre_commit install
fi

for hook in pre-commit pre-push; do
    path=$(git rev-parse --git-path "hooks/$hook")
    if [[ ! -x "$path" ]] || ! grep -Fq -- "--hook-type=$hook" "$path"; then
        echo "Missing or invalid $hook at $path. Run maint/scripts/setup_dev_hooks.sh to install both hooks." >&2
        exit 1
    fi
    echo "Verified $hook at $path"
done
