#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git diff --cached --check
while IFS= read -r -d '' file; do
    if git check-ignore --no-index -q -- "$file"; then
        printf 'Ignored staged path: %s\n' "$file" >&2
        exit 1
    fi
    size=$(git cat-file -s ":$file")
    if (( size > 1048576 )); then
        printf 'Staged blob exceeds 1 MiB: %s (%s bytes)\n' "$file" "$size" >&2
        exit 1
    fi
done < <(git diff --cached --name-only --diff-filter=ACMRT -z)
