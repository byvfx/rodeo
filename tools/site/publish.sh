#!/usr/bin/env bash
# Build the docs site and replace the gh-pages branch with it (one commit, so 240 MB of videos never pile up in history).
# GitHub Pages then serves it once the repository's Pages source is set to the gh-pages branch.
set -euo pipefail
cd "$(dirname "$0")/../.."
uv run --no-project -q --with markdown --with pyyaml python -I -X utf8 tools/site/build_site.py
src=$(git rev-parse --short HEAD)
tmp=$(mktemp -d)
cp -r _site/. "$tmp"
cd "$tmp"
git init -q -b gh-pages
git add -A
git commit -q -m "Docs site built from $src"
git push -f "$(git -C "$OLDPWD" remote get-url origin)" gh-pages
rm -rf "$tmp"
