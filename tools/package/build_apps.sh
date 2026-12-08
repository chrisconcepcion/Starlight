#!/usr/bin/env bash
set -euo pipefail
TOP="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${1:-$HOME/starlight-apps}"
command -v go >/dev/null 2>&1 || { echo "Go is not installed (1.22 or newer): https://go.dev/dl/" >&2; exit 1; }
mkdir -p "$OUT"
( cd "$TOP/apps/launcher" && CGO_ENABLED=0 go build -trimpath -buildvcs=false -o "$OUT/starlight-launcher" . )
sha256sum "$OUT/starlight-launcher"
cat <<EOF

Built into $OUT:
  starlight-launcher   the Launcher   (double-click, or run it; the page opens in a window of its own)

Not in git, on purpose (too big, and banked by hash): the ENGINE PROGRAMS and the MODEL FILES.
  engine programs: copy a ready folder (it holds the programs with their libraries), or lay one out with
    python3 tools/package/make_bundle.py --out DIR --launcher $OUT/starlight-launcher --latest-from <folder of engine programs> --allow-unreleased
  model files: put them in a folder and add it on the Launcher page (Model folders)
  everything about it: README.md
EOF
