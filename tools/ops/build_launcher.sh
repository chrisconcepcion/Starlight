#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Build the Starlight Launcher yourself.  Go only: no model, no tokens, no card.

  bash tools/ops/build_launcher.sh                  build it into ~/starlight-apps/starlight-launcher and print its checksum
  bash tools/ops/build_launcher.sh --pull --install get the newest main first, build, and put it in ~/Desktop/Starlight (the old file is kept beside it as starlight-launcher.previous)

Other switches:  --pull  (first bring this folder to the newest main on GitHub)   --out DIR  (default ~/starlight-apps)
                 --install-dir DIR  (default ~/Desktop/Starlight, where your Launcher and engine programs live)   --help
--install replaces the file by renaming, so a Launcher that is open keeps running the old one; close its window and open it again to get the new one.
USAGE
}

say() { printf '%s\n' "$*"; }
die() { printf '\nSTOP: %s\n' "$*" >&2; exit 1; }

if [ -z "${STARLIGHT_PULLED:-}" ]; then
  want_pull=0
  for a in "$@"; do
    case "$a" in --pull) want_pull=1 ;; -h|--help) want_pull=0; break ;; esac
  done
  if [ "$want_pull" = 1 ]; then
    command -v git >/dev/null 2>&1 || die "'git' is not installed (sudo apt install git)"
    P_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
    say "Fetching the newest main from GitHub ..."
    git -C "$P_REPO" fetch --quiet origin main || die "I could not reach GitHub (no network?).  Run again without --pull to build the code that is in this folder"
    [ -z "$(git -C "$P_REPO" status --porcelain --untracked-files=no)" ] || die "this folder has changes of its own (git -C $P_REPO status shows them), so --pull would not be a clean update.  Use the folder ~/starlight-src, or run without --pull"
    if git -C "$P_REPO" symbolic-ref -q HEAD >/dev/null 2>&1; then
      git -C "$P_REPO" merge --ff-only --quiet FETCH_HEAD || die "this folder's branch has commits that main does not have, so it cannot just move to main.  Use the folder ~/starlight-src, or run without --pull"
    else
      git -C "$P_REPO" checkout --quiet --detach FETCH_HEAD
    fi
    STARLIGHT_PULLED=1 exec bash "${BASH_SOURCE[0]}" "$@"
  fi
fi

INSTALL=0; PULL=0
OUT="${HOME}/starlight-apps"
DEST="${HOME}/Desktop/Starlight"
while [ $# -gt 0 ]; do
  case "$1" in
    --install) INSTALL=1 ;;
    --pull) PULL=1 ;;
    --out) OUT="${2:?--out needs a folder}"; shift ;;
    --install-dir) DEST="${2:?--install-dir needs a folder}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "I do not know the switch '$1' (bash $0 --help lists them)" ;;
  esac
  shift
done

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$REPO/apps/launcher/main.go" ] || die "there is no apps/launcher in $REPO: run this script from a checkout of the repository (main)"
command -v go >/dev/null 2>&1 || die "Go is not installed (1.22 or newer; on Ubuntu: sudo snap install go --classic, or https://go.dev/dl/)"
command -v git >/dev/null 2>&1 || die "'git' is not installed (sudo apt install git)"

mkdir -p "$OUT"
avail=$(df --output=avail -B1 "$OUT" | tail -1 | tr -d ' ')
[ "$avail" -ge $((200*1024*1024)) ] || die "only $((avail/1024/1024)) MB are free where $OUT is; the build needs about 200 MB (Go's cache and the 14 MB program).  Free some space, or use --out on another drive"

COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=""; [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ] && DIRTY=" plus changes that are not committed"
say "Source: $REPO at commit $COMMIT$DIRTY"
say "Building the Launcher (the page is inside the program) ..."
( cd "$REPO/apps/launcher" && CGO_ENABLED=0 go build -trimpath -buildvcs=false -o "$OUT/starlight-launcher.new" . ) || die "the build failed (the lines above say why)"
mv -f "$OUT/starlight-launcher.new" "$OUT/starlight-launcher"
SHA=$(sha256sum "$OUT/starlight-launcher" | cut -c1-16)
"$OUT/starlight-launcher" -list-engines >/dev/null 2>&1 || die "the new Launcher does not start ($OUT/starlight-launcher -list-engines failed)"

if [ "$INSTALL" = 1 ]; then
  [ -d "$DEST" ] || die "$DEST does not exist (that is where your Launcher and engine programs live).  Use --install-dir to name the folder"
  if [ -f "$DEST/starlight-launcher" ]; then
    if cmp -s "$OUT/starlight-launcher" "$DEST/starlight-launcher"; then
      say "  $DEST/starlight-launcher is already this exact program"
    else
      ln -f "$DEST/starlight-launcher" "$DEST/starlight-launcher.previous"
      install -m 0755 "$OUT/starlight-launcher" "$DEST/starlight-launcher.new"
      mv -f "$DEST/starlight-launcher.new" "$DEST/starlight-launcher"
    fi
  else
    install -m 0755 "$OUT/starlight-launcher" "$DEST/starlight-launcher"
  fi
fi

say ""
say "DONE.  The Launcher: $OUT/starlight-launcher   (sha256 starts $SHA, built from commit $COMMIT$DIRTY)"
if [ "$INSTALL" = 1 ]; then
  say "It is also in $DEST (the program you had before is kept as starlight-launcher.previous there).  Close the Launcher window and open it again to use the new one."
else
  say "To use it as your Launcher, run this again with --install (or copy the file over $DEST/starlight-launcher with the Launcher closed)."
fi
