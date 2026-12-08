#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Build the Qwen Flash engine program yourself: for the RX 9070 XT (gfx1201, the default) or, with --nvidia, for the RTX 5070 Ti (and the other RTX 50 cards, sm_120a).
It runs cmake and the card maker's compiler and nothing else: no model, no tokens, no card.

  bash tools/ops/build_flash_engine.sh                    AMD: build it, install it, say what to click in the Launcher
  bash tools/ops/build_flash_engine.sh --pull --use       AMD: get the newest main first, build, and make it the Launcher's engine program (close the Launcher window first)
  bash tools/ops/build_flash_engine.sh --use --ram 42     AMD: ... and set "System RAM for the model's experts" to 42 GiB
  bash tools/ops/build_flash_engine.sh --nvidia --pull    NVIDIA (RTX 5070 Ti): get the newest main, build with CUDA, install; the last lines say what to click

Other switches:  --pull  (first bring this folder to the newest main on GitHub)   --nvidia  (the CUDA program for the RTX 50 cards instead of the AMD one)
                 --build-dir DIR  (default ~/engine_build/flash-hip72, or flash-nv120a with --nvidia; outside the repository)
                 --bank DIR  (default ~/artifacts_bin, a folder the Launcher reads)   --jobs N  (compile jobs, default 3)
                 --no-build  (install the program the build folder already has)   --even-if-running  (build although an engine is running)   --help
An engine that is running makes the build stop: the compilers need memory, and on a PC that is already full the kernel then moves pages around, which can stall the card.
Stop the engine in the Launcher first.
The Launcher lists a Flash engine only when its file name is flash_next_gen_hip72_star<digits>_<16 hex>.bin (AMD) or flash_next_gen_nv_cuda120a_star<digits>_<16 hex>.bin (NVIDIA).
This script writes the same names with "star" and no digits and the first 16 hex of the file's sha256, so the Launcher never takes it for a release and never replaces your release program on its own.
The page lists only the newest program of each maker: your build is on it when no release-named program of that maker sits next to it, or when the Launcher's settings name it (--use writes "bin" and "bin_picked").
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

USE=0; RAM=""; NOBUILD=0; JOBS=3; PULL=0; NVIDIA=0; BUILD=""; EVEN=0
BANK="${HOME}/artifacts_bin"
while [ $# -gt 0 ]; do
  case "$1" in
    --use) USE=1 ;;
    --pull) PULL=1 ;;
    --nvidia) NVIDIA=1 ;;
    --ram) RAM="${2:?--ram needs a number of GiB, for example --ram 44}"; shift ;;
    --build-dir) BUILD="${2:?--build-dir needs a folder}"; shift ;;
    --bank) BANK="${2:?--bank needs a folder}"; shift ;;
    --jobs) JOBS="${2:?--jobs needs a number}"; shift ;;
    --no-build) NOBUILD=1 ;;
    --even-if-running) EVEN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "I do not know the switch '$1' (bash $0 --help lists them)" ;;
  esac
  shift
done
if [ -n "$RAM" ] && ! [[ "$RAM" =~ ^(auto|[0-9]{1,3}(\.[0-9]{1,2})?)$ ]]; then die "--ram wants auto or a number of GiB such as 44 (you wrote '$RAM')"; fi
[[ "$JOBS" =~ ^[0-9]+$ ]] && [ "$JOBS" -ge 1 ] || die "--jobs wants a number such as 3"
if [ "$NOBUILD" = 0 ] && pgrep -f "${STARLIGHT_ENGINE_PATTERN:-flash_next_gen_[a-z0-9_]+\.bin .*--gguf}" >/dev/null 2>&1; then
  if [ "$EVEN" = 1 ]; then
    say "NOTE: an engine is running and you asked to build anyway.  The compilers use memory the engine needs; if your chat stops answering, that is the reason."
  else
    die "an engine is running.  Building next to it takes memory the engine needs and can stop the card for minutes (28 Oct 2026: 17 minutes in total during three builds beside an engine).  Stop the engine in the Launcher first and run this again, or add --even-if-running if you accept that."
  fi
fi

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [ "$NVIDIA" = 1 ]; then
  { [ "$USE" = 0 ] && [ -z "$RAM" ]; } || die "--use and --ram change the Launcher's settings for the AMD program.  For the NVIDIA program you choose the card and the program on the Launcher page yourself (the last lines of this script say where), because the Launcher keeps one engine program and one RAM setting for both cards"
  [ -n "$BUILD" ] || BUILD="${HOME}/engine_build/flash-nv120a"
  SRC="$REPO"
  [ -f "$SRC/CMakeLists.txt" ] && [ -f "$SRC/src/targets/qwen3_8_flash_next/CMakeLists.txt" ] && [ -f "$SRC/tools/nvidia_flash/cuda_main.cpp" ] || die "$REPO is not a checkout of the repository with the Flash sources (CMakeLists.txt, src/targets/qwen3_8_flash_next, tools/nvidia_flash): run this script from a checkout of main"
  NEED_MB=2048; VENDOR_WORD="NVIDIA"
else
  [ -n "$BUILD" ] || BUILD="${HOME}/engine_build/flash-hip72"
  SRC="$REPO/tools/port/flash_hip"
  [ -f "$SRC/CMakeLists.txt" ] || die "there is no tools/port/flash_hip in $REPO: run this script from a checkout of the repository (main)"
  [ -d "$REPO/src/kernels/gguf" ] || die "there is no src/kernels/gguf in $REPO: the checkout is incomplete (git status will say what is missing)"
  NEED_MB=1024; VENDOR_WORD="AMD"
fi

for t in cmake g++ make python3 sha256sum git; do command -v "$t" >/dev/null 2>&1 || die "'$t' is not installed (sudo apt install $t)"; done
if [ "$NVIDIA" = 1 ]; then
  CUDA="${CUDA_HOME:-/usr/local/cuda}"
  NVCC="$CUDA/bin/nvcc"
  [ -x "$NVCC" ] || die "the CUDA compiler is not at $NVCC. The engine needs CUDA 12.8 or newer (this tree has been built with 13.2).  If it is installed somewhere else, run:  CUDA_HOME=/where/it/is bash $0 --nvidia"
  NVREL=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -1)
  [ -n "$NVREL" ] || die "$NVCC does not say which CUDA version it is ($NVCC --version printed nothing I can read)"
  if [ "${NVREL%%.*}" -lt 12 ] || { [ "${NVREL%%.*}" -eq 12 ] && [ "${NVREL#*.}" -lt 8 ]; }; then die "CUDA $NVREL is too old: the engine is built for the RTX 50 cards (sm_120a) and needs CUDA 12.8 or newer"; fi
  [ "$NVREL" = "13.2" ] || say "NOTE: this tree has been built and run with CUDA 13.2; you have $NVREL.  If the build stops with a compiler error, that is the first thing to suspect."
else
  ROCM="${ROCM_PREFIX:-/opt/rocm7-manual/opt/rocm-7.2.4}"
  CLANG="$ROCM/llvm/bin/clang++"
  [ -x "$CLANG" ] || die "the ROCm compiler is not at $CLANG. The engine needs ROCm 7.2.x.  If it is installed somewhere else, run:  ROCM_PREFIX=/where/it/is bash $0"
  unset ROCM_PATH HIP_PATH
fi

mkdir -p "$(dirname "$BUILD")" "$BANK"
for d in "$(dirname "$BUILD")" "$BANK"; do
  avail=$(df --output=avail -B1 "$d" | tail -1 | tr -d ' ')
  [ "$avail" -ge $((NEED_MB*1024*1024)) ] || die "only $((avail/1024/1024)) MB are free where $d is, and the build needs about $((NEED_MB/1024)) GB.  Free some space, or build on another drive:  bash $0 --build-dir /other/drive/engine_build"
done

COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
DIRTY=""; [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null)" ] && DIRTY=" plus changes that are not committed"
say "Source: $REPO at commit $COMMIT$DIRTY"

LOG="$BUILD.log"
if [ "$NOBUILD" = 0 ]; then
  say "Step 1 of 3: configure ($LOG has everything the tools print)"
  if [ "$NVIDIA" = 1 ]; then
    nice -n 19 cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a -DSTARLIGHT_BUILD_APPS=OFF \
      -DCMAKE_CUDA_COMPILER="$NVCC" >"$LOG" 2>&1 \
      || { tail -25 "$LOG"; die "configure failed; the whole log is $LOG"; }
    say "Step 2 of 3: build (about 4 to 8 minutes the first time, seconds when nothing changed)"
    nice -n 19 cmake --build "$BUILD" --target flash_next_gen_nv -j"$JOBS" >>"$LOG" 2>&1 \
      || { tail -40 "$LOG"; die "the build failed; the whole log is $LOG"; }
  else
    nice -n 19 cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_HIP_COMPILER="$CLANG" -DCMAKE_PREFIX_PATH="$ROCM" -DFLASH_HIPBLASLT=ON >"$LOG" 2>&1 \
      || { tail -25 "$LOG"; die "configure failed; the whole log is $LOG"; }
    say "Step 2 of 3: build (2 to 5 minutes the first time, seconds when nothing changed)"
    nice -n 19 cmake --build "$BUILD" --target flash_next_gen_hip -j"$JOBS" >>"$LOG" 2>&1 \
      || { tail -40 "$LOG"; die "the build failed; the whole log is $LOG"; }
  fi
fi

if [ "$NVIDIA" = 1 ]; then BIN="$BUILD/src/targets/qwen3_8_flash_next/flash_next_gen_nv"; else BIN="$BUILD/flash_next_gen_hip"; fi
[ -f "$BIN" ] && [ "$(stat -c %s "$BIN")" -gt 1000000 ] || die "$BIN is missing or too small; the log is $LOG"
out=$("$BIN" 2>&1 </dev/null | head -3 || true)
case "$out" in
  *usage:*) : ;;
  *) die "the new program does not start: $out" ;;
esac

SHA=$(sha256sum "$BIN" | cut -c1-16)
if [ "$NVIDIA" = 1 ]; then NAME="flash_next_gen_nv_cuda120a_star_${SHA}.bin"; LABEL="Flash nv cuda120a star ${SHA:0:8}"; else NAME="flash_next_gen_hip72_star_${SHA}.bin"; LABEL="Flash hip72 star ${SHA:0:8}"; fi
say "Step 3 of 3: install"
if [ -f "$BANK/$NAME" ] && cmp -s "$BIN" "$BANK/$NAME"; then
  say "  $BANK/$NAME is already there (same bytes)"
else
  install -m 0755 "$BIN" "$BANK/$NAME"
fi
SIZE=$(( $(stat -c %s "$BANK/$NAME") / 1048576 ))

if [ "$USE" = 1 ] || [ -n "$RAM" ]; then
  pgrep -f "^/[^ ]*starlight-launcher( |$)" >/dev/null 2>&1 && die "the Launcher is open (it rewrites its settings when you press Start, and would undo this).  Close its window, wait 5 seconds, run this script again with the same switches"
  CFG="${XDG_CONFIG_HOME:-$HOME/.config}/starlight-launcher/config.json"
  [ -f "$CFG" ] || die "the Launcher has no settings file yet ($CFG): open the Launcher once, close it, and run this again"
  cp -p "$CFG" "$CFG.bak-$(date +%Y%m%d-%H%M%S)"
  NEWBIN=""; [ "$USE" = 1 ] && NEWBIN="$BANK/$NAME"
  CFG="$CFG" NEWBIN="$NEWBIN" NEWRAM="$RAM" python3 - <<'PY'
import json, os
p = os.environ["CFG"]
d = json.load(open(p))
e = d.setdefault("engine", {})
if os.environ["NEWBIN"]:
    e["bin"] = os.environ["NEWBIN"]
    e["bin_picked"] = os.environ["NEWBIN"]   # the program you chose: it stays even when a release-named program of this maker is the newest in the folder
if os.environ["NEWRAM"]:
    e["ram_gib"] = os.environ["NEWRAM"]
tmp = p + ".tmp"
with open(tmp, "w") as f:
    json.dump(d, f, indent=1)
os.chmod(tmp, 0o600)
os.replace(tmp, p)
print("  Launcher settings now say: engine program = %s, system RAM for the experts = %s" % (e.get("bin"), e.get("ram_gib") or "auto"))
PY
fi

say ""
say "DONE.  Your engine program:  $BANK/$NAME   ($SIZE MB, built from commit $COMMIT$DIRTY)"
if [ "$NVIDIA" = 1 ]; then
  say "To use it: open the Launcher -> tick the RTX 5070 Ti under '1 Graphics card' (not the AMD card) -> 'Advanced: engine program ...'.  The page lists only the newest NVIDIA program: if '$LABEL' is not in the list (a release-named program next to it ranks first), close the Launcher, set \"bin\" and \"bin_picked\" under \"engine\" in ~/.config/starlight-launcher/config.json to $BANK/$NAME, open the Launcher and press Start."
  say "(This script leaves the Launcher's settings alone for the NVIDIA program: the Launcher keeps one engine program and one RAM setting for both cards, so you choose them on its page.)"
elif [ "$USE" = 1 ]; then
  say "Open the Launcher and press Start: it will start this program."
else
  say "To use it: open the Launcher -> 'Advanced: engine program ...'.  The page lists only the newest program: if '$LABEL' is not in the list (a release-named program next to it ranks first), run this script again with --use while the Launcher is closed, and it sets that for you."
fi
