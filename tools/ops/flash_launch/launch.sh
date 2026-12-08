#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." 2>/dev/null && pwd || true)"
BANK="${STARLIGHT_BIN_BANK:-/home/alice/artifacts_bin}"
SHIPPED="${SHIPPED:-flash_next_gen_hip72_vision_e9dc5d0819c0891a.bin}"
if [ -z "${BIN:-}" ]; then
    for cand in "$HERE/$SHIPPED" "$BANK/$SHIPPED" "$REPO/build-flash-hip-gfx1100/flash_next_gen_hip" "$REPO/build-flash-hip72/flash_next_gen_hip" "$REPO/build-hip-gfx1201/flash_next_gen_hip"; do
        [ -e "$cand" ] && { BIN="$cand"; break; }
    done
    [ -n "${BIN:-}" ] || BIN="$(ls -t "$HERE"/flash_next_gen_hip*.bin 2>/dev/null | head -n 1)"
fi
if [ -z "${MODELS:-}" ]; then
    for cand_models in "/media/alice/games/models/flash_next" "/home/alice/models/flash_next" "/home/alice/models/flash_next"; do
        if [ -d "$cand_models" ]; then MODELS="$cand_models"; break; fi
    done
    MODELS="${MODELS:-/media/alice/games/models/flash_next}"
fi
MODEL="${MODEL:-clean}"
case "$MODEL" in
    clean)           mfile="Qwen3.8-Flash-Next-clean-GSQ-RCO-iq3_s_turbo.gguf" ;;
    *)               echo "launch.sh: MODEL must be clean (got '$MODEL')" >&2; exit 2 ;;
esac
GGUF="${GGUF:-$MODELS/$mfile}"
MTP_GGUF="${MTP_GGUF:-}"
PORT="${PORT:-8096}"
HOST="${HOST:-127.0.0.1}"
CTX="${CTX:-131072}"
CAR="${CAR:-on}"
SEL_ROW="${SEL_ROW:-1}"
RAM_GIB="${RAM_GIB-auto}"
PIN_GIB="${PIN_GIB:-}"
ZEROCOPY="${ZEROCOPY:-auto}"
LOGDIR="${LOGDIR:-$HERE/logs}"

for f in "${BIN:-}" "$GGUF" ${MTP_GGUF:+"$MTP_GGUF"}; do
    [ -n "$f" ] && [ -e "$f" ] || { echo "launch.sh: missing file: ${f:-<no $SHIPPED here, in $BANK, or built in the checkout>}" >&2; exit 2; }
done
[ -x "$BIN" ] || chmod +x "$BIN"

MMPROJ="${MMPROJ:-auto}"
VISION_THREADS="${VISION_THREADS:-6}"
VISION_MAX_TOKENS="${VISION_MAX_TOKENS:-1024}"
VISION_HELPER="${VISION_HELPER:-}"
visionflag=()
case "$MMPROJ" in
    off|0|no) mm="" ;;
    auto|"")  mm="$MODELS/mmproj-Qwen3.8-Flash-Next-BF16.gguf"; [ -e "$mm" ] || mm="" ;;
    *)        mm="$MMPROJ"; [ -e "$mm" ] || { echo "launch.sh: MMPROJ file not found: $mm" >&2; exit 2; } ;;
esac
if [ -n "$mm" ]; then
    if grep -qa -- '--vision-mmproj' "$BIN"; then
        visionflag=(--vision-mmproj "$mm" --vision-threads "$VISION_THREADS" --vision-max-tokens "$VISION_MAX_TOKENS")
        [ -z "$VISION_HELPER" ] || visionflag+=(--vision-helper "$VISION_HELPER")
    else
        echo "launch.sh: note: $(basename "$BIN") has no picture input; starting text only (a build from 2026-10-20 or newer has it)" >&2
    fi
fi

if ss -ltn "sport = :$PORT" 2>/dev/null | grep -q LISTEN; then
    echo "launch.sh: port $PORT is already in use (a server of this kit still running? PORT=NNNN ./launch.sh picks another)" >&2
    exit 3
fi

case "$CAR" in
    on|default|"") car=() ;;
    off|0)         car=(--car off) ;;
    *)             car=(--car "$CAR") ;;
esac

case "$SEL_ROW" in
    1|on|yes|true)     selrow=1 ;;
    0|off|no|false|"") selrow=0 ;;
    *)                 echo "launch.sh: SEL_ROW must be 1 or 0 (got '$SEL_ROW')" >&2; exit 2 ;;
esac

ramflag=(); ramenv=()
if [ -n "$RAM_GIB" ]; then
    case "$RAM_GIB" in auto|[0-9]|[0-9].[0-9]*|[0-9][0-9]|[0-9][0-9].[0-9]*|[0-9][0-9][0-9]) ;; *) echo "launch.sh: RAM_GIB must be a number of GiB or auto (got '$RAM_GIB')" >&2; exit 2 ;; esac
    ramflag=(--ram-gib "$RAM_GIB")
fi
if [ -n "$PIN_GIB" ]; then
    case "$PIN_GIB" in all|[0-9]|[0-9].[0-9]*|[0-9][0-9]|[0-9][0-9].[0-9]*) ;; *) echo "launch.sh: PIN_GIB must be a number of GiB or all (got '$PIN_GIB')" >&2; exit 2 ;; esac
    ramenv+=("STARLIGHT_FN_PIN_GIB=$PIN_GIB")
fi
case "$ZEROCOPY" in
    auto|"") ;;
    0|1)     ramenv+=("STARLIGHT_FN_ZEROCOPY=$ZEROCOPY") ;;
    *)       echo "launch.sh: ZEROCOPY must be auto, 0 or 1 (got '$ZEROCOPY')" >&2; exit 2 ;;
esac

RESERVE_MIB="${RESERVE_MIB:-512}"
reserveflag=()
if [ -n "${RESERVE_MIB:-}" ]; then
    case "$RESERVE_MIB" in [0-9]*) reserveflag=(--reserve-mib "$RESERVE_MIB") ;; *) echo "launch.sh: RESERVE_MIB must be a number (got '$RESERVE_MIB')" >&2; exit 2 ;; esac
fi

avail_gib=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$avail_gib" -lt 48 ]; then
    hint="the 32 GB class: RAM_GIB=22 (or PIN_GIB=14) keeps 14 GiB of experts pinned"
    [ -z "$PIN_GIB" ] && [ "$RAM_GIB" = "auto" ] || hint="the tier you asked for applies"
    echo "launch.sh: note: only $avail_gib GiB of RAM is available; the 40 GiB of experts will not all fit in RAM and the rest is read from disk as it is used -- $hint" >&2
fi

mkdir -p "$LOGDIR"
LOG="$LOGDIR/serve_$(date +%Y%m%d_%H%M%S).log"
[ -x "$HERE/link_check.sh" ] && "$HERE/link_check.sh" amd >&2 || true
echo "launch.sh: $(basename "$BIN")  model $(basename "$GGUF")  ctx $CTX  CAR $CAR  SEL_ROW $selrow  ram_gib ${RAM_GIB:--}  pin_gib ${PIN_GIB:--}  zerocopy $ZEROCOPY  pictures $([ ${#visionflag[@]} -gt 0 ] && echo on || echo off)  http://$HOST:$PORT/v1   (server log, also on screen: $LOG)" >&2
if [ -n "$MTP_GGUF" ]; then spec=(--mtp "$MTP_GGUF" --drafter mtp --spec 3); else spec=(--drafter mtp --spec 3); fi
exec env STARLIGHT_FN_KV_DTYPE=q4 STARLIGHT_FN_SEL_ROW="$selrow" ${ramenv[@]+"${ramenv[@]}"} "$BIN" --gguf "$GGUF" "${spec[@]}" \
    --serve "$PORT" --host "$HOST" --max-ctx "$CTX" ${car[@]+"${car[@]}"} ${ramflag[@]+"${ramflag[@]}"} ${reserveflag[@]+"${reserveflag[@]}"} ${visionflag[@]+"${visionflag[@]}"} "$@" 2> >(tee "$LOG" >&2)
