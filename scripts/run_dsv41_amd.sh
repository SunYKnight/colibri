#!/usr/bin/env bash
# DeepSeek V4.1 Flash as an OpenAI-compatible server, with this fork's measured settings for one AMD GPU (Vulkan)
# and a desktop's RAM. See docs/QUICKSTART-dsv41-amd.md.
#   scripts/run_dsv41_amd.sh MODEL_DIR [--port 8000] [--host 127.0.0.1] [--mirror DIR]...
# MODEL_DIR: the checkpoint with dsv41_engram.json beside config.json (c/tools/prepare_dsv41.py writes it).
# --mirror DIR: another full or partial copy of the shards on a second drive; reads are split over the copies.
# Environment, all optional:
#   RAM_GB            host RAM the engine may plan with (default 90% of the machine's)
#   CAP               expert cache slots a layer (default: from RAM_GB as measured at 64 GB; below 48 GB the
#                     engine sizes it itself)
#   CTX               context in tokens (default 131072 from 56 GB of RAM_GB on, else 65536, below 40 GB 32768)
#   V41_RAM_FREE_GB   RAM kept free for other programs; the cache gives slots back below it (default 6)
#   DSV41_SPEED=0     the engine's defaults instead of the speed switches below (for comparisons)
#   V41_STATE_FILE    where the conversation state survives a restart (default ~/.cache/colibri/dsv41.v41state)
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"

MODEL="" PORT=8000 HOST=127.0.0.1 MIRRORS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --mirror) MIRRORS+=("$(readlink -f "$2")"); shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) MODEL="$(readlink -f "$1")"; shift ;;
  esac
done
[ -n "$MODEL" ] || { echo "usage: $0 MODEL_DIR [--port N] [--host ADDR] [--mirror DIR]..." >&2; exit 2; }
[ -f "$MODEL/config.json" ] || { echo "no checkpoint at $MODEL (config.json missing)" >&2; exit 1; }
[ -f "$MODEL/dsv41_engram.json" ] ||
  { echo "$MODEL has no dsv41_engram.json: run python3 $ROOT/c/tools/prepare_dsv41.py --model $MODEL once" >&2; exit 1; }
[ -x "$ROOT/c/deepseek_v41" ] ||
  { echo "the engine is not built: make -C $ROOT/c deepseek_v41 VK=1 ARCH=native" >&2; exit 1; }

# RAM: no swap is assumed, so the plan leaves the desktop 10%, and the guard keeps 6 GiB free while it runs.
RAM="${RAM_GB:-$(awk '/MemTotal/ {printf "%d", $2 * 0.90 / 1048576}' /proc/meminfo)}"
# Measured at 59 GB: 49 slots a layer; each further slot a layer is 40 experts x 22.1 MB.
CAP_ARGS=()
if [ -n "${CAP:-}" ]; then CAP_ARGS=(--cap "$CAP")
elif [ "$RAM" -ge 48 ]; then CAP_ARGS=(--cap "$(( 37 + (RAM - 48) * 1000 / 884 ))")
fi
# The context's state (~211 KB a token) comes out of the same RAM as the expert cache.
if [ -z "${CTX:-}" ]; then
  if [ "$RAM" -ge 56 ]; then CTX=131072; elif [ "$RAM" -ge 40 ]; then CTX=65536; else CTX=32768; fi
fi

# GPU path: dense layers on the device, hot experts in a VRAM tier (2 GiB for prompts, up to 3.5 GiB while
# generating), cold experts streamed through 32 slots, prompts layer by layer in blocks of 16384 tokens.
export COLI_VULKAN="${COLI_VULKAN:-1}" COLI_VK_SHADERS="${COLI_VK_SHADERS:-$ROOT/c/shaders}"
export COLI_VK_TIER_GB="${COLI_VK_TIER_GB:-2.0}" COLI_VK_TIER_SYNC="${COLI_VK_TIER_SYNC:-1}"
export COLI_VK_TIER_STREAM_SLOTS="${COLI_VK_TIER_STREAM_SLOTS:-32}"
export V41_CHAIN_LAYERWISE="${V41_CHAIN_LAYERWISE:-1}" V41_PREFILL_CHUNK="${V41_PREFILL_CHUNK:-16384}"
# RADV: the host-visible VRAM probe and the host pool each took the memory the chain and the RAM cache need.
export COLI_VK_STAGED="${COLI_VK_STAGED:-0}" COLI_VK_TIER_HOST="${COLI_VK_TIER_HOST:-0}"
# Disk: O_DIRECT, 16 reads in flight; drafts measured slower on this setup.
export V41_READ_DEPTH="${V41_READ_DEPTH:-16}" V41_DIRECT="${V41_DIRECT:-1}" V41_ASYNC="${V41_ASYNC:-1}"
export V41_DSPARK="${V41_DSPARK:-0}" V41_GPU=1 V41_PREFETCH=0 V41_ENGRAM_ROWS="${V41_ENGRAM_ROWS:-65536}"
export V41_PREFIX_CACHE=1 COLI_THINK="${COLI_THINK:-0}" V41_STATS=1
export V41_RAM_FREE_GB="${V41_RAM_FREE_GB:-6}"
export MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=68719476736
STATE_FILE="${V41_STATE_FILE:-$HOME/.cache/colibri/dsv41.v41state}"
mkdir -p "$(dirname "$STATE_FILE")"
export V41_STATE_FILE="$STATE_FILE"

# The speed switches, each measured in CHANGELOG.md (off in the engine by default).
if [ "${DSV41_SPEED:-1}" != 0 ]; then
  export COLI_VK_TIER_DECODE_GB="${COLI_VK_TIER_DECODE_GB:-3.5}"
  export V41_IDLE_REPLY="${V41_IDLE_REPLY:-1}" V41_FP4_KERNEL="${V41_FP4_KERNEL:-1}"
  export COLI_VK_MQATTN="${COLI_VK_MQATTN:-1}" COLI_VK_MHC_DEC="${COLI_VK_MHC_DEC:-7}"
  export COLI_VK_HGEMV_RPW="${COLI_VK_HGEMV_RPW:-128}" COLI_VK_DSV41_ATTN_DEC="${COLI_VK_DSV41_ATTN_DEC:-1}"
  export V41_CHAIN_MERGE="${V41_CHAIN_MERGE:-1}" COLI_VK_CHAIN_FP8_LOADS="${COLI_VK_CHAIN_FP8_LOADS:-4}"
  export V41_ENGRAM_BATCH="${V41_ENGRAM_BATCH:-1}" V41_MOE_SUM_PAR="${V41_MOE_SUM_PAR:-1}"
  export V41_STREAM_AHEAD="${V41_STREAM_AHEAD:-1}" V41_CHAIN_LW_KEEP="${V41_CHAIN_LW_KEEP:-1}"
  # NVMe -> VRAM only with the module loaded (vramio/install.sh); without it experts go through RAM.
  if [ -e /dev/vramio ]; then
    export COLI_VK_VRAMIO="${COLI_VK_VRAMIO:-1}" COLI_VK_VRAMIO_DECODE="${COLI_VK_VRAMIO_DECODE:-1}"
    export COLI_VK_VRAMIO_KEEP="${COLI_VK_VRAMIO_KEEP:-3}"
  else
    echo "vramio is not loaded: experts are read through RAM (vramio/install.sh adds ~20% decode speed)" >&2
  fi
fi
if [ ${#MIRRORS[@]} -gt 0 ]; then
  export COLI_MODEL_MIRROR="$(IFS=';'; echo "${MIRRORS[*]}")"
fi

echo "DeepSeek V4.1: RAM_GB=$RAM ${CAP_ARGS[*]:-(cap sized by the engine)} CTX=$CTX, vramio $([ -e /dev/vramio ] && echo on || echo off)," \
     "${#MIRRORS[@]} mirror(s); API http://$HOST:$PORT/v1" >&2
cd "$ROOT/c"
exec python3 ./coli serve --model "$MODEL" --ram "$RAM" "${CAP_ARGS[@]}" --ctx "$CTX" --host "$HOST" --port "$PORT"
