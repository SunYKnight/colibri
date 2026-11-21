#!/usr/bin/env bash
# deepseek_v41's streamed experts through the tier's raw slots (COLI_VK_VRAMIO, vk_tier.c "raw slots") against
# the ordinary slots, on the tiny fixture: the same tokens and the same logits, bit for bit.
#   bash tests/dsv41_vramio.sh <dir with direct I/O: ext4, or a chattr +C directory on btrfs> [<other dir>]
# Each case runs the engine with the switch off, then with
#   copy    COLI_VK_VRAMIO=copy: the raw slots filled by pread and a copy through the arena's mapping,
#   vramio  COLI_VK_VRAMIO=1: filled by /dev/vramio (only where the module is loaded: the line says which ran),
# and compares the dumped logits with cmp. The cases:
#   chunks   a 160-token prompt chunk by chunk (V41_CHAIN_LAYERWISE=0), cold experts with 3 rows or more streamed
#            through four slots in sub-batches of 24 rows, the later chunks' slots prefetched;
#   layers   the same prompt layer by layer (V41_CHAIN_LAYERWISE=1);
#   mirror   (with <other dir>, a file system that does not qualify, e.g. btrfs with checksums) the model there
#            and the first directory as COLI_MODEL_MIRROR: every read into the device's memory comes from the
#            mirror, whatever replica the routing picked.
# A raw run must have read experts from the files into the device's memory (its tier line counts them).
# Needs: make VK=1 deepseek_v41, a Vulkan device, PY with torch and safetensors (tools/make_dsv41_tiny.py).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DIR="${1:?usage: tests/dsv41_vramio.sh <dir with direct I/O> [<dir on a file system that does not qualify>]}"
OTHER="${2:-}"
PY="${PY:-python3}"
W="$(mktemp -d /tmp/dsv41_vramio.XXXXXX)"
FX="$DIR/dsv41_vramio_fx.$$"
trap 'rm -rf "$W" "$FX" ${OTHER:+"$OTHER/dsv41_vramio_fx.$$"}' EXIT
fail() { echo "FAIL $*" >&2; exit 1; }

[ -x ./deepseek_v41 ] || fail "no ./deepseek_v41: make VK=1 deepseek_v41"
"$PY" tools/make_dsv41_tiny.py --out "$FX" --emit-ref "$FX/ref.json" --prompt-len 160 --max-new 6 > /dev/null
MODES="copy"
if [ -e /dev/vramio ]; then
  MODES="copy 1"
else
  echo "no /dev/vramio: the module's reads are not run, the copy fill is"
fi

# one <name> <env...>: a run of the fixture; its logits in $W/<name>.f32, its lines in $W/<name>.log
one() {
  local name=$1; shift
  rm -f "$W/$name.usage"
  env OMP_NUM_THREADS=2 COLI_VK_STAGED=0 COLI_VK_TIER_HOST=0 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_ROWS=3 \
    COLI_VK_TIER_STREAM_SLOTS=4 COLI_VK_TIER_STREAM_HALF=24 COLI_VK_TIER_GB=0.0005 COLI_VK_CHAIN_ROWS=64 \
    COLI_VK_TIER_SYNC=1 COLI_VULKAN=1 COLI_VK_CHAIN=1 DUMP="$W/$name.f32" COLI_USAGE="$W/$name.usage" "$@" \
    ./deepseek_v41 2 "$SNAP/ref.json" > "$W/$name.txt" 2> "$W/$name.log" ||
    { tail -n 20 "$W/$name.log" >&2; fail "$name: the engine failed (or missed its reference)"; }
}
# raw_count <log>: experts the run read from the files into the device's memory
raw_count() {
  sed -n 's/^\[VK\] tier deepseek_v41 run: .* raw slots: .* the run \([0-9]*\) experts, .*/\1/p' "$1" | tail -n 1
}
# gate <case> <env...>: off against each mode
gate() {
  local tag=$1 mode name n; shift
  one "$tag-off" "$@"
  [ "$(sed -n 's/.* stream: [0-9]* steps, \([0-9]*\) cold experts.*/\1/p' "$W/$tag-off.log" | tail -n 1)" -gt 0 ] ||
    fail "$tag: nothing streamed with the switch off"
  for mode in $MODES; do
    name="$tag-$([ "$mode" = 1 ] && echo vramio || echo copy)"
    one "$name" COLI_VK_VRAMIO="$mode" "$@"
    n=$(raw_count "$W/$name.log")
    [ "${n:-0}" -gt 0 ] ||
      { grep -a 'vramio\|raw ' "$W/$name.log" >&2; fail "$name: no expert was read into the device's memory"; }
    cmp -s "$W/$tag-off.txt" "$W/$name.txt" || fail "$name: the tokens differ from the switch off"
    cmp -s "$W/$tag-off.f32" "$W/$name.f32" || fail "$name: the logits differ from the switch off"
    echo "OK $name: $n experts read from the files into the device's memory, tokens and logits = the switch off," \
      "bit for bit"
    echo "   $(grep -a -o 'raw slots: .*' "$W/$name.log" | tail -n 1 | cut -c1-300)"
  done
}

SNAP="$FX"
export SNAP
gate chunks V41_CHAIN_LAYERWISE=0
grep -a '^\[v41\] vramio' "$W/chunks-copy.log" | cut -c1-600
gate layers V41_CHAIN_LAYERWISE=1
grep -aq 'layer by layer' "$W/layers-copy.log" || fail "layers: no prompt ran layer by layer"
if [ -n "$OTHER" ]; then
  cp -r "$FX" "$OTHER/dsv41_vramio_fx.$$"
  SNAP="$OTHER/dsv41_vramio_fx.$$"
  gate mirror V41_CHAIN_LAYERWISE=1 COLI_MODEL_MIRROR="$FX" COLI_DISK_WEIGHTS=1,1
  grep -a '^\[v41\] vramio: \(the primary\|mirror\)' "$W/mirror-copy.log"
  grep -aq '^\[v41\] vramio: the primary .*: 0 of its' "$W/mirror-copy.log" ||
    fail "mirror: $OTHER qualifies; the case wants a file system that does not"
fi
echo "PASS"
