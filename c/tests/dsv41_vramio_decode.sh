#!/usr/bin/env bash
# deepseek_v41's decode steps through the tier's raw slots (COLI_VK_VRAMIO_DECODE, vk_tier.c "decode's raw
# slots") on the tiny fixture: an expert read from its file into the device's memory gives the rows the device
# gives the same expert as a resident, so the logits are the same, bit for bit.
#   bash tests/dsv41_vramio_decode.sh <dir with direct I/O: ext4, or a chattr +C directory on btrfs>
# The reference run holds every backbone expert on the device (the warm start fills it, no balance), a one
# token prompt and 24 decoded tokens: 288 routed experts, each in the step's batch. A CPU row differs from a
# device row in its last bits, so the cases that compare are those where every routed expert goes through the
# device, by one of the raw slots' routes (their tier line says how many went which way); `cmp` on the logits:
#   miss     two slots, nothing resident, the RAM cache never filled: every expert a miss read for its step;
#   held     40 slots: most experts found whole in the slot an earlier step read them into;
#   split    a RAM cache of 8 a layer, some residents, COLI_VK_VRAMIO_SPLIT=all: the experts RAM holds are read
#            for the step all the same, in the step's second batch beside the residents' first;
#   guess    the same with reads ahead of the route (the lookahead): most land before their step;
#   heatg    guess with COLI_VK_VRAMIO_KEEP=3: the RAM cache's copies only of experts it would keep;
#   stripe   split, the model also at a second place as COLI_MODEL_MIRROR and COLI_VK_VRAMIO_STRIPE=1: an
#            expert's rows read in pieces from both copies at once.
# The cases where the CPU keeps a share (its rows differ from the device's, so no cmp against the reference)
# must decode the reference's tokens and take both routes:
#   mixed    the default (COLI_VK_VRAMIO_SPLIT=0): misses to the slots, the experts RAM holds on the CPU;
#   auto     COLI_VK_VRAMIO_SPLIT=auto: the split by the measured times;
#   heat     mixed with a RAM cache of 4 a layer and COLI_VK_VRAMIO_KEEP=3;
#   once     the same with COLI_VK_VRAMIO_KEEP=4: an expert the cache would keep is read into RAM alone and the
#            CPU's (some after their read at the route), the others into a raw slot alone.
# Each case runs with the fill by copy (COLI_VK_VRAMIO=copy) and, where the module is loaded, by /dev/vramio
# (COLI_VK_VRAMIO=1): the lines say which ran. BIN=<engine> runs another build (ASan/UBSan: any sanitizer
# line fails the case).
# Needs: make VK=1 deepseek_v41, a Vulkan device, PY with torch and safetensors (tools/make_dsv41_tiny.py).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DIR="${1:?usage: tests/dsv41_vramio_decode.sh <dir with direct I/O>}"
PY="${PY:-python3}"
BIN="${BIN:-./deepseek_v41}"
TOOLS="$PWD/tools"
W="$(mktemp -d /tmp/dsv41_vramio_decode.XXXXXX)"
FX="$DIR/dsv41_vramio_decode_fx.$$"
trap 'rm -rf "$W" "$FX" "$FX.mirror"' EXIT
fail() { echo "FAIL $*" >&2; exit 1; }

[ -x "$BIN" ] || fail "no $BIN: make VK=1 deepseek_v41"
"$PY" "$TOOLS/make_dsv41_tiny.py" --out "$FX" --emit-ref "$FX/ref.json" --prompt-len 1 --max-new 24 > /dev/null
cp -r "$FX" "$FX.mirror"
export SNAP="$FX"
export ASAN_OPTIONS=detect_leaks=0:detect_stack_use_after_return=0 UBSAN_OPTIONS=print_stacktrace=1
MODES="copy"
if [ -e /dev/vramio ]; then
  MODES="copy 1"
else
  echo "no /dev/vramio: the module's reads are not run, the copy fill is"
fi

# one <name> <cap> <env...>: a run of the fixture; its logits in $W/<name>.f32, its lines in $W/<name>.log
one() {
  local name=$1 cap=$2; shift 2
  rm -f "$W/$name.usage"
  (cd "$(dirname "$BIN")" && env OMP_NUM_THREADS=2 COLI_VK_STAGED=0 COLI_VK_TIER_HOST=0 COLI_VK_TIER_SYNC=1 \
    COLI_VK_TIER_BALANCE=0 COLI_VK_TIER_MTP=0 COLI_VULKAN=1 COLI_VK_CHAIN=1 DUMP="$W/$name.f32" \
    COLI_USAGE="$W/$name.usage" "$@" "./$(basename "$BIN")" "$cap" "$SNAP/ref.json" > "$W/$name.txt" 2> "$W/$name.log") ||
    { tail -n 20 "$W/$name.log" >&2; fail "$name: the engine failed (or missed its reference)"; }
  if grep -aq 'ERROR: AddressSanitizer\|runtime error:\|ERROR: LeakSanitizer' "$W/$name.log"; then
    grep -a -A12 'AddressSanitizer\|runtime error:' "$W/$name.log" | head -n 40 >&2
    fail "$name: sanitizer diagnostic"
  fi
}
# rd <log> <n>: the n-th "experts a token" number of the run's decode raw slots fragment (1 resident, 2 held in
# a raw slot, 3 misses, 4 beside RAM, 5 the CPU's from RAM, 6 the CPU's after a read); "reads ahead" is ahead
rd() {
  grep -a '^\[VK\] tier deepseek_v41 run:' "$1" | tail -n 1 |
    sed -n 's/.*experts a token \([0-9.]*\) resident, \([0-9.]*\) held in a raw slot, \([0-9.]*\) misses read into VRAM, \([0-9.]*\) read into VRAM beside RAM, \([0-9.]*\) the CPU.s from RAM, \([0-9.]*\) the CPU.s after.*/\1 \2 \3 \4 \5 \6/p' |
    cut -d' ' -f"$2"
}
ahead() { sed -n 's/.*(\([0-9]*\) reads ahead, [0-9]* routed).*/\1/p' "$1" | tail -n 1; }
pos() { awk -v v="${1:-0}" 'BEGIN { exit !(v > 0) }'; }
# every <name>: every routed backbone expert of the run went through the device
every() {
  local d
  d=$(sed -n 's/^\[VK\] tier deepseek_v41 run: device \([0-9]*\) of \([0-9]*\) routed.*/\1 \2/p' "$W/$1.log" | tail -n 1)
  [ -n "$d" ] && [ "${d% *}" = "${d#* }" ] ||
    { grep -a '^\[VK\] tier deepseek_v41 run:' "$W/$1.log" | cut -c1-200 >&2; fail "$1: the CPU computed an expert"; }
}
# same <case> <cap> <columns that must be above 0> <env...>: every expert on the device, logits = the reference's
same() {
  local tag=$1 cap=$2 need=$3 mode name k; shift 3
  for mode in $MODES; do
    name="$tag-$([ "$mode" = 1 ] && echo vramio || echo copy)"
    one "$name" "$cap" COLI_VK_VRAMIO="$mode" COLI_VK_VRAMIO_DECODE=1 "$@"
    every "$name"
    for k in $need; do
      pos "$(rd "$W/$name.log" "$k")" ||
        { grep -a -o "decode's raw slots: this run.*" "$W/$name.log" >&2; fail "$name: no expert by route $k"; }
    done
    cmp -s "$W/ref.txt" "$W/$name.txt" || fail "$name: the tokens differ from the reference run"
    cmp -s "$W/ref.f32" "$W/$name.f32" || fail "$name: the logits differ from the reference run"
    echo "OK $name: every routed expert on the device, tokens and logits = all experts resident, bit for bit"
    echo "   $(grep -a -o "decode's raw slots: this run.*" "$W/$name.log" | tail -n 1 | cut -c1-330)"
  done
}
# both <case> <cap> <env...>: the CPU keeps a share; the reference's tokens, both routes taken
both() {
  local tag=$1 cap=$2 mode name; shift 2
  for mode in $MODES; do
    name="$tag-$([ "$mode" = 1 ] && echo vramio || echo copy)"
    one "$name" "$cap" COLI_VK_VRAMIO="$mode" COLI_VK_VRAMIO_DECODE=1 "$@"
    cmp -s "$W/ref.txt" "$W/$name.txt" || fail "$name: the tokens differ from the reference run"
    pos "$(rd "$W/$name.log" 3)" && pos "$(rd "$W/$name.log" 5)" ||
      { grep -a -o "decode's raw slots: this run.*" "$W/$name.log" >&2; fail "$name: not both routes"; }
    echo "OK $name: the reference's tokens, misses in the raw slots and RAM's experts on the CPU"
    echo "   $(grep -a -o "decode's raw slots: this run.*" "$W/$name.log" | tail -n 1 | cut -c1-330)"
  done
}

one ref 2 COLI_VK_TIER_GB=0.5 COLI_VK_TIER_FILL=1
every ref
one off 8 COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_VRAMIO=copy
grep -aq "decode's raw slots" "$W/off.log" && fail "off: decode's raw slots ran without COLI_VK_VRAMIO_DECODE"
same miss 2 "3" COLI_VK_TIER_GB=0.00004 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=0 \
  COLI_VK_VRAMIO_KEEP=0 V41_LOOKAHEAD=0
same held 2 "2 3" COLI_VK_TIER_GB=0.001 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=40 COLI_VK_VRAMIO_SPLIT=0 \
  COLI_VK_VRAMIO_KEEP=0 V41_LOOKAHEAD=0
same split 8 "1 4" COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=all \
  COLI_VK_VRAMIO_GUESS=0
same guess 8 "1 2" COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=all
for m in $MODES; do
  n="guess-$([ "$m" = 1 ] && echo vramio || echo copy)"
  pos "$(ahead "$W/$n.log")" || fail "$n: no read ahead of a route"
done
same stripe 8 "1 4" COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=all \
  COLI_VK_VRAMIO_GUESS=0 COLI_VK_VRAMIO_STRIPE=1 COLI_MODEL_MIRROR="$FX.mirror" COLI_DISK_WEIGHTS=1,1
same whole 8 "1 4" COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=all \
  COLI_VK_VRAMIO_GUESS=0 COLI_VK_VRAMIO_STRIPE=0 COLI_MODEL_MIRROR="$FX.mirror" COLI_DISK_WEIGHTS=1,1
# reads <log>: the reads the run's replicas answered
reads() { grep -a '^MIRROR: primary' "$1" | tail -n 1 | grep -o '[0-9]* reads' | awk '{ s += $1 } END { print s + 0 }'; }
for m in $MODES; do
  n="$([ "$m" = 1 ] && echo vramio || echo copy)"
  grep -aq "an expert's reads spread over the drives" "$W/stripe-$n.log" || fail "stripe-$n: the reads were not spread"
  [ "$(reads "$W/stripe-$n.log")" -gt "$(reads "$W/whole-$n.log")" ] ||
    fail "stripe-$n: no more reads than with COLI_VK_VRAMIO_STRIPE=0"
  echo "OK stripe-$n: $(reads "$W/stripe-$n.log") reads over the two copies, $(reads "$W/whole-$n.log") with" \
    "COLI_VK_VRAMIO_STRIPE=0"
done
both mixed 8 COLI_VK_TIER_GB=0.0003 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=0
both auto 8 COLI_VK_TIER_GB=0.0003 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=auto
same heatg 8 "1 2" COLI_VK_TIER_GB=0.0005 COLI_VK_TIER_FILL=1 COLI_VK_TIER_STREAM_SLOTS=8 COLI_VK_VRAMIO_SPLIT=all \
  COLI_VK_VRAMIO_KEEP=3
both heat 4 COLI_VK_TIER_GB=0.00004 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=4 COLI_VK_VRAMIO_SPLIT=0 \
  COLI_VK_VRAMIO_KEEP=3
both once 4 COLI_VK_TIER_GB=0.00004 COLI_VK_TIER_FILL=0 COLI_VK_TIER_STREAM_SLOTS=4 COLI_VK_VRAMIO_SPLIT=0 \
  COLI_VK_VRAMIO_KEEP=4
for m in $MODES; do
  n="once-$([ "$m" = 1 ] && echo vramio || echo copy)"
  pos "$(rd "$W/$n.log" 6)" || fail "$n: no expert read into RAM at its route"
done
echo "PASS"
