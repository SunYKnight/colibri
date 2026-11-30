#!/usr/bin/env bash
# Loads vramio.ko, reads 128 MiB of each FILE (at least 1 GiB, e.g. a model shard on each drive) straight into VRAM,
# compares the bytes and prints the speeds, then unloads the module. About 30 s. sudo is asked for insmod, rmmod and
# dmesg.
#   ./run_probe.sh [--mib N] FILE...
# A fault in a kernel module can freeze the machine: save open work first. The module only reads from the drives.
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"
OPTS=() FILES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --mib) OPTS+=("$1" "$2"); shift 2 ;;
    *) FILES+=("$(readlink -f "$1")"); shift ;;
  esac
done
[ ${#FILES[@]} -gt 0 ] || { echo "usage: $0 [--mib N] FILE..." >&2; exit 2; }

[ -f vramio.ko ] && [ -x probe ] || make || exit 1
if pgrep -f 'coli serve|deepseek_v41 |hy4f' > /dev/null; then
  echo "a model is running: stop it first (the probe wants the drives and some VRAM to itself)" >&2
  exit 1
fi
sync
sudo insmod ./vramio.ko || { echo "insmod failed:"; sudo dmesg | tail -n 5; exit 1; }
./probe "${OPTS[@]}" "${FILES[@]}"
rc=$?
sudo rmmod vramio
echo
echo "kernel log:"
sudo dmesg | grep -E 'vramio|peer-to-peer|p2pdma|memremap|x86/PAT|BUG|WARNING|Oops' | tail -n 15
exit "$rc"
