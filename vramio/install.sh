#!/usr/bin/env bash
# Installs the vramio module through DKMS and loads it at every boot.
#   ./install.sh            asks sudo; copies the source to /usr/src/vramio-1.0, builds, installs, loads
#   ./install.sh remove     unloads it and takes everything away again
# DKMS builds it again for each kernel the system installs, so a kernel update needs no second run; a change to
# vramio.c does (this script replaces the registered source).
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
NAME=vramio VERSION=1.0
SRC="/usr/src/$NAME-$VERSION"
CONF="/etc/modules-load.d/vramio.conf"
# By path: /usr/sbin is not on a user's PATH here.
DKMS=/usr/sbin/dkms

if [ "$(id -u)" != 0 ]; then
  [ -x "$DKMS" ] || { echo "dkms is not installed: sudo zypper install dkms" >&2; exit 1; }
  exec sudo "$0" "$@"
fi
rmmod "$NAME" 2>/dev/null || true
# The copy a first version of this script put there by hand; DKMS's own goes to .../updates.
rm -f "/lib/modules/$(uname -r)/extra/$NAME.ko"
"$DKMS" remove "$NAME/$VERSION" --all > /dev/null 2>&1 || true
rm -rf "$SRC"
if [ "${1:-}" = remove ]; then
  rm -f "$CONF"
  depmod -a
  echo "vramio removed"
else
  install -d "$SRC"
  install -m 0644 vramio.c vramio.h Makefile dkms.conf "$SRC/"
  "$DKMS" add "$NAME/$VERSION"
  "$DKMS" install "$NAME/$VERSION"
  echo "$NAME" > "$CONF"
  modprobe "$NAME"
  ls -l /dev/vramio
  echo "vramio installed through DKMS; it loads at boot ($CONF) and is rebuilt on kernel updates"
fi
