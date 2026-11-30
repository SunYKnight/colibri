# vramio

A Linux kernel module: `/dev/vramio` reads a file with O_DIRECT straight into a buffer pinned in the GPU's memory
(NVMe to GPU over PCIe peer to peer), so the bytes never pass through system RAM. The DeepSeek V4.1 engine uses it
with `COLI_VK_VRAMIO=1` (prompt experts) and `COLI_VK_VRAMIO_DECODE=1` (decode misses); see `docs/ENVIRONMENT.md`
and `CHANGELOG.md`. Without the module the engine reads experts into RAM as before.

**License: GPL-2.0** (`vramio.c`; `vramio.h` GPL-2.0 WITH Linux-syscall-note), unlike the Apache-2.0 rest of this
repository. It is a separate program loaded into the kernel, not linked into the engine.

Tested on one machine only: openSUSE, an AMD Radeon RX 6900 XT (amdgpu, RADV) and Samsung 980 PRO drives, on ext4
and btrfs (a btrfs file with checksums does not qualify for direct reads; the engine skips it). It needs the GPU's
memory visible through the PCI BAR (resizable BAR / Above 4G decoding on) and an IOMMU setup that allows peer to peer.
**A fault in a kernel module can freeze the machine: save open work before loading it.**

## Install

Needs the kernel headers for the running kernel and `dkms`.

```
./install.sh          # sudo: registers the source with DKMS, builds, loads it now and at every boot
./install.sh remove   # unloads it and removes everything again
```

DKMS rebuilds it for each new kernel.

## Check it before use

```
make
./run_probe.sh /path/to/model-00010-of-00048.safetensors [/other/drive/same-file ...]
```

Loads the module for the test only, reads 128 MiB of each file into VRAM, compares the bytes with a normal read and
prints the speeds, then unloads it. Stop any running model first.
