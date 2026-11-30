# Quickstart: DeepSeek V4.1 Flash on one AMD GPU

From a downloaded release to a running OpenAI-compatible server, with this fork's measured settings. Upstream's
general guide is [deepseek-v41.md](deepseek-v41.md); every switch the start script sets is explained in
[ENVIRONMENT.md](ENVIRONMENT.md) and measured in [CHANGELOG.md](../CHANGELOG.md).

## What it needs

| | Tested | Minimum, roughly |
|---|---|---|
| OS | openSUSE, Linux 7.3 | Linux (vramio is Linux only) |
| GPU | AMD Radeon RX 6900 XT, 16 GB, Mesa RADV | a Vulkan 1.2 GPU with 16 GB; other cards untested |
| RAM | 64 GB, no swap | 32 GB works with a smaller cache and context, and slower |
| Disk | Samsung 980 PRO (PCIe 4.0 NVMe), 3 copies of the model | one fast NVMe with 520 GB free |
| CPU | Ryzen 9 5900X, 12 cores | AVX2 |

What it does with that, measured on the tested machine: prompts at ~180-200 tokens/s, answers at ~6 tokens/s on
long replies (3-4.5 at 120k tokens of context). The model reads its experts from the disk, so the disk's speed
and the RAM's size decide most of it.

## 1. Build tools

gcc with OpenMP, make, the Vulkan headers, and a shader compiler (`glslc`; where the distribution has only
libshaderc, as openSUSE, the build makes its own from `c/tools/glslc_shim.c`), Python 3.

```
sudo zypper install gcc make vulkan-devel shaderc-devel python3          # openSUSE
sudo apt install build-essential libvulkan-dev glslc python3 python3-venv  # Debian / Ubuntu
```

## 2. Build the engine

```
make -C c deepseek_v41 VK=1 ARCH=native
```

About 30 s. `ARCH=native` builds for this machine's CPU: build on the machine that runs it.

## 3. Download the model

[dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8)
on Hugging Face, 510 GB in 48 files, onto the fastest drive. One drive is enough; a copy on a second drive
(`--mirror`, step 6) made reads ~9% faster on the tested machine.

```
python3 -m venv ~/.venvs/dsv41
~/.venvs/dsv41/bin/pip install huggingface_hub transformers tokenizers numpy sympy
~/.venvs/dsv41/bin/hf download dealignai/DeepSeek-V4.1-Flash-1017-UNCENSORED-FP8 --local-dir ~/models/dsv41
```

The download resumes where it stopped when started again. The official, not uncensored checkpoint
([deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)) has the
same layout and works the same way.

## 4. Prepare it, once

```
~/.venvs/dsv41/bin/python c/tools/prepare_dsv41.py --model ~/models/dsv41
```

Writes `dsv41_engram.json` (about 1 MB) beside `config.json`. The engine does not start without it.

## 5. vramio, optional

Reads experts from the drive straight into the GPU's memory, ~20% faster answers. A kernel module: Linux, root,
the kernel headers and `dkms`, and Resizable BAR (Above 4G decoding) on in the BIOS. See [vramio/README.md](../vramio/README.md).

```
cd vramio && ./install.sh
```

Without it everything works, the experts just go through RAM.

## 6. Start

```
scripts/run_dsv41_amd.sh ~/models/dsv41
```

Loads in 10-60 s and serves `http://127.0.0.1:8000/v1` (OpenAI's chat completions API). It prints the RAM,
cache, context and whether vramio is used. A first test:

```
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek-v4.1-flash-colibri", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 40}'
```

The first answer is slow (its experts come from the disk); later ones get faster as the cache fills.

Options: `--port N`, `--host ADDR` (anything but localhost needs an API key, see upstream's [api.md](api.md)),
`--mirror DIR` for a copy of the model on a second drive (reads are split over both). Environment: `RAM_GB`,
`CAP`, `CTX`, `V41_RAM_FREE_GB`; `scripts/run_dsv41_amd.sh --help` lists them.

## When something goes wrong

| Symptom | Cause, fix |
|---|---|
| `no dsv41_engram.json` | step 4 |
| `the engine is not built` | step 2 |
| the process ends during a long prompt, `oom_kill` in `/proc/vmstat` | RAM ran out: lower `RAM_GB` (e.g. `RAM_GB=40`), or raise `V41_RAM_FREE_GB` when other programs grow |
| `[v41] RAM guard:` lines | normal: other programs took RAM, the cache gave some back; answers get slower, not wrong |
| very slow answers (under 1 token/s) | the model is on a slow drive (USB, HDD, network): it needs NVMe |
| `vramio is not loaded` | step 5, or ignore it |
| errors mentioning Vulkan or the device | `COLI_VULKAN=0` runs everything on the CPU (much slower) to tell the GPU path apart |
