# vramio decode: one read a miss

Branch `dsv41-speed/vramio-policy` from 26c9b1fa. Numbers: `speed_vramio_decode_{base,x1,x2,x3}.log` (V4.1 Flash,
2.4k prompt + 99 tokens, `--cap 56`) and `~/src/vramio-next/meas/a1.log` (probe, 2026-11-22).

## What bounds a read
- Into VRAM the GPU's link bounds it: root port 00:03.1 runs x8 at 16 GT/s (the slot shares its lanes with the
  990 PRO's). Three drives give 13.97 GB/s into VRAM (any piece from 32 MiB, any placement), 19.16 GB/s into RAM;
  VRAM and RAM fed at once 19.2 to 19.35 GB/s in all. An 18.8 MB expert: 1.34 ms into VRAM, 0.98 ms into RAM.
- CPU copies through the BAR: RAM to VRAM 11.3 GB/s (one thread or twelve), VRAM to RAM 0.03 GB/s a thread
  (0.33 with eight). A readback through the mapping is no way to make the RAM copy.

## Where the drive bytes go (x1, a token of 240 routes, 239.4 ms)
| | experts | MB | drive ms at the rates above |
|---|---|---|---|
| resident / held in a raw slot / RAM (CPU, 0.60 ms each) | 27.6 / 2.4 / 138.1 | 0 | 0 |
| misses and guesses read into VRAM | 75.0 landed (79.2 queued) | 1411 | 101 |
| the same experts read again into RAM (lazy) | 68.4 | 1285 | 67 |
| base for comparison: misses 40.2 + prefetches 31.7 into RAM | 72.0 | 1353 | 71 |

The drives are busy 168 of 239 ms. A read into VRAM takes 3.24 ms queued to whole (1.34 alone); the token waits
56.9 ms for reads. x2 (4 MiB lazy pieces): reads 4.23 ms, wait 69.9 ms, token 259.5 ms: about 13 ms of wait and
20 ms a token for each ms a read takes longer.

## The policy
1. One read a miss. The floor is the 72 experts a token neither cache holds: 1.35 GB (1.4 with wrong guesses).
2. Who gets the read is the RAM cache's own eviction order (`v41_ram_keeps`): the cache would keep the expert
   (a slot free in its layer, or an expert there colder by heat) or the copy is the next victim. 37% of today's
   lazy copies are routed again within the turn (2509 of 6767); the rest are read for nothing.
   - `COLI_VK_VRAMIO_KEEP=3`: the lazy RAM copy only for experts the cache would keep.
   - `COLI_VK_VRAMIO_KEEP=4`: such an expert is read into RAM alone (the lookahead's prefetch or the route's
     read; the CPU computes it, the tier notes it as before), the others into a raw slot alone. Both sinks
     are fed at once, so the link carries only the cold experts.
3. Raw slots are no denser than residents: 17.9 MiB of file bytes + 4.2 MiB of f32 scales against 21.1 MiB, so
   decode's 1.5 GiB of room is 69 raw slots or 72 residents. A resident serves 0.20 routes a token, a raw slot
   0.075 today. Under 3 and 4 the slots are the cold experts' only home: `COLI_VK_TIER_STREAM_SLOTS` (32; each
   32 more take 0.69 GiB during a prompt) is the knob to measure, not a rebuild of the tier.

## Estimate (13.97 GB/s into VRAM)
| policy | drive MB a token | ms a token |
|---|---|---|
| x1 measured (KEEP=1) | 2696 | 239.4 |
| KEEP=3, 37% kept | 1890 | 223 to 233 |
| KEEP=4, 20 to 37% kept | 1400 | 207 to 221 |
| every miss into VRAM, RAM copy by a device copy (not written) | 1410 | 215 to 219 |

From the x1/x2 slope and a layer's path (CPU share 2.16 ms, wait 1.42 ms, second batch 0.25 ms); +-10 ms.
Under 4 a kept miss adds 0.6 ms of CPU and its read to the CPU's share, and the reads into VRAM (1.2 a layer,
about 1.9 ms each without the lazy reads) end inside that share. Left after it: 138 experts a token on the CPU
(83 ms) and 1.34 ms a read into VRAM.

## Written and checked
- `COLI_VK_VRAMIO_KEEP=3` and `4` (`deepseek_v41.c`: `v41_ram_keeps`, `v41_rd_keep`, `moe_vk_block`,
  `lookahead_read`, `vk_ram_takes`; `vk_tier.c`: `rd_rams` in `vkt_rd_guess` and `vkt_rd_take`;
  `VktConfig.ram_takes`). Default `1` unchanged.
- `tests/dsv41_vramio_decode.sh <dir>`: all earlier cases, `heatg` (KEEP=3, logits bit for bit), `heat` and
  `once` (KEEP=3 and 4 with a cache of 4 a layer: the reference's tokens, both routes, reads at the route),
  by copy and by `/dev/vramio`.
- Measured on the real model (branch `dsv41-speed/final`, the prompt switches and `COLI_VK_VRAMIO=1` in both
  arms, replies identical at temperature 0): KEEP=3 against decode without vramio, 2.4k prompt + 100 tokens
  272.5 / 272.1 -> 228.6 / 226.6 ms a token (drive MB a token 1608 into VRAM + 627 into RAM, a read 3.2 ms,
  77.8 misses and 131 CPU experts a token); 400 tokens 215.3 -> 170.8; at 120k of context 288.7 -> 219.7
  (there `COLI_VK_VRAMIO` in the second arm only). KEEP=1 measured 240.7, KEEP=4 246.3 (one run each, before
  the merge).

## Not written
- RAM copy by a device copy (raw arena to a host-visible staging buffer on the tier's queue, the slot pinned
  until it lands, the lazy reader taking the staging's bytes): the link's other direction, no drive time.
- One LFU over raw slots and residents: `rd_victim` by `score()` is a few lines, but the slots are a prompt's
  again at each prompt (`st_fill_raw` resets them), so it pays only with slots that outlive a prompt.
