# vramio decode: state

Branch `dsv41-speed/vramio-decode-wip`. `COLI_VK_VRAMIO_DECODE=1` beside `COLI_VK_VRAMIO=1`, off by default.
Verified on the tiny fixture only, with the copy fill (`COLI_VK_VRAMIO=copy`); `/dev/vramio` was absent.
Not measured on the real model.

## Done
- Miss step: `issue()` opens a one-row step (`rd_begin`), an expert whole in a raw slot joins batch A;
  `vkt_rd_take` reads the others RAM does not hold into slots; batch B after the CPU's share; `vkt_join`
  returns both batches' rows. `moe_vk_block` drives it; a failed read's draw goes back to the CPU.
- `COLI_VK_VRAMIO_KEEP` (on): the RAM cache reads a miss as well, behind the step (`expert_prefetch`), so the
  cache and the tier's promotions (which need the CPU to compute an expert once) go on as before.
- `COLI_VK_VRAMIO_GUESS` (on): `lookahead_read` (both lookahead sites) calls `vkt_rd_guess` before
  `expert_prefetch`; a guessed expert whole before its route is batch A's.
- `COLI_VK_VRAMIO_STRIPE` (on): `v41_raw_stripe` cuts the largest read over every qualifying replica, shares
  from `g_mir_cut`.
- `COLI_VK_VRAMIO_SPLIT` (`auto`): `rd_split`; batch B is submitted beside the shared expert when its reads
  are whole (`vkt_rd_cpu_done`, `vkt_rd_poll`, `vkt_rd_issue(taken, 0)`). The CPU's share stays one piece:
  one-expert pieces would give up the FP4 group kernel.
- `tests/dsv41_vramio_decode.sh <dir with direct I/O>`: logits bit for bit against every expert resident, by
  route (miss, held, split, guess, stripe); mixed and auto decode the reference's tokens. `BIN=` for an
  ASan/UBSan build.
- `speedtests/vramio_decode.sh` (app directory): arms base, miss, split.

## Open
- Run the gate with `/dev/vramio` loaded (it adds the `vramio` cases by itself), then the speed test.
- An expert served from a raw slot is never noted to the tier, so it is promoted only after the CPU computed
  it from RAM (KEEP). With `COLI_VK_VRAMIO_KEEP=0` nothing is promoted through misses.
- KEEP and the guess read a miss twice (RAM and VRAM): the drives' load a token doubles for misses.
- The split's model has no measured value before the first clean CPU step and counts the shared expert out;
  whether `auto` gains on the real model is unmeasured. `COLI_VK_VRAMIO_SPLIT=0` is the miss step alone.
- Guess reads are not cancellable; a wrong guess delays the next read by one job.
- Deeper lookahead (`V41_LOOKAHEAD_DEPTH`) reads into RAM only.
- The kernel module is unchanged: nothing to run with sudo beyond loading it.
