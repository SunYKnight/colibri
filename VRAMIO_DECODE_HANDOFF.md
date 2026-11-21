# vramio decode: handoff (wip, stopped on budget)

Branch `dsv41-speed/vramio-decode-wip`, one `wip:` commit on top of 19bebde6. Nothing here was run or measured.
Only `make VK=1 -j8 deepseek_v41` was attempted on this state (see the commit body for its result).

## Design decided
- Decode's raw slots ARE the prompt's raw streaming slots (`T.st[]`, one exported arena): with
  `COLI_VK_VRAMIO_DECODE=1` they are not lent to the residents after a prompt (`vkt_stream_lend` must return
  early when `rd_keeps()`), so no second arena and no backend change. Cost: the residents lose the lent places
  (decode growth sees ~0.6 GB less free VRAM).
- A slot keeps its expert until evicted (LRU by last route): "raw residency" is this LRU cache. An expert found
  whole in a slot joins batch A (the resident batch) in `issue()`.
- Misses and the split go to a second batch B. Only one batch can be in flight on the tier queue, so
  `rd_submit` joins A first, copies its rows out of the scratch (`RD.ya`), then submits B with the single-batch
  call: same recorder (`xb_record_submit`), same kernels, so the same bits as a resident's batch.
- Engine protocol a layer: `vkt_rd_guess` (lookahead, before attention) -> `vkt_issue` -> `vkt_rd_take` ->
  CPU share in one-expert pieces with `vkt_rd_poll`/`vkt_rd_issue(taken, 0)` between pieces ->
  `vkt_rd_issue(taken, 1)` -> `vkt_join`. One-row steps only (S == 1), K <= 16.
- Split count k: `rd_split`, minimises max(c_ms * CPU experts, drive ETA) + b_ms from measured CPU ms/expert
  (EMA, steps without a disk wait), per-drive bandwidth EMA and queue-end estimate (`VrDrive.bw/busy`), B's ms.
  No split until c_ms is measured. `COLI_VK_VRAMIO_SPLIT=auto|0|n|all`, `COLI_VK_VRAMIO_GUESS=0/1`,
  `COLI_VK_VRAMIO_STRIPE=0/1`.
- Striping: new optional `VktConfig.raw_stripe` (same signature as `raw_plan`): the engine splits an expert's
  large read over every qualifying replica (4096-aligned pieces, shares from `g_mir_cut`), so one expert
  arrives at the summed rate (~1.3 ms instead of 2.6-3.4).
- Tier promotions / warm start by vramio: NOT simple (residents are pool tensors with f32 scales); left out.

## Coded (c/vk_tier.h, c/vk_tier.c), unverified
- `vk_tier.h`: `VktRdStats`, `VktConfig.raw_stripe`, `vkt_rd_on/guess/take/poll/issue/stats` + stubs.
- `vk_tier.c`: `VrJob.rs` (per-slot read counts), drive `bw`/`busy`, reader threads empty their own queue;
  `rd_reset()` in `raw_close` and `st_fill_raw`; the whole "decode's raw slots" section (`RD`, `rd_prepare`,
  `rd_sync`, `rd_victim`, `rd_read`, `rd_eta`, `rd_split`, `rd_begin`, `rd_issued`, `rd_submit`, `rd_join`,
  `rd_row`, `rd_end`, the public `vkt_rd_*`) and non-Linux/CUDA stubs.

## Missing (nothing below exists yet)
1. `issue()` hooks: after `quiesce()` and the `issue_big` test call `rd = S == 1 && rd_begin(layer, n)`; in
   the group loop take a non-resident expert when `rd_hit(layer, e) >= 0` (bex = `T.st[sl].ex`, set
   `RD.dcls[i] = 1`); after the submit call `rd_issued(layer, n, idx, taken, rows0)`.
2. `vkt_join()` hooks: `ok = rd_join(t0) && ok` after A's join; rows fall back to `rd_row(i)`; `rd_end()`
   after the rows loop; skip the balance update when B ran.
3. `vkt_stream_lend`: `|| rd_keeps()` in its early return. `vkt_shutdown`: `rd_reset()` before the slots are
   freed, free `RD.s`, `RD.ya`. `vkt_report`: a "decode raw slots" fragment from `RD.st - RD.rep`.
4. Engine (`deepseek_v41.c`): `moe_vk_block` protocol above (recompute A and B draws when the join fails);
   `v41_raw_stripe`; `vkt_rd_guess` in `v41c_look_take` and forward_full's lookahead, skipping
   `expert_prefetch` for `took[j]`.
5. Tests: tiny gate (prompt-len 1 so every step is one row): all experts resident (old route) vs
   `SPLIT=0` misses only vs `GUESS=0 SPLIT=all`, logits by `cmp`; copy and /dev/vramio fills; ASan/UBSan.
6. `speedtests/vramio_decode.sh` (arms base, base again, miss, split), CHANGELOG, docs/ENVIRONMENT.md.

## Known open points
- `rd_begin`..`rd_end` and the static hooks are unused until step 1-2: the build warns about unused statics.
- `vkt_rd_issue`'s last branch (B the only batch and sent back to the CPU) clears `T.inflight` by hand: check.
- Guess reads are not cancellable; a wrong guess delays the next read by one job.
- The kernel module was not changed: nothing for the user to run with sudo.
