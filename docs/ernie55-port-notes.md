# ERNIE 5.5 Flash: architecture delta against deepseek_v41.c

Research notes for the port (sources: HF config and index, baidu/vLLM-ERNIE `main`, llama.cpp PR #31925 and
issue #33577). Items marked UNCONFIRMED were not traceable to source.

## Settled by the reference (c/tools/ernie55_ref.py), overriding what follows

Checked against llama.cpp PR #31925 on the tiny fixture: 40 tokens max |dlogit| 2e-5, 600 tokens (sparse DSA path)
1.3e-4, 2400 tokens 3.5e-4 with both on the same expert/indexer picks (three near-ties flip otherwise).

- **HCA RoPE:** one YaRN table at `compress_rope_theta` (160000) for queries, keys, compressed latents and the
  inverse rotation; YaRN always on, its magnitude scaling off. `rope_theta` (8e6), without YaRN, is the DSA layers'
  and their indexer's only. Latents are rotated at their group's first position. (The table row "RoPE/YaRN" below,
  "two YaRN'd tables, 8e6 window / 160000 compressed", is wrong.)
- **`qk_norm_type: per_head`:** HCA layers RMS-normalize every 512-wide query head after `wq_b`, no weight, before
  RoPE (DeepSeek-V4 base class; llama.cpp). DSA layers have none.
- **Compressor APE:** stored `[ratio, head_dim]`, added to the gate score at slot `pos % ratio` before the softmax
  over the group's 128 slots (vLLM V4 compressor, llama.cpp, colibri's `deepseek_v4.c` agree).
- **DSA:** window = the last 128 positions including the query; the indexer scores only older ones; dense while
  `seq - window <= index_topk`; MLA scale `qk_head_dim**-0.5`; `kv_b_proj` per head as qk_nope rows then v rows.
- **Grouped `wo_a`:** the flattened head outputs cut into `o_groups` equal slices.
- **Ties:** expert and indexer picks break ties at the lowest index (vLLM's routing kernel).
- `csa_dense_mode`, `use_attn_merger`, `use_fast_hadamard`: read by neither source; the Hadamard rotation leaves
  q·k unchanged and is skipped.

## Summary

ERNIE 5.5 Flash (`ernie5_5_moe`, 43 layers, hidden 4096, vocab 201,216, 512 experts, FP8 dense / MXFP4 experts) really is a DeepSeek-V4 hybrid: its 37 HCA layers are the V4.1 attention block (q-LoRA MQA, 512-dim K=V head, compressor ratio 128, 128-token window, grouped o-LoRA output, per-head sinks) plus three additions — a sigmoid output gate from the q-latent, a VHA head mix (`I + V Uᵀ`, foldable), and a per-layer compressor APE. Its 6 DSA layers (compress_ratio −2 at layer ids 7, 14, 21, 28, 35, 42) are absorbed MLA with a per-layer lightning indexer (top-2048 + 128-token window) and sinks — a layer kind `deepseek_v41.c` does not have at all. mHC carries over except for one formula change (pre-norm factor) and one structural change (unshifted pre-mix + a learned trunk mHC head). The MoE is new in formula (split-feature sigmoid routing, learnable per-expert scale, latent 2048 expert space, `situ` activation) but plugs into the existing expert cache/MXFP4 machinery unchanged — ERNIE's expert format is the same MXFP4-with-UE8M0-group-32 colibri already streams. No engram, no candidate blocks, no cross-layer KV/index sharing: several of V4.1's most delicate subsystems are simply deleted for this model. DSpark carries over structurally (same ring/markov/confidence design) with new sizes and three real deltas (taps, rope table, own mHC head, full-size expert set).

---

## 1. Forward pass of one layer, as vLLM-ERNIE computes it

### 1.1 Embedding and stream init
`model.embed_tokens` → `[T, 4096]`. The first layer's mHC-pre expands it to `hc_mult = 4` streams (`mhc_pre_broadcast_tilelang`, with `fn_broadcast = hc_attn_fn.view(-1, hc, H).sum(dim=1)` since all streams are equal) — `nvidia/model.py` `Ernie5_5DecoderLayer.forward` ("First layer: expand the token embedding to hc_mult streams") and `finalize_mhc_broadcast_weights`.

### 1.2 mHC (hyper-connections), hc_mult 4, sinkhorn 20
Per sub-block (attn and ffn), exactly as in `mhc_kernels.py` `mhc_pre_big_fuse_tilelang`:

1. `flat = streams [4·4096]`; `mixes = hc_fn @ flat` (24 = (2+4)·4 rows), scaled by **`rms = 1 / (sqrt(mean(flat²)) + rms_eps)`** — the ε is **outside** the sqrt (`mhc.py` module docstring; kernel line `rms[0] = 1.0 / (T.sqrt(rms[0]/rms_numel) + rms_eps)`).
2. `pre[j] = sigmoid(mixes[j]·scale[0] + base[j]) + hc_eps`; `post[j] = 2.0 · sigmoid(mixes[4+j]·scale[1] + base[4+j])` (`hc_post_alpha = 2.0`, `model.py Ernie5_5DecoderLayer.__init__`); `comb = mixes[8:]·scale[2] + base[8:]`.
3. Sinkhorn: `comb = softmax(rows) + eps`, then `/= (colsum + eps)`, then `(iters−1)` × {`/= (rowsum+eps)`, `/= (colsum+eps)`}, 20 iterations.
4. Block input = `Σ_j pre[j]·stream_j`, then the block's RMSNorm (`attn_norm`/`ffn_norm`) fused in. **The collapse uses the current site's `pre`** (default path: `save_pre_mix=False`).
5. After the block: `streams' = comb ᵀ-mix of residual streams + post[j]·block_out` (`mhc_fused_post_pre_tilelang`; same math as `coli_hc_post`).

Final: after the last layer, `mhc_post`, then a **learned mHC head** `model.mhc_contract.{hc_head_fn [4, 16384], hc_head_base [4], hc_head_scale [1]}`: `hidden = Σ_j (sigmoid(mix_j·scale+base_j)+eps)·stream_j` with the **V4 RMS factor** `rsqrt(mean+eps)` (llama.cpp `ernie5-5.cpp` header comment: "the per-layer pre-norm factor is 1/(sqrt(mean(x^2))+eps), the head keeps the V4 one"; `hc_head_fused_kernel_tilelang` call in `model.py Ernie5_5Model.forward`). Then `model.norm` (RMS), `lm_head`, multimax.

### 1.3 HCA attention (37 layers, compress_ratio 128, head_dim 512)
Class `Ernie5_5HCAAttentionMixin(DeepseekV4Attention)` (`nvidia/attention.py`). Dims: 64 heads × 512 (nope 448 + rope 64), K=V single 512 vector (MQA), `q_lora 1024`, `o_groups 8`, `o_lora 1024`, window 128, per-head `attn_sink` folded into the softmax denominator. Base pipeline = DeepSeek V4: `x → wq_a → RMS(q_norm) → qr → wq_b → q`; `x → wkv → RMS(kv_norm) → kv`; RoPE on the last 64 dims; attention over {window ring, this layer's compressed latents (all of them — HCA has no indexer; dense over compressed)}; inverse RoPE on the output heads; block-diagonal `wo_a` per group; `wo_b`. RoPE: YaRN (`rope_scaling` factor 16, original 65536, β 32/1, `config.json`) on `rope_theta 8e6` for raw positions and `compress_rope_theta 160000` for latents; `rope_interleave: true`.

ERNIE additions on top (from `Ernie5_5HCAAttentionMixin.forward`):
- **Gated attention**: `gate = sigmoid(o_gate(qr))` where `o_gate: q_lora → o_groups·o_lora` (`gated_attn_use_q_lora`; weight `self_attn.gate_proj`), multiplied into the grouped low-rank output **before** `wo_b` (`_gated_wo_b`; llama.cpp `deepseek4.cpp build_attention_impl`: `oa = ggml_mul(oa, sigmoid(wqkv_gate @ qr))`).
- **VHA**: `o[h] ← Σ_g m[h,g]·o[g]`, `m = I + V Uᵀ`, rank 16 (`VHAPostMix`, `VHA_RANK = 16`), folded once after loading (`fold_vha`). Acts on the head axis; inverse RoPE acts on the dim axis, so order with de-rope is free (comment in `forward`).
- **Compressor** is V4's `DeepseekCompressor` and has an **`ape` tensor** `[head_dim, ratio]` (checkpoint `compressor.ape`; llama.cpp `attn_comp_ape {n_embd_head, ratio}`) besides wkv/wgate/norm.
- **Sinks** on every layer (`attn_sink [64]`, mapped from `core_attention.attn_sink`).

### 1.4 DSA layers (6 layers, compress_ratio −2): MLA + indexer
`Ernie5_5DSAAttention` (`nvidia/attention.py`), dims from `hybrid_mla_*`: 64 heads, q_lora 1024 (shared `fused_qkv_a_proj` = q_a + kv_a_with_mqa), kv_lora 512, qk_nope 192, qk_rope 64, v_head 256. Flow (its `forward`):
`q_c = RMS(q_a(x))`; `gate = o_gate(q_c)` (→ 64·256, sigmoid later); `q = q_b(q_c)`; `kv_c = RMS(kv_a)`, `k_pe` rope'd **interleaved** (`is_neox_style=False`), plain RoPE at `rope_theta` — **no YaRN** (`config.py mla_rope_parameters`: "YaRN is HCA-only"). Absorbed MLA: `kv_b` split into `k_b`/`v_b` (`mqa_split_kv_b_proj`; llama.cpp folds `q_nope @ k_b` → 512-dim query against the latent). Cache row = `[kv_c 512 | k_pe 64]` (+ the indexer key alongside: llama.cpp packs `[kv | rope | idx_k]` in one row). Attention over **indexer top-2048 ∪ last-128 window** (`merge_swa_topk`), scale `1/sqrt(256)`, per-head sink `softmax_offset` in the softmax denominator (`Ernie5_5FlashMLASparseImpl`, `add_full_attention_sink_bias`). Then VHA mix on the 256-dim value heads, `out = o_proj(o · sigmoid(gate))`.

**Indexer** (`Ernie5_5Indexer`): 64 heads × 128; `q = wq_b(q_c)`; `k = LayerNorm(wk(x))` (**with bias**, `k_norm.bias` in the index); partial **NEOX** RoPE on the **leading** 64 dims of each 128-dim head (`is_neox_style=True`, `partial_rotary_factor = 64/128`), at plain `rope_theta`; Hadamard rotation of q and k (orthonormal — only matters for the FP8/FP4 quantized cache; llama.cpp skips it); `weights = weights_proj(x) · head_dim^-0.5 · n_head^-0.5`; score(token) = `Σ_h relu(q_h·k) · w_h`; it scores only tokens **older than the sliding window** (`Ernie5_5IndexerMetadataBuilder` subtracts `window` from `cu_seqlen_ke`/decode seq_lens); keeps `index_topk = 2048`; the window indices are appended afterwards. Below `top_k + window` cache cells attention is dense (llama.cpp `build_inp_dsv4` comment).

### 1.5 FFN: dense layer 0, latent MoE layers 1–42
`first_k_dense_replace = 1`: layer 0 is a dense situ-GLU MLP, inter 14336 (`Ernie5_5MLP`).

MoE (`nvidia/moe.py Ernie5_5MoE`), per token:
1. **Routing** (`moe_split_feature_routing`, the "Multi-Router" of arXiv 2610.40577): two independent routers in one `[2E, H]` fp32 GEMM; `scores = sigmoid(l0) + sigmoid(l1)` (`split_sigmoid_sum`).
2. Select top-10 by `scores + e_score_correction_bias` (bias picks, never scales — `_ernie5_5_routing_torch`); weights are the **plain** selected scores.
3. `norm_topk_prob`: `w /= clamp_min(Σw, 1e-20)`.
4. `w *= gate.routed_scaling_factor_param[expert_id]` — a **learnable per-expert fp32 vector** (`routed_scaling_factor_learnable`; the scalar 3.0 in config is not used directly).
5. **Latent space** (`moe_latent_size 2048`): `routed_in = fc1_latent_proj(hidden) [4096→2048]`; each expert is a situ-GLU `w1/w3 [2048→2048]`, `w2 [2048→2048]`; weighted combine; then (`latent_moe_use_norm`) `latent_norm` RMS + `fc2_latent_proj [2048→4096]` (`Ernie5_5RoutedOutputTransform`: norm+up run **after** the combine).
6. **Shared expert** (1, inter 2048): situ-GLU on the **original** hidden; summed with the routed output.

**situ** (`hidden_act: situ`, β=4.0, linear_β=25.0), exact formula (llama.cpp `llm_graph_context::build_ffn`, `LLM_FFN_SITU`):

```
situ(gate, up) = [ β·tanh(gate/β) · sigmoid(gate) ] · [ lβ·tanh(up/lβ) ]
```
(with `lβ>0`; the up-side clamp is skipped if `lβ ≤ 0`). vLLM uses `SituAndMul(beta, linear_beta)` with the same parameters (`moe.py Ernie5_5MLP`).

### 1.6 lm_head / multimax
`multimax: "lm_head"` — learned buffers `model.lm_head.multimax_ranges [4]`, `multimax_ts [4]`; applied to fp32 logits **in this op order, no FMA contraction** (`model.py Ernie5_5ParallelLMHead.multimax`):

```
y = x + t0·relu(r0 − x) + t1·relu(x − r1) + t2·relu(r2 − x)² + t3·relu(x − r3)²
```

---

## 2. Weight tensors per layer kind (from `model.safetensors.index.json`) and quantization

Quantization (`config.json quantization_config`): dense = FP8 e4m3, `weight_block_size [128,128]`, `scale_fmt ue8m0`, every FP8 matrix has a sibling `*_scale_inv`; experts = **MXFP4** (`expert_dtype`), packed 2 values/byte + one UE8M0 byte per 32 values (`attention.py`: "MXFP4 stores two values per byte plus one UE8M0 byte per 32 values"). fp32 (no scales): mHC tensors, `attn_sink`/`softmax_offset`, VHA U/V, compressor `ape` (1-D/outlier), gate/router weights, `e_score_correction_bias`, `routed_scaling_factor_param`, multimax buffers, norms (bf16/fp32).

**Global**: `model.embed_tokens.weight [201216,4096]`, `model.norm.weight`, `lm_head.weight [201216,4096]`, `model.lm_head.multimax_{ranges,ts} [4]`, `model.mhc_contract.hc_head_{fn [4,16384] stored [in,out] → transpose, base [4], scale [1]}`.

**Every layer i** (HCA and DSA): `input_layernorm.weight`, `post_attention_layernorm.weight`, `self_attention_hyper_connection.{mapping_proj.weight [24,16384] stored [in,out], bias [24], alpha_pre/alpha_post/alpha_res [1] each}`, same for `mlp_hyper_connection.*`, `self_attn.gate_proj.weight(+scale_inv)`, `self_attn.vha_postmix_U [64,16]`, `vha_postmix_V [64,16]`.

**HCA layer** (e.g. layer 0/1): `self_attn.linear_q_down_proj [1024,4096]`, `q_layernorm [1024]`, `linear_q_up_proj [32768,1024]`, `linear_kv_proj [512,4096]`, `kv_layernorm [512]`, `linear_o_group_proj` (**no `.weight` suffix**; + `linear_o_group_proj_scale_inv`) `[8·(4096→1024) block-diag]`, `o_proj [4096,8192]`, `core_attention.attn_sink [64]`, `core_attention.compressor.{ape [512,128], linear_wkv [512,4096], linear_wgate [512,4096], norm [512]}` (all FP8 mats + `_scale_inv`). Shapes inferred from config dims + llama.cpp `load_arch_tensors`; the index gives names only — shapes **derived, not read from shard headers**.

**DSA layer** (e.g. layer 7): `self_attn.q_a_proj [1024,4096]`, `q_a_layernorm`, `q_b_proj [64·256,1024]`, `kv_a_proj_with_mqa [576,4096]`, `kv_a_layernorm [512]`, `kv_b_proj [64·(192+256),512]`, `o_proj [4096,16384]`, `gate_proj [16384,1024]`, `core_attention.softmax_offset [64]`, `core_attention.indexer.{wq_b [8192,1024](+scale_inv), wk [128,4096], k_norm.weight+bias [128], weights_proj [64,4096]}`.

**MoE block** (layers 1–42 and each `model.mtp.N`): `block_sparse_moe.{gate.weight [512,4096] fp32, gate.weight_1 [512,4096] fp32, e_score_correction_bias [512], gate.routed_scaling_factor_param [512], fc1_latent_proj [2048,4096](+scale_inv), fc2_latent_proj [4096,2048](+scale_inv), latent_norm [2048], shared_experts.w1/w3 [2048,4096], w2 [4096,2048] (+scale_inv), experts.{0..511}.w1/w2/w3.weight (MXFP4 u8) + .weight_scale_inv (UE8M0 u8)}`.

**DSpark draft** (`model.mtp.*`): `mtp.{0,1,2}` = full HCA-style layers **without compressor tensors** (q_down/q_up/kv_proj/o_group/o_proj/gate_proj/vha/attn_sink/hyper-connections) + full 512-expert MoE (confirmed: `model.mtp.0.*` = 3116 tensors incl. expert `weight_scale_inv`); globals `model.mtp.{feature_projection.weight [4096, 3·4096](+scale_inv), feature_norm.weight, norm.weight, markov_head.markov_w1.weight` (stored `[rank, vocab]` → transpose, `dspark.py _map_weights`), `markov_head.markov_w2.weight [201216,256]`, `confidence_head.projection.weight [1, 4096+256]`, `mhc_contract.hc_head_{fn,base,scale}}`. There is **no** `context_wkv_proj` tensor: vLLM builds it by stacking each stage's `linear_kv_proj` (`dspark.py _map_weights`, shard per layer).

---

## 3. Component table: carry over / change / new

| Component | Status | Detail (formulas compared) |
|---|---|---|
| safetensors/FP8 reader | **change** | ERNIE dense FP8 uses **128×128** block scales (`weight_block_size`); V4.1's `w8_load`/header assumes 32×32 UE8M0 blocks (`deepseek_v41.c:14`, `w8_load`). Also `linear_o_group_proj` lacks the `.weight` suffix (vLLM `orig_to_new_suffix`). |
| MXFP4 expert kernel (`matmul_mxfp4`, `mxfp4_rows.h`, `experts_fp4`) | **carry over** | Same packed-FP4 + UE8M0/32 layout (`quant_config.use_ernie5_5_mxfp4_experts`; colibri doc: "fp4 layout byte-identical to mxfp4"). Only the dims change (2048×2048 in latent space vs dim×inter). |
| Expert cache / streaming / mirrors (`expert_fetch*`, `expert_slots_at`, LRU) | **carry over** | Pure infrastructure; slot sizes shrink (§7). |
| mHC sinkhorn + post (`coli_hc_split_sinkhorn`, `coli_hc_post` in `hyper_connections.h`) | **carry over** | Bit-level identical ordering: softmax+eps, col/(sum+eps), then (row,col)×(iters−1); `pre=sigmoid+eps`, `post=2·sigmoid`. Matches `mhc_kernels.py` exactly. |
| mHC pre-norm factor (`hc_mixes` in `deepseek_v41.c`, `coli_hc_pre`) | **change** | colibri: `1/sqrt(mean+eps)`. ERNIE: `1/(sqrt(mean)+rms_eps)` (`mhc_kernels.py`; llama.cpp `build_hc_pre_ernie`). The trunk **head** keeps the V4 factor. |
| mHC pre-mix application | **change** | V4.1 is *shifted*: the collapse at a site uses the **previous** site's `pre` (stream-0 select at the first; `spec_step` carries `pre_mix`, `forward_full` collapses the head with the last FFN's mix). ERNIE collapses with the **current** site's `pre` (default `mhc_pre_tilelang` path, `save_pre_mix=False`) and ends with a learned head. |
| Trunk mHC head (`mhc_contract`) | **new** (code exists for V4's DSpark: `deepseek_v4_dspark.inc` hc_head load, `v4_ds_hc_pre` analogue) | `hidden = Σ_j (sigmoid(fnⱼ·flat·rsqrt(mean+eps)·scale + baseⱼ)+eps)·streamⱼ`. V4.1 trunk has no such tensor (grep `hc_head` in `deepseek_v41.c`: none). |
| HCA attention core (`attention_run`) | **carry over** | Same q_lora→RMS→wq_b, wkv→RMS, tail-64 RoPE, MQA window ring + compressed latents, sink per head (`coli_sparse_attend_heads`), inverse RoPE on heads, block-diag `wo_a` + `wo_b` (`attn_project_out_rows`). `qk_norm_type: per_head` in config — vLLM/llama.cpp both apply q_norm on the 1024 q-latent and kv_norm on the 512 KV like V4.1; per-head semantics **UNCONFIRMED** (no consumer found). |
| Attention gate | **new** | `oa *= sigmoid(o_gate(qr))` before `wo_b` (HCA), `o *= sigmoid(o_gate(q_c))` before `o_proj` (DSA). `Ernie5_5HCAAttentionMixin._gated_wo_b`, `Ernie5_5DSAAttention.forward`. |
| VHA | **new** (tiny) | Fold `m = I + V Uᵀ` (fp32, rank 16) at load (`fold_vha`); apply `[64×64]` head mix to the output heads before/after de-rope. |
| Compressor (`compressor_run`) | **change** | colibri V4.1: per-dim softmax(wgate·x) pooling over `ratio` tokens → RMS(comp_norm); **no APE**. ERNIE adds `compressor.ape [512,128]` (per-slot additive embedding inside the group; V4's `DeepseekCompressor` — colibri's `deepseek_v4.c` plans `attn.compressor.ape`, so the V4 engine has the reference code). Exact APE placement in the gate/kv **UNCONFIRMED here** — take it from `deepseek_v4.c`'s `coli_v4_compressor_step`. Group-state/rollback logic carries over; every HCA layer owns its compressor (no `kv_source` sharing). |
| KV/index publication machinery (`published_owner`, `layer_publishes`, `shared_topk`, candidate blocks, `V41_INDEX_OWNER`) | **delete for ERNIE** | ERNIE has no cross-layer compressed-KV or top-k sharing, no candidate source, no engram. |
| Indexer scoring kernels (`index_score`, `index_score4`, `index_topk`) | **carry over** | Same `Σ_h relu(q_h·k)·w_h` and top-k-then-position-order semantics. |
| Indexer wiring (`indexer_run`, `indexer_row`) | **change** | ERNIE: per-DSA-layer; keys from **raw hidden** (`wk(x)`), **LayerNorm with bias** (V4.1: RMS no bias), partial **NEOX** rope on the **leading** 64 dims (V4.1 rotates the tail: `rope_apply(dest + ihd − rd, …)`), q from the MLA `q_c`; weights `weights_proj(x) · (128·64)^-0.5`; scores exclude the trailing 128-token window; topk 2048 over raw token positions (V4.1 scores compressed latents). Hadamard rotation is a no-op in fp32 — skip (llama.cpp does). |
| MLA attention (absorbed, `kv_b` split, sink, sparse) | **entirely new** in this engine | See §1.4. V4.1 has no MLA path at all; the DSA layer kind (incl. its KV row `[512|64|idx-key]` cache and the dense-below-`topk+window` rule) must be added. |
| RoPE/YaRN tables (`rope_correction_dim`, `rope_apply`, `rope_for`) | **carry over, new params** | Two YaRN'd tables (theta 8e6 window / 160000 compressed, factor 16, orig 65536, β 32/1) for HCA; **plus** one plain (non-YaRN) interleaved table at 8e6 for DSA/MLA q_pe/k_pe, and a NEOX-style partial application for the indexer. |
| Attention sinks | **carry over** | `attn_sink` per head already in `coli_sparse_attend_heads` (`deepseek_v41.c:3938`); DSA's `softmax_offset` is the same mechanism in the new MLA path. |
| MoE routing (`moe_gate`) | **change** | V4.1: `sqrt(softplus(score/gate_temp))`, bias-picks-not-scales, renorm +1e-20, × scalar `route_scale`. ERNIE: `sigmoid(W0x)+sigmoid(W1x)` (two routers, fp32), bias-picks-not-scales (same pattern), renorm `clamp_min(Σ,1e-20)`, × **learnable per-expert** `routed_scaling_factor_param[e]`. Selection skeleton reusable; scoring and scaling new. |
| MoE latent projections | **new** | `fc1_latent_proj` before routing/experts, `latent_norm`+`fc2_latent_proj` after the combine (non-linear, must stay after the weighted sum — `Ernie5_5RoutedOutputTransform`). |
| Expert activation | **change** | V4.1 `swiglu_one` with `swiglu_limit` clamps → ERNIE `situ` (formula §1.5) for dense FFN, shared expert, and experts. |
| Shared expert | **carry over** | 1 shared, no gate (`moe_shared_expert_gate: false`), on the original hidden, as V4.1's (`spec_load` sh_w1/w3/w2 pattern), activation changes to situ. |
| Engram | **delete** | Not in ERNIE. |
| lm_head + multimax | **change** | Head matmul identical; add multimax (fp32, exact op order §1.6). |
| Tokenizer (`tok.h`) | **change (small)** | See §5. |
| Chat template | **new renderer** | See §5. |
| DSpark | **change** | See §4. |

---

## 4. DSpark head: ERNIE vs colibri V4.1

Common structure carries over (`Spec`/`spec_load`/`spec_attention`/`spec_step` in `deepseek_v41.c`; `nvidia/dspark.py`): N stages of the backbone block, SWA-only, window ring holding the **main** stream's keys, first draft position gets the real token and the rest a noise id, Markov bias per previous draft token, sigmoid confidence per draft, verification by one batched main forward.

Deltas:

| Item | colibri V4.1 | ERNIE 5.5 | Source |
|---|---|---|---|
| block size | `spec_block` = 5 | `dspark_block_size` = **7** | config.json; `Cfg.spec_block` |
| markov rank | config `dspark_markov_rank` | **256**, tensors `markov_w1` (stored `[rank,vocab]`, transpose!) / `markov_w2` — V4.1 ckpt names were `markov_head.embed/head` | `dspark.py _map_weights`; `spec_load` |
| noise token | `spec_noise` from config | `dspark_noise_token_id` = **1024** | config.json |
| target taps | attention **input** of layers 37–39 (`main_hidden`) | **stream mean of the mhc_post reconstruction after layers 40, 41, 42** (`aux_recon.mean(dim=1)`, `model.py Ernie5_5Model.forward`; note layer 42 is a DSA layer) | |
| feature fuse | `mtp.0.main_proj [dim, 3·dim]` + `main_norm` | `model.mtp.feature_projection [4096, 12288]` + `feature_norm` (renamed to main_proj/main_norm, `_DSPARK_RENAMES`) — same math | |
| stage rope | `m->rope_window` (YaRN'd window table) | **plain RoPE at rope_theta, no YaRN** (`dspark.py`: `build_deepseek_v4_rope(..., compress_ratio=1)`, "Trained with plain RoPE … like SWA layers") | |
| stage experts | own smaller set (`spec_routed` 128, 3 active) | **full 512-expert latent MoE per stage** (index: `mtp.0.block_sparse_moe.experts.0..511`, MXFP4 + scales); top-k presumably 10 (**UNCONFIRMED**, config has no draft-specific topk) | |
| context KV | each stage's own `wkv` on `main_x` (`spec_attention`) | `context_wkv_proj` = the stages' `linear_kv_proj` stacked (`dspark.py precompute_and_store_context_kv`), then per-stage `kv_norm` — same computation, shared projection | |
| draft head | `sp->norm` RMS → `m->head`; no multimax | `mtp.norm` RMS → **own mHC head** (`mtp.mhc_contract.*`) → target `lm_head` → Markov bias → **multimax** (keeping −inf masked: `postprocess_draft_logits`) | |
| confidence | `conf_proj [1, dim+rank]`, sigmoid | same: `confidence_head.projection [1, 4096+256]`, sigmoid (`compute_confidence`) | |
| gate/guard | `spec_gate_pick_p`, 60 % guard | engine-side policy, carries over unchanged | |

---

## 5. Tokenizer and chat template

**encoding_ernie.py** (HF repo; pure-Python renderer "m200k v2p1 / chatv2p3"): specials `<|ERNIE_MASK|>` (prepended to every prompt; also what llama.cpp's converter uses as BOS — `ernie5.py set_vocab`), `<|ernie:im_start|>` / `<|ernie:im_end|>`, `<ernie:think>…</ernie:think>`, `<ernie:tool_call>` with XML-ish `<invoke name="…"><parameter name="…">…</parameter></invoke>`, `<ernie:tool_output>` (consecutive tool messages share one `tool` turn). System block: `<|ERNIE_MASK|><|ernie:im_start|>system\n` + optional `<ernie:system_setting>` (system message, agent storage, examples) + `<ernie:global_setting>` carrying `reasoning_effort=low|medium|high` (default high) and `parallel_tool_calls=True`, + `<ernie:tool_list>` JSON. Thinking: every historical assistant body is wrapped `<ernie:think>…</ernie:think>`; generation prefix is `<ernie:think>` when thinking is on, `<ernie:think></ernie:think>` when off (`_Renderer.generation_prefix`). Tool-call args sorted by key; media placeholders `<image_start><|image@placeholder|><image_end>` with ` Picture N:` counters. colibri needs a new `render_chat_ernie55` in `openai_server.py` (pattern: `render_chat_dsv41`).

**tokenizer.json**: colibri's `tok.h` loads HF tokenizer.json (BPE + ByteLevel) generically (`tok_load`, `deepseek_v41.c:9299`) — vocab/merges/added tokens read as is. The pre-tokenizer family needs one extension: ERNIE is the DeepSeek-V3 chain (digit split → CJK-run split → third regex, which `pretok_chunk_deepseek`/`ds_split2`/`ds_match` already implement, same kana+Han CJK set) **except the digit rule**: colibri groups digits **left-to-right** (`pretok_chunk_deepseek`: "groups of up to three numbers, left to right"), ERNIE groups them **right-aligned** — `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` (llama.cpp `LLAMA_VOCAB_PRE_TYPE_ERNIE5`, `llama-vocab.cpp`). So "12345" → `12|345`, not `123|45`. Needs a right-aligned digit variant plus detection of ERNIE's Split pattern in `tok_load` (family detection is pattern-sniffing, `tok.h:238-260`). The HF repo also ships `tokenization_ernie.py` (custom class; cause of the `trust_remote_code` failure in issue #33577) — colibri bypasses it by reading tokenizer.json directly.

---

## 6. Known pitfalls (llama.cpp PR #31925 + issue #33577)

1. **Draft layout mismatch** (issue #33577): the official checkpoint has **no** `model.layers.43+`, no `transformer_layer.` nesting, no enorm/hnorm/eh_proj/shared_head — the draft lives under `model.mtp.{0,1,2}.*` + 9 global head tensors, and `num_nextn_predict_layers = 0`. The PR's DeepSeek-NextN export cannot represent it; colibri must read `model.mtp.*` natively (its V4.1 `spec_load` pattern already probes `mtp.N.…` names — only the leaf names differ).
2. **mHC mixers stored `[in, out]`**: `mapping_proj.weight` and `hc_head_fn` must be transposed (`ernie5.py modify_tensors`; vLLM `load_ernie5_5_weights`: `param.data.copy_(loaded_weight.t())`). colibri has `hc_transpose` for this.
3. **hc scales** come as three scalar tensors `alpha_pre/alpha_post/alpha_res` → pack to `scale[3]` in that order.
4. **`markov_w1` stored `[rank, vocab]`**, embedding wants `[vocab, rank]` (`dspark.py`).
5. **`linear_o_group_proj` has no `.weight` suffix** (`linear_o_group_proj` / `linear_o_group_proj_scale_inv`).
6. **fp32-sensitive tensors**: keep mHC fn/base/scale, VHA mix, sinks/softmax_offset, compressor ape, indexer, routers, bias, per-expert scale, multimax in fp32 (llama.cpp `llama-quant.cpp` exclusion list; sinks cast `.float()` at conversion).
7. **compress_ratio −2** is a layer-kind marker, not a ratio (llama.cpp maps to 0; config.py: `is_dsa_layer = ratio <= 0`).
8. **Multimax numerics**: fp32, the exact op order of §1.6, fused-multiply-add disabled in the reference kernel (`enable_fp_fusion=False`); in the draft path it runs **after** the Markov bias and must leave −inf logits −inf (`postprocess_draft_logits`).
9. **DSA stays dense** until the context exceeds `index_topk + window` = 2176 cells; the window cells are always selected (score +inf in llama.cpp's `set_input_attn_mask_idx`; vLLM appends them after the top-k).
10. **Routing numerics**: renorm denominator `clamp_min(1e-20)`; IEEE division, no FTZ (`moe.py` kernel comments); routers computed in fp32.
11. **Indexer k_norm is LayerNorm with a bias**, not RMS; its rope is NEOX-style on the leading 64 dims while MLA q_pe/k_pe rope is interleaved — two different rope conventions inside one layer.
12. **VHA fold** must be idempotent (recompute `I + V Uᵀ` from U/V, don't accumulate — `VHAPostMix.fold`).
13. The e-score bias name is `block_sparse_moe.e_score_correction_bias` (one token; llama.cpp's base filter renames it to `e_score_correction.bias` internally — don't copy that spelling).

---

## 7. Expert size and count, as stored (RAM cache planning)

Derived from config dims (`moe_latent_size 2048`, `moe_intermediate_size 2048`) + the MXFP4 layout (2 values/byte, 1 UE8M0 byte / 32 values); shapes not read from shard headers → **derived**:

- One routed expert = 3 matrices of 2048×2048 fp4: packed weight `2048×1024` u8 = 2,097,152 B + scales `2048×64` u8 = 131,072 B each → **6,684,672 B ≈ 6.38 MiB per expert** (vs V4.1's 18.8 MB).
- **Counts**: 42 trunk MoE layers × 512 = 21,504 routed experts (~143.8 GB) + 3 DSpark stages × 512 = 1,536 (~10.3 GB). Layer 0 is dense (no experts).
- **Per token**: 10 routed × 42 layers × 6.68 MB ≈ **2.81 GB/token** trunk (plus shared experts, resident FP8 ~25 MB/layer, and per-stage draft reads of 10 × 6.68 MB × 3 when drafting).
- Cache slot geometry: `v41_gx_shape` (w1/w3 = `[inter, dim]`, w2 = `[dim, inter]`) becomes `[2048, 2048]` for all three — slots shrink ~3×; `mx4r_ok(2048)` parity with the existing kernel should hold (power-of-32 widths).

## Files

- `/home/jens/src/colibri-dsv41-ramguard/c/deepseek_v41.c` — `attention_run` (HCA core), `compressor_run`, `indexer_run`/`index_score`/`index_topk`, `moe_gate`/`moe_run_at`/`experts_fp4`, `hc_mixes`/`hc_collapse_rows`/`hc_post_rows`, `forward_full` (shifted final collapse, head), `spec_load`/`spec_attention`/`spec_step` (DSpark), `w8_load` (FP8 32×32), `v41_gx_shape`.
- `/home/jens/src/colibri-dsv41-ramguard/c/hyper_connections.h` — `coli_hc_split_sinkhorn`, `coli_hc_pre` (eps-inside-sqrt factor), `coli_hc_post`.
- `/home/jens/src/colibri-dsv41-ramguard/c/deepseek_v4_dspark.inc` — `v4_ds_sinkhorn`, `v4_ds_hc_pre`, hc_head/markov_w1/confidence loading (ERNIE-style names already).
- `/home/jens/src/colibri-dsv41-ramguard/c/tok.h` — `tok_load` family sniffing (:238-260), `pretok_chunk_deepseek`/`ds_match` (digit rule to change).
- vLLM-ERNIE: `nvidia/model.py` (decoder, multimax, weight mapper), `nvidia/attention.py` (HCA mixin, DSA, indexer), `nvidia/moe.py` (routing, latent MoE), `mhc.py` + `mhc_kernels.py` (mHC formulas), `nvidia/dspark.py`, `config.py`.
- llama.cpp PR #31925 diff: `conversion/ernie5.py`, `src/models/ernie5-5.cpp` (`build_hc_pre_ernie`, `build_mla_qk/top_k/out`, `build_latent_moe`, `build_multimax`, `graph_mtp`), `build_ffn` LLM_FFN_SITU, `llama-vocab.cpp` ERNIE5 regex; issue #33577 (draft layout).

**UNCONFIRMED** items: `qk_norm_type: per_head` semantics beyond the q-latent/KV RMSNorms; the compressor APE's exact insertion point (take from `deepseek_v4.c`'s `coli_v4_compressor_step`); draft-stage top-k (assumed 10); `csa_dense_mode`/`use_attn_merger`/`use_fast_hadamard` config keys (no consumer found in the read code); exact stored tensor shapes (derived from config, not shard headers).
