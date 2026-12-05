#!/usr/bin/env python3
"""Torch-only reference for ERNIE 5.5 Flash (`ernie5_5_moe`, Ernie5_5_MoeForCausalLM).

baidu/vLLM-ERNIE (`src/vllm_ernie/models/ernie5_5/`) is the authority on this
architecture, but it cannot be the oracle: its mHC, attention, indexer and routing all
run through tilelang/triton/FlashMLA kernels that need a GPU. This file re-implements
the same math in plain torch on the CPU so the C engine can be held to it logit for
logit on a tiny random checkpoint.

Every piece mirrors a named piece of the vendor source; where the two could drift the
vendor's line is quoted next to the formula. Files cited:
  model.py      vLLM-ERNIE nvidia/model.py      (decoder layer, mHC wiring, multimax)
  attention.py  vLLM-ERNIE nvidia/attention.py  (HCA mixin, VHA, DSA, indexer, window merge)
  moe.py        vLLM-ERNIE nvidia/moe.py        (situ MLP, split-feature routing, latent MoE)
  mhc_kernels   vLLM-ERNIE mhc_kernels.py       (ERNIE's mHC pre kernel)
  config.py     vLLM-ERNIE config.py
  v4/...        upstream vLLM vllm/models/deepseek_v4/ (the HCA base class, compressor, rope)
  mhc/...       upstream vLLM vllm/model_executor/kernels/mhc/tilelang_kernels.py (post, head)

Deliberate deviations:
- fp32 everywhere. The vendor rounds activations to bf16 between kernels; colibri's
  engines carry fp32, and that is what the C side has to reproduce.
- weights are dequantized once, up front (128x128 block FP8 with an fp32 scale_inv,
  MXFP4 experts with a UE8M0 byte per 32), so the model code never sees a scale.
- no quantized activations: the vendor's FP8/MXFP4 indexer cache and its Hadamard
  rotation are skipped. The rotation is orthonormal and applied to both q and k, so
  q.k is unchanged ("The hadacore transform is orthonormal", attention.py).
- top-k selections (experts, indexer) break ties by the lowest index, as the vendor's
  routing kernel does (`idx = tl.min(tl.where(sel == best, offs, E))`, moe.py).

Settled decisions (the port notes marked these UNCONFIRMED or the sources are silent):
- compressor APE: added to the gate score of slot `pos % ratio` before the per-dim
  softmax over the group. v4/compressor.py: "Store the KV and score (with fused APE
  addition) in the state"; llama.cpp deepseek4.cpp: `hca_state_score = ggml_add(...,
  ggml_get_rows(ape, state_pos))`; colibri deepseek_v4.c `coli_v4_compressor_step`:
  `score_row[row] = gate_sum + ape[slot * projection + row]`. The checkpoint stores
  ape as [ratio, head_dim].
- HCA RoPE: ONE table for q, kv, compressed latents and the inverse rotation: YaRN at
  compress_rope_theta (v4/common/rope.py: `rope_theta = compress_rope_theta if
  compress_ratio > 1`; "YaRN applies only to compressor (CSA/HCA) layers"), mscale
  disabled (`rope_parameters["mscale"] = 0`), and YaRN applied unconditionally (vLLM's
  DeepseekScalingRotaryEmbedding has no seq-len condition). The notes' "8e6 for raw
  positions" is wrong: rope_theta is only used by DSA layers and their indexer.
- compressed latent RoPE position: the group's first position (v4/compressor.py:
  "position used: (positions // compress_ratio) * compress_ratio").
- qk_norm_type "per_head": HCA layers RMS-normalize each 512-dim query head after
  wq_b, with no weight and eps = rms_norm_eps, before RoPE. vLLM-ERNIE never reads the
  key; the step lives in the DeepSeek-V4 base class (v4/attention.py
  _fused_qnorm_rope_kv_insert: "Q side: per-head RMSNorm (no weight) + GPT-J RoPE")
  and in llama.cpp deepseek4.cpp (`q = ggml_rms_norm(ctx0, q, norm_rms_eps)`). The
  DSA (MLA) layers have no per-head norm (Ernie5_5DSAAttention.forward, build_mla_qk).
- grouped wo_a: the head outputs are flattened to [H * head_dim] and cut into o_groups
  equal slices. That is the vendor reshape when o_groups divides H; the tiny fixture
  has 4 heads and 8 groups (half a head per group), which only this reading fits
  (`linear_o_group_proj` is [8 * 128, 256]).
- csa_dense_mode / use_attn_merger / use_fast_hadamard: no consumer in either source.
  DSA layers are dense while `seq - window <= index_topk` -- that falls out of
  merge_swa_topk (`indexer_len = min(max(seq - WINDOW, 0), TOPK)`), not from a flag.
- MLA softmax scale: qk_head_dim**-0.5 (attention.py: `scale=self.qk_head_dim**-0.5`).
  For the real dims that is 256**-0.5, equal to v_head_dim**-0.5 by coincidence.
- DSA window: the last `sliding_window` positions including the query itself, and
  the indexer scores only positions older than that (merge_swa_topk: `swa_idx =
  seq_len - swa_len + ...`; Ernie5_5IndexerMetadataBuilder: `cu_seqlen_ke - window`).
- kv_b_proj layout: per head [qk_nope rows | v rows] (vLLM MLAAttention; llama.cpp
  ernie5.py: `kv_b.view(n_head, qk_nope + v_dim, ...)`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)

# ---------------------------------------------------------------- quantization

# e2m1: 3 magnitude bits index this table, bit 3 is the sign
E2M1_LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP8_BLOCK = 128


def fp8_dequant_block(q: torch.Tensor, scale_inv: torch.Tensor, block: int = FP8_BLOCK) -> torch.Tensor:
    """e4m3 [O, I] times one fp32 scale per `block` x `block` tile (model.py
    `dequantize_block_fp8(weight, scale, block)`; config `weight_block_size [128, 128]`)."""
    rows, cols = q.shape
    s = scale_inv.float().repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)[:, :cols]
    return q.float() * s


def mxfp4_dequant(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 pairs [O, I/2] (low nibble = even column) times 2**(e - 127) per 32
    columns. attention.py: "MXFP4 stores two values per byte plus one UE8M0 byte per
    32 values"."""
    b = packed.view(torch.uint8).to(torch.int64)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(b.shape[0], -1)
    vals = E2M1_LEVELS[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
    exp = scale.view(torch.uint8).to(torch.int32) - 127
    mult = torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp)
    rows, cols = vals.shape
    return (vals.reshape(rows, cols // 32, 32) * mult[..., None]).reshape(rows, cols)


def load_checkpoint(path: str, skip_mtp: bool = True) -> dict[str, torch.Tensor]:
    """Every tensor of the checkpoint as fp32, keyed by its own name, scales consumed."""
    from safetensors import safe_open

    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    raw: dict[str, torch.Tensor] = {}
    for name in files:
        with safe_open(os.path.join(path, name), "pt") as f:
            for key in f.keys():
                if skip_mtp and key.startswith("model.mtp."):
                    continue
                raw[key] = f.get_tensor(key)
    w: dict[str, torch.Tensor] = {}
    for key, t in raw.items():
        if key.endswith("_scale_inv"):
            continue
        if key.endswith("weight") and t.dtype == torch.int8:
            w[key] = mxfp4_dequant(t, raw[key + "_scale_inv"])
        elif t.dtype == torch.float8_e4m3fn:
            # `linear_o_group_proj` has no ".weight" suffix, its scale is
            # `linear_o_group_proj_scale_inv` (model.py orig_to_new_suffix)
            w[key] = fp8_dequant_block(t, raw[key + "_scale_inv"])
        else:
            w[key] = t.float()
    return w


# ------------------------------------------------------------------- primitives


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    # attention.py Ernie5_5Indexer: `self.k_norm = LayerNorm(self.head_dim, eps=1e-6)`
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def situ(gate: torch.Tensor, up: torch.Tensor, beta: float, linear_beta: float) -> torch.Tensor:
    """vLLM SituAndMul.forward_native:
        gate = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        up = self.linear_beta * torch.tanh(up / self.linear_beta)"""
    g = beta * torch.tanh(gate / beta) * torch.sigmoid(gate)
    if linear_beta > 0:
        up = linear_beta * torch.tanh(up / linear_beta)
    return g * up


def inv_freq_plain(dim: int, base: float) -> torch.Tensor:
    return 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def inv_freq_yarn(dim, base, factor, original, beta_fast, beta_slow) -> torch.Tensor:
    """vLLM DeepseekScalingRotaryEmbedding._compute_inv_freq (mscale is 1: v4 rope.py
    sets `mscale = 0` and `mscale_all_dim = 0`)."""

    def corr_dim(rot):
        return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))

    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    mask = 1 - ramp
    pos = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    return (1.0 / (factor * pos)) * (1 - mask) + (1.0 / pos) * mask


def cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor):
    freqs = positions.float()[:, None] * inv_freq[None, :]
    return freqs.cos(), freqs.sin()


def rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, inverse: bool = False):
    """GPT-J pairs (x[2i], x[2i+1]); x is [T, ..., d], cos/sin [T, d/2]. `inverse`
    rotates back (attention.py `_vha_inv_rope_quant_kernel`: `y_even * cos + y_odd *
    sin, y_odd * cos - y_even * sin`)."""
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    if inverse:
        sin = -sin
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1).flatten(-2)


def rope_neox(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Split-half rotation of the whole last dim (vLLM rotate_neox)."""
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    h = x.shape[-1] // 2
    x0, x1 = x[..., :h], x[..., h:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc, iters, eps):
    """mhc_kernels mhc_pre_big_fuse_with_norm_tilelang, the coefficient half:
        pre  = T.sigmoid(mixes[j] * hc_scale[0] + hc_base[j]) + hc_pre_eps
        post = T.sigmoid(mixes[j + hc] * hc_scale[1] + hc_base[j + hc]) * hc_post_mult_value
        cm   = softmax(rows) + eps; cm /= colsum + eps; (iters - 1) x {row, col}
    hc_post_mult_value is 2.0 (model.py: `self.hc_post_alpha = 2.0`)."""
    pre = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[:, 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).reshape(-1, hc, hc)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


def hc_post(y: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
    """mhc/tilelang_kernels mhc post:
        new_r[j] = pm[j] * x_in[i_n, h_idx]
        new_r[j] += cm[k, j] * residual_in[i_n, k, h_idx]
    The summed axis is comb's FIRST index."""
    return post[..., None] * y[:, None, :] + torch.einsum("nkj,nkd->njd", comb, residual)


def softmax_with_sink(scores: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """softmax over the last dim with exp(sink_h) added to the denominator only
    (attention.py Ernie5_5FlashMLASparseImpl: "The kernels fold the sink into the
    softmax denominator"). scores [T, H, K], -inf = masked; sink [H]."""
    sink = sink.view(1, -1, 1)
    m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    e = torch.exp(scores - m)
    return e / (e.sum(dim=-1, keepdim=True) + torch.exp(sink - m))


def topk_lowest(scores: torch.Tensor, k: int) -> torch.Tensor:
    """k largest along the last dim, ties to the lowest index (stable sort)."""
    return scores.sort(dim=-1, descending=True, stable=True).indices[..., :k]


# ------------------------------------------------------------------- the model


class RefModel:
    """One-sequence reference. `forward(ids)` runs a fresh sequence and returns the
    logits of every position; `run(ids)` continues the current sequence (one token at
    a time for decode) through the caches, which is the path the engine takes."""

    def __init__(self, path: str, overrides: dict | None = None, w: dict | None = None):
        with open(os.path.join(path, "config.json")) as f:
            c = json.load(f)
        c.update(overrides or {})
        self.c = c
        self.w = w if w is not None else load_checkpoint(path)
        W = self.w
        self.L = c["num_hidden_layers"]
        self.hc = c["hc_mult"]
        self.eps = c["rms_norm_eps"]
        self.hc_eps = c["hc_eps"]
        self.dsa = [c["compress_ratios"][i] <= 0 for i in range(self.L)]  # config.py is_dsa_layer
        # mHC mixers are stored [in, out] (model.py: "mHC mixers are stored as [in, out]"),
        # the three alphas pack to scale[3] in pre/post/res order (model.py `_hc_rules`)
        for i in range(self.L):
            for ck in ("self_attention", "mlp"):
                p = f"model.layers.{i}.{ck}_hyper_connection."
                W[p + "fn"] = W.pop(p + "mapping_proj.weight").t().contiguous()
                W[p + "scale"] = torch.cat([W.pop(p + f"alpha_{a}").reshape(1) for a in ("pre", "post", "res")])
            # VHA: `m = I + V @ U^T` (attention.py VHAPostMix.fold), recomputed from U/V
            p = f"model.layers.{i}.self_attn."
            U, V = W[p + "vha_postmix_U"], W[p + "vha_postmix_V"]
            W[p + "vha_m"] = torch.eye(U.shape[0]) + V @ U.t()
        W["model.mhc_contract.hc_head_fn"] = W["model.mhc_contract.hc_head_fn"].t().contiguous()

        rs = c.get("rope_scaling") or {}
        self.rd = c["qk_rope_head_dim"]
        # HCA: YaRN at compress_rope_theta (v4/common/rope.py, see module docstring)
        if c.get("hca_rope_type", "yarn") == "yarn" and rs:
            self.inv_hca = inv_freq_yarn(self.rd, c["compress_rope_theta"], rs["factor"],
                                         rs["original_max_position_embeddings"],
                                         rs.get("beta_fast", 32), rs.get("beta_slow", 1))
        else:
            self.inv_hca = inv_freq_plain(self.rd, c["compress_rope_theta"])
        # DSA (MLA q_pe/k_pe and indexer): config.py mla_rope_parameters
        #   "YaRN is HCA-only (at compress_rope_theta); DSA, its indexer and MTP
        #    use plain RoPE at rope_theta."
        self.inv_mla = inv_freq_plain(c["hybrid_mla_qk_rope_head_dim"], c["rope_theta"])
        self.reset()

    def reset(self):
        self.pos = 0
        self.cache = [dict() for _ in range(self.L)]

    # -- mHC -----------------------------------------------------------------

    def hc_pre(self, h: torch.Tensor, prefix: str, norm_w: torch.Tensor):
        """mhc_kernels mhc_pre_big_fuse_with_norm_tilelang, default (unshifted) path:
            rms[0] = 1.0 / (T.sqrt(rms[0] / rms_numel) + rms_eps)
            pre_mix_shared[j] = T.sigmoid(mixes_shared[j] * hc_scale[0] + hc_base[j]) + hc_pre_eps
            ol[i1_h] += pre * xl[i_hc, i1_h]
            ... rsqrt_norm[0] = T.rsqrt(sumsq[0] / hidden_size + norm_eps)  (fused RMSNorm)
        The first layer's broadcast kernel is the same math on hc equal copies."""
        W = self.w
        flat = h.reshape(h.shape[0], -1)
        rms = 1.0 / (flat.square().mean(-1, keepdim=True).sqrt() + self.eps)
        mixes = (flat @ W[prefix + "fn"].t()) * rms
        pre, post, comb = hc_split_sinkhorn(mixes, W[prefix + "scale"], W[prefix + "bias"],
                                            self.hc, self.c["hc_sinkhorn_iters"], self.hc_eps)
        x = (pre[..., None] * h).sum(dim=1)
        return rms_norm(x, norm_w, self.eps), post, comb

    def hc_head(self, h: torch.Tensor) -> torch.Tensor:
        """mhc/tilelang_kernels hc_head_fuse_tilelang -- the V4 factor, not ERNIE's:
            rsqrt_val[0] = T.rsqrt(sqrsum_r[0] / hc_dim + rms_eps)
            pre_mix_shared[m] = T.sigmoid(mixes_r[m] * rsqrt_val[0] * hc_scale[0] + hc_base[m]) + hc_eps"""
        W = self.w
        flat = h.reshape(h.shape[0], -1)
        rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.eps)
        mixes = (flat @ W["model.mhc_contract.hc_head_fn"].t()) * rsqrt
        pre = torch.sigmoid(mixes * W["model.mhc_contract.hc_head_scale"][0]
                            + W["model.mhc_contract.hc_head_base"]) + self.hc_eps
        return (pre[..., None] * h).sum(dim=1)

    # -- HCA attention ---------------------------------------------------------

    def compressor(self, layer: int, x: torch.Tensor, positions: torch.Tensor):
        """v4 DeepseekCompressor, ratio 128 (no overlap): per group of `ratio` positions,
        latent = RMSNorm(sum_s softmax_s(wgate x_s + ape[s]) * wkv x_s), the softmax per
        dim over the group's slots; RoPE (HCA table) on the tail at the group's first
        position. Returns all latents completed so far, [C, head_dim]."""
        c, W, st = self.c, self.w, self.cache[layer]
        p = f"model.layers.{layer}.self_attn.core_attention.compressor."
        ratio = c["compress_ratios"][layer]
        kv = x @ W[p + "linear_wkv.weight"].t()
        score = x @ W[p + "linear_wgate.weight"].t() + W[p + "ape"][positions % ratio]
        st["comp_kv"] = torch.cat([st["comp_kv"], kv]) if "comp_kv" in st else kv
        st["comp_score"] = torch.cat([st["comp_score"], score]) if "comp_score" in st else score
        done = st["comp_kv"].shape[0] // ratio
        have = st["latents"].shape[0] if "latents" in st else 0
        if done > have:
            g_kv = st["comp_kv"][have * ratio:done * ratio].reshape(done - have, ratio, -1)
            g_sc = st["comp_score"][have * ratio:done * ratio].reshape(done - have, ratio, -1)
            pooled = (g_kv * g_sc.softmax(dim=1)).sum(dim=1)
            lat = rms_norm(pooled, W[p + "norm.weight"], self.eps)
            cs, sn = cos_sin(self.inv_hca, torch.arange(have, done) * ratio)
            rd = self.rd
            lat = torch.cat([lat[:, :-rd], rope_interleaved(lat[:, -rd:], cs, sn)], dim=-1)
            st["latents"] = torch.cat([st["latents"], lat]) if have else lat
        return st.get("latents", torch.zeros(0, kv.shape[-1]))

    def hca_attention(self, layer: int, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Ernie5_5HCAAttentionMixin over DeepseekV4Attention:
        x -> wq_a -> RMS(q_norm) = qr -> wq_b -> per-head RMS -> q [H, 512];
        x -> wkv -> RMS(kv_norm) = kv
        (one K=V head); RoPE on the last 64 dims; softmax with sink over the window and
        every completed compressed latent (HCA has no indexer); inverse RoPE on the
        output; VHA head mix; grouped wo_a; gate; wo_b."""
        c, W, st = self.c, self.w, self.cache[layer]
        p = f"model.layers.{layer}.self_attn."
        T, H, hd, rd = x.shape[0], c["num_attention_heads"], c["head_dim"], self.rd
        win, ratio = c["sliding_window"], c["compress_ratios"][layer]
        cs, sn = cos_sin(self.inv_hca, positions)

        qr = rms_norm(x @ W[p + "linear_q_down_proj.weight"].t(), W[p + "q_layernorm.weight"], self.eps)
        q = (qr @ W[p + "linear_q_up_proj.weight"].t()).reshape(T, H, hd)
        # v4/attention.py _fused_qnorm_rope_kv_insert: "Q side: per-head RMSNorm (no
        # weight) + GPT-J RoPE" (eps = self.eps = rms_norm_eps)
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        q = torch.cat([q[..., :-rd], rope_interleaved(q[..., -rd:], cs, sn)], dim=-1)
        kv = rms_norm(x @ W[p + "linear_kv_proj.weight"].t(), W[p + "kv_layernorm.weight"], self.eps)
        kv = torch.cat([kv[..., :-rd], rope_interleaved(kv[..., -rd:], cs, sn)], dim=-1)
        st["kv"] = torch.cat([st["kv"], kv]) if "kv" in st else kv
        latents = self.compressor(layer, x, positions)

        N, C = st["kv"].shape[0], latents.shape[0]
        keys = torch.cat([st["kv"], latents])                                    # K = V
        t = torch.arange(N)
        pq = positions[:, None]
        allow_raw = (t[None, :] <= pq) & (t[None, :] > pq - win)                 # window incl. self
        allow_lat = ((torch.arange(C)[None, :] + 1) * ratio) <= pq + 1           # completed groups
        allow = torch.cat([allow_raw, allow_lat], dim=1)
        scores = torch.einsum("thd,kd->thk", q, keys) * hd ** -0.5
        scores = scores.masked_fill(~allow[:, None, :], -math.inf)
        o = torch.einsum("thk,kd->thd", softmax_with_sink(scores, W[p + "core_attention.attn_sink"]), keys)

        # "VHA acts on the head axis and inverse RoPE on the dim axis, so mixing before
        # the fused inverse-RoPE o_proj is exact." (attention.py forward)
        o = torch.cat([o[..., :-rd], rope_interleaved(o[..., -rd:], cs, sn, inverse=True)], dim=-1)
        o = torch.einsum("hg,tgd->thd", W[p + "vha_m"], o)                       # torch.matmul(self.m, o)
        G, R = c["o_groups"], c["o_lora_rank"]
        wo_a = W[p + "linear_o_group_proj"].reshape(G, R, -1)
        oa = torch.einsum("tgd,grd->tgr", o.reshape(T, G, -1), wo_a).reshape(T, G * R)
        # _gated_wo_b: `lambda z: self.wo_b(z * gate)`, gate = sigmoid(o_gate(qr))
        gate = torch.sigmoid(qr @ W[p + "gate_proj.weight"].t())
        return (oa * gate) @ W[p + "o_proj.weight"].t()

    # -- discrete selections ---------------------------------------------------
    # Kept apart so a cross-check can replay another implementation's picks: a near
    # tie (10th vs 11th expert, 2048th vs 2049th indexer score) flips on fp32 noise.

    def route(self, layer: int, biased: torch.Tensor, k: int) -> torch.Tensor:
        """Expert ids [T, k] from the bias-corrected scores."""
        return topk_lowest(biased, k)

    def index_pick(self, layer: int, positions: torch.Tensor, score: torch.Tensor, k: int) -> torch.Tensor:
        """Indexer picks [S, k] (cache positions) for the query `positions`."""
        return topk_lowest(score, k)

    # -- DSA attention ---------------------------------------------------------

    def indexer_scores(self, layer: int, q_idx: torch.Tensor, w_idx: torch.Tensor, n: int) -> torch.Tensor:
        """Sum_h w_h * relu(q_h . k_t) over the first `n` cached keys. q_idx [S, Hi, d]."""
        k = self.cache[layer]["idx_k"][:n]
        return torch.einsum("shd,td->sht", q_idx, k).relu().mul(w_idx[..., None]).sum(dim=1)

    def dsa_attention(self, layer: int, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Ernie5_5DSAAttention.forward + Ernie5_5Indexer + merge_swa_topk + sparse MLA."""
        c, W, st = self.c, self.w, self.cache[layer]
        p = f"model.layers.{layer}.self_attn."
        pi = p + "core_attention.indexer."
        T = x.shape[0]
        H, L = c["hybrid_mla_num_attention_heads"], c["hybrid_mla_kv_lora_rank"]
        nope, rd, vd = c["hybrid_mla_qk_nope_head_dim"], c["hybrid_mla_qk_rope_head_dim"], c["hybrid_mla_v_head_dim"]
        win, topk = c["sliding_window"], c["index_topk"]
        cs, sn = cos_sin(self.inv_mla, positions)

        # q_c = self.q_a_layernorm(q_c); gate = self.o_gate(q_c); q = self.q_b_proj(q_c)
        q_c = rms_norm(x @ W[p + "q_a_proj.weight"].t(), W[p + "q_a_layernorm.weight"], self.eps)
        gate = torch.sigmoid(q_c @ W[p + "gate_proj.weight"].t())
        q = (q_c @ W[p + "q_b_proj.weight"].t()).reshape(T, H, nope + rd)
        kv_lora = x @ W[p + "kv_a_proj_with_mqa.weight"].t()
        kv_c = rms_norm(kv_lora[:, :L], W[p + "kv_a_layernorm.weight"], self.eps)
        # rotary_emb: is_neox_style=False, mla_rope_parameters (plain, rope_theta)
        q_pe = rope_interleaved(q[..., nope:], cs, sn)
        k_pe = rope_interleaved(kv_lora[:, L:], cs, sn)

        # indexer keys: k = self.k_norm(k) (LayerNorm with bias), then NEOX RoPE on the
        # leading rope_dim ("Partial RoPE on the leading rope_dim of each head")
        ihd, inh = c["index_head_dim"], c["index_n_heads"]
        k_idx = layer_norm(x @ W[pi + "wk.weight"].t(), W[pi + "k_norm.weight"], W[pi + "k_norm.bias"], 1e-6)
        k_idx = torch.cat([rope_neox(k_idx[:, :rd], cs, sn), k_idx[:, rd:]], dim=-1)

        st["kv_c"] = torch.cat([st["kv_c"], kv_c]) if "kv_c" in st else kv_c
        st["k_pe"] = torch.cat([st["k_pe"], k_pe]) if "k_pe" in st else k_pe
        st["idx_k"] = torch.cat([st["idx_k"], k_idx]) if "idx_k" in st else k_idx
        N = st["kv_c"].shape[0]

        # selection, merge_swa_topk: row = [topk[:n] | seq-w .. seq-1], n = min(max(seq - w, 0), topk)
        t = torch.arange(N)
        pq = positions[:, None]
        allow = t[None, :] <= pq
        sparse = (positions + 1 - win) > topk
        if sparse.any():
            rows = sparse.nonzero().flatten()
            q_idx = (q_c[rows] @ W[pi + "wq_b.weight"].t()).reshape(-1, inh, ihd)
            cs_r, sn_r = cs[rows], sn[rows]
            q_idx = torch.cat([rope_neox(q_idx[..., :rd], cs_r, sn_r), q_idx[..., rd:]], dim=-1)
            # self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5
            w_idx = (x[rows] @ W[pi + "weights_proj.weight"].t()) * (ihd ** -0.5 * inh ** -0.5)
            for s in range(0, rows.numel(), 128):
                r = rows[s:s + 128]
                score = self.indexer_scores(layer, q_idx[s:s + 128], w_idx[s:s + 128], N)
                older = positions[r, None] + 1 - win                              # cu_seqlen_ke - window
                score = score.masked_fill(t[None, :] >= older, -math.inf)
                pick = self.index_pick(layer, positions[r], score, topk)
                keep = torch.zeros(r.numel(), N, dtype=torch.bool)
                keep.scatter_(1, pick, True)
                keep |= (t[None, :] >= older) & (t[None, :] <= positions[r, None])
                allow[r] = keep

        # absorbed MLA: kv_b per head = [k_b (nope rows) | v_b (v rows)] x L
        kv_b = W[p + "kv_b_proj.weight"].reshape(H, nope + vd, L)
        k_b, v_b = kv_b[:, :nope], kv_b[:, nope:]
        q_abs = torch.einsum("thn,hnl->thl", q[..., :nope], k_b)
        scores = (torch.einsum("thl,kl->thk", q_abs, st["kv_c"])
                  + torch.einsum("thr,kr->thk", q_pe, st["k_pe"])) * (nope + rd) ** -0.5
        scores = scores.masked_fill(~allow[:, None, :], -math.inf)
        lat = torch.einsum("thk,kl->thl", softmax_with_sink(scores, W[p + "core_attention.softmax_offset"]),
                           st["kv_c"])
        o = torch.einsum("thl,hvl->thv", lat, v_b)
        o = torch.einsum("hg,tgd->thd", W[p + "vha_m"], o)
        # self.wo_b(o.flatten(1) * torch.sigmoid(gate))
        return (o.reshape(T, H * vd) * gate) @ W[p + "o_proj.weight"].t()

    # -- FFN -------------------------------------------------------------------

    def glu(self, x: torch.Tensor, gate_w, up_w, down_w) -> torch.Tensor:
        c = self.c
        return situ(x @ gate_w.t(), x @ up_w.t(), c["activation_situ_beta"],
                    c["activation_situ_linear_beta"]) @ down_w.t()

    def moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Ernie5_5MoE.forward:
        scores = sigmoid(l0) + sigmoid(l1)                         (split_sigmoid_sum)
        ids = topk(scores + bias); w = scores[ids]                 (_ernie5_5_routing_torch)
        w = w / w.sum(-1).clamp_min(1e-20); w = w * scale[ids]
        y = fc2(latent_norm(sum_k w_k expert_k(fc1(x)))) + shared(x)
        ("fc1 runs outside the runner ...; the norm + fc2 are non-linear, so they run
        after the expert combine")."""
        c, W = self.c, self.w
        p = f"model.layers.{layer}.block_sparse_moe."
        K = c["num_experts_per_tok"]
        scores = torch.sigmoid(x @ W[p + "gate.weight"].t()) + torch.sigmoid(x @ W[p + "gate.weight_1"].t())
        ids = self.route(layer, scores + W[p + "e_score_correction_bias"], K)
        wts = scores.gather(1, ids)
        if c["norm_topk_prob"]:
            wts = wts / wts.sum(-1, keepdim=True).clamp_min(1e-20)
        wts = wts * W[p + "gate.routed_scaling_factor_param"][ids]
        z = x @ W[p + "fc1_latent_proj.weight"].t()
        y = torch.zeros_like(z)
        for e in ids.unique().tolist():
            tok, slot = (ids == e).nonzero(as_tuple=True)
            pe = p + f"experts.{e}."
            out = self.glu(z[tok], W[pe + "w1.weight"], W[pe + "w3.weight"], W[pe + "w2.weight"])
            y.index_add_(0, tok, out * wts[tok, slot, None])
        y = rms_norm(y, W[p + "latent_norm.weight"], self.eps) @ W[p + "fc2_latent_proj.weight"].t()
        ps = p + "shared_experts."
        return y + self.glu(x, W[ps + "w1.weight"], W[ps + "w3.weight"], W[ps + "w2.weight"])

    # -- forward ---------------------------------------------------------------

    def multimax(self, logits: torch.Tensor) -> torch.Tensor:
        """model.py Ernie5_5ParallelLMHead.multimax, the torch expression (same op order
        as the fp32 triton kernel, which runs with enable_fp_fusion=False)."""
        r, t = self.w["model.lm_head.multimax_ranges"], self.w["model.lm_head.multimax_ts"]
        return (logits
                + t[0] * (r[0] - logits).relu()
                + t[1] * (logits - r[1]).relu()
                + t[2] * (r[2] - logits).relu().square()
                + t[3] * (logits - r[3]).relu().square())

    def run(self, ids: list[int]) -> torch.Tensor:
        """Continue the sequence by `ids`; returns their logits [len(ids), vocab]."""
        c, W = self.c, self.w
        T = len(ids)
        positions = torch.arange(self.pos, self.pos + T)
        # model.py: "First layer: expand the token embedding to hc_mult streams."
        h = W["model.embed_tokens.weight"][torch.tensor(ids)][:, None, :].repeat(1, self.hc, 1)
        for i in range(self.L):
            p = f"model.layers.{i}."
            residual = h
            x, post, comb = self.hc_pre(h, p + "self_attention_hyper_connection.", W[p + "input_layernorm.weight"])
            y = self.dsa_attention(i, x, positions) if self.dsa[i] else self.hca_attention(i, x, positions)
            h = hc_post(y, residual, post, comb)
            residual = h
            x, post, comb = self.hc_pre(h, p + "mlp_hyper_connection.", W[p + "post_attention_layernorm.weight"])
            if i < c["first_k_dense_replace"]:
                y = self.glu(x, W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"],
                             W[p + "mlp.down_proj.weight"])
            else:
                y = self.moe(i, x)
            h = hc_post(y, residual, post, comb)
        h = rms_norm(self.hc_head(h), W["model.norm.weight"], self.eps)
        self.pos += T
        head = W["lm_head.weight"]
        return torch.cat([self.multimax(h[s:s + 256] @ head.t()) for s in range(0, T, 256)])

    def forward(self, ids: list[int]) -> torch.Tensor:
        """Fresh sequence, all positions: [len(ids), vocab]."""
        self.reset()
        return self.run(ids)


# --------------------------------------------------------------------------- CLI

DEFAULT_PROMPT_SEED = 1234


def fixed_prompt(n: int, vocab: int, seed: int = DEFAULT_PROMPT_SEED) -> list[int]:
    """`n` deterministic token ids below 100000 (ordinary BPE tokens of this vocab)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, min(vocab, 100000), (n,), generator=g).tolist()


def parse_overrides(items: list[str]) -> dict:
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        out[k] = json.loads(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="HF checkpoint directory")
    ap.add_argument("--ids", help="comma-separated prompt token ids")
    ap.add_argument("--ids-file", help="file with whitespace-separated prompt token ids")
    ap.add_argument("--prompt", help="text prompt (needs the `tokenizers` package)")
    ap.add_argument("--n", type=int, default=40, help="length of the fixed random prompt (default)")
    ap.add_argument("--seed", type=int, default=DEFAULT_PROMPT_SEED)
    ap.add_argument("--gen", type=int, default=8, help="greedy tokens to generate (cached path)")
    ap.add_argument("--logits", help="write the prompt's logits [T, vocab] fp32 here (.npy or raw .bin)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON", help="config override")
    ap.add_argument("--check-incremental", action="store_true",
                    help="also run the prompt one token at a time and compare with the batch logits")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1),
                    help="torch threads (more oversubscribes on these small ops)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    m = RefModel(a.model, parse_overrides(a.set))
    vocab = m.c["vocab_size"]
    if a.ids:
        ids = [int(s) for s in a.ids.split(",")]
    elif a.ids_file:
        ids = [int(s) for s in open(a.ids_file).read().split()]
    elif a.prompt:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(a.prompt).ids
    else:
        ids = fixed_prompt(a.n, vocab, a.seed)
    print(f"prompt ({len(ids)} tokens): {ids[:16]}{' ...' if len(ids) > 16 else ''}", file=sys.stderr)

    logits = m.forward(ids)
    if a.logits:
        import numpy as np
        arr = logits.numpy().astype(np.float32)
        if a.logits.endswith(".npy"):
            np.save(a.logits, arr)
        else:
            arr.tofile(a.logits)
    top1 = logits.argmax(-1).tolist()
    print(f"prompt top-1 at last 8 positions: {top1[-8:]}", file=sys.stderr)

    out, nxt = [], int(top1[-1])
    for _ in range(a.gen):
        out.append(nxt)
        nxt = int(m.run([nxt])[-1].argmax())
    print(" ".join(map(str, out)))

    if a.check_incremental:
        m.reset()
        inc = torch.cat([m.run([t]) for t in ids])
        d = (inc - logits).abs()
        agree = (inc.argmax(-1) == logits.argmax(-1)).float().mean().item()
        print(f"incremental vs batch: max|d| {d.max().item():.3e}, top-1 agreement {agree * 100:.2f}%",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
