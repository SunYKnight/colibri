#!/usr/bin/env python3
"""Write a tiny random-weight Hy4-flash GGUF (llama.cpp's hy_v4_flash) for tests/test_hy4f_tiny.py.

numpy-only and deterministic. The file has the published model's layout at toy size, so the
same readers load it: the hy4f engine (after tools/gguf_import.py) and RustingStrata's CPU
reference. What it keeps from the published files:

  - a split model: the trunk with the metadata and tokenizer in -00001-of-00002, the Engram
    table alone in -00002-of-00002;
  - block_count counts the MTP block after the trunk (nextn_predict_layers 1), whose tensors
    the trunk must not read;
  - a dense first layer, then latent-MoE layers; sparse layers with a kpool indexer and
    sliding-window layers with more heads; Engram at two layers;
  - with --types published: token_embd Q8_0, output BF16, attention and shared experts Q8_0,
    routed gate/up IQ2_XXS and down IQ2_S (the MTP block's Q3_K), the Engram table F8_E4M3;
    with --types f32 every matrix is F32, for a reference comparison without activation
    rounding in the way.

The geometry is chosen so a few dozen tokens cross every path: a window of 8, groups of 4
with 3 kept (selection from position 16 on), hash tables of a hundred rows.

  python3 tools/make_hy4f_tiny.py OUT_DIR [--types f32|published] [--seed N]

writes OUT_DIR/hy4f-tiny-0000{1,2}-of-00002.gguf.
"""
import argparse
import struct
from pathlib import Path

import numpy as np

ARCH = "hy_v4_flash"
HYTK = ":6124c78e"

# GGUF value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
# ggml tensor types
T_F32, T_Q8_0, T_Q3_K, T_IQ2_XXS, T_IQ2_S, T_BF16, T_F8_E4M3 = 0, 8, 11, 16, 22, 30, 43
BLOCK = {T_F32: (1, 4), T_Q8_0: (32, 34), T_Q3_K: (256, 110), T_IQ2_XXS: (256, 66), T_IQ2_S: (256, 82),
         T_BF16: (1, 2), T_F8_E4M3: (1, 1)}

# geometry
N_EMBD = 256
N_TRUNK = 6
SWA = [False, False, True, True, False, True, False]   # the last is the MTP block (a sparse layer)
N_HEAD = [2 if not s else 4 for s in SWA]
Q_LORA = 64
KV_RANK = 64
N_ROT = 32
NOPE = 64
V_HEAD = 32
N_SWA = 8
# 8 indexer heads: a group scores exactly 0 (a tie) only when every head's dot is negative
IDX_HEADS, IDX_DIM, KPOOL, IDX_TOPK = 8, 64, 4, 16
N_EXPERT, N_USED, N_LAT, N_FF_EXP, N_FF_SH, N_FF_DENSE = 16, 4, 256, 256, 256, 256
ENGRAM_LAYERS = [1, 3]
NGRAM, HEADS_PER_NGRAM, ENGRAM_DIM = 3, 2, 32
CLAMP = 1.0


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


CORPUS = ("the quick brown fox jumps over the lazy dog. the dog sleeps in the sun and the fox runs. "
          "hello world, this is a tiny model that thinks about the weather and the news of the day. "
          "she said that they would go there and then come back here with them.")


def tokenizer():
    """Byte-level BPE: the 256 byte symbols, merges learned on CORPUS, then the special tokens."""
    b2u = bytes_to_unicode()
    words = [[b2u[b] for b in (" " + w if i else w).encode()] for i, w in enumerate(CORPUS.split(" "))]
    tokens = list(b2u.values())
    merges = []
    for _ in range(48):
        pairs = {}
        for w in words:
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] = pairs.get((a, b), 0) + 1
        if not pairs:
            break
        (a, b), cnt = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        if cnt < 2:
            break
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        for w in words:
            i = 0
            while i < len(w) - 1:
                if w[i] == a and w[i + 1] == b:
                    w[i:i + 2] = [a + b]
                else:
                    i += 1
    n_text = len(tokens)
    specials = [(f"<｜hy_start{HYTK}｜>", 3), (f"<｜hy_middle{HYTK}｜>", 3), (f"<｜hy_pad{HYTK}｜>", 3),
                (f"<｜hy_end{HYTK}｜>", 3), (f"<think{HYTK}>", 4), (f"</think{HYTK}>", 4),
                (f"<｜reasoning_mode{HYTK}｜>", 3), (f"<tool_calls{HYTK}>", 4), (f"</tool_calls{HYTK}>", 4)]
    types = [1] * n_text + [t for _, t in specials]
    tokens += [s for s, _ in specials]
    ids = {s: n_text + i for i, (s, _) in enumerate(specials)}
    return tokens, types, merges, ids, n_text


# ---------------------------------------------------------------- tensor encoders
def f16_bits(x):
    return np.asarray(x, dtype=np.float16).view(np.uint16)


def enc_f32(a):
    return np.ascontiguousarray(a, dtype=np.float32).tobytes()


def enc_bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return r.tobytes()


def enc_q8_0(a):
    x = np.ascontiguousarray(a, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(x).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = np.clip(np.round(x * inv[:, None]), -127, 127).astype(np.int8)
    out = np.zeros((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = f16_bits(d).reshape(-1, 1).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def e4m3_table():
    v = np.zeros(256, dtype=np.float64)
    for x in range(256):
        e, m = (x >> 3) & 15, x & 7
        if (x & 0x7F) == 0x7F:
            v[x] = np.nan
            continue
        mag = m / 512.0 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)
        v[x] = -mag if x & 0x80 else mag
    return v


def enc_f8_e4m3(a):
    tab = e4m3_table()
    codes = np.array([c for c in range(256) if not np.isnan(tab[c])], dtype=np.uint8)
    vals = tab[codes]
    order = np.argsort(vals)
    vals, codes = vals[order], codes[order]
    x = np.ascontiguousarray(a, dtype=np.float64).ravel()
    i = np.clip(np.searchsorted(vals, x), 1, len(vals) - 1)
    pick = np.where(np.abs(vals[i - 1] - x) <= np.abs(vals[i] - x), i - 1, i)
    return codes[pick].tobytes()


def random_blocks(rng, n_blocks, nbytes, d_offset, d_value):
    """Random block bytes with a sane fp16 scale at d_offset: every code is a valid code."""
    b = rng.integers(0, 256, size=(n_blocks, nbytes), dtype=np.uint8)
    d = f16_bits(np.full(n_blocks, d_value, dtype=np.float32) * rng.uniform(0.5, 1.5, n_blocks).astype(np.float32))
    b[:, d_offset:d_offset + 2] = d.reshape(-1, 1).view(np.uint8).reshape(-1, 2)
    return b.tobytes()


class Writer:
    def __init__(self):
        self.kv = []
        self.tensors = []

    def add(self, key, vtype, value, atype=None):
        self.kv.append((key, vtype, value, atype))

    def tensor(self, name, dims, ttype, data):
        be, bb = BLOCK[ttype]
        n = int(np.prod(dims))
        assert dims[0] % be == 0, (name, dims, ttype)
        assert len(data) == n // be * bb, (name, len(data), n // be * bb)
        self.tensors.append((name, list(dims), ttype, data))

    @staticmethod
    def _str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _val(self, t, v, at=None):
        fmt = {U8: "B", I8: "b", U16: "H", I16: "h", U32: "I", I32: "i", F32: "f", U64: "Q", I64: "q", F64: "d"}
        if t == STR:
            return self._str(v)
        if t == BOOL:
            return b"\x01" if v else b"\x00"
        if t == ARR:
            return struct.pack("<IQ", at, len(v)) + b"".join(self._val(at, x) for x in v)
        return struct.pack("<" + fmt[t], v)

    def write(self, path):
        out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)))
        for k, t, v, at in self.kv:
            out += self._str(k) + struct.pack("<I", t) + self._val(t, v, at)
        off = 0
        offs = []
        for name, dims, ttype, data in self.tensors:
            offs.append(off)
            off += (len(data) + 31) // 32 * 32
        for (name, dims, ttype, data), o in zip(self.tensors, offs):
            out += self._str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
            out += struct.pack("<IQ", ttype, o)
        out += b"\x00" * ((32 - len(out) % 32) % 32)
        for name, dims, ttype, data in self.tensors:
            out += data + b"\x00" * ((32 - len(data) % 32) % 32)
        Path(path).write_bytes(bytes(out))


def build(out_dir, types, seed):
    rng = np.random.default_rng(seed)
    pub = types == "published"
    # Integer activations round differently in every engine (per 32 here, per 256 or with f16
    # scales elsewhere), and a random router turns those rounding differences into different
    # experts a few layers on. The published-types fixture writes each sublayer back small, so
    # a flipped expert moves the logits by a little instead of a lot.
    damp = 0.08 if pub else 1.0
    tokens, ttypes, merges, special, n_text = tokenizer()
    n_vocab = len(tokens)
    n_layer_all = len(SWA)
    key_len = NOPE + N_ROT
    eng_cols = (NGRAM - 1) * HEADS_PER_NGRAM

    trunk, tab = Writer(), Writer()
    p = ARCH + "."
    trunk.add("general.architecture", STR, ARCH)
    trunk.add("general.name", STR, "hy4f-tiny")
    trunk.add(p + "block_count", U32, n_layer_all)
    trunk.add(p + "nextn_predict_layers", U32, 1)
    trunk.add(p + "context_length", U32, 4096)
    trunk.add(p + "embedding_length", U32, N_EMBD)
    trunk.add(p + "feed_forward_length", U32, N_FF_DENSE)
    trunk.add(p + "attention.head_count_kv", U32, 1)
    trunk.add(p + "attention.head_count", ARR, N_HEAD, U32)
    trunk.add(p + "attention.sliding_window", U32, N_SWA)
    trunk.add(p + "attention.sliding_window_pattern", ARR, SWA, BOOL)
    trunk.add(p + "rope.freq_base", F32, 10000000.0)
    trunk.add(p + "rope.freq_base_swa", F32, 10000.0)
    trunk.add(p + "rope.dimension_count", U32, N_ROT)
    trunk.add(p + "attention.layer_norm_rms_epsilon", F32, 1e-5)
    trunk.add(p + "expert_count", U32, N_EXPERT)
    trunk.add(p + "expert_used_count", U32, N_USED)
    trunk.add(p + "attention.key_length", U32, KV_RANK + N_ROT)
    trunk.add(p + "attention.value_length", U32, KV_RANK)
    trunk.add(p + "leading_dense_block_count", U32, 1)
    trunk.add(p + "vocab_size", U32, n_vocab)
    trunk.add(p + "attention.q_lora_rank", U32, Q_LORA)
    trunk.add(p + "attention.kv_lora_rank", U32, KV_RANK)
    trunk.add(p + "attention.key_length_mla", U32, key_len)
    trunk.add(p + "attention.value_length_mla", U32, V_HEAD)
    trunk.add(p + "expert_feed_forward_length", U32, N_FF_EXP)
    trunk.add(p + "expert_shared_count", U32, 1)
    trunk.add(p + "expert_weights_scale", F32, 3.998)
    trunk.add(p + "expert_weights_norm", BOOL, True)
    trunk.add(p + "expert_gating_func", U32, 2)
    trunk.add(p + "swiglu_clamp_exp", ARR, [CLAMP] * n_layer_all, F32)
    trunk.add(p + "hyper_connection.count", U32, 4)
    trunk.add(p + "hyper_connection.epsilon", F32, 1e-6)
    trunk.add(p + "hyper_connection.magnitude", F32, 2.0)
    trunk.add(p + "attention.indexer.head_count", U32, IDX_HEADS)
    trunk.add(p + "attention.indexer.key_length", U32, IDX_DIM)
    trunk.add(p + "attention.indexer.top_k", U32, IDX_TOPK)
    trunk.add(p + "attention.indexer.types", ARR, [not s for s in SWA], BOOL)
    trunk.add(p + "attention.indexer.kpool", U32, KPOOL)
    trunk.add(p + "attention.indexer.kpool_select_tail", BOOL, True)
    trunk.add(p + "expert_latent_length", U32, N_LAT)
    # Engram: one table for every module's hash heads, prime-sized buckets back to back
    primes = [p_ for p_ in range(53, 1000) if all(p_ % d for d in range(2, int(p_ ** 0.5) + 1))]
    sizes = primes[: len(ENGRAM_LAYERS) * eng_cols]
    offsets = list(np.cumsum([0] + sizes[:-1]).astype(int))
    rows = int(offsets[-1] + sizes[-1])
    mults = [int(x) for x in rng.integers(1 << 40, 1 << 50, size=len(ENGRAM_LAYERS) * NGRAM, dtype=np.int64)]
    token_map = [i % 211 for i in range(n_text)] + [-1] * (n_vocab - n_text)
    token_map[special[f"<｜hy_pad{HYTK}｜>"]] = 3
    token_map[special[f"<｜hy_start{HYTK}｜>"]] = 5
    trunk.add(p + "ple.layers", ARR, ENGRAM_LAYERS, U32)
    trunk.add(p + "ple.ngram_size", U32, NGRAM)
    trunk.add(p + "ple.heads_per_ngram", U32, HEADS_PER_NGRAM)
    trunk.add(p + "embedding_length_per_layer_input", U32, ENGRAM_DIM)
    trunk.add(p + "ple.layer_multipliers", ARR, mults, U64)
    trunk.add(p + "ple.head_offsets", ARR, offsets, U32)
    trunk.add(p + "ple.head_vocab_sizes", ARR, sizes, U32)
    trunk.add(p + "engram.pad_token_id", U32, special[f"<｜hy_pad{HYTK}｜>"])
    trunk.add(p + "engram.token_map", ARR, token_map, I32)
    trunk.add("tokenizer.ggml.model", STR, "gpt2")
    trunk.add("tokenizer.ggml.pre", STR, "hy_v4")
    trunk.add("tokenizer.ggml.tokens", ARR, tokens, STR)
    trunk.add("tokenizer.ggml.token_type", ARR, ttypes, I32)
    trunk.add("tokenizer.ggml.merges", ARR, merges, STR)
    trunk.add("tokenizer.ggml.bos_token_id", U32, special[f"<｜hy_start{HYTK}｜>"])
    trunk.add("tokenizer.ggml.eos_token_id", U32, special[f"<｜hy_end{HYTK}｜>"])
    trunk.add("tokenizer.ggml.padding_token_id", U32, special[f"<｜hy_pad{HYTK}｜>"])
    trunk.add("tokenizer.ggml.add_bos_token", BOOL, False)
    trunk.add("split.no", U16, 0)
    trunk.add("split.count", U16, 2)
    tab.add("split.no", U16, 1)
    tab.add("split.count", U16, 2)

    def normal(shape, std):
        return rng.standard_normal(shape).astype(np.float32) * np.float32(std)

    def mat(w, name, cols, rows, std, ttype=T_Q8_0, experts=None):
        dims = [cols, rows] + ([experts] if experts else [])
        if not pub:
            ttype = T_F32
        n = int(np.prod(dims))
        if ttype in (T_IQ2_XXS, T_IQ2_S, T_Q3_K):
            be, bb = BLOCK[ttype]
            d_off = {T_IQ2_XXS: 0, T_IQ2_S: 0, T_Q3_K: 108}[ttype]
            d_val = {T_IQ2_XXS: std / 25.0, T_IQ2_S: std / 25.0, T_Q3_K: std / 64.0}[ttype]
            data = random_blocks(rng, n // be, bb, d_off, d_val)
        else:
            a = normal(n, std)
            data = {T_F32: enc_f32, T_Q8_0: enc_q8_0, T_BF16: enc_bf16, T_F8_E4M3: enc_f8_e4m3}[ttype](a)
        w.tensor(name, dims, ttype, data)

    def vec(w, name, dims, mean, std):
        w.tensor(name, dims, T_F32, enc_f32(mean + normal(int(np.prod(dims)), std)))

    def hc(prefix, n_mix, n_scale):
        vec(trunk, prefix + "_fn.weight", [4 * N_EMBD, n_mix], 0.0, 0.5 / np.sqrt(4 * N_EMBD))
        vec(trunk, prefix + "_base.weight", [n_mix], 0.0, 0.5)
        vec(trunk, prefix + "_scale.weight", [n_scale], 1.0, 0.2)

    mat(trunk, "token_embd.weight", N_EMBD, n_vocab, 1.0, T_Q8_0)
    mat(trunk, "output.weight", N_EMBD, n_vocab, 4.0 / np.sqrt(N_EMBD), T_BF16)
    vec(trunk, "output_norm.weight", [N_EMBD], 1.0, 0.1)
    hc("output_hc", 4, 1)
    for il in range(n_layer_all):
        b = f"blk.{il}."
        nh = N_HEAD[il]
        mtp = il == N_TRUNK
        hc(b + "hc_attn", 8, 2)
        hc(b + "hc_ffn", 8, 2)
        vec(trunk, b + "attn_norm.weight", [N_EMBD], 1.0, 0.1)
        mat(trunk, b + "attn_q_a.weight", N_EMBD, Q_LORA, 1 / np.sqrt(N_EMBD))
        vec(trunk, b + "attn_q_a_norm.weight", [Q_LORA], 1.0, 0.1)
        mat(trunk, b + "attn_q_b.weight", Q_LORA, nh * key_len, 1 / np.sqrt(Q_LORA))
        mat(trunk, b + "attn_kv_a_mqa.weight", N_EMBD, KV_RANK + N_ROT, 1 / np.sqrt(N_EMBD))
        vec(trunk, b + "attn_kv_a_norm.weight", [KV_RANK], 1.0, 0.1)
        mat(trunk, b + "attn_k_b.weight", NOPE, KV_RANK, 1 / np.sqrt(NOPE), experts=nh)
        mat(trunk, b + "attn_v_b.weight", KV_RANK, V_HEAD, 1 / np.sqrt(KV_RANK), experts=nh)
        vec(trunk, b + "attn_sinks.weight", [nh], 0.0, 1.0)
        mat(trunk, b + "attn_gate.weight", N_EMBD, nh * V_HEAD, 1 / np.sqrt(N_EMBD))
        mat(trunk, b + "attn_output.weight", nh * V_HEAD, N_EMBD, 1 / np.sqrt(nh * V_HEAD))
        vec(trunk, b + "post_attention_norm.weight", [N_EMBD], damp, 0.1 * damp)
        vec(trunk, b + "ffn_norm.weight", [N_EMBD], 1.0, 0.1)
        vec(trunk, b + "post_ffw_norm.weight", [N_EMBD], 0.5 * damp, 0.1 * damp)
        if not SWA[il]:
            mat(trunk, b + "indexer.attn_k.weight", N_EMBD, IDX_DIM, 1 / np.sqrt(N_EMBD))
            vec(trunk, b + "indexer.k_norm.weight", [IDX_DIM], 1.0, 0.1)
            mat(trunk, b + "indexer_compressor_value.weight", IDX_DIM, IDX_DIM, 1 / np.sqrt(IDX_DIM))
            mat(trunk, b + "indexer_compressor_gate.weight", IDX_DIM, IDX_DIM, 1 / np.sqrt(IDX_DIM))
            vec(trunk, b + "indexer_compressor_ape.weight", [IDX_DIM, KPOOL], 0.0, 0.5)
            vec(trunk, b + "indexer_compressor_norm.weight", [IDX_DIM], 1.0, 0.1)
            mat(trunk, b + "indexer.attn_q_b.weight", Q_LORA, IDX_HEADS * IDX_DIM, 1 / np.sqrt(Q_LORA))
            vec(trunk, b + "indexer.proj.weight", [N_EMBD, IDX_HEADS], 0.0, 1 / np.sqrt(N_EMBD))
        if il in ENGRAM_LAYERS:
            vec(trunk, b + "engram_gate.weight", [N_EMBD, 4], 1.0, 0.5)
            vec(trunk, b + "engram_hc_scale.weight", [N_EMBD, 4], 0.0, 0.3)
            mat(trunk, b + "engram_kv.weight", eng_cols * ENGRAM_DIM, 5 * N_EMBD, 1 / np.sqrt(eng_cols * ENGRAM_DIM))
            vec(trunk, b + "engram_kv_b.weight", [N_EMBD, 5], 0.0, 0.1)
            vec(trunk, b + "engram_lookup_norm.weight", [ENGRAM_DIM, eng_cols], 1.0, 0.1)
            vec(trunk, b + "engram_pre_gamma.weight", [N_EMBD], 0.3 * damp, 0.05 * damp)
        if il == 0:
            mat(trunk, b + "ffn_gate.weight", N_EMBD, N_FF_DENSE, 1 / np.sqrt(N_EMBD))
            mat(trunk, b + "ffn_up.weight", N_EMBD, N_FF_DENSE, 1 / np.sqrt(N_EMBD))
            mat(trunk, b + "ffn_down.weight", N_FF_DENSE, N_EMBD, 1 / np.sqrt(N_FF_DENSE))
        else:
            vec(trunk, b + "ffn_gate_inp.weight", [N_EMBD, N_EXPERT], 0.0, 2 / np.sqrt(N_EMBD))
            vec(trunk, b + "exp_probs_b.bias", [N_EXPERT], 0.0, 0.05)
            mat(trunk, b + "ffn_routed_down.weight", N_EMBD, N_LAT, 1 / np.sqrt(N_EMBD))
            mat(trunk, b + "ffn_routed_up.weight", N_LAT, N_EMBD, 1 / np.sqrt(N_LAT))
            mat(trunk, b + "ffn_gate_shexp.weight", N_EMBD, N_FF_SH, 1 / np.sqrt(N_EMBD))
            mat(trunk, b + "ffn_up_shexp.weight", N_EMBD, N_FF_SH, 1 / np.sqrt(N_EMBD))
            mat(trunk, b + "ffn_down_shexp.weight", N_FF_SH, N_EMBD, 1 / np.sqrt(N_FF_SH))
            gate_t, down_t = (T_Q3_K, T_Q3_K) if mtp else (T_IQ2_XXS, T_IQ2_S)
            mat(trunk, b + "ffn_gate_exps.weight", N_LAT, N_FF_EXP, 1 / np.sqrt(N_LAT), gate_t, N_EXPERT)
            mat(trunk, b + "ffn_up_exps.weight", N_LAT, N_FF_EXP, 1 / np.sqrt(N_LAT), gate_t, N_EXPERT)
            mat(trunk, b + "ffn_down_exps.weight", N_FF_EXP, N_LAT, 1 / np.sqrt(N_FF_EXP), down_t, N_EXPERT)
        if mtp:
            mat(trunk, b + "nextn.eh_proj.weight", 2 * N_EMBD, N_EMBD, 1 / np.sqrt(2 * N_EMBD))
            for nm in ("enorm", "hnorm", "shared_head_norm"):
                vec(trunk, b + f"nextn.{nm}.weight", [N_EMBD], 1.0, 0.1)
    mat(tab, "per_layer_token_embd.weight", ENGRAM_DIM, rows, 1.0, T_F8_E4M3)
    n_tensors = len(trunk.tensors) + len(tab.tensors)
    trunk.add("split.tensors.count", I32, n_tensors)
    tab.add("split.tensors.count", I32, n_tensors)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trunk.write(out / "hy4f-tiny-00001-of-00002.gguf")
    tab.write(out / "hy4f-tiny-00002-of-00002.gguf")
    return out / "hy4f-tiny-00001-of-00002.gguf"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--types", choices=("f32", "published"), default="published")
    ap.add_argument("--seed", type=int, default=4)
    a = ap.parse_args()
    print(build(a.out_dir, a.types, a.seed))


if __name__ == "__main__":
    main()
