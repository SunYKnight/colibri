#!/usr/bin/env python3
"""Cross-check ernie55_ref.py against llama.cpp's ERNIE 5.5 port (PR #31925).

Steps, each a subcommand so a failure can be repeated alone:

  prepare  copy the HF fixture for the PR's converter. The converter dequantizes the
           128x128 block-FP8 linears itself (`quant_method: fp8`), but has no path for
           the MXFP4 experts (`expert_dtype: mxfp4` has no consumer in conversion/), so
           the experts are written as fp32, decoded by ggml's own MXFP4 dequantizer
           (`ModelBase.repack_mxfp4_blocks` + `gguf.quants.dequantize`) -- not by the
           reference's code. `model.mtp.*` is dropped (num_nextn_predict_layers is 0;
           issue #33577 is that the PR cannot represent this draft layout), and the
           tokenizer config loses its `auto_map` so AutoTokenizer loads tokenizer.json
           without remote code. `--set` overrides config keys in the copy.
  convert  run the PR's convert_hf_to_gguf.py to an F32 GGUF (needs transformers==4.57.6,
           the PR's pin).
  dump     build a small harness against libllama and write the logits of every
           position of a prompt, decoded as one batch or in chunks of --chunk tokens
           (CPU, F32 KV cache, flash attention off). ERNIE55_DUMP=<dir> also writes
           graph intermediates.
  compare  run ernie55_ref.py on the ORIGINAL quantized fixture with the same --set
           and compare.

The PR's build_attention_impl asserts `n_head % n_groups == 0`; the tiny fixture has 4
heads and 8 output groups, so llama.cpp needs a two-line local change before it loads
it (no effect when the groups divide the heads):
    o_group_dim = n_head*n_embd_head/n_groups;  GGML_ASSERT((n_head*n_embd_head) % n_groups == 0);

The DSA sparse path starts once a query has more than index_topk + sliding_window
positions (2176 for the fixture), so the long check uses 2400 tokens, and a second
fixture copy with `--set index_topk=32` makes it select from 160 positions on.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

HARNESS = r"""
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ERNIE55_DUMP=<dir>: the named F32/I32 graph tensors of the LAST decode call are written
// there as <name>.bin (ggml order, ne[0] fastest) with a <name>.shape text file;
// ERNIE55_DUMP_MATCH=a,b keeps only names containing one of the substrings
static const char * g_dump_dir = nullptr;
static const char * g_dump_match = nullptr;

static bool dump_wanted(const ggml_tensor * t) {
    if (!g_dump_dir || t->name[0] == '\0') return false;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) return false;
    if (!g_dump_match) return true;
    std::string list = g_dump_match;
    size_t s = 0;
    bool hit = false;
    while (s <= list.size() && !hit) {
        size_t e = list.find(',', s);
        if (e == std::string::npos) e = list.size();
        hit = e > s && strstr(t->name, list.substr(s, e - s).c_str()) != nullptr;
        s = e + 1;
    }
    return hit;
}

static bool dump_cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return dump_wanted(t);
    if (!dump_wanted(t) || !ggml_is_contiguous(t)) return true;
    std::vector<float> buf(ggml_nelements(t));  // 4-byte elements either way
    ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
    std::string base = std::string(g_dump_dir) + "/" + t->name;
    for (char & ch : base) if (ch == ' ' || ch == '(' || ch == ')') ch = '_';
    FILE * f = fopen((base + ".bin").c_str(), "wb");
    fwrite(buf.data(), sizeof(float), buf.size(), f);
    fclose(f);
    f = fopen((base + ".shape").c_str(), "w");
    fprintf(f, "%lld %lld %lld %lld\n", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
            (long long) t->ne[3]);
    fclose(f);
    return true;
}

// usage: dump model.gguf ids.txt out.bin threads chunk
int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s model ids out threads chunk\n", argv[0]); return 2; }
    g_dump_dir = getenv("ERNIE55_DUMP");
    g_dump_match = getenv("ERNIE55_DUMP_MATCH");
    std::vector<llama_token> ids;
    FILE * f = fopen(argv[2], "r");
    int t;
    while (fscanf(f, "%d", &t) == 1) ids.push_back(t);
    fclose(f);
    const int n = (int) ids.size();
    const int threads = atoi(argv[4]);
    const int chunk = atoi(argv[5]) > 0 ? atoi(argv[5]) : n;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = ((n + 255) / 256 + 1) * 256;
    cp.n_batch = chunk;
    cp.n_ubatch = chunk;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (g_dump_dir) {
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = nullptr;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    FILE * out = fopen(argv[3], "wb");
    llama_batch b = llama_batch_init(chunk, 0, 1);
    for (int s = 0; s < n; s += chunk) {
        const int m = n - s < chunk ? n - s : chunk;
        b.n_tokens = m;
        for (int i = 0; i < m; ++i) {
            b.token[i] = ids[s + i];
            b.pos[i] = s + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", s); return 1; }
        for (int i = 0; i < m; ++i) fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out);
    }
    fclose(out);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""


def parse_overrides(items):
    out = {}
    for item in items:
        k, v = item.split("=", 1)
        out[k] = json.loads(v)
    return out


def cmd_prepare(a):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    sys.path[:0] = [a.llama, os.path.join(a.llama, "gguf-py")]
    import gguf
    from conversion.base import ModelBase

    os.makedirs(a.dst, exist_ok=True)
    out = {}
    for name in sorted(n for n in os.listdir(a.src) if n.endswith(".safetensors")):
        with safe_open(os.path.join(a.src, name), "pt") as f:
            keys = [k for k in f.keys() if not k.startswith("model.mtp.")]
            for k in keys:
                if ".experts." in k and k.endswith("_scale_inv"):
                    continue
                t = f.get_tensor(k)
                if ".experts." in k and t.dtype == torch.int8:
                    raw = ModelBase.repack_mxfp4_blocks(t, f.get_tensor(k + "_scale_inv"))
                    deq = gguf.quants.dequantize(raw, gguf.GGMLQuantizationType.MXFP4)
                    t = torch.from_numpy(deq.reshape(t.shape[0], -1).astype("float32"))
                out[k] = t.contiguous()
    save_file(out, os.path.join(a.dst, "model.safetensors"), metadata={"format": "pt"})

    with open(os.path.join(a.src, "config.json")) as f:
        cfg = json.load(f)
    cfg.update(parse_overrides(a.set))
    cfg["quantization_config"].pop("expert_dtype", None)
    with open(os.path.join(a.dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(a.src, "tokenizer_config.json")) as f:
        tcfg = json.load(f)
    tcfg.pop("auto_map", None)
    tcfg["tokenizer_class"] = "PreTrainedTokenizerFast"
    with open(os.path.join(a.dst, "tokenizer_config.json"), "w") as f:
        json.dump(tcfg, f, indent=2)
    for name in ("tokenizer.json", "generation_config.json"):
        shutil.copy(os.path.join(a.src, name), a.dst)
    print(f"prepared {a.dst}: {len(out)} tensors")


def cmd_convert(a):
    subprocess.run([sys.executable, os.path.join(a.llama, "convert_hf_to_gguf.py"), a.dst,
                    "--outtype", "f32", "--outfile", a.gguf], check=True)


def build_harness(llama: str) -> str:
    exe = os.path.join(llama, "build", "bin", "ernie55-dump")
    src = exe + ".cpp"
    with open(src, "w") as f:
        f.write(HARNESS)
    lib = os.path.join(llama, "build", "bin")
    subprocess.run(["g++", "-O2", "-std=c++17", src, "-o", exe,
                    "-I", os.path.join(llama, "include"), "-I", os.path.join(llama, "ggml", "include"),
                    "-L", lib, "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{lib}"], check=True)
    return exe


def prompt_ids(a):
    sys.path.insert(0, HERE)
    import ernie55_ref
    return ernie55_ref.fixed_prompt(a.n, 201216, a.seed)


def cmd_dump(a):
    exe = build_harness(a.llama)
    ids = prompt_ids(a)
    ids_path = a.out + ".ids"
    with open(ids_path, "w") as f:
        f.write(" ".join(map(str, ids)))
    subprocess.run([exe, a.gguf, ids_path, a.out, str(a.threads), str(a.chunk)], check=True)
    print(f"wrote {a.out}: {len(ids)} x vocab fp32")


def load_dump(directory: str, name: str, dtype):
    import numpy as np
    import torch

    shape = [int(s) for s in open(os.path.join(directory, name + ".shape")).read().split()]
    data = np.fromfile(os.path.join(directory, name + ".bin"), dtype=dtype)
    return torch.from_numpy(data.reshape(shape[::-1])).squeeze()


def replaying_model(ernie55_ref, directory: str, flips: list):
    """A RefModel that takes llama.cpp's discrete choices instead of its own: the experts
    from llama's `ffn_moe_probs_split` (+ the same bias), the indexer picks from its
    `indexer_top_k` minus the window cells. Every place where its own choice differs
    is recorded in `flips` with the reference's margin at the cut."""
    import numpy as np

    class Replay(ernie55_ref.RefModel):
        def route(self, layer, biased, k):
            own = ernie55_ref.topk_lowest(biased, k)
            bias = self.w[f"model.layers.{layer}.block_sparse_moe.e_score_correction_bias"]
            theirs = ernie55_ref.topk_lowest(load_dump(directory, f"ffn_moe_probs_split-{layer}", np.float32)
                                             + bias, k)
            srt = biased.sort(-1, descending=True).values
            for t in (own.sort(-1).values != theirs.sort(-1).values).any(-1).nonzero().flatten().tolist():
                flips.append(("moe", layer, t, float(srt[t, k - 1] - srt[t, k])))
            return theirs

        def index_pick(self, layer, positions, score, k):
            own = ernie55_ref.topk_lowest(score, k)
            sel = load_dump(directory, f"indexer_top_k-{layer}", np.int32).long()
            win = self.c["sliding_window"]
            out = []
            for i, p in enumerate(positions.tolist()):
                row = sel[p]
                row = row[row < p + 1 - win]
                if set(row.tolist()) != set(own[i].tolist()):
                    srt = score[i].sort(descending=True).values
                    flips.append(("indexer", layer, p, float(srt[k - 1] - srt[k])))
                out.append(row)
            return ernie55_ref.torch.stack(out)

    return Replay


def cmd_compare(a):
    import numpy as np
    import torch

    sys.path.insert(0, HERE)
    import ernie55_ref

    torch.set_num_threads(a.threads)
    ids = prompt_ids(a)
    flips: list = []
    cls = replaying_model(ernie55_ref, a.replay, flips) if a.replay else ernie55_ref.RefModel
    m = cls(a.src, parse_overrides(a.set))
    ref = m.forward(ids).numpy()
    if a.replay:
        print(f"replaying llama.cpp's selections from {a.replay}; where the reference would pick otherwise:")
        for kind, layer, pos, margin in flips:
            print(f"  {kind} layer {layer} pos {pos}: reference margin at the cut {margin:.2e}")
    T, V = ref.shape
    llm = np.fromfile(a.out, dtype=np.float32).reshape(-1, V)
    assert llm.shape[0] == T, (llm.shape, T)
    d = np.abs(ref - llm)
    per_pos = d.max(axis=1)
    top_ref, top_llm = ref.argmax(1), llm.argmax(1)
    agree = top_ref == top_llm
    scale = np.abs(ref).max()
    print(f"prompt {T} tokens, set {a.set or '-'}")
    print(f"max |dlogit| {d.max():.3e} (max |logit| {scale:.3f}), mean |dlogit| {d.mean():.3e}")
    print(f"top-1 agreement {agree.sum()}/{T} ({100 * agree.mean():.2f}%)")
    worst = np.argsort(-per_pos)[:5]
    print("worst positions (pos: max|d|):", ", ".join(f"{int(p)}: {per_pos[p]:.2e}" for p in worst))
    for p in np.nonzero(~agree)[0][:20]:
        r_sorted = np.sort(ref[p])[::-1]
        print(f"  pos {p}: ref top-1 {top_ref[p]} ({ref[p, top_ref[p]]:.5f}), llama top-1 {top_llm[p]} "
              f"({llm[p, top_llm[p]]:.5f}); ref margin top1-top2 {r_sorted[0] - r_sorted[1]:.2e}")
    if a.bands:
        edges = [0] + [int(x) for x in a.bands.split(",")] + [T]
        for lo, hi in zip(edges, edges[1:]):
            if hi > lo:
                print(f"  positions [{lo}, {hi}): max|d| {per_pos[lo:hi].max():.3e}, "
                      f"top-1 {agree[lo:hi].sum()}/{hi - lo}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--src", default="/home/jens/models/ernie55-tiny")
    common.add_argument("--dst", default="/tmp/ernie55-tiny-conv")
    common.add_argument("--llama", default=os.path.expanduser("~/src/llama.cpp-ernie"))
    common.add_argument("--gguf", default="/tmp/ernie55-tiny-f32.gguf")
    common.add_argument("--out", default="/tmp/ernie55-llama-logits.bin")
    common.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    common.add_argument("--n", type=int, default=40)
    common.add_argument("--seed", type=int, default=1234)
    common.add_argument("--threads", type=int, default=8)
    common.add_argument("--chunk", type=int, default=0, help="dump: tokens per llama_decode (0 = one batch)")
    common.add_argument("--bands", help="compare: comma-separated position edges for per-band stats")
    common.add_argument("--replay", metavar="DIR",
                        help="compare: take llama.cpp's expert/indexer picks from a one-batch dump made with "
                             "ERNIE55_DUMP=DIR ERNIE55_DUMP_MATCH=ffn_moe_probs_split,indexer_top_k")
    for name in ("prepare", "convert", "dump", "compare"):
        sub.add_parser(name, parents=[common])
    a = ap.parse_args()
    {"prepare": cmd_prepare, "convert": cmd_convert, "dump": cmd_dump, "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
