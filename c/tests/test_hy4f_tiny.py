#!/usr/bin/env python3
"""The hy4f engine on tiny random-weight Hy4-flash GGUFs (tools/make_hy4f_tiny.py).

Two fixtures: every matrix F32 (no activation rounding anywhere, so the engine and the
reference agree to float noise), and the published files' types (Q8_0, BF16, IQ2_XXS, IQ2_S,
Q3_K, F8_E4M3), where each engine rounds its activations its own way.

Against RustingStrata's CPU reference (`rustingstrata generate`, STRATA_DS_GPU=0; the binary
from --ref, HY4F_REF or ~/src/RustingStrata/target/release/rustingstrata, its checks skipped
when there is none): the prompt's token ids, the greedy tokens and the logits of every step,
with and without HY4F_ABLATE. Against itself: a prompt in one chunk and token by token, and
SERVE=1 turns that reuse the held prefix or the state file give the cold run's tokens. With
--vulkan, the routed experts on the Vulkan tier (COLI_VULKAN=1, COLI_VK_CHAIN=0) against the
CPU's: every expert resident from the warm start, and none at first (the prompt streams them);
and the dense chain (hy4f_chain.h) with the tier against the CPU, with and without
HY4F_ABLATE: the prompt in one chunk, in chunks, token by token, in several blocks, a partial
chain, prompts only, a device lost midway, and the serve turns on the chain.

  python3 tests/test_hy4f_tiny.py --binary ./hy4f [--ref PATH] [--keep DIR] [--vulkan]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools"))
from gguf_reader import GGUFReader  # noqa: E402

PROMPTS = [
    "hello world",
    "the quick brown fox jumps over the lazy dog and the sun",
    "she said that they would go there and then come back here with them, the dog sleeps in the sun "
    "and the fox runs over the hill while the news of the day comes in",
]
NGEN = 12
# F32 weights: both engines compute in floats, in different orders.
TOL_F32 = 1e-3
# Published types: integer activations rounded per 32 here and per 256 or with f16 scales in
# the reference. A router or indexer near tie then goes the other way now and then (16
# experts top-4: about 2% of the decisions on this fixture), and that position's logits jump
# (measured up to 0.86). So: the median over the steps of the largest logit difference
# (measured at most 0.056), and the greedy tokens may part only at a step whose top two are
# within TIE_PUBLISHED of each other (measured: 0.196 at the one parting).
TOL_PUBLISHED = 0.1
TIE_PUBLISHED = 1.0

FAILS = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def compare(tag, what, out, lg, rout, rlg, tol, tie):
    """Greedy tokens and per-step logits [steps][vocab] of a run against another's (r*).

    tie None: every step's logits within tol and the same tokens. Otherwise the steps up to
    the first parting (both engines on the same tokens): their median largest difference
    within tol, and the parting at a near tie of the other's top two."""
    n = min(len(lg), len(rlg))
    part = next((s for s in range(n) if s >= len(rout) or out[s] != rout[s]), None)
    diffs = [float(np.abs(lg[s] - rlg[s]).max()) for s in range(n if part is None else part + 1)]
    scale = float(np.abs(rlg).max())
    if tie is None:
        check(out == rout, f"{tag} greedy tokens are {what}'s: {out} vs {rout}")
        check(n >= 1 and max(diffs) <= tol, f"{tag} logits of {n} steps within {tol} of {what}'s "
                                            f"(max {max(diffs):.3g}, scale {scale:.3g})")
        return
    if part is None:
        check(len(out) == len(rout), f"{tag} greedy tokens are {what}'s: {out} vs {rout}")
    else:
        top = np.sort(rlg[part])[::-1]
        margin = float(top[0] - top[1])
        check(margin < tie, f"{tag} greedy tokens are {what}'s up to step {part}, a near tie there "
                            f"(top two {margin:.3g} apart, under {tie})")
    med = float(np.median(diffs))
    check(med <= tol, f"{tag} logits of {len(diffs)} steps: median largest difference from {what}'s "
                      f"{med:.3g} within {tol} (max {max(diffs):.3g}, scale {scale:.3g})")


def output_matrix(gguf):
    r = GGUFReader(str(gguf))
    t = next(x for x in r.tensors if x["name"] == "output.weight")
    with open(r.path, "rb") as f:
        f.seek(t["abs_offset"])
        raw = f.read(t["nbytes"])
    r.close()
    if t["type_name"] == "F32":
        w = np.frombuffer(raw, dtype=np.float32)
    elif t["type_name"] == "BF16":
        w = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        raise SystemExit(f"output.weight of type {t['type_name']}")
    return w.reshape(t["dims"][1], t["dims"][0]).astype(np.float64)


def ablate_file(path, points, n_embd, k=2, seed=7):
    rng = np.random.default_rng(seed)
    dirs = np.zeros((points, 4, k, n_embd), dtype=np.float32)
    for p in range(points):
        for s in range(4):
            q, _ = np.linalg.qr(rng.standard_normal((n_embd, k)))
            dirs[p, s] = q.T
    with open(path, "wb") as f:
        f.write(np.array([points, 4, k, n_embd], dtype=np.int32).tobytes())
        f.write(dirs.tobytes())


def run_colibri(binary, model, prompt, chunk, ablate=None, env_extra=None):
    with tempfile.TemporaryDirectory() as td:
        lpath = Path(td) / "logits.f32"
        env = dict(os.environ, SNAP=str(model), HY4F_PROMPT=prompt, NGEN=str(NGEN), HY4F_LOGITS=str(lpath),
                   HY4F_CHUNK=str(chunk), COLI_NO_OMP_TUNE="1", COLI_VULKAN="0")
        env.pop("HY4F_ABLATE", None)
        if ablate:
            env["HY4F_ABLATE"] = str(ablate)
        env.update(env_extra or {})
        p = subprocess.run([str(binary), "4"], env=env, capture_output=True, text=True, timeout=600)
        if p.returncode:
            raise SystemExit(f"hy4f failed ({p.returncode}):\n{p.stderr[-3000:]}")
        ids = [int(x) for x in re.search(r"prompt tokens:([ \d]*)", p.stderr).group(1).split()]
        out = [int(x) for x in re.search(r"output tokens:([ \d]*)", p.stdout).group(1).split()]
        logits = np.fromfile(lpath, dtype=np.float32)
    return ids, out, logits, p.stderr


def run_ref(ref, gguf, prompt, w_out, ablate=None):
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, STRATA_DS_GPU="0", STRATA_DS_DUMP=td, STRATA_DS_TRACE="1")
        env.pop("HY4F_ABLATE", None)
        if ablate:
            env["HY4F_ABLATE"] = str(ablate)
        p = subprocess.run([str(ref), "generate", "--model", str(gguf), "--prompt", prompt, "-n", str(NGEN)],
                           env=env, capture_output=True, text=True, timeout=600)
        if p.returncode:
            raise SystemExit(f"reference failed ({p.returncode}):\n{p.stderr[-3000:]}")
        ids = [int(x) for x in re.findall(r"\d+", re.search(r"prompt tokens: \[([^\]]*)\]", p.stderr).group(1))]
        out = [int(x) for x in re.findall(r"\d+", re.search(r"output tokens: \[([^\]]*)\]", p.stderr).group(1))]
        rn = np.fromfile(Path(td) / "result_norm.f32", dtype=np.float32).reshape(-1, w_out.shape[1])
    return ids, out, (rn.astype(np.float64) @ w_out.T).astype(np.float32)


def until_eos(tokens, eos):
    return tokens[:tokens.index(eos)] if eos in tokens else tokens


def serve(binary, model, prompts, env_extra=None):
    """One SERVE=1 engine, the prompts as turns in order, greedy: the token text of each.

    Its stdin ends right after the last SUBMIT: every turn must still run to its DONE."""
    env = dict(os.environ, SNAP=str(model), SERVE="1", COLI_NO_OMP_TUNE="1", COLI_PREFIX_LOG="1", COLI_VULKAN="0")
    env.update(env_extra or {})
    payload = b""
    for i, pr in enumerate(prompts):
        b = pr.encode()
        payload += f"SUBMIT r{i} 0 {len(b)} {NGEN} 0 1\n".encode() + b + b"\n"
    p = subprocess.run([str(binary), "4"], env=env, input=payload, capture_output=True, timeout=600)
    if p.returncode:
        raise SystemExit(f"hy4f serve failed ({p.returncode}):\n{p.stderr.decode(errors='replace')[-3000:]}")
    texts, done = {f"r{i}": b"" for i in range(len(prompts))}, set()
    out, at = p.stdout, 0
    while at < len(out):
        nl = out.index(b"\n", at)
        line = out[at:nl].decode(errors="replace")
        at = nl + 1
        if line.startswith("DATA "):
            _, rid, n = line.split()[:3]
            texts[rid] += out[at:at + int(n)]
            at += int(n) + 1
        elif line.startswith("DONE "):
            done.add(line.split()[1])
        elif line.startswith("ERROR"):
            raise SystemExit(f"hy4f serve: {line}")
    if done != set(texts):
        raise SystemExit(f"hy4f serve: turns {sorted(set(texts) - done)} ended without DONE")
    return [texts[f"r{i}"] for i in range(len(prompts))], p.stderr.decode(errors="replace")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=str(ROOT / "hy4f"))
    ap.add_argument("--ref", default=os.environ.get("HY4F_REF", str(Path.home() / "src/RustingStrata/target/release/rustingstrata")))
    ap.add_argument("--keep", default=None, help="build the fixtures here and leave them")
    ap.add_argument("--vulkan", action="store_true", help="also the Vulkan expert tier (a VK=1 build and a device)")
    a = ap.parse_args()
    binary = Path(a.binary).resolve()
    ref = Path(a.ref) if a.ref and Path(a.ref).is_file() else None
    if not ref:
        print(f"note: no RustingStrata binary at {a.ref}: the reference comparisons are skipped")
    work = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="hy4f-tiny-"))
    try:
        for types, tol, tie in (("f32", TOL_F32, None), ("published", TOL_PUBLISHED, TIE_PUBLISHED)):
            gdir, model = work / f"{types}-gguf", work / types
            subprocess.run([sys.executable, str(ROOT / "tools/make_hy4f_tiny.py"), str(gdir), "--types", types],
                           check=True, capture_output=True)
            gguf = gdir / "hy4f-tiny-00001-of-00002.gguf"
            subprocess.run([sys.executable, str(ROOT / "tools/gguf_import.py"), str(gguf), str(model)],
                           check=True, capture_output=True)
            r = GGUFReader(str(gguf))
            meta = r.metadata
            r.close()
            n_layer = int(meta["hy_v4_flash.block_count"]) - int(meta["hy_v4_flash.nextn_predict_layers"])
            n_embd = int(meta["hy_v4_flash.embedding_length"])
            eos = int(meta["tokenizer.ggml.eos_token_id"])
            abl = work / f"{types}-ablate.bin"
            ablate_file(abl, n_layer + 1, n_embd)
            w_out = output_matrix(gguf)
            vocab = w_out.shape[0]
            for pi, prompt in enumerate(PROMPTS):
                for ab in (None, abl):
                    tag = f"[{types} prompt {pi}{' ablate' if ab else ''}]"
                    ids, out, lg, _ = run_colibri(binary, model, prompt, 512, ab)
                    ids1, out1, lg1, _ = run_colibri(binary, model, prompt, 1, ab)
                    lg, lg1 = lg.reshape(-1, vocab), lg1.reshape(-1, vocab)
                    check(ids == ids1, f"{tag} one chunk and token by token read the same prompt")
                    compare(tag + " one chunk vs token by token:", "token by token", out, lg, out1, lg1, tol, tie)
                    if ab:
                        lg0 = run_colibri(binary, model, prompt, 512)[2].reshape(-1, vocab)
                        check(np.abs(lg - lg0).max() > 0.01, f"{tag} the refusal directions change the logits "
                                                             f"(max {np.abs(lg - lg0).max():.3g})")
                    if not ref:
                        continue
                    rids, rout, rlg = run_ref(ref, gguf, prompt, w_out, ab)
                    check(ids == rids, f"{tag} prompt token ids are the reference's ({len(ids)} tokens)")
                    compare(tag, "the reference", until_eos(out, eos), lg, rout, rlg, tol, tie)
            if a.vulkan:
                # COLI_VK_STAGED=0 for every device run: the staged uploads' mapped window takes
                # 13 GiB at the start, and what it leaves depends on how much of it the run before
                # has given back yet (then the tier or the chain's fit may find no room)
                chain_env = {"COLI_VULKAN": "1", "COLI_VK_STAGED": "0", "USAGE_SAVE": "0"}
                # the tier alone (COLI_VK_CHAIN=0): every expert on the device from the warm start,
                # then none at first: the prompt's step streams the cold ones, decode computes the
                # rest on the CPU and promotes them
                _, out, lg, _ = run_colibri(binary, model, PROMPTS[2], 512)
                for warm in ("1", "0"):
                    tag = f"[{types} vulkan, warm start {'on' if warm == '1' else 'off'}]"
                    _, vout, vlg, log = run_colibri(binary, model, PROMPTS[2], 512, env_extra={
                        **chain_env, "COLI_VK_CHAIN": "0", "COLI_VK_TIER_WARM": warm})
                    check("[VK] tier hy4f: on" in log, f"{tag} the tier is on")
                    if warm == "0":
                        streamed = sum(int(x) for x in re.findall(r"(\d+) streamed", log))
                        check(streamed > 0, f"{tag} the prompt streams cold experts ({streamed})")
                    compare(tag, "the CPU", vout, vlg.reshape(-1, vocab), out, lg.reshape(-1, vocab), tol, tie)
                # the dense chain (hy4f_chain.h) with the tier: the prompt in one chunk, in chunks
                # of 7 rows, token by token, in blocks of 16 (each forward's mirrors from the host),
                # the first 3 layers only, prompts only, and a device lost after some frames (the
                # CPU runs the forward again and the rest)
                runs = [("one chunk", {}), ("chunks of 7 rows", {"HY4F_CHAIN_ROWS": "7"}),
                        ("token by token", {"HY4F_CHUNK": "1"}),
                        ("blocks of 16 in chunks of 5", {"HY4F_BLOCK": "16", "HY4F_CHAIN_ROWS": "5"}),
                        ("the first 3 layers", {"COLI_VK_CHAIN_LAYERS": "3"}), ("prompts only", {"COLI_VK_CHAIN": "2"}),
                        ("a lost device", {"COLI_VK_CHAIN_FAULT": "60"})]
                for ab in (None, abl):
                    _, out, lg, _ = run_colibri(binary, model, PROMPTS[2], 512, ab)
                    for what, extra in runs:
                        tag = f"[{types} chain, {what}{', ablate' if ab else ''}]"
                        _, vout, vlg, log = run_colibri(binary, model, PROMPTS[2], 512, ab,
                                                        env_extra={**chain_env, **extra})
                        on = re.search(r"\[VK\] hy4f chain: (\d+) of (\d+) layers on the device \(", log)
                        fw = re.search(r"\[VK\] hy4f chain: (\d+) forwards", log)
                        say = [x for x in log.splitlines() if x.startswith("[VK]")]
                        check(on is not None and fw is not None and int(fw.group(1)) > 0,
                              f"{tag} the chain ran ({on.group(0) if on else 'not on'}; "
                              f"{fw.group(1) if fw else 0} forwards){'' if on else ': ' + ' | '.join(say)[-600:]}")
                        if "COLI_VK_CHAIN_FAULT" in extra:
                            check("a frame failed" in log, f"{tag} the failed frame hands the layers to the CPU")
                        compare(tag, "the CPU", vout, vlg.reshape(-1, vocab), out, lg.reshape(-1, vocab), tol, tie)
            # serving: a turn that extends the previous one reuses its positions, and a new engine
            # restores them from the state file; both give the cold run's tokens
            cold = [serve(binary, model, [p])[0][0] for p in PROMPTS[:2]]
            turns, log = serve(binary, model, [PROMPTS[1], PROMPTS[1] + " and", PROMPTS[1]])
            check(turns[0] == cold[1] and turns[2] == cold[1], f"[{types} serve] a repeated prompt gives the cold tokens")
            check("[PREFIX] reusing" in log and re.search(r"reusing (\d+) of", log.split("[PREFIX]")[2]).group(1) != "0",
                  f"[{types} serve] the second turn reuses the held prefix")
            ext = serve(binary, model, [PROMPTS[1] + " and"])[0][0]
            check(turns[1] == ext, f"[{types} serve] a prompt extending the held one gives the cold tokens")
            state = work / f"{types}.state"
            state.unlink(missing_ok=True)
            serve(binary, model, [PROMPTS[1]], {"HY4F_STATE_FILE": str(state)})
            again, log = serve(binary, model, [PROMPTS[1] + " and"], {"HY4F_STATE_FILE": str(state)})
            check("state: restored" in log and again[0] == ext,
                  f"[{types} serve] a new engine restores the state file and continues from it")
            if a.vulkan:
                # the same on the chain: a reused prefix, a truncation and a restored state are the
                # host's, and the device's copies follow them (hyc_lower)
                vk = chain_env
                vext = serve(binary, model, [PROMPTS[1] + " and"], vk)[0][0]
                vturns, log = serve(binary, model, [PROMPTS[1], PROMPTS[1] + " and", PROMPTS[1]], vk)
                check("hy4f chain:" in log and vturns[0] == vturns[2] and vturns[1] == vext,
                      f"[{types} serve, chain] the held prefix and a repeated prompt give the cold tokens")
                if tie is None:
                    check(vturns == turns, f"[{types} serve, chain] the turns give the CPU's tokens")
                state.unlink(missing_ok=True)
                serve(binary, model, [PROMPTS[1]], {**vk, "HY4F_STATE_FILE": str(state)})
                again, log = serve(binary, model, [PROMPTS[1] + " and"], {**vk, "HY4F_STATE_FILE": str(state)})
                check("state: restored" in log and "hy4f chain:" in log and again[0] == vext,
                      f"[{types} serve, chain] a new engine restores the state file and continues from it")
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\n{'FAILED: ' + str(len(FAILS)) if FAILS else 'all passed'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
