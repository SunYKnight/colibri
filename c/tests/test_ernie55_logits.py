"""ERNIE 5.5 Flash (ernie55.c) against its torch reference (tools/ernie55_ref.py), logit for logit.

The tiny fixture (ERNIE55_TINY, a random ernie5_5_moe checkpoint with the release's layout: 13 HCA and 2 DSA
layers, 128x128 block FP8, MXFP4 experts) is run on the same token ids by both. The engine's DUMP holds every
logits row it computed: the prompt's, then one per decode step.

- 40 tokens: every prompt row and every decode row within 1e-3 of the reference, the same greedy tokens.
- E55_PREFILL_CHUNK feeds the prompt one token a forward (the decode path) or in odd chunks: within 1e-3 of the
  batched forward.
- 600 tokens on a copy of the fixture with index_topk = 32: the DSA layers select from position 160 on (dense
  while seq - window <= index_topk), so the indexer, its top-k and the window merge are exercised, as are the
  HCA window ring and the compressor (groups of 128).

On the device (ERNIE55_VK=1, a VK=1 build and a Vulkan device): the same runs with the dense chain and the expert
tier on (COLI_VULKAN=1, COLI_VK_CHAIN=1), against the reference within 1e-3 and against the CPU's run row for row
within 1e-4 of the row's largest logit (the chain gate of tests/vulkan_engines.sh), the same greedy tokens; the
600-token prompt also in chunks of 7 rows of the chain (its window ring wrapping inside a forward) and one token a
forward.

Needs torch (the uv line in tools/ernie55_ref.py's header) and a built ./ernie55.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError as e:
    raise unittest.SkipTest(f"torch and numpy are needed for the reference: {e}")

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "tools"))
import ernie55_ref as R  # noqa: E402

ENGINE = HERE / ("ernie55.exe" if sys.platform == "win32" else "ernie55")
FIXTURE = Path(os.environ.get("ERNIE55_TINY", HERE / "ernie55_tiny"))
TOL = 1e-3


def reference(snap, n, gen, overrides=None):
    """Prompt ids, greedy tokens, and the logits of every prompt row and every decode step [n + gen, vocab]."""
    torch.set_num_threads(2)
    m = R.RefModel(str(snap), overrides)
    ids = R.fixed_prompt(n, m.c["vocab_size"])
    rows = [m.forward(ids)]
    tokens, nxt = [], int(rows[0][-1].argmax())
    for _ in range(gen):
        tokens.append(nxt)
        rows.append(m.run([nxt]))
        nxt = int(rows[-1][-1].argmax())
    return ids, tokens, torch.cat(rows).numpy()


def engine(snap, ids, tokens, tmp, **env):
    """The engine's dump [rows, vocab] and its greedy tokens."""
    ref = Path(tmp) / "ref.json"
    ref.write_text(json.dumps({"prompt_ids": ids, "output_ids": tokens}))
    dump = Path(tmp) / f"logits{len(list(Path(tmp).glob('logits*')))}.bin"
    run_env = dict(os.environ, SNAP=str(snap), DUMP=str(dump), OMP_NUM_THREADS="2", COLI_VULKAN="0")
    run_env.update(env)
    p = subprocess.run([str(ENGINE), "16", str(ref)], env=run_env, capture_output=True, text=True, timeout=600)
    got = [int(t) for t in p.stdout.split()]
    data = np.fromfile(dump, dtype=np.float32)
    return data.reshape(-1, len(data) // (len(ids) + len(tokens) - 1)), got, p.stderr


def compare(test, a, b, what):
    rows = min(len(a), len(b))
    worst = np.abs(a[:rows] - b[:rows]).max(axis=1)
    top1 = int((a[:rows].argmax(axis=1) == b[:rows].argmax(axis=1)).sum())
    print(f"\n{what}: {rows} rows, max |dlogit| {worst.max():.3e} (row {worst.argmax()}), top-1 {top1}/{rows}",
          file=sys.stderr)
    test.assertLessEqual(float(worst.max()), TOL, f"{what}: row {worst.argmax()}")
    test.assertEqual(top1, rows, what)


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built ernie55 and the tiny fixture (ERNIE55_TINY) required")
class Ernie55Logits(unittest.TestCase):
    def test_prompt_and_decode_match_the_reference(self):
        ids, tokens, want = reference(FIXTURE, 40, 8)
        with tempfile.TemporaryDirectory() as tmp:
            got, out, err = engine(FIXTURE, ids, tokens, tmp)
            self.assertEqual(out, tokens, err[-2000:])
            self.assertEqual(len(got), 40 + 7, err[-2000:])   # the last token is not fed back
            compare(self, got, want, "40 tokens + 7 decode steps vs reference")
            for chunk in ("1", "7"):
                inc, out, err = engine(FIXTURE, ids, tokens, tmp, E55_PREFILL_CHUNK=chunk)
                self.assertEqual(out, tokens, err[-2000:])
                compare(self, inc, got, f"prompt in chunks of {chunk} vs one forward")

    def test_sparse_dsa_past_index_topk(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "k32"
            snap.mkdir()
            for f in FIXTURE.iterdir():
                if f.name != "config.json":
                    (snap / f.name).symlink_to(f.resolve())
            config = json.loads((FIXTURE / "config.json").read_text())
            config["index_topk"] = 32
            (snap / "config.json").write_text(json.dumps(config))
            ids, tokens, want = reference(snap, 600, 8)
            got, out, err = engine(snap, ids, tokens, tmp)
            self.assertEqual(out, tokens, err[-2000:])
            compare(self, got, want, "600 tokens, index_topk 32, + 7 decode steps vs reference")
            del want
            # one token a forward (the decode path through the ring, the compressor and the indexer), and chunks
            # of 129 that cross the window ring, the compressor's groups and the sparse threshold mid-chunk
            for chunk in ("1", "129"):
                inc, out, err = engine(snap, ids, tokens, tmp, E55_PREFILL_CHUNK=chunk)
                self.assertEqual(out, tokens, err[-2000:])
                compare(self, inc, got, f"600 tokens in chunks of {chunk} vs one forward")


def close_to_cpu(test, vk, cpu, what):
    """Every row within 1e-4 of the CPU row's largest |logit|."""
    rows = min(len(vk), len(cpu))
    test.assertEqual(len(vk), len(cpu), what)
    rel = np.abs(vk[:rows] - cpu[:rows]).max(axis=1) / np.abs(cpu[:rows]).max(axis=1)
    print(f"\n{what}: {rows} rows, max |dlogit| / max |logit| {rel.max():.2e} (row {rel.argmax()})", file=sys.stderr)
    test.assertLessEqual(float(rel.max()), 1e-4, f"{what}: row {rel.argmax()}")


@unittest.skipUnless(os.environ.get("ERNIE55_VK") == "1" and ENGINE.exists() and
                     (FIXTURE / "model.safetensors").exists(),
                     "ERNIE55_VK=1, a VK=1 build of ernie55, a Vulkan device and the tiny fixture required")
class Ernie55Vulkan(unittest.TestCase):
    def device(self, snap, ids, tokens, tmp, **env):
        got, out, err = engine(snap, ids, tokens, tmp, COLI_VULKAN="1", COLI_VK_CHAIN="1", COLI_VK_TIER_SYNC="1",
                               COLI_USAGE=str(Path(tmp) / "usage"), **env)
        self.assertRegex(err, r"\[VK\] ernie55 chain: [1-9][0-9]* forwards", err[-3000:])
        self.assertIn("[VK] tier ernie55 run: device", err, err[-3000:])
        return got, out, err

    def test_chain_and_tier_match_the_cpu_and_the_reference(self):
        ids, tokens, want = reference(FIXTURE, 40, 8)
        with tempfile.TemporaryDirectory() as tmp:
            cpu, _, _ = engine(FIXTURE, ids, tokens, tmp)
            # the last run starts the tier empty: a decode step's routed experts mostly the host's, merged into the
            # device's frame, the next layer's guessed experts read ahead (E55_LOOKAHEAD)
            for chunk, cold in (("", False), ("1", False), ("7", False), ("1", True)):
                warm = {"COLI_VK_TIER_WARM": "0", "E55_LOOKAHEAD": "4"} if cold else {}
                got, out, err = self.device(FIXTURE, ids, tokens, tmp, E55_PREFILL_CHUNK=chunk, **warm)
                self.assertEqual(out, tokens, err[-2000:])
                if cold:
                    self.assertRegex(err, r"in the frame: [0-9]+ routes on the device, [1-9][0-9]* merged", err[-3000:])
                compare(self, got, want, f"device, prompt chunks of {chunk or 40}{', cold' * cold} vs reference")
                close_to_cpu(self, got, cpu, f"device, prompt chunks of {chunk or 40}{', cold' * cold} vs the CPU")

    def test_chain_past_index_topk(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "k32"
            snap.mkdir()
            for f in FIXTURE.iterdir():
                if f.name != "config.json":
                    (snap / f.name).symlink_to(f.resolve())
            config = json.loads((FIXTURE / "config.json").read_text())
            config["index_topk"] = 32
            (snap / "config.json").write_text(json.dumps(config))
            ids, tokens, want = reference(snap, 600, 8)
            cpu, _, _ = engine(snap, ids, tokens, tmp)
            # chunks of 7 or 64 rows run the prompt layer by layer (E55_CHAIN_LAYERWISE), once in forwards of 200
            # rows (each from the state the one before left), once with the tier empty and every cold expert
            # streamed to the device (read ahead into RAM, E55_STREAM_AHEAD); the chunk-by-chunk path once more with
            # the switch off
            lw = {"COLI_VK_CHAIN_ROWS": "64", "COLI_VK_TIER_WARM": "0", "COLI_VK_TIER_STREAM_ROWS": "1"}
            for env in ({}, {"COLI_VK_CHAIN_ROWS": "7"}, {"COLI_VK_CHAIN_ROWS": "64", "E55_PREFILL_CHUNK": "200"}, lw,
                        {"COLI_VK_CHAIN_ROWS": "7", "E55_CHAIN_LAYERWISE": "0"}, {"E55_PREFILL_CHUNK": "1"}):
                got, out, err = self.device(snap, ids, tokens, tmp, **env)
                self.assertEqual(out, tokens, err[-2000:])
                if "COLI_VK_CHAIN_ROWS" in env and "E55_CHAIN_LAYERWISE" not in env:
                    self.assertIn("prompt forwards layer by layer", err, err[-3000:])
                if env is lw:
                    self.assertRegex(err, r"stream: [1-9][0-9]* steps, [1-9][0-9]* cold experts", err[-3000:])
                compare(self, got, want, f"device {env}, 600 tokens vs reference")
                close_to_cpu(self, got, cpu, f"device {env}, 600 tokens vs the CPU")


if __name__ == "__main__":
    unittest.main()
