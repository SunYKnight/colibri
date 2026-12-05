"""ERNIE 5.5 Flash (ernie55.c) through moe_expert_store.h: which experts RAM holds, and which drive reads them, moves
reads and never a value.

The tiny fixture (ERNIE55_TINY) on fixed token ids, each run's DUMP (every logits row it computed) and its greedy
tokens against the plain run's, byte for byte:

- a slot a layer for every routed expert: the plain run, nothing is read twice;
- 2 slots a layer, fewer than a token routes: every step evicts and reads again;
- E55_RAM_FREE_GB above what the machine has: the RAM guard cuts the cache to its floor, top-k a layer;
- COLI_MODEL_MIRROR, a copy of the checkpoint: the reads split between the copies by the expert's hash.

Needs a built ./ernie55 and the fixture; no torch: the engine's own greedy tokens are the ones compared.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("ernie55.exe" if sys.platform == "win32" else "ernie55")
FIXTURE = Path(os.environ.get("ERNIE55_TINY", HERE / "ernie55_tiny"))
PROMPT_ROWS, DECODE_STEPS = 40, 8


def config():
    return json.loads((FIXTURE / "config.json").read_text())


def run(tmp, tag, cap, **env):
    """The run's dump, its greedy tokens and its stderr."""
    ref = Path(tmp) / "ref.json"
    vocab = config()["vocab_size"]
    ref.write_text(json.dumps({"prompt_ids": [(37 * i + 11) % vocab for i in range(PROMPT_ROWS)],
                               "output_ids": [0] * DECODE_STEPS}))
    dump = Path(tmp) / f"{tag}.bin"
    run_env = dict(os.environ, SNAP=str(FIXTURE), DUMP=str(dump), OMP_NUM_THREADS="2", COLI_VULKAN="0", **env)
    p = subprocess.run([str(ENGINE), str(cap), str(ref)], env=run_env, capture_output=True, text=True, timeout=600)
    return dump.read_bytes(), [int(t) for t in p.stdout.split()], p.stderr


def misses(err):
    found = re.search(r"experts: \d+ hits, (\d+) misses", err)
    return int(found.group(1)) if found else -1


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built ernie55 and the tiny fixture (ERNIE55_TINY) required")
class Ernie55ExpertStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.experts, cls.topk = config()["n_routed_experts"], config()["num_experts_per_tok"]
        cls.plain, cls.tokens, cls.plain_err = run(cls.tmp.name, "plain", cls.experts)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def same_as_plain(self, dump, tokens, err, what):
        self.assertEqual(len(self.tokens), DECODE_STEPS, self.plain_err[-2000:])
        self.assertEqual(tokens, self.tokens, f"{what}\n{err[-2000:]}")
        self.assertEqual(len(dump), len(self.plain), f"{what}\n{err[-2000:]}")
        self.assertTrue(dump == self.plain, f"{what}: the logits differ from the plain run's")

    def test_evicted_experts_read_again_give_the_same_bits(self):
        dump, tokens, err = run(self.tmp.name, "two", 2)
        self.same_as_plain(dump, tokens, err, "2 slots a layer")
        self.assertGreater(misses(err), misses(self.plain_err), err[-2000:])

    def test_a_cache_cut_to_its_floor_gives_the_same_bits(self):
        dump, tokens, err = run(self.tmp.name, "guard", self.experts, E55_RAM_FREE_GB="100000")
        # the prompt's forward cuts first (mes_cap_give), down to the guard's floor
        self.assertIn(f"expert cache: {self.topk} slots a layer, not {self.experts}", err)
        self.same_as_plain(dump, tokens, err, "the RAM guard at its floor")

    def test_a_mirror_reads_the_same_bits(self):
        mirror = Path(self.tmp.name) / "mirror"
        mirror.mkdir()
        shutil.copy(FIXTURE / "model.safetensors", mirror / "model.safetensors")
        dump, tokens, err = run(self.tmp.name, "mirror", 4, COLI_MODEL_MIRROR=str(mirror))
        reads = re.search(r"MIRROR: primary [\d.]+ GB \((\d+) reads\) \| mirror1 [\d.]+ GB \((\d+) reads\)", err)
        self.assertIsNotNone(reads, err[-2000:])
        self.assertGreater(int(reads.group(1)), 0, err[-2000:])
        self.assertGreater(int(reads.group(2)), 0, err[-2000:])
        self.same_as_plain(dump, tokens, err, "a mirror")


if __name__ == "__main__":
    unittest.main()
