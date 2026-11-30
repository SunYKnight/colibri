"""DeepSeek V4.1's RAM guard (V41_RAM_FREE_GB): with less free host RAM than it keeps for other programs, the
expert cache gives slots back, down to top-k a layer, before a decode step and once a second while the server
waits. Which experts RAM holds moves reads, never a value: a guard that can never be satisfied (more free RAM
asked for than the machine has) cuts the cache to its floor and must write the logits of a run without it.

The tiny fixture (tools/make_dsv41_tiny.py): 8 routed experts a layer, 2 of them a token; --cap 8 holds them all,
the guard's floor is 2.
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import ServeEngine  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("deepseek_v41.exe" if sys.platform == "win32" else "deepseek_v41")
FIXTURE = Path(os.environ.get("DSV41_TINY", HERE / "dsv41_tiny"))
PROMPT = bytes((7 * i + 3) % 200 + 32 for i in range(120))


def run(free_gb, wait_s=0.0):
    with tempfile.TemporaryDirectory() as d:
        dump = os.path.join(d, "logits.bin")
        env = {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "256", "OMP_NUM_THREADS": "2", "V41_DSPARK": "0",
               "COLI_VULKAN": "0", "DUMP": dump}
        if free_gb is not None:
            env["V41_RAM_FREE_GB"] = free_gb
        engine = ServeEngine(ENGINE, ["8"], env, reuse=False)
        try:
            time.sleep(wait_s)
            text = engine.ask("t", PROMPT, 24)
        finally:
            err = engine.close()
            engine.p.stdout.close(); engine.p.stderr.close()
        with open(dump, "rb") as f:
            data = f.read()
    return text, data, err


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class RamGuardTest(unittest.TestCase):
    def test_a_cache_cut_to_its_floor_gives_the_same_bits(self):
        text_off, dump_off, err_off = run(None)
        text, dump, err = run("100000")
        self.assertNotIn("RAM guard", err_off)
        # the prompt forward cuts first (v41_cap_give), with the guard's floor
        self.assertIn("expert cache: 2 slots a layer, not 8", err)
        self.assertGreater(len(dump), 20 * 4 * 256, err[-2000:])
        self.assertEqual(dump, dump_off)
        self.assertEqual(text, text_off)

    def test_the_waiting_server_cuts_before_any_request(self):
        _, _, err = run("100000", wait_s=2.5)
        guard = err.find("RAM guard")
        self.assertGreaterEqual(guard, 0, err[-2000:])
        # the cut came from the wait: before the request's prompt forward said anything about the cache
        self.assertLess(guard, max(err.find("[PREFIX]"), err.find("expert I/O"), len(err)))

    def test_a_guard_the_ram_holds_cuts_nothing(self):
        _, _, err = run("0.001")
        self.assertNotIn("RAM guard", err)


if __name__ == "__main__":
    unittest.main()
