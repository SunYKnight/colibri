"""Prefix checkpoints on DeepSeek V4.1 (V41_PREFIX_CACHE): a restored prefix answers as a cold prefill.

A checkpoint copies the state at a prompt boundary -- the window rings and their position maps, the
compressed rows and index keys, the compressor's partial group and which layer last published its index
keys -- and a later prompt that starts with the same ids prefills only its tail from there. That tail is a
resumed PREFILL, which is exact on this engine, so every reply here must equal the reply of an engine that
read the whole prompt cold, byte for byte. Three ways to the same restore: the end of the previous prompt
(turn end), the common prefix of two cold prompts, and the gateway's byte-offset hint on the first one.
With V41_STATE_FILE the checkpoints outlive the process, and a restarted engine restores them the same way.

Runs against the tiny random-init fixture (tools/make_dsv41_tiny.py), whose tokenizer has one id per byte.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import ServeEngine  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("deepseek_v41.exe" if sys.platform == "win32" else "deepseek_v41")
FIXTURE = Path(os.environ.get("DSV41_TINY", HERE / "dsv41_tiny"))

SYSTEM = bytes((i * 7 + 3) % 80 + 40 for i in range(100))   # 100 ASCII ids, above V41_CKPT_MIN=64


def spawn(**env):
    # DSpark as serve has it (on, the fixture carries a head); V41_DSPARK=0 runs the plain decode
    base = {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "512", "OMP_NUM_THREADS": "2",
            "V41_DSPARK": os.environ.get("V41_DSPARK", "1"), "V41_CKPT_MIN": "64"}
    base.update(env)
    # COLI_KV_PREFIX=0 (reuse=False): only a checkpoint can skip a prefix here
    return ServeEngine(ENGINE, ["8"], base, reuse=False)


def finish(engine):
    """ServeEngine.close, and the pipes with it."""
    log = engine.close()
    engine.p.stdout.close()
    engine.p.stderr.close()
    return log


def frames(engine, header, prompt, then=b""):
    """Writes one SUBMIT (and `then`) and returns its frames, each [kind, fields..., payload or None]."""
    engine.p.stdin.write(header + prompt + b"\n" + then)
    engine.p.stdin.flush()
    out = []
    while True:
        line = engine.p.stdout.readline()
        if not line:
            raise RuntimeError("engine closed mid-request:\n" + "".join(engine._err)[-2000:])
        fields = line.decode("latin-1").split()
        payload = None
        if fields[0] in ("DATA", "ECHO"):
            payload = engine.p.stdout.read(int(fields[2]))
            engine.p.stdout.readline()
        out.append(fields + [payload])
        if fields[0] in ("DONE", "ERROR"):
            return out


def ask_hinted(engine, rid, prompt, prefix_bytes, max_tok):
    """ServeEngine.ask with the gateway's prefix hint: no extension payload (0), then the boundary in bytes."""
    got = frames(engine, f"SUBMIT {rid} 0 {len(prompt)} {max_tok} 0 1 0 {prefix_bytes}\n".encode(), prompt)
    if got[-1][0] != "DONE":
        raise RuntimeError(f"engine error: {got[-1]}")
    return b"".join(f[-1] for f in got if f[0] == "DATA")


def cold(prompt, max_tok=6):
    engine = spawn(V41_PREFIX_CACHE="0")
    try:
        return engine.ask("cold", prompt, max_tok=max_tok)
    finally:
        finish(engine)


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class Dsv41CheckpointServeTest(unittest.TestCase):
    def test_turn_end_restore_matches_a_cold_prefill(self):
        first = SYSTEM + b" question one"
        engine = spawn()
        reply = engine.ask("1", first, max_tok=6)
        second = first + reply + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertIn(f"[PREFIX] restored {len(first)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second))

    def test_common_prefix_of_two_cold_prompts_is_restored(self):
        prompts = [SYSTEM + tail for tail in (b" alpha beta gamma", b" delta epsilon", b" zeta eta theta")]
        engine = spawn(V41_CKPT_ROLL="0")
        warm = [engine.ask(str(i), p, max_tok=6) for i, p in enumerate(prompts)]
        log = finish(engine)
        self.assertIn(f"[PREFIX] stored {len(SYSTEM) + 1} tokens", log)   # the shared " " is in the prefix
        self.assertIn(f"[PREFIX] restored {len(SYSTEM) + 1} of {len(prompts[2])} prompt tokens", log)
        for p, got in zip(prompts, warm):
            self.assertEqual(got, cold(p))

    def test_gateway_hint_captures_on_the_first_prompt(self):
        prompts = [SYSTEM + b"|first tail here", SYSTEM + b"|second, longer tail"]
        engine = spawn(V41_CKPT_ROLL="0")
        warm = [ask_hinted(engine, str(i), p, len(SYSTEM), 6) for i, p in enumerate(prompts)]
        log = finish(engine)
        self.assertIn(f"[PREFIX] stored {len(SYSTEM)} tokens", log)
        self.assertIn(f"[PREFIX] restored {len(SYSTEM)} of {len(prompts[1])} prompt tokens", log)
        for p, got in zip(prompts, warm):
            self.assertEqual(got, cold(p))

    def test_off_switch_never_restores(self):
        first = SYSTEM + b" question one"
        engine = spawn(V41_PREFIX_CACHE="0")
        reply = engine.ask("1", first, max_tok=6)
        engine.ask("2", first + reply + b" more", max_tok=6)
        log = finish(engine)
        self.assertNotIn("[PREFIX] restored", log)
        self.assertNotIn("[PREFIX] stored", log)

    def test_prompt_logprobs_keep_every_position(self):
        """A scoring client reads a logprob for every prompt position, so a read-out
        never resumes from a checkpoint."""
        first = SYSTEM + b" question one"
        engine = spawn()
        engine.ask("1", first, max_tok=1)
        prompt = first + b" scored"
        got = frames(engine, f"SUBMIT 2 0 {len(prompt)} 0 0 1 logprobs=1\n".encode(), prompt)
        log = finish(engine)
        self.assertNotIn("[PREFIX] restored", log)
        self.assertEqual(sum(f[0] == "ECHO" for f in got), len(prompt) - 1)

    def test_cancel_stops_the_prefill(self):
        """A CANCEL already waiting when the prefill starts is read before its first
        layer: no token is generated, and the next turn answers as a cold engine."""
        first = SYSTEM + b" question one"
        engine = spawn()
        prompt = first + b" never answered"
        got = frames(engine, f"SUBMIT 1 0 {len(prompt)} 6 0 1\n".encode(), prompt, then=b"CANCEL 1\n")
        after = engine.ask("2", first, max_tok=6)
        log = finish(engine)
        self.assertEqual(got[-1][:3], ["ERROR", "1", "CANCELLED"])
        self.assertFalse(any(f[0] == "DATA" for f in got), "the prefill ran to a token before the CANCEL")
        self.assertNotIn("[PREFIX] restored", log)
        self.assertEqual(after, cold(first))

    def test_state_file_carries_the_checkpoints_across_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "conversation.v41state")
            first = SYSTEM + b" question one"
            engine = spawn(V41_STATE_FILE=state)
            reply = engine.ask("1", first, max_tok=6)
            log = finish(engine)
            self.assertIn("[STATE] saved", log)
            if os.name == "posix":
                self.assertEqual(os.stat(state).st_mode & 0o777, 0o600)
            second = first + reply + b" question two"
            engine = spawn(V41_STATE_FILE=state)
            warm = engine.ask("2", second, max_tok=6)
            log = finish(engine)
            self.assertIn(f"[STATE] loaded {len(first)} + 0 tokens", log)
            self.assertIn(f"[PREFIX] restored {len(first)} of {len(second)} prompt tokens (turn end)", log)
            self.assertEqual(warm, cold(second))
            # another context size is another cache geometry: the file is refused, the prompt prefilled cold
            engine = spawn(V41_STATE_FILE=state, CTX="200")
            engine.ask("3", second, max_tok=6)
            log = finish(engine)
            self.assertIn("another build, model, --ctx or index owner", log)
            self.assertNotIn("[PREFIX] restored", log)


if __name__ == "__main__":
    unittest.main()
