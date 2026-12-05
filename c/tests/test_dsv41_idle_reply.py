"""The reply prefilled in idle time on DeepSeek V4.1 (V41_IDLE_REPLY): the next turn answers as a cold prefill.

After a turn the gateway sends the conversation up to the end of the reply as the next request will start
(SUBMIT idle=1). The engine restores the longest checkpoint that text starts with, prefills the rest and keeps the
state beside the one at the prompt's end. Every path must give the reply of an engine that read the whole prompt
cold, byte for byte: the next turn on the idle state, a turn that stopped the idle prefill (before it started and
in the middle of its forward), a client that sends the reply back in another form, and a restart from the state
file. Without the switch the frame is refused and nothing is generated for it.

Runs against the tiny random-init fixture (tools/make_dsv41_tiny.py), whose tokenizer has one id per byte. A reply
may still hold a special token, several bytes for one id: where a prompt carries a second reply, the token counts
are read from the engine's own lines instead of the byte lengths.
"""
import os
import re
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
FIRST = SYSTEM + b" question one"
ENDING = b" <end>"                                           # what the template puts after a past reply


def spawn(**env):
    base = {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "512", "OMP_NUM_THREADS": "2",
            "V41_DSPARK": "0", "COLI_KV_PREFIX": "0", "V41_CKPT_MIN": "64", "V41_PREFIX_LOG": "1",
            "V41_IDLE_REPLY": "1"}
    base.update(env)
    return ServeEngine(ENGINE, ["8"], base, log_prefix=False)


def finish(engine):
    log = engine.close()
    engine.p.stdout.close()
    engine.p.stderr.close()
    return log


def frames(engine, wanted):
    """The next `wanted` terminal frames, each with the DATA written before it: [(frame, bytes)]."""
    out, chunks = [], []
    while len(out) < wanted:
        text = engine.p.stdout.readline().decode("latin-1").rstrip("\n")
        kind = text.split(" ", 1)[0]
        if kind == "DATA":
            chunks.append(engine.p.stdout.read(int(text.split()[2])))
            engine.p.stdout.readline()
        elif kind in ("DONE", "ERROR"):
            out.append((text, b"".join(chunks)))
            chunks = []
        elif not text:
            raise RuntimeError("engine closed mid-request")
    return out


def idle_frame(rid, text):
    return f"SUBMIT {rid} 0 {len(text)} 1 0 1 idle=1\n".encode() + text + b"\n"


def idle(engine, rid, text):
    """One idle prefill, waited for: its terminal frame."""
    engine.p.stdin.write(idle_frame(rid, text))
    engine.p.stdin.flush()
    return frames(engine, 1)[0][0]


def cold(prompt, max_tok=6, **env):
    engine = spawn(V41_PREFIX_CACHE="0", **env)
    try:
        return engine.ask("cold", prompt, max_tok=max_tok)
    finally:
        finish(engine)


@unittest.skipUnless(ENGINE.exists() and (FIXTURE / "model.safetensors").exists(),
                     "built V4.1 engine and tiny fixture required")
class Dsv41IdleReplyTest(unittest.TestCase):
    def test_next_turn_starts_after_the_reply_and_matches_a_cold_prefill(self):
        engine = spawn()
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        frame = idle(engine, "i1", held)
        second = held + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        # the third turn's idle text starts with the second's idle state: the chain goes on
        held3 = second + warm + ENDING
        idle(engine, "i2", held3)
        third = held3 + b" question three"
        warm3 = engine.ask("3", third, max_tok=6)
        log = finish(engine)
        self.assertTrue(frame.startswith("DONE i1 STAT 0 "), frame)
        self.assertIn(f"[v41] idle reply: prefilled {len(held) - len(FIRST)} rows on {len(FIRST)} restored", log)
        self.assertIn(f"[PREFIX] stored {len(held)} tokens (idle reply)", log)
        self.assertIn(f"[PREFIX] restored {len(held)} of {len(second)} prompt tokens (idle reply)", log)
        stored = re.findall(r"\[PREFIX\] stored (\d+) tokens \(idle reply\)", log)
        restored = re.findall(r"\[PREFIX\] restored (\d+) of \d+ prompt tokens \(idle reply\)", log)
        self.assertEqual(len(stored), 2, log)
        self.assertEqual(restored, stored, log)
        self.assertEqual(warm, cold(second))
        self.assertEqual(warm3, cold(third))

    def test_a_short_conversation_below_the_minimum_keeps_its_turn_end_and_idle_reply(self):
        """Prompts far below V41_CKPT_MIN (the default 512): the turn end is kept and the idle reply prefilled, so
        the next turn reads only its new message."""
        first = b"short question one"
        engine = spawn(V41_CKPT_MIN="512")
        reply = engine.ask("1", first, max_tok=6)
        held = first + reply + ENDING
        frame = idle(engine, "i1", held)
        second = held + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertTrue(frame.startswith("DONE i1 STAT 0 "), frame)
        self.assertIn(f"[PREFIX] stored {len(first)} tokens (turn end)", log)
        self.assertIn(f"[v41] idle reply: prefilled {len(held) - len(first)} rows on {len(first)} restored", log)
        self.assertIn(f"[PREFIX] restored {len(held)} of {len(second)} prompt tokens (idle reply)", log)
        self.assertEqual(warm, cold(second))

    def test_a_short_side_request_keeps_a_turn_end_past_the_minimum(self):
        engine = spawn(V41_IDLE_REPLY="0")
        reply = engine.ask("1", FIRST, max_tok=6)
        engine.ask("side", b"a title, please", max_tok=4)
        second = FIRST + reply + ENDING + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertEqual(re.findall(r"\[PREFIX\] stored (\d+) tokens \(turn end\)", log)[:2],
                         [str(len(FIRST)), str(len(second))], log)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second, V41_IDLE_REPLY="0"))

    def test_a_request_that_already_waits_stops_it_before_it_starts(self):
        engine = spawn()
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        second = held + b" question two"
        submit = f"SUBMIT 2 0 {len(second)} 6 0 1\n".encode() + second + b"\n"
        engine.p.stdin.write(idle_frame("i1", held) + submit)
        engine.p.stdin.flush()
        (stopped, _), (_, warm) = frames(engine, 2)
        log = finish(engine)
        self.assertEqual(stopped, "ERROR i1 CANCELLED")
        self.assertIn("[v41] idle reply: cancelled by the next request", log)
        self.assertNotIn("(idle reply)", log)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second))

    def test_a_request_stops_it_in_the_middle_of_its_forward(self):
        # the request's bytes are read from the third check on: the idle prefill is two layers in
        engine = spawn(COLI_PROMPT_BREAK_AFTER="2")
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        second = held + b" question two"
        submit = f"SUBMIT 2 0 {len(second)} 6 0 1\n".encode() + second + b"\n"
        engine.p.stdin.write(idle_frame("i1", held) + submit)
        engine.p.stdin.flush()
        (stopped, _), (_, warm) = frames(engine, 2)
        log = finish(engine)
        self.assertEqual(stopped, "ERROR i1 CANCELLED")
        self.assertNotIn("(idle reply)", log)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second))

    def test_a_reply_sent_back_in_another_form_starts_from_the_prompt_end(self):
        engine = spawn()
        reply = engine.ask("1", FIRST, max_tok=6)
        self.assertTrue(idle(engine, "i1", FIRST + reply + ENDING).startswith("DONE i1 "))
        second = FIRST + b" (edited)" + reply + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second))

    def test_a_text_no_checkpoint_starts_is_not_read(self):
        engine = spawn()
        engine.ask("1", FIRST, max_tok=6)
        other = bytes(reversed(SYSTEM)) + b" another conversation"
        frame = idle(engine, "i1", other)
        again = engine.ask("2", FIRST + b" more", max_tok=6)
        log = finish(engine)
        self.assertTrue(frame.startswith("DONE i1 STAT 0 "), frame)
        self.assertIn("[v41] idle reply: not prefilled, no checkpoint starts this text", log)
        self.assertEqual(again, cold(FIRST + b" more"))

    def test_without_the_switch_the_frame_is_refused(self):
        engine = spawn(V41_IDLE_REPLY="0")
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        frame = idle(engine, "i1", held)
        second = held + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertEqual(frame, "ERROR i1 IDLE_REPLY_OFF")
        self.assertNotIn("idle reply", log)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.assertEqual(warm, cold(second))

    def test_state_file_carries_the_idle_state_across_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "conversation.v41state")
            engine = spawn(V41_STATE_FILE=state)
            reply = engine.ask("1", FIRST, max_tok=6)
            held = FIRST + reply + ENDING
            idle(engine, "i1", held)
            log = finish(engine)
            self.assertIn(f"[STATE] saved {len(FIRST)} + 0 + {len(held)} idle tokens", log)
            second = held + b" question two"
            engine = spawn(V41_STATE_FILE=state)
            warm = engine.ask("2", second, max_tok=6)
            log = finish(engine)
            self.assertIn(f"[STATE] loaded {len(FIRST)} + 0 + {len(held)} idle tokens", log)
            self.assertIn(f"[PREFIX] restored {len(held)} of {len(second)} prompt tokens (idle reply)", log)
            self.assertEqual(warm, cold(second))
            # without the switch the same file gives its two older slots
            third = second + warm + b" question three"
            engine = spawn(V41_STATE_FILE=state, V41_IDLE_REPLY="0")
            warm = engine.ask("3", third, max_tok=6)
            log = finish(engine)
            loaded = re.search(r"\[STATE\] loaded (\d+) \+ 0 tokens", log)
            self.assertIsNotNone(loaded, log)
            self.assertRegex(log, rf"\[PREFIX\] restored {loaded.group(1)} of \d+ prompt tokens \(turn end\)")
            self.assertEqual(warm, cold(third))


# The dense chain on a Vulkan device, at its default chunk size: a reply is then one chunk, as on the real model.
CHAIN = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_TIER_SYNC": "1"}


@unittest.skipUnless(os.environ.get("DSV41_CHAIN") == "1" and ENGINE.exists()
                     and (FIXTURE / "model.safetensors").exists(),
                     "DSV41_CHAIN=1, a VK=1 build and a Vulkan device required")
class Dsv41IdleReplyChainTest(unittest.TestCase):
    def one_chunk(self, log, rows):
        """The chain ran the prompt, in one chunk: without that the scenario is the CPU's, or between chunks."""
        self.assertRegex(log, rf"chain: a prompt of {rows} rows at positions \d+\.\.\d+ in chunks of up to {rows}\b")

    def test_a_request_stops_a_one_chunk_idle_prefill_between_two_layers(self):
        # The request's bytes are read from the third check on. A chain that looks between chunks only has two
        # checks for a reply of one chunk (before the restore, before the chunk) and reads the reply to its end
        # while the request waits: 11 s for 151 rows on V4.1 Flash.
        engine = spawn(COLI_PROMPT_BREAK_AFTER="2", **CHAIN)
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        second = held + b" question two"
        submit = f"SUBMIT 2 0 {len(second)} 6 0 1\n".encode() + second + b"\n"
        engine.p.stdin.write(idle_frame("i1", held) + submit)
        engine.p.stdin.flush()
        (stopped, _), (_, warm) = frames(engine, 2)
        log = finish(engine)
        self.one_chunk(log, len(FIRST))
        self.assertEqual(stopped, "ERROR i1 CANCELLED", log)
        self.assertIn("[v41] idle reply: cancelled by the next request", log)
        self.assertNotIn("(idle reply)", log)
        self.assertIn(f"[PREFIX] restored {len(FIRST)} of {len(second)} prompt tokens (turn end)", log)
        self.one_chunk(log, len(second) - len(FIRST))   # the chain goes on after the stop
        self.assertEqual(warm, cold(second, **CHAIN))

    def test_the_idle_state_of_a_one_chunk_reply_matches_a_cold_prefill(self):
        engine = spawn(**CHAIN)
        reply = engine.ask("1", FIRST, max_tok=6)
        held = FIRST + reply + ENDING
        frame = idle(engine, "i1", held)
        second = held + b" question two"
        warm = engine.ask("2", second, max_tok=6)
        log = finish(engine)
        self.assertTrue(frame.startswith("DONE i1 STAT 0 "), frame)
        self.one_chunk(log, len(held) - len(FIRST))
        self.assertIn(f"[PREFIX] restored {len(held)} of {len(second)} prompt tokens (idle reply)", log)
        self.assertEqual(warm, cold(second, **CHAIN))


if __name__ == "__main__":
    unittest.main()
