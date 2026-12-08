"""ERNIE 5.5 through the serve protocol (moe_serve.h): every reuse of a held state answers as a cold prefill.

The engine's state is position-indexed: per HCA layer a window ring with its position map, the latents of the
closed compressor groups and the group still filling; per DSA layer the latent rows and the indexer keys. A prompt
that extends the state held reads only its tail (COLI_KV_PREFIX, on by default here: a decoded position writes
the rows the same position prefilled writes), and the checkpoints (E55_PREFIX_CACHE) restore the state at the
previous prompt's end, at a shared system prefix, or after the reply prefilled in idle time, also across a restart
(E55_STATE_FILE). Every path must give the reply of an engine that read the whole prompt cold, byte for byte. The
state file is written after every turn (a cancelled one too) and when SIGTERM (a hub's stop) ends the engine.

The tiny fixture compresses every 128 positions, so the checkpoint scenarios use prompts of a few hundred tokens:
the checkpoint lands inside a group, and the tail closes it -- the compressor's partial group has to come back
exactly, or the latent it pools differs. A CANCEL while the prompt is read stops it between two layers and the
engine starts over (PromptCancelContract).

On the device (ERNIE55_VK=1, a VK=1 build and a Vulkan device): a restart from the idle reply's state and a restore
after a decode that ran past the checkpoint, with the dense chain on, answer as the device's own cold prefill.

Runs against the tiny random-init fixture (ERNIE55_TINY), whose tokenizer.json is ERNIE's own.
"""
import json
import os
import re
import signal
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_serve_harness import PrefixReuseContract, PromptCancelContract, ServeEngine  # noqa: E402

HERE = Path(__file__).resolve().parent.parent
ENGINE = HERE / ("ernie55.exe" if sys.platform == "win32" else "ernie55")
FIXTURE = Path(os.environ.get("ERNIE55_TINY", HERE / "ernie55_tiny"))
READY = (ENGINE.exists() and (FIXTURE / "model.safetensors").exists() and (FIXTURE / "tokenizer.json").exists(),
         "built ernie55 engine and tiny fixture (ERNIE55_TINY) required")

# A chat prompt as the template renders it; the turn ends in a special token, so a longer prompt that continues
# after it tokenizes with this one's ids as its prefix.
SYSTEM = ("<|ERNIE_MASK|><|ernie:im_start|>system\n"
          + " ".join(f"Rule {i}: answer in plain words and keep every reply short." for i in range(14))
          + "<|ernie:im_end|>\n").encode()


def turn(text):
    return f"<|ernie:im_start|>user\n{text}<|ernie:im_end|>\n<|ernie:im_start|>assistant\n".encode()


def spawn(log_prefix=True, reuse=True, **env):
    base = {"SNAP": str(FIXTURE), "SERVE": "1", "CTX": "1024", "OMP_NUM_THREADS": "2", "COLI_VULKAN": "0",
            "E55_CKPT_MIN": "64", "E55_PREFIX_LOG": "1"}
    base.update(env)
    return ServeEngine(ENGINE, ["8"], base, log_prefix=log_prefix, reuse=reuse)


def finish(engine):
    log = engine.close()
    engine.p.stdout.close()
    engine.p.stderr.close()
    return log


def sigterm(engine):
    """The hub's stop: SIGTERM, and the engine's log once it is gone."""
    engine.p.send_signal(signal.SIGTERM)
    engine.p.wait(timeout=60)
    engine._pump.join(timeout=10)
    engine.p.stdin.close()
    engine.p.stdout.close()
    engine.p.stderr.close()
    return "".join(engine._err)


def idle_submit(engine, text, wait=True):
    engine.p.stdin.write(f"SUBMIT i 0 {len(text)} 1 0 1 idle=1\n".encode() + text + b"\n")
    engine.p.stdin.flush()
    line = engine.p.stdout.readline() if wait else b"DONE i "
    while line and not line.startswith((b"DONE i ", b"ERROR i ")):   # the last turn's PROF, HITS, EMAP
        line = engine.p.stdout.readline()
    return line


def cold(prompt, max_tok=8, **env):
    engine = spawn(log_prefix=False, reuse=False, E55_PREFIX_CACHE="0", **env)
    try:
        return engine.ask("cold", prompt, max_tok=max_tok)
    finally:
        finish(engine)


def restored(log):
    """The [PREFIX] restored lines: (tokens restored, prompt tokens, which checkpoint)."""
    return [(int(a), int(b), c) for a, b, c in re.findall(r"\[PREFIX\] restored (\d+) of (\d+) prompt tokens(.*)", log)]


@unittest.skipUnless(*READY)
class Ernie55PrefixServeTest(PrefixReuseContract, PromptCancelContract, unittest.TestCase):
    # a cancelled prompt's rows are in the window rings and the compressor's groups: the engine starts over
    PROMPT_CANCEL_KEEPS_PREFIX = False

    def spawn(self, log_prefix=True, reuse=True):
        return spawn(log_prefix=log_prefix, reuse=reuse, E55_PREFIX_CACHE="0")


@unittest.skipUnless(*READY)
class Ernie55CheckpointServeTest(unittest.TestCase):
    def test_live_reuse_across_a_compressor_group(self):
        """Three turns on the live state, the second and third crossing the first group's end (128)."""
        p1 = SYSTEM + turn("question one")
        p2 = p1 + "a reply as the client sends it back<|ernie:im_end|>\n".encode() + turn("question two")
        p3 = p2 + "and another<|ernie:im_end|>\n".encode() + turn("question three " * 20)
        engine = spawn(E55_PREFIX_CACHE="0")
        engine.ask("1", p1)
        engine.ask("2", p2)
        third = engine.ask("3", p3, max_tok=8)
        log = finish(engine)
        reused = [(int(a), int(b)) for a, b in re.findall(r"\[PREFIX\] reusing (\d+) of (\d+)", log)]
        self.assertEqual(len(reused), 2, log)
        self.assertTrue(any(a // 128 < b // 128 for a, b in reused), f"no reused tail closed a group: {reused}")
        self.assertEqual(third, cold(p3))

    def test_turn_end_restore_inside_a_group_matches_a_cold_prefill(self):
        """The checkpoint at the first prompt's end holds part of a compressor group; the second prompt's tail
        completes it, so the pooled latent reads the restored slots."""
        first = SYSTEM + turn("question one")
        engine = spawn(COLI_KV_PREFIX="0")
        engine.ask("1", first, max_tok=6)
        second = first + "the reply<|ernie:im_end|>\n".encode() + turn("question two " * 40)
        warm = engine.ask("2", second, max_tok=8)
        log = finish(engine)
        got = restored(log)
        self.assertEqual(len(got), 1, log)
        held, total, kind = got[0]
        self.assertIn("(turn end)", kind)
        self.assertTrue(held % 128 and total // 128 > held // 128,
                        f"the restore at {held} of {total} does not complete a partial group")
        self.assertEqual(warm, cold(second))

    def test_system_prefix_restore_matches_a_cold_prefill(self):
        prompts = [SYSTEM + turn(q) for q in ("alpha beta gamma " * 12, "delta epsilon " * 15, "zeta eta theta " * 9)]
        engine = spawn(COLI_KV_PREFIX="0", E55_CKPT_ROLL="0")
        warm = [engine.ask(str(i), p, max_tok=8) for i, p in enumerate(prompts)]
        log = finish(engine)
        self.assertIn("[PREFIX] stored", log)
        self.assertTrue(restored(log), log)
        for p, got in zip(prompts, warm):
            self.assertEqual(got, cold(p))

    def idle_submit(self, engine, text):
        line = idle_submit(engine, text)
        self.assertTrue(line.startswith(b"DONE i "), line)

    def test_idle_reply_then_next_turn_matches_a_cold_prefill(self):
        first = SYSTEM + turn("question one")
        engine = spawn(COLI_KV_PREFIX="0", E55_IDLE_REPLY="1")
        engine.ask("1", first, max_tok=6)
        idle = first + "the reply as the template renders it<|ernie:im_end|>\n".encode()
        self.idle_submit(engine, idle)
        second = idle + turn("question two " * 30)
        warm = engine.ask("2", second, max_tok=8)
        log = finish(engine)
        self.assertIn("idle reply: prefilled", log)
        self.assertEqual([k for _, _, k in restored(log)], [" (idle reply)"], log)
        self.assertEqual(warm, cold(second))

    def test_short_thinking_conversation_reuses_the_turn_end_and_the_idle_reply(self):
        """A chat far below E55_CKPT_MIN as the gateway sends it (thinking on, the default minimum): the reply
        comes back after '</ernie:think>' without its thinking, so the live state never matches. Turn 2 restores
        turn 1's prompt end; with the idle reply it restores the rendered reply and reads only the new message."""
        tpl = "<|ERNIE_MASK|><|ernie:im_start|>user\n{}<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think>"
        first = tpl.format("Wie viele Primzahlen gibt es zwischen 10 und 30? Nenne sie.").encode()
        reply = first + "</ernie:think>Es gibt 6 Primzahlen: 11, 13, 17, 19, 23, 29.<|ernie:im_end|>\n".encode()
        second = reply + tpl.format("Und zwischen 30 und 50?").encode()[len("<|ERNIE_MASK|>"):]
        for idle in (False, True):
            with self.subTest(idle_reply=idle):
                engine = spawn(COLI_KV_PREFIX="1", E55_CKPT_MIN="512", E55_IDLE_REPLY="1" if idle else "0")
                engine.ask("1", first, max_tok=6)
                if idle:
                    self.idle_submit(engine, reply)
                warm = engine.ask("2", second, max_tok=8)
                log = finish(engine)
                rolls = [int(n) for n in re.findall(r"\[PREFIX\] stored (\d+) tokens \(turn end\)", log)]
                self.assertTrue(rolls and rolls[0] < 512, log)
                # turn 2's start: restored from a checkpoint, or the live state the idle prefill left
                got = restored(log) + [(int(a), int(b), " (live)")
                                       for a, b in re.findall(r"\[PREFIX\] reusing (\d+) of (\d+)", log)]
                self.assertEqual(len(got), 1, log)
                if idle:
                    held = re.search(r"idle reply: prefilled (\d+) rows on (\d+) restored .* starts from (\d+) tokens",
                                     log)
                    self.assertIsNotNone(held, log)
                    self.assertEqual(int(held.group(2)), rolls[0], log)
                    self.assertEqual(got[0][0], int(held.group(3)), log)
                    self.assertIn(got[0][2], (" (idle reply)", " (live)"), log)
                else:
                    self.assertEqual((got[0][0], got[0][2]), (rolls[0], " (turn end)"), log)
                self.assertEqual(warm, cold(second))

    def test_state_file_resumes_after_a_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "conversation.e55state")
            first = SYSTEM + turn("question one")
            engine = spawn(COLI_KV_PREFIX="0", E55_STATE_FILE=state)
            engine.ask("1", first, max_tok=6)
            log = finish(engine)
            self.assertIn("[STATE] saved", log)
            self.assertEqual(os.stat(state).st_mode & 0o777, 0o600)
            second = first + "the reply<|ernie:im_end|>\n".encode() + turn("question two " * 40)
            engine = spawn(COLI_KV_PREFIX="0", E55_STATE_FILE=state)
            warm = engine.ask("2", second, max_tok=8)
            log = finish(engine)
            self.assertIn("[STATE] loaded", log)
            got = restored(log)
            self.assertEqual(len(got), 1, log)
            self.assertTrue(got[0][0] % 128, "the restored state ends on a group boundary: the partial group is "
                                             "not exercised")
            self.assertEqual(warm, cold(second))
            # another context is another cache geometry: the file is refused and the prompt read cold
            engine = spawn(COLI_KV_PREFIX="0", E55_STATE_FILE=state, CTX="900")
            again = engine.ask("3", second, max_tok=8)
            log = finish(engine)
            self.assertIn("another build, model or --ctx", log)
            self.assertNotIn("[PREFIX] restored", log)
            self.assertEqual(again, warm)

    def test_a_stopped_engine_keeps_the_last_prompt(self):
        """The hub stops the engine with SIGTERM; the prompt of a turn the client cancelled, or of one the stop
        ended, is what the next start resumes from."""
        first = SYSTEM + turn("question one")
        second = first + "the reply<|ernie:im_end|>\n".encode() + turn("question two " * 40)
        for cancel in (True, False):
            with self.subTest(cancelled=cancel), tempfile.TemporaryDirectory() as tmp:
                state = os.path.join(tmp, "conversation.e55state")
                engine = spawn(COLI_KV_PREFIX="0", E55_STATE_FILE=state)
                engine.p.stdin.write(f"SUBMIT 1 0 {len(first)} 400 0 1\n".encode() + first + b"\n")
                engine.p.stdin.flush()
                line = engine.p.stdout.readline()
                while line and not line.startswith(b"DATA 1 "):
                    line = engine.p.stdout.readline()
                if cancel:
                    engine.p.stdin.write(b"CANCEL 1\n")
                    engine.p.stdin.flush()
                    while line and not line.startswith((b"ERROR 1 ", b"DONE 1 ")):
                        line = engine.p.stdout.readline()
                    self.assertTrue(line.startswith(b"ERROR 1 CANCELLED"), line)
                log = sigterm(engine)
                self.assertIn("[STATE] saved", log)
                engine = spawn(COLI_KV_PREFIX="0", E55_STATE_FILE=state)
                warm = engine.ask("2", second, max_tok=8)
                log = finish(engine)
                self.assertEqual([k for _, _, k in restored(log)], [" (turn end)"], log)
                self.assertEqual(warm, cold(second))


DEVICE = {"COLI_VULKAN": "1", "COLI_VK_CHAIN": "1", "COLI_VK_TIER_SYNC": "1"}


@unittest.skipUnless(os.environ.get("ERNIE55_VK") == "1" and READY[0],
                     "ERNIE55_VK=1, a VK=1 build of ernie55, a Vulkan device and the tiny fixture required")
class Ernie55DeviceServeTest(unittest.TestCase):
    """The chain mirrors the host's state (ernie55_chain.h): a restored or loaded state goes up again where it
    differs. Prompts past the window (128), across compressor groups (128) and, on a copy with index_topk 32, past
    the indexer's top-k; the second prompt's tail closes the group the restored state left open."""
    FIRST = SYSTEM + turn("question one " * 120)
    IDLE = FIRST + "the reply as the template renders it<|ernie:im_end|>\n".encode()
    SECOND = IDLE + turn("question two " * 30)

    def snaps(self, tmp):
        snap = Path(tmp) / "k32"
        snap.mkdir()
        for f in FIXTURE.iterdir():
            if f.name != "config.json":
                (snap / f.name).symlink_to(f.resolve())
        config = json.loads((FIXTURE / "config.json").read_text())
        config["index_topk"] = 32
        (snap / "config.json").write_text(json.dumps(config))
        return FIXTURE, snap

    def on_device(self, log):
        self.assertRegex(log, r"\[VK\] ernie55 chain: [1-9][0-9]* forwards", log[-3000:])
        self.assertNotIn("the CPU runs this forward again", log, log[-3000:])

    def test_restart_from_the_idle_reply(self):
        """Stopped with SIGTERM once the idle reply is held, or while it may still be read; the next start
        continues on the device from the state file."""
        with tempfile.TemporaryDirectory() as tmp:
            for snap in self.snaps(tmp):
                env = dict(DEVICE, SNAP=str(snap), COLI_USAGE=os.path.join(tmp, "usage"))
                want = cold(self.SECOND, **env)
                for wait in (True, False):
                    with self.subTest(snap=snap.name, idle_done=wait):
                        state = os.path.join(tmp, "conversation.e55state")
                        engine = spawn(COLI_KV_PREFIX="0", E55_IDLE_REPLY="1", E55_STATE_FILE=state, **env)
                        engine.ask("1", self.FIRST, max_tok=6)
                        idle_submit(engine, self.IDLE, wait)
                        log = sigterm(engine)
                        self.on_device(log)
                        if wait:
                            self.assertRegex(log, r"\[STATE\] saved \d+ \+ \d+ \+ \d+ idle", log)
                        engine = spawn(COLI_KV_PREFIX="0", E55_IDLE_REPLY="1", E55_STATE_FILE=state, **env)
                        warm = engine.ask("2", self.SECOND, max_tok=8)
                        log = finish(engine)
                        os.remove(state)
                        got = restored(log)
                        self.assertEqual(len(got), 1, log)
                        if wait:
                            self.assertEqual(got[0][2], " (idle reply)", log)
                        self.on_device(log)
                        self.assertEqual(warm, want)

    def test_restore_after_a_decode_past_the_checkpoint(self):
        """The first turn decodes past the turn-end checkpoint, across a group's end and (chunks of 7 rows) the
        device's window rings; the idle reply restores that checkpoint, the next turn the idle reply's."""
        with tempfile.TemporaryDirectory() as tmp:
            for snap in self.snaps(tmp):
                env = dict(DEVICE, SNAP=str(snap), COLI_USAGE=os.path.join(tmp, "usage"), COLI_VK_CHAIN_ROWS="7")
                with self.subTest(snap=snap.name):
                    engine = spawn(COLI_KV_PREFIX="0", E55_IDLE_REPLY="1", **env)
                    engine.ask("1", self.FIRST, max_tok=100)
                    self.assertTrue(idle_submit(engine, self.IDLE).startswith(b"DONE i "))
                    warm = engine.ask("2", self.SECOND, max_tok=8)
                    log = finish(engine)
                    self.assertEqual([k for _, _, k in restored(log)], [" (idle reply)"], log)
                    self.on_device(log)
                    self.assertEqual(warm, cold(self.SECOND, **env))


if __name__ == "__main__":
    unittest.main()
