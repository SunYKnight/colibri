"""Served outputs of deepseek_v41 on the tiny fixture, recorded so a refactor of its serve path can be held to them.

    record: python3 tests/dsv41_serve_baseline.py record <engine> <out dir>
    compare: python3 tests/dsv41_serve_baseline.py compare <engine> <baseline dir> <out dir>

Every session writes the frames each request produced (DATA and ECHO payloads as hex, DONE and PROF without their
clocks, EMAP and HITS) and the engine's DUMP file, every logits row its forwards computed. The sessions cover a
multi-turn conversation with prefix reuse (the live state, the turn-end checkpoint, the system-prefix checkpoint
from a gateway hint and from a repeated cold prompt), an idle reply, logprobs with their prefill echo, a pinned
score-only request, sampling with a seed, a CANCEL and a STOP that arrive with their SUBMIT, a restart that reads
the saved state file, two conversations at once (KV_SLOTS=2), and DSpark on and off. compare exits 1 on the first
session whose frames or DUMP bytes differ, naming it.

The fixture is tools/make_dsv41_tiny.py's (DSV41_TINY, default /tmp/dsv41_tiny): one token id per byte, so every
prompt is plain bytes and every reply can be sent back as it came.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

FIXTURE = Path(os.environ.get("DSV41_TINY", "/tmp/dsv41_tiny"))
READY = b"\x01\x01READY\x01\x01"
SYSTEM = bytes((i * 7 + 3) % 80 + 40 for i in range(100))   # 100 ASCII ids, above V41_CKPT_MIN=64


class Engine:
    def __init__(self, binary, env, dump):
        full = dict(os.environ, SNAP=str(FIXTURE), SERVE="1", CTX="512", OMP_NUM_THREADS="2", COLI_VULKAN="0",
                    SEED="7", V41_CKPT_MIN="64", DUMP=str(dump),
                    V41_DSPARK_GATE="0")   # the gate times its forwards: on, the drafts vary run to run
        full.update(env)
        self.log = Path(dump).with_suffix(".err")   # stderr, for reading a difference: its clocks vary
        self.p = subprocess.Popen([str(binary), "8"], env=full, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, bufsize=0)
        self.err = []
        threading.Thread(target=lambda: self.err.extend(iter(self.p.stderr.readline, b"")), daemon=True).start()
        self.frames = []
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited before READY:\n" + b"".join(self.err).decode("latin-1")[-3000:])
            if READY in line:
                break
        self.read_until(lambda f: f[0] == "EMAP", 1)

    def line(self):
        raw = self.p.stdout.readline()
        if not raw:
            raise RuntimeError("engine closed:\n" + b"".join(self.err).decode("latin-1")[-3000:])
        text = raw.decode("latin-1").rstrip("\n")
        fields = text.split(" ")
        if fields[0] in ("DATA", "ECHO"):
            payload = self.p.stdout.read(int(fields[2]))
            self.p.stdout.readline()
            return fields + [payload.hex()]
        if fields[0] == "DONE":   # DONE id STAT n tok/s hit% rss prompt limited: the clocks and the RSS out
            return fields[:4] + [fields[5]] + fields[7:]
        if fields[0] == "PROF":   # PROF wall prompt emitted disk 0 expert attn engram forwards
            return [fields[0], fields[2], fields[3], fields[9]]
        if fields[0] == "STAT":
            return fields[:1]
        return fields

    def read_until(self, done, count):
        seen = 0
        while seen < count:
            f = self.line()
            self.frames.append(f)
            seen += done(f)

    def send(self, data, terminals=1, after=("EMAP",)):
        """Writes the frames and reads until `terminals` requests ended (DONE or ERROR), and after each DONE its
        HITS and EMAP when a lone engine writes them."""
        self.p.stdin.write(data)
        self.p.stdin.flush()
        out = []
        while len(out) < terminals:
            f = self.line()
            self.frames.append(f)
            if f[0] in ("DONE", "ERROR"):
                out.append(f)
                if f[0] == "DONE" and after:
                    self.read_until(lambda g: g[0] == after[-1], 1)
        return out

    def reply(self, rid):
        return bytes.fromhex("".join(f[-1] for f in self.frames if f[0] == "DATA" and f[1] == rid))

    def close(self):
        self.p.stdin.close()
        rest = self.p.stdout.read()
        self.p.wait(timeout=300)
        self.p.stdout.close()
        self.log.write_bytes(b"".join(self.err))
        return rest


def submit(rid, prompt, max_tok, temp=0.0, top_p=1.0, slot=0, tail=""):
    return f"SUBMIT {rid} {slot} {len(prompt)} {max_tok} {temp} {top_p}{tail}\n".encode() + prompt + b"\n"


def session_conversation(binary, out, state):
    """One conversation over every reuse path, then a restart from its state file."""
    env = {"V41_STATE_FILE": str(state), "V41_IDLE_REPLY": "1", "V41_PREFIX_LOG": "1"}
    e = Engine(binary, env, out / "conversation.dump")
    t1 = SYSTEM + b" question one"
    e.send(submit("t1", t1, 8))
    idle = t1 + e.reply("t1") + b" <end>"
    e.send(submit("i1", idle, 1, tail=" idle=1"), after=())
    t2 = idle + b" question two"
    e.send(submit("t2", t2, 8))
    t3 = t2 + b"a reply sent back otherwise <end> question three"
    e.send(submit("t3", t3, 6, tail=" logprobs=3"))
    e.send(submit("c1", t3 + b" cancelled", 8) + b"CANCEL c1\n", after=())
    e.send(submit("s1", t3 + b" stopped", 8) + b"STOP s1\n", after=())
    t4 = SYSTEM + b" a new conversation, sampled"
    e.send(submit("t4", t4, 8, temp=0.8, top_p=0.9))
    t5 = SYSTEM + b" another one with the gateway's hint"
    e.send(submit("t5", t5, 8, tail=f" 0 {len(SYSTEM)}"))
    t6 = t5 + e.reply("t5") + b" and on"
    e.send(submit("t6", t6, 0, tail=" logprobs=2 pin=1"))
    e.send(submit("t7", t6 + b" pinned", 4))
    rest = e.close()
    frames = e.frames
    e2 = Engine(binary, env, out / "restart.dump")
    e2.send(submit("r1", t6 + b" pinned" + e.reply("t7") + b" after the restart", 8))
    e2.send(submit("r2", idle + b" question two again", 8))
    rest2 = e2.close()
    return {"conversation": frames, "conversation_tail": rest.hex(), "restart": e2.frames, "restart_tail": rest2.hex()}


def session_live(binary, out, dspark):
    """The live state's reuse (COLI_KV_PREFIX), DSpark on or off."""
    env = {"V41_PREFIX_CACHE": "0", "COLI_PREFIX_LOG": "1", "COLI_KV_PREFIX": "1"}
    if not dspark:
        env["V41_DSPARK"] = "0"
    name = "live_dspark" if dspark else "live"
    e = Engine(binary, env, out / f"{name}.dump")
    p1 = SYSTEM[:40] + b" first"
    e.send(submit("a", p1, 1))
    p2 = p1 + e.reply("a") + b" second turn"
    e.send(submit("b", p2, 12))
    p3 = p2 + e.reply("b") + b" third"
    e.send(submit("c", p3, 12, temp=0.7, top_p=0.95))
    e.send(submit("d", b"unrelated", 5))
    rest = e.close()
    return {name: e.frames, name + "_tail": rest.hex()}


def session_mux(binary, out):
    """Two conversations decoded at once (KV_SLOTS=2): their frames compared per request."""
    e = Engine(binary, {"KV_SLOTS": "2"}, out / "mux.dump")
    p0, p1 = SYSTEM[:30] + b" slot zero", SYSTEM[:50] + b" slot one"
    # m1 once m0 decodes: the loop polls the pipe between steps, not what stdio has buffered
    e.p.stdin.write(submit("m0", p0, 10, slot=0))
    e.p.stdin.flush()
    e.read_until(lambda f: f[0] == "ACCEPT", 1)
    e.send(submit("m1", p1, 10, slot=1, temp=0.5, top_p=0.9), terminals=2, after=())
    e.send(submit("m2", p0 + e.reply("m0") + b" more", 6, slot=0), after=())
    e.send(submit("m3", b"x" * 20, 6, slot=1) + b"CANCEL m3\n", after=())
    rest = e.close()
    per = {}
    for f in e.frames:
        if len(f) > 1 and f[0] in ("ACCEPT", "DATA", "DONE", "ERROR"):
            per.setdefault(f[1], []).append(f)
    return {"mux": per, "mux_tail_kinds": sorted({ln.split(b" ")[0].decode() for ln in rest.splitlines() if ln})}


def run(binary, out):
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        result.update(session_conversation(binary, out, Path(tmp) / "state.bin"))
    result.update(session_live(binary, out, dspark=False))
    result.update(session_live(binary, out, dspark=True))
    result.update(session_mux(binary, out))
    (out / "frames.json").write_text(json.dumps(result, indent=1))
    return result


def main():
    mode, binary = sys.argv[1], Path(sys.argv[2]).resolve()
    if mode == "record":
        run(binary, Path(sys.argv[3]))
        print(f"recorded in {sys.argv[3]}")
        return 0
    base, out = Path(sys.argv[3]), Path(sys.argv[4])
    now = run(binary, out)
    then = json.loads((base / "frames.json").read_text())
    bad = [k for k in sorted(set(then) | set(now)) if then.get(k) != json.loads(json.dumps(now.get(k)))]
    for dump in sorted(base.glob("*.dump")):
        same = (out / dump.name).exists() and (out / dump.name).read_bytes() == dump.read_bytes()
        print(f"{dump.name}: {'identical' if same else 'DIFFERENT'} ({dump.stat().st_size} bytes)")
        if not same:
            bad.append(dump.name)
    for k in sorted(set(then) | set(now)):
        print(f"{k}: {'DIFFERENT' if k in bad else 'identical'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
