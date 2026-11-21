"""The gateway's half of V41_IDLE_REPLY: the text it sends the engine after a turn starts the next request.

After a chat turn the gateway sends `SUBMIT ... idle=1` with the conversation up to the end of the reply, rendered
as the next request will render it. The engine prefills that text only to restore it when the next prompt starts
with it, so the one property that matters is checked here for every shape of reply: the next request's prompt,
built by a client that sends the reply back as it received it, starts with the idle text byte for byte, and the
idle text ends with the reply's closing token. And the next request must reach the engine while the idle frame is
still unanswered: its SUBMIT on the engine's stdin is what stops the prefill. Runs against a mock engine speaking
the SERVE protocol, which logs every frame it is sent and answers an idle frame with a terminal frame the gateway
holds no request for.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "openai_server.py"

EOS = "<｜end▁of▁sentence｜>"

MOCK_ENGINE = r'''#!/usr/bin/env python3
import json, os, select, sys
out, inp = sys.stdout.buffer, open(0, "rb", buffering=0)   # unbuffered: select() sees every byte not yet read
out.write(b"\x01\x01READY\x01\x01\n" + b"STAT 0 0 0 0 0\n"); out.flush()

DSML = ("\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"location\" string=\"true\">Rome</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>")

def reply(rid, text, chunks=4):
    data = text.encode("utf-8")
    n = max(1, len(data) // chunks)
    for i in range(0, len(data), n):
        part = data[i:i+n]
        out.write(("DATA %s %d\n" % (rid, len(part))).encode() + part + b"\n"); out.flush()
    out.write(("DONE %s STAT %d 1.0 50.0 10.0 42 0\n" % (rid, len(text.split()))).encode())
    out.flush()

def read_exact(n):
    data = b""
    while len(data) < n:
        part = inp.read(n - len(data))
        if not part: break
        data += part
    return data

while True:
    line = inp.readline()
    if not line: break
    f = line.decode().strip().split()
    if not f or f[0] != "SUBMIT": continue
    rid, plen = f[1], int(f[3])
    prompt = read_exact(plen).decode("utf-8", "replace"); read_exact(1)
    idle = "idle=1" in f[7:]
    # MOCK_IDLE_WAITS: the idle prefill "runs" until the next command is on stdin, as the engine's does
    stopped = bool(idle and os.environ.get("MOCK_IDLE_WAITS") and select.select([inp], [], [], 8)[0])
    with open(os.environ["MOCK_LOG"], "a") as log:
        log.write(json.dumps({"idle": idle, "prompt": prompt, "stopped": stopped}) + "\n")
    if stopped:
        out.write(("ERROR %s CANCELLED\n" % rid).encode()); out.flush()
    elif idle:
        out.write(("DONE %s STAT 0 0.000 0.0 0.01 7 0\n" % rid).encode()); out.flush()
    elif prompt.endswith("<think>"):
        reply(rid, "The user asks something.\nI answer.</think>A thought-out answer.")
    elif "<tool_result>" in prompt:
        reply(rid, "25 degrees and sunny in Rome.")
    elif "weather in Rome" in prompt:
        reply(rid, "Let me look." + DSML, chunks=12)
    else:
        reply(rid, "Hello from the mock V4.1 engine.\n\nSecond paragraph.")
'''

TOOLS = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"location": {"type": "string"}},
                   "required": ["location"]}}}]


class Gateway:
    """A gateway on the mock engine, with the frames the engine was sent."""

    def __init__(self, **env):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}), encoding="utf-8")
        mock = root / "mock_engine.py"
        mock.write_text(MOCK_ENGINE, encoding="utf-8")
        mock.chmod(0o755)
        self.log = root / "frames.log"
        self.log.touch()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        environment = dict(os.environ, MOCK_LOG=str(self.log))
        for name in ("COLI_API_KEY", "COLI_THINK", "V41_IDLE_REPLY"):
            environment.pop(name, None)
        environment.update(env)
        self.server = subprocess.Popen(
            [sys.executable, str(SERVER), "--model", self.tmp.name, "--engine", str(mock),
             "--arch", "deepseek_v41", "--port", str(port), "--cap", "8"],
            env=environment, stderr=subprocess.DEVNULL)
        self.base = f"http://127.0.0.1:{port}/v1"
        deadline = time.time() + 20
        up = False
        while not up and time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/models", timeout=2) as resp:
                    self.model = json.loads(resp.read())["data"][0]["id"]
                up = True
            except OSError:
                if self.server.poll() is not None:
                    raise RuntimeError("gateway exited during startup")
                time.sleep(0.1)
        if not up:
            raise RuntimeError("gateway did not come up")

    def close(self):
        self.server.terminate()
        self.server.wait(timeout=5)
        self.tmp.cleanup()

    def turn(self, messages, stream=False, **extra):
        """One chat completion; the assistant message as a client holds it afterwards."""
        body = dict({"model": self.model, "messages": messages, "temperature": 0, "max_tokens": 64,
                     "stream": stream}, **extra)
        req = urllib.request.Request(self.base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            if not stream:
                message = json.loads(resp.read())["choices"][0]["message"]
                return {k: v for k, v in message.items() if k != "refusal"}
            content, reasoning, calls = [], [], []
            for raw in resp:
                line = raw.decode().strip()
                if line.startswith("data:") and line != "data: [DONE]":
                    for choice in json.loads(line[5:]).get("choices") or []:
                        delta = choice.get("delta") or {}
                        content.append(delta.get("content") or "")
                        reasoning.append(delta.get("reasoning_content") or "")
                        calls += [{"id": c["id"], "type": "function", "function": c["function"]}
                                  for c in delta.get("tool_calls") or []]
        message = {"role": "assistant", "content": "".join(content)}
        if "".join(reasoning):
            message["reasoning_content"] = "".join(reasoning)
        if calls:
            message["tool_calls"] = calls
        return message

    def frames(self, count):
        """The frames the engine has read, once there are `count`: an idle frame is written after the response."""
        deadline = time.time() + 10
        found = []
        while len(found) < count and time.time() < deadline:
            found = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
            if len(found) < count:
                time.sleep(0.05)
        return found


@unittest.skipUnless(os.name == "posix", "the mock engine is a shebang script the gateway execs directly")
class IdleReplyGatewayTest(unittest.TestCase):
    def setUp(self):
        self.gateway = Gateway(V41_IDLE_REPLY="1")
        self.addCleanup(self.gateway.close)

    def follow_up(self, messages, reply, more, **extra):
        """A reply without reasoning sent back as received, then `more`: the idle text of the first turn."""
        self.assertEqual(len(self.gateway.frames(2)), 2, "a turn is its SUBMIT and one idle frame")
        self.gateway.turn(messages + [reply] + more, **extra)
        frames = self.gateway.frames(4)
        self.assertEqual([f["idle"] for f in frames], [False, True, False, True])
        idle, prompt = frames[1]["prompt"], frames[2]["prompt"]
        self.assertTrue(idle.endswith(EOS), idle[-80:])
        self.assertTrue(idle.startswith(frames[0]["prompt"]), "the idle text extends the prompt it answers")
        self.assertTrue(prompt.startswith(idle), f"{prompt!r}\n does not start with\n{idle!r}")
        self.assertTrue(prompt[len(idle):].startswith("<｜User｜>"))
        return idle

    def test_plain_reply(self):
        messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello?"}]
        reply = self.gateway.turn(messages)
        idle = self.follow_up(messages, reply, [{"role": "user", "content": "And then?"}])
        self.assertTrue(idle.endswith("</think>" + reply["content"] + EOS))

    def test_streamed_reply(self):
        messages = [{"role": "user", "content": "Hello?"}]
        reply = self.gateway.turn(messages, stream=True)
        idle = self.follow_up(messages, reply, [{"role": "user", "content": "And then?"}], stream=True)
        self.assertTrue(idle.endswith("</think>" + reply["content"] + EOS))

    def tool_call_and_its_result(self, stream):
        messages = [{"role": "user", "content": "weather in Rome?"}]
        reply = self.gateway.turn(messages, stream=stream, tools=TOOLS)
        self.assertEqual(len(reply["tool_calls"]), 1)
        result = {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": "25 C"}
        idle = self.follow_up(messages, reply, [result], stream=stream, tools=TOOLS)
        self.assertIn("<｜DSML｜ invoke name=\"get_weather\">", idle)

    def test_tool_call_and_its_result(self):
        self.tool_call_and_its_result(False)

    def test_streamed_tool_call_and_its_result(self):
        self.tool_call_and_its_result(True)

    def test_thinking_reply_whose_reasoning_the_client_drops(self):
        messages = [{"role": "user", "content": "Hello?"}]
        reply = self.gateway.turn(messages, enable_thinking=True)
        self.assertIn("reasoning_content", reply)
        gateway = self.gateway
        echoed = {"role": "assistant", "content": reply["content"]}
        gateway.turn(messages + [echoed, {"role": "user", "content": "And then?"}], enable_thinking=True)
        frames = gateway.frames(4)
        idle, prompt = frames[1]["prompt"], frames[2]["prompt"]
        # the past turn reads without its reasoning, which the prompt that produced it does not start
        self.assertTrue(idle.endswith("<｜Assistant｜></think>" + reply["content"] + EOS), idle[-120:])
        self.assertTrue(prompt.startswith(idle))

    def test_thinking_reply_whose_reasoning_the_client_sends_back(self):
        gateway = self.gateway
        messages = [{"role": "user", "content": "Hello?"}]
        first = gateway.turn(messages, enable_thinking=True)
        messages += [first, {"role": "user", "content": "And then?"}]
        second = gateway.turn(messages, enable_thinking=True)        # the history now shows a client that resends
        messages += [second, {"role": "user", "content": "And last?"}]
        gateway.turn(messages, enable_thinking=True)
        frames = gateway.frames(6)
        idle, prompt = frames[3]["prompt"], frames[4]["prompt"]
        self.assertTrue(idle.endswith(f"<think>{second['reasoning_content']}</think>{second['content']}{EOS}"))
        self.assertTrue(prompt.startswith(idle))

    def test_tools_keep_the_reasoning_block_of_a_client_that_drops_it(self):
        messages = [{"role": "user", "content": "Hello there?"}]
        reply = self.gateway.turn(messages, enable_thinking=True, tools=TOOLS)
        echoed = {"role": "assistant", "content": reply["content"]}
        self.gateway.turn(messages + [echoed, {"role": "user", "content": "And then?"}],
                          enable_thinking=True, tools=TOOLS)
        frames = self.gateway.frames(4)
        idle, prompt = frames[1]["prompt"], frames[2]["prompt"]
        self.assertTrue(idle.endswith("<think></think>" + reply["content"] + EOS), idle[-120:])
        self.assertTrue(prompt.startswith(idle))


@unittest.skipUnless(os.name == "posix", "the mock engine is a shebang script the gateway execs directly")
class IdleReplyStopTest(unittest.TestCase):
    def test_the_next_request_reaches_the_engine_while_it_prefills(self):
        # The engine stops an idle prefill when its stdin becomes readable, so the gateway must write the next
        # request's SUBMIT without waiting for the idle frame's answer: held back behind it, the request would
        # wait for the whole prefill it was meant to stop (the mock would sit out its 8 s here).
        gateway = Gateway(V41_IDLE_REPLY="1", MOCK_IDLE_WAITS="1")
        self.addCleanup(gateway.close)
        messages = [{"role": "user", "content": "Hello?"}]
        reply = gateway.turn(messages, stream=True)
        started = time.time()
        gateway.turn(messages + [reply, {"role": "user", "content": "And then?"}], stream=True)
        waited = time.time() - started
        frames = gateway.frames(3)
        self.assertEqual([f["idle"] for f in frames[:3]], [False, True, False])
        self.assertTrue(frames[1]["stopped"], "the request's SUBMIT did not arrive while the idle frame was open")
        self.assertLess(waited, 4.0)


@unittest.skipUnless(os.name == "posix", "the mock engine is a shebang script the gateway execs directly")
class IdleReplyOffTest(unittest.TestCase):
    def test_without_the_switch_no_idle_frame_is_sent(self):
        gateway = Gateway()
        self.addCleanup(gateway.close)
        messages = [{"role": "user", "content": "Hello?"}]
        reply = gateway.turn(messages)
        gateway.turn(messages + [reply, {"role": "user", "content": "And then?"}], stream=True)
        time.sleep(0.3)   # an idle frame would follow the response
        self.assertEqual([f["idle"] for f in gateway.frames(2)], [False, False])


if __name__ == "__main__":
    unittest.main()
