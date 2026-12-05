"""The gateway's ERNIE 5.5 renderer and tool-call parser against the release's encoding_ernie.py.

The gateway renders prompts by hand, and a hand copy can drift from the original without anyone noticing: the
model answers anyway. Here encoding_ernie.py (the checkpoint's own pure-Python renderer, "m200k v2p1 / chatv2p3",
found next to the weights: ERNIE55_TINY) renders each case and render_chat_ernie55 has to give the same text,
byte for byte: plain chat, a system message, a multi-turn history with its reasoning, thinking on and off, every
reasoning effort, tool calls and their outputs (consecutive outputs in one turn), a system message mid-way, a
reasoning written inline in a past answer. The API's efforts the template lacks map to the nearest (minimal to
low, xhigh to high). The parser reads the template's own tool-call block back into the calls it was rendered
from, and the idle reply is the start of the next request's prompt.
"""
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402

FIXTURE = Path(os.environ.get("ERNIE55_TINY", HERE.parent / "ernie55_tiny"))
try:
    sys.path.insert(0, str(FIXTURE))
    import encoding_ernie
except ImportError:
    encoding_ernie = None

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "units": {"type": "array", "items": {"type": "string"}}, "zip": {"type": "string"}},
        "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}

HISTORY = [
    {"role": "user", "content": "What is 12345 + 678?"},
    {"role": "assistant", "content": "13023", "reasoning_content": "12345 + 678 = 13023."},
    {"role": "user", "content": "And times two?"},
]
TOOL_ROUND = [
    {"role": "system", "content": "You can look things up."},
    {"role": "user", "content": "Weather in Berlin and Paris for 3 days?"},
    {"role": "assistant", "content": "", "reasoning_content": "Two cities: two calls.",
     "tool_calls": [
         {"id": "call_1", "type": "function", "function": {
             "name": "get_weather",
             "arguments": json.dumps({"city": "Berlin", "days": 3, "units": ["c"], "zip": "10115"})}},
         {"id": "call_2", "type": "function", "function": {
             "name": "get_weather", "arguments": json.dumps({"days": 3, "city": "Paris"})}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Berlin: 4 °C, rain"},
    {"role": "tool", "tool_call_id": "call_2", "content": "Paris: 9 °C, cloudy"},
    {"role": "assistant", "content": "Berlin is rainy, Paris cloudy.", "reasoning_content": "Summarize."},
    {"role": "user", "content": "Thanks. Search for umbrellas."},
]

# name: (messages, tools, gateway (enable_thinking, reasoning_effort), reference keyword arguments)
CASES = {
    "plain chat": ([{"role": "user", "content": "Hello!"}], None, (True, None), {}),
    "system and user": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
                        None, (True, None), {}),
    "history, thinking on": (HISTORY, None, (True, None), {}),
    "history, thinking off": (HISTORY, None, (False, None), {"enable_thinking": False}),
    "effort low": (HISTORY, None, (True, "low"), {"reasoning_effort": "low"}),
    "effort medium": (HISTORY, None, (True, "medium"), {"reasoning_effort": "medium"}),
    "effort high": (HISTORY, None, (True, "high"), {"reasoning_effort": "high"}),
    "effort minimal is low": (HISTORY, None, (True, "minimal"), {"reasoning_effort": "low"}),
    "effort xhigh is high": (HISTORY, None, (True, "xhigh"), {"reasoning_effort": "high"}),
    "tool call and outputs": (TOOL_ROUND, [WEATHER, SEARCH], (True, None), {}),
    "tool call and outputs, thinking off": (TOOL_ROUND, [WEATHER, SEARCH], (False, None),
                                            {"enable_thinking": False}),
    "tools offered, no call yet": ([{"role": "user", "content": "Weather in Rome?"}], [WEATHER], (True, None), {}),
    "system message mid-way": ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                {"role": "system", "content": "From now on answer in French."},
                                {"role": "user", "content": "c"}], None, (True, None), {}),
    "reasoning inline in a past answer": ([{"role": "user", "content": "x?"},
                                           {"role": "assistant", "content": "<ernie:think>hm</ernie:think>y"},
                                           {"role": "user", "content": "z?"}], None, (True, None), {}),
    "text parts": ([{"role": "user", "content": [{"type": "text", "text": "one "},
                                                 {"type": "text", "text": "two"}]}], None, (True, None), {}),
}


@unittest.skipUnless(encoding_ernie is not None, "encoding_ernie.py (ERNIE55_TINY) required")
class Ernie55TemplateTest(unittest.TestCase):
    def setUp(self):
        self.arch = openai_server.ARCH
        openai_server.ARCH = "ernie55"

    def tearDown(self):
        openai_server.ARCH = self.arch

    def test_renderer_matches_encoding_ernie(self):
        for name, (messages, tools, (thinking, effort), reference) in CASES.items():
            with self.subTest(case=name):
                want = encoding_ernie.render_chat(messages, tools, **reference).text
                got = openai_server.render_chat_for_arch(messages, thinking, effort, tools)
                self.assertEqual(got, want)

    def test_tool_choice_none_offers_no_tools(self):
        got = openai_server.render_chat_ernie55(TOOL_ROUND, True, None, [WEATHER], "none")
        self.assertEqual(got, encoding_ernie.render_chat(TOOL_ROUND, None).text)

    def test_parser_reads_the_template_block_back(self):
        calls = TOOL_ROUND[2]["tool_calls"]
        rendered = encoding_ernie.render_chat(
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": "Looking.", "tool_calls": calls}],
            [WEATHER], add_generation_prompt=False).text
        reply = rendered[rendered.rindex("<ernie:think>"):rendered.rindex("<|ernie:im_end|>")]
        content, parsed = openai_server.parse_ernie55_tool_calls(reply, [WEATHER])
        self.assertEqual(content, "Looking.")
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in parsed],
                         [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls])
        self.assertEqual(openai_server.parse_ernie55_tool_calls(reply, [SEARCH])[1], [],
                         "a call to an undeclared tool was kept")

    def test_think_markers_reach_the_splitter_as_think(self):
        out = []
        feed = openai_server.ernie55_think_filter(out.append)
        for piece in ("reason", "<ernie:", "think>", "ing</ernie:think>", "answer"):
            feed(piece)
        feed("", True)
        self.assertEqual("".join(out), "reason<think>ing</think>answer")

    def test_idle_reply_is_the_next_prompts_start(self):
        reply = {"content": "26046", "reasoning_content": "13023 * 2."}
        idle = openai_server.render_ernie55_idle_reply(HISTORY, reply, True, None)
        following = HISTORY + [{"role": "assistant", "content": "26046", "reasoning_content": "13023 * 2."},
                               {"role": "user", "content": "And plus one?"}]
        self.assertTrue(openai_server.render_chat_ernie55(following, True).startswith(idle))
        self.assertTrue(idle.endswith("<|ernie:im_end|>\n"), idle[-40:])


if __name__ == "__main__":
    unittest.main()
