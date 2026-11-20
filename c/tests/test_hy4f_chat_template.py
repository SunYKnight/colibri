#!/usr/bin/env python3
"""The gateway's Hy4-flash renderer and tool-call parser against the release's template.

The gateway renders prompts by hand instead of running jinja per request, and a hand copy
can drift from the original without anyone noticing: the model answers anyway. Here the
real template (tests/fixtures/hy4f_chat_template.jinja, the tokenizer.chat_template of
the published Hy4-flash GGUFs, sha256 09a8ba8f...) is rendered with jinja2 the way
transformers does and compared byte for byte with render_chat_hy4f.

How the gateway's arguments map onto the template's:
  - thinking on is the template's default (reasoning_effort undefined: high), thinking
    off is reasoning_effort no_think, and the gateway's low / max efforts are the
    template's own;
  - add_generation_prompt=False continues the trailing assistant turn, which is the
    template's raw_last_assistant;
  - an OpenAI client sends tool-call arguments as a JSON string, which the template cannot
    iterate; the gateway reads it as the object it is, and the reference side gets the object.
"""
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402

TEMPLATE = HERE / "fixtures" / "hy4f_chat_template.jinja"
TEMPLATE_SHA256 = "09a8ba8fb355300da43229ff491a47d64c98dcfd79eb5881b3c88738953c7b51"
TAG = ":6124c78e"   # the published GGUFs' special-token tag (the template's HYTK)

try:
    import jinja2
    import jinja2.sandbox
except ImportError:                                   # pragma: no cover
    jinja2 = None

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Il meteo di una citta'",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"},
        "units": {"type": "array", "items": {"type": "string"}}},
        "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}}}}}

CASES = {
    "one user turn": {"messages": [{"role": "user", "content": "ciao"}]},
    "system and user": {"messages": [
        {"role": "system", "content": "Sei conciso."},
        {"role": "user", "content": "capitale della Francia?"}]},
    "history with an answer": {"messages": [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "e 2+2?"}]},
    "history with reasoning": {"messages": [
        {"role": "system", "content": "Sei conciso."},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning_content": "uno piu' uno"},
        {"role": "user", "content": "e 2+2?"}]},
    "reasoning after the last user turn": {"messages": [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2", "reasoning": "uno piu' uno"},
        {"role": "assistant", "content": "anzi, 2.", "reasoning_content": "ricontrollo"}]},
    "a second system turn": {"messages": [
        {"role": "system", "content": "Sei conciso."},
        {"role": "user", "content": "ciao"},
        {"role": "system", "content": "Ora rispondi in inglese."},
        {"role": "user", "content": "come stai?"}]},
    "text parts": {"messages": [
        {"role": "user", "content": [{"type": "text", "text": "prima "},
                                     {"type": "text", "text": "seconda"}]}]},
    "tools declared": {"tools": [WEATHER, SEARCH], "messages": [
        {"role": "user", "content": "Che tempo fa a Roma?"}]},
    "tools and a system prompt": {"tools": [WEATHER, SEARCH], "messages": [
        {"role": "system", "content": "Usa gli strumenti."},
        {"role": "user", "content": "Che tempo fa a Roma?"}]},
    "an agent loop": {"tools": [WEATHER, SEARCH], "messages": [
        {"role": "user", "content": "Meteo a Roma e Milano per 3 giorni?"},
        {"role": "assistant", "content": "", "reasoning_content": "due citta', due chiamate",
         "tool_calls": [
             {"id": "a", "type": "function", "function": {
                 "name": "get_weather", "arguments": {"city": "Roma", "days": 3,
                                                      "units": ["C", "mm"]}}},
             {"id": "b", "type": "function", "function": {
                 "name": "get_weather", "arguments": {"city": "Milano", "days": 3}}}]},
        {"role": "tool", "tool_call_id": "a", "content": "sole, 24 gradi"},
        {"role": "tool", "tool_call_id": "b", "content": "pioggia, 17 gradi"},
        {"role": "assistant", "content": "A Roma sole, a Milano pioggia.",
         "reasoning_content": "riassumo"},
        {"role": "user", "content": "E Napoli?"}]},
    "tool results out of call order": {"tools": [WEATHER], "messages": [
        {"role": "user", "content": "Roma e Milano?"},
        {"role": "assistant", "content": "Controllo.", "tool_calls": [
            {"id": "a", "type": "function", "function": {
                "name": "get_weather", "arguments": {"city": "Roma"}}},
            {"id": "b", "type": "function", "function": {
                "name": "get_weather", "arguments": {"city": "Milano"}}}]},
        {"role": "tool", "tool_call_id": "b", "content": "pioggia"},
        {"role": "tool", "tool_call_id": "a", "content": "sole"}]},
}


def reference_render(case, add_generation_prompt=True, reasoning_effort=None,
                     raw_last_assistant=None):
    """The template, rendered the way transformers' apply_chat_template does."""
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(TEMPLATE.read_text(encoding="utf-8"))
    kwargs = {"messages": case["messages"], "add_generation_prompt": add_generation_prompt}
    if case.get("tools"):
        kwargs["tools"] = case["tools"]
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if raw_last_assistant is not None:
        kwargs["raw_last_assistant"] = raw_last_assistant
    return template.render(**kwargs)


def as_client_sends(messages):
    """The same history with tool-call arguments as JSON strings, the OpenAI shape."""
    out = copy.deepcopy(messages)
    for message in out:
        for call in message.get("tool_calls") or []:
            fn = call["function"]
            if isinstance(fn.get("arguments"), dict):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
    return out


class Hy4fArch(unittest.TestCase):

    def setUp(self):
        self.saved = openai_server.ARCH, openai_server.HY4F_TAG
        openai_server.ARCH = "hy4f"
        openai_server.HY4F_TAG = TAG

    def tearDown(self):
        openai_server.ARCH, openai_server.HY4F_TAG = self.saved


@unittest.skipUnless(jinja2, "jinja2 is not installed")
class Hy4fTemplateTest(Hy4fArch):

    def test_template_fixture_is_the_release(self):
        digest = hashlib.sha256(TEMPLATE.read_bytes()).hexdigest()
        self.assertEqual(digest, TEMPLATE_SHA256)

    def test_thinking_on_is_byte_identical(self):
        for name, case in CASES.items():
            with self.subTest(name):
                want = reference_render(case)          # reasoning_effort undefined: high
                got = openai_server.render_chat_hy4f(
                    as_client_sends(case["messages"]), enable_thinking=True,
                    tools=case.get("tools"))
                self.assertEqual(got, want)

    def test_thinking_off_is_byte_identical(self):
        for name, case in CASES.items():
            with self.subTest(name):
                want = reference_render(case, reasoning_effort="no_think")
                got = openai_server.render_chat_hy4f(
                    as_client_sends(case["messages"]), enable_thinking=False,
                    tools=case.get("tools"))
                self.assertEqual(got, want)

    def test_reasoning_efforts_are_the_templates(self):
        for effort, template_effort in (("low", "low"), ("high", "high"), ("max", "max"),
                                        ("none", "no_think")):
            for name, case in CASES.items():
                with self.subTest(effort=effort, case=name):
                    want = reference_render(case, reasoning_effort=template_effort)
                    got = openai_server.render_chat_hy4f(
                        as_client_sends(case["messages"]), enable_thinking=True,
                        reasoning_effort=effort, tools=case.get("tools"))
                    self.assertEqual(got, want)

    def test_open_turn_is_the_templates_raw_last_assistant(self):
        for messages in (
                [{"role": "user", "content": "Scrivi una poesia"},
                 {"role": "assistant", "content": "Nel mezzo del", "reasoning_content": "Dante"}],
                [{"role": "system", "content": "Sei un poeta."},
                 {"role": "user", "content": "Scrivi una poesia"},
                 {"role": "assistant", "content": "Nel mezzo del"}]):
            with self.subTest(messages=len(messages)):
                want = reference_render({"messages": messages}, add_generation_prompt=False,
                                        raw_last_assistant=True)
                got = openai_server.render_chat_hy4f(messages, add_generation_prompt=False)
                self.assertEqual(got, want)
                self.assertTrue(got.endswith("Nel mezzo del"))

    def test_the_tag_is_read_from_the_model_directory(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "tokenizer_config.json").write_text(
                json.dumps({"chat_template": TEMPLATE.read_text(encoding="utf-8")}),
                encoding="utf-8")
            self.assertEqual(openai_server.hy4f_tag(tmp), TAG)


class Hy4fRegistryTest(Hy4fArch):

    def test_tune_prompt_is_the_gateways_cue(self):
        from family_registry import family_by_id, tuning_replay_prompt
        self.assertEqual(
            tuning_replay_prompt(family_by_id("hy4f"), "hello"),
            openai_server.render_chat_hy4f([{"role": "user", "content": "hello"}]))


class Hy4fGatewayTest(Hy4fArch):

    def test_dispatch_and_continuation(self):
        prompt = openai_server.render_chat_for_arch(
            [{"role": "user", "content": "ciao"}], enable_thinking=False)
        self.assertEqual(prompt, f"<｜hy_start{TAG}｜>system<｜hy_middle{TAG}｜>"
                                 f"<｜reasoning_mode{TAG}｜>reasoning_effort:no_think<｜hy_end{TAG}｜>"
                                 f"<｜hy_start{TAG}｜>user<｜hy_middle{TAG}｜>ciao<｜hy_end{TAG}｜>"
                                 f"<｜hy_start{TAG}｜>assistant<｜hy_middle{TAG}｜>"
                                 f"<think{TAG}></think{TAG}>")
        self.assertIn("hy4f", openai_server.CONTINUATION_FAMILIES)

    def test_tool_choice_none_offers_no_tools(self):
        got = openai_server.render_chat_hy4f([{"role": "user", "content": "x"}],
                                             tools=[WEATHER], tool_choice="none")
        self.assertNotIn("<tools>", got)

    def test_bad_arguments_are_a_400(self):
        messages = [{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": "{not json"}}]}]
        with self.assertRaises(openai_server.APIError) as caught:
            openai_server.render_chat_hy4f(messages)
        self.assertEqual(caught.exception.status, 400)

    def test_calls_with_typed_arguments(self):
        reply = (f"Controllo.<tool_calls{TAG}><tool_call{TAG}>get_weather"
                 f"<arg_key{TAG}>city</arg_key{TAG}><arg_value{TAG}>Roma</arg_value{TAG}>"
                 f"<arg_key{TAG}>days</arg_key{TAG}><arg_value{TAG}>3</arg_value{TAG}>"
                 f"<arg_key{TAG}>units</arg_key{TAG}><arg_value{TAG}>[\"C\", \"mm\"]</arg_value{TAG}>"
                 f"</tool_call{TAG}><tool_call{TAG}>search<arg_key{TAG}>query</arg_key{TAG}>"
                 f"<arg_value{TAG}>42</arg_value{TAG}></tool_call{TAG}></tool_calls{TAG}>")
        text, calls = openai_server.parse_hy4f_tool_calls(reply, [WEATHER, SEARCH])
        self.assertEqual(text, "Controllo.")
        self.assertEqual([c["function"]["name"] for c in calls], ["get_weather", "search"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"city": "Roma", "days": 3, "units": ["C", "mm"]})
        # a string parameter stays a string even when it looks like a number
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"query": "42"})

    def test_round_trip_through_the_renderer(self):
        block = (f"<tool_calls{TAG}><tool_call{TAG}>get_weather<arg_key{TAG}>city</arg_key{TAG}>"
                 f"<arg_value{TAG}>Roma</arg_value{TAG}><arg_key{TAG}>days</arg_key{TAG}>"
                 f"<arg_value{TAG}>3</arg_value{TAG}></tool_call{TAG}></tool_calls{TAG}>")
        _text, calls = openai_server.parse_hy4f_tool_calls(block, [WEATHER])
        rendered = openai_server.render_chat_hy4f(
            [{"role": "user", "content": "x"},
             {"role": "assistant", "content": "", "tool_calls": calls}])
        self.assertIn(f"<think{TAG}></think{TAG}>" + block + f"<｜hy_end{TAG}｜>", rendered)

    def test_dispatch_in_parse_arch_tool_calls(self):
        _text, calls = openai_server.parse_arch_tool_calls(
            f"<tool_calls{TAG}><tool_call{TAG}>search<arg_key{TAG}>query</arg_key{TAG}>"
            f"<arg_value{TAG}>x</arg_value{TAG}></tool_call{TAG}></tool_calls{TAG}>", [SEARCH])
        self.assertEqual(calls[0]["function"]["name"], "search")


if __name__ == "__main__":
    unittest.main()
