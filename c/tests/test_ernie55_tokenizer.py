"""ERNIE 5.5's tokenizer.json through tok.h, against the HF `tokenizers` library.

ERNIE's pre-tokenizer is DeepSeek V3's chain (a CJK-run Split, then DeepSeek's own regex, then ByteLevel without a
regex) with other digit rules in front: Digits sets numbers apart, and three Splits cut every run of decimal digits
into groups of three counted from its END ("12345" is 12|345, where DeepSeek's \\p{N}{1,3} gives 123|45), in
chunks of 510 that keep the grouping. tok.h reads it as the DeepSeek family with digits_right. Held here: every
digit-run length up to 40 and around the 510 chunk, numbers that are not decimal digits (superscripts, fractions,
Roman numerals, circled digits) beside decimal ones, digits of other scripts, CJK and kana, Korean, emoji with
joiners and skin tones, code, whitespace runs, the chat template's special tokens -- the ids of HF's encode with
add_special_tokens=False (the template writes <|ERNIE_MASK|> itself) -- and that decoding gives the text back.

Needs ERNIE's tokenizer.json (the tiny fixture's, ERNIE55_TINY), a C compiler and `tokenizers`.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
FIXTURE = Path(os.environ.get("ERNIE55_TINY", HERE / "ernie55_tiny"))
TOKENIZER = FIXTURE / "tokenizer.json"
CC = os.environ.get("CC", "cc")

try:
    from tokenizers import Tokenizer
except ImportError:   # the test says so below
    Tokenizer = None


def cases():
    digits = "1234567890" * 160
    out = [digits[:n] for n in range(1, 41)]
    out += [digits[:n] for n in (509, 510, 511, 512, 1019, 1020, 1021, 1022, 1530, 1531)]
    out += [f"x{digits[:n]}y" for n in range(1, 14)]
    out += [
        "12345", "The year 2026 had 365 days and 8760 hours.", "-42 + 3.14159 = -38.85841", "1,234,567.89",
        "phone +49 (0)30 1234567, ext. 89", "v1.2.3-rc4", "0x1F600 and 0b101010", "1e-9, 6.022e23",
        "abc123def4567ghi89", "a1b22c333d4444e55555", "2026年12月5日，星期六", "第123456章",
        "x²+y³=z½", "Ⅻ century, ⅷ", "①②③ and ⑩", "١٢٣٤٥ Arabic-Indic", "१२३४५६७ Devanagari", "１２３４５ fullwidth",
        "12²345", "²³⁴", "3½ cups, 10¼ inches", "𝟏𝟐𝟑𝟒 mathematical digits",
        "你好，世界！这是一个测试。", "日本語のテキスト、カタカナとひらがな。", "混合English和中文123文本",
        "안녕하세요, 세계! 1234", "Привет, мир! 12345", "مرحبا بالعالم ١٢٣", "שלום עולם", "नमस्ते दुनिया",
        "emoji 👍🏽🎉 and family 👨‍👩‍👧‍👦, flags 🇩🇪🇯🇵", "🙂🙂🙂", "e\u0301 combining", "ﬁ ligature",
        "def f(x):\n    return x ** 2 + 10\n\n\nprint(f(12345))\n",
        "for (int i = 0; i < 1000; i++) { sum += a[i] * 3; }",
        '{"id": 12345, "values": [1.5, 22, 333], "name": "x_y-z"}',
        "SELECT * FROM t WHERE id IN (1, 22, 333) AND x >= 4444;",
        "<div class=\"a1\">Text&nbsp;123</div>", "https://example.com/path?q=12345&page=2#frag",
        "don't, I'm, we'll, 1956'da, it's", "   leading spaces", "trailing spaces   ", "tabs\tand\t\ttabs",
        "lines\r\nwith\r\n\r\nCRLF", "\n\n\nnewlines first", "mixed  \n  whitespace \t\n",
        "!!!???...", "$100.00 or €99,99 or ¥1000", "@user #hashtag 100%",
        "<|ERNIE_MASK|><|ernie:im_start|>system\nBe brief.<|ernie:im_end|>\n<|ernie:im_start|>user\n"
        "What is 12345 + 678?<|ernie:im_end|>\n<|ernie:im_start|>assistant\n<ernie:think>\n"
        "12345 + 678 = 13023</ernie:think>\n\n13023<|ernie:im_end|>",
        "<ernie:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Berlin</parameter>\n"
        "</invoke>\n</ernie:tool_call>",
    ]
    return out


@unittest.skipUnless(TOKENIZER.exists(), "ERNIE's tokenizer.json (ERNIE55_TINY) required")
@unittest.skipUnless(Tokenizer is not None, "the `tokenizers` library is required")
@unittest.skipUnless(shutil.which(CC), "a C compiler is required")
class Ernie55TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tool = Path(cls.tmp.name) / "tok_ids"
        subprocess.run([CC, "-O2", "-I", str(HERE), str(HERE / "tests" / "tok_ids.c"), "-o", str(tool), "-lm"],
                       check=True)
        cls.texts = cases()
        lines = "".join(t.encode().hex() + "\n" for t in cls.texts)
        out = subprocess.run([str(tool), str(TOKENIZER)], input=lines, capture_output=True, text=True,
                             check=True).stdout.splitlines()
        cls.family = out[0]
        cls.ours = [[int(x) for x in ids.split()] for ids in out[1::2]]
        cls.decoded = [bytes.fromhex(d[len("DECODE "):]) for d in out[2::2]]
        hf = Tokenizer.from_file(str(TOKENIZER))
        cls.theirs = [hf.encode(t, add_special_tokens=False).ids for t in cls.texts]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_family_detected(self):
        self.assertIn("deepseek=1 digits_right=1", self.family)

    def test_ids_match_hf(self):
        self.assertEqual(len(self.ours), len(self.texts))
        bad = [(t[:60], o, h) for t, o, h in zip(self.texts, self.ours, self.theirs) if o != h]
        self.assertEqual(bad, [], f"{len(bad)} of {len(self.texts)} texts tokenize otherwise than HF")

    def test_digits_group_from_the_end(self):
        hf = Tokenizer.from_file(str(TOKENIZER))
        pieces = [hf.decode([i]) for i in hf.encode("12345", add_special_tokens=False).ids]
        self.assertEqual(pieces, ["12", "345"])

    def test_decode_round_trips(self):
        bad = [t[:60] for t, d in zip(self.texts, self.decoded) if d != t.encode()]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
