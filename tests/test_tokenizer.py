"""分词模块单元测试：验证归一化、最大匹配与 n-gram 特征。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.tokenizer import ChineseTokenizer, normalize


class TestNormalize(unittest.TestCase):
    def test_full_width_to_half_width(self):
        self.assertEqual(normalize("ＡＢＣ１２３"), "abc123")

    def test_whitespace_collapsed(self):
        self.assertEqual(normalize("  很好看   非常精彩 "), "很好看 非常精彩")

    def test_empty_input(self):
        self.assertEqual(normalize(""), "")
        self.assertEqual(normalize(None), "")


class TestMaxMatch(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ChineseTokenizer()

    def test_long_sentiment_word_matched_as_whole(self):
        tokens = self.tokenizer.max_match("实在浪费时间")
        self.assertIn("浪费时间", tokens)

    def test_unknown_char_kept_as_single(self):
        tokens = self.tokenizer.max_match("噪点")
        self.assertEqual("".join(tokens), "噪点")

    def test_token_count_not_empty(self):
        self.assertGreater(len(self.tokenizer.max_match("剧情非常紧凑")), 0)


class TestTokenize(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ChineseTokenizer()

    def test_bigram_feature_prefix(self):
        tokens = self.tokenizer.tokenize("剧情紧凑")
        self.assertTrue(any(t.startswith("B:") for t in tokens))

    def test_english_marked_with_prefix(self):
        tokens = self.tokenizer.tokenize("IMAX 效果不错")
        self.assertIn("L:imax", tokens)

    def test_empty_text_returns_empty_list(self):
        self.assertEqual(self.tokenizer.tokenize(""), [])
        self.assertEqual(self.tokenizer.tokenize("   "), [])

    def test_bigram_disabled(self):
        tokenizer = ChineseTokenizer(use_bigram=False)
        self.assertFalse(any(t.startswith("B:") for t in tokenizer.tokenize("剧情紧凑")))

    def test_sentence_split(self):
        parts = self.tokenizer.sentence_split("剧情很好，但是节奏拖沓！")
        self.assertEqual(len(parts), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
