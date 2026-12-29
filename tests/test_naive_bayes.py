"""朴素贝叶斯模块单元测试：可分离玩具数据、概率归一、平滑、持久化。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import Sentiment
from src.naive_bayes import NaiveBayesClassifier
from src.tokenizer import ChineseTokenizer


class TestNaiveBayes(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ChineseTokenizer()
        texts = [
            "剧情紧凑演员出色", "非常感人值得推荐", "节奏流畅配乐动听", "表演自然打动人心",
            "节奏拖沓台词生硬", "剧情空洞毫无逻辑", "特效粗糙看得犯困", "表演做作非常尴尬",
        ]
        labels = [Sentiment.POSITIVE] * 4 + [Sentiment.NEGATIVE] * 4
        self.feats = [self.tokenizer.tokenize(t) for t in texts]
        self.model = NaiveBayesClassifier(alpha=1.0).fit(self.feats, labels)

    def test_predict_positive(self):
        feats = self.tokenizer.tokenize("剧情紧凑非常感人")
        self.assertIs(self.model.predict(feats), Sentiment.POSITIVE)

    def test_predict_negative(self):
        feats = self.tokenizer.tokenize("台词生硬剧情空洞")
        self.assertIs(self.model.predict(feats), Sentiment.NEGATIVE)

    def test_probabilities_sum_to_one(self):
        probs = self.model.predict_proba(self.tokenizer.tokenize("一般般"))
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_unseen_words_use_smoothing(self):
        probs = self.model.predict_proba(["完全未登录词xyz"])
        self.assertTrue(all(0 < p < 1 for p in probs.values()))

    def test_fit_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit(self.feats, [Sentiment.POSITIVE])

    def test_fit_empty_raises(self):
        with self.assertRaises(ValueError):
            NaiveBayesClassifier().fit([], [])

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            NaiveBayesClassifier().predict(["好看"])

    def test_save_and_load_consistent(self):
        feats = self.tokenizer.tokenize("剧情紧凑非常感人")
        before = self.model.predict_proba(feats)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.model.save(path)
            loaded = NaiveBayesClassifier.load(path)
            after = loaded.predict_proba(feats)
        for key in before:
            self.assertAlmostEqual(before[key], after[key], places=6)

    def test_alpha_changes_smoothing_not_prediction(self):
        model = NaiveBayesClassifier(alpha=2.0).fit(self.feats, [Sentiment.POSITIVE] * 4 + [Sentiment.NEGATIVE] * 4)
        feats = self.tokenizer.tokenize("非常尴尬")
        self.assertIs(model.predict(feats), Sentiment.NEGATIVE)

    def test_top_features_filtered_by_candidates(self):
        result = self.model.top_features(5, candidates={"感人", "尴尬"})
        self.assertTrue(set(w for w, _ in result["positive"]) <= {"感人", "尴尬"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
