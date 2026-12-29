"""规则模型与评估器单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluator import Evaluator
from src.rule_analyzer import RuleBasedAnalyzer


class TestRuleAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = RuleBasedAnalyzer()

    def test_positive_score_greater_than_zero(self):
        score, words, prob = self.analyzer.analyze("剧情非常紧凑，演员表演很自然")
        self.assertGreater(score, 0)
        self.assertGreater(prob, 0.5)
        self.assertTrue(words)

    def test_negative_score_less_than_zero(self):
        score, _, prob = self.analyzer.analyze("节奏拖沓，台词非常尴尬")
        self.assertLess(score, 0)
        self.assertLess(prob, 0.5)

    def test_negation_flips_polarity(self):
        positive, _, _ = self.analyzer.analyze("剧情精彩")
        negated, _, _ = self.analyzer.analyze("剧情一点也不精彩")
        self.assertGreater(positive, 0)
        self.assertLess(negated, 0)

    def test_double_negation_keeps_positive(self):
        score, _, _ = self.analyzer.analyze("这部片子并不是不好看")
        self.assertGreater(score, 0)

    def test_contrast_takes_latter_clause(self):
        score, _, _ = self.analyzer.analyze("虽然特效还不错，但是剧情太拖沓")
        self.assertLess(score, 0)

    def test_degree_adverb_amplifies(self):
        weak, _, _ = self.analyzer.analyze("剧情感人")
        strong, _, _ = self.analyzer.analyze("剧情极其感人")
        self.assertGreater(strong, weak)

    def test_no_sentiment_word_scores_zero(self):
        score, words, prob = self.analyzer.analyze("电影时长一百二十分钟")
        self.assertEqual(score, 0)
        self.assertEqual(words, [])
        self.assertAlmostEqual(prob, 0.5, places=4)

    def test_empty_text(self):
        self.assertEqual(self.analyzer.analyze(""), (0.0, [], 0.5))


class TestEvaluator(unittest.TestCase):
    def setUp(self):
        self.evaluator = Evaluator()
        self.y_true = ["positive", "positive", "negative", "negative"]
        self.y_pred = ["positive", "negative", "negative", "negative"]

    def test_accuracy(self):
        self.assertAlmostEqual(Evaluator.accuracy(self.y_true, self.y_pred), 0.75)

    def test_confusion_matrix(self):
        matrix = self.evaluator.confusion_matrix(self.y_true, self.y_pred)
        self.assertEqual(matrix["positive"]["positive"], 1)
        self.assertEqual(matrix["positive"]["negative"], 1)
        self.assertEqual(matrix["negative"]["negative"], 2)

    def test_per_class_metrics(self):
        metrics = self.evaluator.per_class_metrics(self.y_true, self.y_pred)
        self.assertAlmostEqual(metrics["positive"]["precision"], 1.0)
        self.assertAlmostEqual(metrics["positive"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["positive"]["f1"], 2 / 3, places=4)
        self.assertEqual(metrics["negative"]["support"], 2)

    def test_macro_f1(self):
        value = self.evaluator.macro_f1(self.y_true, self.y_pred)
        self.assertAlmostEqual(value, (2 / 3 + 0.8) / 2, places=3)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            self.evaluator.confusion_matrix(["positive"], [])

    def test_report_contains_metrics(self):
        report = self.evaluator.report(self.y_true, self.y_pred)
        self.assertIn("准确率", report)
        self.assertIn("混淆矩阵", report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
