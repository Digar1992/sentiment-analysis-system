"""端到端集成测试：从数据读取到结果导出的完整链路。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src import DataReader, Evaluator, ResultExporter, Review, Sentiment, SentimentAnalyzer


def _toy_reviews() -> list[Review]:
    """构造 60 条小规模样例，正负各 30 条，覆盖否定与转折结构。"""
    positive = [
        "剧情非常紧凑，演员表演很自然。", "配乐动听，画面质感拉满。", "结局让人回味，值得再看一遍。",
        "虽然前半段有点平淡，但是后半段非常出彩。", "台词写得很扎实，笑点自然。",
        "这部片子并不是不好看，整体很治愈。",
    ]
    negative = [
        "节奏太拖沓，看得人犯困。", "台词生硬，尬到脚趾抠地。", "剧情毫无逻辑，浪费两个小时。",
        "虽然特效很惊艳，但是故事空洞无物。", "配乐嘈杂，剪辑乱得离谱。",
        "演技一点也不自然，谈不上推荐。",
    ]
    reviews: list[Review] = []
    for i in range(30):
        reviews.append(Review(review_id=f"T-P{i:03d}", text=positive[i % len(positive)],
                              label=Sentiment.POSITIVE, source="toy"))
        reviews.append(Review(review_id=f"T-N{i:03d}", text=negative[i % len(negative)],
                              label=Sentiment.NEGATIVE, source="toy"))
    return reviews


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.reviews = _toy_reviews()
        cls.train = cls.reviews[:40]
        cls.test = cls.reviews[40:]
        cls.analyzer = SentimentAnalyzer().train(cls.train)
        cls.results = cls.analyzer.analyze_batch(cls.test)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_results_count_matches_input(self):
        self.assertEqual(len(self.results), len(self.test))

    def test_accuracy_above_baseline(self):
        evaluator = Evaluator()
        y_true, y_pred = evaluator.from_results(self.results)
        self.assertGreater(evaluator.accuracy(y_true, y_pred), 0.8)

    def test_confidence_in_range(self):
        for r in self.results:
            self.assertGreaterEqual(r.confidence, 0.5)
            self.assertLessEqual(r.confidence, 1.0)

    def test_predict_text_without_label(self):
        result = self.analyzer.predict_text("剧情紧凑，非常好看")
        self.assertIs(result.predicted, Sentiment.POSITIVE)
        self.assertIsNone(result.review.label)

    def test_model_save_and_load(self):
        path = self.dir / "model" / "nb_model.json"
        self.analyzer.save(path)
        loaded = SentimentAnalyzer.load(path)
        r1 = self.analyzer.predict_text("节奏拖沓，非常尴尬")
        r2 = loaded.predict_text("节奏拖沓，非常尴尬")
        self.assertEqual(r1.predicted, r2.predicted)
        self.assertAlmostEqual(r1.fused_prob, r2.fused_prob, places=4)

    def test_export_files_created(self):
        exporter = ResultExporter(self.dir / "out")
        summary = {"metrics": {"accuracy": 0.9, "macro_f1": 0.9, "per_class": {}}}
        paths = exporter.export_all(self.results, summary)
        for path in paths.values():
            self.assertTrue(path.exists(), msg=f"文件未生成：{path}")
        content = paths["predictions"].read_text(encoding="utf-8-sig")
        self.assertIn("review_id", content.splitlines()[0])

    def test_tune_weights_returns_valid_range(self):
        w_nb, w_rule, acc = SentimentAnalyzer().train(self.train).tune_weights(self.reviews)
        self.assertGreater(w_nb, 0)
        self.assertGreaterEqual(w_rule, 0)
        self.assertGreaterEqual(acc, 0.5)

    def test_read_real_dataset_head(self):
        self.assertTrue(config.DATA_FILE.exists(), "数据集缺失，请先运行 tools/generate_dataset.py")
        reviews = DataReader().read(config.DATA_FILE)
        self.assertGreater(len(reviews), 1000)
        self.assertIn(reviews[0].label, (Sentiment.POSITIVE, Sentiment.NEGATIVE))


if __name__ == "__main__":
    unittest.main(verbosity=2)
