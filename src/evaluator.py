"""模型评估模块。

提供：
    - 混淆矩阵
    - 准确率、精确率、召回率、F1（按类别 + 宏平均 + 加权平均）
    - 文本形式的分类报告（可直接打印或写入文件）
    - K 折交叉验证（自行实现，不依赖 sklearn）
"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Sequence

from .models import PredictionResult, Sentiment

LABELS = (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value)


@dataclass
class Evaluator:
    """评估器：输入预测结果与真实标签，输出各项指标。"""

    labels: tuple[str, ...] = LABELS

    # ------------------------------------------------------------------ #
    def confusion_matrix(self, y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, dict[str, int]]:
        if len(y_true) != len(y_pred):
            raise ValueError("真实标签与预测标签长度不一致")
        matrix = {t: {p: 0 for p in self.labels} for t in self.labels}
        for t, p in zip(y_true, y_pred):
            if t in matrix and p in matrix[t]:
                matrix[t][p] += 1
        return matrix

    @staticmethod
    def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
        if not y_true:
            return 0.0
        return sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

    def per_class_metrics(self, y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for label in self.labels:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
            support = tp + fn
            result[label] = {
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "support": support,
            }
        return result

    def macro_f1(self, y_true: Sequence[str], y_pred: Sequence[str]) -> float:
        metrics = self.per_class_metrics(y_true, y_pred)
        return round(sum(m["f1"] for m in metrics.values()) / len(metrics), 4)

    # ------------------------------------------------------------------ #
    def report(self, y_true: Sequence[str], y_pred: Sequence[str], title: str = "分类报告") -> str:
        matrix = self.confusion_matrix(y_true, y_pred)
        metrics = self.per_class_metrics(y_true, y_pred)
        acc = self.accuracy(y_true, y_pred)
        total = len(y_true)

        lines = [f"===== {title} =====", f"样本数: {total}", ""]
        lines.append(f"{'类别':<10}{'精确率':>10}{'召回率':>10}{'F1值':>10}{'样本数':>10}")
        for label in self.labels:
            m = metrics[label]
            lines.append(f"{label:<10}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['support']:>10}")
        lines.append("")
        lines.append(f"{'准确率(Accuracy)':<20}{acc:.4f}")
        lines.append(f"{'宏平均F1(Macro-F1)':<20}{self.macro_f1(y_true, y_pred):.4f}")
        lines.append("")
        lines.append("混淆矩阵（行=真实，列=预测）:")
        header = "真实\\预测".ljust(14) + "".join(p.center(12) for p in self.labels)
        lines.append(header)
        for t in self.labels:
            lines.append(t.ljust(14) + "".join(str(matrix[t][p]).center(12) for p in self.labels))
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    def from_results(self, results: Sequence[PredictionResult]) -> tuple[list[str], list[str]]:
        y_true, y_pred = [], []
        for r in results:
            if r.review.label is None:
                continue
            y_true.append(r.review.label.value)
            y_pred.append(r.predicted.value)
        return y_true, y_pred

    # ------------------------------------------------------------------ #
    def cross_validate(self, reviews: list, analyzer_factory, k: int = 5, seed: int = 42) -> list[float]:
        """K 折交叉验证：返回每一折的准确率。

        reviews: 带标签的 Review 列表；analyzer_factory: 返回新分析器实例的可调用对象
        """
        data = [r for r in reviews if r.label is not None]
        Random(seed).shuffle(data)
        fold_size = len(data) // k
        scores: list[float] = []
        for i in range(k):
            start, end = i * fold_size, (i + 1) * fold_size if i < k - 1 else len(data)
            test = data[start:end]
            train = data[:start] + data[end:]
            analyzer = analyzer_factory()
            analyzer.train(train)
            results = analyzer.analyze_batch(test)
            y_true, y_pred = self.from_results(results)
            scores.append(round(self.accuracy(y_true, y_pred), 4))
        return scores
