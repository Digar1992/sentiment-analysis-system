"""结果导出模块（对应实验要求中的“结果展示模块”）。

ResultExporter 负责把分析结果落盘为多种格式：
    - predictions.csv   逐条预测明细（可用 Excel 打开复核）
    - summary.json      指标汇总（便于二次程序化读取）
    - report.md         带图表引用的 Markdown 报告
    - results.txt       控制台风格的结果快照
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .models import PredictionResult


class ResultExporter:
    """结果导出器：只依赖 PredictionResult 列表，与模型实现解耦。"""

    def __init__(self, out_dir: str | Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------ #
    def export_csv(self, results: Sequence[PredictionResult], filename: str = "predictions.csv") -> Path:
        path = self.out_dir / filename
        rows = [r.to_row() for r in results]
        if not rows:
            path.write_text("", encoding="utf-8-sig")
            return path
        with open(path, "w", encoding="utf-8-sig", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return path

    # ------------------------------------------------------------------ #
    def export_json(self, summary: dict, filename: str = "summary.json") -> Path:
        path = self.out_dir / filename
        payload = {"generated_at": self.timestamp, **summary}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ #
    def export_txt(self, text: str, filename: str = "results.txt") -> Path:
        path = self.out_dir / filename
        path.write_text(f"生成时间: {self.timestamp}\n\n{text}", encoding="utf-8")
        return path

    # ------------------------------------------------------------------ #
    def export_markdown(self, summary: dict, preview: Sequence[PredictionResult], filename: str = "report.md") -> Path:
        path = self.out_dir / filename
        metrics = summary.get("metrics", {})
        lines = [
            "# 文本情感分析系统 运行报告",
            "",
            f"- 生成时间：{self.timestamp}",
            f"- 数据文件：{summary.get('data_file', '')}",
            f"- 训练集 / 测试集：{summary.get('n_train', 0)} / {summary.get('n_test', 0)}",
            "",
            "## 评估指标",
            "",
            "| 指标 | 数值 |",
            "| --- | --- |",
            f"| 准确率 | {metrics.get('accuracy', 0):.4f} |",
            f"| 宏平均 F1 | {metrics.get('macro_f1', 0):.4f} |",
            f"| 正向精确率 | {metrics.get('per_class', {}).get('positive', {}).get('precision', 0):.4f} |",
            f"| 负向召回率 | {metrics.get('per_class', {}).get('negative', {}).get('recall', 0):.4f} |",
            "",
            "## 图表",
            "",
            "![混淆矩阵](figures/confusion_matrix.png)",
            "",
            "![模型对比](figures/model_comparison.png)",
            "",
            "## 预测样例",
            "",
            "| 编号 | 评论摘要 | 真实 | 预测 | 置信度 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in preview[:15]:
            text = r.review.text if len(r.review.text) <= 30 else r.review.text[:30] + "…"
            lines.append(
                f"| {r.review.review_id} | {text} | {r.review.label.cn_name if r.review.label else '-'} "
                f"| {r.predicted.cn_name} | {r.confidence:.2%} |"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    # ------------------------------------------------------------------ #
    def export_all(self, results: Sequence[PredictionResult], summary: dict) -> dict[str, Path]:
        metrics = summary.get("metrics", {})
        y_true = [r.review.label.value for r in results if r.review.label]
        y_pred = [r.predicted.value for r in results if r.review.label]
        txt = [
            "文本情感分析系统 - 运行结果",
            "=" * 46,
            f"测试样本数        : {len(y_true)}",
            f"准确率 Accuracy   : {metrics.get('accuracy', 0):.4f}",
            f"宏平均 F1         : {metrics.get('macro_f1', 0):.4f}",
            "",
            "预测样例（前 10 条）:",
        ]
        for r in list(results)[:10]:
            txt.append(
                f"  [{r.review.review_id}] {r.review.text[:24]}…  "
                f"预测={r.predicted.cn_name}  置信度={r.confidence:.2%}"
            )
        return {
            "predictions": self.export_csv(results),
            "summary": self.export_json(summary),
            "results": self.export_txt("\n".join(txt)),
            "markdown": self.export_markdown(summary, results),
        }
