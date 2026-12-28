"""结果可视化模块：把评估结果画成规范图表并保存为 PNG。

图表清单：
    1. 混淆矩阵热力图
    2. 单模型 vs 融合模型准确率对比柱状图
    3. 融合概率分布直方图（观察两类可分性）
    4. 朴素贝叶斯高权重特征条形图
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无界面后端，保证在脚本 / 服务器环境下也能保存图片
import matplotlib.pyplot as plt
import numpy as np

# 中文字体设置，避免图内中文显示为方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

COLOR_POS = "#2E86C1"
COLOR_NEG = "#C0392B"


class Visualizer:
    """图表生成器：所有方法只负责“画 + 存”，不参与业务计算。"""

    def __init__(self, out_dir: str | Path, dpi: int = 160) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    def _save(self, fig, filename: str) -> Path:
        path = self.out_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return path

    # ------------------------------------------------------------------ #
    def confusion_matrix(self, matrix: dict[str, dict[str, int]], filename: str = "confusion_matrix.png") -> Path:
        labels = ["positive", "negative"]
        cn = {"positive": "正向", "negative": "负向"}
        data = np.array([[matrix[t][p] for p in labels] for t in labels])

        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(len(labels)), [cn[l] for l in labels])
        ax.set_yticks(range(len(labels)), [cn[l] for l in labels])
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title("混淆矩阵")
        total = data.sum() or 1
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = data[i][j]
                color = "white" if value > data.max() * 0.6 else "black"
                ax.text(j, i, f"{value}\n({value / total:.1%})", ha="center", va="center", color=color, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        return self._save(fig, filename)

    # ------------------------------------------------------------------ #
    def model_comparison(self, scores: dict[str, float], filename: str = "model_comparison.png") -> Path:
        names = list(scores.keys())
        values = [scores[n] for n in names]
        colors = ["#95A5A6", "#F39C12", COLOR_POS][: len(names)]

        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        bars = ax.bar(names, values, color=colors, width=0.55)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("准确率")
        ax.set_title("不同模型在测试集上的准确率对比")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2%}", ha="center", fontsize=11)
        return self._save(fig, filename)

    # ------------------------------------------------------------------ #
    def probability_distribution(
        self, probs: list[float], labels: list[str], filename: str = "prob_distribution.png"
    ) -> Path:
        pos = [p for p, l in zip(probs, labels) if l == "positive"]
        neg = [p for p, l in zip(probs, labels) if l == "negative"]

        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        bins = np.linspace(0, 1, 25)
        ax.hist(neg, bins=bins, alpha=0.65, label="真实为负向", color=COLOR_NEG)
        ax.hist(pos, bins=bins, alpha=0.65, label="真实为正向", color=COLOR_POS)
        ax.axvline(0.5, linestyle="--", color="black", linewidth=1)
        ax.set_xlabel("融合后的正向概率")
        ax.set_ylabel("样本数")
        ax.set_title("融合概率分布（虚线为判别阈值 0.5）")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        return self._save(fig, filename)

    # ------------------------------------------------------------------ #
    def top_features(self, features: dict[str, list[tuple[str, float]]], top_n: int = 10, filename: str = "top_features.png") -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
        for ax, (label, items) in zip(axes, features.items()):
            items = items[:top_n][::-1]
            words = [w.replace("B:", "") for w, _ in items]
            weights = [v for _, v in items]
            color = COLOR_POS if label == "positive" else COLOR_NEG
            ax.barh(words, weights, color=color)
            ax.set_title(f"{'正向' if label == 'positive' else '负向'}高权重特征")
            ax.set_xlabel("对数概率差")
            ax.grid(axis="x", linestyle="--", alpha=0.3)
        return self._save(fig, filename)

    # ------------------------------------------------------------------ #
    def dataset_distribution(self, dist: dict[str, int], filename: str = "dataset_distribution.png") -> Path:
        mapping = {"positive": ("正向", COLOR_POS), "negative": ("负向", COLOR_NEG), "unlabeled": ("未标注", "#7F8C8D")}
        names = [mapping[k][0] for k in dist.keys()]
        values = list(dist.values())
        colors = [mapping[k][1] for k in dist.keys()]

        fig, ax = plt.subplots(figsize=(5.2, 3.8))
        bars = ax.bar(names, values, color=colors, width=0.5)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.02, str(v), ha="center", fontsize=11)
        ax.set_ylabel("样本数")
        ax.set_title("数据集类别分布")
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        return self._save(fig, filename)
