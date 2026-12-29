"""生成实验报告用的架构图与算法流程图（matplotlib 绘制，便于矢量感与中文支持）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#EAF2FB", ec="#2E86C1", fs=10.5, bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                           linewidth=1.6, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#1B2631")


def arrow(ax, x1, y1, x2, y2, color="#566573"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                                 linewidth=1.6, color=color, shrinkA=2, shrinkB=2))


# ---------------------------------------------------------------------- #
def architecture() -> Path:
    fig, ax = plt.subplots(figsize=(10.4, 7.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    layers = [
        (78, "表现层", "#FDF2E9", "#CA6F1E", [
            ("main.py\n命令行入口\n(prepare/train/predict/demo)", 9),
            ("ResultExporter\nCSV / JSON / TXT / MD", 38),
            ("Visualizer\n混淆矩阵 · 对比图 · 分布图", 67),
        ]),
        (57, "业务层", "#E8F8F5", "#117864", [
            ("SentimentAnalyzer\n融合引擎（门面）", 9),
            ("Evaluator\n指标 / 混淆矩阵 / K 折验证", 38),
            ("config.py\n路径与超参数", 67),
        ]),
        (33, "算法层", "#EBF5FB", "#2471A3", [
            ("ChineseTokenizer\n最大匹配 + 字符 n-gram", 9),
            ("RuleBasedAnalyzer\n词典 · 否定 · 程度 · 转折", 38),
            ("NaiveBayesClassifier\n多项式 NB + 拉普拉斯平滑", 67),
        ]),
        (10, "数据层", "#F4ECF7", "#7D3C98", [
            ("DataReader\nCSV/TXT · 编码自适应", 9),
            ("models.py\nReview / Sentiment / Result", 38),
            ("数据文件\nreviews.csv · demo.txt", 67),
        ]),
    ]

    for y, name, fc, ec, items in layers:
        ax.add_patch(FancyBboxPatch((1.5, y - 3.5), 97, 20, boxstyle="round,pad=0.3",
                                    linewidth=1.2, linestyle="--", edgecolor=ec, facecolor=fc, alpha=0.55))
        ax.text(4.2, y + 6.5, name, fontsize=11.5, fontweight="bold", color=ec,
                va="center", ha="center", rotation=90)
        for text, x in items:
            box(ax, x, y, 27, 13, text, fs=9.0)

    for y1, y2 in [(78, 77), (57, 56), (33, 32)]:
        arrow(ax, 22, y1 - 3.5, 22, y2 - 3.0)
        arrow(ax, 52, y2 - 3.0, 52, y1 - 3.5)

    ax.text(50, 96.5, "文本情感分析系统 分层架构", fontsize=15, fontweight="bold", ha="center")
    ax.text(50, 4.5, "依赖方向自上而下单向传递：表现层 → 业务层 → 算法层 → 数据层；下层不感知上层，符合依赖倒置与低耦合原则。",
            fontsize=8.6, ha="center", color="#5D6D7E")
    path = OUT / "architecture.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------- #
def flowchart() -> Path:
    fig, ax = plt.subplots(figsize=(8.6, 11.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    steps = [
        (92, "开始：python main.py train", "#D6EAF8", "#2471A3"),
        (82.5, "DataReader 读取 reviews.csv\n（编码探测 → 字段映射 → Review 对象）", "#EAF2FB", "#2E86C1"),
        (73, "数据校验与统计\n（空行/异常行过滤，正负分布统计）", "#EAF2FB", "#2E86C1"),
        (63.5, "分层随机划分\n训练集 80% / 测试集 20%（固定随机种子）", "#EAF2FB", "#2E86C1"),
        (54, "文本预处理：全角归一化 + 正向最大匹配分词\n+ 字符 1/2-gram 特征", "#EAF2FB", "#2E86C1"),
        (43.5, "模型训练（双路并行）\n左：朴素贝叶斯统计词频  右：情感词典规则打分", "#FEF9E7", "#B9770E"),
        (33, "在训练集切出的验证集上\n网格搜索融合权重 (w_nb, w_rule)", "#FEF9E7", "#B9770E"),
        (23.5, "测试集预测\nz = w_nb·logit(p_nb) + w_rule·score → p = σ(z)", "#E8F8F5", "#117864"),
        (14, "Evaluator 计算指标\n准确率 / 精确率 / 召回率 / F1 / 混淆矩阵 / 5 折交叉验证", "#E8F8F5", "#117864"),
        (5.5, "结果展示与保存\npredictions.csv · summary.json · report.md · 图表 PNG", "#F4ECF7", "#7D3C98"),
    ]

    for y, text, fc, ec in steps:
        box(ax, 8, y, 84, 7.5, text, fc=fc, ec=ec, fs=9.6)

    for i in range(len(steps) - 1):
        y1 = steps[i][0]
        y2 = steps[i + 1][0] + 7.5
        arrow(ax, 50, y1, 50, y2)

    # 判定分支标注
    ax.text(50, 98.5, "系统运行主流程", fontsize=15, fontweight="bold", ha="center")
    ax.text(50, 1.2, "结束", fontsize=10, ha="center", color="#7D3C98", fontweight="bold")

    path = OUT / "flowchart.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(architecture())
    print(flowchart())
