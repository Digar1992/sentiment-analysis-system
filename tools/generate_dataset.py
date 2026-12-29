"""数据集生成脚本：构造中文影评情感语料（data/reviews.csv）。

说明：为保证实验可复现且不依赖网络下载，本脚本用“语块组合”的方式合成影评语料。
语料按“评价方面”分组（剧情 / 表演 / 制作 / 整体），每组的评价语与主语语义匹配，
并覆盖三类真实语料中的难点：
    1. 转折句（虽然……但是……）：情感倾向由转折后的子句主导；
    2. 否定句（一点也不、谈不上）：需要翻转极性；
    3. 程度副词与口语化表达：影响情感强度但不改变极性。

用法：python tools/generate_dataset.py --n 2400 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "reviews.csv"

# 每个方面：(主语列表, 正向评价列表, 负向评价列表)
ASPECTS: list[tuple[list[str], list[str], list[str]]] = [
    (
        ["剧情", "故事", "剧本", "叙事", "情感线", "人物塑造", "结局", "前半段", "后半段"],
        ["非常紧凑", "很感人", "层次分明", "让人回味", "扎实有力", "细腻动人", "转折自然", "很有说服力", "一点点铺开很有味道"],
        ["太拖沓", "逻辑不通", "空洞无物", "像流水账", "强行煽情", "漏洞百出", "莫名其妙", "平淡无味", "绕来绕去讲不清"],
    ),
    (
        ["演员的表演", "男主角", "女主角", "男女主角的对手戏", "配角的演出", "群像戏"],
        ["很自然", "相当出彩", "细腻到位", "张力十足", "很有感染力", "令人信服", "眼神戏很打动人"],
        ["十分生硬", "明显敷衍", "做作得厉害", "尬得出戏", "毫无层次", "用力过猛", "情绪全靠吼"],
    ),
    (
        ["配乐", "音效", "特效", "摄影", "镜头语言", "剪辑", "美术", "动作场面"],
        ["非常惊艳", "震撼人心", "干净利落", "质感拉满", "恰到好处", "很见功力", "看得人屏住呼吸"],
        ["相当粗糙", "明显凑数", "乱得离谱", "嘈杂刺耳", "毫无美感", "剪得稀碎", "五毛钱水平"],
    ),
    (
        ["整部电影", "这部片子", "整体节奏", "氛围营造"],
        ["非常出彩", "张弛有度", "自然流畅", "温暖治愈", "超出预期", "值回票价"],
        ["沉闷无比", "拖得人犯困", "一言难尽", "毫无诚意", "让人想快进", "看完只想退票"],
    ),
    (
        ["台词", "独白", "对白"],
        ["写得很扎实", "自然不做作", "很有生活气", "句句有味道", "值得细品"],
        ["尴尬到抠地", "像念说明书", "生硬又刻意", "写得像口号", "听得人出戏"],
    ),
    (
        ["笑点", "泪点", "哭戏"],
        ["密集又高级", "笑中带泪", "自然戳心", "一点不油腻", "很有共鸣"],
        ["尬得让人皱眉", "强行煽情", "尴尬到抠地", "低俗又无聊", "全靠配乐硬撑"],
    ),
]

NEGATIVE_SUBJECTS = ["剧情", "故事", "节奏", "台词", "结局", "演员的表演", "整部电影"]
NEUTRAL = [
    "整部电影一百二十分钟", "故事发生在一座小城", "主演是两位新人", "影片采用手持摄影",
    "配乐用了大量弦乐", "这是导演的第三部长片", "片尾有彩蛋", "电影改编自同名小说",
    "全片分为三个章节", "宣发阶段的话题度很高",
]
ADVERBS = ["真的", "确实", "实在", "说实话", "不得不说", "整体看下来", "个人觉得"]
CONTRAST = ["但是", "不过", "可惜", "然而", "只是"]
POS_WEAK = ["还算可以", "有点意思", "勉强能看", "中规中矩偏上", "有些地方很亮眼"]
NEG_WEAK = ["有点平淡", "差强人意", "略显不足", "没有想象中好", "不太行"]


def pos_clause(rng: random.Random) -> str:
    subjects, pos, _ = rng.choice(ASPECTS)
    return f"{rng.choice(subjects)}{rng.choice(pos)}"


def neg_clause(rng: random.Random) -> str:
    subjects, _, neg = rng.choice(ASPECTS)
    return f"{rng.choice(subjects)}{rng.choice(neg)}"


def make_positive(rng: random.Random) -> tuple[str, str]:
    style = rng.random()
    if style < 0.35:  # 单句
        return f"{rng.choice(ADVERBS)}{pos_clause(rng)}。", "single"
    if style < 0.70:  # 双句同极性
        return f"{pos_clause(rng)}，{pos_clause(rng)}。", "double"
    if style < 0.85:  # 转折句：先抑后扬
        return f"虽然{neg_clause(rng)}，{rng.choice(CONTRAST)}{pos_clause(rng)}。", "contrast"
    return f"{rng.choice(NEUTRAL)}，{pos_clause(rng)}，{rng.choice(POS_WEAK)}。", "mixed-neutral"


def make_negative(rng: random.Random) -> tuple[str, str]:
    style = rng.random()
    if style < 0.35:
        return f"{rng.choice(ADVERBS)}{neg_clause(rng)}。", "single"
    if style < 0.70:
        return f"{neg_clause(rng)}，{neg_clause(rng)}。", "double"
    if style < 0.85:  # 转折句：先扬后抑
        return f"虽然{pos_clause(rng)}，{rng.choice(CONTRAST)}{neg_clause(rng)}。", "contrast"
    return f"{rng.choice(NEUTRAL)}，{neg_clause(rng)}，{rng.choice(NEG_WEAK)}。", "mixed-neutral"


def make_negation(rng: random.Random, positive: bool) -> str:
    """否定句式：检验模型对否定词的处理能力。"""
    subject = rng.choice(NEGATIVE_SUBJECTS)
    if positive:  # 双重否定 -> 正向
        return f"{subject}并不是不{rng.choice(['精彩', '好看', '感人', '出彩'])}，整体还是值得一看。"
    return f"{subject}一点也不{rng.choice(['精彩', '好看', '感人', '出彩', '紧凑'])}，谈不上推荐。"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict[str, str]] = []
    half = args.n // 2

    for i in range(1, half + 1):
        if rng.random() < 0.12:
            text, style = make_negation(rng, positive=True), "negation"
        else:
            text, style = make_positive(rng)
        rows.append({"id": f"P{i:05d}", "text": text, "label": "positive", "pattern": style})

    for i in range(1, half + 1):
        if rng.random() < 0.12:
            text, style = make_negation(rng, positive=False), "negation"
        else:
            text, style = make_negative(rng)
        rows.append({"id": f"N{i:05d}", "text": text, "label": "negative", "pattern": style})

    # 约 6% 标注噪声，模拟真实语料中人工标注的不一致
    for row in rows:
        if rng.random() < 0.06:
            row["label"] = "negative" if row["label"] == "positive" else "positive"
            row["pattern"] += "+noise"

    rng.shuffle(rows)
    with open(DATA_FILE, "w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["id", "text", "label", "pattern"])
        writer.writeheader()
        writer.writerows(rows)

    pos = sum(1 for r in rows if r["label"] == "positive")
    print(f"已生成 {len(rows)} 条样本 -> {DATA_FILE}")
    print(f"正向 {pos} 条 / 负向 {len(rows) - pos} 条")
    print("示例：")
    for r in rows[:8]:
        print(f"  [{r['label']}] {r['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
