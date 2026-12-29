"""文本情感分析系统 - 命令行入口。

子命令
    python main.py prepare                        生成（并展示）数据集概况
    python main.py train                          训练模型 + 评估 + 生成图表与结果文件
    python main.py predict --text "很好看"       单条文本预测
    python main.py predict --file data/demo.txt   批量预测（TXT 每行一条）
    python main.py demo                           端到端演示（训练 + 单条预测）

运行环境：Python 3.13 / Windows 11 / VSCode
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src import (
    DataReader,
    Evaluator,
    ResultExporter,
    Review,
    Sentiment,
    SentimentAnalyzer,
    Visualizer,
)


def _console_utf8() -> None:
    """Windows 控制台默认 GBK，统一切到 UTF-8，保证中文与表格符号正常显示。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _line(char: str = "=", width: int = 64) -> str:
    return char * width


def _split(reviews: list[Review], test_size: float, seed: int) -> tuple[list[Review], list[Review]]:
    """分层随机划分训练集 / 测试集（正负比例保持一致）。"""
    rng = random.Random(seed)
    labeled = [r for r in reviews if r.label is not None]
    pos = [r for r in labeled if r.label is Sentiment.POSITIVE]
    neg = [r for r in labeled if r.label is Sentiment.NEGATIVE]
    rng.shuffle(pos)
    rng.shuffle(neg)
    pos_cut, neg_cut = int(len(pos) * test_size), int(len(neg) * test_size)
    test = pos[:pos_cut] + neg[:neg_cut]
    train = pos[pos_cut:] + neg[neg_cut:]
    rng.shuffle(test)
    rng.shuffle(train)
    return train, test


def cmd_prepare() -> int:
    reader = DataReader()
    reviews = reader.read(config.DATA_FILE)
    stats = DataReader.statistics(reviews)
    print(_line())
    print("数据输入模块 - 数据集概况")
    print(_line())
    print(f"文件路径   : {config.DATA_FILE}")
    print(f"文件编码   : {reader.encoding}")
    print(f"样本总数   : {stats['total']}")
    print(f"类别分布   : 正向 {stats['distribution']['positive']} 条 | "
          f"负向 {stats['distribution']['negative']} 条 | 未标注 {stats['distribution']['unlabeled']} 条")
    print(f"平均长度   : {stats['avg_length']} 字")
    print(f"跳过空行/异常行: {reader.skipped_lines}")
    print()
    print("前 5 条样本：")
    for r in reviews[:5]:
        print(f"  [{r.review_id}] ({r.label.cn_name if r.label else '未标注'}) {r.text}")
    return 0


def _evaluate_models(analyzer: SentimentAnalyzer, test: list[Review]) -> tuple[dict[str, float], list]:
    """分别评估：规则模型、朴素贝叶斯、融合模型。"""
    evaluator = Evaluator()
    results = analyzer.analyze_batch(test)
    y_true = [r.review.label.value for r in results]

    nb_pred, rule_pred, fused_pred = [], [], []
    for results_item in results:
        nb_pred.append(Sentiment.POSITIVE.value if results_item.nb_prob >= 0.5 else Sentiment.NEGATIVE.value)
        rule_pred.append(Sentiment.POSITIVE.value if results_item.rule_score > 0 else Sentiment.NEGATIVE.value)
        fused_pred.append(results_item.predicted.value)

    scores = {
        "词典规则模型": round(evaluator.accuracy(y_true, rule_pred), 4),
        "朴素贝叶斯模型": round(evaluator.accuracy(y_true, nb_pred), 4),
        "融合模型(本系统)": round(evaluator.accuracy(y_true, fused_pred), 4),
    }
    return scores, results


def cmd_train(data_path: Path | None = None, quiet: bool = False) -> int:
    _console_utf8()
    start = time.perf_counter()
    data_path = Path(data_path) if data_path else config.DATA_FILE

    print(_line())
    print("文本情感分析系统 v1.0  -  训练与评估")
    print(_line())

    # 1. 数据输入
    reader = DataReader()
    reviews = reader.read(data_path)
    stats = DataReader.statistics(reviews)
    print(f"[1/6] 数据读取完成：{stats['total']} 条，编码 {reader.encoding}，"
          f"正向 {stats['distribution']['positive']} / 负向 {stats['distribution']['negative']}")

    # 2. 数据划分
    train, test = _split(reviews, config.TEST_SIZE, config.RANDOM_SEED)
    print(f"[2/6] 分层划分完成：训练集 {len(train)} 条，测试集 {len(test)} 条（test_size={config.TEST_SIZE}）")

    # 3. 融合权重调优（在训练集的验证子集上做网格搜索，不使用测试集）
    analyzer = SentimentAnalyzer(alpha=config.ALPHA, weight_nb=config.WEIGHT_NB, weight_rule=config.WEIGHT_RULE)
    rng = random.Random(config.RANDOM_SEED)
    shuffled = train[:]
    rng.shuffle(shuffled)
    val_size = int(len(shuffled) * config.VALID_SIZE)
    val, sub_train = shuffled[:val_size], shuffled[val_size:]
    analyzer.train(sub_train)
    w_nb, w_rule, val_acc = analyzer.tune_weights(val)
    print(f"[3/6] 融合权重网格搜索完成：weight_nb={w_nb:.2f}, weight_rule={w_rule:.2f}"
          f"（验证集准确率 {val_acc:.4f}）")

    # 4. 全量训练集重新训练
    analyzer = SentimentAnalyzer(alpha=config.ALPHA, weight_nb=w_nb, weight_rule=w_rule).train(train)
    analyzer.save(config.MODEL_FILE)
    print(f"[4/6] 朴素贝叶斯训练完成：词表大小 {len(analyzer.nb.vocabulary)}，"
          f"模型已保存 -> {config.MODEL_FILE.relative_to(config.BASE_DIR)}")

    # 5. 测试集评估
    scores, results = _evaluate_models(analyzer, test)
    evaluator = Evaluator()
    y_true, y_pred = evaluator.from_results(results)
    matrix = evaluator.confusion_matrix(y_true, y_pred)
    per_class = evaluator.per_class_metrics(y_true, y_pred)
    accuracy = evaluator.accuracy(y_true, y_pred)
    macro_f1 = evaluator.macro_f1(y_true, y_pred)
    print("[5/6] 测试集评估结果：")
    print()
    print(evaluator.report(y_true, y_pred, "测试集分类报告"))
    print()
    print("三种模型准确率对比：")
    for name, value in scores.items():
        print(f"    {name:<16}{value:.4f}  ({value:.2%})")
    print()

    # 6. 5 折交叉验证（稳定性检验）
    cv_scores = evaluator.cross_validate(
        reviews, lambda: SentimentAnalyzer(alpha=config.ALPHA, weight_nb=w_nb, weight_rule=w_rule),
        k=config.CROSS_VALIDATION_K, seed=config.RANDOM_SEED
    )
    print(f"[6/6] {config.CROSS_VALIDATION_K} 折交叉验证准确率："
          + "  ".join(f"{s:.4f}" for s in cv_scores))
    print(f"    平均准确率 {sum(cv_scores) / len(cv_scores):.4f}  "
          f"标准差 {(sum((s - sum(cv_scores) / len(cv_scores)) ** 2 for s in cv_scores) / len(cv_scores)) ** 0.5:.4f}")
    print()

    # 图表
    viz = Visualizer(config.FIGURE_DIR)
    viz.confusion_matrix(matrix)
    viz.model_comparison(scores)
    viz.probability_distribution([r.fused_prob for r in results], y_true)
    viz.top_features(analyzer.nb.top_features(8, candidates=set(analyzer.rule.lexicon)))
    viz.dataset_distribution(stats["distribution"])
    print(f"图表已生成：{config.FIGURE_DIR.relative_to(config.BASE_DIR)}/"
          " (混淆矩阵 / 模型对比 / 概率分布 / 高权重特征 / 数据分布)")

    # 结果导出
    summary = {
        "data_file": str(data_path),
        "n_train": len(train),
        "n_test": len(test),
        "weight_nb": w_nb,
        "weight_rule": w_rule,
        "alpha": config.ALPHA,
        "vocabulary_size": len(analyzer.nb.vocabulary),
        "model_scores": scores,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "macro_f1": macro_f1,
            "per_class": per_class,
            "confusion_matrix": matrix,
        },
        "cross_validation": {"k": config.CROSS_VALIDATION_K, "scores": cv_scores,
                             "mean": round(sum(cv_scores) / len(cv_scores), 4)},
    }
    exporter = ResultExporter(config.OUTPUT_DIR)
    paths = exporter.export_all(results, summary)
    for name, path in paths.items():
        print(f"结果文件：{path.relative_to(config.BASE_DIR)}")
    elapsed = time.perf_counter() - start
    print()
    print(_line())
    print(f"运行完成，总耗时 {elapsed:.2f} 秒  |  测试集准确率 {accuracy:.2%}  |  宏平均F1 {macro_f1:.4f}")
    print(_line())
    return 0


def cmd_predict(text: str | None = None, file: str | None = None) -> int:
    _console_utf8()
    if not config.MODEL_FILE.exists():
        print("模型文件不存在，请先执行：python main.py train")
        return 1
    analyzer = SentimentAnalyzer.load(config.MODEL_FILE)

    if text:
        reviews = [Review(review_id="user-00001", text=text, source="命令行")]
    elif file:
        path = Path(file)
        if path.suffix.lower() in (".csv", ".tsv"):
            reviews = DataReader().read(path)
        else:
            lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            reviews = [Review(review_id=f"file-{i:03d}", text=l, source=str(path)) for i, l in enumerate(lines, 1)]
    else:
        print("请使用 --text 或 --file 指定待分析内容")
        return 1

    print(_line())
    print("情感预测结果")
    print(_line())
    for r in analyzer.analyze_batch(reviews):
        print(f"编号    : {r.review.review_id}")
        print(f"文本    : {r.review.text}")
        print(f"预测    : {r.predicted.cn_name}    置信度 {r.confidence:.2%}")
        print(f"可解释量: 贝叶斯正向概率 {r.nb_prob:.4f} | 规则得分 {r.rule_score:+.2f} | 融合概率 {r.fused_prob:.4f}")
        print(f"关键词  : {', '.join(r.key_words) if r.key_words else '（无情感词命中，由统计模型判定）'}")
        print("-" * 64)
    return 0


def cmd_demo() -> int:
    code = cmd_train()
    if code:
        return code
    print()
    print("单条文本实时预测演示：")
    for text in ["这部电影的剧情非常紧凑，演员表演也很自然，强烈推荐！",
                 "节奏拖沓，台词尴尬，看得我昏昏欲睡，不推荐。",
                 "特效还行，但是剧情实在是不知所云。"]:
        cmd_predict(text=text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="文本情感分析系统（词典规则 + 朴素贝叶斯融合）")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("prepare", help="校验并展示数据集概况")
    p_train = sub.add_parser("train", help="训练模型并输出评估结果")
    p_train.add_argument("--data", default=None, help="训练数据路径（默认 data/reviews.csv）")

    p_pred = sub.add_parser("predict", help="对文本进行情感预测")
    p_pred.add_argument("--text", default=None, help="待预测文本")
    p_pred.add_argument("--file", default=None, help="待预测文件（txt/csv）")

    sub.add_parser("demo", help="端到端演示")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in (None, "demo"):
        return cmd_demo()
    if args.command == "prepare":
        return cmd_prepare()
    if args.command == "train":
        return cmd_train(Path(args.data) if args.data else None)
    if args.command == "predict":
        return cmd_predict(text=args.text, file=args.file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

