"""融合分析器：把规则模型与朴素贝叶斯模型组合成完整的情感分析引擎。

融合策略（对数几率空间加权融合）：
    z_nb   = log(p_nb / (1 - p_nb))            贝叶斯输出的对数几率
    z      = w_nb * z_nb + w_rule * rule_score  规则得分作为额外证据叠加
    p_fuse = sigmoid(z)

权重 (w_nb, w_rule) 在训练集切出的验证集上做二维网格搜索确定，不使用测试集，
避免信息泄漏。

为什么融合：
    - 朴素贝叶斯擅长捕捉语料中的用词习惯，但对“不推荐”“一点都不精彩”
      这类否定结构、以及“虽然…但是…”的转折结构不敏感；
    - 词典规则对上述结构判断准确，但受词典覆盖度限制、单独使用时准确率偏低；
    - 两者误差来源互补，融合后准确率高于任一单模型（见报告对比图）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .models import PredictionResult, Review, Sentiment
from .naive_bayes import NaiveBayesClassifier
from .rule_analyzer import RuleBasedAnalyzer
from .tokenizer import ChineseTokenizer


@dataclass
class SentimentAnalyzer:
    """系统核心引擎（门面类）。

    对外只暴露 train / predict / tune_weights / save / load，
    内部把分词、特征、两个子模型封装起来，降低调用方耦合。
    """

    alpha: float = 1.0
    weight_nb: float = 1.0
    weight_rule: float = 0.15
    tokenizer: ChineseTokenizer = field(default_factory=ChineseTokenizer)
    rule: RuleBasedAnalyzer = field(default_factory=RuleBasedAnalyzer)
    nb: NaiveBayesClassifier = field(default_factory=lambda: NaiveBayesClassifier(alpha=1.0))

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def train(self, reviews: Iterable[Review]) -> "SentimentAnalyzer":
        texts, labels = [], []
        for r in reviews:
            if r.label is None:
                continue
            texts.append(r.text)
            labels.append(r.label)
        if not texts:
            raise ValueError("训练集为空：请检查数据文件是否包含标签列")

        feats = [self.tokenizer.tokenize(t) for t in texts]
        self.nb = NaiveBayesClassifier(alpha=self.alpha).fit(feats, labels)
        return self

    # ------------------------------------------------------------------ #
    # 融合
    # ------------------------------------------------------------------ #
    def fuse(self, p_nb: float, rule_score: float) -> float:
        p = min(max(p_nb, 1e-6), 1 - 1e-6)
        z = self.weight_nb * math.log(p / (1 - p)) + self.weight_rule * rule_score
        return 1.0 / (1.0 + math.exp(-max(min(z, 40), -40)))

    # ------------------------------------------------------------------ #
    # 预测
    # ------------------------------------------------------------------ #
    def predict_one(self, review: Review) -> PredictionResult:
        feats = self.tokenizer.tokenize(review.text)
        p_nb = self.nb.predict_positive_prob(feats)
        rule_score, rule_words, _ = self.rule.analyze(review.text)
        fused = self.fuse(p_nb, rule_score)
        predicted = Sentiment.POSITIVE if fused >= 0.5 else Sentiment.NEGATIVE

        # 可解释性：优先展示规则命中的情感词，其次展示信息量最大的 2-gram
        key_words = rule_words[:5]
        if not key_words:
            key_words = [w.replace("B:", "") for w in feats if w.startswith("B:")][:3]
        return PredictionResult(
            review=review,
            predicted=predicted,
            nb_prob=round(p_nb, 4),
            rule_score=rule_score,
            fused_prob=round(fused, 4),
            key_words=key_words,
        )

    def predict_text(self, text: str, review_id: str = "input-00001") -> PredictionResult:
        return self.predict_one(Review(review_id=review_id, text=text, source="user-input"))

    def analyze_batch(self, reviews: Iterable[Review]) -> list[PredictionResult]:
        return [self.predict_one(r) for r in reviews]

    # ------------------------------------------------------------------ #
    # 权重调优：在验证集上对 (w_nb, w_rule) 做二维网格搜索
    # ------------------------------------------------------------------ #
    def tune_weights(
        self,
        reviews: Iterable[Review],
        grid_nb: Iterable[float] | None = None,
        grid_rule: Iterable[float] | None = None,
    ) -> tuple[float, float, float]:
        reviews = [r for r in reviews if r.label is not None]
        if not reviews:
            raise ValueError("调参数据为空")

        cache = []
        for r in reviews:
            feats = self.tokenizer.tokenize(r.text)
            cache.append((self.nb.predict_positive_prob(feats), self.rule.analyze(r.text)[0], r.label))

        best = (self.weight_nb, self.weight_rule, -1.0)
        for w_nb in grid_nb or [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]:
            for w_rule in grid_rule or [i / 100 for i in range(0, 45, 5)]:
                correct = 0
                for p_nb, rule_score, label in cache:
                    fused = self.fuse_with(w_nb, w_rule, p_nb, rule_score)
                    pred = Sentiment.POSITIVE if fused >= 0.5 else Sentiment.NEGATIVE
                    correct += int(pred is label)
                acc = correct / len(cache)
                if acc > best[2]:
                    best = (w_nb, w_rule, acc)
        self.weight_nb, self.weight_rule = best[0], best[1]
        return round(best[0], 2), round(best[1], 2), round(best[2], 4)

    @staticmethod
    def fuse_with(w_nb: float, w_rule: float, p_nb: float, rule_score: float) -> float:
        p = min(max(p_nb, 1e-6), 1 - 1e-6)
        z = w_nb * math.log(p / (1 - p)) + w_rule * rule_score
        return 1.0 / (1.0 + math.exp(-max(min(z, 40), -40)))

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, model_path: str | Path) -> Path:
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.nb.save(path)
        meta = path.with_suffix(".meta.txt")
        meta.write_text(
            f"alpha={self.alpha}\nweight_nb={self.weight_nb}\nweight_rule={self.weight_rule}\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, model_path: str | Path) -> "SentimentAnalyzer":
        path = Path(model_path)
        analyzer = cls()
        analyzer.nb = NaiveBayesClassifier.load(path)
        meta = path.with_suffix(".meta.txt")
        if meta.exists():
            for line in meta.read_text(encoding="utf-8").splitlines():
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                if key == "weight_nb":
                    analyzer.weight_nb = float(value)
                elif key == "weight_rule":
                    analyzer.weight_rule = float(value)
                elif key == "alpha":
                    analyzer.alpha = float(value)
        return analyzer
