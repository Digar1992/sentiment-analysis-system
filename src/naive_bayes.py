"""朴素贝叶斯情感分类器（自行实现，不调用 sklearn）。

模型定义（多项式朴素贝叶斯，Multinomial Naive Bayes）：
    P(c | x) ∝ P(c) * Π P(t_i | c)
其中：
    P(c)     = (该类文档数 + α) / (总文档数 + α * 类别数)
    P(t | c) = (t 在该类中出现的次数 + α) / (该类词总数 + α * |V|)

实现细节：
    - 特征用 dict 计数向量表示，避免稠密矩阵，适合中小规模中文文本；
    - 使用对数概率累加，防止连乘下溢；
    - 加入拉普拉斯平滑 α（默认 1.0），解决未登录词概率为 0 的问题；
    - 支持模型持久化为 JSON，便于“训练一次、多次预测”。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .models import Sentiment


@dataclass
class NaiveBayesClassifier:
    """多项式朴素贝叶斯分类器。"""

    alpha: float = 1.0
    class_prior: dict[str, float] = field(default_factory=dict)
    word_counts: dict[str, Counter] = field(default_factory=dict)
    class_token_totals: dict[str, int] = field(default_factory=dict)
    vocabulary: set[str] = field(default_factory=set)
    n_docs: int = 0
    _log_prior: dict[str, float] = field(default_factory=dict, init=False)
    _log_likelihood: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _default_log: dict[str, float] = field(default_factory=dict, init=False)
    _trained: bool = field(default=False, init=False)

    # ------------------------------------------------------------------ #
    # 训练
    # ------------------------------------------------------------------ #
    def fit(self, features_list: list[dict[str, int] | list[str]], labels: list[Sentiment]) -> "NaiveBayesClassifier":
        if len(features_list) != len(labels):
            raise ValueError("特征数量与标签数量不一致")
        if not features_list:
            raise ValueError("训练数据为空，无法训练模型")

        counts: dict[str, Counter] = defaultdict(Counter)
        totals: dict[str, int] = defaultdict(int)
        vocab: set[str] = set()
        class_docs: Counter = Counter()

        for feats, label in zip(features_list, labels):
            counter = self._to_counter(feats)
            key = label.value
            class_docs[key] += 1
            counts[key].update(counter)
            totals[key] += sum(counter.values())
            vocab.update(counter.keys())

        self.word_counts = {k: Counter(v) for k, v in counts.items()}
        self.class_token_totals = dict(totals)
        self.vocabulary = vocab
        self.n_docs = len(labels)

        n_classes = max(len(class_docs), 2)
        self.class_prior = {
            c: (class_docs.get(c, 0) + self.alpha) / (self.n_docs + self.alpha * n_classes)
            for c in (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value)
        }
        self._log_prior = {c: math.log(max(p, 1e-12)) for c, p in self.class_prior.items()}

        v_size = max(len(vocab), 1)
        self._log_likelihood, self._default_log = {}, {}
        for c in (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value):
            denom = self.class_token_totals.get(c, 0) + self.alpha * v_size
            self._log_likelihood[c] = {
                w: math.log((cnt + self.alpha) / denom) for w, cnt in self.word_counts.get(c, {}).items()
            }
            # 未登录词使用平滑后的默认概率
            self._default_log[c] = math.log(self.alpha / denom) if denom else math.log(1e-12)
        self._trained = True
        return self

    @staticmethod
    def _to_counter(feats: dict[str, int] | list[str]) -> Counter:
        if isinstance(feats, dict):
            return Counter(feats)
        return Counter(feats)

    # ------------------------------------------------------------------ #
    # 预测
    # ------------------------------------------------------------------ #
    def _scores(self, feats: dict[str, int] | list[str]) -> dict[str, float]:
        if not self._trained:
            raise RuntimeError("模型尚未训练，请先调用 fit() 或 load()")
        counter = self._to_counter(feats)
        scores: dict[str, float] = {}
        for c in (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value):
            loglik = self._log_likelihood[c]
            default = self._default_log[c]
            s = self._log_prior[c]
            for word, cnt in counter.items():
                s += cnt * loglik.get(word, default)
            scores[c] = s
        return scores

    def predict_proba(self, feats: dict[str, int] | list[str]) -> dict[str, float]:
        """返回归一化后的类别概率（使用 log-sum-exp 技巧保证数值稳定）。"""
        scores = self._scores(feats)
        max_s = max(scores.values())
        exp_sum = sum(math.exp(v - max_s) for v in scores.values())
        return {c: math.exp(v - max_s) / exp_sum for c, v in scores.items()}

    def predict(self, feats: dict[str, int] | list[str]) -> Sentiment:
        probs = self.predict_proba(feats)
        best = max(probs, key=probs.get)
        return Sentiment(best)

    def predict_positive_prob(self, feats: dict[str, int] | list[str]) -> float:
        return self.predict_proba(feats)[Sentiment.POSITIVE.value]

    # ------------------------------------------------------------------ #
    # 持久化
    # ------------------------------------------------------------------ #
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "n_docs": self.n_docs,
            "class_prior": self.class_prior,
            "class_token_totals": self.class_token_totals,
            "word_counts": {c: dict(v) for c, v in self.word_counts.items()},
            "vocabulary_size": len(self.vocabulary),
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "NaiveBayesClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(alpha=payload.get("alpha", 1.0))
        labels_pos = [Sentiment.POSITIVE] * payload.get("n_docs", 0)
        # 直接重建内部统计量（避免二次遍历训练集）
        model.word_counts = {c: Counter(v) for c, v in payload["word_counts"].items()}
        model.class_token_totals = payload["class_token_totals"]
        model.class_prior = payload["class_prior"]
        model.n_docs = payload.get("n_docs", 0)
        model.vocabulary = set().union(*[set(v) for v in payload["word_counts"].values()]) if payload["word_counts"] else set()
        model._log_prior = {c: math.log(max(p, 1e-12)) for c, p in model.class_prior.items()}
        v_size = max(len(model.vocabulary), 1)
        model._log_likelihood, model._default_log = {}, {}
        for c in (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value):
            denom = model.class_token_totals.get(c, 0) + model.alpha * v_size
            model._log_likelihood[c] = {w: math.log((cnt + model.alpha) / denom) for w, cnt in model.word_counts.get(c, {}).items()}
            model._default_log[c] = math.log(model.alpha / denom) if denom else math.log(1e-12)
        model._trained = True
        del labels_pos
        return model

    # ------------------------------------------------------------------ #
    def top_features(
        self, n: int = 10, candidates: set[str] | None = None
    ) -> dict[str, list[tuple[str, float]]]:
        """输出对两个类别贡献最大的特征（用于实验分析与结果展示）。

        candidates: 只在这些特征中挑选（例如仅展示情感词典中的词），
                    便于图表可读、结论可解释。
        """
        result: dict[str, list[tuple[str, float]]] = {}
        for c in (Sentiment.POSITIVE.value, Sentiment.NEGATIVE.value):
            loglik = self._log_likelihood[c]
            other = Sentiment.NEGATIVE.value if c == Sentiment.POSITIVE.value else Sentiment.POSITIVE.value
            other_loglik = self._log_likelihood[other]
            diff = [
                (w, v - other_loglik.get(w, self._default_log[other]))
                for w, v in loglik.items()
                if candidates is None or w in candidates
            ]
            diff.sort(key=lambda x: x[1], reverse=True)
            result[c] = [(w, round(d, 3)) for w, d in diff[:n]]
        return result
