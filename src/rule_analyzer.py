"""基于情感词典的规则模型（可解释的基线方法）。

算法思路（窗口加权的极性累加）：
    1. 按标点把评论切分为若干子句；
    2. 在每个子句中用最大匹配找出所有情感词；
    3. 对每个情感词向前看 4 个字符的窗口：
         - 窗口内出现否定词 -> 极性翻转（取反）
         - 窗口内出现程度副词 -> 强度乘以系数
         - 窗口内出现感叹号 / “太”等 -> 轻微加强
    4. 子句得分累加；出现“但是/不过/然而”等转折词时，
       后半个子句的权重提高到 1.3（转折后往往是真实态度）；
    5. 总分 > 阈值判为正向，< -阈值 判为负向，阈值取 0.35。

规则模型的可解释性强（能输出命中的情感词），但依赖词典覆盖度，
因此后续与统计模型融合使用。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .lexicon import DEGREE_WORDS, NEGATION_WORDS, SENTIMENT_WORDS
from .tokenizer import ChineseTokenizer, normalize

CONTRAST_WORDS = ("但是", "但", "不过", "然而", "可是", "却", "只是")
EXCLAMATION = ("！", "!", "太", "真")


@dataclass
class RuleBasedAnalyzer:
    """词典规则情感分析器。"""

    threshold: float = 0.35
    window: int = 4
    lexicon: dict[str, float] = field(default_factory=lambda: dict(SENTIMENT_WORDS))
    _max_len: int = field(default=1, init=False)

    def __post_init__(self) -> None:
        self._max_len = max(len(w) for w in self.lexicon)

    # ------------------------------------------------------------------ #
    def _match_sentiment_words(self, clause: str) -> list[tuple[int, str, float]]:
        """在子句中找出所有情感词，返回 (位置, 词, 基础强度)。"""
        hits: list[tuple[int, str, float]] = []
        i, n = 0, len(clause)
        while i < n:
            found = None
            for size in range(min(self._max_len, n - i), 0, -1):
                piece = clause[i : i + size]
                if piece in self.lexicon:
                    found = (piece, self.lexicon[piece])
                    break
            if found:
                hits.append((i, found[0], found[1]))
                i += len(found[0])
            else:
                i += 1
        return hits

    def _context_weight(self, clause: str, pos: int) -> tuple[float, bool]:
        """计算某情感词前向窗口的修饰系数，返回 (系数, 是否被否定)。

        否定词可能叠加（“并不是不精彩” = 双重否定 -> 正向），因此统计窗口内
        否定词出现次数，奇数次取反、偶数次不取反。
        """
        left = clause[max(0, pos - self.window) : pos]
        factor = 1.0
        for word, coef in DEGREE_WORDS.items():
            if word in left:
                factor *= coef
        # 长否定词优先匹配，避免“一点也不”被拆成“不”而漏计
        negation_count = 0
        remaining = left
        for word in sorted(NEGATION_WORDS, key=len, reverse=True):
            while word in remaining:
                negation_count += 1
                remaining = remaining.replace(word, "", 1)
        negated = negation_count % 2 == 1
        for mark in EXCLAMATION:
            if mark in left:
                factor *= 1.15
        return min(factor, 2.6), negated

    def clause_score(self, clause: str) -> tuple[float, list[str]]:
        score, words = 0.0, []
        for pos, word, base in self._match_sentiment_words(clause):
            factor, negated = self._context_weight(clause, pos)
            contribution = base * factor
            if negated:
                contribution = -contribution * 0.9  # 否定后极性翻转，强度略衰减
            score += contribution
            words.append(("!" if negated else "") + word)
        return score, words

    def analyze(self, text: str) -> tuple[float, list[str], float]:
        """返回 (情感总分, 命中词列表, 归一化到 0~1 的正向概率)。"""
        text = normalize(text)
        if not text:
            return 0.0, [], 0.5

        clauses = [c for c in re.split(r"[，。！？；,.!?;]+", text) if c.strip()]
        if not clauses:
            return 0.0, [], 0.5

        # 转折结构：转折前的铺垫权重降为 0.6，转折后的真实态度权重升到 1.8
        contrast_idx = next(
            (i for i, c in enumerate(clauses) if any(w in c for w in CONTRAST_WORDS)), None
        )
        if contrast_idx is None:
            weights = [1.0] * len(clauses)
        else:
            weights = [0.6 if i < contrast_idx else 1.8 for i in range(len(clauses))]

        total, hit_words = 0.0, []
        for clause, weight in zip(clauses, weights):
            s, words = self.clause_score(clause)
            total += s * weight
            hit_words.extend(words)
        probability = 1.0 / (1.0 + pow(2.718281828, -total / 2.0))  # sigmoid 压缩到 0~1
        return round(total, 4), hit_words, round(probability, 4)

    def predict(self, text: str) -> str:
        total, _, _ = self.analyze(text)
        if total > self.threshold:
            return "positive"
        if total < -self.threshold:
            return "negative"
        return "positive" if total >= 0 else "negative"

    # 便于批量调用
    def batch_analyze(self, texts: list[str]) -> list[tuple[float, list[str], float]]:
        return [self.analyze(t) for t in texts]

    @staticmethod
    def build_tokenizer() -> ChineseTokenizer:
        return ChineseTokenizer()
