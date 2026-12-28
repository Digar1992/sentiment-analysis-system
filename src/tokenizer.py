"""中文分词与特征构建模块。

不依赖第三方分词库（如 jieba），自行实现两套分词能力：
    1. 词典正向最大匹配（Forward Maximum Matching）：基于情感词典构建词表，
       用于把长情感词（如“超出预期”“浪费时间”）完整切出来；
    2. 字符 n-gram 切分：在未登录片段上生成 1-gram / 2-gram，
       解决中文无空格分词与生僻表达的问题。

两种结果统一作为特征，交给朴素贝叶斯分类器使用。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .lexicon import SENTIMENT_WORDS, STOPWORDS


def normalize(text: str) -> str:
    """文本归一化：全角转半角、英文小写、合并空白、去首尾空格。"""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@dataclass
class ChineseTokenizer:
    """中文分词器。

    max_word_len: 词典匹配时允许的最大词长，由词表自动推断
    use_bigram:   是否同时输出字符 2-gram 特征
    """

    extra_words: set[str] = field(default_factory=set)
    use_bigram: bool = True
    max_word_len: int = 1
    _vocab: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        words = set(SENTIMENT_WORDS) | set(self.extra_words)
        self._vocab = {w for w in words if w}
        self.max_word_len = max((len(w) for w in self._vocab), default=1)

    # ------------------------------------------------------------------ #
    # 正向最大匹配
    # ------------------------------------------------------------------ #
    def max_match(self, text: str) -> list[str]:
        """对连续汉字片段执行正向最大匹配分词。"""
        tokens: list[str] = []
        i, n = 0, len(text)
        while i < n:
            matched = ""
            # 从最长词长开始尝试匹配
            for size in range(min(self.max_word_len, n - i), 0, -1):
                piece = text[i : i + size]
                if piece in self._vocab:
                    matched = piece
                    break
            if matched:
                tokens.append(matched)
                i += len(matched)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    # ------------------------------------------------------------------ #
    # 字符 n-gram
    # ------------------------------------------------------------------ #
    @staticmethod
    def char_ngrams(text: str, n: int = 2) -> list[str]:
        chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
        if len(chars) < n:
            return []
        return ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]

    def tokenize(self, text: str) -> list[str]:
        """把原始文本转成特征 token 列表。"""
        text = normalize(text)
        if not text:
            return []

        tokens: list[str] = []
        for segment in re.findall(r"[\u4e00-\u9fff]+|[a-z]+|\d+", text):
            if segment[0].isascii():
                tokens.append(f"L:{segment}")
                continue
            for word in self.max_match(segment):
                if word in STOPWORDS and len(word) == 1:
                    continue
                tokens.append(word)
            if self.use_bigram:
                tokens.extend(f"B:{g}" for g in self.char_ngrams(segment, 2))
        return tokens

    def sentence_split(self, text: str) -> list[str]:
        """按标点切分子句，供规则模型做窗口内极性判断。"""
        parts = re.split(r"[，。！？；,.!?;~\s]+", normalize(text))
        return [p for p in parts if p.strip()]
