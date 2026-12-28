"""数据模型定义：评论对象、情感标签、预测结果。

设计说明：
    - Review / PredictionResult 均使用 dataclass 封装数据属性，
      对外只暴露必要的操作方法（to_dict / __post_init__ 校验），
      体现“高内聚、低耦合”的面向对象设计原则。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class Sentiment(Enum):
    """情感类别枚举，取值固定为正向 / 负向两类。"""

    POSITIVE = "positive"
    NEGATIVE = "negative"

    @classmethod
    def from_text(cls, text: str) -> "Sentiment":
        """把数据文件中的标签文本归一化为枚举值。

        支持 positive/neg/1/好评 等多种写法，避免数据源格式差异导致解析失败。
        """
        key = (text or "").strip().lower()
        positive_alias = {"positive", "pos", "1", "p", "好评", "正向", "积极", "正面"}
        negative_alias = {"negative", "neg", "0", "-1", "n", "差评", "负向", "消极", "负面"}
        if key in positive_alias:
            return cls.POSITIVE
        if key in negative_alias:
            return cls.NEGATIVE
        raise ValueError(f"无法识别的标签：{text!r}")

    @property
    def cn_name(self) -> str:
        return "正向" if self is Sentiment.POSITIVE else "负向"


@dataclass
class Review:
    """一条待分析的评论文本。

    属性：
        review_id: 评论唯一编号
        text:      评论正文
        label:     人工标注标签（无标注时为 None，用于预测场景）
        source:    数据来源描述
    """

    review_id: str
    text: str
    label: Sentiment | None = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        self.text = (self.text or "").strip()
        if not self.text:
            raise ValueError("评论文本不能为空")

    @property
    def length(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["label"] = self.label.value if self.label else None
        return data


@dataclass
class PredictionResult:
    """单条评论的预测结果，包含可解释的中间量。

    属性：
        review:      原始评论
        predicted:   最终预测标签
        nb_prob:     朴素贝叶斯给出的正类概率
        rule_score:  规则词典法的情感得分
        fused_prob:  融合后的正类概率
        key_words:   命中的情感关键词（用于结果解释与展示）
    """

    review: Review
    predicted: Sentiment
    nb_prob: float
    rule_score: float
    fused_prob: float
    key_words: list[str] = field(default_factory=list)

    @property
    def confidence(self) -> float:
        """模型对当前预测的置信度（0.5 ~ 1.0）。"""
        p = self.fused_prob
        return p if self.predicted is Sentiment.POSITIVE else 1.0 - p

    @property
    def is_correct(self) -> bool | None:
        if self.review.label is None:
            return None
        return self.predicted is self.review.label

    def to_row(self) -> dict[str, Any]:
        """转为可直接写入 CSV 的扁平字典。"""
        return {
            "review_id": self.review.review_id,
            "text": self.review.text,
            "label": self.review.label.value if self.review.label else "",
            "predicted": self.predicted.value,
            "confidence": round(self.confidence, 4),
            "nb_prob": round(self.nb_prob, 4),
            "rule_score": round(self.rule_score, 4),
            "key_words": "|".join(self.key_words),
            "is_correct": self.is_correct,
        }
