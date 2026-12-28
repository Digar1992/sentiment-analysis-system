"""数据读取模块（对应实验要求中的“数据输入模块”）。

DataReader 负责：
    1. 自动探测文件编码（UTF-8 / UTF-8-BOM / GBK），避免中文乱码；
    2. 读取 CSV / TXT 两种格式；
    3. 字段名自适应（text / content / review / 评论 / 内容），
       标签列可选（预测场景可以没有 label）；
    4. 返回 Review 对象列表（列表 + 对象的结构，便于顺序遍历与索引）。
"""
from __future__ import annotations

import csv
import io
import os
from dataclasses import dataclass, field
from pathlib import Path

from .models import Review, Sentiment

TEXT_FIELDS = ("text", "content", "review", "comment", "sentence", "评论", "内容", "文本")
LABEL_FIELDS = ("label", "sentiment", "polarity", "y", "标签", "情感")
ID_FIELDS = ("id", "review_id", "index", "编号")


@dataclass
class DataReader:
    """评论数据读取器。"""

    encoding_candidates: tuple[str, ...] = ("utf-8-sig", "utf-8", "gbk", "gb18030")
    encoding: str = ""
    skipped_lines: int = 0
    _label_map: dict[str, Sentiment] = field(default_factory=dict, init=False)

    # ------------------------------------------------------------------ #
    # 编码探测
    # ------------------------------------------------------------------ #
    def detect_encoding(self, path: str | Path) -> str:
        raw = Path(path).read_bytes()
        for enc in self.encoding_candidates:
            try:
                raw.decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError("unknown", b"", 0, 1, f"无法识别文件编码：{path}")

    # ------------------------------------------------------------------ #
    # 字段解析
    # ------------------------------------------------------------------ #
    @staticmethod
    def _pick(header: list[str], candidates: tuple[str, ...]) -> int | None:
        lowered = [h.strip().lower() for h in header]
        for name in candidates:
            if name in lowered:
                return lowered.index(name)
        return None

    def _build_review(self, row: dict[str, str], idx: int, source: str) -> Review:
        text = row.get("_text", "").strip()
        raw_label = row.get("_label", "").strip()
        review_id = row.get("_id", "").strip() or f"{Path(source).stem}-{idx:05d}"
        label = None
        if raw_label:
            try:
                label = Sentiment.from_text(raw_label)
            except ValueError:
                label = None  # 无法识别的标签按“未标注”处理
        return Review(review_id=review_id, text=text, label=label, source=source)

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def read(self, path: str | Path) -> list[Review]:
        """按扩展名自动选择读取方式。"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"数据文件不存在：{path}")
        suffix = path.suffix.lower()
        if suffix in (".csv", ".tsv"):
            return self.read_csv(path)
        if suffix in (".txt", ".text"):
            return self.read_txt(path)
        raise ValueError(f"暂不支持的数据格式：{suffix}")

    def read_csv(self, path: str | Path) -> list[Review]:
        path = Path(path)
        self.encoding = self.detect_encoding(path)
        self.skipped_lines = 0
        reviews: list[Review] = []
        with open(path, "r", encoding=self.encoding, newline="") as fp:
            reader = csv.reader(fp)
            header = next(reader, None)
            if header is None:
                return reviews
            text_idx = self._pick(header, TEXT_FIELDS)
            if text_idx is None:  # 无表头：按“第一列文本、第二列标签”解析
                header_row = header
                rows = [header_row] + list(reader)
                text_idx, label_idx, id_idx = 0, (1 if len(header_row) > 1 else None), None
            else:
                rows = list(reader)
                label_idx = self._pick(header, LABEL_FIELDS)
                id_idx = self._pick(header, ID_FIELDS)

            for idx, row in enumerate(rows):
                if not row:
                    self.skipped_lines += 1
                    continue
                get = lambda i: row[i] if i is not None and i < len(row) else ""
                record = {"_text": get(text_idx), "_label": get(label_idx), "_id": get(id_idx)}
                try:
                    reviews.append(self._build_review(record, idx, str(path)))
                except ValueError:
                    self.skipped_lines += 1
        return reviews

    def read_txt(self, path: str | Path) -> list[Review]:
        """TXT 读取：每行一条，支持“文本\\t标签”或“文本”两种格式。"""
        path = Path(path)
        self.encoding = self.detect_encoding(path)
        self.skipped_lines = 0
        reviews: list[Review] = []
        raw = Path(path).read_text(encoding=self.encoding)
        for idx, line in enumerate(io.StringIO(raw)):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            record = {"_text": parts[0], "_label": parts[1] if len(parts) > 1 else "", "_id": ""}
            try:
                reviews.append(self._build_review(record, idx, str(path)))
            except ValueError:
                self.skipped_lines += 1
        return reviews

    # ------------------------------------------------------------------ #
    # 统计
    # ------------------------------------------------------------------ #
    @staticmethod
    def statistics(reviews: list[Review]) -> dict[str, object]:
        """返回数据集概况：样本数、类别分布、平均长度。"""
        dist = {"positive": 0, "negative": 0, "unlabeled": 0}
        lengths = []
        for r in reviews:
            if r.label is None:
                dist["unlabeled"] += 1
            else:
                dist[r.label.value] += 1
            lengths.append(r.length)
        return {
            "total": len(reviews),
            "distribution": dist,
            "avg_length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
            "encoding": "",
        }
