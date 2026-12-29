"""数据读取模块单元测试：编码自适应、字段自适应、异常行处理。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_reader import DataReader
from src.models import Sentiment


class TestDataReader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.reader = DataReader()

    def tearDown(self):
        self.tmp.cleanup()

    def _write(self, name: str, content: str, encoding: str) -> Path:
        path = self.dir / name
        path.write_text(content, encoding=encoding)
        return path

    def test_read_utf8_bom_csv(self):
        path = self._write("a.csv", "id,text,label\n1,剧情很紧凑,positive\n2,节奏太拖沓,negative\n", "utf-8-sig")
        reviews = self.reader.read(path)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[0].label, Sentiment.POSITIVE)
        self.assertEqual(reviews[0].text, "剧情很紧凑")
        self.assertEqual(self.reader.encoding, "utf-8-sig")

    def test_read_gbk_csv_auto_detect(self):
        path = self._write("b.csv", "text,label\n很感人,positive\n非常尴尬,negative\n", "gbk")
        reviews = self.reader.read(path)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[0].text, "很感人")
        self.assertIn(self.reader.encoding, ("gbk", "gb18030"))

    def test_field_alias_and_alias_label(self):
        path = self._write("c.csv", "编号,内容,情感\nA01,值回票价,好评\nA02,浪费两个小时,差评\n", "utf-8")
        reviews = self.reader.read(path)
        self.assertEqual([r.text for r in reviews], ["值回票价", "浪费两个小时"])
        self.assertEqual(reviews[1].label, Sentiment.NEGATIVE)

    def test_txt_file_with_tab_label(self):
        path = self._write("d.txt", "剧情紧凑\tpositive\n台词生硬\tnegative\n", "utf-8")
        reviews = self.reader.read(path)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews[1].label, Sentiment.NEGATIVE)

    def test_blank_and_invalid_rows_skipped(self):
        path = self._write("e.csv", "text,label\n\n,positive\n正常评论,positive\n", "utf-8")
        reviews = self.reader.read(path)
        self.assertEqual(len(reviews), 1)
        self.assertGreaterEqual(self.reader.skipped_lines, 1)

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            self.reader.read(self.dir / "not_exist.csv")

    def test_statistics(self):
        path = self._write("f.csv", "text,label\n好看,positive\n难看,negative\n还不错,positive\n", "utf-8")
        stats = DataReader.statistics(self.reader.read(path))
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["distribution"]["positive"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
