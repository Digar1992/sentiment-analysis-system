"""全局配置：集中管理路径与超参数，避免硬编码散落各处。"""
from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATA_FILE = DATA_DIR / "reviews.csv"
MODEL_FILE = MODEL_DIR / "nb_model.json"

# 数据划分与模型超参数
TEST_SIZE = 0.2
VALID_SIZE = 0.15
RANDOM_SEED = 42
ALPHA = 1.0
WEIGHT_NB = 1.0
WEIGHT_RULE = 0.15
CROSS_VALIDATION_K = 5

SUPPORTED_ENCODINGS = ("utf-8-sig", "utf-8", "gbk", "gb18030")
