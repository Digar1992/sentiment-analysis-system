- 学号：2680201200845
- 姓名：林敏军

# 文本情感分析系统
本系统是一个面向中文影评的情感分析应用，输入一条或一批评论文本，输出“正向/负向”情感判定、判定置信度以及命中情感关键词，并可对整批数据给出准确率、精确率、召回率、F1值与混淆矩阵等评估结果。

## 1. 系统功能

| 模块 | 类 | 职责 |
| --- | --- | --- |
| 数据输入 | `DataReader` | 自动识别 UTF-8/GBK 编码，读取 CSV/TXT，字段名自适应，返回`Review`对象列表 |
| 文本预处理 | `ChineseTokenizer` | 全角归一化、正向最大匹配分词、字符1/2-gram特征 |
| 核心算法 A | `RuleBasedAnalyzer` | 情感词典 + 否定词 + 程度副词 + 转折加权的情感打分 |
| 核心算法 B | `NaiveBayesClassifier` | 多项式朴素贝叶斯 |
| 融合决策 | `SentimentAnalyzer` | 对数几率加权融合，融合权重在验证集上网格搜索 |
| 评估 | `Evaluator` | 混淆矩阵、准确率/精确率/召回率/F1、宏平均、K折交叉验证 |
| 结果展示 | `ResultExporter` / `Visualizer` | CSV/JSON/TXT/Markdown导出 |

## 2. 目录结构

```
├── main.py                 # 命令行入口
├── config.py               # 路径与超参数集中配置
├── src/
│   ├── models.py           # Review/Sentiment/PredictionResult数据模型
│   ├── data_reader.py      # 数据输入模块
│   ├── tokenizer.py        # 分词与特征构建
│   ├── lexicon.py          # 情感词典/否定词/程度副词/停用词
│   ├── rule_analyzer.py    # 词典规则模型
│   ├── naive_bayes.py      # 朴素贝叶斯模型
│   ├── ensemble.py         # 融合分析引擎
│   ├── evaluator.py        # 评估指标
│   ├── exporter.py         # 结果导出
│   └── visualizer.py       # 图表生成
├── data/
│   ├── reviews.csv         # 影评语料
│   └── demo.txt            # 批量预测演示文本
├── tools/
│   ├── generate_dataset.py  # 语料生成脚本
│   └── build_report.py      # 实验报告生成脚本
├── tests/                  # 50 个单元测试 / 集成测试用例
├── models/                 # 训练产物
├── output/                 # 预测明细、指标摘要、图表
└── docs/                   # 实验报告与截图
```
