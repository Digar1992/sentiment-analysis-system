# 文本情感分析系统（词典规则 + 朴素贝叶斯融合）

《软件开发技术基础》综合实验项目：一个完整的中文影评情感分析应用，覆盖**数据输入 → 核心算法 → 结果展示**全流程，采用面向对象分层架构，核心算法（中文分词、朴素贝叶斯、情感打分、融合决策、评估指标、K 折交叉验证）全部自行实现，不依赖 sklearn / jieba。

- 学号：2680201200845　姓名：林敏军
- 运行环境：Windows 11 + Python 3.13.16 + VSCode
- 代码仓库：`https://github.com/<your-account>/sentiment-analysis-system`（上传后替换）

## 1. 功能一览

| 模块 | 类 | 职责 |
| --- | --- | --- |
| 数据输入 | `DataReader` | 自动识别 UTF-8/GBK 编码，读取 CSV/TXT，字段名自适应，返回 `Review` 对象列表 |
| 文本预处理 | `ChineseTokenizer` | 全角归一化、正向最大匹配分词、字符 1/2-gram 特征 |
| 核心算法 A | `RuleBasedAnalyzer` | 情感词典 + 否定词 + 程度副词 + 转折加权的情感打分 |
| 核心算法 B | `NaiveBayesClassifier` | 多项式朴素贝叶斯（拉普拉斯平滑、对数空间计算、JSON 持久化） |
| 融合决策 | `SentimentAnalyzer` | 对数几率加权融合，融合权重在验证集上网格搜索 |
| 评估 | `Evaluator` | 混淆矩阵、准确率/精确率/召回率/F1、宏平均、K 折交叉验证 |
| 结果展示 | `ResultExporter` / `Visualizer` | CSV/JSON/TXT/Markdown 导出 + 5 类统计图表 |

## 2. 目录结构

```
├── main.py                 # 命令行入口（prepare / train / predict / demo）
├── config.py               # 路径与超参数集中配置
├── src/
│   ├── models.py           # Review / Sentiment / PredictionResult 数据模型
│   ├── data_reader.py      # 数据输入模块
│   ├── tokenizer.py        # 分词与特征构建
│   ├── lexicon.py          # 情感词典 / 否定词 / 程度副词 / 停用词
│   ├── rule_analyzer.py    # 词典规则模型
│   ├── naive_bayes.py      # 朴素贝叶斯模型（自实现）
│   ├── ensemble.py         # 融合分析引擎
│   ├── evaluator.py        # 评估指标
│   ├── exporter.py         # 结果导出
│   └── visualizer.py       # 图表生成
├── data/
│   ├── reviews.csv         # 影评语料（2400 条，含标签）
│   └── demo.txt            # 批量预测演示文本
├── tools/
│   ├── generate_dataset.py  # 语料生成脚本（可复现）
│   └── build_report.py      # 实验报告生成脚本
├── tests/                  # 50 个单元测试 / 集成测试用例
├── models/                 # 训练产物（nb_model.json）
├── output/                 # 预测明细、指标摘要、图表
└── docs/                   # 实验报告与截图
```

## 3. 快速开始

```bash
# 1) 安装依赖（仅需 numpy / matplotlib；Windows 自带字体用于图表中文）
pip install -r requirements.txt

# 2) 生成数据集（已提供 data/reviews.csv，可跳过；重新生成保证可复现）
python tools/generate_dataset.py --n 2400 --seed 42

# 3) 训练 + 评估 + 生成图表与结果文件
python main.py train

# 4) 单条预测
python main.py predict --text "剧情紧凑，演员表演自然，强烈推荐"

# 5) 批量预测
python main.py predict --file data/demo.txt

# 6) 运行单元测试
python -m unittest discover -s tests -v
```

## 4. 算法要点

**多项式朴素贝叶斯**（自实现）

\[
P(c\mid x)\propto P(c)\prod_{i=1}^{n}P(t_i\mid c)^{count_i},\qquad
P(t\mid c)=\frac{count(t,c)+\alpha}{\sum_{t'}count(t',c)+\alpha|V|}
\]

- 特征为分词结果（词典词 + 字符 2-gram），用 `Counter` 稀疏计数；
- 全部在对数空间累加，避免下溢；未知词走平滑后的默认概率；
- \(\alpha=1.0\) 拉普拉斯平滑。

**词典规则模型**

\[
score=\sum_{w\in W}polarity(w)\cdot degree(w)\cdot(-1)^{negation(w)}
\]

转折句（虽然…但是…）中，转折前子句权重 0.6、转折后 1.8，体现“转折后才是真实态度”。

**融合决策**

\[
z=w_{nb}\cdot\log\frac{p_{nb}}{1-p_{nb}}+w_{rule}\cdot score,\qquad p=\sigma(z)
\]

\((w_{nb},w_{rule})\) 在验证集（训练集的 15%）上二维网格搜索确定，测试集完全不参与调参。

## 5. 实验结果（测试集 479 条）

| 模型 | 准确率 |
| --- | --- |
| 词典规则模型 | 75.16% |
| 朴素贝叶斯模型 | 87.68% |
| **融合模型（本系统）** | **88.31%** |

宏平均 F1 = 0.8830；5 折交叉验证平均准确率 88.17%，标准差 0.0065。详细分析见 `docs/实验报告.docx`。

## 6. 版本管理

```bash
git init
git add .
git commit -m "feat: 文本情感分析系统 v1.0（数据读取/规则+贝叶斯融合/评估/导出/测试）"
```

## 7. 说明

- 语料由 `tools/generate_dataset.py` 按语块组合生成，可完全复现（固定随机种子），并刻意包含转折、否定、程度副词与约 6% 的标注噪声，用于检验算法的鲁棒性；
- 若替换为真实影评语料（如豆瓣影评），只需保持 `text,label` 两列即可直接训练，代码无需改动。
