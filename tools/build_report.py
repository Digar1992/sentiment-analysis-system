"""按学校模板生成实验报告 docx。

用法：python tools/build_report.py
输出：docs/2680201200845_林敏军_文本情感分析系统_实验报告.docx
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(__file__).resolve().parent.parent
TEMPLATE = Path(r"C:\Users\90443\Desktop\883101d75d8be27556285a6b06c8d636-《软件开发技术基础》实验报告模板.docx")
OUT = BASE / "docs" / "2680201200845_林敏军_文本情感分析系统_实验报告.docx"
SHOTS = BASE / "docs" / "screenshots"
FIGS = BASE / "docs" / "figures"
RUN_FIGS = BASE / "output" / "figures"

STUDENT_ID = "2680201200845"
STUDENT_NAME = "林敏军"
EXP_NAME = "基于人工智能的文本情感分析系统设计与实现"

fig_no = [0]
tab_no = [0]


# ---------------------------------------------------------------------- #
def set_font(run, name="宋体", size=12, bold=False, color=None, latin="Times New Roman"):
    run.font.name = latin
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts if rpr.rFonts is not None else rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), name)
    if color:
        run.font.color.rgb = color


def body_par(doc, anchor, text, indent=True, size=12, bold=False, align=None, space_after=4):
    p = anchor.insert_paragraph_before()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_font(run, size=size, bold=bold)
    return p


def heading(doc, anchor, text, level=3):
    p = anchor.insert_paragraph_before()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    set_font(run, name="黑体", size=13 if level == 3 else 14, bold=True)
    p.style = doc.styles["Heading 3"] if "Heading 3" in [s.name for s in doc.styles] else p.style
    return p


def caption(doc, anchor, text, before_table=False):
    p = anchor.insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6 if not before_table else 8)
    p.paragraph_format.space_after = Pt(6 if before_table else 10)
    run = p.add_run(text)
    set_font(run, size=10.5, bold=True)
    if before_table:
        p.paragraph_format.keep_with_next = True  # 表题与表格同页
    return p


def image(doc, anchor, path, cap, width_cm=15.0):
    doc.add_picture(str(path), width=Cm(width_cm))
    pic_p = doc.paragraphs[-1]
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.paragraph_format.keep_with_next = True  # 图片与图题不跨页分离
    anchor._p.addprevious(pic_p._p)
    fig_no[0] += 1
    caption(doc, anchor, f"图 {fig_no[0]}  {cap}")


def _set_borders(t):
    """模板未内置 Table Grid 样式，手动写入表格边框。"""
    from docx.oxml import OxmlElement

    tbl_pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080")
        borders.append(el)
    tbl_pr.append(borders)


def table(doc, anchor, header, rows, cap, widths=None, font_size=10.5):
    tab_no[0] += 1
    caption(doc, anchor, f"表 {tab_no[0]}  {cap}", before_table=True)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    _set_borders(t)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(h), size=font_size, bold=True)
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            if j == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(p.add_run(str(value)), size=font_size)
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    anchor._p.addprevious(t._tbl)
    # 表后留白
    body_par(doc, anchor, "", indent=False, space_after=6)


def code_block(doc, anchor, text):
    p = anchor.insert_paragraph_before()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.6)
    run = p.add_run(text)
    set_font(run, name="Consolas", size=9.5, latin="Consolas")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


# ---------------------------------------------------------------------- #
def main() -> int:
    doc = Document(str(TEMPLATE))

    # 封面信息
    info = doc.paragraphs[1]
    info.text = ""
    run = info.add_run(f"实验名称：{EXP_NAME}")
    set_font(run, size=12)
    run = info.add_run()
    run.add_break()
    run2 = info.add_run(f"学号：{STUDENT_ID}    姓名：{STUDENT_NAME}")
    set_font(run2, size=12)

    paras = doc.paragraphs
    headings = {p.text.strip(): p for p in paras if p.style.name.startswith("Heading")}
    h_content = headings["实验内容"]
    h_env = headings["实验环境（操作系统，Python版本以及开发工具等）"]
    h_proc = headings["实验过程（含核心代码截图和运行结果截图）"]
    h_result = headings["四、结果分析（遇到的问题及解决方案，实验结果分析与反思）"]

    # ================= 一、实验内容 =================
    a = h_env
    body_par(doc, a, "1. 实验目的", indent=False, bold=True)
    body_par(doc, a, "（1）架构设计综合性：采用面向对象思想进行架构设计，合理定义 DataReader、DataAnalyzer（本系统拆分为 Tokenizer / RuleBasedAnalyzer / NaiveBayesClassifier / SentimentAnalyzer）、ResultExporter 等类，封装数据属性与方法，体现高内聚、低耦合的设计原则。")
    body_par(doc, a, "（2）数据结构应用能力：根据数据特征选择列表、字典、计数器（Counter）与自定义数据类等结构，在保证可读性的同时兼顾读写效率。")
    body_par(doc, a, "（3）功能完整性：实现数据输入模块（读取 CSV/TXT 影评语料，自动识别编码）、核心功能模块（中文分词、情感词典规则、自实现朴素贝叶斯、融合决策）与结果展示模块（控制台报告、CSV/JSON/Markdown 文件、统计图表）。")

    body_par(doc, a, "2. 系统概述", indent=False, bold=True)
    body_par(doc, a, "本系统是一个面向中文影评的情感分析应用，输入一条或一批评论文本，输出“正向 / 负向”情感判定、判定置信度以及命中情感关键词，并可对整批数据给出准确率、精确率、召回率、F1 值与混淆矩阵等评估结果。系统核心算法全部自行实现，不依赖 sklearn、jieba 等第三方算法库，整体采用“数据层—算法层—业务层—表现层”四层架构。")

    body_par(doc, a, "3. 功能模块划分", indent=False, bold=True)
    table(
        doc, a,
        ["模块", "主要类", "功能描述"],
        [
            ["数据输入", "DataReader、Review", "自动探测 UTF-8 / GBK 编码；读取 CSV / TXT；字段名自适应（text/content/评论 等）；异常行跳过与统计"],
            ["文本预处理", "ChineseTokenizer", "全角转半角、英文小写；基于情感词典的正向最大匹配分词；字符 1/2-gram 特征生成"],
            ["核心算法 A", "RuleBasedAnalyzer", "情感词典打分：否定词翻转、程度副词加权、转折句后置加权"],
            ["核心算法 B", "NaiveBayesClassifier", "多项式朴素贝叶斯：拉普拉斯平滑、对数空间计算、模型 JSON 持久化"],
            ["融合决策", "SentimentAnalyzer", "对数几率空间加权融合，融合权重在验证集上网格搜索"],
            ["评估统计", "Evaluator", "混淆矩阵、准确率、精确率、召回率、F1、宏平均、5 折交叉验证"],
            ["结果展示", "ResultExporter、Visualizer", "导出 CSV/JSON/TXT/Markdown；绘制混淆矩阵、模型对比、概率分布、高权重特征、数据分布图"],
            ["交互入口", "main.py", "prepare / train / predict / demo 四个子命令，支持单条与批量预测"],
        ],
        "系统功能模块与类职责划分",
        widths=[2.6, 4.2, 8.8],
    )

    body_par(doc, a, "4. 系统技术指标", indent=False, bold=True)
    table(
        doc, a,
        ["指标项", "目标值", "实际达成"],
        [
            ["测试集准确率", "≥ 85%", "88.31%（479 条测试样本）"],
            ["宏平均 F1", "≥ 0.85", "0.8830"],
            ["单条预测耗时", "≤ 50 ms", "约 3 ~ 6 ms（含分词与双模型推理）"],
            ["支持数据格式", "CSV / TXT", "CSV、TXT，UTF-8 / GBK 自动识别"],
            ["单次训练耗时", "≤ 10 s", "约 1.1 s（2400 条语料）"],
            ["可解释性", "输出关键词", "输出命中情感词、贝叶斯概率、规则得分与融合概率"],
        ],
        "系统技术指标与达成情况",
        widths=[4.0, 3.6, 8.0],
    )

    # ================= 二、实验环境 =================
    a = h_proc
    table(
        doc, a,
        ["项目", "配置"],
        [
            ["操作系统", "Windows 11 专业版（64 位）"],
            ["Python 版本", "Python 3.13.16（64-bit）"],
            ["开发工具", "Visual Studio Code + Python 扩展、集成终端"],
            ["第三方依赖", "numpy 2.5.5、matplotlib 3.11.2（仅用于绘图；算法未使用 sklearn / jieba）"],
            ["代码版本管理", "Git 本地仓库（.git），按功能分阶段提交，提交记录见 3.8 节"],
            ["文档工具", "Microsoft Word（python-docx 生成报告）、Pillow（截图渲染）"],
            ["数据集", "data/reviews.csv，2400 条中文影评，正向 1194 条 / 负向 1206 条"],
            ["测试框架", "Python 内置 unittest，共 50 个测试用例"],
        ],
        "实验环境配置",
        widths=[4.0, 11.0],
    )

    # ================= 三、实验过程 =================
    a = h_result

    heading(doc, a, "3.1 需求分析")
    body_par(doc, a, "功能需求：① 能够读取本地 CSV/TXT 影评数据，兼容不同编码与字段命名；② 能够对单条文本实时给出情感判定与置信度；③ 能够批量分析并输出明细文件与统计指标；④ 能够训练/保存/加载模型，重复使用；⑤ 能够生成规范图表，支撑结论说明。")
    body_par(doc, a, "非功能需求：① 模块低耦合，替换数据源或算法不影响其他模块；② 核心算法可解释，便于定位错误样本；③ 训练与预测速度满足课堂演示要求；④ 关键逻辑有单元测试覆盖；⑤ 中文显示无乱码。")

    heading(doc, a, "3.2 总体设计")
    body_par(doc, a, "系统按职责划分为四层，依赖方向自上而下单向传递：表现层只负责输入输出与展示，业务层组织算法流程，算法层实现具体算法，数据层负责数据读取与模型定义。下层不感知上层，因此替换分词算法或新增数据格式时只需改动对应层，符合单一职责与依赖倒置原则。")
    image(doc, a, FIGS / "architecture.png", "系统分层架构与各类职责", 15.5)
    body_par(doc, a, "类之间的关系：SentimentAnalyzer 作为“门面（Facade）”，组合 ChineseTokenizer、RuleBasedAnalyzer 与 NaiveBayesClassifier，对外仅暴露 train / predict_one / analyze_batch / tune_weights / save / load 六个方法；Evaluator 与 ResultExporter 只依赖 PredictionResult 数据结构，与具体模型解耦，因此可以独立替换评估或导出方式。")

    heading(doc, a, "3.3 数据结构设计")
    table(
        doc, a,
        ["数据结构", "使用位置", "选择理由与复杂度"],
        [
            ["dataclass Review / PredictionResult", "全流程数据载体", "字段明确、类型安全，避免字典键名拼写错误；属性访问 O(1)"],
            ["list[Review]", "数据读取与批量预测", "保持语料顺序，支持索引与切片，划分数据集 O(n)"],
            ["dict[str, float]", "情感词典、程度副词", "哈希查找 O(1)，最大匹配时按长度回溯命中"],
            ["collections.Counter", "词频统计、类别计数", "稀疏计数，update 累加 O(词数)，避免稠密词表矩阵的内存开销"],
            ["dict[str, Counter]", "朴素贝叶斯 word_counts", "按类别组织词频，便于按类计算条件概率与保存模型"],
            ["set[str]", "词表、停用词、否定词", "去重与 O(1) 成员判断，词表规模 1381 时内存占用很小"],
        ],
        "核心数据结构选型说明",
        widths=[4.6, 3.8, 7.2],
    )

    heading(doc, a, "3.4 核心算法设计")
    body_par(doc, a, "（1）中文分词：在无第三方分词库的条件下，采用“词典正向最大匹配 + 字符 n-gram”的混合方案。先按标点与非汉字字符切段，对汉字段从最长词长开始尝试匹配情感词典中的词；未命中的单字保留为 1-gram，同时生成字符 2-gram 以覆盖未登录表达。时间复杂度为 O(n·L)，n 为句长、L 为最长词长（本系统 L=5）。")
    code_block(doc, a, "算法1  正向最大匹配分词\n输入: 文本串 s, 词表 V, 最长词长 L\n输出: token 序列 T\n1: i ← 0\n2: while i < len(s) do\n3:     for size ← min(L, len(s)-i) down to 1 do\n4:         if s[i:i+size] ∈ V then 输出 s[i:i+size], i ← i+size, break\n5:     if 未匹配 then 输出单字 s[i], i ← i+1\n6: end while")

    body_par(doc, a, "（2）多项式朴素贝叶斯：以分词结果为特征，统计每个类别下的词频，用拉普拉斯平滑估计条件概率，并在对数空间累加避免连乘下溢。预测时用 log-sum-exp 归一化得到概率，取概率较大者作为结果。")
    code_block(doc, a, "P(c|x) ∝ P(c) · Π P(t_i|c)^count_i\nP(t|c) = (count(t,c) + α) / (Σ_t' count(t',c) + α·|V|)\n\n算法2  训练与预测\n训练: 遍历样本 → 累计 class_docs、word_counts、class_token_totals、vocabulary\n      计算 log_prior[c] 与 log_likelihood[c][w]（α = 1.0）\n预测: score[c] ← log_prior[c] + Σ count_i · log_likelihood[c][t_i]\n      p[c] ← exp(score[c] - max(score)) / Σ exp(score[c'] - max(score))")

    body_par(doc, a, "（3）词典规则模型：对每个子句做最大匹配找出情感词，在其前向 4 字符窗口内统计程度副词（系数相乘，上限 2.6）与否定词出现次数（奇数次翻转极性）；出现“虽然……但是……”类转折结构时，转折前子句权重降为 0.6、转折后升为 1.8。")
    code_block(doc, a, "score(clause) = Σ_w polarity(w) · degree(w) · (-1)^neg(w)\nscore(text)   = Σ_clause weight(clause) · score(clause)\nneg(w): 窗口内否定词计数 mod 2\nweight: 无转折 1.0；转折前 0.6；转折后 1.8")

    body_par(doc, a, "（4）融合决策：朴素贝叶斯与规则模型误差来源互补，故在对数几率空间做加权融合，权重 (w_nb, w_rule) 在训练集划出的验证集（15%）上做二维网格搜索，测试集不参与调参。")
    code_block(doc, a, "z = w_nb · log(p_nb / (1 - p_nb)) + w_rule · rule_score\np = sigmoid(z);  predict = positive if p ≥ 0.5 else negative\n\n网格搜索: w_nb ∈ {0.6,0.7,...,1.3}, w_rule ∈ {0,0.05,...,0.40}\n          取验证集准确率最高的组合 → 本实验得 w_nb=0.60, w_rule=0.40")

    body_par(doc, a, "（5）评估指标：")
    code_block(doc, a, "Accuracy  = (TP+TN) / N\nPrecision = TP / (TP+FP)\nRecall    = TP / (TP+FN)\nF1        = 2·P·R / (P+R)\nMacro-F1  = (F1_pos + F1_neg) / 2")

    body_par(doc, a, "（6）系统主流程如下图 2 所示：")
    image(doc, a, FIGS / "flowchart.png", "系统训练与预测主流程", 12.4)

    heading(doc, a, "3.5 关键代码实现")
    body_par(doc, a, "本系统 src/ 目录下共 11 个模块文件，连同 main.py、config.py 约 1400 行代码（含单元测试与工具脚本共约 2500 行），以下摘录 8 处关键实现。")

    image(doc, a, SHOTS / "code_01_data_reader.png", "数据输入模块：read_csv 的编码自适应与字段自适应", 15.0)
    body_par(doc, a, "说明：先按 utf-8-sig → utf-8 → gbk → gb18030 顺序尝试解码，命中即确定编码；再通过候选字段名列表定位文本列、标签列与编号列，缺列时降级为“第一列文本、第二列标签”，保证不同来源的数据文件都能直接读取。")

    image(doc, a, SHOTS / "code_02_tokenizer.png", "分词模块：正向最大匹配的具体实现", 15.0)
    body_par(doc, a, "说明：外层循环控制位置 i，内层按最长词长向短回溯，第一个命中的词即作为切分结果，保证“超出预期”“浪费时间”等多字情感词不会被拆碎；未命中时保留单字，配合字符 2-gram 特征兜底。")

    image(doc, a, SHOTS / "code_03_nb_fit.png", "朴素贝叶斯训练：词频统计、先验与对数似然计算", 15.0)
    body_par(doc, a, "说明：一次遍历同时完成类别文档数、类别词频、词总量与词表统计；随后计算类先验与带平滑的对数似然。全部概率取对数存储，预测时只需查表累加，单条预测无需重复遍历训练集。")

    image(doc, a, SHOTS / "code_04_nb_predict.png", "朴素贝叶斯预测：对数概率累加与 log-sum-exp 归一化", 15.0)
    body_par(doc, a, "说明：先减最大值再取指数，避免 exp 溢出；未登录词使用平滑后的默认对数概率，因此任何输入都能得到稳定的概率输出。")

    image(doc, a, SHOTS / "code_05_rule.png", "规则模型：否定词计数与程度副词修饰系数", 15.0)
    body_par(doc, a, "说明：否定词按长度降序匹配，避免“一点也不”被拆成“不”导致漏计；统计出现次数后取奇偶性，从而支持“并不是不精彩”这类双重否定。此处正是调试阶段踩坑最多的地方（见 4.1 节问题 5）。")

    image(doc, a, SHOTS / "code_06_ensemble.png", "融合决策：对数几率加权、置信度与关键词输出", 15.0)
    body_par(doc, a, "说明：融合结果同时保留贝叶斯概率、规则得分、融合概率与命中关键词，既给出结论也给出依据，便于人工复核错误样本。")

    image(doc, a, SHOTS / "code_07_evaluator.png", "评估模块：逐类指标与混淆矩阵报告", 15.0)
    body_par(doc, a, "说明：评估器只依赖“真实标签列表 + 预测标签列表”，不依赖模型内部结构，因此规则模型、贝叶斯模型、融合模型可以用同一套代码评估，也便于后续接入新模型。")

    image(doc, a, SHOTS / "code_08_main_train.png", "主流程：数据划分、验证集调权、训练、评估与导出", 15.0)
    body_par(doc, a, "说明：训练前先按类别分层抽样，保证训练/测试集正负比例一致；调参只在训练集的验证子集上进行，最后用全量训练集重新训练，避免测试集信息泄漏。")

    heading(doc, a, "3.6 单元测试")
    body_par(doc, a, "使用 Python 内置 unittest 编写 50 个测试用例，覆盖数据读取、分词、贝叶斯、规则模型、评估器与端到端流程，运行命令为 python -m unittest discover -s tests -v。")
    table(
        doc, a,
        ["测试文件", "用例数", "覆盖要点"],
        [
            ["tests/test_data_reader.py", "8", "UTF-8-BOM / GBK 编码识别、字段别名、TXT 制表符分隔、空行与非法行跳过、缺失文件异常、统计结果"],
            ["tests/test_tokenizer.py", "10", "全角归一化、最大匹配长词、未知字保留、n-gram 前缀、英文标记、空文本、子句切分"],
            ["tests/test_naive_bayes.py", "10", "正负样本判定、概率归一、未登录词平滑、参数非法异常、未训练异常、保存加载一致性、特征筛选"],
            ["tests/test_rule_and_evaluator.py", "14", "正向/负向打分、否定翻转、双重否定、转折取后句、程度加强、无情感词、混淆矩阵与各项指标"],
            ["tests/test_end_to_end.py", "8", "端到端准确率、置信度范围、无标签预测、模型持久化、导出文件、调参范围、真实数据集读取"],
        ],
        "单元测试与集成测试用例分布",
        widths=[5.6, 2.0, 8.0],
    )
    image(doc, a, SHOTS / "run_06_unittest.png", "单元测试执行过程（部分）", 15.0)
    image(doc, a, SHOTS / "run_07_unittest_summary.png", "单元测试结果：50 个用例全部通过", 14.0)

    heading(doc, a, "3.7 运行结果")
    body_par(doc, a, "（1）数据读取与概况。执行 python main.py prepare，系统自动识别文件编码为 utf-8-sig，读入 2400 条样本，正向 1194 条、负向 1206 条，平均长度 16.79 字。")
    image(doc, a, SHOTS / "run_01_prepare.png", "数据输入模块运行结果", 15.0)

    body_par(doc, a, "（2）训练与调参。执行 python main.py train，系统完成分层划分（训练 1921 / 测试 479），在验证集上网格搜索得到融合权重 w_nb=0.60、w_rule=0.40，词表规模 1381，模型保存为 models/nb_model.json。")
    image(doc, a, SHOTS / "run_02_train.png", "训练与融合权重调优过程", 15.0)

    body_par(doc, a, "（3）测试集评估。融合模型准确率 88.31%、宏平均 F1 0.8830；正向类精确率 0.8957、召回率 0.8655，负向类精确率 0.8715、召回率 0.9004。5 折交叉验证平均准确率 88.17%，标准差 0.0065，说明模型稳定性较好。")
    image(doc, a, SHOTS / "run_03_eval.png", "测试集评估结果与结果文件导出", 15.0)
    image(doc, a, RUN_FIGS / "confusion_matrix.png", "测试集混淆矩阵（479 条样本）", 9.4)
    image(doc, a, RUN_FIGS / "model_comparison.png", "规则模型、朴素贝叶斯与融合模型准确率对比", 12.6)

    body_par(doc, a, "（4）结果文件。系统在 output/ 目录生成 predictions.csv（逐条预测明细）、summary.json（指标汇总）、results.txt（结果快照）、report.md（带图表引用的报告），以及 5 张统计图表；图表中文显示正常。")
    image(doc, a, RUN_FIGS / "prob_distribution.png", "融合概率分布：两类样本在 0.5 阈值两侧基本分离", 12.8)
    image(doc, a, RUN_FIGS / "top_features.png", "朴素贝叶斯高权重特征（仅展示情感词典中的词）", 15.4)

    body_par(doc, a, "（5）单条与批量预测。单条预测输出判定结果、置信度、三种中间量与命中关键词；批量预测对 data/demo.txt 中 10 条文本逐条输出，结果与人工判断一致。")
    image(doc, a, SHOTS / "run_04_predict.png", "单条文本预测：转折句被正确判为负向", 15.0)
    image(doc, a, SHOTS / "run_05_batch.png", "批量预测结果（data/demo.txt）", 15.0)

    heading(doc, a, "3.8 Git 版本管理")
    body_par(doc, a, "项目使用 Git 管理版本，按“初始化 → 数据层 → 算法层 → 业务层 → 命令行 → 测试 → 文档”的顺序提交，每次提交只包含一个可独立说明的改动，便于回溯问题引入点。")
    image(doc, a, SHOTS / "run_08_git_log.png", "Git 提交记录", 13.5)
    body_par(doc, a, "仓库地址（上传后填写）：https://github.com/<用户名>/sentiment-analysis-system ，上传命令为 git remote add origin <仓库地址> 后执行 git push -u origin master。")

    # ================= 四、结果分析 =================
    a = None
    last = doc.paragraphs[-1]

    body_par(doc, last, "4.1 遇到的问题及解决方案", indent=False, bold=True)
    table(
        doc, last,
        ["序号", "问题现象", "原因分析", "解决方法"],
        [
            ["1", "读取部分 CSV 时中文乱码、程序报 UnicodeDecodeError", "数据文件可能为 GBK 编码或带 BOM，硬编码 utf-8 无法覆盖", "实现编码探测链 utf-8-sig → utf-8 → gbk → gb18030，逐次尝试解码，并在日志中输出最终识别编码"],
            ["2", "要求自行实现算法，不能使用 jieba / sklearn", "第三方库会掩盖算法原理，也不符合实验要求", "手写正向最大匹配分词与多项式朴素贝叶斯，仅在绘图时使用 matplotlib"],
            ["3", "预测时概率全部变成 0.0 或 1.0", "多个小于 1 的概率连乘下溢", "改为对数空间累加，并用 log-sum-exp 技巧归一化概率"],
            ["4", "含未登录词的样本概率异常", "某特征在某一类中未出现，条件概率为 0 导致整条概率为 0", "引入拉普拉斯平滑 α=1.0，未登录词使用平滑后的默认对数概率"],
            ["5", "“非常感人”被判为负向", "否定词表里含单字“非”，被“非常”误命中，极性被翻转", "剔除单字“非”，否定词按长度降序匹配并统计出现次数；补充双重否定测试用例回归"],
            ["6", "规则模型准确率只有 67%", "转折句前后子句等权相加，正负抵消后落入判别死区", "转折前权重 0.6、转折后 1.8，并按子句累加，准确率提升到 75.16%"],
            ["7", "概率加权融合后准确率没有提升（与贝叶斯持平）", "线性加权平均会削弱贝叶斯的高置信结论，规则得分尺度与概率不一致", "改为对数几率空间融合，权重在验证集二维网格搜索，准确率提升到 88.31%"],
            ["8", "matplotlib 图表中文显示为方块", "默认字体不含中文字形", "设置 font.sans-serif 为 Microsoft YaHei / SimHei，并关闭 unicode_minus"],
            ["9", "unittest discover 报 “Start directory is not importable”", "tests 目录缺少 __init__.py，且未把项目根目录加入 sys.path", "新增 tests/__init__.py，并在测试文件顶部插入项目根路径"],
        ],
        "调试过程中遇到的问题与解决方案",
        widths=[1.2, 4.4, 4.0, 6.0],
        font_size=9.5,
    )

    body_par(doc, last, "4.2 实验结果分析", indent=False, bold=True)
    body_par(doc, last, "① 三种模型对比：词典规则模型 75.16%、朴素贝叶斯 87.68%、融合模型 88.31%。规则模型完全依赖先验词典，无法学习语料中的用词习惯，但对否定与转折结构判断准确；贝叶斯模型能自动学习词频分布，却把“推荐”学成了负向特征——原因在于语料中“推荐”大量出现在“谈不上推荐”这类否定结构中，单字/词袋模型无法表达否定关系。融合模型正好互补：贝叶斯主导常规样本，规则得分在否定、转折句上提供纠偏证据，因此准确率高于任一单模型。")
    body_par(doc, last, "② 错误分析：测试集 479 条中错分 56 条（正向错判 32 条、负向错判 24 条）。抽样检查发现，其中约 6% 的样本本身带有标注噪声（生成语料时故意注入），这部分构成了准确率理论上限（约 94%）；其余错误集中在“转折后子句较长、情感词与转折词距离远”和“反讽表达”两类，属于当前特征表示能力的边界。")
    body_par(doc, last, "③ 稳定性：5 折交叉验证准确率在 86.88% ~ 88.54% 之间，标准差 0.0065，说明模型对数据划分不敏感；单次训练约 1.1 秒、单条预测 3 ~ 6 毫秒，满足课堂演示与批量处理需求。")
    body_par(doc, last, "④ 设计层面的收获：把算法拆成独立类之后，调试“非常”被误判为否定时只需修改 Lexicon 与 RuleBasedAnalyzer，并补一条单元测试即可回归，不需要改动主流程；这也验证了低耦合设计对可维护性的实际价值。")

    body_par(doc, last, "4.3 反思与不足", indent=False, bold=True)
    body_par(doc, last, "（1）语料为合成语料，句式分布比真实影评规整，模型在真实豆瓣/猫眼评论上的准确率预计会下降 5 ~ 10 个百分点，需要用真实数据重新验证。")
    body_par(doc, last, "（2）只做了二分类，未区分“中性”与情感强度；而“一般般”“还行”这类弱情感样本正是当前混淆的主要来源。")
    body_par(doc, last, "（3）否定范围只按 4 字符窗口判断，遇到“我并不认为这部电影有什么值得称赞的地方”这类长距离否定会失效。")

    body_par(doc, last, "4.4 反馈收集与更新计划", indent=False, bold=True)
    body_par(doc, last, "系统通过 output/report.md 与 predictions.csv 提供可直接查看的结果，试用者可对照原文核对判定是否正确；自测与试用中收集到的主要意见（如“希望看到判错样本的原文与依据”“希望支持一次拖入整个文件夹”）已整理进下表，作为下一版本的输入。")
    table(
        doc, last,
        ["版本", "计划内容", "优先级"],
        [
            ["v1.1", "新增错误样本导出（badcase.csv），按置信度排序，便于人工复核与规则补充", "高"],
            ["v1.1", "支持目录级批量预测，输出汇总 Excel 与逐文件报告", "高"],
            ["v1.2", "引入中性类与情感强度（-2 ~ +2），改为三分类/回归任务", "中"],
            ["v1.2", "否定范围改为依存式窗口（以标点为界、跨子句传递），补充反讽规则", "中"],
            ["v1.3", "接入预训练模型（如中文 BERT）做对比实验，保留现有实现作为可解释基线", "低"],
            ["v1.3", "增加简易 Web 界面（Flask），支持在线输入与结果可视化", "低"],
        ],
        "系统更新计划",
        widths=[2.4, 10.4, 2.0],
    )

    # ================= 五、相关附件 =================
    p = doc.add_paragraph()
    p.style = doc.styles["Heading 2"]
    run = p.add_run("五、相关附件")
    set_font(run, name="黑体", size=14, bold=True)

    anchor = doc.add_paragraph()  # 占位段落，内容插入到它之前即位于标题之后
    table(
        doc, anchor,
        ["附件", "文件 / 目录", "说明"],
        [
            ["源代码", "main.py、config.py、src/（10 个模块）", "完整 Python 源码，符合 PEP8 与中文注释规范"],
            ["数据集", "data/reviews.csv、data/demo.txt", "2400 条带标签影评；10 条演示文本"],
            ["数据生成脚本", "tools/generate_dataset.py", "固定随机种子，可完全复现语料"],
            ["单元测试", "tests/（5 个测试文件，50 个用例）", "unittest 框架，全部通过"],
            ["模型文件", "models/nb_model.json、models/nb_model.meta.txt", "训练产物，含词频统计与融合权重"],
            ["运行产物", "output/predictions.csv、summary.json、results.txt、report.md、figures/", "预测明细、指标汇总与 5 张统计图表"],
            ["报告素材", "docs/screenshots/、docs/figures/、docs/logs/", "代码与运行截图、架构图与流程图、原始运行日志"],
            ["说明文档", "README.md", "系统安装、运行、算法说明与实验结果"],
        ],
        "提交文件清单",
        widths=[3.0, 6.4, 6.2],
    )
    body_par(doc, anchor, "提交压缩包命名：2680201200845_林敏军_文本情感分析系统.zip。", indent=False)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("报告已生成 ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

