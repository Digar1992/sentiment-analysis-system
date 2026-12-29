"""生成实验报告所需的“代码截图”与“运行结果截图”。

说明：截图内容全部来自项目真实源码与真实运行日志（docs/logs/*.txt），
本脚本只负责把它们渲染成带窗口边框的图片，便于插入 Word 报告。
"""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

FONT_LATIN = "C:/Windows/Fonts/consola.ttf"
FONT_CJK = "C:/Windows/Fonts/msyh.ttc"
SIZE = 15
LINE_H = 24
PAD = 18
HEADER_H = 34

BG = (30, 30, 30)
HEADER_BG = (45, 45, 45)
FG = (212, 212, 212)
GRAY = (128, 128, 128)
GREEN = (106, 153, 85)
BLUE = (86, 156, 214)
ORANGE = (206, 145, 120)
YELLOW = (220, 220, 170)
LINENO = (110, 110, 110)

latin = ImageFont.truetype(FONT_LATIN, SIZE)
cjk = ImageFont.truetype(FONT_CJK, SIZE)
CHAR_W = latin.getlength("M")
CJK_W = cjk.getlength("中")

KEYWORDS = {
    "def", "class", "return", "if", "else", "elif", "for", "in", "while", "import", "from",
    "with", "as", "try", "except", "raise", "not", "and", "or", "None", "True", "False",
    "self", "lambda", "yield", "pass", "break", "continue", "assert", "is", "global",
}


def dwidth(text: str) -> int:
    return sum(1 if ord(ch) < 128 else 2 for ch in text)


def draw_line(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, default=FG, comment_mode=False):
    """逐字符绘制，中文用雅黑、英文用 Consolas，保证列对齐。"""
    for ch in text:
        font = latin if ord(ch) < 128 else cjk
        color = default
        if comment_mode:
            color = GREEN
        draw.text((x, y), ch, font=font, fill=color)
        x += CHAR_W if ord(ch) < 128 else CJK_W


def colorize(code_line: str) -> list[tuple[str, tuple]]:
    """极简语法高亮：注释、字符串、关键字。"""
    stripped = code_line.lstrip()
    if stripped.startswith("#"):
        return [(code_line, GREEN)]
    parts: list[tuple[str, tuple]] = []
    pattern = re.compile(r"(\"\"\"[\s\S]*?\"\"\"|'.*?'|\".*?\"|#[^\"]*$|\b\w+\b)")
    last = 0
    for m in pattern.finditer(code_line):
        if m.start() > last:
            parts.append((code_line[last:m.start()], FG))
        token = m.group(0)
        if token.startswith("#"):
            parts.append((token, GREEN))
        elif token[0] in "'\"":
            parts.append((token, ORANGE))
        elif token in KEYWORDS:
            parts.append((token, BLUE))
        else:
            parts.append((token, FG))
        last = m.end()
    if last < len(code_line):
        parts.append((code_line[last:], FG))
    return parts


def wrap_code(line: str, max_cols: int = 132) -> list[str]:
    """按显示宽度折行，尽量在空格 / 逗号 / 括号处断开，续行缩进 8 空格。"""
    if dwidth(line) <= max_cols:
        return [line]
    out, rest, indent = [], line, 8
    while dwidth(rest) > max_cols:
        cut, width = 0, 0
        for i, ch in enumerate(rest):
            width += 1 if ord(ch) < 128 else 2
            if width > max_cols - indent:
                break
            if ch in " ,()|+":
                cut = i + 1
        if cut <= 0:
            cut = i
        out.append(rest[:cut].rstrip())
        rest = " " * indent + rest[cut:].lstrip()
    out.append(rest)
    return out


def render(lines: list[str], title: str, out_name: str, line_numbers: bool = True,
           highlight: set[int] | None = None, code: bool = True) -> Path:
    wrapped: list[str] = []
    for line in lines:
        line = line.rstrip("\n").replace("\t", "    ")
        if code:
            wrapped.extend(wrap_code(line))
        else:
            while dwidth(line) > 132:  # 日志行很少超长，稳妥起见按宽度硬切
                cut, width = 0, 0
                for i, ch in enumerate(line):
                    width += 1 if ord(ch) < 128 else 2
                    if width > 132:
                        break
                    cut = i
                wrapped.append(line[: cut + 1])
                line = line[cut + 1 :]
            wrapped.append(line)

    cols = max((dwidth(l) for l in wrapped), default=40)
    gutter = 5 if line_numbers else 0
    width = PAD * 2 + int(CHAR_W * (cols + gutter)) + 20
    height = HEADER_H + PAD * 2 + LINE_H * len(wrapped)

    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width, HEADER_H], fill=HEADER_BG)
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        draw.ellipse([14 + i * 22, 11, 28 + i * 22, 25], fill=c)
    tw = cjk.getlength(title) if any(ord(ch) > 127 for ch in title) else latin.getlength(title)
    draw.text(((width - tw) / 2, 7), title, font=cjk if any(ord(ch) > 127 for ch in title) else latin, fill=(200, 200, 200))

    y = HEADER_H + PAD
    for idx, line in enumerate(wrapped, start=1):
        x = PAD
        if line_numbers:
            draw.text((x, y), f"{idx:>4}", font=latin, fill=LINENO)
            x += CHAR_W * gutter
        if highlight and idx in highlight:
            draw.rectangle([0, y - 2, width, y + LINE_H - 2], fill=(38, 79, 120))
        if code:
            for text, color in colorize(line):
                draw_line(draw, int(x), y, text, default=color)
                x += sum(CHAR_W if ord(ch) < 128 else CJK_W for ch in text)
        else:
            draw_line(draw, int(x), y, line)
        y += LINE_H

    path = OUT / out_name
    img.save(path)
    return path


def read_log(name: str) -> list[str]:
    return (BASE / "docs" / "logs" / name).read_text(encoding="utf-8").splitlines()


def code_shot(rel_path: str, marker: str, before: int, after: int, title: str, out_name: str):
    text = (BASE / rel_path).read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(text) if marker in l)
    s = max(0, start - before)
    e = min(len(text), start + after)
    return render(text[s:e], title, out_name)


def main() -> int:
    # ---------------- 代码截图 ----------------
    code_shot("src/data_reader.py", "def read_csv", 1, 34, "src/data_reader.py — 数据读取（编码自适应 + 字段自适应）", "code_01_data_reader.png")
    code_shot("src/tokenizer.py", "def max_match", 4, 30, "src/tokenizer.py — 正向最大匹配分词", "code_02_tokenizer.png")
    code_shot("src/naive_bayes.py", "def fit", 2, 32, "src/naive_bayes.py — 朴素贝叶斯训练（平滑 + 对数概率）", "code_03_nb_fit.png")
    code_shot("src/naive_bayes.py", "def predict_proba", 1, 22, "src/naive_bayes.py — 概率预测（log-sum-exp 归一化）", "code_04_nb_predict.png")
    code_shot("src/rule_analyzer.py", "def _context_weight", 1, 26, "src/rule_analyzer.py — 否定/程度副词上下文判定", "code_05_rule.png")
    code_shot("src/ensemble.py", "def predict_one", 1, 24, "src/ensemble.py — 融合决策与可解释输出", "code_06_ensemble.png")
    code_shot("src/evaluator.py", "def report", 1, 26, "src/evaluator.py — 分类报告与混淆矩阵", "code_07_evaluator.png")
    code_shot("main.py", "def cmd_train", 1, 30, "main.py — 训练与评估主流程", "code_08_main_train.png")

    # ---------------- 运行结果截图 ----------------
    prepare = read_log("01_prepare.txt")
    render(prepare, "Windows PowerShell — python main.py prepare", "run_01_prepare.png", line_numbers=False, code=False)

    train = read_log("02_train.txt")
    render(train[:22], "Windows PowerShell — python main.py train（训练与调参）", "run_02_train.png", line_numbers=False, code=False)
    render(train[22:], "Windows PowerShell — python main.py train（评估与导出）", "run_03_eval.png", line_numbers=False, code=False)

    render(read_log("03_predict.txt"), "Windows PowerShell — python main.py predict --text", "run_04_predict.png", line_numbers=False, code=False)
    batch = read_log("04_predict_batch.txt")
    render(batch[:28], "Windows PowerShell — python main.py predict --file data/demo.txt", "run_05_batch.png", line_numbers=False, code=False)

    unit = read_log("05_unittest.txt")
    render(unit[:30], "Windows PowerShell — python -m unittest discover -s tests -v", "run_06_unittest.png", line_numbers=False, code=False)
    render(unit[-26:], "Windows PowerShell — 单元测试结果汇总", "run_07_unittest_summary.png", line_numbers=False, code=False)

    render(read_log("06_git_log.txt"), "Git Bash — git log --oneline", "run_08_git_log.png", line_numbers=False, code=False)

    print("截图已生成：", OUT)
    for p in sorted(OUT.glob("*.png")):
        print("  ", p.name, p.stat().st_size // 1024, "KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

