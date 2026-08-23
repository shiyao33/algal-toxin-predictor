"""软著源程序文档排版工具

按《计算机软件著作权登记办法》对源程序文档的要求：
- 每页不少于 50 行代码（最后一页除外）；
- 页眉标注软件名称与版本号；
- 连续页码；
- 等宽字体打印代码，中文注释混排黑体；
- 左侧行号辅助审查。

用法：
    python tools/make_source_pdf.py
输出：
    软著材料/01-源程序文档.pdf
"""

import os
import re

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont

SOFTWARE_NAME = "基于深度学习的藻毒素浓度预测系统"
VERSION = "V1.0"
FONT_HEI = "SimHei"        # ASCII/拉丁字符
FONT_CJK = "STSong-Light"  # CJK 中文字符（reportlab 内置 CID 字体）
LINES_PER_PAGE = 50
FONT_SIZE = 8.0
LEADING = (A4[1] - 45 - 36) / LINES_PER_PAGE  # 页内容区行高，保证每页恰好 50 行

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    "core/__init__.py",
    "core/data.py",
    "core/features.py",
    "core/models.py",
    "core/evaluate.py",
    "core/forecast.py",
    "app.py",
]
OUT_DIR = os.path.join(os.path.dirname(ROOT), "软著材料")
OUT_PDF = os.path.join(OUT_DIR, "01-源程序文档.pdf")

CJK_RE = re.compile(r"([\u4e00-\u9fff]+|[^\u4e00-\u9fff]+)")


def read_source_lines() -> list:
    """读取源码文件，返回带文件分隔注释的行列表。"""
    lines = []
    for rel in FILES:
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8") as f:
            content = f.read().rstrip("\n")
        lines.append(f"# ================ 文件：{rel} ================")
        lines.extend(content.split("\n"))
    return lines


def draw_mixed(c, x, y, text):
    """交替绘制等宽英文/数字与宋体中文字符。"""
    for seg in CJK_RE.findall(text):
        is_cjk = seg and "\u4e00" <= seg[0] <= "\u9fff"
        font = FONT_CJK if is_cjk else FONT_HEI
        c.setFont(font, FONT_SIZE)
        c.drawString(x, y, seg)
        x += pdfmetrics.stringWidth(seg, font, FONT_SIZE)


def main():
    pdfmetrics.registerFont(TTFont(FONT_HEI, r"C:\Windows\Fonts\simhei.ttf"))
    pdfmetrics.registerFont(UnicodeCIDFont(FONT_CJK))
    os.makedirs(OUT_DIR, exist_ok=True)

    lines = read_source_lines()
    total = len(lines)
    n_pages = (total + LINES_PER_PAGE - 1) // LINES_PER_PAGE

    c = canvas.Canvas(OUT_PDF, pagesize=A4)
    page_w, page_h = A4

    for page in range(n_pages):
        start = page * LINES_PER_PAGE
        chunk = lines[start : start + LINES_PER_PAGE]

        # ---- 页眉：软件名称 + 版本号 + 页码 ----
        c.setFont(FONT_HEI, 9)
        c.drawString(36, page_h - 28, SOFTWARE_NAME)
        c.setFont(FONT_HEI, 8)
        c.drawRightString(page_w - 36, page_h - 28,
                          f"{VERSION}  |  Page {page + 1:>3d} / {n_pages}")
        c.setStrokeColorRGB(0.3, 0.55, 0.8)
        c.line(36, page_h - 34, page_w - 36, page_h - 34)

        # ---- 代码行（全局行号 + 混排文本）----
        y = page_h - 45
        for i, line in enumerate(chunk):
            line_no = start + i + 1
            c.setFont(FONT_HEI, FONT_SIZE)
            c.drawString(36, y, f"{line_no:>5d}")
            draw_mixed(c, 72, y, line if line else " ")
            y -= LEADING

        c.showPage()

    c.save()
    print(f"源码共 {total} 行，排版 {n_pages} 页 -> {OUT_PDF}")


if __name__ == "__main__":
    main()
