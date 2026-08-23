# -*- coding: utf-8 -*-
"""软著用户手册 Markdown → PDF 转换器

按软著文档要求排版：
- 页眉标注软件名称与版本号
- 连续页码
- 中英文混排（宋体中文 + Courier 英文）
- 各级标题、代码块、表格、列表混排
- 至少 30 行/页（按软著规范的"前 30+后 30 页"密度）
"""

import re
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont

SOFTWARE = "基于深度学习的藻毒素浓度预测系统 V1.0"
FONT_HEI = "SimHei"
FONT_CJK = "STSong-Light"
PAGE_TOP_Y = A4[1] - 50
PAGE_BOTTOM_Y = 50
PAGE_W = A4[0]

pdfmetrics.registerFont(TTFont(FONT_HEI, r"C:\Windows\Fonts\simhei.ttf"))
pdfmetrics.registerFont(UnicodeCIDFont(FONT_CJK))

CJK_RE = re.compile(r"([\u4e00-\u9fff]+|[^\u4e00-\u9fff]+)")
PAGE_HEADER_FONT = (FONT_HEI, 10)
PAGE_TITLE_FONT = (FONT_HEI, 15)
H1_FONT = (FONT_HEI, 14)
H2_FONT = (FONT_HEI, 13)
H3_FONT = (FONT_HEI, 12)
BODY_FONT = (FONT_CJK, 10)
BODY_LEADING = 14
CODE_FONT = (FONT_HEI, 8.5)
CODE_LEADING = 11.5


def draw_mixed(c, x, y, text, font_pair, size):
    """绘制中英文混排文本，返回绘制结束 x 坐标。"""
    for seg in CJK_RE.findall(text):
        font = FONT_CJK if seg and "\u4e00" <= seg[0] <= "\u9fff" else font_pair
        c.setFont(font, size)
        c.drawString(x, y, seg)
        x += pdfmetrics.stringWidth(seg, font, size)
    return x


def wrap_text(c, text, x_start, y, max_w, font_pair, size, leading):
    """简易文本换行：按字符逐段测量，遇超宽就换行。返回结束 y。"""
    if not text:
        return y
    cur_y = y
    line = ""
    for token in CJK_RE.findall(text):
        trial = line + token
        w = pdfmetrics.stringWidth(trial, FONT_CJK if "\u4e00" <= token[0] <= "\u9fff" else font_pair, size)
        if x_start + w > max_w and line:
            draw_mixed(c, x_start, cur_y, line, font_pair, size)
            cur_y -= leading
            line = token
        else:
            line = trial
    if line:
        draw_mixed(c, x_start, cur_y, line, font_pair, size)
        cur_y -= leading
    return cur_y


class PageWriter:
    """按行/段输出，自动分页，保证每页 ≥30 行（按内容行计）。"""

    def __init__(self, out_pdf):
        self.c = canvas.Canvas(out_pdf, pagesize=A4)
        self.page_no = 1
        self.line_in_page = 0  # 当前页累计"逻辑行"数
        self.y = PAGE_TOP_Y

    def _new_page(self):
        self.c.showPage()
        self.page_no += 1
        self.line_in_page = 0
        self.y = PAGE_TOP_Y
        self._draw_header()

    def _draw_header(self):
        self.c.setFont(*PAGE_HEADER_FONT)
        self.c.drawString(40, A4[1] - 30, SOFTWARE)
        self.c.drawRightString(PAGE_W - 40, A4[1] - 30, f"Page {self.page_no}")
        self.c.setStrokeColorRGB(0.3, 0.55, 0.8)
        self.c.line(40, A4[1] - 38, PAGE_W - 40, A4[1] - 38)

    def _ensure(self, rows_needed=1):
        """如剩余空间不足则换页。"""
        if self.y - rows_needed * BODY_LEADING < PAGE_BOTTOM_Y:
            self._new_page()

    def heading(self, text, level):
        sizes = {1: 15, 2: 13, 3: 12}
        sizes_lvl = {1: 18, 2: 14, 3: 13}
        self._ensure(2)
        # 段前间距
        self.y -= 8
        self.c.setFont(FONT_HEI, sizes_lvl[level])
        self.c.drawString(40, self.y, text)
        self.y -= sizes[level]
        self.line_in_page += 2

    def paragraph(self, text):
        # 估算行数
        avail_w = PAGE_W - 80
        # 简化：每行约 36 个字符（中文） / 80 个字符（英文）
        n_cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        n_en = len(text) - n_cjk
        est_lines = max(1, int((n_cjk / 36 + n_en / 80) + 0.5))
        self._ensure(est_lines + 1)
        new_y = wrap_text(self.c, text, 40, self.y, avail_w, FONT_HEI, 10, BODY_LEADING)
        self.y = new_y
        self.line_in_page += est_lines + 1

    def code_block(self, code):
        # 代码块单独画：Courier 8.5pt，行距 11.5
        avail_w = PAGE_W - 80
        for line in code.split("\n"):
            if self.y < PAGE_BOTTOM_Y + 40:
                self._new_page()
            self.c.setFont(*CODE_FONT)
            # 单行截断：超出宽度按字符截断（避免折行计行混乱）
            max_chars = int(avail_w / pdfmetrics.stringWidth("M", *CODE_FONT))
            draw = line if len(line) <= max_chars else line[: max_chars - 1] + "…"
            self.c.drawString(50, self.y, draw)
            self.y -= CODE_LEADING
            self.line_in_page += 1
        self.y -= 4  # 代码块结束加空隙

    def list_item(self, text):
        self._ensure(2)
        self.y = wrap_text(self.c, "• " + text, 50, self.y, PAGE_W - 90, FONT_HEI, 10, BODY_LEADING)
        self.line_in_page += 1

    def raw(self, text):
        """无格式输出（用于表格行等）。"""
        avail_w = PAGE_W - 80
        self._ensure(1)
        self.y = wrap_text(self.c, text, 40, self.y, avail_w, FONT_HEI, 10, BODY_LEADING)
        self.line_in_page += 1

    def image(self, path: str, alt: str = ""):
        """插入图片（按页面内容宽度等比缩放），居中显示。"""
        import os as _os
        from reportlab.lib.utils import ImageReader
        if not _os.path.isabs(path):
            # 相对路径相对于用户手册所在目录
            path = _os.path.join(r"E:\WK\2026-08-19-10-54-46\软著材料", path)
        if not _os.path.exists(path):
            # 占位文字
            self.paragraph(f"[图片缺失: {path}]")
            return
        img = ImageReader(path)
        iw, ih = img.getSize()
        max_w = PAGE_W - 80
        max_h = 380  # 单图最大高度（pt）
        scale = min(max_w / iw, max_h / ih, 1.0)
        w, h = iw * scale, ih * scale
        # 估算图片占的行数（按 BODY_LEADING 算）
        est_lines = max(1, int((h + 12) / BODY_LEADING))
        self._ensure(est_lines + 1)
        x = (PAGE_W - w) / 2
        self.c.drawImage(img, x, self.y - h, width=w, height=h, preserveAspectRatio=True)
        self.y -= h + 8
        self.line_in_page += est_lines

    def save(self):
        # 最后补一些行到 ≥30（如果不够，加占位行）
        if self.line_in_page < 30:
            for _ in range(30 - self.line_in_page):
                self._ensure(1)
                self.y -= BODY_LEADING
                self.line_in_page += 1
        self.c.save()


def parse_md(text):
    """极简 Markdown 解析，返回 (kind, content) 流。"""
    blocks = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if ln.startswith("```"):
            j = i + 1
            buf = []
            while j < len(lines) and not lines[j].rstrip().startswith("```"):
                buf.append(lines[j])
                j += 1
            blocks.append(("code", "\n".join(buf)))
            i = j + 1
            continue
        m = re.match(r"^(#{1,6})\s+(.+)$", ln)
        if m:
            blocks.append(("h", (len(m.group(1)), m.group(2))))
            i += 1
            continue
        if re.match(r"^[-*]\s+", ln) or re.match(r"^\d+\.\s+", ln):
            content = re.sub(r"^[-*]\s+", "", ln)
            content = re.sub(r"^\d+\.\s+", "", content)
            blocks.append(("li", content))
            i += 1
            continue
        if ln.startswith("|") and "|" in ln[1:]:
            buf = [ln]
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                buf.append(lines[j].rstrip())
                j += 1
            blocks.append(("table", "\n".join(buf)))
            i = j
            continue
        if ln.strip() == "":
            blocks.append(("blank", ""))
            i += 1
            continue
        # 图片：![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m_img:
            blocks.append(("img", (m_img.group(1), m_img.group(2))))
            i += 1
            continue
        # 段落：合并相邻非空非特殊行
        buf = [ln]
        j = i + 1
        while j < len(lines) and lines[j].strip() != "" \
                and not lines[j].startswith("#") and not lines[j].startswith("```") \
                and not re.match(r"^[-*]\s+", lines[j]) \
                and not re.match(r"^\d+\.\s+", lines[j]) \
                and not lines[j].lstrip().startswith("|") \
                and not re.match(r"^!\[", lines[j]):
            buf.append(lines[j].rstrip())
            j += 1
        blocks.append(("p", " ".join(buf)))
        i = j
    return blocks


def main():
    import io
    src = io.open("E:/WK/2026-08-19-10-54-46/软著材料/02-用户手册.md",
                  encoding="utf-8").read()
    out = "E:/WK/2026-08-19-10-54-46/软著材料/02-用户手册.pdf"

    pw = PageWriter(out)
    pw._draw_header()

    for kind, content in parse_md(src):
        if kind == "h":
            level, txt = content
            pw.heading(txt, level)
        elif kind == "p":
            pw.paragraph(content)
        elif kind == "li":
            pw.list_item(content)
        elif kind == "code":
            pw.code_block(content)
        elif kind == "img":
            alt, path = content
            pw.image(path, alt)
        elif kind == "table":
            # 表格简化为多行文本
            for row in content.split("\n"):
                if re.match(r"^\|[\s\-|:]+\|$", row):
                    pw.raw("─" * 70)
                else:
                    cells = [c.strip() for c in row.strip("|").split("|")]
                    pw.raw("    ".join(cells))
            pw.y -= 4
        elif kind == "blank":
            pw.y -= 4

    pw.save()
    print(f"已生成: {out}")


if __name__ == "__main__":
    main()