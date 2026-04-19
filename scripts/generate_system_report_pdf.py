#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "系统版本与测试结果_ieee中文.pdf"
FONT_NAME_REGULAR = "STSong-Light"
FONT_NAME_BOLD = "STSong-Light"


def build_document_data():
    return {
        "title": "伪造语音检测系统实验结果汇总",
        "version_summary": [
            "统一口径：本文档中 Precision 与 Missing Rate 均按伪造语音为正类计算。",
            "数据集命名：V1-V3 沿用既有 JD_DB_1、JD_DB_2 命名；V4 中，JD_DB_1 对应聚合数据，JD_DB_2 对应 jd.rar 数据。",
            "V1：发布时间为 2025年6月；训练集为 ASVspoof2019 LA；测试集为公司测试集 fs_d8_16k16bit_v2.0、ASVspoof2019 测试集、JD_DB_1 和 JD_DB_2。",
            "V2：发布时间为 2026年1月初；训练集为公司训练集 cndigit（包含 XTTSV2）；测试集为公司测试集 fs_d8_16k16bit_v2.0、ASVspoof2019 测试集、JD_DB_1 和 JD_DB_2。",
            "V3：发布时间为 2026年3月23日；训练集为 ASVspoof2019 LA + PA；测试集为公司测试集 fs_d8_16k16bit_v2.0、ASVspoof2019 评测集、JD_DB_1 和 JD_DB_2。",
            "V4：发布时间为 2026年4月；训练集为 ASVspoof2019 LA；该版本通过线性层对各检测器分数进行自适应加权；测试集为公司测试集 fs_d8_16k16bit_v2.0、ASVspoof2019 LA eval、JD_DB_1 和 JD_DB_2。",
        ],
        "captions": [
            "不同版本检测系统的版本信息、训练集与测试集说明",
            "不同版本系统在各测试集上的主要性能结果",
            "V1 中单检测器的性能结果",
            "V2 中检测器逐步加入时的性能变化",
            "V4 版本的详细测试结果",
        ],
        "figures": [
            (
                "1",
                "V1 与 V2 版本框架图",
                "V1 与 V2 版本伪造语音检测算法框架",
                ROOT / "260403-v1&v2伪造语音检测算法框架图-[03-LXX].png",
                [],
            ),
            (
                "2",
                "V3 版本框架图",
                "V3 版本伪造语音检测算法框架",
                ROOT / "260403-v3版本伪造语音检测算法框架-[02-LXX].png",
                [
                    "该框架把原有多检测器思路进一步整理为多专家结构，不同专家分别关注音素、频谱图、时频分析和时域采样点等不同层面的伪造线索。",
                    "在此基础上，系统通过专家输出形成伪造特性激活向量，再完成后续路由与融合判断，使整体结构更符合“按输入动态选择有效证据”的设计思想。",
                ],
            ),
            (
                "3",
                "V4 版本框架图",
                "V4 版本伪造语音检测算法框架",
                ROOT / "260403-v4版本伪造语音检测算法框架图-[01-LXX].png",
                [
                    "该框架是在多专家输出基础上引入线性层自适应加权机制的融合版本。各专家先输出分数与中间表示，再由线性层学习不同专家对当前样本的贡献权重。",
                    "随后系统对融合后的表示执行 Softmax 决策，因此 V4 的关键改进点在于“分数自适应加权”，而不是仅依赖固定规则完成专家整合。",
                ],
            ),
        ],
        "tables": {
            "table1": [
                ["系统编号", "系统名称", "发布时间", "训练集", "测试集"],
                ["V1", "电视台演示版系统", "2025年6月", "ASVspoof2019 LA", "公司测试集 fs_d8_16k16bit_v2.0；ASVspoof2019 测试集；JD_DB_1；JD_DB_2"],
                ["V2", "基础检测器增强版系统", "2026年1月初", "公司训练集 cndigit（包含 XTTSV2）", "公司测试集 fs_d8_16k16bit_v2.0；ASVspoof2019 测试集；JD_DB_1；JD_DB_2"],
                ["V3", "多专家融合系统", "2026年3月23日", "ASVspoof2019 LA + PA", "公司测试集 fs_d8_16k16bit_v2.0；ASVspoof2019 评测集；JD_DB_1；JD_DB_2"],
                ["V4", "线性层自适应加权融合系统", "2026年4月", "ASVspoof2019 LA", "公司测试集 fs_d8_16k16bit_v2.0；ASVspoof2019 LA eval；JD_DB_1；JD_DB_2"],
            ],
            "table2": [
                ["系统编号", "测试集", "Precision（%）", "Missing Rate（%）"],
                ["V1", "公司测试集 fs_d8_16k16bit_v2.0", "66.67", "95.02"],
                ["V1", "ASVspoof2019 测试集", "99.04", "0.48"],
                ["V1", "JD_DB_1", "31.56", "0.00"],
                ["V1", "JD_DB_2", "2.27", "97.50"],
                ["V2", "公司测试集 fs_d8_16k16bit_v2.0", "99.15", "7.37"],
                ["V2", "ASVspoof2019 测试集", "90.05", "45.12"],
                ["V2", "JD_DB_1", "32.17", "0.00"],
                ["V2", "JD_DB_2", "4.55", "95.00"],
                ["V3", "公司测试集 fs_d8_16k16bit_v2.0", "96.42", "15.61"],
                ["V3", "ASVspoof2019 测试集", "100.00", "35.68"],
                ["V3", "JD_DB_1", "66.67", "95.00"],
                ["V3", "JD_DB_2", "42.86", "92.50"],
                ["V4", "公司测试集 fs_d8_16k16bit_v2.0", "42.44", "0.94"],
                ["V4", "ASVspoof2019 LA eval", "99.99", "14.69"],
                ["V4", "JD_DB_1", "35.09", "0.00"],
                ["V4", "JD_DB_2", "31.32", "0.00"],
            ],
            "table3": [
                ["检测器编号", "Precision（%）", "Missing Rate（%）", "检测器编号", "Precision（%）", "Missing Rate（%）"],
                ["V1-D1", "99.57", "36.87", "V1-D13", "29.13", "90.87"],
                ["V1-D2", "98.01", "16.57", "V1-D14", "53.10", "69.57"],
                ["V1-D3", "100.00", "21.87", "V1-D15", "0.00", "100.00"],
                ["V1-D4", "99.11", "36.13", "V1-D16", "0.00", "100.00"],
                ["V1-D5", "74.54", "62.40", "V1-D17", "100.00", "99.98"],
                ["V1-D6", "73.37", "41.30", "V1-D18", "0.00", "100.00"],
                ["V1-D7", "95.00", "98.58", "V1-D19", "0.00", "100.00"],
                ["V1-D8", "65.79", "99.38", "V1-D20", "39.41", "83.28"],
                ["V1-D9", "0.00", "100.00", "V1-D21", "0.00", "100.00"],
                ["V1-D10", "99.87", "60.89", "V1-D22", "31.71", "99.68"],
                ["V1-D11", "100.00", "99.63", "V1-D23", "87.50", "99.83"],
                ["V1-D12", "0.00", "100.00", "V1-D24", "0.00", "100.00"],
            ],
            "table4": [
                ["阶段", "新增检测器", "累计检测器组合", "Precision（%）", "Missing Rate（%）"],
                ["0", "--", "空集合", "0.00", "100.00"],
                ["1", "3", "3", "99.57", "36.87"],
                ["2", "8", "3, 8", "99.65", "21.52"],
                ["3", "1", "3, 8, 1", "99.56", "21.42"],
                ["4", "7", "3, 8, 1, 7", "99.16", "20.88"],
                ["5", "11", "3, 8, 1, 7, 11", "99.16", "20.85"],
                ["6", "25", "3, 8, 1, 7, 11, 25", "99.23", "13.71"],
                ["7", "26", "3, 8, 1, 7, 11, 25, 26", "99.15", "10.46"],
                ["8", "27", "3, 8, 1, 7, 11, 25, 26, 27", "99.15", "8.51"],
                ["9", "28", "3, 8, 1, 7, 11, 25, 26, 27, 28", "99.15", "7.37"],
            ],
            "table5": [
                ["数据集", "样本数", "EER（%）", "Precision（%）", "Missing Rate（%）", "伪造语音正确率（%）", "真实语音正确率（%）", "Overall（%）"],
                ["ASVspoof2019 LA eval", "71237 = 63882 fake + 7355 real", "0.60", "99.99", "14.69", "85.31", "99.89", "86.81"],
                ["JD_DB_1", "114 = 40 fake + 74 real", "75.34", "35.09", "0.00", "100.00", "0.00", "35.09"],
                ["JD_DB_2", "265 = 83 fake + 182 real", "37.08", "31.32", "0.00", "100.00", "0.00", "31.32"],
            ],
        },
    }


def ensure_fonts() -> None:
    if FONT_NAME_REGULAR not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(FONT_NAME_REGULAR))


def make_styles():
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleIEEE",
        parent=styles["Title"],
        fontName=FONT_NAME_BOLD,
        fontSize=15,
        leading=18,
        alignment=TA_CENTER,
        spaceAfter=8,
    )
    note = ParagraphStyle(
        "NoteIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=8.5,
        leading=10,
        alignment=TA_JUSTIFY,
        spaceAfter=4,
    )
    caption_label = ParagraphStyle(
        "CaptionLabelIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_BOLD,
        fontSize=8.5,
        leading=10,
        alignment=TA_CENTER,
        spaceAfter=0.5,
    )
    caption_title = ParagraphStyle(
        "CaptionTitleIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=8,
        leading=9,
        alignment=TA_CENTER,
        spaceAfter=3,
    )
    figure_page_title = ParagraphStyle(
        "FigurePageTitleIEEE",
        parent=styles["Heading2"],
        fontName=FONT_NAME_BOLD,
        fontSize=13,
        leading=16,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    figure_label = ParagraphStyle(
        "FigureLabelIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_BOLD,
        fontSize=9,
        leading=11,
        alignment=TA_CENTER,
        spaceAfter=1,
    )
    figure_title = ParagraphStyle(
        "FigureTitleIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=10,
        leading=13,
        alignment=TA_CENTER,
        spaceAfter=5,
    )
    figure_note = ParagraphStyle(
        "FigureNoteIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=8.8,
        leading=11.5,
        alignment=TA_JUSTIFY,
        leftIndent=14 * mm,
        rightIndent=14 * mm,
        firstLineIndent=2 * mm,
        spaceAfter=4,
    )
    cell = ParagraphStyle(
        "CellIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=7.5,
        leading=8.5,
        alignment=TA_CENTER,
        spaceAfter=0,
    )
    cell_left = ParagraphStyle(
        "CellLeftIEEE",
        parent=styles["BodyText"],
        fontName=FONT_NAME_REGULAR,
        fontSize=7.5,
        leading=8.5,
        alignment=TA_LEFT,
        spaceAfter=0,
    )
    return title, note, caption_label, caption_title, figure_page_title, figure_label, figure_title, figure_note, cell, cell_left


def p(text: str, style: ParagraphStyle) -> Paragraph:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(text, style)


def ieee_caption(index: str, title_text: str, label_style: ParagraphStyle, title_style: ParagraphStyle):
    return [
        p(f"表 {index}", label_style),
        p(title_text, title_style),
    ]


def ieee_figure_caption(index: str, title_text: str, label_style: ParagraphStyle, title_style: ParagraphStyle):
    text = title_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return [
        Paragraph(f"图 {index}    {text}", title_style),
    ]


def ieee_table(data, col_widths, repeat_rows=1, long=False, left_cols=None):
    cls = LongTable if long else Table
    table = cls(data, colWidths=col_widths, repeatRows=repeat_rows)
    style_cmds = [
        ("FONTNAME", (0, 0), (-1, 0), FONT_NAME_BOLD),
        ("FONTNAME", (0, 1), (-1, -1), FONT_NAME_REGULAR),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("LEADING", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]
    if left_cols:
        for col in left_cols:
            style_cmds.append(("ALIGN", (col, 1), (col, -1), "LEFT"))
    table.setStyle(TableStyle(style_cmds))
    return table


def scaled_image(path: Path, max_width_mm: float = 178, max_height_mm: float = 190) -> Image:
    img = Image(str(path))
    width_px, height_px = ImageReader(str(path)).getSize()
    max_width = max_width_mm * mm
    max_height = max_height_mm * mm
    scale = min(max_width / width_px, max_height / height_px)
    img.drawWidth = width_px * scale
    img.drawHeight = height_px * scale
    h_align = "CENTER"
    img.hAlign = h_align
    return img


def build_story():
    doc_data = build_document_data()
    (
        title_style,
        note_style,
        cap_label_style,
        cap_title_style,
        figure_page_title_style,
        figure_label_style,
        figure_title_style,
        figure_note_style,
        cell_style,
        cell_left_style,
    ) = make_styles()
    story = []

    story.append(p(doc_data["title"], title_style))
    for line in doc_data["version_summary"]:
        story.append(p(line, note_style))
    story.append(Spacer(1, 2))

    table1 = [[p(cell, cell_style) for cell in row] for row in doc_data["tables"]["table1"]]
    story.extend(ieee_caption("I", doc_data["captions"][0], cap_label_style, cap_title_style))
    story.append(ieee_table(table1, [16 * mm, 30 * mm, 24 * mm, 42 * mm, 66 * mm]))
    story.append(Spacer(1, 5))

    table2 = [[p(cell, cell_style) for cell in row] for row in doc_data["tables"]["table2"]]
    story.extend(ieee_caption("II", doc_data["captions"][1], cap_label_style, cap_title_style))
    story.append(ieee_table(table2, [18 * mm, 78 * mm, 47 * mm, 47 * mm]))
    story.append(Spacer(1, 5))

    table3 = [[p(cell, cell_style) for cell in row] for row in doc_data["tables"]["table3"]]
    story.extend(ieee_caption("III", doc_data["captions"][2], cap_label_style, cap_title_style))
    story.append(ieee_table(table3, [24 * mm, 26 * mm, 31 * mm, 24 * mm, 26 * mm, 31 * mm]))

    table4 = [[p(cell, cell_style) for cell in row] for row in doc_data["tables"]["table4"]]
    story.append(
        KeepTogether(
            ieee_caption("IV", doc_data["captions"][3], cap_label_style, cap_title_style)
            + [ieee_table(table4, [15 * mm, 23 * mm, 80 * mm, 30 * mm, 35 * mm])]
        )
    )
    story.append(Spacer(1, 5))

    table5 = []
    for row_idx, row in enumerate(doc_data["tables"]["table5"]):
        formatted = []
        for col_idx, cell in enumerate(row):
            style = cell_left_style if row_idx > 0 and col_idx in (0, 1) else cell_style
            formatted.append(p(cell, style))
        table5.append(formatted)
    story.extend(ieee_caption("V", doc_data["captions"][4], cap_label_style, cap_title_style))
    story.append(
        ieee_table(
            table5,
            [27 * mm, 41 * mm, 12 * mm, 17 * mm, 20 * mm, 22 * mm, 22 * mm, 17 * mm],
            long=True,
            left_cols=[0, 1],
        )
    )

    for idx, (fig_index, page_title, fig_title, fig_path, fig_notes) in enumerate(doc_data["figures"]):
        story.append(PageBreak())
        story.append(p(page_title, figure_page_title_style))
        story.append(Spacer(1, 2))
        story.append(scaled_image(fig_path))
        story.append(Spacer(1, 6))
        story.extend(ieee_figure_caption(fig_index, fig_title, figure_label_style, figure_title_style))
        story.append(Spacer(1, 2))
        for note in fig_notes:
            story.append(p(note, figure_note_style))

    return story


def build_pdf(output_path: Path) -> None:
    ensure_fonts()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="伪造语音检测系统实验结果汇总",
        author="OpenAI Codex",
    )
    doc.build(build_story())


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"PDF generated: {OUT_PDF}")
