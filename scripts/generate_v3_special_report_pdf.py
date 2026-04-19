#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "多专家系统实验结果与设计说明.pdf"
FONT_NAME = "STSong-Light"


def register_fonts() -> None:
    if FONT_NAME not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(UnicodeCIDFont(FONT_NAME))


def make_styles():
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCN",
        parent=styles["Title"],
        fontName=FONT_NAME,
        fontSize=18,
        leading=24,
        alignment=TA_CENTER,
        spaceAfter=10,
    )
    subtitle = ParagraphStyle(
        "SubTitleCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#444444"),
        spaceAfter=10,
    )
    heading = ParagraphStyle(
        "HeadingCN",
        parent=styles["Heading2"],
        fontName=FONT_NAME,
        fontSize=13,
        leading=18,
        spaceBefore=6,
        spaceAfter=6,
    )
    body = ParagraphStyle(
        "BodyCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=9.5,
        leading=14,
        alignment=TA_JUSTIFY,
        wordWrap="CJK",
        spaceAfter=6,
    )
    body_left = ParagraphStyle(
        "BodyLeftCN",
        parent=body,
        alignment=TA_LEFT,
    )
    caption_label = ParagraphStyle(
        "CaptionLabelCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=9,
        leading=11,
        alignment=TA_CENTER,
        spaceAfter=1,
    )
    caption_title = ParagraphStyle(
        "CaptionTitleCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=8.5,
        leading=10,
        alignment=TA_CENTER,
        spaceAfter=4,
    )
    cell = ParagraphStyle(
        "CellCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=8.2,
        leading=10.5,
        alignment=TA_CENTER,
        wordWrap="CJK",
        spaceAfter=0,
    )
    cell_left = ParagraphStyle(
        "CellLeftCN",
        parent=cell,
        alignment=TA_LEFT,
    )
    flow = ParagraphStyle(
        "FlowCN",
        parent=styles["BodyText"],
        fontName=FONT_NAME,
        fontSize=10,
        leading=15,
        alignment=TA_CENTER,
        wordWrap="CJK",
        spaceAfter=0,
    )
    return title, subtitle, heading, body, body_left, caption_label, caption_title, cell, cell_left, flow


def p(text: str, style: ParagraphStyle) -> Paragraph:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(text, style)


def caption(index: str, title_text: str, label_style: ParagraphStyle, title_style: ParagraphStyle):
    return [p(f"表 {index}", label_style), p(title_text, title_style)]


def academic_table(data, widths, repeat_rows=1, long=False, left_cols=None):
    cls = LongTable if long else Table
    table = cls(data, colWidths=widths, repeatRows=repeat_rows)
    cmds = [
        ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("LEADING", (0, 0), (-1, -1), 10.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    if left_cols:
        for col in left_cols:
            cmds.append(("ALIGN", (col, 1), (col, -1), "LEFT"))
    table.setStyle(TableStyle(cmds))
    return table


def flow_box(text: str, style: ParagraphStyle):
    table = Table([[p(text, style)]], colWidths=[175 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
                ("LINEABOVE", (0, 0), (-1, -1), 0.8, colors.black),
                ("LINEBELOW", (0, 0), (-1, -1), 0.8, colors.black),
                ("LINEBEFORE", (0, 0), (-1, -1), 0.8, colors.black),
                ("LINEAFTER", (0, 0), (-1, -1), 0.8, colors.black),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return table


def build_story():
    (
        title_style,
        subtitle_style,
        heading_style,
        body_style,
        body_left_style,
        cap_label_style,
        cap_title_style,
        cell_style,
        cell_left_style,
        flow_style,
    ) = make_styles()

    story = []

    story.append(p("多专家系统实验结果与设计说明", title_style))
    story.append(p("围绕多专家融合系统的版本信息、测试结果、误判分析与论文思路延续整理", subtitle_style))

    story.append(p("1 当前多专家系统概览", heading_style))
    story.append(
        p(
            "当前多专家融合系统发布时间为 2026年3月23日。该系统采用 ASVspoof2019 LA + PA 作为训练集，"
            "测试集包括 ASVspoof2019 评测集和京东测试集，重点验证多专家结构在公开数据与业务场景数据上的表现。",
            body_style,
        )
    )

    table1 = [
        [p("系统名称", cell_style), p("发布时间", cell_style), p("训练集", cell_style), p("测试集", cell_style)],
        [
            p("多专家融合系统", cell_style),
            p("2026年3月23日", cell_style),
            p("ASVspoof2019 LA + PA", cell_style),
            p("ASVspoof2019 评测集；京东测试集", cell_style),
        ],
    ]
    story.extend(caption("I", "当前多专家系统的版本信息、训练集与测试集说明", cap_label_style, cap_title_style))
    story.append(academic_table(table1, [34 * mm, 28 * mm, 46 * mm, 72 * mm]))
    story.append(Spacer(1, 8))

    story.append(p("2 当前系统测试结果", heading_style))

    table2 = [
        [p("测试集", cell_style), p("Precision（%）", cell_style), p("Missing Rate（%）", cell_style)],
        [p("ASVspoof2019 评测集", cell_style), p("100.00", cell_style), p("35.68", cell_style)],
    ]
    story.extend(caption("II", "当前多专家系统在 ASVspoof2019 评测集上的性能结果", cap_label_style, cap_title_style))
    story.append(academic_table(table2, [88 * mm, 40 * mm, 40 * mm]))
    story.append(Spacer(1, 8))

    table3 = [
        [p("真判对", cell_style), p("真判错", cell_style), p("AI 拦住", cell_style), p("AI 漏放", cell_style)],
        [p("73.00", cell_style), p("1.00", cell_style), p("2.00", cell_style), p("38.00", cell_style)],
    ]
    story.extend(caption("III", "当前多专家系统在京东测试集上的测试结果", cap_label_style, cap_title_style))
    story.append(academic_table(table3, [40 * mm, 40 * mm, 40 * mm, 40 * mm]))
    story.append(
        p(
            "从京东测试集结果可以看出，当前多专家系统在真人样本通过方面表现较好，仅有 1 条真人样本被误判；"
            "但对于经重放后的 AI 合成语音，仍存在较高漏放率，说明复杂伪造场景下仍需继续优化。",
            body_style,
        )
    )

    story.append(Spacer(1, 6))

    table4 = [
        [p("样本类型", cell_style), p("样本编号", cell_style), p("误判专家", cell_style)],
        [p("AI样本", cell_style), p("83、84、91、92、111", cell_left_style), p("3", cell_style)],
        [p("AI样本", cell_style), p("5、22、26、93、95、99、107", cell_left_style), p("2，4", cell_style)],
        [p("AI样本", cell_style), p("19、74、75、79", cell_left_style), p("1", cell_style)],
        [p("AI样本", cell_style), p("1、3、7、9、13、14、25、31、32、34、36、38、41、42、47、48、49、56、57、58、59、62、66、67", cell_left_style), p("1，2，3，4", cell_style)],
        [p("真人样本", cell_style), p("27", cell_left_style), p("3", cell_style)],
    ]
    story.extend(caption("IV", "当前多专家系统在京东测试集上的误判样本及对应误判专家", cap_label_style, cap_title_style))
    story.append(academic_table(table4, [26 * mm, 110 * mm, 28 * mm], long=True, left_cols=[1]))

    story.append(PageBreak())

    story.append(p("3 当前多专家系统与论文思路的延续", heading_style))
    story.append(
        p(
            "冯畅前面讲的是多模型计算、动态选择和增量学习，现在这条思路已经进一步落成了一个多专家结构。"
            "它并不是把几个模型简单并列堆叠，而是把不同类型的伪造痕迹交给不同专家去看，再由顶层结构对当前样本做动态选择。",
            body_style,
        )
    )

    story.append(p("3.1 多专家思路", heading_style))
    story.append(
        p(
            "核心思想是：不要让一个模型去看完所有线索，而是让几个专家分别看，再由顶层决定这条语音更该信谁。",
            body_style,
        )
    )
    story.append(
        flow_box(
            "多专家并行观察 -> 按输入做动态选择 -> 输出可调分数 -> 分阶段继续学习",
            flow_style,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        p(
            "这里面“多专家”不是简单把几个模型堆在一起。它的意思是，不同专家各看一类更擅长的伪造痕迹。"
            "因为伪造语音的问题不只出现在一个层面上，有的更像长时结构异常，有的更像频谱纹理不自然，"
            "有的会体现在压缩后的时频结构里，还有一些细节只有回到原始波形里才更容易看出来。"
            "因此，当前这套多专家系统不再采用单一路径做到底，而是把观察任务分给不同专家，再在后面做选择，"
            "这与冯畅毕业论文第 3 章的研究思路是一致的。",
            body_style,
        )
    )

    story.append(p("3.2 结构示意", heading_style))
    story.append(
        flow_box(
            "语音输入 -> 专家1（高层语音信息）/ 专家2（频谱纹理）/ 专家3（紧凑时频结构）/ 专家4（原始波形细节）"
            "<br/>-> 各专家分数 -> 顶层选择 -> OCSoftmax 分数 -> 阈值判定",
            flow_style,
        )
    )
    story.append(Spacer(1, 8))

    story.append(p("3.3 为什么这样设计", heading_style))
    table5 = [
        [p("设计", cell_style), p("这样做的原因", cell_style), p("论文里的依据", cell_style)],
        [p("多专家并行", cell_style), p("伪造痕迹不在一个层面上，一个模型看不全", cell_left_style), p("多模型计算模块", cell_style)],
        [p("输入相关选择", cell_style), p("不同样本最有用的线索不一样", cell_left_style), p("层级选择模块、选择器", cell_style)],
        [p("保留不确定度", cell_style), p("不只看最后结果，也看过程稳定性", cell_left_style), p("多检测器感知、证伪", cell_style)],
        [p("OCSoftmax", cell_style), p("边界更清楚，阈值更好调", cell_left_style), p("maxDP", cell_style)],
        [p("分阶段继续学", cell_style), p("新的伪造算法合成的语音会不断进入系统", cell_left_style), p("可增量检测", cell_style)],
    ]
    story.extend(caption("V", "当前多专家系统的设计依据与论文对应关系", cap_label_style, cap_title_style))
    story.append(academic_table(table5, [26 * mm, 88 * mm, 44 * mm], left_cols=[1]))

    story.append(Spacer(1, 8))
    story.append(p("3.4 四个专家怎么分工", heading_style))
    table6 = [
        [p("专家", cell_style), p("主要看什么", cell_style), p("作用", cell_style)],
        [p("专家1", cell_style), p("高层语音表示", cell_style), p("看长时结构和语音上下文", cell_left_style)],
        [p("专家2", cell_style), p("频谱纹理", cell_style), p("看频谱图上的局部异常", cell_left_style)],
        [p("专家3", cell_style), p("紧凑时频结构", cell_style), p("看时序变化和压缩后的结构特征", cell_left_style)],
        [p("专家4", cell_style), p("原始波形细节", cell_style), p("看低层波形里的细小异常", cell_left_style)],
    ]
    story.extend(caption("VI", "当前多专家系统中四个专家的分工", cap_label_style, cap_title_style))
    story.append(academic_table(table6, [26 * mm, 42 * mm, 100 * mm], left_cols=[2]))

    story.append(Spacer(1, 8))
    story.append(p("3.5 顶层选择", heading_style))
    story.append(
        p(
            "性能最好的那个方案，顶层会先从四个专家里选出当前样本最值得信的两个，再用这两个专家给出最后结果。"
            "也就是说，顶层不是提前固定哪两个专家长期重要，而是每来一条语音，就重新判断这条语音更适合相信哪两个专家。"
            "这样做可以把与当前语音更相关的线索留下来，让最后的判断更集中。",
            body_style,
        )
    )
    story.append(
        flow_box(
            "四个专家分别提取线索 -> 顶层计算四个专家的当前权重 -> 保留权重最高的两个专家"
            "<br/>-> 用这两个专家做加权整合 -> 输出最终分数",
            flow_style,
        )
    )
    story.append(Spacer(1, 8))
    story.append(
        p(
            "因此，这个方案的顶层思路可以概括成一句很短的话：四个专家先分别看，顶层再挑出最合适的两个专家一起做最后判断。",
            body_left_style,
        )
    )

    return story


def build_pdf(output_path: Path) -> None:
    register_fonts()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="多专家系统实验结果与设计说明",
        author="OpenAI Codex",
    )
    doc.build(build_story())


if __name__ == "__main__":
    build_pdf(OUT_PDF)
    print(f"PDF generated: {OUT_PDF}")
