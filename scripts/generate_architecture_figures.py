#!/usr/bin/env python3
from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "generated_architecture_figures"
FONT = "sans-serif"


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def line(x1: int, y1: int, x2: int, y2: int, color: str = "#222", width: int = 2, dashed: bool = False) -> str:
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{dash} marker-end="url(#arrow)"/>'


def rect(x: int, y: int, w: int, h: int, fill: str = "#ffffff", stroke: str = "#222", radius: int = 8, dashed: bool = False, width: int = 2) -> str:
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" ry="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"{dash}/>'


def text(x: int, y: int, label: str, size: int = 26, anchor: str = "middle", fill: str = "#111", weight: str = "normal") -> str:
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
        f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(label)}</text>'
    )


def multiline(x: int, y: int, lines: list[str], size: int = 24, anchor: str = "middle", fill: str = "#111", weight: str = "normal", line_gap: int | None = None) -> str:
    if line_gap is None:
        line_gap = size + 6
    parts = [
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="{FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">'
    ]
    for idx, line_text in enumerate(lines):
        dy = 0 if idx == 0 else line_gap
        parts.append(f'<tspan x="{x}" dy="{dy}">{esc(line_text)}</tspan>')
    parts.append("</text>")
    return "".join(parts)


def circle(cx: int, cy: int, r: int, label: str, size: int = 22, fill: str = "#ffffff", stroke: str = "#222", color: str = "#d33") -> str:
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
        + text(cx, cy + 8, label, size=size, fill=color)
    )


def column_block(x: int, y: int, w: int, h: int, title_label: str, body_fill: str, tags: list[str], circle_label: str) -> str:
    parts = [
        rect(x, y, w, h, fill=body_fill, stroke="#888", radius=0, width=1),
        rect(x, y, w, 48, fill=body_fill, stroke="#555", radius=0, width=1),
        text(x + w // 2, y + 32, title_label, size=30),
        text(x + w // 2, y + 96, "输入音频", size=24),
        line(x + w // 2, y + 110, x + w // 2, y + 165),
        rect(x + 45, y + 170, w - 90, 98, fill="#ffffff"),
        multiline(x + w // 2, y + 208, tags[:2], size=24),
        multiline(x + w // 2, y + 246, tags[2:], size=20),
        line(x + w // 2, y + 268, x + w // 2, y + 340),
        rect(x + 70, y + 342, w - 140, 88, fill="#ffffff"),
        multiline(x + w // 2, y + 378, ["激活", tags[-1]], size=24),
        line(x + w // 2, y + 430, x + w // 2, y + 505),
        circle(x + w // 2, y + 548, 34, circle_label),
    ]
    return "".join(parts)


def svg_shell(width: int, height: int, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <defs>
    <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#222"/>
    </marker>
  </defs>
  <rect width="100%" height="100%" fill="#ffffff"/>
  {body}
</svg>"""


def build_fig1() -> str:
    width, height = 1600, 980
    colors = ["#d9e8fb", "#e5dbf4", "#fde6c7", "#f8d7d7"]
    titles = ["音素通道（C1）", "频谱图通道（C2）", "时频分析通道（C3）", "时域采样点通道（C4）"]
    tags = [
        ["映射模型", "C1", "激活阈值 t0_C1", "g(C1)"],
        ["映射模型", "C2", "激活阈值 t0_C2", "g(C2)"],
        ["映射模型", "C3", "激活阈值 t0_C3", "g(C3)"],
        ["映射模型", "C4", "激活阈值 t0_C4", "g(C4)"],
    ]
    body = [
        multiline(width // 2, 48, ["输入音频", "依据专家知识 E", "重构表示空间"], size=28, weight="bold"),
        line(width // 2, 92, width // 2, 138),
        '<path d="M310 152 C500 170, 580 170, 760 152 L840 152 C1020 170, 1100 170, 1290 152" fill="none" stroke="#444" stroke-width="2"/>',
        '<text x="58" y="510" transform="rotate(-90 58 510)" font-family="sans-serif" font-size="34" fill="#111">多检测器感知</text>',
    ]
    xs = [110, 485, 860, 1235]
    for idx, x in enumerate(xs):
        body.append(column_block(x, 190, 255, 410, titles[idx], colors[idx], tags[idx], f"a{idx + 1}"))
        body.append(line(x + 127, 582, 320 + idx * 250, 690))
    body.extend(
        [
            rect(250, 655, 1080, 85, fill="#ffffff", stroke="#777", radius=0, dashed=True, width=1),
            multiline(135, 700, ["伪造特性", "激活向量 a"], size=28, anchor="start", weight="bold"),
            rect(650, 790, 300, 74, fill="#ffffff"),
            text(800, 838, "决策模块", size=32),
            line(800, 742, 800, 790),
            line(800, 864, 800, 930),
            text(800, 965, "输出结果", size=34, weight="bold"),
        ]
    )
    return svg_shell(width, height, "".join(body))


def build_fig2() -> str:
    width, height = 1600, 980
    colors = ["#d9e8fb", "#e5dbf4", "#fde6c7", "#f8d7d7"]
    titles = ["音素专家", "频谱图专家", "时频分析专家", "时域采样点专家"]
    tags = [
        ["映射模型", "C1", "激活阈值 t0_C1", "g(C1)"],
        ["映射模型", "C2", "激活阈值 t0_C2", "g(C2)"],
        ["映射模型", "C3", "激活阈值 t0_C3", "g(C3)"],
        ["映射模型", "C4", "激活阈值 t0_C4", "g(C4)"],
    ]
    body = [
        multiline(width // 2, 48, ["输入音频", "依据专家知识 E", "重构信号表示空间"], size=28, weight="bold"),
        line(width // 2, 92, width // 2, 138),
        '<path d="M310 152 C500 170, 580 170, 760 152 L840 152 C1020 170, 1100 170, 1290 152" fill="none" stroke="#444" stroke-width="2"/>',
        '<text x="58" y="510" transform="rotate(-90 58 510)" font-family="sans-serif" font-size="34" fill="#111">多专家感知</text>',
    ]
    xs = [110, 485, 860, 1235]
    for idx, x in enumerate(xs):
        body.append(column_block(x, 190, 255, 380, titles[idx], colors[idx], tags[idx], "Score"))
        body.append(line(x + 127, 604, 320 + idx * 250, 690))
    body.extend(
        [
            rect(250, 655, 1080, 85, fill="#ffffff", stroke="#777", radius=0, dashed=True, width=1),
            multiline(135, 700, ["伪造特性", "激活向量 a"], size=28, anchor="start", weight="bold"),
            rect(615, 790, 370, 78, fill="#ffffff"),
            text(800, 838, "分数融合层（Linear Layer）", size=30),
            line(800, 742, 800, 790),
            line(800, 868, 800, 920),
            rect(665, 922, 270, 78, fill="#ffffff"),
            text(800, 970, "Softmax", size=34),
            line(800, 1000, 800, 1042),
            text(800, 1076, "决策结果", size=36, weight="bold"),
        ]
    )
    return svg_shell(width, height, "".join(body))


def build_fig3() -> str:
    width, height = 1600, 1500
    colors = ["#d9e8fb", "#e5dbf4", "#fde6c7", "#f8d7d7"]
    titles = ["音素专家", "频谱图专家", "时频分析专家", "时域采样点专家"]
    tags = [
        ["映射模型", "C1", "激活阈值 t0_C1", "g(C1)"],
        ["映射模型", "C2", "激活阈值 t0_C2", "g(C2)"],
        ["映射模型", "C3", "激活阈值 t0_C3", "g(C3)"],
        ["映射模型", "C4", "激活阈值 t0_C4", "g(C4)"],
    ]
    body = [
        multiline(width // 2, 48, ["输入音频", "依据专家知识 E", "重构信号表示空间"], size=28, weight="bold"),
        line(width // 2, 92, width // 2, 138),
        '<path d="M310 152 C500 170, 580 170, 760 152 L840 152 C1020 170, 1100 170, 1290 152" fill="none" stroke="#444" stroke-width="2"/>',
        '<text x="58" y="510" transform="rotate(-90 58 510)" font-family="sans-serif" font-size="34" fill="#111">多专家感知</text>',
    ]
    xs = [110, 485, 860, 1235]
    for idx, x in enumerate(xs):
        body.append(column_block(x, 190, 255, 380, titles[idx], colors[idx], tags[idx], f"E{idx + 1}, u{idx + 1}"))
        body.append(line(x + 127, 604, 320 + idx * 250, 690))
    body.extend(
        [
            rect(250, 655, 1080, 85, fill="#ffffff", stroke="#777", radius=0, dashed=True, width=1),
            multiline(135, 700, ["伪造特性", "激活向量 a"], size=28, anchor="start", weight="bold"),
            rect(500, 790, 600, 86, fill="#ffffff"),
            multiline(800, 828, ["Router", "Layernorm + Linear + GELU + Dropout + Linear"], size=26),
            line(800, 742, 800, 790),
            line(800, 876, 800, 926),
            rect(560, 928, 480, 76, fill="#ffffff"),
            multiline(800, 962, ["感知路由", "route_logits = gate_logits - beta * u"], size=24),
            line(800, 1004, 800, 1046),
            rect(605, 1048, 390, 74, fill="#ffffff"),
            multiline(800, 1080, ["激活向量 a = [a1, a2, a3, a4]"], size=24),
            line(800, 1122, 800, 1164),
            rect(490, 1166, 620, 76, fill="#ffffff"),
            multiline(800, 1200, ["加权融合表示", "fused_embedding = sum(ai * Ei)"], size=24),
        ]
    )
    body.extend(
        [
            line(800, 1242, 800, 1284),
            rect(635, 1286, 330, 76, fill="#ffffff"),
            text(800, 1334, "Softmax", size=34),
            line(800, 1362, 800, 1402),
            text(800, 1438, "决策结果", size=38, weight="bold"),
        ]
    )
    return svg_shell(width, height, "".join(body))


def ensure_png(svg_path: Path) -> Path:
    png_path = svg_path.with_suffix(".png")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(svg_path), "-frames:v", "1", str(png_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return png_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "图1_多检测器感知与决策框架.svg": build_fig1(),
        "图2_V4线性层自适应加权框架.svg": build_fig2(),
        "图3_V4路由加权融合框架.svg": build_fig3(),
    }
    for name, content in figures.items():
        svg_path = OUT_DIR / name
        svg_path.write_text(content, encoding="utf-8")
        ensure_png(svg_path)
    print(f"generated {len(figures)} architecture figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
