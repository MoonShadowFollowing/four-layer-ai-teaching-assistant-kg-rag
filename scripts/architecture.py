"""生成 docs/figures/architecture.svg：五视图 + 四层架构示意图（纯标准库）。

用法：
    python scripts/architecture.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures" / "architecture.svg"
FONT = "Microsoft YaHei"
W, H = 1240, 820

ACCENT = "#2F6BFF"
GREEN = "#11A683"
ORANGE = "#F59E4A"
PURPLE = "#8B5CF6"
INK = "#102A43"
MUTED = "#64798A"
BORDER = "#DCE5EE"
BG = "#F8FAFF"


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(parts, x, y, w, h, title, lines, color, fill=BG):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{color}" stroke-width="2"/>')
    parts.append(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{color}"/>')
    parts.append(f'<text x="{x + 20}" y="{y + 34}" font-family="{FONT}" font-size="21" font-weight="700" fill="{INK}">{esc(title)}</text>')
    for i, line in enumerate(lines):
        parts.append(f'<text x="{x + 20}" y="{y + 64 + i * 26}" font-family="{FONT}" font-size="15" fill="{MUTED}">{esc(line)}</text>')


def arrow(parts, x1, y1, x2, y2, label=""):
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#94A3B8" stroke-width="2"/>')
    parts.append(f'<path d="M{x2} {y2} l-8 -5 l0 10 z" fill="#94A3B8"/>')
    if label:
        parts.append(f'<text x="{(x1 + x2) / 2 + 10}" y="{(y1 + y2) / 2 + 4}" font-family="{FONT}" font-size="14" fill="{MUTED}">{esc(label)}</text>')


def main() -> Path:
    p = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img">',
        "<title>四层教学助理：五个视图与对应模块</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="48" y="58" font-family="{FONT}" font-size="30" font-weight="700" fill="{INK}">四层教学助理：从课堂规则到跨语言证据问答</text>',
        f'<text x="48" y="90" font-family="{FONT}" font-size="16" fill="{MUTED}">全部运行在本机 127.0.0.1:8766，只用 Python 标准库；torch 仅小样本真实训练需要。</text>',
    ]

    # 视图层
    views = [
        ("视图一 学习风险", ["四路推理 + 补学链", "#learner"], ACCENT),
        ("视图二 多跳问答", ["搜索树逐步回放", "#search"], ACCENT),
        ("视图三 压力与失败", ["表 3-1/3-2/4-1 + 图", "#experiments"], ACCENT),
        ("视图四 小样本机制", ["免训练模拟 + 真实", "#fewshot"], ACCENT),
        ("视图五 跨语言校验", ["检索 + 生成 + 逐句", "#crossrag"], ACCENT),
    ]
    vw, gap = 216, 16
    for i, (title, lines, color) in enumerate(views):
        box(p, 48 + i * (vw + gap), 116, vw, 104, title, lines, color)

    arrow(p, W / 2, 226, W / 2, 262)
    p.append(f'<text x="{W / 2 + 18}" y="250" font-family="{FONT}" font-size="14" fill="{MUTED}">web/ 五个视图共用同一套 JSON 接口</text>')

    # 服务层
    box(p, 48, 268, W - 96, 74, "本机服务 app.py", ["ThreadingHTTPServer · 12 个只读/查询接口 · 来源校验 · 静态白名单 + 只读 SVG"], GREEN)
    arrow(p, W / 2, 348, W / 2, 384)

    # 四层
    layers = [
        ("决策层 decision/", ["41 条专家规则 · 贝叶斯网络 · Mamdani 模糊推理 · 融合门控", "条件索引把平均检查次数从 41.00 降到 5.98"], ACCENT),
        ("搜索层 search/", ["BFS · 手工 A* · GA A* · GA+学习评估 · 混合架构 · MCTS", "10 实体 / 81 题，输出路径、扩展数与搜索树"], GREEN),
        ("表征层 fewshot/", ["ResNet12 · MAML · 校准与原型更新（需 torch 训练）", "300 步预算的初步结果，接近 5-way 随机水平"], ORANGE),
        ("生成校验层 crossrag/", ["32 维共享编码检索 · 候选重排 · 逐句事实校验", "数字/否定/未登录词/文档错配四类风险，可接本机 Ollama"], PURPLE),
    ]
    lw = (W - 96 - 3 * gap) / 4
    for i, (title, lines, color) in enumerate(layers):
        box(p, 48 + i * (lw + gap), 392, lw, 132, title, lines, color)

    arrow(p, W / 2, 530, W / 2, 566)

    # 数据层
    box(p, 48, 572, 520, 110, "结果与证据（版本化提交）",
        ["results/*.json 与 3 张 SVG：决策层/搜索层", "crossrag/*.json：检索、压力、Ollama 消融"], MUTED)
    box(p, 600, 572, W - 648, 110, "复现脚本",
        ["scripts/figures.py 由结果 JSON 生成图表", "scripts/check_all.py 一次跑完不依赖 torch 的检查"], MUTED)

    p.append(f'<text x="48" y="740" font-family="{FONT}" font-size="15" fill="{MUTED}">教学助理的每一层都有独立脚本与结果文件；网页只读结果，不在浏览器里重算实验。</text>')
    p.append(f'<text x="48" y="768" font-family="{FONT}" font-size="15" fill="{MUTED}">所有数据均为课程自建或固定种子模拟，结论仅用于验证算法行为，不代表真实学生分布或语言能力评测。</text>')
    p.append("</svg>")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(p), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(main())
