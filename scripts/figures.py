"""从结果 JSON 生成课程报告所需的柱状图（纯标准库，输出 SVG）。

生成的图表都是"读数即所得"：纵轴最大值、数值标签直接取自结果文件，
不在图里写死任何数字，因此重跑实验后图表会自动更新。

用法：
    python scripts/figures.py
输出：
    results/search_expansions.svg   表 4-1 / 图 4-1：六种算法平均扩展次数
    results/stress_detection.svg    表 6-2 / 图 6-1：五类草稿的风险检出
    results/ollama_ablation.svg     表 6-3：本地大模型四组消融
    results/fewshot_accuracy.svg    表 5-1 / 图 5-1：小样本方法准确率
"""
from __future__ import annotations

import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
WIDTH, HEIGHT = 960, 500
LEFT, TOP, RIGHT, BOTTOM = 96, 92, 40, 96
COLORS = ["#2F6BFF", "#11A683", "#F59E4A", "#8B5CF6"]
FONT = "Microsoft YaHei"


def fmt(value, decimals=2):
    """四舍五入（half-up），与报告表格的取整方式保持一致。"""
    q = Decimal(1).scaleb(-decimals)
    return str(Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP))


def load(*parts):
    return json.loads(ROOT.joinpath(*parts).read_text(encoding="utf-8"))


def bar_chart(path, title, labels, series, suffix="", ymax=None, decimals=1, tick_step=None):
    """series: [(名称, [数值...])]，按组并列柱。"""
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    peak = max(max(values) for _, values in series) or 1
    if ymax:
        top = ymax
    else:
        raw = peak * 1.18
        magnitude = 10 ** math.floor(math.log10(raw))
        top = math.ceil(raw / magnitude) * magnitude
    if tick_step:
        ticks = round(top / tick_step)
        step = tick_step
    else:
        ticks = 5
        step = top / 5
    group = plot_w / len(labels)
    bar_w = group * 0.62 / len(series)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" role="img">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{LEFT}" y="38" font-family="{FONT}" font-size="24" font-weight="700" fill="#102A43">{title}</text>']
    for i, (name, _) in enumerate(series):
        x = LEFT + i * 190
        parts.append(f'<rect x="{x}" y="56" width="13" height="13" rx="3" fill="{COLORS[i % 4]}"/>')
        parts.append(f'<text x="{x + 20}" y="68" font-family="{FONT}" font-size="15" fill="#334155">{name}</text>')
    for t in range(ticks + 1):
        value = step * t
        y = TOP + plot_h * (1 - t / ticks)
        parts.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{WIDTH - RIGHT}" y2="{y:.1f}" stroke="#E4EBF3"/>')
        parts.append(f'<text x="{LEFT - 14}" y="{y + 5:.1f}" text-anchor="end" font-family="{FONT}" font-size="14" fill="#64748B">{fmt(value, 0)}</text>')
    for i, label in enumerate(labels):
        base = LEFT + group * i + (group - bar_w * len(series)) / 2
        for j, (_, values) in enumerate(series):
            value = values[i]
            h = plot_h * value / top
            x, y = base + bar_w * j, TOP + plot_h - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w * 0.86:.1f}" height="{h:.1f}" rx="5" fill="{COLORS[j % 4]}"/>')
            text = f"{fmt(value, decimals)}{suffix}"
            parts.append(f'<text x="{x + bar_w * 0.43:.1f}" y="{y - 9:.1f}" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="#102A43">{text}</text>')
        parts.append(f'<text x="{LEFT + group * i + group / 2:.1f}" y="{HEIGHT - 52}" text-anchor="middle" font-family="{FONT}" font-size="15" fill="#334155">{label}</text>')
    parts.append(f'<line x1="{LEFT}" y1="{TOP + plot_h}" x2="{WIDTH - RIGHT}" y2="{TOP + plot_h}" stroke="#94A3B8"/>')
    parts.append("</svg>")
    path.write_text("".join(parts), encoding="utf-8")
    return path


def search_expansions():
    default = load("results", "metrics.json")
    stress = load("results", "stress_budget8.json")
    order = ["BFS", "A*_manual", "A*_GA", "A*_GA_ML", "Hybrid", "MCTS"]
    names = {"BFS": "BFS", "A*_manual": "手工 A*", "A*_GA": "GA A*", "A*_GA_ML": "GA A*+分类器",
             "Hybrid": "混合架构", "MCTS": "MCTS"}
    labels = [names[k] for k in order]
    return bar_chart(RESULTS / "search_expansions.svg",
                     "六种多跳算法平均扩展次数（81 道模板题，测试集 16 题）",
                     labels,
                     [("默认预算 160", [default[k]["expanded"] for k in order]),
                      ("压力预算 8", [stress[k]["expanded"] for k in order])],
                     decimals=2)


def stress_detection():
    data = load("crossrag", "stress.json")
    labels = list(data["counts"])
    return bar_chart(RESULTS / "stress_detection.svg",
                     "五类受控草稿的风险检出条数（每组 12 条）",
                     labels,
                     [("整段检查", [data["counts"][k] for k in labels]),
                      ("增加逐句检查", [data["after"][k] for k in labels])],
                     suffix=" 条", ymax=12, decimals=0, tick_step=3)


def ollama_ablation():
    data = load("crossrag", "ollama_results.json")
    summary = data["summary"]
    groups = ["1_extractive_baseline", "2_ollama_no_rag", "3_rag_ollama_unguarded", "4_rag_ollama_verified"]
    labels = ["抽取式基线", "本地模型直答", "RAG 未校验", "RAG 加校验"]
    return bar_chart(RESULTS / "ollama_ablation.svg",
                     f"本地大模型消融：{data['model']}（26 道测试题）",
                     labels,
                     [("可答题支持率", [summary[g]["answerable_supported_acc"] * 100 for g in groups]),
                      ("实质风险率", [summary[g]["substantive_risk_rate"] * 100 for g in groups])],
                     suffix="%", ymax=100, tick_step=20)


def fewshot_accuracy():
    data = load("fewshot", "真实实验汇总.json")
    rows = data["rows"]
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    table = {(row["shot"], row["method"]): row["accuracy"] * 100 for row in rows}
    short = {"普通ResNet12分类头": "普通分类头", "普通ResNet12原型": "普通原型", "我们的普通原型": "我们的原型",
             "我们的校准": "校准", "我们的原型更新": "原型更新", "我们的联合方案": "联合方案"}
    return bar_chart(RESULTS / "fewshot_accuracy.svg",
                     f"小样本方法 1-shot / 5-shot 准确率（每方法 {data['episodes_each']} 个 episode）",
                     [short.get(m, m) for m in methods],
                     [("1-shot", [table[("1", m)] for m in methods]),
                      ("5-shot", [table[("5", m)] for m in methods])],
                     suffix="%")


if __name__ == "__main__":
    for builder in (search_expansions, stress_detection, ollama_ablation, fewshot_accuracy):
        print(builder())
