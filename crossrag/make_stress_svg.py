from pathlib import Path

cats = [
    ("正确原文", "(应放行)", 0, 0),
    ("篡改数字", "", 12, 12),
    ("追加否定", "", 12, 12),
    ("整篇错配", "", 12, 12),
    ("混合拼接", "(关键对比)", 0, 12),
]

W, H = 760, 420
LEFT, TOP, BOTTOM = 80, 95, 335  # 240px 高度，每1例=20px
SLOT_W = 128

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:\'Microsoft YaHei\',sans-serif;">',
    f'<text x="{W//2}" y="30" text-anchor="middle" font-size="16" font-weight="bold" fill="#1e293b">五类事实篡改压力测试检出数对比（每类 12 例，共 60 例）</text>',
    '<rect x="200" y="48" width="14" height="14" fill="#94a3b8" rx="2"/>',
    '<text x="220" y="60" font-size="13" fill="#334155">整段判定检出风险数</text>',
    '<rect x="410" y="48" width="14" height="14" fill="#2563eb" rx="2"/>',
    '<text x="430" y="60" font-size="13" fill="#334155">逐句校验检出风险数</text>',
]

# 网格线与Y轴刻度
for v in (0, 3, 6, 9, 12):
    y = BOTTOM - v * 20
    stroke = "#334155" if v == 0 else "#e2e8f0"
    lines.append(f'<line x1="{LEFT}" y1="{y}" x2="720" y2="{y}" stroke="{stroke}" stroke-width="1"/>')
    lines.append(f'<text x="{LEFT - 10}" y="{y + 4}" text-anchor="end" font-size="12" fill="#475569">{v}</text>')

lines.append(f'<line x1="{LEFT}" y1="{TOP}" x2="{LEFT}" y2="{BOTTOM}" stroke="#334155" stroke-width="1"/>')
lines.append(f'<text x="28" y="{(TOP + BOTTOM)//2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 28 {(TOP + BOTTOM)//2})">检出风险样本数 (例)</text>')

for i, (name, sub, whole_v, sent_v) in enumerate(cats):
    cx = LEFT + i * SLOT_W + SLOT_W // 2
    # 柱1：整段判定
    h1 = whole_v * 20
    y1 = BOTTOM - h1
    lines.append(f'<rect x="{cx - 34}" y="{y1}" width="30" height="{h1}" fill="#94a3b8" rx="2"/>')
    lines.append(f'<text x="{cx - 19}" y="{y1 - 6}" text-anchor="middle" font-size="12" font-weight="bold" fill="#475569">{whole_v}</text>')
    # 柱2：逐句校验
    h2 = sent_v * 20
    y2 = BOTTOM - h2
    color2 = "#dc2626" if (whole_v == 0 and sent_v == 12) else "#2563eb"
    lines.append(f'<rect x="{cx + 4}" y="{y2}" width="30" height="{h2}" fill="{color2}" rx="2"/>')
    lines.append(f'<text x="{cx + 19}" y="{y2 - 6}" text-anchor="middle" font-size="12" font-weight="bold" fill="{color2}">{sent_v}</text>')
    # X轴标签
    lines.append(f'<text x="{cx}" y="{BOTTOM + 24}" text-anchor="middle" font-size="13" fill="#1e293b">{name}</text>')
    if sub:
        lines.append(f'<text x="{cx}" y="{BOTTOM + 44}" text-anchor="middle" font-size="11" fill="#64748b">{sub}</text>')

lines.append('</svg>')
Path('stress_chart.svg').write_text('\n'.join(lines), encoding='utf-8')
print('已生成 stress_chart.svg')