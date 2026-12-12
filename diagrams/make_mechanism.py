#!/usr/bin/env python3
"""生成“机制+玩法结合”的示意图（中英各一版）。运行：python3 diagrams/make_mechanism.py"""
import pathlib

COLS = {0: "#252c3d", 1: "#5489c4", 2: "#6fc7b6", 3: "#9bd45f", 4: "#ef9a52", 5: "#b56fd6", 6: "#e87a9b", 7: "#f5b81e"}

def txt(x, y, s, size=18, fill="#e8eaf0", anchor="middle", weight="normal"):
    out = []
    for i, l in enumerate(s.split("\n")):
        out.append(f'<text x="{x}" y="{y+i*(size+4)}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{l}</text>')
    return "\n".join(out)

def board(x, y, cell, vals, marks=None):
    """5x5 mini board; marks: dict idx->stroke color/width"""
    s = [f'<rect x="{x-6}" y="{y-6}" width="{cell*5+12}" height="{cell*5+12}" rx="10" fill="#0d1016" stroke="#39415a"/>']
    for i, v in enumerate(vals):
        cx, cy = x + (i % 5) * cell, y + (i // 5) * cell
        s.append(f'<rect x="{cx}" y="{cy}" width="{cell-4}" height="{cell-4}" rx="6" fill="{COLS[v]}"/>')
        if v:
            s.append(f'<text x="{cx+(cell-4)/2}" y="{cy+(cell-4)/2+7}" font-size="{cell//2}" fill="#fff" text-anchor="middle" font-weight="bold">{"★" if v==7 else v}</text>')
        if marks and i in marks:
            c = marks[i]
            s.append(f'<rect x="{cx-1}" y="{cy-1}" width="{cell-2}" height="{cell-2}" rx="8" fill="none" stroke="{c}" stroke-width="3" stroke-dasharray="6 3"/>')
    return "\n".join(s)

# 例子局面：手里一张 6，放 D3（idx 12）→ C3/C4/D3 三个 6 合并变星（停在 D3）→ 与 D2/E3 两颗星连成三团 → 星爆清 3x3
BOARD = [1,1,0,0,5, 3,0,1,7,4, 4,4,6,0,7, 0,5,6,3,0, 0,4,2,5,1]

def make(lang):
    zh = lang == "zh"
    T = dict(
        exam="例子：手里一张 6" if zh else "Example: a single 6 in hand",
        place="放这里 D3" if zh else "Place at D3",
        chain="这一步连锁发生什么" if zh else "What this one move triggers",
        s1="放 6 到 D3" if zh else "Place 6 at D3",
        s2="C3·C4·D3 三个 6 合并\n升级变 ★ 停在 D3" if zh else "Three connected 6s merge\ninto ★ at D3",
        s3="三颗 ★ 连成一团\n触发星爆" if zh else "Three ★ connected\ntrigger a starburst",
        s4="清掉周围 3×3 一圈\n腾出空位（这步 +39 分）" if zh else "Clears the surrounding 3×3\n(+39 this move)",
        ledger="账本怎么给这一步打分" if zh else "How the ledger scores this move",
        p1="中间的 2×2：高数字挤成团" if zh else "Center 2×2: high tiles clustered",
        p2="星星一簇：就差一颗就成团" if zh else "Star cluster: one away from three",
        p3="周围空地：爆完有地方落子" if zh else "Surrounding space: room after the blast",
        note="（条长短为示意）" if zh else "(bar lengths illustrative)",
        pick="所以账本推演后\n选 D3 这一步" if zh else "So after simulating,\nit picks D3",
        train="训练时同一本账本怎么改" if zh else "How the same ledger learns in training",
        f1="开局：空格多" if zh else "Start: lots of space",
        f2="中局：一串 6 攒在中央" if zh else "Mid: 6s cluster centrally",
        f3="星爆：清出一片空地" if zh else "Blast: a patch clears",
        f4="高分结局" if zh else "High-score ending",
        upd="结局越好，路上走过的格局分越高；早死的扣分。逾千万局后，账本越记越准。" if zh else "Better ending → every pattern along the way gains; early death → loses. After 10M+ games the ledger is sharp.",
        cand="每个候选落点都这样算一遍，挑总分最高的" if zh else "Every candidate placement is scored this way; the best total wins",
    )
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 720" font-family="system-ui,-apple-system,\'PingFang SC\',\'Microsoft YaHei\',sans-serif">']
    parts.append('<rect width="1040" height="720" rx="16" fill="#12151c"/>')
    parts.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#60a5fa"/></marker>'
                 '<marker id="arrR" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#ff5470"/></marker></defs>')
    # 左：例子棋盘
    parts.append(txt(150, 42, T["exam"], 22, "#fff", "middle", "bold"))
    marks = {13: "#ffd34d", 8: "#f5b81e", 14: "#f5b81e", 12: "#74d97f", 17: "#74d97f"}  # D3 落点金 / 两颗星金 / 两个6绿
    parts.append(board(28, 62, 48, BOARD, marks))
    parts.append(txt(150, 322, T["place"], 19, "#ffd34d", "middle", "bold"))
    # 手牌 6
    parts.append(f'<rect x="128" y="340" width="44" height="44" rx="10" fill="{COLS[6]}"/><text x="150" y="370" font-size="24" fill="#fff" text-anchor="middle" font-weight="bold">6</text>')
    # 中：连锁链
    parts.append(txt(470, 42, T["chain"], 22, "#fff", "middle", "bold"))
    steps = [T["s1"], T["s2"], T["s3"], T["s4"]]
    y = 66
    for i, s in enumerate(steps):
        h = 34 if i == 0 else 56
        fill = "#2b2a1c" if i == 3 else "#1b2030"
        stroke = "#ffd34d" if i == 3 else "#39415a"
        parts.append(f'<rect x="345" y="{y}" width="260" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        parts.append(f'<circle cx="368" cy="{y+h/2}" r="13" fill="#2f6feb"/><text x="368" y="{y+h/2+6}" font-size="15" fill="#fff" text-anchor="middle" font-weight="bold">{i+1}</text>')
        parts.append(txt(392, y + h/2 + (2 if i==0 else -8), s, 16 if i else 18, "#e8eaf0", "start", "bold" if i in (0,3) else "normal"))
        if i < 3:
            parts.append(f'<line x1="475" y1="{y+h+2}" x2="475" y2="{y+h+16}" stroke="#60a5fa" stroke-width="3" marker-end="url(#arr)"/>')
        y += h + 18
    parts.append(txt(475, y + 8, T["cand"], 15, "#9aa3b5"))
    # 右：账本打分
    parts.append(txt(845, 42, T["ledger"], 22, "#fff", "middle", "bold"))
    parts.append(f'<rect x="645" y="62" width="370" height="300" rx="12" fill="#1b2030" stroke="#ffd34d" stroke-width="2"/>')
    rows = [(T["p1"], 150, "#74d97f"), (T["p2"], 230, "#f5b81e"), (T["p3"], 110, "#60a5fa")]
    ry = 105
    for label, w, c in rows:
        parts.append(txt(665, ry, label, 17, "#e8eaf0", "start"))
        parts.append(f'<rect x="665" y="{ry+8}" width="{w}" height="16" rx="8" fill="{c}"/>')
        ry += 62
    parts.append(txt(830, ry + 6, T["note"], 14, "#9aa3b5"))
    parts.append(txt(830, ry + 38, T["pick"], 19, "#ffd34d", "middle", "bold"))
    # 底部：训练回路
    parts.append(f'<rect x="28" y="442" width="984" height="258" rx="12" fill="#171b26" stroke="#39415a"/>')
    parts.append(txt(520, 476, T["train"], 21, "#fff", "middle", "bold"))
    frames = [
        ([0]*25, "① "+T["f1"]),
        ([0,0,0,0,0, 0,3,0,5,0, 0,4,6,6,0, 0,0,6,3,0, 0,0,2,0,0], "② "+T["f2"]),
        ([1,1,0,0,5, 3,0,1,0,4, 4,4,0,0,0, 0,5,0,3,0, 0,4,2,5,1], "③ "+T["f3"]),
        ([1,1,0,0,5, 3,0,1,0,4, 4,4,0,0,7, 0,5,0,3,0, 0,4,2,5,1], "④ "+T["f4"]),
    ]
    xs = [60, 300, 540, 780]
    for (vals, cap), x in zip(frames, xs):
        parts.append(board(x, 500, 26, vals))
        parts.append(txt(x + 62, 652, cap, 15, "#cfd6e4", "middle", "bold"))
    for x in (196, 436, 676):
        parts.append(f'<line x1="{x}" y1="566" x2="{x+52}" y2="566" stroke="#60a5fa" stroke-width="3" marker-end="url(#arr)"/>')
    
    parts.append(f'<path d="M 905 500 L 905 425 L 830 425 L 830 368" fill="none" stroke="#ff5470" stroke-width="2.5" stroke-dasharray="7 6" marker-end="url(#arr)"/>')
    parts.append(txt(520, 688, T["upd"], 16, "#ff8f7d"))
    parts.append("</svg>")
    return "\n".join(parts)

ROOT = pathlib.Path(__file__).resolve().parent.parent
(ROOT / "diagrams" / "mechanism.zh.svg").write_text(make("zh"), encoding="utf-8")
(ROOT / "diagrams" / "mechanism.en.svg").write_text(make("en"), encoding="utf-8")
print("written diagrams/mechanism.{zh,en}.svg")
