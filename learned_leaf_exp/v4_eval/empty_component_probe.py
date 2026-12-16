"""空格连通块整体结构探针：多格连成片的形状对 30 步死亡的判别力。

生成 Mode2 对局（seed 33001–33024，与 crisis_features_quick 同批诊断种子），
逐回合计算空连通块级特征，在危机子集（empty<=10, turn>=20）内按 empty 档
（5–8 / ≤4）分别算 AUC，与单格插座总量（socket_val）对照。
运行：python3 learned_leaf_exp/v4_eval/empty_component_probe.py
"""
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crisis_features_quick import auc  # noqa: E402
from engine import UniteEngine
from engine.fast_sim import NEIGHBORS4
from muse_ember_test.game_ui.server import V31Policy


def comp_features(grid):
    empties = [i for i in range(25) if grid[i] == 0]
    seen = set(); comps = []
    for s in empties:
        if s in seen: continue
        stack = [s]; seen.add(s); cells = []
        while stack:
            c = stack.pop(); cells.append(c)
            for nb in NEIGHBORS4[c]:
                if grid[nb] == 0 and nb not in seen:
                    seen.add(nb); stack.append(nb)
        comps.append(cells)
    comps.sort(key=len, reverse=True)
    sizes = [len(c) for c in comps]
    largest = sizes[0] if sizes else 0
    second = sizes[1] if len(sizes) > 1 else 0
    total = sum(sizes) or 1
    # 集中度（Herfindahl）：空位越集中在一块越接近 1
    herf = sum((s / total) ** 2 for s in sizes) if sizes else 0
    # 最大块形状：宽高、中心距离
    if comps:
        lc = comps[0]
        rows = [i // 5 for i in lc]; cols = [i % 5 for i in lc]
        span = (max(rows) - min(rows) + 1) * (max(cols) - min(cols) + 1)
        compact = len(lc) / span if span else 0
        dist_center = min(abs(i % 5 - 2) + abs(i // 5 - 2) for i in lc)
        # 与星群相邻的空位块大小（可用储备里连着星的）
        star_touch = 0
        for c in comps:
            if any(grid[nb] == 7 for cell in c for nb in NEIGHBORS4[cell]):
                star_touch = max(star_touch, len(c))
        # 关节点数（整图）：占掉某空位后空连通块增加
        base = len(comps); artic = 0
        for e in empties:
            g2 = grid[:]; g2[e] = 99
            seen2 = set(); cnt = 0
            for s2 in empties:
                if s2 == e or s2 in seen2: continue
                cnt += 1; stack = [s2]; seen2.add(s2)
                while stack:
                    cc = stack.pop()
                    for nb in NEIGHBORS4[cc]:
                        if g2[nb] == 0 and nb not in seen2:
                            seen2.add(nb); stack.append(nb)
            if cnt > base: artic += 1
    else:
        span = compact = dist_center = star_touch = artic = 0
    # 单格插座总量（对照基线）
    socket_val = 0
    for e in empties:
        c = Counter(grid[n] for n in NEIGHBORS4[e] if grid[n] != 0)
        socket_val += max(c.values()) if c else 0
    return dict(largest=largest, second=second, herf=herf, ncomp=len(comps),
                compact=compact, dist_center=dist_center, star_touch=star_touch,
                artic=artic, socket_val=socket_val, empty=len(empties),
                ratio12=(largest / second if second else 9.0))


def main():
    pol = V31Policy(search_mode=2)
    rows = []
    for seed in range(33001, 33025):
        eng = UniteEngine(seed=seed, record_history=False)
        recs = []
        while not eng.game_over:
            g = [v for row in eng.grid for v in row]
            recs.append((eng.turn, g))
            eng.step(pol.select_action(eng))
        total = len(recs)
        for turn, g in recs:
            if turn < 20: continue
            f = comp_features(g)
            if f["empty"] <= 10:
                rows.append((turn, f, total - 1 - turn))
        print(f"seed {seed} score={eng.score} turns={eng.turn} crisisRows={len(rows)}", flush=True)

    labels = [1 if r[2] <= 30 else 0 for r in rows]
    print(f"\ncrisis states={len(rows)} death30={sum(labels)}")
    feats = ["largest", "second", "herf", "ncomp", "compact", "dist_center", "star_touch", "artic", "socket_val", "ratio12"]
    print("\n== 总体 AUC（预测30步内死亡）==")
    for fn in feats:
        a = auc(labels, [r[1][fn] for r in rows])
        print(f"  {fn:>14} AUC={a:.3f}")
    for name, cond in [("empty5-8", lambda f: 5 <= f["empty"] <= 8), ("empty<=4", lambda f: f["empty"] <= 4)]:
        sub = [r for r in rows if cond(r[1])]
        lab = [1 if r[2] <= 30 else 0 for r in sub]
        if 0 < sum(lab) < len(lab):
            print(f"\n-- {name} n={len(sub)} death30={sum(lab)}")
            for fn in feats:
                print(f"  {fn:>14} AUC={auc(lab, [r[1][fn] for r in sub]):.3f}")


if __name__ == "__main__":
    main()
