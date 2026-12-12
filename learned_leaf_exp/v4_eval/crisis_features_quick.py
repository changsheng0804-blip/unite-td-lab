"""危机状态细特征判别力探针（诊断用，非正式实验结论）。

生成 24 局 V31 Mode2 对局（种子 33001..33024，诊断集），逐回合保存完整棋盘，
计算决策时可见的细特征，在危机子集（empty<=10, turn>=20）内按
「其后 30 步内死亡」算每个特征的 AUC（秩Mann-Whitney），并输出骤死子集轨迹。
运行：python3 learned_leaf_exp/v4_eval/crisis_features_quick.py
"""
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, NEIGHBORS4, ALL_ADJ_EDGES
from engine.search import _legal_raw_placements
from muse_ember_test.game_ui.server import V31Policy


def features(grid, piece):
    empty_cells = [i for i in range(25) if grid[i] == 0]
    empty = len(empty_cells)
    adj = sum(1 for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0)
    # 空位连通分量
    seen = set(); comps = []
    for s in empty_cells:
        if s in seen: continue
        stack = [s]; seen.add(s); size = 0
        while stack:
            c = stack.pop(); size += 1
            for nb in NEIGHBORS4[c]:
                if grid[nb] == 0 and nb not in seen:
                    seen.add(nb); stack.append(nb)
        comps.append(size)
    largest = max(comps) if comps else 0
    islands = sum(1 for c in comps if c == 1)
    # 星连通分量
    star_cells = [i for i in range(25) if grid[i] == 7]
    seen = set(); scomps = []
    for s in star_cells:
        if s in seen: continue
        stack = [s]; seen.add(s); size = 0
        while stack:
            c = stack.pop(); size += 1
            for nb in NEIGHBORS4[c]:
                if grid[nb] == 7 and nb not in seen:
                    seen.add(nb); stack.append(nb)
        scomps.append(size)
    scomps.sort(reverse=True)
    def has_empty_nb(i): return any(grid[n] == 0 for n in NEIGHBORS4[i])
    # cov：有相邻同数对且至少一格旁有空位的数字种类数
    cov = set(); pair_ready = 0; six_ready = 0
    seen2 = set()
    for i in range(25):
        v = grid[i]
        if v == 0 or i in seen2: continue
        grp = [i]; seen2.add(i)
        for h in range(len(grp)):
            for nb in NEIGHBORS4[grp[h]]:
                if grid[nb] == v and nb not in seen2:
                    seen2.add(nb); grp.append(nb)
        if len(grp) >= 2 and any(has_empty_nb(c) for c in grp):
            cov.add(v)
            if len(grp) == 2:
                pair_ready += 1
                if v == 6: six_ready += 1
    # 死块：无空邻居且无同数邻居（不被星爆则永远不动）
    dead = 0
    for i in range(25):
        v = grid[i]
        if v and not has_empty_nb(i) and all(grid[n] != v for n in NEIGHBORS4[i]):
            dead += 1
    n5 = sum(1 for v in grid if v == 5); n6 = sum(1 for v in grid if v == 6)
    # 机动性：合法落点数（按手牌）
    legal = 0
    if piece is not None:
        legal = len(_legal_raw_placements(grid, piece.kind, piece.num1, piece.num2 or 0))
    return dict(
        empty=empty, adj=adj, largest=largest, islands=islands, ncomp=len(comps),
        stars=len(star_cells), star_comps=len(scomps), star_max=scomps[0] if scomps else 0,
        isolated_stars=sum(1 for c in scomps if c == 1),
        cov=len(cov), pair_ready=pair_ready, six_ready=six_ready,
        dead=dead, n5=n5, n6=n6, high_cong=n5 + n6 + len(star_cells),
        legal=legal,
    )


def best_delta_1ply(fs, piece):
    best = 0
    for a, i1, n1, i2, n2 in _legal_raw_placements(fs.grid, piece.kind, piece.num1, piece.num2 or 0):
        _, d, _, _ = apply_placement(fs, i1, n1, i2, n2)
        if d > best: best = d
    return best


def auc(labels, vals):
    # Mann-Whitney AUC（含并列平均秩）
    pairs = sorted(zip(vals, labels))
    ranks = {}
    i = 0
    rank_of = [0] * len(pairs)
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]: j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1): rank_of[k] = avg
        i = j + 1
    pos = sum(labels); neg = len(labels) - pos
    if pos == 0 or neg == 0: return float("nan")
    rank_sum_pos = sum(rank_of[k] for k in range(len(pairs)) if pairs[k][1])
    return (rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg)


def main():
    pol = V31Policy(search_mode=2)
    games = []
    for seed in range(33001, 33025):
        eng = UniteEngine(seed=seed, record_history=False)
        recs = []
        while not eng.game_over:
            g = [v for row in eng.grid for v in row]
            recs.append(dict(turn=eng.turn, grid=g, piece=eng.current_piece,
                             rr=eng.rerolls_left, score=eng.score,
                             tags=[t for row in eng.tags for t in row], tc=eng.tag_counter))
            eng.step(pol.select_action(eng))
        games.append((seed, eng.score, recs))
        print(f"seed {seed}: score={eng.score} turns={eng.turn}", flush=True)

    # 危机子集：empty<=10 且 turn>=20
    rows = []
    for seed, final_score, recs in games:
        total = recs[-1]["turn"] + 1 if recs else 0
        for idx, r in enumerate(recs):
            f = features(r["grid"], r["piece"])
            rem = total - 1 - r["turn"]
            recov = rem > 100 and any(features(recs[j]["grid"], recs[j]["piece"])["empty"] >= 9 for j in range(idx, min(len(recs), idx + 51)))
            rows.append((seed, r["turn"], f, rem, recov, r))
    crisis = [x for x in rows if x[2]["empty"] <= 10 and x[1] >= 20]
    print(f"\ncrisis states: {len(crisis)}  death<=30: {sum(1 for x in crisis if x[3]<=30)}  recover: {sum(1 for x in crisis if x[4])}")

    feat_names = ["empty", "adj", "largest", "islands", "ncomp", "stars", "star_comps", "star_max",
                  "isolated_stars", "cov", "pair_ready", "six_ready", "dead", "n5", "n6", "high_cong", "legal"]
    print("\n== AUC（预测其后30步死亡；0.5=无判别，>0.5=值越大越危险，<0.5=值越大越安全）==")
    labels = [1 if x[3] <= 30 else 0 for x in crisis]
    res = []
    for fn in feat_names:
        a = auc(labels, [x[2][fn] for x in crisis])
        res.append((abs(a - 0.5), fn, a))
    for _, fn, a in sorted(res, reverse=True):
        d = [x[2][fn] for x in crisis if x[3] <= 30]; s = [x[2][fn] for x in crisis if x[3] > 30]
        print(f"  {fn:>15} AUC={a:.3f}  death<=30中位={st.median(d):.1f}  survive中位={st.median(s):.1f}")

    # 危机子集上的一步最优合并分（仅 empty<=8 的状态算，控成本）
    sub = [x for x in crisis if x[2]["empty"] <= 8]
    if sub:
        bd = []
        for seed, turn, f, rem, recov, r in sub:
            fs = FastState(r["grid"][:], r["tags"][:], r["tc"], r["score"], r["rr"], f["empty"])
            bd.append((best_delta_1ply(fs, r["piece"]), rem))
        l2 = [1 if rem <= 30 else 0 for _, rem in bd]
        print(f"\nbest1plyDelta (empty<=8, n={len(bd)}): AUC={auc(l2, [b for b,_ in bd]):.3f} "
              f"death组中位best={st.median([b for b,rem in bd if rem<=30])} survive组中位best={st.median([b for b,rem in bd if rem>30])}")

    print("\n== 骤死子集轨迹（总回合<250 且 T-25 empty>=12）：特征均值 ==")
    sudden = [(s, recs) for s, fs_, recs in games if len(recs) < 250 and len(recs) > 25 and features(recs[-26]["grid"], recs[-26]["piece"])["empty"] >= 12]
    print(f"n={len(sudden)}")
    if sudden:
        for lbl, off in [("T-25", -26), ("T-15", -16), ("T-10", -11), ("T-5", -6)]:
            fs_ = [features(g[off]["grid"], g[off]["piece"]) for _, g in sudden]
            print(f" {lbl}: empty={st.mean([f['empty'] for f in fs_]):5.1f} largest={st.mean([f['largest'] for f in fs_]):5.1f} "
                  f"islands={st.mean([f['islands'] for f in fs_]):4.1f} adj={st.mean([f['adj'] for f in fs_]):5.1f} "
                  f"star_comps={st.mean([f['star_comps'] for f in fs_]):4.1f} isoStars={st.mean([f['isolated_stars'] for f in fs_]):4.1f} "
                  f"cov={st.mean([f['cov'] for f in fs_]):4.1f} dead={st.mean([f['dead'] for f in fs_]):4.1f} highCong={st.mean([f['high_cong'] for f in fs_]):5.1f} legal={st.mean([f['legal'] for f in fs_]):5.1f}")


if __name__ == "__main__":
    main()
