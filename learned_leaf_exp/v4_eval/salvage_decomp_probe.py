"""可救度拆解探针：把「差一张就合并」的机会存量拆成可命名分量，看各自与 die50 的关系。

状态：Mode2 对局（seed 31001 起）中 empty∈{8,9,10} 且 turn>=150 的状态（间隔>=80 步，最多 60 个）。
分量（决策时可见、纯盘面计算）：
  cov_ready     ：有「同数对且带空邻」的数字种类数（基线对照）
  cov_hi        ：其中 v>=4 的种类数（高值接口）
  p_hit1        ：下一手 21 种来牌中存在合并步的概率（按真实发牌概率加权）
  p_blast1      ：下一手能触发星爆的概率
  mu1_freed     ：下一手期望最大回收格数 Σ p·max_a recovered(s,deal,a)
  diversity     ：ready 数字种类数（同 cov，但单列作多样性口径）
  chain_p       ：下一手能触发 ≥2 步连锁（合并+合并/星爆）的概率
结局：每状态 16 条 CRN 发牌 × Mode0 续打，die50 = 50 步内触底/死亡比例。
运行：python3 learned_leaf_exp/v4_eval/salvage_decomp_probe.py
"""
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair, NEIGHBORS4
from muse_ember_test.game_ui.server import V31Policy
from crisis_features_quick import auc
from rotten_state_formal import rollout as _unused  # noqa: F401  (确保依赖模块可导入)
from reroll_cf_quick import piece_from_uniforms, fake_from

pol2 = V31Policy(search_mode=2)
pol0 = V31Policy(search_mode=0)


def deal_outcomes(grid):
    """(piece模板, 概率) 列表：单块 6 种 + 双块 15 种；孤岛时只有单块。"""
    if not has_adjacent_empty_pair(grid):
        return [(SimpleNamespace(kind="single", num1=v, num2=None), 1 / 6) for v in range(1, 7)]
    out = [(SimpleNamespace(kind="single", num1=v, num2=None), 1 / 18) for v in range(1, 7)]
    for a in range(1, 7):
        for b in range(a + 1, 7):
            out.append((SimpleNamespace(kind="double", num1=a, num2=b), 2 / 45))
            out.append((SimpleNamespace(kind="double", num1=b, num2=a), 1 / 45))  # 有序对各半权重合并计入同组合
    # 双块有序：{a,b} 总概率 2/45，与两条各 1/45 等价（此处用无序权重 2/45 并只展开一种顺序的落点枚举含双向，简化为有序各 1/45）
    return out


def placements_for(fs, piece):
    empties = [i for i in range(25) if fs.grid[i] == 0]
    if piece.kind == "single":
        for i in empties:
            yield (i, piece.num1, -1, 0)
    else:
        for i in empties:
            for nb in NEIGHBORS4[i]:
                if nb > i and fs.grid[nb] == 0:
                    yield (i, piece.num1, nb, piece.num2)
                    yield (nb, piece.num2, i, piece.num1)


def indicators(fs):
    grid = fs.grid
    # cov 按等级
    seen = set(); ready_vals = []
    for i in range(25):
        v = grid[i]
        if v == 0 or i in seen: continue
        grp = [i]; seen.add(i)
        for h in range(len(grp)):
            for nb in NEIGHBORS4[grp[h]]:
                if grid[nb] == v and nb not in seen:
                    seen.add(nb); grp.append(nb)
        if len(grp) >= 2 and any(grid[n] == 0 for c in grp for n in NEIGHBORS4[c]):
            ready_vals.append(v)
    cov = len(set(ready_vals))
    cov_hi = len({v for v in ready_vals if v >= 4})
    # 21 种来牌逐个算最优一步
    p_hit = p_blast = mu1 = p_chain = 0.0
    for deal, pr in deal_outcomes(grid):
        best_rec = -1; best_bl = 0; best_chain = 0
        for (i1, n1, i2, n2) in placements_for(fs, deal):
            if i2 < 0:
                ns, d, b, c = apply_placement(fs, i1, n1)
                placed = 1
            else:
                ns, d, b, c = apply_placement(fs, i1, n1, i2, n2)
                placed = 2
            rec = (ns.empty_count - fs.empty_count) + placed
            if rec > best_rec: best_rec = rec
            if b > best_bl: best_bl = b
            # 连锁粗判：得分步数用 d>0 且 (合并数无法从返回值数)；以 rec>=3 或 b>0 近似为强连锁
            if rec >= 3 or b > 0: best_chain = 1
        if best_rec > 0: p_hit += pr
        if best_bl > 0: p_blast += pr
        if best_chain: p_chain += pr
        mu1 += pr * max(best_rec, 0)
    return dict(cov=cov, cov_hi=cov_hi, p_hit1=p_hit, p_blast1=p_blast, mu1=mu1, p_chain=p_chain, diversity=cov)


def cont_rollout(snap, deal_us, cap=50):
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0; placed = 0
    while placed < cap and fs.empty_count > 1:
        fake = fake_from(fs, piece, fs.rerolls_left)
        act = pol0.select_action(fake)
        if act.kind == "reroll":
            if fs.rerolls_left <= 0: break
            fs.rerolls_left -= 1
            piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
            continue
        if act.kind == "place_single":
            i1 = act.first[1] * 5 + act.first[0]
            fs, *_ = apply_placement(fs, i1, piece.num1)
        else:
            i1 = act.first[1] * 5 + act.first[0]; i2 = act.second[1] * 5 + act.second[0]
            fs, *_ = apply_placement(fs, i1, piece.num1, i2, piece.num2 or 0)
        placed += 1
        if fs.empty_count == 0: break
        piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
    return placed if fs.empty_count <= 1 else None


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]: j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1): r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.median(ry) and st.mean(ry)
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float("nan")


def ols_r2(X, y):
    # X: list[list[float]]（不含截距列）；正规方程 + 高斯消元，带微小岭正则
    n = len(y); k = len(X[0]) + 1
    A = [[1.0] + list(row) for row in X]
    M = [[sum(A[t][i] * A[t][j] for t in range(n)) + (1e-6 if i == j else 0.0) for j in range(k)] for i in range(k)]
    b = [sum(A[t][i] * y[t] for t in range(n)) for i in range(k)]
    for c in range(k):
        piv = max(range(c, k), key=lambda r: abs(M[r][c])); M[c], M[piv] = M[piv], M[c]; b[c], b[piv] = b[piv], b[c]
        for r in range(k):
            if r != c and M[c][c] != 0:
                f = M[r][c] / M[c][c]
                for j in range(c, k): M[r][j] -= f * M[c][j]
                b[r] -= f * b[c]
    beta = [b[i] / M[i][i] if M[i][i] else 0.0 for i in range(k)]
    pred = [sum(A[t][i] * beta[i] for i in range(k)) for t in range(n)]
    ym = sum(y) / n
    ss_res = sum((y[t] - pred[t]) ** 2 for t in range(n)); ss_tot = sum((v - ym) ** 2 for v in y)
    return (1 - ss_res / ss_tot if ss_tot else float("nan")), beta


def main():
    states = []
    seed = 31001
    while len(states) < 60 and seed <= 31200:
        eng = UniteEngine(seed=seed, record_history=False)
        taken = []
        while not eng.game_over and len(states) < 60:
            if eng.turn >= 150 and eng.empty_count() in (8, 9, 10) and all(eng.turn - t >= 80 for t in taken):
                taken.append(eng.turn)
                fs0 = FastState.from_engine(eng)
                snap = SimpleNamespace(grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                                       score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs0.empty_count,
                                       piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2),
                                       seed=seed, turn=eng.turn)
                states.append(snap)
            eng.step(pol2.select_action(eng))
        seed += 1
    print(f"states={len(states)}", flush=True)

    rows = []
    for si, snap in enumerate(states):
        fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
        ind = indicators(fs)
        deaths = 0
        for rep in range(16):
            rng = random.Random(99000 + si * 100 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(200)]
            if cont_rollout(snap, deal_us) is not None: deaths += 1
        ind["die50"] = deaths / 16
        ind["empty"] = snap.empty_count
        rows.append(ind)
        if si % 15 == 0: print(f"  state {si} done", flush=True)

    y = [r["die50"] for r in rows]
    print(f"\nn={len(rows)} die50 mean={st.mean(y):.2f}")
    print("\n== 单分量 Spearman（与 die50）==")
    for fn in ["cov", "cov_hi", "p_hit1", "p_blast1", "mu1", "p_chain", "diversity"]:
        print(f"  {fn:>10} rho={spearman([r[fn] for r in rows], list(y)):+.2f}  AUC(死亡50)={auc([1 if v>0.4 else 0 for v in y], [r[fn] for r in rows]):.3f}")
    print("\n== 组合 OLS R²（样本内，仅作量级比较）==")
    for name, cols in [("cov only", ["cov"]), ("p_hit1 only", ["p_hit1"]), ("mu1 only", ["mu1"]),
                       ("cov+p_blast1", ["cov", "p_blast1"]), ("cov+mu1+p_chain", ["cov", "mu1", "p_chain"]),
                       ("all", ["cov", "cov_hi", "p_hit1", "p_blast1", "mu1", "p_chain", "empty"])]:
        X = [[r[c] for c in cols] for r in rows]
        r2, beta = ols_r2(X, y)
        print(f"  {name:>18} R²={r2:.3f} beta={[round(x,3) for x in beta]}")


if __name__ == "__main__":
    main()
