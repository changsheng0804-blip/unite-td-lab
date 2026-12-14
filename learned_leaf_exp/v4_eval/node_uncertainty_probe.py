"""探针：开阔局面（无明显合并）中，候选分歧度能否预示反事实后悔值？

采样：Mode2 对局中 turn>=80、empty>=9 的状态，best1ply(最大即时合并分)==0 为「无明显合并组」，
同局配对采 best1ply>0 为对照组。每个状态取账本打分前 3 的落点，
用同一组 8 条 CRN 发牌序列续打（Mode0），后悔值 = 最优动作均值 − 第 1 名动作均值（存活步数口径）。
运行：python3 learned_leaf_exp/v4_eval/node_uncertainty_probe.py
"""
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, evaluate_afterstate, has_adjacent_empty_pair
from engine.search import _legal_raw_placements
from muse_ember_test.game_ui.server import V31Policy

pol2 = V31Policy(search_mode=2)
pol0 = V31Policy(search_mode=0)


class FakeEng:
    pass


def fake_from(fs, piece, rerolls):
    e = FakeEng()
    e.grid = [fs.grid[i * 5:(i + 1) * 5] for i in range(5)]
    e.tags = [fs.tags[i * 5:(i + 1) * 5] for i in range(5)]
    e.tag_counter = fs.tag_counter
    e.rerolls_left = rerolls
    e.score = fs.score
    e.current_piece = SimpleNamespace(kind=piece.kind, num1=piece.num1, num2=piece.num2)
    e.seed = 1
    return e


def piece_from_uniforms(u, grid):
    u1, u2, u3 = u
    if not has_adjacent_empty_pair(grid):
        return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)
    if u1 < 2 / 3:
        n1 = 1 + int(u2 * 6)
        rest = [v for v in range(1, 7) if v != n1]
        return SimpleNamespace(kind="double", num1=n1, num2=rest[int(u3 * 5)])
    return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)


def ranked_actions(fs, piece):
    rows = []
    for a, i1, n1, i2, n2 in _legal_raw_placements(fs.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, b, c = apply_placement(fs, i1, n1, i2, n2)
        rows.append((evaluate_afterstate(ns, d, b, c) + d * 6, a, i1, n1, i2, n2, d))
    rows.sort(key=lambda x: -x[0])
    return rows


def rollout(snap_fs, piece0, first, deal_us, cap=150):
    fs = FastState(snap_fs.grid[:], snap_fs.tags[:], snap_fs.tag_counter, snap_fs.score, snap_fs.rerolls_left, snap_fs.empty_count)
    piece = SimpleNamespace(kind=piece0.kind, num1=piece0.num1, num2=piece0.num2)
    di = 0
    # 第一步强制走法
    _, a, i1, n1, i2, n2, d = first
    if i2 < 0:
        fs, *_ = apply_placement(fs, i1, n1)
    else:
        fs, *_ = apply_placement(fs, i1, n1, i2, n2)
    placed = 1
    while placed < cap and fs.empty_count > 0:
        piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
        fake = fake_from(fs, piece, fs.rerolls_left)
        act = pol0.select_action(fake)
        if act.kind == "reroll":
            if fs.rerolls_left <= 0:
                break
            fs.rerolls_left -= 1
            continue
        if act.kind == "place_single":
            j1 = act.first[1] * 5 + act.first[0]
            fs, *_ = apply_placement(fs, j1, piece.num1)
        else:
            j1 = act.first[1] * 5 + act.first[0]; j2 = act.second[1] * 5 + act.second[0]
            fs, *_ = apply_placement(fs, j1, piece.num1, j2, piece.num2 or 0)
        placed += 1
    return placed, fs.score - snap_fs.score


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]: j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1): r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    states = []  # (seed, turn, snap, best1, rows, grp)
    import pickle, os
    _cache = "/tmp/node_states.pkl"
    if os.path.exists(_cache):
        states = pickle.load(open(_cache, "rb"))
        print(f"loaded {len(states)} cached states")
    for seed in range(34021, 34033):
        eng = UniteEngine(seed=seed, record_history=False)
        got0 = got1 = 0
        turn = 0
        while not eng.game_over and turn < 3000:
            turn += 1
            if turn >= 80 and turn % 5 == 0:
                fs = FastState.from_engine(eng)
                if fs.empty_count >= 9:
                    rows = ranked_actions(fs, eng.current_piece)
                    best1 = max(r[6] for r in rows) if rows else 0
                    want = None
                    if best1 == 0 and got0 < 2: want = 0
                    elif best1 > 0 and got1 < 2: want = 1
                    if want is not None:
                        snap = SimpleNamespace(grid=fs.grid[:], tags=fs.tags[:], tag_counter=fs.tag_counter,
                                               score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs.empty_count,
                                               piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2))
                        states.append((seed, turn, snap, best1, rows, want))
                        if want == 0: got0 += 1
                        else: got1 += 1
                        if got0 >= 2 and got1 >= 2: break
            eng.step(pol2.select_action(eng))
        print(f"seed {seed} states={len(states)}", flush=True)
    import pickle as _pk
    _pk.dump(states, open("/tmp/node_states.pkl", "wb"))
    print(f"\ntotal states={len(states)} (noMerge={sum(1 for s in states if s[3]==0)}, merge={sum(1 for s in states if s[3]>0)})")

    results = []
    for si, (seed, turn, snap, best1, rows, grp) in enumerate(states):
        top = rows[:3]
        if len(top) < 2: continue
        gap12 = top[0][0] - top[1][0]
        means = []
        for a in top:
            outs = []
            for rep in range(8):
                rng = random.Random(55000 + si * 100 + rep)
                deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(200)]
                outs.append(rollout(snap, snap.piece, a, deal_us)[0])
            means.append(st.mean(outs))
        regret = max(means) - means[0]
        results.append((grp, best1, gap12, regret, snap.empty_count, len(rows)))
    for grp, name in [(0, "noMerge(best1ply=0)"), (1, "hasMerge(best1ply>0)")]:
        sub = [r for r in results if r[0] == grp]
        if sub:
            print(f"{name}: n={len(sub)} regret中位={st.median([r[3] for r in sub]):.0f} 均值={st.mean([r[3] for r in sub]):.1f} "
                  f"regret>=15占={sum(1 for r in sub if r[3]>=15)/len(sub)*100:.0f}% gap12中位={st.median([r[2] for r in sub]):.0f}")
    if len(results) >= 8:
        print(f"spearman(gap12, regret) = {spearman([r[2] for r in results], [r[3] for r in results]):.2f}  (<0 表示分差越小后悔越大)")
        print(f"spearman(nLegal, regret) = {spearman([r[5] for r in results], [r[3] for r in results]):.2f}")
        lo = [r for r in results if r[2] <= st.median([x[2] for x in results])]
        hi = [r for r in results if r[2] > st.median([x[2] for x in results])]
        print(f"gap12 小一半: regret均值={st.mean([r[3] for r in lo]):.1f} (n={len(lo)}) | 大一半: {st.mean([r[3] for r in hi]):.1f} (n={len(hi)})")


if __name__ == "__main__":
    main()
