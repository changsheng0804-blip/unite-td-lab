"""探针：同 empty=9 且叶子分接近的状态里，是否存在“换什么发牌都死”的隐藏腐坏态？

方法：Mode2 对局中截取 empty==9 且 turn>=150 的状态（每局至多 3 个、间隔>=80 步）；
用 V3.1 叶子 td_eval_grid 算 V_leaf 做匹配proxy；每状态跑 16 条 CRN 发牌序列
（Mode0 续打），统计其后 50 步内触及 empty<=1 或死亡的比例（die50）。
输出：逐状态 die50 分布、状态间/发牌内方差分解、匹配对的 die50 差。
运行：python3 learned_leaf_exp/v4_eval/rotten_state_probe.py
"""
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ctypes
from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair
from muse_ember_test.game_ui.server import V31Policy, _load_v31_lib
from crisis_features_quick import features

lib = _load_v31_lib()
lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int32]
lib.td_eval_grid.restype = ctypes.c_float
pol0 = V31Policy(search_mode=0)
pol2 = V31Policy(search_mode=2)


def eval_grid(grid_flat, empty):
    arr = (ctypes.c_int8 * 25)(*grid_flat)
    return float(lib.td_eval_grid(arr, empty))


def piece_from_uniforms(u, grid):
    u1, u2, u3 = u
    if not has_adjacent_empty_pair(grid):
        return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)
    if u1 < 2 / 3:
        n1 = 1 + int(u2 * 6)
        rest = [v for v in range(1, 7) if v != n1]
        return SimpleNamespace(kind="double", num1=n1, num2=rest[int(u3 * 5)])
    return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)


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


def rollout(snap, deal_us, horizon=50):
    """续打至多 horizon 步落子；返回 (触底步数或None, 存活步数, 得分增量)。"""
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0
    hit1 = None
    for step in range(horizon):
        fake = fake_from(fs, piece, fs.rerolls_left)
        act = pol0.select_action(fake)
        if act.kind == "reroll":
            if fs.rerolls_left <= 0:
                return (step, step, fs.score - snap.score)
            fs.rerolls_left -= 1
            piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
            continue
        if act.kind == "place_single":
            i1 = act.first[1] * 5 + act.first[0]
            fs, d, bl, cl = apply_placement(fs, i1, piece.num1)
        else:
            i1 = act.first[1] * 5 + act.first[0]; i2 = act.second[1] * 5 + act.second[0]
            fs, d, bl, cl = apply_placement(fs, i1, piece.num1, i2, piece.num2 or 0)
        if fs.empty_count <= 1 and hit1 is None:
            hit1 = step + 1
            break
        if fs.empty_count == 0:
            hit1 = step + 1
            break
        piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
    return (hit1, horizon if hit1 is None else hit1, fs.score - snap.score)


def main():
    states = []
    for seed in range(33001, 33017):
        eng = UniteEngine(seed=seed, record_history=False)
        taken = []
        while not eng.game_over:
            if eng.turn >= 150 and eng.empty_count() == 9 and all(eng.turn - t >= 80 for t in taken) and len(taken) < 3:
                taken.append(eng.turn)
                fs = FastState.from_engine(eng)
                snap = SimpleNamespace(
                    grid=fs.grid[:], tags=fs.tags[:], tag_counter=fs.tag_counter,
                    score=eng.score, rerolls_left=eng.rerolls_left, empty_count=9,
                    piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2),
                    seed=seed, turn=eng.turn)
                snap.V = eval_grid(snap.grid, 9)
                snap.feat = features(snap.grid, snap.piece)
                states.append(snap)
            eng.step(pol2.select_action(eng))
        print(f"seed {seed} done, states so far {len(states)}", flush=True)

    print(f"\nstates={len(states)}")
    for si, snap in enumerate(states):
        deaths = 0; hits = []
        for rep in range(16):
            rng = random.Random(77000 + si * 100 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(400)]
            hit, surv, dscore = rollout(snap, deal_us)
            if hit is not None and hit <= 50: deaths += 1
            hits.append(hit if hit is not None else 51)
        snap.die50 = deaths / 16
        snap.med_hit = st.median(hits)
        print(f"state{si:2d} seed={snap.seed} turn={snap.turn} V={snap.V:7.1f} rr={snap.rerolls_left} "
              f"die50={snap.die50:.2f} medHit={snap.med_hit:.0f} dead={snap.feat['dead']} legal={snap.feat['legal']} "
              f"cov={snap.feat['cov']} stars={snap.feat['stars']} starComps={snap.feat['star_comps']} highCong={snap.feat['high_cong']}")

    rates = [s.die50 for s in states]
    print(f"\ndie50 distribution: min={min(rates):.2f} p25={sorted(rates)[len(rates)//4]:.2f} median={st.median(rates):.2f} p75={sorted(rates)[3*len(rates)//4]:.2f} max={max(rates):.2f}")
    print(f"states with die50>=0.75: {sum(1 for r in rates if r>=0.75)}/{len(rates)}   die50<=0.25: {sum(1 for r in rates if r<=0.25)}")
    # 方差分解（单因素随机效应近似）：组间（状态）vs 组内（发牌）
    grand = st.mean(rates)
    ss_between = 16 * sum((r - grand) ** 2 for r in rates)
    print(f"grand mean die50={grand:.3f}  between-state var={ss_between/max(len(states)-1,1)/16:.4f} (per-obs scale)")
    # 匹配对：|ΔV|<60 的相邻状态
    ss = sorted(states, key=lambda s: s.V)
    diffs = []
    for a, b in zip(ss, ss[1:]):
        if abs(a.V - b.V) < 60:
            diffs.append(abs(a.die50 - b.die50))
    if diffs:
        print(f"matched pairs |ΔV|<60: n={len(diffs)} mean|Δdie50|={st.mean(diffs):.2f} max={max(diffs):.2f}")


if __name__ == "__main__":
    main()
