"""E-022 正式规模：状态可救度标定（120 状态 × 32 CRN 发牌，Mode0 全量 + Mode2 子集复核）。

状态采集：tune 31001.. 段 Mode2 对局，empty∈{8,9,10} 且 turn>=150，每局至多 3 个（间隔>=80）。
每状态记录：V_leaf(td_eval_grid)、手牌/重抽、§9.14 特征（dead/legal/cov/high_cong 等）。
结局：32 条预生成发牌序列下 Mode0 续打，die50 = 50 步落子内触及 empty<=1 或死亡的比例；
另取每第 3 个状态以 Mode2 续打 8 条复核。输出汇总 JSON 到 v4_eval/e022_summary.json。
"""
import ctypes
import json
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair
from muse_ember_test.game_ui.server import V31Policy, _load_v31_lib
from crisis_features_quick import features
from reroll_cf_quick import piece_from_uniforms, fake_from

lib = _load_v31_lib()
lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int32]
lib.td_eval_grid.restype = ctypes.c_float
pol0 = V31Policy(search_mode=0)
pol2 = V31Policy(search_mode=2)

TARGET = 120
REPS = 32


def eval_grid(grid_flat, empty):
    arr = (ctypes.c_int8 * 25)(*grid_flat)
    return float(lib.td_eval_grid(arr, empty))


def rollout(snap, deal_us, cont_pol, cap=50):
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0
    placed = 0
    while placed < cap and fs.empty_count > 0:
        fake = fake_from(fs, piece, fs.rerolls_left)
        act = cont_pol.select_action(fake)
        if act.kind == "reroll":
            if fs.rerolls_left <= 0:
                break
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
        if fs.empty_count <= 1:
            return placed
        if fs.empty_count == 0:
            return placed
        piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
    return None  # 50 步内未触底


def main():
    states = []
    seed = 31001
    while len(states) < TARGET and seed <= 31200:
        eng = UniteEngine(seed=seed, record_history=False)
        taken = []
        while not eng.game_over and len(states) < TARGET:
            if eng.turn >= 150 and eng.empty_count() in (8, 9, 10) and all(eng.turn - t >= 80 for t in taken):
                taken.append(eng.turn)
                fs0 = FastState.from_engine(eng)
                snap = SimpleNamespace(
                    grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                    score=eng.score, rerolls_left=eng.rerolls_left, empty_count=eng.empty_count(),
                    piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2),
                    seed=seed, turn=eng.turn)
                snap.V = eval_grid(snap.grid, snap.empty_count)
                snap.feat = features(snap.grid, snap.piece)
                states.append(snap)
            eng.step(pol2.select_action(eng))
        seed += 1
        if seed % 10 == 1:
            print(f"seeds done, states={len(states)}", flush=True)
    print(f"collected {len(states)} states")

    for si, snap in enumerate(states):
        deaths = 0
        for rep in range(REPS):
            rng = random.Random(99000 + si * 100 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(120)]
            if rollout(snap, deal_us, pol0) is not None:
                deaths += 1
        snap.die50 = deaths / REPS
        if si % 20 == 0:
            print(f"  state {si} die50={snap.die50:.2f}", flush=True)

    # Mode2 子集复核：每第 3 个状态 × 8 序列
    sub = states[::3]
    for snap in sub:
        deaths = 0
        si = states.index(snap)
        for rep in range(8):
            rng = random.Random(99000 + si * 100 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(120)]
            if rollout(snap, deal_us, pol2) is not None:
                deaths += 1
        snap.die50_m2 = deaths / 8

    rates = [s.die50 for s in states]
    gm = st.mean(rates)
    obs_var = st.variance(rates) if len(rates) > 1 else 0.0
    binom_var = gm * (1 - gm) / REPS
    excess = obs_var - binom_var
    # 按局聚类 bootstrap：重抽“局”（同 seed 的状态整组带走）估 excess 的 CI
    by_seed = {}
    for s in states:
        by_seed.setdefault(s.seed, []).append(s.die50)
    seed_list = list(by_seed)
    rng = random.Random(1)
    boots = []
    for _ in range(500):
        picked = [rng.choice(seed_list) for _ in seed_list]
        vals = [x for sd in picked for x in by_seed[sd]]
        m = st.mean(vals)
        boots.append(st.variance(vals) - m * (1 - m) / REPS)
    boots.sort()
    ci = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))])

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
        mx, my = st.mean(rx), st.mean(ry)
        den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
        return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / den if den else float("nan")

    corrs = {}
    for fn in ["dead", "legal", "cov", "high_cong", "stars", "star_comps", "isolated_stars", "largest", "adj"]:
        corrs[fn] = round(spearman([s.feat[fn] for s in states], rates), 3)
    m2diff = [s.die50_m2 - s.die50 for s in sub if hasattr(s, "die50_m2")]

    summary = dict(
        n_states=len(states), grand_die50=round(gm, 4),
        var_obs=round(obs_var, 4), var_binom=round(binom_var, 4), excess=round(excess, 4),
        excess_cluster_ci=[round(ci[0], 4), round(ci[1], 4)],
        frac_ge75=round(sum(1 for r in rates if r >= 0.75) / len(rates), 3),
        frac_le25=round(sum(1 for r in rates if r <= 0.25) / len(rates), 3),
        spearman_die50=corrs,
        mode2_subset_n=len(sub),
        mode2_minus_mode0_die50=round(st.mean(m2diff), 4) if m2diff else None,
        states=[dict(seed=s.seed, turn=s.turn, empty=s.empty_count, V=round(s.V, 1), rr=s.rerolls_left,
                     die50=s.die50, die50_m2=getattr(s, "die50_m2", None),
                     dead=s.feat["dead"], legal=s.feat["legal"], cov=s.feat["cov"],
                     high_cong=s.feat["high_cong"], stars=s.feat["stars"]) for s in states],
    )
    out = Path(__file__).resolve().parent / "e022_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"\n== E-022 summary ==\nn={len(states)} grandDie50={gm:.3f} excessVar={excess:.4f} clusterCI={ci} "
          f">=0.75:{summary['frac_ge75']:.2f} <=0.25:{summary['frac_le25']:.2f}")
    print("spearman(die50):", corrs)
    print(f"Mode2 subset die50 shift: {summary['mode2_minus_mode0_die50']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
