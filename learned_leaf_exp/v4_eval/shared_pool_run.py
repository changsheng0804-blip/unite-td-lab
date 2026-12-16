"""共享采样池一次跑完：E-015(重抽) / E-019(止跌后悔) / E-022(可救度) + E-018 先导诊断。

采样：Mode2 对局（tune 31001 起）中截取两类状态：
  A 危机首访：turn>=30 且首次 empty<=6（E-015/E-019/E-022 主池）
  B empty==9 且 turn>=150（E-022 对照档，与 9.16 探针同口径）
每状态动作集 = {重抽(若有), chosen(Mode2 选步), alt1, alt2(健康分排名第2/3), 双块翻转(若双块)}，
用同一组 10 条 CRN 发牌序列、Mode0 续打（cap 150 步）评估存活步数与得分。
E-018 先导：另采 300 个 empty 9..16 状态，用 Mode4 标注最优步，统计当前叶子排名
（evaluate_afterstate 健康分）的 beam 漏网率（真最优步排名 >12 的比例）与前 1 命中率。
运行：python3 learned_leaf_exp/v4_eval/shared_pool_run.py
"""
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, evaluate_afterstate, has_adjacent_empty_pair
from engine.search import _legal_raw_placements
from muse_ember_test.game_ui.server import V31Policy
from reroll_cf_quick import piece_from_uniforms, fake_from

pol2 = V31Policy(search_mode=2)
pol4 = V31Policy(search_mode=4)
pol0 = V31Policy(search_mode=0)
REPS = 10
CAP = 150


def ranked(fs, piece):
    rows = []
    for a, i1, n1, i2, n2 in _legal_raw_placements(fs.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, b, c = apply_placement(fs, i1, n1, i2, n2)
        rows.append((evaluate_afterstate(ns, d, b, c) + d * 6, (i1, n1, i2, n2)))
    rows.sort(key=lambda x: -x[0])
    return rows


def act_of(policy_act, piece):
    if policy_act.kind == "reroll":
        return ("reroll",)
    if policy_act.kind == "place_single":
        i1 = policy_act.first[1] * 5 + policy_act.first[0]
        return ("place", i1, piece.num1, -1, 0)
    i1 = policy_act.first[1] * 5 + policy_act.first[0]
    i2 = policy_act.second[1] * 5 + policy_act.second[0]
    return ("place", i1, piece.num1, i2, piece.num2 or 0)


def rollout(snap, first, deal_us):
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0
    hit1 = None
    if first[0] == "reroll":
        if fs.rerolls_left <= 0:
            return (0, 0, 0)
        fs.rerolls_left -= 1
        piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
        placed = 0
    else:
        _, i1, n1, i2, n2 = first
        if i2 < 0:
            fs, *_ = apply_placement(fs, i1, n1)
        else:
            fs, *_ = apply_placement(fs, i1, n1, i2, n2)
        placed = 1
        if fs.empty_count <= 1:
            hit1 = 1
    while placed < CAP and fs.empty_count > 0 and hit1 is None:
        if placed >= 1:
            piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
        fake = fake_from(fs, piece, fs.rerolls_left)
        a = pol0.select_action(fake)
        if a.kind == "reroll":
            if fs.rerolls_left <= 0:
                break
            fs.rerolls_left -= 1
            continue
        if a.kind == "place_single":
            j1 = a.first[1] * 5 + a.first[0]
            fs, *_ = apply_placement(fs, j1, piece.num1)
        else:
            j1 = a.first[1] * 5 + a.first[0]; j2 = a.second[1] * 5 + a.second[0]
            fs, *_ = apply_placement(fs, j1, piece.num1, j2, piece.num2 or 0)
        placed += 1
        if fs.empty_count <= 1:
            hit1 = placed
    return (placed, hit1 if hit1 is not None else 10 ** 9, fs.score - snap.score)


def main():
    states = []
    seed = 31001
    while len(states) < 80 and seed < 31001 + 300:
        eng = UniteEngine(seed=seed, record_history=False); seed += 1
        got_crisis = False; last9 = -10**9
        while not eng.game_over:
            e = eng.empty_count()
            snap = None
            if eng.turn >= 30 and e <= 6 and not got_crisis:
                snap = "crisis"; got_crisis = True
            elif eng.turn >= 150 and e == 9 and eng.turn - last9 >= 80:
                snap = "e9"; last9 = eng.turn
            if snap:
                fs0 = FastState.from_engine(eng)
                s = SimpleNamespace(grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                                    score=eng.score, rerolls_left=eng.rerolls_left, empty_count=e,
                                    piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2),
                                    seed=seed - 1, turn=eng.turn, kind=snap,
                                    stars=sum(1 for v in fs0.grid if v == 7),
                                    isl=0 if any(fs0.grid[a] == 0 and fs0.grid[b] == 0 for a in range(25) for b in range(25) if False) else None)
                # 孤岛判定：无相邻空位对
                s.isl = 0 if has_adjacent_empty_pair(fs0.grid) else 1
                states.append(s)
            eng.step(pol2.select_action(eng))
    print(f"collected {len(states)} states (crisis={sum(1 for s in states if s.kind=='crisis')}, e9={sum(1 for s in states if s.kind=='e9')})", flush=True)

    per_state = []
    for si, s in enumerate(states):
        fs = FastState(s.grid[:], s.tags[:], s.tag_counter, s.score, s.rerolls_left, s.empty_count)
        rows = ranked(fs, s.piece)
        chosen_act = pol2.select_action(_fake_eng(s))
        actions = {}
        ca = act_of(chosen_act, s.piece)
        actions["chosen"] = ca
        if s.rerolls_left > 0:
            actions["reroll"] = ("reroll",)
        cand = [("place", r[1][0], r[1][1], r[1][2], r[1][3]) for r in rows]
        for j, c in enumerate(cand[:3]):
            if c != ca:
                actions[f"alt{j+1}"] = c
                if len([k for k in actions if k.startswith("alt")]) >= 2: break
        if ca[0] == "place" and ca[3] >= 0:
            actions["flip"] = ("place", ca[3], ca[4], ca[1], ca[2])
        means = {}; die50s = {}
        for name, fa in actions.items():
            survs = []; dies = 0; dsc = []
            for rep in range(REPS):
                rng = random.Random(88000 + si * 100 + rep)
                deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(400)]
                placed, hit, ds = rollout(s, fa, deal_us)
                survs.append(placed); dsc.append(ds)
                if hit <= 50: dies += 1
            means[name] = st.mean(survs); die50s[name] = dies / REPS
            # flip 后果在 mean 里单独看
        per_state.append(dict(si=si, kind=s.kind, empty=s.empty_count, stars=s.stars, isl=s.isl,
                              rr=s.rerolls_left, means=means, die50=die50s.get("chosen", 0)))
        if si % 10 == 0: print(f"  state {si} done", flush=True)

    def boot_ci(vals, reps=1000):
        if len(vals) < 3: return (float("nan"), float("nan"))
        rng = random.Random(7); ms = []
        for _ in range(reps):
            ms.append(st.mean(rng.choices(vals, k=len(vals))))
        ms.sort(); return (ms[int(0.025 * reps)], ms[int(0.975 * reps)])

    print("\n== E-015 重抽效应（按星数分层，配对均差=先重抽存活-先落子存活）==")
    for name, cond in [("全部", lambda p: True), ("stars<=1", lambda p: p["stars"] <= 1), ("stars>=2", lambda p: p["stars"] >= 2)]:
        ds = [p["means"]["reroll"] - p["means"]["chosen"] for p in per_state if "reroll" in p["means"] and cond(p)]
        if ds: print(f"  {name}: n={len(ds)} mean={st.mean(ds):+.1f} CI={tuple(round(x,1) for x in boot_ci(ds))} wins={sum(1 for x in ds if x>0)}")

    print("\n== E-019 止跌后悔（最优替代-选中走法，按 empty×星数桶）==")
    buckets = defaultdict(list)
    for p in per_state:
        if p["kind"] != "crisis": continue
        alts = [v for k, v in p["means"].items() if k.startswith("alt") or k == "flip"]
        if alts:
            buckets[(p["empty"], "s>=2" if p["stars"] >= 2 else "s<=1")].append(max(alts) - p["means"]["chosen"])
    for k in sorted(buckets):
        v = buckets[k]
        print(f"  empty={k[0]} {k[1]}: n={len(v)} regret均值={st.mean(v):+.1f} CI={tuple(round(x,1) for x in boot_ci(v))}")

    print("\n== E-022 可救度（chosen 动作 die50 分布）==")
    d50 = [p["die50"] for p in per_state]
    if d50:
        print(f"  n={len(d50)} mean={st.mean(d50):.2f} >=0.75: {sum(1 for x in d50 if x>=0.75)}  <=0.25: {sum(1 for x in d50 if x<=0.25)}")
        # 组间方差 vs 纯二项噪声
        gm = st.mean(d50)
        obs_var = st.variance(d50) if len(d50) > 1 else 0
        binom_var = gm * (1 - gm) / REPS
        print(f"  var(die50)={obs_var:.4f} binomial-only var={binom_var:.4f} excess={obs_var-binom_var:.4f}")

    # ---- E-018 先导：Mode4 标注 vs 当前叶子排名漏网率 ----
    print("\n== E-018 先导：深搜最优步在叶子排名中的位置（tight 状态抽样）==")
    ranks = []
    for si, s in enumerate(states[:40]):
        fs = FastState(s.grid[:], s.tags[:], s.tag_counter, s.score, s.rerolls_left, s.empty_count)
        fake = _fake_eng(s)
        teacher = act_of(pol4.select_action(fake), s.piece)
        if teacher[0] != "place": continue
        rows = ranked(fs, s.piece)
        cand = [("place", r[1][0], r[1][1], r[1][2], r[1][3]) for r in rows]
        if teacher in cand:
            ranks.append(cand.index(teacher) + 1)
    if ranks:
        import collections as _c
        print(f"  n={len(ranks)} top1命中={sum(1 for r in ranks if r==1)/len(ranks)*100:.0f}% top3={sum(1 for r in ranks if r<=3)/len(ranks)*100:.0f}% "
              f"top12内={sum(1 for r in ranks if r<=12)/len(ranks)*100:.0f}% 漏网(>12)={sum(1 for r in ranks if r>12)/len(ranks)*100:.0f}% 中位排名={st.median(ranks):.0f}")


def _fake_eng(s):
    fs = FastState(s.grid[:], s.tags[:], s.tag_counter, s.score, s.rerolls_left, s.empty_count)
    return fake_from(fs, s.piece, s.rerolls_left)


if __name__ == "__main__":
    main()
