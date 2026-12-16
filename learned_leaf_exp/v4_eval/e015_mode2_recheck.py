"""E-015 Mode2 续打复核：关键分层（hand_bad vs hand_good 对照）的重抽效应。

状态按 e015_formal.py 同一采集口径重生成（seed 31001 起、首次 empty<=6、rr>0、turn>=30）：
hand_bad = best1ply==0 全量，hand_good = 确定性抽样 34 个对照。
每状态 8 条 CRN 发牌：A 先重抽 vs B 先落子（Mode2 选择），续打 Mode2（cap 100 落子）。
运行：python3 learned_leaf_exp/v4_eval/e015_mode2_recheck.py
"""
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair
from muse_ember_test.game_ui.server import V31Policy
from crisis_features_quick import best_delta_1ply
from hand_reroll_probe import socket_ready, boot
from shared_pool_run import act_of, _fake_eng
from reroll_cf_quick import piece_from_uniforms, fake_from

pol2 = V31Policy(search_mode=2)
REPS, CAP = 8, 100


def rollout_m2(snap, first, deal_us):
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0
    if first[0] == "reroll":
        if fs.rerolls_left <= 0:
            return 0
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
    while placed < CAP and fs.empty_count > 0:
        if placed >= 1:
            piece = piece_from_uniforms(deal_us[di], fs.grid); di += 1
        fake = fake_from(fs, piece, fs.rerolls_left)
        a = pol2.select_action(fake)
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
    return placed


def main():
    bad, good = [], []
    seed = 31001
    while seed <= 31200 and (len(bad) < 34 or len(good) < 60):
        eng = UniteEngine(seed=seed, record_history=False)
        cur = seed; seed += 1
        while not eng.game_over:
            if eng.turn >= 30 and eng.empty_count() <= 6 and eng.rerolls_left > 0:
                fs0 = FastState.from_engine(eng)
                piece = SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2)
                b1 = best_delta_1ply(fs0, piece)
                snap = SimpleNamespace(grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                                       score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs0.empty_count,
                                       piece=piece, seed=cur, turn=eng.turn, best1=b1, sr=socket_ready(fs0.grid))
                (bad if b1 == 0 else good).append(snap)
                break
            eng.step(pol2.select_action(eng))
    rng = random.Random(5)
    good_sub = rng.sample(good, min(34, len(good)))
    print(f"bad={len(bad)} good_sub={len(good_sub)} (pool good={len(good)})", flush=True)

    def run(states, tag):
        rows = []
        for si, snap in enumerate(states):
            ca = act_of(pol2.select_action(_fake_eng(snap)), snap.piece)
            means = {}
            for name, fa in [("reroll", ("reroll",)), ("place", ca)]:
                outs = []
                for rep in range(REPS):
                    rng2 = random.Random(88000 + si * 100 + rep)
                    deal_us = [(rng2.random(), rng2.random(), rng2.random()) for _ in range(300)]
                    outs.append(rollout_m2(snap, fa, deal_us))
                means[name] = st.mean(outs)
            rows.append((snap.sr >= 2, means["reroll"] - means["place"]))
            if si % 8 == 0: print(f"  {tag} state {si}", flush=True)
        if rows:
            ds_all = [d for _, d in rows]
            print(f"{tag}: n={len(rows)} 均差={st.mean(ds_all):+.1f} CI={boot(ds_all)} 重抽胜={sum(1 for x in ds_all if x>0)}")
        return rows

    rb = run(bad, "hand_bad")
    rg = run(good_sub, "hand_good")
    print("\n四格汇总：")
    for hb, rows_hb in [(True, rb), (False, rg)]:
        for sg in [True, False]:
            ds = [d for g, d in rows_hb if g == sg]
            if ds: print(f"  hand_bad={hb} sock_good={sg}: n={len(ds)} 均差={st.mean(ds):+.1f} CI={boot(ds)}")


if __name__ == "__main__":
    main()
