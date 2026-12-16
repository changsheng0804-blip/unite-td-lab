"""E-015 正式规模：危机状态「先重抽 vs 先落子」配对 CRN（120 状态 × 16 序列，Mode0 续打）。

状态：tune 31001..31200 内 Mode2 对局，首次 empty<=6（turn>=30、仍有重抽），每局至多 1 个。
分层（决策时可见）：星数（≤1/≥2，主分层）、hand_bad（best1ply==0）、sock_good（socket_ready≥2）。
指标：存活落子步数差（先重抽−先落子）的状态级均值与按状态 bootstrap CI。
运行：python3 learned_leaf_exp/v4_eval/e015_formal.py
"""
import json
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import UniteEngine
from engine.fast_sim import FastState
from muse_ember_test.game_ui.server import V31Policy
from crisis_features_quick import best_delta_1ply
from hand_reroll_probe import socket_ready, boot
from shared_pool_run import rollout, act_of, _fake_eng

pol2 = V31Policy(search_mode=2)
TARGET, REPS = 120, 16


def main():
    states = []
    seed = 31001
    while len(states) < TARGET and seed <= 31200:
        eng = UniteEngine(seed=seed, record_history=False)
        cur = seed; seed += 1
        while not eng.game_over:
            if eng.turn >= 30 and eng.empty_count() <= 6 and eng.rerolls_left > 0:
                fs0 = FastState.from_engine(eng)
                piece = SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2)
                snap = SimpleNamespace(grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                                       score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs0.empty_count,
                                       piece=piece, seed=cur, turn=eng.turn,
                                       stars=sum(1 for v in fs0.grid if v == 7),
                                       best1=best_delta_1ply(fs0, piece), sr=socket_ready(fs0.grid))
                states.append(snap)
                break
            eng.step(pol2.select_action(eng))
        if seed % 20 == 1:
            print(f"seeds->{seed} states={len(states)}", flush=True)
    print(f"collected {len(states)} crisis states", flush=True)

    rows = []
    for si, snap in enumerate(states):
        ca = act_of(pol2.select_action(_fake_eng(snap)), snap.piece)
        means = {}
        for name, fa in [("reroll", ("reroll",)), ("place", ca)]:
            outs = []
            for rep in range(REPS):
                rng = random.Random(88000 + si * 100 + rep)
                deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(400)]
                outs.append(rollout(snap, fa, deal_us)[0])
            means[name] = st.mean(outs)
        rows.append(dict(si=si, seed=snap.seed, empty=snap.empty_count, stars=snap.stars, rr=snap.rerolls_left,
                         hand_bad=snap.best1 == 0, sock_good=snap.sr >= 2,
                         diff=round(means["reroll"] - means["place"], 2),
                         surv_reroll=round(means["reroll"], 1), surv_place=round(means["place"], 1)))
        if si % 20 == 0:
            print(f"  state {si} done", flush=True)

    def rep(name, cond):
        ds = [r["diff"] for r in rows if cond(r)]
        if ds:
            print(f"  {name:>22}: n={len(ds):3d} 均差={st.mean(ds):+.1f} CI={boot(ds)} 重抽胜={sum(1 for x in ds if x>0)}")

    print("\n== E-015 重抽效应（存活步数差：先重抽−先落子）==")
    rep("全部", lambda r: True)
    rep("stars<=1", lambda r: r["stars"] <= 1)
    rep("stars>=2", lambda r: r["stars"] >= 2)
    rep("hand_bad", lambda r: r["hand_bad"])
    rep("hand_good", lambda r: not r["hand_bad"])
    rep("hand_bad & sock_good", lambda r: r["hand_bad"] and r["sock_good"])
    rep("hand_bad & sock_poor", lambda r: r["hand_bad"] and not r["sock_good"])
    rep("hand_good & sock_good", lambda r: not r["hand_bad"] and r["sock_good"])
    rep("hand_good & sock_poor", lambda r: not r["hand_bad"] and not r["sock_good"])
    rep("rr==1", lambda r: r["rr"] == 1)
    rep("rr>=2", lambda r: r["rr"] >= 2)

    out = Path(__file__).resolve().parent / "e015_summary.json"
    out.write_text(json.dumps(dict(n=len(rows), rows=rows), ensure_ascii=False, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
