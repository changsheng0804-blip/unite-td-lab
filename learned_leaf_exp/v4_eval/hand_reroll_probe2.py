"""决策链第二探针：定向补采手牌差状态，测重抽×插座交互。

与 hand_reroll_probe 区别：按设计分层过采样（matched case-control 风格）——
empty<=10、turn>=80 的状态里，best1ply==0 为手牌差组、>0 为对照组，两组各目标 40 个
（按 empty 档配对收集），再以 sock_good(socket_ready>=2) 分层看重抽效应。
运行：python3 learned_leaf_exp/v4_eval/hand_reroll_probe2.py
"""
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
REPS = 12


def main():
    bad, good = [], []
    seed = 31001
    while (len(bad) < 40 or len(good) < 40) and seed <= 31200:
        eng = UniteEngine(seed=seed, record_history=False); seed += 1
        last_bad_turn = -999
        while not eng.game_over and (len(bad) < 40 or len(good) < 40):
            if eng.turn >= 80 and eng.turn % 4 == 0 and eng.empty_count() <= 10 and eng.rerolls_left > 0:
                fs0 = FastState.from_engine(eng)
                piece0 = SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2)
                b1 = best_delta_1ply(fs0, piece0)
                grp = bad if b1 == 0 else good
                if len(grp) < 40 and eng.turn - last_bad_turn >= 40:
                    last_bad_turn = eng.turn
                    grp.append(SimpleNamespace(
                        grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                        score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs0.empty_count,
                        piece=piece0, seed=seed - 1, turn=eng.turn, best1=b1, sr=socket_ready(fs0.grid)))
            eng.step(pol2.select_action(eng))
        if seed % 20 == 1:
            print(f"seeds->{seed} bad={len(bad)} good={len(good)}", flush=True)
    print(f"collected bad={len(bad)} good={len(good)}")

    def eval_group(states, tag):
        rows = []
        for si, snap in enumerate(states):
            ca = act_of(pol2.select_action(_fake_eng(snap)), snap.piece)
            means = {}
            for name, fa in [("reroll", ("reroll",)), ("place", ca)]:
                outs = []
                for rep in range(REPS):
                    rng = random.Random(66000 + si * 100 + rep)
                    deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(400)]
                    outs.append(rollout(snap, fa, deal_us)[0])
                means[name] = st.mean(outs)
            rows.append((snap.sr >= 2, means["reroll"] - means["place"], snap.rerolls_left, snap.empty_count))
        return rows

    allrows = []
    for tag, grp_states in [("hand_bad", bad), ("hand_good", good)]:
        rr = eval_group(grp_states, tag)
        allrows += [(tag,) + r for r in rr]
        ds = [r[1] for r in rr]
        print(f"{tag}: n={len(ds)} 重抽均差={st.mean(ds):+.1f} CI={boot(ds)} 胜={sum(1 for x in ds if x>0)}")
        for sname, cond in [("sock_good", lambda r: r[0]), ("sock_poor", lambda r: not r[0])]:
            sub = [r[1] for r in rr if cond(r)]
            if sub: print(f"  {sname}: n={len(sub)} 均差={st.mean(sub):+.1f} CI={boot(sub)}")
    print("\n四格汇总（手牌×插座）：")
    for hb in [True, False]:
        for sg in [True, False]:
            ds = [r[2] for r in allrows if (r[0] == "hand_bad") == hb and r[1] == sg]
            if ds: print(f"  hand_bad={hb} sock_good={sg}: n={len(ds)} 均差={st.mean(ds):+.1f} CI={boot(ds)}")


if __name__ == "__main__":
    main()
