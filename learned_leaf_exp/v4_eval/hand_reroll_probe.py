"""决策链探针：重抽价值是否条件化于（手牌差 × 插座好）？

状态：Mode2 对局（seed 31001 起）中首次进入 empty<=8 且仍有重抽、turn>=80 的决策点（每局至多 1 个）。
分层（决策时可见）：hand_bad = 一步最优合并分==0；sock_good = socket_ready>=2（空位旁有两个同数）。
每状态 12 条 CRN 发牌序列：A 先重抽 vs B 先落子（Mode2 选择），续打 Mode0，比较存活步数。
运行：python3 learned_leaf_exp/v4_eval/hand_reroll_probe.py [目标状态数]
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
from engine.fast_sim import FastState, NEIGHBORS4
from muse_ember_test.game_ui.server import V31Policy
from crisis_features_quick import best_delta_1ply
from shared_pool_run import rollout, ranked, act_of, _fake_eng

pol2 = V31Policy(search_mode=2)
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 48
REPS = 12


def socket_ready(grid):
    n = 0
    for i in range(25):
        if grid[i] != 0: continue
        c = Counter(grid[nb] for nb in NEIGHBORS4[i] if grid[nb] != 0)
        if c and max(c.values()) >= 2: n += 1
    return n


def boot(vals):
    if len(vals) < 3: return (float("nan"), float("nan"))
    rng = random.Random(3)
    ms = sorted(st.mean(rng.choices(vals, k=len(vals))) for _ in range(1000))
    return (round(ms[25], 1), round(ms[975], 1))


def main():
    states = []
    seed = 31001
    while len(states) < TARGET and seed <= 31200:
        eng = UniteEngine(seed=seed, record_history=False)
        cur = seed; seed += 1
        while not eng.game_over:
            if eng.turn >= 80 and eng.empty_count() <= 8 and eng.rerolls_left > 0:
                fs0 = FastState.from_engine(eng)
                piece = SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2)
                best1 = best_delta_1ply(fs0, piece)
                sr = socket_ready(fs0.grid)
                snap = SimpleNamespace(grid=fs0.grid[:], tags=fs0.tags[:], tag_counter=fs0.tag_counter,
                                       score=eng.score, rerolls_left=eng.rerolls_left, empty_count=fs0.empty_count,
                                       piece=piece, seed=cur, turn=eng.turn)
                states.append((snap, best1, sr, eng.rerolls_left))
                break
            eng.step(pol2.select_action(eng))
    print(f"states={len(states)}", flush=True)

    rows = []
    for si, (snap, best1, sr, rr) in enumerate(states):
        fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
        ca = act_of(pol2.select_action(_fake_eng(snap)), snap.piece)
        outs = {}
        for name, fa in [("reroll", ("reroll",)), ("place", ca)]:
            survs = []
            for rep in range(REPS):
                rng = random.Random(66000 + si * 100 + rep)
                deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(400)]
                survs.append(rollout(snap, fa, deal_us)[0])
            outs[name] = st.mean(survs)
        rows.append(dict(si=si, hand_bad=best1 == 0, sock_good=sr >= 2, sr=sr, best1=best1,
                         empty=snap.empty_count, rr=rr, diff=outs["reroll"] - outs["place"]))
        if si % 10 == 0: print(f"  state {si} done", flush=True)

    print(f"\n总计 n={len(rows)}  差值=先重抽存活-先落子存活（步）")
    for name, cond in [("全部", lambda r: True),
                       ("手牌差 & 插座好", lambda r: r["hand_bad"] and r["sock_good"]),
                       ("手牌差 & 插座差", lambda r: r["hand_bad"] and not r["sock_good"]),
                       ("手牌好 & 插座好", lambda r: not r["hand_bad"] and r["sock_good"]),
                       ("手牌好 & 插座差", lambda r: not r["hand_bad"] and not r["sock_good"]),
                       ("手牌差(合计)", lambda r: r["hand_bad"]),
                       ("手牌好(合计)", lambda r: not r["hand_bad"]),
                       ("rr>=2", lambda r: r["rr"] >= 2), ("rr==1", lambda r: r["rr"] == 1)]:
        ds = [r["diff"] for r in rows if cond(r)]
        if ds:
            print(f"  {name:>14}: n={len(ds):2d} 均差={st.mean(ds):+.1f} CI={boot(ds)} 重抽胜={sum(1 for x in ds if x>0)}")


if __name__ == "__main__":
    main()
