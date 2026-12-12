"""轻量配对反事实实验：危机局面下「先重抽」vs「先落子」。

生成：V31 Mode0policy 自对弈到 empty<=6 且仍有重抽的回合，截取 FastState 快照。
配对：每状态生成 8 条预抽好的未来发牌随机数列，两分支消费同一序列（CRN）；
A 分支第一步重抽（消耗一记 deal），B 分支第一步落子（V31 Mode0 选择）。
续打：Mode0 选择 + fast_sim apply_placement，直到局面填满。
指标：分支存活步数（落子次数）、最终得分差。仅看方向与量级，非正式结论。
运行：python3 learned_leaf_exp/v4_eval/reroll_cf_quick.py [目标状态数] [每状态rep数]
"""
import random
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair
from muse_ember_test.game_ui.server import V31Policy

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 24
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
pol = V31Policy(search_mode=0)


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


def rollout(snap, deal_us, reroll_first):
    fs = FastState(snap.grid[:], snap.tags[:], snap.tag_counter, snap.score, snap.rerolls_left, snap.empty_count)
    piece = SimpleNamespace(kind=snap.piece.kind, num1=snap.piece.num1, num2=snap.piece.num2)
    di = 0
    placed_turns = 0

    def next_piece():
        nonlocal di
        p = piece_from_uniforms(deal_us[di], fs.grid)
        di += 1
        return p

    if reroll_first:
        if fs.rerolls_left <= 0:
            return None
        fs.rerolls_left -= 1
        piece = next_piece()

    for _ in range(3000):
        fake = fake_from(fs, piece, fs.rerolls_left)
        act = pol.select_action(fake)
        if act.kind == "reroll":
            if fs.rerolls_left <= 0:
                # 无重抽可用则改走浅层：用随机合法落子太重，直接按 Mode0 失败处理
                return None
            fs.rerolls_left -= 1
            piece = next_piece()
            continue
        if act.kind == "place_single":
            i1 = act.first[1] * 5 + act.first[0]
            fs, delta, bl, cl = apply_placement(fs, i1, piece.num1)
        else:
            i1 = act.first[1] * 5 + act.first[0]
            i2 = act.second[1] * 5 + act.second[0]
            fs, delta, bl, cl = apply_placement(fs, i1, piece.num1, i2, piece.num2 or 0)
        placed_turns += 1
        if fs.empty_count == 0:
            break
        piece = next_piece()
    return placed_turns, fs.score - snap.score


def collect_states(target):
    states = []
    seed = 31201
    while len(states) < target and seed < 31201 + 400:
        eng = UniteEngine(seed=seed, record_history=False)
        seed += 1
        guard = 0
        while not eng.game_over and guard < 3000:
            guard += 1
            if eng.turn >= 30 and eng.empty_count() <= 6 and eng.rerolls_left > 0:
                fs = FastState.from_engine(eng)
                snap = SimpleNamespace(grid=fs.grid, tags=fs.tags, tag_counter=fs.tag_counter,
                                       score=eng.score, rerolls_left=eng.rerolls_left,
                                       empty_count=fs.empty_count,
                                       piece=SimpleNamespace(kind=eng.current_piece.kind, num1=eng.current_piece.num1, num2=eng.current_piece.num2))
                states.append(snap)
                break
            eng.step(pol.select_action(eng))
    return states


def main():
    states = collect_states(TARGET)
    print(f"collected {len(states)} crisis states")
    diffs = []
    rows = []
    for si, snap in enumerate(states):
        for rep in range(REPS):
            rng = random.Random(900000 + si * 1000 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(3000)]
            ra = rollout(snap, deal_us, True)
            rb = rollout(snap, deal_us, False)
            if ra is None or rb is None:
                continue
            d_turns = ra[0] - rb[0]
            d_score = ra[1] - rb[1]
            diffs.append(d_turns)
            rows.append((si, snap.empty_count, snap.rerolls_left, min(snap.grid.count(7), 9), rep, ra[0], rb[0], d_turns, d_score))
    if not diffs:
        print("no paired rollouts")
        return
    wins = sum(1 for d in diffs if d > 0)
    ties = sum(1 for d in diffs if d == 0)
    print(f"pairs={len(diffs)} reroll-better={wins} ties={ties} place-better={len(diffs)-wins-ties}")
    print(f"mean diff turns (reroll-place) = {st.mean(diffs):.1f}  median = {st.median(diffs):.0f}")
    print(f"mean diff score = {st.mean([r[8] for r in rows]):.1f}")
    for name, cond in [("empty<=3", lambda r: r[1] <= 3), ("empty 4-6", lambda r: 4 <= r[1] <= 6),
                       ("stars>=2", lambda r: r[3] >= 2), ("stars<=1", lambda r: r[3] <= 1)]:
        sub = [r[7] for r in rows if cond(r)]
        if sub:
            print(f"  {name}: n={len(sub)} meanDiff={st.mean(sub):+.1f} rerollWin={sum(1 for d in sub if d>0)}/{len(sub)}")
    for r in rows[:40]:
        print("state%d empty=%d rr=%d stars=%d rep=%d rerollTurns=%d placeTurns=%d dTurns=%+d dScore=%+d" % r)


if __name__ == "__main__":
    main()
