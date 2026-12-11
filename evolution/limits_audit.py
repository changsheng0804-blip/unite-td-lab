"""5x5 Board Boundary, Irreversible Inflection-Point & God-Mode Upper-Bound Ruler Analysis.

Strictly for scientific measurement (God-Mode peeking is NEVER used in any legal policy or benchmark).
Measures:
1. Theoretical & Empirical Space-Budget / Tail-Ruin Boundary (k_double distribution, 3-brick ruin).
2. Geometric Deadlock (island traps) & Irreversible Death Inflection Points (empty x rerolls, Star layout).
3. Upper-Bound Ruler on identical 30 seeds (1..30):
   - Legal 1-step (3 rerolls)
   - Legal 2-step Expectimax v2 (3 rerolls) [referenced / runnable]
   - God-Mode Peek +1 Deal (3 rerolls) — measures 1-turn randomness information tax
   - God-Mode Peek +2 Deals (3 rerolls) — measures 2-turn randomness information tax
   - Legal 1-step + Abundant Rerolls (30 rerolls, 0 peek) — measures reroll-chip ceiling
"""

from __future__ import annotations

import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import Action, STAR_NUM, UniteEngine
from engine.fast_sim import (
    ALL_ADJ_EDGES,
    NEIGHBORS4,
    FastState,
    apply_placement,
    count_adjacent_empty_pairs,
)
from engine.search import _legal_raw_placements
from evolution.genome import GenomePolicy, load_genome_module

_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))
_DOUBLE_HIT_PROB: tuple[float, ...] = (
    0.0, 5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0, 14.0 / 15.0, 1.0, 1.0
)


def _board_k_and_layout(grid: list[int]) -> tuple[int, int, str, int]:
    """Return (k_single, k_double, star_layout_label, adj_empty)."""
    adj_empty = count_adjacent_empty_pairs(grid)
    in_pair = [False] * 25
    stars: list[int] = []
    for i in range(25):
        v = grid[i]
        if v == 0:
            continue
        if v == STAR_NUM:
            stars.append(i)
        for nb in NEIGHBORS4[i]:
            if grid[nb] == v:
                in_pair[i] = True
                break

    s_mask = 0
    d_mask = 0
    for i in range(25):
        if grid[i] != 0:
            continue
        cnt = [0] * 7
        pm = 0
        e_deg = 0
        for nb in NEIGHBORS4[i]:
            nv = grid[nb]
            if nv == 0:
                e_deg += 1
            elif nv < STAR_NUM:
                cnt[nv] += 1
                if in_pair[nb]:
                    pm |= 1 << nv
        tm = 0
        for v in range(1, 7):
            if cnt[v] >= 2 or (pm & (1 << v)):
                tm |= 1 << v
        if tm:
            s_mask |= tm
            if e_deg > 0:
                d_mask |= tm

    n_s = len(stars)
    if n_s == 0:
        layout = "0★"
    elif n_s == 1:
        layout = "1★"
    elif n_s == 2:
        x1, y1 = stars[0] % 5, stars[0] // 5
        x2, y2 = stars[1] % 5, stars[1] // 5
        d = abs(x1 - x2) + abs(y1 - y2)
        if d == 1:
            layout = "2★贴合(d=1)"
        elif d == 2:
            open_b = any(grid[nb] == 0 for nb in NEIGHBORS4[stars[0]] if nb in NEIGHBORS4[stars[1]])
            layout = "2★隔格空桥(d=2)" if open_b else "2★隔格堵死(d=2)"
        else:
            layout = "2★远散(d>=3)"
    else:
        has_adj = False
        for a in range(n_s):
            for b in range(a + 1, n_s):
                if abs(stars[a] % 5 - stars[b] % 5) + abs(stars[a] // 5 - stars[b] // 5) == 1:
                    has_adj = True
                    break
        layout = "≥3★(含贴合对)" if has_adj else "≥3★(全散野星)"

    return _POPCOUNT[s_mask], _POPCOUNT[d_mask], layout, adj_empty


def run_boundary_and_inflection_analysis() -> None:
    print("=== 一、理论空间收支与“连续废牌”破产边界（开阔盘 2/3 双块 + 1/3 单块） ===")
    print(f"{'听牌数 k':<8} | {'单回合消牌率':>12} | {'单回合断档率':>12} | {'2连废牌率':>10} | {'3连废牌率':>10} | {'3连废牌期望间隔':>14}")
    print("-" * 82)
    for k in range(0, 7):
        p_hit = k / 18.0 + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k]
        p_miss = 1.0 - p_hit
        p2 = p_miss ** 2
        p3 = p_miss ** 3
        exp_gap = f"{1.0 / p3:.1f} 回合" if p3 > 1e-6 else "∞"
        print(f"  k = {k:<3} | {p_hit*100:11.1f}% | {p_miss*100:11.1f}% | {p2*100:9.2f}% | {p3*100:9.2f}% | {exp_gap:>14}")

    base = Path(__file__).resolve().parent / "genomes"
    pols = [
        GenomePolicy(str(base / "star_swarm_continuity.py")),
        GenomePolicy(str(base / "star_swarm_antistrand.py")),
    ]
    seeds = list(range(1, 61)) + list(range(101, 141))

    k_by_empty: dict[str, list[int]] = {"empty>=12": [], "empty 8..11": [], "empty 5..7": [], "empty 1..4": []}
    k_by_stars: dict[str, list[int]] = {"0★": [], "1★": [], "2★": [], "≥3★": []}
    island_events = 0
    island_max_empty = 0
    total_states = 0

    # Inflection buckets: (empty_bin, reroll_bin) -> list of (surv20, more_blast, fut_score)
    er_stats: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    layout_stats: dict[tuple[str, str], list[tuple[int, int, int]]] = {}

    for pol in pols:
        for s in seeds:
            eng = UniteEngine(seed=s, record_history=False)
            traj: list[tuple[int, int, int, int, str, int]] = []
            blasts = 0
            while not eng.game_over and eng.turn < 4000:
                grid = [eng.grid[y][x] for y in range(5) for x in range(5)]
                empty = sum(1 for v in grid if v == 0)
                _, kd, layout, adj_e = _board_k_and_layout(grid)
                total_states += 1
                if empty >= 2 and adj_e == 0:
                    island_events += 1
                    if empty > island_max_empty:
                        island_max_empty = empty

                if eng.turn >= 5:
                    if empty >= 12:
                        k_by_empty["empty>=12"].append(kd)
                    elif empty >= 8:
                        k_by_empty["empty 8..11"].append(kd)
                    elif empty >= 5:
                        k_by_empty["empty 5..7"].append(kd)
                    else:
                        k_by_empty["empty 1..4"].append(kd)

                    ns_key = "0★" if layout == "0★" else ("1★" if layout == "1★" else ("2★" if layout.startswith("2★") else "≥3★"))
                    k_by_stars[ns_key].append(kd)
                    traj.append((eng.turn, eng.score, blasts, empty, layout, eng.rerolls_left))

                res = eng.step(pol.select_action(eng))
                for ev in res.events:
                    if ev["type"] == "explosion":
                        blasts += 1

            fin_t, fin_s, fin_b = eng.turn, eng.score, blasts
            for tn, sc, bl, emp, lay, rr in traj:
                surv20 = 1 if (fin_t - tn) >= 20 else 0
                mb = 1 if (fin_b - bl) >= 1 else 0
                fs = fin_s - sc

                eb = "empty<=4" if emp <= 4 else ("empty 5..6" if emp <= 6 else ("empty 7..9" if emp <= 9 else "empty>=10"))
                rb = "0重抽" if rr == 0 else "≥1重抽"
                er_stats.setdefault((eb, rb), []).append((surv20, mb, fs))

                eb2 = "危急(≤6格)" if emp <= 6 else "正常(≥7格)"
                layout_stats.setdefault((lay, eb2), []).append((surv20, mb, fs))

    print("\n=== 二、5×5 棋盘实测：能稳定维持的听牌覆盖数 k_double（200 局实测） ===")
    for kname, vals in k_by_empty.items():
        print(f"  {kname:<12}: 均值 k = {statistics.mean(vals):.2f} (N={len(vals)})")
    print("  按星星数分层:")
    for kname, vals in k_by_stars.items():
        print(f"  {kname:<12}: 均值 k = {statistics.mean(vals):.2f} (N={len(vals)})")
    print(f"  孤岛陷阱(empty>=2 但无相邻空格)出现率: {island_events}/{total_states} ({island_events/total_states*100:.2f}%), 最高出现于 empty={island_max_empty}")

    print("\n=== 三、不可逆死亡临界点：按【剩余空格 × 剩余重抽】 ===")
    print(f"{'状态':<20} | {'样本数':>6} | {'再活≥20回合':>12} | {'还能再爆≥1次':>12} | {'平均未来得分':>12}")
    print("-" * 74)
    for eb in ["empty>=10", "empty 7..9", "empty 5..6", "empty<=4"]:
        for rb in ["≥1重抽", "0重抽"]:
            rows = er_stats.get((eb, rb), [])
            if not rows:
                continue
            s20 = sum(r[0] for r in rows) / len(rows) * 100
            mb = sum(r[1] for r in rows) / len(rows) * 100
            fs = sum(r[2] for r in rows) / len(rows)
            print(f"{eb + ' / ' + rb:<20} | {len(rows):>6} | {s20:11.1f}% | {mb:11.1f}% | {fs:11.1f}")

    print("\n=== 四、不可逆死亡临界点：按【星星阵型 × 棋盘松紧】 ===")
    print(f"{'星星阵型':<22} | {'阶段':<10} | {'样本数':>6} | {'再活≥20回合':>11} | {'还能再爆≥1次':>11} | {'未来均分':>9}")
    print("-" * 82)
    for lay in ["0★", "1★", "2★贴合(d=1)", "2★隔格空桥(d=2)", "2★隔格堵死(d=2)", "2★远散(d>=3)", "≥3★(含贴合对)", "≥3★(全散野星)"]:
        for eb2 in ["正常(≥7格)", "危急(≤6格)"]:
            rows = layout_stats.get((lay, eb2), [])
            if len(rows) < 20:
                continue
            s20 = sum(r[0] for r in rows) / len(rows) * 100
            mb = sum(r[1] for r in rows) / len(rows) * 100
            fs = sum(r[2] for r in rows) / len(rows)
            print(f"{lay:<22} | {eb2:<10} | {len(rows):>6} | {s20:10.1f}% | {mb:10.1f}% | {fs:9.1f}")


# --- God-Mode & Abundant-Reroll Upper-Bound Ruler (Strictly for Scientific Control) ---

def _peek_next_pieces(eng: UniteEngine, count: int) -> list[tuple[str, int, int]]:
    """Clone RNG state to peek at the next `count` deterministic pieces (assuming open board)."""
    clone = eng.clone()
    out: list[tuple[str, int, int]] = []
    for _ in range(count):
        # Peek what spawn would generate on the cloned engine
        # Advance turn by 1 in a dummy way by calling _spawn_next_piece with current board topology
        p = clone._spawn_piece_for_board()
        out.append((p.kind, p.num1, p.num2 or 0))
    return out


def _run_ruler_seed(args: tuple[str, int, str]) -> dict[str, Any]:
    gpath, seed, mode = args
    mod = load_genome_module(gpath)
    eval_fn = mod.score_afterstate

    eng = UniteEngine(seed=seed, record_history=False)
    if mode == "abundant_reroll":
        eng.rerolls_left = 30  # Scientific control: abundant rerolls (0 peek)

    blasts = 0
    rerolls_this_turn = 0
    last_turn = -1

    while not eng.game_over and eng.turn < 4000:
        if eng.turn != last_turn:
            last_turn = eng.turn
            rerolls_this_turn = 0

        piece = eng.current_piece
        assert piece is not None
        root = FastState.from_engine(eng)
        raw = _legal_raw_placements(root.grid, piece.kind, piece.num1, piece.num2 or 0)

        if mode == "legal_1ply":
            pol = GenomePolicy(gpath)
            act = pol.select_action(eng)
        elif mode == "abundant_reroll":
            # 1-ply placement + generous reroll when no merge and empty <= 12 (max 3 rerolls/turn)
            best_v = -1e18
            best_act = raw[0][0]
            best_after_e = 0
            best_delta = 0
            for a, i1, n1, i2, n2 in raw:
                ns, d, b, c = apply_placement(root, i1, n1, i2, n2)
                v = eval_fn(ns, d, b, c, eng.turn, min(3, eng.rerolls_left))
                if v > best_v:
                    best_v = v
                    best_act = a
                    best_after_e = ns.empty_count
                    best_delta = d
            if eng.rerolls_left > 0 and rerolls_this_turn < 3 and (
                best_after_e == 0 or (best_delta == 0 and root.empty_count <= 10)
            ):
                act = Action.reroll()
                rerolls_this_turn += 1
            else:
                act = best_act
        elif mode in ("god_peek1", "god_peek2"):
            # Scientific God-Mode control: peek next 1 or 2 pieces deterministically!
            # We peek what piece would spawn AFTER each candidate move using cloned engine RNG.
            # First rank 1-ply candidates
            cands1: list[tuple[float, Action, FastState, int, int, int]] = []
            for a, i1, n1, i2, n2 in raw:
                ns, d, b, c = apply_placement(root, i1, n1, i2, n2)
                v1 = eval_fn(ns, d, b, c, eng.turn, eng.rerolls_left)
                cands1.append((v1, a, ns, d, b, c))
            cands1.sort(key=lambda x: x[0], reverse=True)

            beam1 = 14 if mode == "god_peek1" else 8
            best_q = -1e18
            best_act = cands1[0][1]
            best_after_e = cands1[0][2].empty_count
            best_delta = cands1[0][3]

            for v1, a1, ns1, d1, b1, c1 in cands1[:beam1]:
                if ns1.empty_count == 0:
                    q = -100000.0 + d1 * 10.5
                else:
                    # Clone engine & step a1 to get EXACT deterministic next piece p2!
                    e1 = eng.clone()
                    e1.step(a1)
                    if e1.game_over or e1.current_piece is None:
                        q = -100000.0
                    else:
                        p2 = e1.current_piece
                        raw2 = _legal_raw_placements(ns1.grid, p2.kind, p2.num1, p2.num2 or 0)
                        byst1 = max(0, c1 - b1)
                        imm1 = d1 * 10.5 + b1 * 240.0 + byst1 * 36.0

                        if mode == "god_peek1":
                            best_v2 = -1e18
                            for _, j1, m1, j2, m2 in raw2:
                                ns2, d2, b2, c2 = apply_placement(ns1, j1, m1, j2, m2)
                                v2 = eval_fn(ns2, d2, b2, c2, eng.turn + 1, eng.rerolls_left)
                                if v2 > best_v2:
                                    best_v2 = v2
                            q = imm1 + 0.90 * best_v2
                        else:
                            # god_peek2: pick top 4 moves for p2, step e1 -> get exact p3 -> best 1-ply!
                            cands2: list[tuple[float, Action, FastState, int, int, int]] = []
                            for a2, j1, m1, j2, m2 in raw2:
                                ns2, d2, b2, c2 = apply_placement(ns1, j1, m1, j2, m2)
                                v2 = eval_fn(ns2, d2, b2, c2, eng.turn + 1, eng.rerolls_left)
                                cands2.append((v2, a2, ns2, d2, b2, c2))
                            cands2.sort(key=lambda x: x[0], reverse=True)
                            best_q2 = -1e18
                            for _, a2, ns2, d2, b2, c2 in cands2[:4]:
                                if ns2.empty_count == 0:
                                    q2 = -100000.0 + d2 * 10.5
                                else:
                                    e2 = e1.clone()
                                    e2.step(a2)
                                    if e2.game_over or e2.current_piece is None:
                                        q2 = -100000.0
                                    else:
                                        p3 = e2.current_piece
                                        raw3 = _legal_raw_placements(ns2.grid, p3.kind, p3.num1, p3.num2 or 0)
                                        best_v3 = -1e18
                                        for _, k1, u1, k2, u2 in raw3:
                                            ns3, d3, b3, c3 = apply_placement(ns2, k1, u1, k2, u2)
                                            v3 = eval_fn(ns3, d3, b3, c3, eng.turn + 2, eng.rerolls_left)
                                            if v3 > best_v3:
                                                best_v3 = v3
                                        byst2 = max(0, c2 - b2)
                                        imm2 = d2 * 10.5 + b2 * 240.0 + byst2 * 36.0
                                        q2 = imm2 + 0.90 * best_v3
                                if q2 > best_q2:
                                    best_q2 = q2
                            q = imm1 + 0.90 * best_q2

                if q > best_q:
                    best_q = q
                    best_act = a1
                    best_after_e = ns1.empty_count
                    best_delta = d1

            # Standard reroll only on lethal or tight crisis with 0 delta
            if eng.rerolls_left > 0 and (
                best_after_e == 0 or (best_delta == 0 and root.empty_count <= 4 and rerolls_this_turn == 0)
            ):
                act = Action.reroll()
                rerolls_this_turn += 1
            else:
                act = best_act
        else:
            raise ValueError(mode)

        res = eng.step(act)
        for ev in res.events:
            if ev["type"] == "explosion":
                blasts += 1

    return {"seed": seed, "score": eng.score, "blasts": blasts, "turns": eng.turn}


def run_god_mode_ruler() -> None:
    gpath = str(Path(__file__).resolve().parent / "genomes" / "star_swarm_continuity.py")
    seeds = list(range(1, 31))
    modes = [
        ("合法1步 (3重抽)", "legal_1ply"),
        ("上帝视角 偷看+1步 (3重抽)", "god_peek1"),
        ("上帝视角 偷看+2步 (3重抽)", "god_peek2"),
        ("合法1步 + 充裕重抽(30次)", "abundant_reroll"),
    ]
    print("\n=== 五、上限标尺对照实验（同 30 局 Seeds 1..30，同一套评估函数 star_swarm_continuity） ===")
    print(f"{'对照组':<26} | {'均分':>7} | {'P25/P50':>10} | {'最高':>5} | {'均星爆':>6} | {'≥1爆':>6} | {'≥2爆':>6} | {'≥3爆':>6} | {'1→2续爆':>7}")
    print("-" * 102)
    for label, mode in modes:
        t0 = time.perf_counter()
        tasks = [(gpath, s, mode) for s in seeds]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(_run_ruler_seed, tasks))
        scores = sorted(r["score"] for r in rows)
        blasts = [r["blasts"] for r in rows]
        n = len(rows)
        b1 = sum(1 for b in blasts if b >= 1)
        b2 = sum(1 for b in blasts if b >= 2)
        b3 = sum(1 for b in blasts if b >= 3)
        c12 = (b2 / b1 * 100.0) if b1 else 0.0
        p25 = scores[int(round((n - 1) * 0.25))]
        p50 = scores[int(round((n - 1) * 0.50))]
        print(
            f"{label:<26} | {statistics.mean(scores):7.1f} | {f'{p25}/{p50}':>10} | {scores[-1]:5d} | "
            f"{statistics.mean(blasts):6.2f} | {b1/n*100:5.1f}% | {b2/n*100:5.1f}% | {b3/n*100:5.1f}% | {c12:6.1f}%"
        )


def main() -> None:
    run_boundary_and_inflection_analysis()
    run_god_mode_ruler()


if __name__ == "__main__":
    main()
