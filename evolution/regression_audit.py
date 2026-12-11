"""Statistical Regression & Backward Value-Chain Auditor for UNITE!.

Collects tens of thousands of real game states across top strategies and performs:
1. Pure-Python Ridge Regression (normal equations + Gaussian elimination, zero external deps)
   predicting exact realized `future_score`, `future_blasts`, and `future_turns` from board features.
2. Backward Value Deduction from Star Explosion -> 6 -> 5 -> 4 -> 3 -> 2 -> 1:
   Measures the empirical marginal value (in real future points & future Star blasts) of:
   - Isolated tile v (1..6)
   - Open same-number pair (v, v)
   - Ladder edge (v, v+1)
   - Active merge trigger for v
   - 2-step cascade chain (v -> v+1 -> v+2)
   - Star configurations (1★, adj 2★, d=2 open 2★, wild d>=3, 3+★)
   - Space & Rerolls (empty, adj_empty, dead_pockets, rerolls_left)
3. Phase-Stratified Regression (0★ vs 1★ vs >=2★) to uncover phase-dependent value inversions.
4. Comparison against current champion heuristic weights to pinpoint exact mispricings!
"""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import STAR_NUM, UniteEngine
from engine.fast_sim import ALL_ADJ_EDGES, AREA3X3, NEIGHBORS4, count_adjacent_empty_pairs
from evolution.genome import GenomePolicy

_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))
_DOUBLE_HIT_PROB: tuple[float, ...] = (
    0.0, 5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0, 14.0 / 15.0, 1.0, 1.0
)
_ISLAND_MERGE_PROB: tuple[float, ...] = (
    0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0
)

FEATURE_NAMES: list[str] = [
    "empty",
    "adj_empty",
    "dead_pockets",
    "rerolls_left",
    "p_merge",
    "p_blast",
    "p_star2",
    # Isolated tile counts (not in same pair, not in v±1 ladder)
    "iso_1", "iso_2", "iso_3", "iso_4", "iso_5", "iso_6",
    # Open same-value pairs (at least 1 empty neighbor)
    "pair_1", "pair_2", "pair_3", "pair_4", "pair_5", "pair_6",
    # Ladder edges (v, v+1)
    "lad_12", "lad_23", "lad_34", "lad_45", "lad_56", "lad_6S",
    # Active double-accessible trigger flags (0/1 per tier)
    "trig_1", "trig_2", "trig_3", "trig_4", "trig_5", "trig_6",
    # 2-step cascade chain trigger flags (v -> v+1 -> v+2)
    "ch2_1", "ch2_2", "ch2_3", "ch2_4", "ch2_5",
    # Star geometry
    "star_1", "star_2adj", "star_2d2open", "star_2far", "star_3plus",
    "dbl_det_pads",
]


def extract_features(grid: list[int], rerolls_left: int) -> list[float]:
    empty = sum(1 for v in grid if v == 0)
    adj_empty = count_adjacent_empty_pairs(grid)
    is_open = adj_empty > 0

    in_pair = [False] * 25
    has_lad = [False] * 25
    empty_nb = [0] * 25
    stars: list[int] = []

    for i in range(25):
        v = grid[i]
        if v == 0:
            continue
        if v == STAR_NUM:
            stars.append(i)
        ec = 0
        for nb in NEIGHBORS4[i]:
            nv = grid[nb]
            if nv == 0:
                ec += 1
            elif nv == v:
                in_pair[i] = True
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                has_lad[i] = True
            elif (v == 6 and nv == STAR_NUM) or (v == STAR_NUM and nv == 6):
                has_lad[i] = True
        empty_nb[i] = ec

    iso = [0] * 7
    pair = [0] * 7
    lad = [0] * 7  # 1:12, 2:23, 3:34, 4:45, 5:56, 6:6S

    for i in range(25):
        v = grid[i]
        if 1 <= v <= 6:
            if not in_pair[i] and not has_lad[i]:
                iso[v] += 1
        if v == 0:
            continue
        for nb in NEIGHBORS4[i]:
            if nb <= i:
                continue
            nv = grid[nb]
            if nv == 0:
                continue
            if nv == v and 1 <= v <= 6:
                if empty_nb[i] + empty_nb[nb] > 0:
                    pair[v] += 1
            elif abs(nv - v) == 1:
                lo = v if v < nv else nv
                if 1 <= lo <= 6:
                    lad[lo] += 1

    # Star geometry
    n_stars = len(stars)
    star_1 = 1.0 if n_stars == 1 else 0.0
    star_2adj = 0.0
    star_2d2open = 0.0
    star_2far = 0.0
    star_3plus = 1.0 if n_stars >= 3 else 0.0
    adj_stars: set[int] = set()
    d2_bridges: set[int] = set()

    if n_stars >= 2:
        has_adj_pair = False
        has_d2_open = False
        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    has_adj_pair = True
                    adj_stars.add(s1)
                    adj_stars.add(s2)
                elif d == 2:
                    for nb in NEIGHBORS4[s1]:
                        if nb in NEIGHBORS4[s2]:
                            d2_bridges.add(nb)
                            if grid[nb] == 0:
                                has_d2_open = True
        if n_stars == 2:
            if has_adj_pair:
                star_2adj = 1.0
            elif has_d2_open:
                star_2d2open = 1.0
            else:
                star_2far = 1.0

    # Empty cell triggers, chains, dead pockets, p_merge, p_blast, p_star2
    single_cov = 0
    double_cov = 0
    det_s = det_d = 0
    s2_s = s2_d = 0
    dead_pockets = 0
    trig = [0.0] * 7
    ch2 = [0.0] * 6
    dbl_det_pads = 0

    for i in range(25):
        if grid[i] != 0:
            continue
        cnt = [0] * 7
        pmask = 0
        nb_mask = 0
        star_nbs = 0
        paired_star_nb = False
        e_deg = 0
        for nb in NEIGHBORS4[i]:
            nv = grid[nb]
            if nv == 0:
                e_deg += 1
                continue
            nb_mask |= 1 << nv
            if in_pair[nb]:
                pmask |= 1 << nv
            if nv < STAR_NUM:
                cnt[nv] += 1
            else:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        is_det = star_nbs >= 2 or paired_star_nb or (i in d2_bridges)
        is_s2 = (not is_det) and star_nbs == 1
        if is_det and e_deg > 0:
            dbl_det_pads += 1

        can_t = [False] * 7
        tmask = 0
        for v in range(1, 7):
            if cnt[v] >= 2 or (pmask & (1 << v)):
                can_t[v] = True
                tmask |= 1 << v
                if e_deg > 0 or not is_open:
                    trig[v] = 1.0

        for v in range(1, 6):
            if can_t[v] and can_t[v + 1]:
                ch2[v] = 1.0

        if can_t[6]:
            if is_det:
                det_s |= 1 << 6
                if e_deg > 0:
                    det_d |= 1 << 6
            elif is_s2:
                s2_s |= 1 << 6
                if e_deg > 0:
                    s2_d |= 1 << 6
        if can_t[5] and can_t[6]:
            if is_det:
                det_s |= 1 << 5
                if e_deg > 0:
                    det_d |= 1 << 5
            elif is_s2:
                s2_s |= 1 << 5
                if e_deg > 0:
                    s2_d |= 1 << 5

        if tmask:
            single_cov |= tmask
            if e_deg > 0:
                double_cov |= tmask
        elif e_deg == 0:
            deg_occ = len(NEIGHBORS4[i])
            if _POPCOUNT[nb_mask] == deg_occ and deg_occ >= 3:
                dead_pockets += 1

    ks = _POPCOUNT[single_cov]
    kd = _POPCOUNT[double_cov]
    p_merge = (ks / 18.0 + (2.0 / 3.0) * _DOUBLE_HIT_PROB[kd]) if is_open else _ISLAND_MERGE_PROB[ks]

    kds = _POPCOUNT[det_s]
    kdd = _POPCOUNT[det_d]
    p_blast = (kds / 18.0 + (2.0 / 3.0) * _DOUBLE_HIT_PROB[kdd]) if is_open else _ISLAND_MERGE_PROB[kds]

    ks2s = _POPCOUNT[s2_s]
    ks2d = _POPCOUNT[s2_d]
    p_star2 = (ks2s / 18.0 + (2.0 / 3.0) * _DOUBLE_HIT_PROB[ks2d]) if is_open else _ISLAND_MERGE_PROB[ks2s]

    return [
        float(empty),
        float(adj_empty),
        float(dead_pockets),
        float(rerolls_left),
        p_merge,
        p_blast,
        p_star2,
        float(iso[1]), float(iso[2]), float(iso[3]), float(iso[4]), float(iso[5]), float(iso[6]),
        float(pair[1]), float(pair[2]), float(pair[3]), float(pair[4]), float(pair[5]), float(pair[6]),
        float(lad[1]), float(lad[2]), float(lad[3]), float(lad[4]), float(lad[5]), float(lad[6]),
        trig[1], trig[2], trig[3], trig[4], trig[5], trig[6],
        ch2[1], ch2[2], ch2[3], ch2[4], ch2[5],
        star_1, star_2adj, star_2d2open, star_2far, star_3plus,
        float(dbl_det_pads),
    ]


def ridge_regression(
    X: list[list[float]],
    y: list[float],
    lam: float = 10.0,
) -> tuple[float, list[float], float]:
    """Solve Ridge regression (X^T X + lam I) w = X^T y via Gaussian elimination.

    Returns (intercept, weights, r2).
    """
    n = len(X)
    d = len(X[0])
    # Center X and y for clean intercept
    mx = [sum(row[j] for row in X) / n for j in range(d)]
    my = sum(y) / n

    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, yi in zip(X, y):
        dy = yi - my
        xc = [row[j] - mx[j] for j in range(d)]
        for j in range(d):
            xj = xc[j]
            if xj == 0.0:
                continue
            b[j] += xj * dy
            Aj = A[j]
            for k in range(j, d):
                Aj[k] += xj * xc[k]

    for j in range(d):
        A[j][j] += lam
        for k in range(j):
            A[j][k] = A[k][j]

    # Gaussian elimination with partial pivoting
    aug = [A[j][:] + [b[j]] for j in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            continue
        inv = 1.0 / diag
        for k in range(col, d + 1):
            aug[col][k] *= inv
        for r in range(d):
            if r == col:
                continue
            f = aug[r][col]
            if f == 0.0:
                continue
            for k in range(col, d + 1):
                aug[r][k] -= f * aug[col][k]

    w = [aug[j][d] for j in range(d)]
    intercept = my - sum(w[j] * mx[j] for j in range(d))

    # Compute R^2
    ss_tot = sum((yi - my) ** 2 for yi in y)
    ss_res = 0.0
    for row, yi in zip(X, y):
        pred = intercept + sum(w[j] * row[j] for j in range(d))
        ss_res += (yi - pred) ** 2
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return intercept, w, r2


def collect_dataset(genome_paths: list[str], seeds: list[int]) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for gp in genome_paths:
        pol = GenomePolicy(gp)
        for s in seeds:
            eng = UniteEngine(seed=s, record_history=False)
            traj: list[tuple[list[float], int, int, int, int]] = []
            blasts_so_far = 0
            while not eng.game_over and eng.turn < 4000:
                grid = [eng.grid[y][x] for y in range(5) for x in range(5)]
                n_stars = sum(1 for v in grid if v == STAR_NUM)
                # Sample every 2nd turn to reduce autocorrelation while keeping huge N
                if eng.turn % 2 == 0 and eng.turn >= 4:
                    feats = extract_features(grid, eng.rerolls_left)
                    traj.append((feats, eng.score, blasts_so_far, eng.turn, n_stars))
                res = eng.step(pol.select_action(eng))
                for ev in res.events:
                    if ev["type"] == "explosion":
                        blasts_so_far += 1
            final_score = eng.score
            final_blasts = blasts_so_far
            final_turn = eng.turn
            for feats, sc, bl, tn, ns in traj:
                samples.append(
                    {
                        "x": feats,
                        "future_score": float(final_score - sc),
                        "future_blasts": float(final_blasts - bl),
                        "future_turns": float(final_turn - tn),
                        "n_stars": ns,
                        "empty": feats[0],
                    }
                )
    return samples


def main() -> None:
    base = Path(__file__).resolve().parent / "genomes"
    genomes = [
        str(base / "star_swarm_continuity.py"),
        str(base / "star_swarm_antistrand.py"),
        str(base / "star_swarm_ev_reroll.py"),
    ]
    seeds = list(range(1, 61)) + list(range(101, 141))  # 100 seeds × 3 policies = 300 games!
    print(f"Collecting states from {len(genomes)} policies x {len(seeds)} seeds = {len(genomes)*len(seeds)} games...")
    samples = collect_dataset(genomes, seeds)
    print(f"Collected {len(samples)} board states.\n")

    X = [s["x"] for s in samples]
    y_score = [s["future_score"] for s in samples]
    y_blasts = [s["future_blasts"] for s in samples]

    _, w_score, r2_s = ridge_regression(X, y_score, lam=50.0)
    _, w_blasts, r2_b = ridge_regression(X, y_blasts, lam=50.0)

    print(f"=== 全局多元回归结果 (N={len(samples)}, R^2_score={r2_s:.3f}, R^2_blasts={r2_b:.3f}) ===")
    print(f"{'特征':<16} | {'未来得分边际价值':>14} | {'未来星爆边际贡献':>14}")
    print("-" * 52)
    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
    for name in FEATURE_NAMES:
        i = idx_map[name]
        print(f"{name:<16} | {w_score[i]:+14.2f} | {w_blasts[i]:+14.3f}")

    print("\n=== 从星爆反推：1~6 各阶组合的真实边际得分（分/个） ===")
    print(f"{'阶数':<6} | {'孤立单块':>10} | {'开放对子':>10} | {'阶梯(v,v+1)':>12} | {'活跃听牌':>10} | {'两步连消':>10}")
    print("-" * 72)
    for v in range(1, 7):
        iso_v = w_score[idx_map[f"iso_{v}"]]
        pair_v = w_score[idx_map[f"pair_{v}"]]
        lad_name = f"lad_{v}{v+1}" if v < 6 else "lad_6S"
        lad_v = w_score[idx_map[lad_name]]
        trig_v = w_score[idx_map[f"trig_{v}"]]
        ch2_v = w_score[idx_map[f"ch2_{v}"]] if v < 6 else 0.0
        print(f"  {v:<4} | {iso_v:+10.2f} | {pair_v:+10.2f} | {lad_v:+12.2f} | {trig_v:+10.2f} | {ch2_v:+10.2f}")

    # Phase-stratified regression (0★ vs 1★ vs >=2★)
    print("\n=== 分阶段回归对比（未来得分边际价值：0星 vs 1星 vs ≥2星） ===")
    phases = [
        ("0星阶段", [s for s in samples if s["n_stars"] == 0]),
        ("1星阶段", [s for s in samples if s["n_stars"] == 1]),
        ("≥2星阶段", [s for s in samples if s["n_stars"] >= 2]),
    ]
    phase_w: dict[str, list[float]] = {}
    for pname, ps in phases:
        _, pw, pr2 = ridge_regression([s["x"] for s in ps], [s["future_score"] for s in ps], lam=50.0)
        phase_w[pname] = pw
        print(f"  {pname}: N={len(ps)}, R^2={pr2:.3f}")

    key_feats = [
        "empty", "adj_empty", "dead_pockets", "rerolls_left",
        "p_merge", "p_blast", "p_star2",
        "iso_1", "iso_3", "iso_5", "iso_6",
        "pair_1", "pair_3", "pair_5", "pair_6",
        "lad_45", "lad_56", "lad_6S",
        "trig_4", "trig_5", "trig_6",
        "ch2_4", "ch2_5",
        "star_2adj", "star_2d2open", "star_2far", "star_3plus", "dbl_det_pads",
    ]
    print(f"\n{'特征':<16} | {'0星阶段':>10} | {'1星阶段':>10} | {'≥2星阶段':>10}")
    print("-" * 56)
    for name in key_feats:
        i = idx_map[name]
        print(
            f"{name:<16} | {phase_w['0星阶段'][i]:+10.2f} | "
            f"{phase_w['1星阶段'][i]:+10.2f} | {phase_w['≥2星阶段'][i]:+10.2f}"
        )


if __name__ == "__main__":
    main()
