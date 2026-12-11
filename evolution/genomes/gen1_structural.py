"""Gen 1 Structural Innovator Genome: Star-Magnet Topology, Empty-Space Connectivity & Exact 2-Merge Analysis."""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    DIST_CENTER,
    NEIGHBORS4,
    STAR_NUM,
    TILE_POTENTIAL,
    FastState,
)
from engine.models import Piece

GENOME_META = {
    "id": "gen1_structural",
    "generation": 1,
    "parents": ["gen0_baseline"],
    "role": "StructuralInnovator",
    "hypothesis": (
        "引入全局拓扑特征以消除滞留孤星与空位碎片化：通过星星磁力场（牵引 5/6 向已有星星汇聚、"
        "重罚被杂格阻隔或远距滞留的双星、奖励星旁空位落点与双星金色引爆垫）、星星与 6 的呼吸空间"
        "（替代基线错误的星周堆满奖励）、空位连通分量凝聚度以及精确 2-合并连通分量与连消桥分析，"
        "显著提升星爆转化率与残局存活回合。"
    ),
}

# Precomputed 5x5 topological geometry tables (O(1) lookups in inner loop)
_MANHATTAN: tuple[tuple[int, ...], ...] = tuple(
    tuple(abs((i % 5) - (j % 5)) + abs((i // 5) - (j // 5)) for j in range(25))
    for i in range(25)
)

# For any pair (i, j) at Manhattan distance 2, the 1 or 2 common orthogonal bridge cells
_BRIDGE_CELLS: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(
        tuple(nb for nb in NEIGHBORS4[i] if nb in NEIGHBORS4[j])
        if _MANHATTAN[i][j] == 2
        else ()
        for j in range(25)
    )
    for i in range(25)
)

_NB_MASKS: tuple[int, ...] = tuple(
    sum(1 << nb for nb in NEIGHBORS4[i]) for i in range(25)
)


def _popcount_fallback(x: int) -> int:
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


_POPCOUNT = int.bit_count if hasattr(int, "bit_count") else _popcount_fallback


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Evaluate afterstate using global topological & Star-Magnet features (O(25))."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid

    # --- 1. Single pass: empty bitmask, value buckets, tile potential ---
    empty_mask = 0
    empty_indices: list[int] = []
    pts_by_val: list[list[int]] = [[], [], [], [], [], [], [], []]
    tile_pot = 0.0

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            empty_mask |= 1 << idx
            empty_indices.append(idx)
        else:
            pts_by_val[v].append(idx)
            tile_pot += TILE_POTENTIAL[v]

    # Adjacent empty pairs (double-piece placement capacity)
    adj_empty = 0
    for a, b in ALL_ADJ_EDGES:
        if grid[a] == 0 and grid[b] == 0:
            adj_empty += 1

    # --- 2. Empty-Space Connected-Component Topology (bitmask flood-fill) ---
    unvisited = empty_mask
    empty_components = 0
    largest_empty_comp = 0
    isolated_empties = 0

    while unvisited:
        empty_components += 1
        lsb = unvisited & -unvisited
        comp_size = 0
        frontier = lsb
        unvisited ^= lsb
        while frontier:
            bit = frontier & -frontier
            frontier ^= bit
            comp_size += 1
            cell = bit.bit_length() - 1
            nxt = _NB_MASKS[cell] & unvisited
            if nxt:
                frontier |= nxt
                unvisited ^= nxt
        if comp_size > largest_empty_comp:
            largest_empty_comp = comp_size
        if comp_size == 1:
            isolated_empties += 1

    # Base survival + empty-space cohesion
    val = empty * 46.0 + adj_empty * 3.5
    if empty <= 7:
        d = 8 - empty
        val -= d * d * 22.0

    if empty >= 2:
        frag_scale = 9.0 if empty <= 10 else 5.0
        val += largest_empty_comp * 2.5
        val -= (empty_components - 1) * frag_scale
        val -= isolated_empties * 4.5

    # Direct score + strong explicit incentive for Star 3x3 blasts
    val += score_delta * 11.0 + star_blasts * 115.0 + blast_cleared * 20.0

    # --- 3. Empty-Cell Bridge, Chain-Pad & Golden Blast Pad Analysis ---
    bridge_bonus = 0.0
    for e in empty_indices:
        c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0
        for nb in NEIGHBORS4[e]:
            nv = grid[nb]
            if nv == 1:
                c1 += 1
            elif nv == 2:
                c2 += 1
            elif nv == 3:
                c3 += 1
            elif nv == 4:
                c4 += 1
            elif nv == 5:
                c5 += 1
            elif nv == 6:
                c6 += 1
            elif nv == 7:
                c7 += 1

        # 1-gap merge bridges for 1..6 (values that pieces can directly fill)
        if c1 >= 2:
            bridge_bonus += 16.4 + (20.5 if c2 >= 2 else (8.2 if c2 == 1 else 0.0))
        if c2 >= 2:
            bridge_bonus += 18.8 + (23.0 if c3 >= 2 else (9.4 if c3 == 1 else 0.0))
        if c3 >= 2:
            bridge_bonus += 21.2 + (25.5 if c4 >= 2 else (10.6 if c4 == 1 else 0.0))
        if c4 >= 2:
            bridge_bonus += 23.6 + (28.0 if c5 >= 2 else (11.8 if c5 == 1 else 0.0))
        if c5 >= 2:
            bridge_bonus += 26.0 + (30.5 if c6 >= 2 else (13.0 if c6 == 1 else 0.0))
        if c6 >= 2:
            bridge_bonus += 28.4
            if c7 >= 2:
                # Golden Blast Trigger: dropping one 6 on e instantly creates 3rd ★ -> 3x3 blast!
                bridge_bonus += 65.0
            elif c7 == 1:
                # Instant Star-Pair Trigger: dropping one 6 on e lands ★ right next to existing ★
                bridge_bonus += 38.0

        # Golden Blast Pad & Star Landing Pad readiness (even before two 6s arrive)
        if c7 >= 2:
            bridge_bonus += 22.0 + (18.0 if c6 == 1 else 0.0) + (6.0 if c5 >= 1 else 0.0)
        elif c7 == 1:
            if c6 == 1:
                bridge_bonus += 10.0
            elif c5 >= 1:
                bridge_bonus += 3.0

    # --- 4. Exact 2-Merge-Ready Component Analysis, Ladders & Fragmentation ---
    pair_score = 0.0
    ladder_links = 0.0
    frag_penalty = 0.0

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue

        nb_e_mask = _NB_MASKS[idx] & empty_mask
        empty_nb = _POPCOUNT(nb_e_mask)
        has_same = False
        has_ladder = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                continue
            if nv == v:
                has_same = True
                # Exact size-2 component (all >=3 components already merged in afterstate)
                if nb > idx and v < STAR_NUM:
                    pair_e_mask = nb_e_mask | (_NB_MASKS[nb] & empty_mask)
                    libs = _POPCOUNT(pair_e_mask)
                    if libs == 0:
                        # Entombed dead pair: occupies 2 cells with zero merge access
                        pair_score -= 14.0 + v * 2.0
                    else:
                        pair_score += 15.0 + v * 1.8 + (libs if libs <= 3 else 3) * 2.2
                        # Check if any liberty of this pair is adjacent to a (v+1) tile (Chain-Ready Pair)
                        target_v = v + 1
                        chain_ready = False
                        m = pair_e_mask
                        while m:
                            b = m & -m
                            m ^= b
                            e_cell = b.bit_length() - 1
                            for e_nb in NEIGHBORS4[e_cell]:
                                if grid[e_nb] == target_v:
                                    chain_ready = True
                                    break
                            if chain_ready:
                                break
                        if chain_ready:
                            if v == 6:
                                # 6-pair with a landing pad directly adjacent to an existing ★
                                pair_score += 32.0
                            else:
                                pair_score += 8.0 + v * 1.5
            elif v < STAR_NUM and nv < STAR_NUM and (nv == v + 1 or nv == v - 1):
                has_ladder = True
                if nb > idx:
                    hi = nv if nv > v else v
                    ladder_links += 3.2 + hi * 0.8
            elif (v == STAR_NUM and nv == 6) or (v == 6 and nv == STAR_NUM):
                has_ladder = True

        if not has_same and not has_ladder:
            frag_penalty += 3.0 + (7.5 if empty_nb == 0 else 0.0)

    # --- 5. Star-Magnet Field, Breathing Room & Anti-Stranding Topology ---
    star_topology = 0.0
    stars = pts_by_val[STAR_NUM]
    n_stars = len(stars)

    if n_stars >= 1:
        # Per-Star breathing room (anti-entombment) & center pull
        for s in stars:
            s_empty = _POPCOUNT(_NB_MASKS[s] & empty_mask)
            if s_empty == 0:
                # Impossible to land a new ★ adjacent to s without clearing a neighbor first
                star_topology -= 42.0
            else:
                star_topology += 11.0 * (s_empty if s_empty <= 2 else 2) + (3.0 if s_empty >= 3 else 0.0)
            star_topology += (4 - DIST_CENTER[s]) * 5.5

        # Multi-Star cohesion vs blocker-between-stars / stranded-star penalties
        if n_stars >= 2:
            for i in range(n_stars):
                s1 = stars[i]
                for j in range(i + 1, n_stars):
                    s2 = stars[j]
                    d = _MANHATTAN[s1][s2]
                    if d == 1:
                        pair_libs = _POPCOUNT((_NB_MASKS[s1] | _NB_MASKS[s2]) & empty_mask)
                        if pair_libs > 0:
                            star_topology += 65.0 + (pair_libs if pair_libs <= 3 else 3) * 8.0
                        else:
                            # Entombed adjacent Star pair (deadly trap)
                            star_topology -= 35.0
                    elif d == 2:
                        has_empty_bridge = False
                        has_six_bridge = False
                        for b in _BRIDGE_CELLS[s1][s2]:
                            bv = grid[b]
                            if bv == 0:
                                has_empty_bridge = True
                            elif bv == 6:
                                has_six_bridge = True
                        if has_empty_bridge:
                            star_topology += 12.0
                        elif has_six_bridge:
                            star_topology -= 12.0
                        else:
                            # All bridge cells between two dist-2 Stars are occupied by clutter (1..5)
                            star_topology -= 55.0
                    else:
                        # Stranded Stars separated by Manhattan distance >= 3
                        star_topology -= 32.0 * (d - 1)

        # Star-Magnet Field: pull 6s and 5s toward existing Stars, penalize scattered/entombed 6s
        for idx in pts_by_val[6]:
            min_d = 9
            for s in stars:
                d = _MANHATTAN[idx][s]
                if d < min_d:
                    min_d = d
            if min_d == 1:
                star_topology += 20.0
            elif min_d == 2:
                star_topology += 8.0
            else:
                star_topology -= 10.0 * (min_d - 2)

            if (_NB_MASKS[idx] & empty_mask) == 0:
                has_adj6 = False
                for nb in NEIGHBORS4[idx]:
                    if grid[nb] == 6:
                        has_adj6 = True
                        break
                if not has_adj6:
                    star_topology -= 14.0

        for idx in pts_by_val[5]:
            min_d = 9
            for s in stars:
                d = _MANHATTAN[idx][s]
                if d < min_d:
                    min_d = d
            if min_d <= 2:
                star_topology += 5.0
            elif min_d >= 4:
                star_topology -= 4.0 * (min_d - 3)
    else:
        # No Stars yet: guide 5s and 6s toward inner 3x3 so the first Star is born centrally
        for idx in pts_by_val[6]:
            star_topology += (4 - DIST_CENTER[idx]) * 3.5
            if (_NB_MASKS[idx] & empty_mask) == 0:
                has_adj6 = False
                for nb in NEIGHBORS4[idx]:
                    if grid[nb] == 6:
                        has_adj6 = True
                        break
                if not has_adj6:
                    star_topology -= 10.0
        for idx in pts_by_val[5]:
            star_topology += (4 - DIST_CENTER[idx]) * 2.0

    # --- 6. Compact Clustering for 1..6 (Stars handled by exact topology above) ---
    cluster_bonus = 0.0
    for v in range(1, STAR_NUM):
        pts = pts_by_val[v]
        m = len(pts)
        if m >= 2:
            w = 1.4 + v * 0.45
            for i in range(m):
                pi = pts[i]
                for j in range(i + 1, m):
                    d = _MANHATTAN[pi][pts[j]]
                    if d <= 2:
                        cluster_bonus += (3 - d) * w

    val += (
        tile_pot
        + bridge_bonus
        + pair_score
        + ladder_links
        + star_topology
        + cluster_bonus
        - frag_penalty
    )
    return val


def should_reroll(
    state: FastState,
    piece: Piece,
    best_val: float,
    cur_val: float,
    best_after_empty: int,
    best_delta: int,
    rerolls_left: int,
    has_adj: bool,
    turn: int,
) -> bool:
    """Topology-aware reroll trigger preserving rerolls for late-game survival & anti-entombment."""
    if best_after_empty == 0:
        return True
    empty_now = state.empty_count
    if empty_now >= 12:
        return False
    if best_delta > 0 and best_after_empty >= 5:
        return False
    if best_after_empty <= 2 and best_delta == 0:
        return True
    if empty_now <= 6 and best_delta == 0 and has_adj:
        return True
    if piece.kind == "double" and empty_now <= 9 and best_delta == 0 and (cur_val - best_val) > 65.0:
        return True
    # Avoid forced placements that severely degrade topology (e.g., entombing a Star or blocking a Star bridge)
    if empty_now <= 8 and best_delta == 0 and (cur_val - best_val) > 85.0:
        return True
    return False
