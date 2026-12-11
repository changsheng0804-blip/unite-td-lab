"""Star-Project Strategy v1: Explicit 4-Phase Star-Explosion Planner exploiting max(tag) Landing Pads.

Key breakthrough over reactive scorers:
1. Recognizes the exact `max(tag)` landing law: placing a `6` directly onto a cell touching Star #1
   POISONS that cell as a landing pad (a 3rd `6` placed next to it pulls Star #2 AWAY to a diagonal!).
   Instead, Star-adjacent cells should be kept as EMPTY Landing Pads, while feeder `6`s (and `5`s)
   are positioned on Ring-2 neighbors of those empty Landing Pads!
2. Explicit 4-phase state machine:
   - Phase 0 (No Star): build merge coverage + steer 6-completions into inner 3x3 (B2..D4).
   - Phase 1 (1 Star anchor S1): HARD anti-wild-star discipline + reserve empty Landing Pads in N(S1)
     + build Ring-2 feeder 6s/5s aimed straight into empty Landing Pads!
   - Phase 2 (2+ Stars): if adjacent pair exists, fiercely protect Detonation Pads (empty cells touching
     the pair) and funnel 6s/5s into them; if separated at d=2, treat shared orthogonal bridge cells as
     sacred Super Detonation Pads; harshly penalize creating isolated/wild stars!
   - Phase 3 (Detonation & Reroll): save reroll chips specifically for lethal escape OR high-probability
     Star-blast / 2-Star-pair completion windows while `has_adj` is still True!
"""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    AREA3X3,
    DIST_CENTER,
    NEIGHBORS4,
    STAR_NUM,
    FastState,
    count_adjacent_empty_pairs,
)
from engine.models import Piece

GENOME_META = {
    "id": "star_project_v1",
    "generation": 5,
    "parents": ["gen2_double_coverage", "gen2_hybrid"],
    "role": "StarProjectPlanner",
    "hypothesis": (
        "用显式 4 阶段星爆项目制策划取代反应式打分："
        "核心利用 max(tag) 着陆规律——保留星星正邻接空位作为“着陆靶位”，把 6/5 喂子铺在靶位外围（Ring-2），"
        "严惩远离主星的“野星”诞生与堵死引爆靶位的杂块，并用精确双块覆盖率维持日常续命。"
    ),
}

_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)
_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))
_DOUBLE_HIT_PROB: tuple[float, ...] = (
    0.0, 5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0, 14.0 / 15.0, 1.0, 1.0
)
_ISLAND_MERGE_PROB: tuple[float, ...] = (
    0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0
)
_LOW_TILE_POT: tuple[float, ...] = (0.0, 1.5, 4.0, 7.5, 12.0)
_INNER_3X3 = frozenset(y * 5 + x for y in (1, 2, 3) for x in (1, 2, 3))
_CORNERS = frozenset((0, 4, 20, 24))


def _count_empty_components(grid: list[int]) -> int:
    empty_mask = 0
    for idx in range(25):
        if grid[idx] == 0:
            empty_mask |= 1 << idx
    if empty_mask == 0:
        return 0
    visited = 0
    comps = 0
    rem = empty_mask
    while rem:
        lsb = rem & -rem
        start = lsb.bit_length() - 1
        comps += 1
        stack = [start]
        visited |= lsb
        while stack:
            cur = stack.pop()
            for nb in NEIGHBORS4[cur]:
                bit = 1 << nb
                if (empty_mask & bit) and not (visited & bit):
                    visited |= bit
                    stack.append(nb)
        rem = empty_mask & ~visited
    return comps


def _star_landing_analysis(grid: list[int]) -> tuple[float, bool, bool]:
    """Evaluate 4-phase Star-Project geometry and return (star_score, has_double_blast, has_single_blast)."""
    stars = [i for i in range(25) if grid[i] == STAR_NUM]
    n_stars = len(stars)
    if n_stars == 0:
        # Phase 0: guide 6-pairs toward inner 3x3 so Star #1 is born centrally (4 landing pads!)
        score = 0.0
        for idx in range(25):
            if grid[idx] == 6:
                if idx in _INNER_3X3:
                    score += 10.0 + (2 - min(2, DIST_CENTER[idx])) * 4.0
                elif idx in _CORNERS:
                    score -= 10.0
        return score, False, False

    star_set = set(stars)
    has_double_blast = False
    has_single_blast = False
    score = 0.0

    # Classify star pairs: adjacent (d=1), diagonal/bridgeable (d=2), or wild/far (d>=3)
    adj_star_pairs = 0
    adj_stars: set[int] = set()
    d2_bridges: dict[int, int] = {}  # bridge_cell -> count of d=2 star pairs sharing it

    for i in range(n_stars):
        si = stars[i]
        ix, iy = si % 5, si // 5
        # Anchor quality: inner 3x3 stars have 4 landing pads & 8 blast cells; corners have only 2 & 3!
        if si in _INNER_3X3:
            score += 18.0 + (2 - min(2, DIST_CENTER[si])) * 5.0
        elif si in _CORNERS:
            score -= 22.0

        for j in range(i + 1, n_stars):
            sj = stars[j]
            jx, jy = sj % 5, sj // 5
            d = abs(ix - jx) + abs(iy - jy)
            if d == 1:
                adj_star_pairs += 1
                adj_stars.add(si)
                adj_stars.add(sj)
                score += 115.0  # Huge reward for fused 2-Star core!
            elif d == 2:
                # Shared orthogonal bridge(s) between si and sj
                bridges = [nb for nb in NEIGHBORS4[si] if nb in NEIGHBORS4[sj]]
                open_b = 0
                for b in bridges:
                    d2_bridges[b] = d2_bridges.get(b, 0) + 1
                    if grid[b] == 0:
                        open_b += 1
                if open_b == 0:
                    # Completely blocked d=2 Star pair — very dangerous!
                    score -= 115.0
                else:
                    # Still bridgeable, but penalize not yet fused
                    score -= 28.0
            else:
                # Wild Star (d >= 3): severe structural penalty!
                score -= 95.0 + (d - 3) * 35.0

    # Precompute which cells are in a 6-pair or 5-pair
    in_six_pair = [False] * 25
    in_five_pair = [False] * 25
    for idx in range(25):
        v = grid[idx]
        if v == 6:
            for nb in NEIGHBORS4[idx]:
                if grid[nb] == 6:
                    in_six_pair[idx] = True
                    break
        elif v == 5:
            for nb in NEIGHBORS4[idx]:
                if grid[nb] == 5:
                    in_five_pair[idx] = True
                    break

    # Identify Landing Pads (empty cells orthogonally adjacent to >=1 Star)
    # and distinguish Super Detonation Pads (touching >=2 Stars or touching an adjacent Star pair!)
    landing_pads: dict[int, int] = {}  # cell -> priority (2 = instant blast pad, 1 = Star#2 pad)
    for s in stars:
        empty_nbs = 0
        for nb in NEIGHBORS4[s]:
            if grid[nb] == 0:
                empty_nbs += 1
                prio = 2 if (s in adj_stars or nb in d2_bridges) else 1
                if prio > landing_pads.get(nb, 0):
                    landing_pads[nb] = prio
        # Breathing room around every Star (0 empty neighbors = entombed Star!)
        if empty_nbs == 0:
            score -= 85.0
        elif empty_nbs == 1:
            score += 6.0
        else:
            score += 22.0 + (empty_nbs - 2) * 8.0

    # Penalize clutter sitting directly on sacred d=2 bridges between Stars!
    for b, cnt in d2_bridges.items():
        bv = grid[b]
        if bv == 0:
            score += 36.0 * cnt  # Open Super Detonation Pad!
        elif bv == 6:
            # 6 on a bridge is only okay if it doesn't poison landing; slight penalty vs empty
            score -= 8.0 * cnt
        else:
            # Low/mid clutter 1..5 blocking a bridge between two Stars!
            score -= 58.0 * cnt

    # Evaluate each empty Landing Pad using the exact max(tag) Feeder Law!
    # A 6 (or 5-pair) on Ring-2 (orthogonally adjacent to an EMPTY landing pad p) feeds directly INTO p!
    for pad, prio in landing_pads.items():
        six_nbs = 0
        paired_six_nb = False
        five_nbs = 0
        paired_five_nb = False
        pad_has_empty_nb = False
        for nb in NEIGHBORS4[pad]:
            nv = grid[nb]
            if nv == 0:
                pad_has_empty_nb = True
            elif nv == 6:
                six_nbs += 1
                if in_six_pair[nb]:
                    paired_six_nb = True
            elif nv == 5:
                five_nbs += 1
                if in_five_pair[nb]:
                    paired_five_nb = True

        can_land_star_from_6 = (six_nbs >= 2) or paired_six_nb
        can_chain_5_to_star = ((five_nbs >= 2) or paired_five_nb) and (six_nbs >= 1)

        if prio == 2:
            # INSTANT 3-STAR EXPLOSION PAD!
            if can_land_star_from_6:
                score += 120.0 if pad_has_empty_nb else 75.0
                has_single_blast = True
                if pad_has_empty_nb:
                    has_double_blast = True
            elif can_chain_5_to_star:
                score += 70.0 if pad_has_empty_nb else 42.0
                has_single_blast = True
                if pad_has_empty_nb:
                    has_double_blast = True
            elif six_nbs == 1:
                # 1 feeder 6 already aimed at the empty Detonation Pad!
                score += 34.0 if pad_has_empty_nb else 18.0
            elif five_nbs >= 1:
                score += 12.0
        else:
            # Phase 1: Star #2 Landing Pad (orthogonally touching S1!)
            if can_land_star_from_6:
                # Ready to birth Star #2 DIRECTLY touching Star #1!
                score += 78.0 if pad_has_empty_nb else 52.0
            elif can_chain_5_to_star:
                score += 42.0
            elif six_nbs == 1:
                # Ideal Ring-2 feeder setup: 6 parked next to empty Landing Pad!
                score += 24.0 if pad_has_empty_nb else 12.0
            elif five_nbs >= 1:
                score += 8.0

    # Penalize "poisoned" 6-completions that would birth a WILD Star (not touching any existing Star!)
    for idx in range(25):
        if grid[idx] != 0 or idx in landing_pads:
            continue
        six_nbs = 0
        paired_six = False
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == 6:
                six_nbs += 1
                if in_six_pair[nb]:
                    paired_six = True
        if six_nbs >= 2 or paired_six:
            # This empty cell would birth a disconnected Wild Star! Penalize!
            score -= 32.0

    # Mildly penalize 6s sitting far from all empty Landing Pads (encourage feeding the active Star project)
    if landing_pads:
        pad_list = list(landing_pads.keys())
        for idx in range(25):
            if grid[idx] == 6:
                # Distance to nearest empty landing pad
                ix, iy = idx % 5, idx // 5
                best_d = min(abs(ix - (p % 5)) + abs(iy - (p // 5)) for p in pad_list)
                if best_d == 1:
                    # Perfect Ring-2 feeder! (already rewarded per pad, small extra)
                    score += 8.0
                elif best_d >= 3:
                    score -= (best_d - 2) * 14.0
                # NOTE: If a 6 sits DIRECTLY touching a Star (blocking a landing pad) without being
                # adjacent to another empty landing pad, penalize it for poisoning the pad!
                if any(nb in star_set for nb in NEIGHBORS4[idx]) and best_d > 1:
                    score -= 18.0

    return score, has_double_blast, has_single_blast


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)
    pressure = (25 - empty) / 25.0  # 0.0 -> 1.0

    # 1. Survival space & empty cohesion
    val = empty * (38.0 + 26.0 * pressure) + adj_empty * (3.5 + 2.5 * pressure)
    if empty <= 7:
        d = 8 - empty
        val -= d * d * 24.0
    empty_comps = _count_empty_components(grid)
    if empty_comps > 1:
        val -= (empty_comps - 1) * (14.0 + 14.0 * pressure)

    # 2. Immediate score + HUGE Star-Explosion reward (scaled by actual clutter cleared!)
    bystanders = max(0, blast_cleared - star_blasts)
    val += score_delta * (8.0 + 3.5 * pressure)
    if star_blasts > 0:
        val += star_blasts * 220.0 + bystanders * 42.0

    # 3. 4-Phase Star-Project geometry (max(tag) Landing Pads + Wild-Star Prohibition)
    star_score, _, _ = _star_landing_analysis(grid)
    val += star_score

    # 4. Exact single-vs-double merge coverage & dead 1-cell pockets (from gen2_double_coverage)
    in_pair = [False] * 25
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == v:
                in_pair[idx] = True
                break

    single_cov_mask = 0
    double_cov_mask = 0
    dead_pockets = 0
    cascade_bonus = 0.0

    for idx in range(25):
        if grid[idx] != 0:
            continue
        c1 = c2 = c3 = c4 = c5 = c6 = 0
        p1 = p2 = p3 = p4 = p5 = p6 = False
        has_empty_nb = False
        distinct_mask = 0
        occ_nbs = 0

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
                continue
            occ_nbs += 1
            distinct_mask |= 1 << nv
            if nv == 1:
                c1 += 1
                p1 = p1 or in_pair[nb]
            elif nv == 2:
                c2 += 1
                p2 = p2 or in_pair[nb]
            elif nv == 3:
                c3 += 1
                p3 = p3 or in_pair[nb]
            elif nv == 4:
                c4 += 1
                p4 = p4 or in_pair[nb]
            elif nv == 5:
                c5 += 1
                p5 = p5 or in_pair[nb]
            elif nv == 6:
                c6 += 1
                p6 = p6 or in_pair[nb]

        cell_mask = 0
        if c1 >= 2 or p1:
            cell_mask |= 1 << 1
            if c2 >= 2 or p2:
                cascade_bonus += 24.0
        if c2 >= 2 or p2:
            cell_mask |= 1 << 2
            if c3 >= 2 or p3:
                cascade_bonus += 26.0
        if c3 >= 2 or p3:
            cell_mask |= 1 << 3
            if c4 >= 2 or p4:
                cascade_bonus += 30.0
        if c4 >= 2 or p4:
            cell_mask |= 1 << 4
            if c5 >= 2 or p5:
                cascade_bonus += 36.0
        if c5 >= 2 or p5:
            cell_mask |= 1 << 5
            if c6 >= 2 or p6:
                cascade_bonus += 48.0
        if c6 >= 2 or p6:
            cell_mask |= 1 << 6

        if cell_mask != 0:
            single_cov_mask |= cell_mask
            if has_empty_nb:
                double_cov_mask |= cell_mask
        elif not has_empty_nb and occ_nbs >= 3 and _POPCOUNT[distinct_mask] == occ_nbs:
            dead_pockets += 1

    k_single = _POPCOUNT[single_cov_mask]
    k_double = _POPCOUNT[double_cov_mask]
    if adj_empty > 0:
        p_merge = k_single / 18.0 + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
    else:
        p_merge = _ISLAND_MERGE_PROB[k_single]

    val += p_merge * (165.0 + 135.0 * pressure) + cascade_bonus
    if dead_pockets > 0:
        val -= dead_pockets * (18.0 + 26.0 * pressure)

    # 5. Low/mid tile hygiene & unsupported high-tile entropy debt
    open_pairs = 0.0
    dead_pairs = 0
    ladder_links = 0.0
    entropy_debt = 0.0
    tile_pot = 0.0

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        nbs = NEIGHBORS4[idx]
        empty_nb = 0
        has_same = False
        has_ladder = False
        for nb in nbs:
            nv = grid[nb]
            if nv == 0:
                empty_nb += 1
            elif nv == v:
                has_same = True
                if nb > idx:
                    nb_e = empty_nb + sum(1 for m in NEIGHBORS4[nb] if grid[m] == 0)
                    if nb_e > 0:
                        open_pairs += 11.0 + v * 1.4
                    else:
                        dead_pairs += 1
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                has_ladder = True
                if nb > idx:
                    ladder_links += 3.0 + max(v, nv) * 0.7

        if v <= 4:
            if has_same or has_ladder:
                tile_pot += _LOW_TILE_POT[v]
            elif empty_nb == 0:
                entropy_debt += 10.0 + 8.0 * pressure
            else:
                entropy_debt += 3.0
        elif v in (5, 6):
            if not has_same and not has_ladder:
                entropy_debt += (14.0 if v == 5 else 20.0) * (0.7 + 0.8 * pressure)
                if empty_nb == 0:
                    entropy_debt += 14.0

    # 6. Local 3x3 value-diversity clash penalty
    div_pen = 0.0
    for patch in _PATCHES_3X3:
        mask = 0
        occ = 0
        for p in patch:
            pv = grid[p]
            if pv != 0:
                occ += 1
                mask |= 1 << pv
        if occ >= 5:
            d_cnt = _POPCOUNT[mask]
            if d_cnt >= 5:
                div_pen += (d_cnt - 4) * (3.5 + 3.5 * pressure)

    val += open_pairs - dead_pairs * 8.0 + ladder_links + tile_pot - entropy_debt - div_pen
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
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    # Never waste a reroll if we already have a strong safe merge (or a Star blast!)
    if best_delta >= 21 or (best_delta > 0 and best_after_empty >= 5):
        return False

    _, has_double_blast, has_single_blast = _star_landing_analysis(state.grid)

    # High-leverage Star-Explosion fishing while adjacent empty pairs still exist (27.8% / 51.1% hit rate!)
    if has_double_blast and has_adj and empty_now <= 10 and best_delta == 0:
        return True
    if has_single_blast and not has_adj and empty_now <= 4 and best_delta == 0:
        return True

    # Survival crisis when no merge is available
    if best_after_empty <= 2 and best_delta == 0:
        return True
    if empty_now <= 5 and best_delta == 0 and has_adj and rerolls_left >= 2:
        return True
    if piece.kind == "double" and empty_now <= 8 and best_delta == 0 and (cur_val - best_val) > 85.0 and rerolls_left >= 2:
        return True

    return False
