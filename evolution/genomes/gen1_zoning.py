"""Gen 1 Zoning Architect Genome: Spatial Zoning & Monotonic Radial Gradient."""

from __future__ import annotations

from engine.fast_sim import (
    AREA3X3,
    DIST_CENTER,
    NEIGHBORS4,
    STAR_NUM,
    TILE_POTENTIAL,
    FastState,
    count_adjacent_empty_pairs,
)
from engine.models import Piece

GENOME_META = {
    "id": "gen1_zoning",
    "generation": 1,
    "parents": ["gen0_baseline"],
    "role": "ZoningArchitect",
    "hypothesis": (
        "Enforce radial spatial zoning (5/6/★ anchored in the inner 3x3 core, 1/2/3 grouped in outer "
        "nurseries), reward inward monotonic v->v+1 gradients and multi-way cascade merge slots, and "
        "penalize center clogging and split stars to prevent stranded-star deaths."
    ),
}

# Precomputed coordinates & Chebyshev ring (0=C3 core, 1=inner 3x3 ring, 2=outer perimeter)
_X: tuple[int, ...] = tuple(i % 5 for i in range(25))
_Y: tuple[int, ...] = tuple(i // 5 for i in range(25))
_RING: tuple[int, ...] = tuple(max(abs(i % 5 - 2), abs(i // 5 - 2)) for i in range(25))


def _build_zone_affinity() -> tuple[tuple[float, ...], ...]:
    """Build O(1) lookup table ZONE_AFFINITY[val][idx] encoding radial zoning discipline."""
    # Columns indexed by 6 geometric classes:
    # 0: core C3 (d=0, r=0)
    # 1: inner cross (d=1, r=1)
    # 2: inner diagonal (d=2, r=1)
    # 3: outer edge-mid (d=2, r=2)
    # 4: outer near-corner (d=3, r=2)
    # 5: outer corner (d=4, r=2)
    class_weights: tuple[tuple[float, ...], ...] = (
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),          # 0 (empty)
        (-16.0, -8.0, -2.0, 1.5, 5.0, 7.5),      # 1: deep outer nursery
        (-13.0, -6.0, -1.0, 2.5, 5.0, 6.0),      # 2: outer nursery
        (-9.0, -3.0, 1.0, 4.0, 4.0, 2.0),        # 3: outer feeder
        (-4.0, 2.0, 4.5, 5.0, 2.5, 0.0),         # 4: transition belt
        (7.0, 10.5, 8.5, 3.5, -1.5, -5.5),       # 5: inner core ring
        (14.0, 13.5, 9.5, 2.5, -3.5, -9.5),      # 6: core anchor ring
        (24.0, 18.5, 11.0, 1.5, -8.5, -16.0),    # 7 (★): strict core anchor
    )

    cell_class: list[int] = []
    for idx in range(25):
        d = DIST_CENTER[idx]
        r = _RING[idx]
        if d == 0:
            c = 0
        elif d == 1:
            c = 1
        elif d == 2 and r == 1:
            c = 2
        elif d == 2:
            c = 3
        elif d == 3:
            c = 4
        else:
            c = 5
        cell_class.append(c)

    return tuple(
        tuple(class_weights[v][cell_class[idx]] for idx in range(25))
        for v in range(8)
    )


ZONE_AFFINITY: tuple[tuple[float, ...], ...] = _build_zone_affinity()


def _build_common_neighbors() -> dict[tuple[int, int], tuple[int, ...]]:
    """Precompute shared orthogonal neighbors for every pair (i < j) at Manhattan distance 2."""
    table: dict[tuple[int, int], tuple[int, ...]] = {}
    for i in range(25):
        ix, iy = _X[i], _Y[i]
        nbs_i = set(NEIGHBORS4[i])
        for j in range(i + 1, 25):
            if abs(ix - _X[j]) + abs(iy - _Y[j]) == 2:
                shared = tuple(nb for nb in NEIGHBORS4[j] if nb in nbs_i)
                if shared:
                    table[(i, j)] = shared
    return table


COMMON_NBS_D2: dict[tuple[int, int], tuple[int, ...]] = _build_common_neighbors()


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Evaluate afterstate via radial spatial zoning, monotonic gradients, and merge slots."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)

    # 1. Survival & empty-space flexibility backbone
    val = empty * 46.0 + adj_empty * 4.5
    if empty <= 7:
        d = 8 - empty
        val -= d * d * 22.0

    # 2. Immediate score + strong net-positive incentive for Star 3x3 blasts
    val += score_delta * 11.5 + star_blasts * 105.0 + blast_cleared * 20.0

    # Accumulators
    zone_score = 0.0
    tile_pot = 0.0
    open_same_pairs = 0.0
    dead_same_pairs = 0
    gradient_bonus = 0.0
    intrusion_penalty = 0.0
    slot_bonus = 0.0
    star_synergy = 0.0
    frag_penalty = 0.0
    blast_density = 0.0

    pts_by_val: list[list[int]] = [[] for _ in range(8)]

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            # Inspect empty cell as a potential merge bridge / multi-way cascade slot
            c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0
            touches_high = False
            for nb in NEIGHBORS4[idx]:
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
                    touches_high = True
                elif nv == 6:
                    c6 += 1
                    touches_high = True
                elif nv == 7:
                    c7 += 1
                    touches_high = True

            # Count active bridgeable values and reward inward cascade into v+1
            bridge_ways = 0
            if c1 >= 2:
                bridge_ways += 1
                slot_bonus += 14.5 + (8.0 if c2 > 0 else 0.0)
            if c2 >= 2:
                bridge_ways += 1
                slot_bonus += 17.0 + (10.0 if c3 > 0 else 0.0)
            if c3 >= 2:
                bridge_ways += 1
                slot_bonus += 19.5 + (12.0 if c4 > 0 else 0.0)
            if c4 >= 2:
                bridge_ways += 1
                slot_bonus += 22.5 + (15.0 if c5 > 0 else 0.0)
            if c5 >= 2:
                bridge_ways += 1
                slot_bonus += 26.0 + (19.0 if c6 > 0 else 0.0)
            if c6 >= 2:
                bridge_ways += 1
                slot_bonus += 30.0 + (26.0 if c7 > 0 else 0.0)
            if c7 >= 2:
                bridge_ways += 1
                slot_bonus += 45.0

            # Multi-way open merge slot bonus (single empty cell serving >= 2 merge paths)
            if bridge_ways >= 2:
                slot_bonus += 10.0 * (bridge_ways - 1)

            # Core breathing room: keep C3 or inner-ring slots adjacent to high tiles open
            if idx == 12:
                slot_bonus += 5.5
            elif _RING[idx] == 1 and touches_high:
                slot_bonus += 2.5
            continue

        pts_by_val[v].append(idx)
        tile_pot += TILE_POTENTIAL[v]
        zone_score += ZONE_AFFINITY[v][idx]

        dist_c = DIST_CENTER[idx]
        nbs = NEIGHBORS4[idx]
        empty_nb = 0
        for nb in nbs:
            if grid[nb] == 0:
                empty_nb += 1

        has_same = False
        has_ladder = False

        for nb in nbs:
            nv = grid[nb]
            if nv == 0:
                continue

            if nv == v:
                has_same = True
                if nb > idx:
                    nb_empty = empty_nb
                    for nb2 in NEIGHBORS4[nb]:
                        if grid[nb2] == 0:
                            nb_empty += 1
                    if nb_empty > 0:
                        if v == STAR_NUM:
                            star_synergy += 62.0
                        else:
                            open_same_pairs += 14.5 + v * 1.6
                    else:
                        if v == STAR_NUM:
                            star_synergy += 8.0
                        dead_same_pairs += 1
            elif nb > idx:
                diff = nv - v
                if diff == 1 or diff == -1:
                    has_ladder = True
                    # Determine higher tile vs lower tile for directional gradient check
                    if nv > v:
                        hi_v, hi_d, lo_d = nv, DIST_CENTER[nb], dist_c
                    else:
                        hi_v, hi_d, lo_d = v, dist_c, DIST_CENTER[nb]

                    if hi_v == STAR_NUM:
                        # 6 -> ★ feeder link: strongest when ★ is strictly closer to center
                        if hi_d < lo_d:
                            star_synergy += 28.0
                        elif hi_d == lo_d:
                            star_synergy += 20.0
                        else:
                            star_synergy += 11.0
                    else:
                        if hi_d < lo_d:
                            # Strictly inward monotonic gradient: merges flow toward core
                            gradient_bonus += 6.0 + hi_v * 1.35
                        elif hi_d == lo_d:
                            # Tangential ring ladder
                            gradient_bonus += 3.2 + hi_v * 0.75
                        else:
                            # Inverted gradient (lower tile closer to center than higher tile)
                            gradient_bonus += 0.8
                else:
                    # Check for low-tile clutter wedged strictly inside a high tile
                    if v >= 5 and nv <= 3 and DIST_CENTER[nb] < dist_c:
                        intrusion_penalty += 5.5 + (v - 4) * 2.0
                    elif nv >= 5 and v <= 3 and dist_c < DIST_CENTER[nb]:
                        intrusion_penalty += 5.5 + (nv - 4) * 2.0
            else:
                # Track has_ladder for the lower-index direction as well
                if abs(nv - v) == 1:
                    has_ladder = True

        if not has_same and not has_ladder:
            frag_penalty += 3.2 + (8.0 if empty_nb == 0 else 0.0)

        if v == STAR_NUM:
            occ_around = -1  # exclude star itself
            for b in AREA3X3[idx]:
                if grid[b] != 0:
                    occ_around += 1
            blast_density += occ_around * 4.5

    # 3. Zone-pure clustering & anti-split star cohesion
    cluster_bonus = 0.0
    for v in range(1, 8):
        pts = pts_by_val[v]
        m = len(pts)
        if m < 2:
            continue

        if v == STAR_NUM:
            # Explicit star-cohesion & anti-split evaluation
            for i in range(m):
                pi = pts[i]
                ix, iy = _X[pi], _Y[pi]
                for j in range(i + 1, m):
                    pj = pts[j]
                    d = abs(ix - _X[pj]) + abs(iy - _Y[pj])
                    if d == 1:
                        # Adjacent stars already rewarded in star_synergy
                        cluster_bonus += 10.0
                    elif d == 2:
                        # Check shared orthogonal bridges between the two stars
                        shared = COMMON_NBS_D2.get((pi, pj), ())
                        has_empty_bridge = False
                        has_six_bridge = False
                        for mid in shared:
                            mv = grid[mid]
                            if mv == 0:
                                has_empty_bridge = True
                            elif mv == 6:
                                has_six_bridge = True
                        if has_empty_bridge:
                            star_synergy += 32.0
                        elif has_six_bridge:
                            star_synergy += 20.0
                        else:
                            # Two stars separated by low/mid clutter (e.g. Seed 5 / Seed 14)
                            star_synergy -= 12.0
                    else:
                        # Stars stranded far apart across the board
                        star_synergy -= (d - 2) * 15.0
        else:
            # Compact grouping of same-tier tiles; low tiles (1/2/3) stay bundled in outer nurseries
            w = 1.6 + v * 0.48
            for i in range(m):
                pi = pts[i]
                ix, iy = _X[pi], _Y[pi]
                for j in range(i + 1, m):
                    pj = pts[j]
                    d = abs(ix - _X[pj]) + abs(iy - _Y[pj])
                    if d <= 2:
                        cluster_bonus += (3 - d) * w
                    elif v <= 3 and d >= 5:
                        # Penalize scattering low clutter across opposite corners
                        frag_penalty += 2.5

    val += open_same_pairs - dead_same_pairs * 8.5
    val += slot_bonus + gradient_bonus + star_synergy + blast_density
    val += tile_pot + zone_score + cluster_bonus - frag_penalty - intrusion_penalty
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
    """Disciplined reroll trigger protecting late-game survival and core zoning integrity."""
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
    if piece.kind == "double" and empty_now <= 9 and best_delta == 0 and (cur_val - best_val) > 60.0:
        return True
    if rerolls_left >= 2 and empty_now <= 8 and best_delta == 0 and (cur_val - best_val) > 85.0:
        return True
    return False
