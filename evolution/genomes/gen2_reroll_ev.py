"""Gen 2 Explorer 3 (Exact-EV Reroll Hybrid): gen1_challenger Evaluator + Exact 21/6-Outcome EV Reroll."""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    AREA3X3,
    DIST_CENTER,
    ISLAND_CHANCE_OUTCOMES,
    NEIGHBORS4,
    OPEN_CHANCE_OUTCOMES,
    STAR_NUM,
    FastState,
    apply_placement,
    count_adjacent_empty_pairs,
)
from engine.models import Piece

GENOME_META = {
    "id": "gen2_reroll_ev",
    "generation": 2,
    "parents": ["gen1_challenger", "gen1_reroll"],
    "role": "ExactEVRerollHybrid",
    "hypothesis": (
        "Pairing gen1_challenger's dynamic-pressure, merge-coverage, and entropy-debt evaluator "
        "(with refined stranded-Star separation & suffocation penalties) with an exact 1-ply "
        "E[V_reroll] option-value policy over OPEN_CHANCE_OUTCOMES (21) / ISLAND_CHANCE_OUTCOMES (6) "
        "— gated to empty_count <= 11 and (best_delta == 0 or best_after_empty <= 3) with "
        "value-scale-calibrated scarcity/openness option costs and lethal-sentinel clamping — "
        "eliminates heuristic reroll errors while converting tight and Star-ready boards."
    ),
}

# Precomputed 9 inner 3x3 patches for local value-diversity (entropy) evaluation
_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)

# Precomputed popcount lookup for 8-bit masks (0..255)
_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))

# Exact next-turn immediate merge probability as a function of distinct covered values k in 0..6:
# Open board: 1/3 single (k/6) + 2/3 double (1 - C(6-k, 2)/15)
_OPEN_MERGE_PROB: tuple[float, ...] = (
    0.0,
    1.0 / 18.0 + (2.0 / 3.0) * (5.0 / 15.0),
    2.0 / 18.0 + (2.0 / 3.0) * (9.0 / 15.0),
    3.0 / 18.0 + (2.0 / 3.0) * (12.0 / 15.0),
    4.0 / 18.0 + (2.0 / 3.0) * (14.0 / 15.0),
    5.0 / 18.0 + (2.0 / 3.0) * (15.0 / 15.0),
    1.0,
)

# Island board (forced 100% single): k / 6
_ISLAND_MERGE_PROB: tuple[float, ...] = (
    0.0,
    1.0 / 6.0,
    2.0 / 6.0,
    3.0 / 6.0,
    4.0 / 6.0,
    5.0 / 6.0,
    1.0,
)

# Modest base potential for low/mid tiles 1..4 when supported
_LOW_TILE_POT: tuple[float, ...] = (0.0, 1.5, 4.0, 7.5, 12.0)


def _has_star_blast_trigger(grid: list[int]) -> bool:
    """Return True if placing a single 6 on some empty cell immediately triggers a 3x3 Star blast."""
    in_pair = [False] * 25
    for idx in range(25):
        v = grid[idx]
        if v == 6 or v == STAR_NUM:
            for nb in NEIGHBORS4[idx]:
                if grid[nb] == v:
                    in_pair[idx] = True
                    break

    for idx in range(25):
        if grid[idx] != 0:
            continue
        c6 = 0
        p6 = False
        star_nbs = 0
        paired_star_nb = False
        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 6:
                c6 += 1
                if in_pair[nb]:
                    p6 = True
            elif nv == STAR_NUM:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True
        if (c6 >= 2 or p6) and (star_nbs >= 2 or paired_star_nb):
            return True

    return False


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Pressure-adaptive afterstate evaluator centered on merge coverage, entropy debt, and Star convergence."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)

    # Smooth board pressure in [0.0, 1.0]: 0.0 on open board (empty >= 14), 1.0 at empty == 1
    pressure = 0.0 if empty >= 14 else (14.0 - empty) / 13.0

    # 1. Dynamic survival & space flexibility
    val = empty * (40.0 + 24.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure)
    if empty <= 6:
        d = 7 - empty
        val -= d * d * 28.0

    # 2. Immediate score & strong Star 3x3 blast payoff (scales up under pressure)
    val += score_delta * (10.5 + 3.5 * pressure)
    if star_blasts > 0:
        val += star_blasts * (120.0 + 40.0 * pressure) + blast_cleared * (22.0 + 8.0 * pressure)

    # Pass 1: Local structural properties per occupied cell
    in_pair = [False] * 25
    empty_nb = [0] * 25
    has_feeder = [False] * 25
    has_ladder = [False] * 25
    bridged = [False] * 25
    stars: list[int] = []

    open_same_pairs = 0.0
    dead_same_pairs = 0
    ladder_links = 0.0

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        if v == STAR_NUM:
            stars.append(idx)

        e_cnt = 0
        nbs = NEIGHBORS4[idx]
        for nb in nbs:
            nv = grid[nb]
            if nv == 0:
                e_cnt += 1
            elif nv == v:
                in_pair[idx] = True
            elif nv == v - 1:
                has_feeder[idx] = True
                has_ladder[idx] = True
            elif nv == v + 1:
                has_ladder[idx] = True
        empty_nb[idx] = e_cnt

    # Edge-level pair and ladder accounting (each undirected edge counted once via nb > idx)
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        for nb in NEIGHBORS4[idx]:
            if nb <= idx:
                continue
            nv = grid[nb]
            if nv == 0:
                continue
            if nv == v:
                if v < STAR_NUM:
                    if empty_nb[idx] + empty_nb[nb] > 0:
                        open_same_pairs += 8.0 + v * 1.2
                    else:
                        dead_same_pairs += 1
            elif (v == STAR_NUM and nv == 6) or (v == 6 and nv == STAR_NUM):
                ladder_links += 12.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                ladder_links += 3.0 + (v if v > nv else nv) * 0.7

    # Pass 2: Empty-cell 1-tile-away merge coverage, chain triggers & Star-convergent triggers
    cov_mask = 0
    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0

    for idx in range(25):
        if grid[idx] != 0:
            continue

        c1 = c2 = c3 = c4 = c5 = c6 = 0
        p1 = p2 = p3 = p4 = p5 = p6 = False
        nb_mask = 0
        pair_mask = 0
        star_nbs = 0
        paired_star_nb = False

        nbs = NEIGHBORS4[idx]
        for nb in nbs:
            nv = grid[nb]
            if nv == 0:
                continue
            nb_mask |= 1 << nv
            nb_is_pair = in_pair[nb]
            if nb_is_pair:
                pair_mask |= 1 << nv

            if nv == 1:
                c1 += 1
                if nb_is_pair:
                    p1 = True
            elif nv == 2:
                c2 += 1
                if nb_is_pair:
                    p2 = True
            elif nv == 3:
                c3 += 1
                if nb_is_pair:
                    p3 = True
            elif nv == 4:
                c4 += 1
                if nb_is_pair:
                    p4 = True
            elif nv == 5:
                c5 += 1
                if nb_is_pair:
                    p5 = True
            elif nv == 6:
                c6 += 1
                if nb_is_pair:
                    p6 = True
            else:
                star_nbs += 1
                if nb_is_pair:
                    paired_star_nb = True

        # Mark cells participating in an open 2-step bridge (counts >= 2) as supported
        if c5 >= 2 or c6 >= 2 or c1 >= 2 or c2 >= 2 or c3 >= 2 or c4 >= 2:
            for nb in nbs:
                nv = grid[nb]
                if (
                    (nv == 1 and c1 >= 2)
                    or (nv == 2 and c2 >= 2)
                    or (nv == 3 and c3 >= 2)
                    or (nv == 4 and c4 >= 2)
                    or (nv == 5 and c5 >= 2)
                    or (nv == 6 and c6 >= 2)
                ):
                    bridged[nb] = True

        # Check each value 1..6 for a live 1-tile-away merge trigger at this empty cell
        if c1 >= 2 or p1:
            cov_mask |= 1 << 1
            total_triggers += 1
            if nb_mask & (1 << 2):
                chain_trigger_bonus += 22.0 if (c2 >= 2 or (pair_mask & (1 << 2))) else 11.0
        if c2 >= 2 or p2:
            cov_mask |= 1 << 2
            total_triggers += 1
            if nb_mask & (1 << 3):
                chain_trigger_bonus += 24.0 if (c3 >= 2 or (pair_mask & (1 << 3))) else 12.0
        if c3 >= 2 or p3:
            cov_mask |= 1 << 3
            total_triggers += 1
            if nb_mask & (1 << 4):
                chain_trigger_bonus += 26.0 if (c4 >= 2 or (pair_mask & (1 << 4))) else 13.0
        if c4 >= 2 or p4:
            cov_mask |= 1 << 4
            total_triggers += 1
            if nb_mask & (1 << 5):
                chain_trigger_bonus += 30.0 if (c5 >= 2 or (pair_mask & (1 << 5))) else 15.0
        if c5 >= 2 or p5:
            cov_mask |= 1 << 5
            total_triggers += 1
            if nb_mask & (1 << 6):
                chain_trigger_bonus += 36.0 if (c6 >= 2 or (pair_mask & (1 << 6))) else 18.0
        if c6 >= 2 or p6:
            cov_mask |= 1 << 6
            total_triggers += 1
            if star_nbs >= 2 or paired_star_nb:
                star_trigger_bonus += 135.0
            elif star_nbs == 1:
                star_trigger_bonus += 52.0

    # 3. Exact next-turn merge-completion probability from distinct 1..6 coverage
    distinct_k = _POPCOUNT[cov_mask]
    p_merge = _OPEN_MERGE_PROB[distinct_k] if adj_empty > 0 else _ISLAND_MERGE_PROB[distinct_k]
    val += p_merge * (105.0 + 135.0 * pressure)

    # Diminishing-return redundancy + high-tier trigger value
    extra_triggers = total_triggers - distinct_k
    if extra_triggers > 0:
        val += (extra_triggers if extra_triggers <= 6 else 6) * 4.5
    if cov_mask & (1 << 4):
        val += 6.0
    if cov_mask & (1 << 5):
        val += 12.0
    if cov_mask & (1 << 6):
        val += 18.0
    val += chain_trigger_bonus + star_trigger_bonus

    # 4. Conditional tile potential vs. isolated high-tile entropy debt
    tile_value = 0.0
    center_pull = 0.0

    for idx in range(25):
        v = grid[idx]
        if v == 0 or v == STAR_NUM:
            continue

        supported = in_pair[idx] or has_feeder[idx] or bridged[idx]
        e_nb = empty_nb[idx]

        if v <= 4:
            if supported or has_ladder[idx]:
                tile_value += _LOW_TILE_POT[v]
            else:
                tile_value += _LOW_TILE_POT[v] * 0.4 - (6.0 if e_nb == 0 else 2.0)
        elif v == 5:
            if supported:
                tile_value += 15.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 1.8
            else:
                # Isolated 5 is entropy debt that worsens under pressure
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                # has_ladder for 6 includes adjacent 5 (feeder) or adjacent ★
                tile_value += 22.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                # Isolated 6 is heavy entropy debt
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)

    # 5. Star convergence vs. stranded-Star entropy debt (slightly sharpened separation & suffocation)
    n_stars = len(stars)
    if n_stars == 1:
        s0 = stars[0]
        val += 24.0 + (4 - DIST_CENTER[s0]) * 4.5
        if has_feeder[s0]:  # adjacent to 6
            val += 16.0
        if empty_nb[s0] == 0:
            val -= 15.0
    elif n_stars >= 2:
        for s in stars:
            val += 16.0 + (4 - DIST_CENTER[s]) * 3.5
            if has_feeder[s]:
                val += 12.0
            if empty_nb[s] == 0 and not in_pair[s]:
                val -= 12.0

        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    if empty_nb[s1] + empty_nb[s2] > 0:
                        val += 85.0
                    else:
                        val -= 35.0
                elif d == 2:
                    # Check whether a shortest-path bridge cell is empty or a 6
                    bridgeable = False
                    if x1 == x2:
                        mid = ((y1 + y2) >> 1) * 5 + x1
                        if grid[mid] == 0 or grid[mid] == 6:
                            bridgeable = True
                    elif y1 == y2:
                        mid = y1 * 5 + ((x1 + x2) >> 1)
                        if grid[mid] == 0 or grid[mid] == 6:
                            bridgeable = True
                    else:
                        m1 = y1 * 5 + x2
                        m2 = y2 * 5 + x1
                        if grid[m1] == 0 or grid[m1] == 6 or grid[m2] == 0 or grid[m2] == 6:
                            bridgeable = True
                    if bridgeable:
                        val += 18.0
                    else:
                        val -= 24.0 + 14.0 * pressure
                else:
                    # Separated stars (d >= 3) are severe entropy debt
                    val -= (26.0 + 18.0 * pressure) * (d - 1)

    # 6. Local 3x3 neighborhood entropy (value-diversity clash penalty)
    entropy_adj = 0.0
    clash_w = 1.2 + 0.8 * pressure
    for patch in _PATCHES_3X3:
        mask = 0
        occ = 0
        for p in patch:
            pv = grid[p]
            if pv != 0:
                occ += 1
                mask |= 1 << pv
        if occ >= 4:
            distinct = _POPCOUNT[mask]
            if distinct >= 4:
                entropy_adj -= (distinct - 3) * (distinct - 2) * clash_w
            elif distinct <= 2:
                entropy_adj += 2.5

    val += open_same_pairs - dead_same_pairs * (10.0 + 6.0 * pressure)
    val += ladder_links + tile_value + center_pull + entropy_adj
    return val


def _exact_reroll_ev(
    state: FastState,
    piece: Piece,
    best_val: float,
    has_adj: bool,
    turn: int,
    rerolls_left: int,
) -> float:
    """Compute exact 1-ply E[V_reroll] over 21 open or 6 island chance outcomes using score_afterstate."""
    grid = state.grid
    empty_indices = [i for i in range(25) if grid[i] == 0]
    if has_adj:
        adj_edges = [(a, b) for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0]
        outcomes = OPEN_CHANCE_OUTCOMES
    else:
        adj_edges = []
        outcomes = ISLAND_CHANCE_OUTCOMES

    cur_kind = piece.kind
    if cur_kind == "single":
        cur_n1 = piece.num1
        cur_n2 = 0
    else:
        p2 = piece.num2 or 0
        if piece.num1 <= p2:
            cur_n1, cur_n2 = piece.num1, p2
        else:
            cur_n1, cur_n2 = p2, piece.num1

    next_rerolls = rerolls_left - 1
    # Clamp -100000.0 lethal sentinel to true value scale so 1-ply expectation isn't distorted
    lethal_floor = -2200.0 if rerolls_left >= 2 else -4500.0

    ev = 0.0
    for kind, n1, n2, prob in outcomes:
        if kind == cur_kind and n1 == cur_n1 and n2 == cur_n2:
            ev += prob * best_val
            continue

        best_v = -1e18
        if kind == "single":
            for idx in empty_indices:
                ns, delta, blasts, cleared = apply_placement(state, idx, n1)
                v = score_afterstate(ns, delta, blasts, cleared, turn, next_rerolls)
                if v > best_v:
                    best_v = v
        else:
            for a, b in adj_edges:
                ns1, d1, b1, c1 = apply_placement(state, a, n1, b, n2)
                v1 = score_afterstate(ns1, d1, b1, c1, turn, next_rerolls)
                if v1 > best_v:
                    best_v = v1
                ns2, d2, b2, c2 = apply_placement(state, b, n1, a, n2)
                v2 = score_afterstate(ns2, d2, b2, c2, turn, next_rerolls)
                if v2 > best_v:
                    best_v = v2

        if best_v < lethal_floor:
            best_v = lethal_floor
        ev += prob * best_v

    return ev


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
    """Exact 1-ply E[V_reroll] option-value reroll policy calibrated to score_afterstate's scale."""
    if rerolls_left <= 0:
        return False

    # Always escape guaranteed lethal immediately
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    # Fast gating: only run the 21/6 chance loop on tight or non-merging positions
    if empty_now > 11:
        return False
    if best_delta > 0 and best_after_empty > 3:
        return False

    ev_reroll = _exact_reroll_ev(state, piece, best_val, has_adj, turn, rerolls_left)
    reroll_gain = ev_reroll - best_val

    # Nonlinear scarcity cost: preserve the final reroll for genuine high-EV survival or blast swings
    if rerolls_left >= 3:
        scarcity_cost = 0.0
    elif rerolls_left == 2:
        scarcity_cost = 35.0
    else:
        scarcity_cost = 90.0

    # Board openness cost: more empty cells => more natural draws before crunch time
    openness_cost = (empty_now - 5) * 28.0 if empty_now > 5 else 0.0

    # On an island board with >= 5 cells left, future draws are already 100% singles
    island_cost = 20.0 if (not has_adj and empty_now >= 5) else 0.0

    # Survival urgency discount when the best placement leaves <= 2 empty cells
    if best_after_empty == 1:
        urgency_discount = 45.0
    elif best_after_empty == 2:
        urgency_discount = 20.0
    else:
        urgency_discount = 0.0

    # Modest multi-turn compounding discount when a 6 immediately fires a 3x3 Star blast
    star_discount = 25.0 if (best_delta == 0 and _has_star_blast_trigger(state.grid)) else 0.0

    option_cost = 85.0 + scarcity_cost + openness_cost + island_cost - urgency_discount - star_discount
    if option_cost < 35.0:
        option_cost = 35.0

    return reroll_gain > option_cost
