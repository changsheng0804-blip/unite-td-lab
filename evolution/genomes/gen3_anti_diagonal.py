"""Gen 3 Anti-Diagonal-Star Specialist: Prevents diagonal 2nd Stars, guards bridge cells, and protects Star-Star pairs."""

from __future__ import annotations

from engine.fast_sim import (
    AREA3X3,
    DIST_CENTER,
    NEIGHBORS4,
    STAR_NUM,
    FastState,
    count_adjacent_empty_pairs,
)
from engine.models import Piece

GENOME_META = {
    "id": "gen3_anti_diagonal",
    "generation": 3,
    "parents": ["gen2_hybrid"],
    "role": "AntiDiagonalSpecialist",
    "hypothesis": (
        "保留 gen2_hybrid 的核心合并覆盖概率、孤立高块熵债、3x3 局部杂乱度、空位凝聚度与重抽机制，"
        "并针对归因报告中 Seed 3/9/10 对角滞留双星/三星的唯一残余死因注入两项 O(25) 定向机制："
        "(1) 严格防对角成星（Strict Diagonal-Star Prevention）：当盘面已有 1 颗星时，大幅强化正交邻接星星的 6/5 站位与"
        "星旁 6-触发/5-触发落点奖励（使第 2 颗星正交贴合第 1 颗星诞生），同时惩罚在非正交邻接位置（尤重 d=2 对角位）"
        "形成第 2 颗星的 6-触发格与无桥接对角 6-对；"
        "(2) 双星贴合对保护与神圣桥格优先（2-Star Pair Protection & Bridge Priority）：当盘面存在 2+ 颗星时，"
        "将对角/间隔双星的正交桥接格视为神圣通道（空位重奖、活跃 6 温和保值、1..5 杂格重罚），"
        "并强力保护已贴合 ★-★ 对的呼吸空间与星旁 6 牵引，杜绝双星被杂格锁死。"
    ),
}

# Precomputed 9 inner 3x3 patches for local value-diversity (entropy) evaluation
_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)

# Precomputed popcount lookup for 8-bit masks (0..255)
_POPCOUNT8: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))


def _popcount_fallback(x: int) -> int:
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


_POPCOUNT_MASK = int.bit_count if hasattr(int, "bit_count") else _popcount_fallback

# Precomputed 5x5 topological geometry tables (O(1) lookups in inner loop)
_MANHATTAN: tuple[tuple[int, ...], ...] = tuple(
    tuple(abs((i % 5) - (j % 5)) + abs((i // 5) - (j // 5)) for j in range(25))
    for i in range(25)
)

# For any pair (i, j) at Manhattan distance 2, the 1 (orthogonal) or 2 (diagonal) common bridge cells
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


def _board_coverage_info(grid: list[int]) -> tuple[int, bool]:
    """Compute (distinct_1_to_6_merge_coverage, has_immediate_star_blast_trigger) in O(25)."""
    in_pair = [False] * 25
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == v:
                in_pair[idx] = True
                break

    cov_mask = 0
    has_star_blast_trigger = False

    for idx in range(25):
        if grid[idx] != 0:
            continue
        c1 = c2 = c3 = c4 = c5 = c6 = 0
        p1 = p2 = p3 = p4 = p5 = p6 = False
        star_nbs = 0
        paired_star_nb = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                continue
            if nv == 1:
                c1 += 1
                if in_pair[nb]:
                    p1 = True
            elif nv == 2:
                c2 += 1
                if in_pair[nb]:
                    p2 = True
            elif nv == 3:
                c3 += 1
                if in_pair[nb]:
                    p3 = True
            elif nv == 4:
                c4 += 1
                if in_pair[nb]:
                    p4 = True
            elif nv == 5:
                c5 += 1
                if in_pair[nb]:
                    p5 = True
            elif nv == 6:
                c6 += 1
                if in_pair[nb]:
                    p6 = True
            else:  # STAR_NUM == 7
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        if c1 >= 2 or p1:
            cov_mask |= 1 << 1
        if c2 >= 2 or p2:
            cov_mask |= 1 << 2
        if c3 >= 2 or p3:
            cov_mask |= 1 << 3
        if c4 >= 2 or p4:
            cov_mask |= 1 << 4
        if c5 >= 2 or p5:
            cov_mask |= 1 << 5
        if c6 >= 2 or p6:
            cov_mask |= 1 << 6
            if star_nbs >= 2 or paired_star_nb:
                has_star_blast_trigger = True

    return _POPCOUNT8[cov_mask], has_star_blast_trigger


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Anti-diagonal-Star hybrid evaluator preserving gen2_hybrid's core with strict orthogonal Star-pair & bridge control."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)

    # Smooth board pressure in [0.0, 1.0]: 0.0 on open board (empty >= 14), 1.0 at empty == 1
    pressure = 0.0 if empty >= 14 else (14.0 - empty) / 13.0

    # 1. Dynamic survival, space flexibility & immediate score/blast payoff
    val = empty * (40.0 + 24.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure)
    if empty <= 6:
        d = 7 - empty
        val -= d * d * 28.0

    val += score_delta * (10.5 + 3.5 * pressure)
    if star_blasts > 0:
        val += star_blasts * (125.0 + 40.0 * pressure) + blast_cleared * (22.0 + 8.0 * pressure)

    # Pass 1: Local structural properties, empty bitmask, and high-tier/Star index lists
    empty_mask = 0
    in_pair = [False] * 25
    empty_nb = [0] * 25
    has_feeder = [False] * 25
    has_ladder = [False] * 25
    bridged = [False] * 25
    stars: list[int] = []
    sixes: list[int] = []
    fives: list[int] = []

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            empty_mask |= 1 << idx
            continue
        if v == STAR_NUM:
            stars.append(idx)
        elif v == 6:
            sixes.append(idx)
        elif v == 5:
            fives.append(idx)

        e_cnt = 0
        for nb in NEIGHBORS4[idx]:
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

    n_stars = len(stars)
    single_star = stars[0] if n_stars == 1 else -1

    # 2. Empty-Space Connected-Component Cohesion (bitmask flood-fill in O(25))
    if empty >= 2:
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

        val += largest_empty_comp * (1.8 + 1.0 * pressure)
        val -= (empty_components - 1) * (4.5 + 5.5 * pressure)
        val -= isolated_empties * (3.5 + 2.5 * pressure)

    # Edge-level pair and ladder accounting (each undirected edge counted once via nb > idx)
    open_same_pairs = 0.0
    dead_same_pairs = 0
    ladder_links = 0.0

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
                ladder_links += 9.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                ladder_links += 3.0 + (v if v > nv else nv) * 0.7

    # Pass 2: Empty-cell 1-tile-away merge coverage, chain triggers & Anti-Diagonal Star triggers
    cov_mask = 0
    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0
    star_pad_bonus = 0.0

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

        # Mark cells participating in an open 2-step bridge as supported
        if c1 >= 2 or c2 >= 2 or c3 >= 2 or c4 >= 2 or c5 >= 2 or c6 >= 2:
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
                if star_nbs >= 2 or paired_star_nb:
                    # 5->6->★ blast cascade on a Golden Blast Pad
                    star_trigger_bonus += 28.0
            if n_stars == 1 and star_nbs == 1:
                # 5-merge births a 6 orthogonally touching the 1st Star
                star_trigger_bonus += 16.0
        if c6 >= 2 or p6:
            cov_mask |= 1 << 6
            total_triggers += 1
            if star_nbs >= 2 or paired_star_nb:
                # Immediate 3-Star blast trigger on a bridge cell or ★-★ border
                star_trigger_bonus += 165.0
            elif star_nbs == 1:
                # Births a 2nd Star ORTHOGONALLY touching the 1st Star
                star_trigger_bonus += 78.0
            elif n_stars == 1:
                # Strict Diagonal-Star Prevention: penalize 6-triggers that birth a non-touching 2nd Star
                d_s0 = _MANHATTAN[idx][single_star]
                star_trigger_bonus -= 24.0 if d_s0 == 2 else 32.0

        # Golden Blast Pad & Star Landing Pad readiness
        if star_nbs >= 2 or paired_star_nb:
            star_pad_bonus += 22.0 + (20.0 if c6 == 1 else 0.0) + (6.0 if c5 >= 1 else 0.0)
        elif star_nbs == 1:
            if c6 == 1:
                star_pad_bonus += 14.0
            elif c5 >= 1:
                star_pad_bonus += 4.5

    # 3. Exact next-turn merge-completion probability from distinct 1..6 coverage
    distinct_k = _POPCOUNT8[cov_mask]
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
    val += chain_trigger_bonus + star_trigger_bonus + star_pad_bonus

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
                if n_stars == 0:
                    center_pull += (4 - DIST_CENTER[idx]) * 1.8
            else:
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 22.0 * (1.0 - 0.25 * pressure)
                if n_stars == 0:
                    center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)

    # 5. Anti-Diagonal Star Topology, Sacred Bridge Priority & Pair Breathing Protection
    star_topology = 0.0
    if n_stars >= 1:
        # Per-Star base value, breathing room (anti-entombment), and central anchoring
        base_star_val = 22.0 if n_stars == 1 else 14.0
        center_w = 4.5 if n_stars == 1 else 3.5
        for s in stars:
            star_topology += base_star_val + (4 - DIST_CENTER[s]) * center_w
            s_empty = empty_nb[s]
            if s_empty == 0:
                star_topology -= 36.0 + 12.0 * pressure
            else:
                star_topology += 8.0 * (s_empty if s_empty <= 2 else 2) + (2.0 if s_empty >= 3 else 0.0)

        if n_stars == 1:
            # Strict Diagonal-Star Prevention: funnel 6s and 5s ORTHOGONALLY adjacent to the 1st Star
            s0 = single_star
            for idx in sixes:
                d = _MANHATTAN[idx][s0]
                if d == 1:
                    star_topology += 26.0 + (6.0 if empty_nb[idx] > 0 else 0.0)
                elif d == 2:
                    # Check if this d=2 six has an open bridge cell touching s0 AND is not paired off-star
                    has_open_bridge = False
                    for b in _BRIDGE_CELLS[idx][s0]:
                        if grid[b] == 0:
                            has_open_bridge = True
                            break
                    paired_off_star = False
                    if in_pair[idx]:
                        for nb in NEIGHBORS4[idx]:
                            if grid[nb] == 6 and _MANHATTAN[nb][s0] >= 2:
                                paired_off_star = True
                                break
                    if has_open_bridge and not paired_off_star:
                        star_topology += 2.0
                    else:
                        star_topology -= 12.0 + 4.0 * pressure
                else:
                    star_topology -= (12.0 + 6.0 * pressure) * (d - 2)

            for idx in fives:
                d = _MANHATTAN[idx][s0]
                if d == 1:
                    star_topology += 9.5
                elif d == 2:
                    star_topology += 3.5
                else:
                    star_topology -= (4.0 + 2.5 * pressure) * (d - 2)

        else:
            # n_stars >= 2: 2-Star Pair Protection & Sacred Bridge Priority
            pair_star_adj_mask = 0
            empty_bridge_adj_mask = 0

            for i in range(n_stars):
                s1 = stars[i]
                for j in range(i + 1, n_stars):
                    s2 = stars[j]
                    d = _MANHATTAN[s1][s2]
                    if d == 1:
                        pair_nb_mask = (_NB_MASKS[s1] | _NB_MASKS[s2]) & ~((1 << s1) | (1 << s2))
                        pair_star_adj_mask |= pair_nb_mask
                        pair_libs = _POPCOUNT_MASK(pair_nb_mask & empty_mask)
                        if pair_libs >= 2:
                            star_topology += 88.0 + (pair_libs if pair_libs <= 4 else 4) * 12.0
                        elif pair_libs == 1:
                            star_topology += 64.0 + 12.0
                        else:
                            star_topology -= 60.0 + 20.0 * pressure

                        # Penalize low-value clutter (1..4) crowding a tight ★-★ pair
                        if pair_libs <= 2:
                            clutter_w = 8.0 + 6.0 * pressure
                            m = pair_nb_mask & ~empty_mask
                            while m:
                                bit = m & -m
                                m ^= bit
                                cell = bit.bit_length() - 1
                                cv = grid[cell]
                                if 1 <= cv <= 4:
                                    star_topology -= clutter_w
                    elif d == 2:
                        # Unmerged diagonal/2-gap pair tax + sacred per-bridge-cell valuation
                        star_topology -= 22.0
                        empty_bridges = 0
                        six_bridges = 0
                        for b in _BRIDGE_CELLS[s1][s2]:
                            bv = grid[b]
                            if bv == 0:
                                empty_bridges += 1
                                star_topology += 20.0
                                empty_bridge_adj_mask |= _NB_MASKS[b]
                            elif bv == 6:
                                six_bridges += 1
                                if empty_nb[b] > 0:
                                    star_topology += 8.0
                                else:
                                    star_topology -= 10.0 + 6.0 * pressure
                            elif bv == 5:
                                star_topology -= 20.0 + 10.0 * pressure
                            else:
                                # 1..4 clutter in a sacred diagonal/gap bridge cell
                                star_topology -= 30.0 + 15.0 * pressure

                        if empty_bridges == 0:
                            if six_bridges == 0:
                                star_topology -= 40.0 + 20.0 * pressure
                            else:
                                star_topology -= 14.0 + 6.0 * pressure
                    else:
                        # Far-stranded Stars (Manhattan distance >= 3)
                        star_topology -= (32.0 + 18.0 * pressure) * (d - 1)

            # Star-Magnet Field for n_stars >= 2: pull 6s/5s to Stars, ★-★ borders, and open bridges
            for idx in sixes:
                min_d = 9
                for s in stars:
                    d = _MANHATTAN[idx][s]
                    if d < min_d:
                        min_d = d
                if min_d == 1:
                    star_topology += 20.0
                    if (1 << idx) & pair_star_adj_mask:
                        star_topology += 8.0
                elif min_d == 2:
                    star_topology += 6.0
                else:
                    star_topology -= (10.0 + 5.0 * pressure) * (min_d - 2)
                if (1 << idx) & empty_bridge_adj_mask:
                    star_topology += 10.0

            for idx in fives:
                min_d = 9
                for s in stars:
                    d = _MANHATTAN[idx][s]
                    if d < min_d:
                        min_d = d
                if min_d == 1:
                    star_topology += 6.5
                elif min_d == 2:
                    star_topology += 4.0
                elif min_d >= 4:
                    star_topology -= (4.0 + 2.0 * pressure) * (min_d - 3)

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
            distinct = _POPCOUNT8[mask]
            if distinct >= 4:
                entropy_adj -= (distinct - 3) * (distinct - 2) * clash_w
            elif distinct <= 2:
                entropy_adj += 2.5

    val += open_same_pairs - dead_same_pairs * (10.0 + 6.0 * pressure)
    val += ladder_links + tile_value + center_pull + star_topology + entropy_adj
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
    """Coverage-gated, Star-blast-aware, and topology-degradation-aware reroll policy."""
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    if best_delta > 0 and best_after_empty >= 4:
        return False

    distinct_k, has_star_blast_trigger = _board_coverage_info(state.grid)

    # High-leverage Star-blast opportunity: reroll a dead piece when a 6 immediately fires a 3x3 blast
    if (
        has_star_blast_trigger
        and best_delta == 0
        and empty_now <= 10
        and (rerolls_left >= 2 or empty_now <= 6)
    ):
        return True

    if best_delta == 0:
        # Zero-coverage board: rerolling cannot trigger a merge; only reroll a double at death's door
        if distinct_k == 0:
            return piece.kind == "double" and best_after_empty <= 1

        p_hit = _OPEN_MERGE_PROB[distinct_k] if has_adj else _ISLAND_MERGE_PROB[distinct_k]

        if best_after_empty <= 1:
            return True
        if best_after_empty <= 2 and p_hit >= 0.30:
            return True

        if rerolls_left >= 2:
            if empty_now <= 6 and p_hit >= 0.50:
                return True
            if (
                piece.kind == "double"
                and empty_now <= 8
                and p_hit >= 0.65
                and (cur_val - best_val) > 85.0
            ):
                return True
            # Avoid forced placements that severely degrade Star/empty topology when merge hit prob is solid
            if empty_now <= 8 and p_hit >= 0.45 and (cur_val - best_val) > 105.0:
                return True
        else:
            # Conserve final reroll for genuine high-EV survival crisis
            if empty_now <= 4 and p_hit >= 0.50:
                return True

    return False
