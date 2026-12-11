"""Gen 2 Star-Corridor Architect Genome: Orthogonal Bridge Protection & Star-Funneling Policy."""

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
    "id": "gen2_star_corridor",
    "generation": 2,
    "parents": ["gen1_challenger"],
    "role": "StarCorridorArchitect",
    "hypothesis": (
        "在 gen1_challenger 的动态压力、覆盖概率与熵债框架基础上，针对归因报告中多星棋盘格/近距孤星被中低值杂格阻断致死的典型败局（Seed 6/20/21），"
        "引入两大 O(25) 机制：(1) 星廊与正交桥保护（Star-Corridor & Orthogonal Bridge）：对双星及多星间的 1-2 个正交桥接格（尤重对角 d=2 桥格及共享枢纽桥格）"
        "逐格评分，重奖保持空位或活跃 6、重罚填入 1..4 杂格与完全封死通道，并对 d=3 通道阻断施压；"
        "(2) 星星漏斗牵引（Star-Funneling）：利用 max(tag) 合并落点规则，在盘面存在 1+ 星星时大幅激励落点正交邻接星星的 6-对/6-桥及 5-对/5-桥完成格，"
        "将高阶合并与 5->6->★ 连消直接导入星旁或星桥以高效引爆星爆。"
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


def _board_coverage_info(grid: list[int]) -> tuple[int, int]:
    """Compute (distinct_1_to_6_merge_coverage, distinct_immediate_star_blast_values) in O(25)."""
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
    blast_mask = 0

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
        has_5_trigger = c5 >= 2 or p5
        if has_5_trigger:
            cov_mask |= 1 << 5
        if c6 >= 2 or p6:
            cov_mask |= 1 << 6
            if star_nbs >= 2 or paired_star_nb:
                blast_mask |= 1 << 6
                # Under max(tag), placing a 5 here upgrades to 6 at idx and chains straight into ★ blast
                if has_5_trigger:
                    blast_mask |= 1 << 5

    return _POPCOUNT[cov_mask], _POPCOUNT[blast_mask]


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Pressure-adaptive afterstate evaluator with Star-Corridor bridge protection & Star-Funneling."""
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
        val += star_blasts * (125.0 + 40.0 * pressure) + blast_cleared * (22.0 + 8.0 * pressure)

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
                ladder_links += 13.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                ladder_links += 3.0 + (v if v > nv else nv) * 0.7

    # Pass 2: Empty-cell 1-tile-away merge coverage, chain triggers & Star-Funneling
    cov_mask = 0
    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_funnel_bonus = 0.0
    has_stars = len(stars) > 0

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

        has_5_trig = c5 >= 2 or p5
        has_6_trig = c6 >= 2 or p6

        if has_5_trig:
            cov_mask |= 1 << 5
            total_triggers += 1
            if nb_mask & (1 << 6):
                chain_trigger_bonus += 36.0 if has_6_trig else 18.0

        if has_6_trig:
            cov_mask |= 1 << 6
            total_triggers += 1

        # Star-Funneling: exploit max(tag) merge-target rule at Star-adjacent empty cells
        if has_stars and star_nbs > 0:
            is_blast_pad = star_nbs >= 2 or paired_star_nb
            if has_6_trig:
                if is_blast_pad:
                    star_funnel_bonus += 180.0 + 40.0 * pressure
                else:
                    star_funnel_bonus += 82.0 + 20.0 * pressure
            elif c6 == 1:
                # Single 6 already staging right beside a Star-adjacent empty completion pad
                star_funnel_bonus += 22.0 if is_blast_pad else 10.0

            if has_5_trig:
                if has_6_trig:
                    # 5 -> 6 -> ★ chain directly lands on this Star-adjacent cell
                    if is_blast_pad:
                        star_funnel_bonus += 95.0 + 25.0 * pressure
                    else:
                        star_funnel_bonus += 45.0 + 10.0 * pressure
                else:
                    # 5 -> 6 merge lands a fresh 6 right onto this Star-adjacent cell
                    if is_blast_pad:
                        star_funnel_bonus += 36.0 + (14.0 if c6 == 1 else 0.0)
                    else:
                        star_funnel_bonus += 24.0 + (10.0 if c6 == 1 else 0.0)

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
    val += chain_trigger_bonus + star_funnel_bonus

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
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 22.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)

    # 5. Star-Corridor & Orthogonal Bridge Evaluation
    n_stars = len(stars)
    if n_stars == 1:
        s0 = stars[0]
        val += 24.0 + (4 - DIST_CENTER[s0]) * 4.5
        if has_feeder[s0]:  # adjacent to 6
            val += 18.0
        if empty_nb[s0] == 0:
            val -= 16.0
    elif n_stars >= 2:
        for s in stars:
            val += 16.0 + (4 - DIST_CENTER[s]) * 3.5
            if has_feeder[s]:
                val += 12.0

        # Track unique d == 2 orthogonal bridge cells and how many Star pairs share each hub
        bridge_hits = [0] * 25
        bridge_cells: list[int] = []

        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                dx = abs(x1 - x2)
                dy = abs(y1 - y2)
                d = dx + dy

                if d == 1:
                    if empty_nb[s1] + empty_nb[s2] > 0:
                        val += 90.0
                    else:
                        val -= 40.0
                elif d == 2:
                    if x1 == x2:
                        mid = ((y1 + y2) >> 1) * 5 + x1
                        if bridge_hits[mid] == 0:
                            bridge_cells.append(mid)
                        bridge_hits[mid] += 1
                        mv = grid[mid]
                        if mv == 0 or (mv == 6 and (in_pair[mid] or bridged[mid] or empty_nb[mid] > 0)):
                            val += 12.0
                        else:
                            val -= 24.0 + 14.0 * pressure
                    elif y1 == y2:
                        mid = y1 * 5 + ((x1 + x2) >> 1)
                        if bridge_hits[mid] == 0:
                            bridge_cells.append(mid)
                        bridge_hits[mid] += 1
                        mv = grid[mid]
                        if mv == 0 or (mv == 6 and (in_pair[mid] or bridged[mid] or empty_nb[mid] > 0)):
                            val += 12.0
                        else:
                            val -= 24.0 + 14.0 * pressure
                    else:
                        # Diagonal Stars (the primary Seed 6 / Seed 20 checkerboard trap)
                        m1 = y1 * 5 + x2
                        m2 = y2 * 5 + x1
                        if bridge_hits[m1] == 0:
                            bridge_cells.append(m1)
                        bridge_hits[m1] += 1
                        if bridge_hits[m2] == 0:
                            bridge_cells.append(m2)
                        bridge_hits[m2] += 1

                        v1 = grid[m1]
                        v2 = grid[m2]
                        open1 = v1 == 0 or (v1 == 6 and (in_pair[m1] or bridged[m1] or empty_nb[m1] > 0))
                        open2 = v2 == 0 or (v2 == 6 and (in_pair[m2] or bridged[m2] or empty_nb[m2] > 0))
                        if open1 and open2:
                            val += 16.0
                        elif open1 or open2:
                            val += 4.0
                        else:
                            # Both orthogonal bridges are clogged/entombed -> severe blockade
                            val -= 28.0 + 16.0 * pressure
                elif d == 3:
                    val -= (22.0 + 16.0 * pressure) * 2
                    # Check whether any shortest-path corridor of 2 intermediate cells is clear (0 or 6)
                    has_clear_corridor = False
                    if dx == 0:
                        ylo = y1 if y1 < y2 else y2
                        c_a = (ylo + 1) * 5 + x1
                        c_b = (ylo + 2) * 5 + x1
                        if (grid[c_a] == 0 or grid[c_a] == 6) and (grid[c_b] == 0 or grid[c_b] == 6):
                            has_clear_corridor = True
                    elif dy == 0:
                        xlo = x1 if x1 < x2 else x2
                        c_a = y1 * 5 + (xlo + 1)
                        c_b = y1 * 5 + (xlo + 2)
                        if (grid[c_a] == 0 or grid[c_a] == 6) and (grid[c_b] == 0 or grid[c_b] == 6):
                            has_clear_corridor = True
                    elif dx == 1:
                        # Knight's-move vertical (dx=1, dy=2)
                        ymid = (y1 + y2) >> 1
                        a1 = y1 * 5 + x2
                        a2 = ymid * 5 + x2
                        b1 = ymid * 5 + x1
                        b2 = y2 * 5 + x1
                        ok_a1 = grid[a1] == 0 or grid[a1] == 6
                        ok_a2 = grid[a2] == 0 or grid[a2] == 6
                        ok_b1 = grid[b1] == 0 or grid[b1] == 6
                        ok_b2 = grid[b2] == 0 or grid[b2] == 6
                        if (ok_a1 and ok_a2) or (ok_b1 and ok_a2) or (ok_b1 and ok_b2):
                            has_clear_corridor = True
                    else:
                        # Knight's-move horizontal (dx=2, dy=1)
                        xmid = (x1 + x2) >> 1
                        a1 = y2 * 5 + x1
                        a2 = y2 * 5 + xmid
                        b1 = y1 * 5 + xmid
                        b2 = y1 * 5 + x2
                        ok_a1 = grid[a1] == 0 or grid[a1] == 6
                        ok_a2 = grid[a2] == 0 or grid[a2] == 6
                        ok_b1 = grid[b1] == 0 or grid[b1] == 6
                        ok_b2 = grid[b2] == 0 or grid[b2] == 6
                        if (ok_a1 and ok_a2) or (ok_b1 and ok_a2) or (ok_b1 and ok_b2):
                            has_clear_corridor = True

                    if has_clear_corridor:
                        val += 10.0
                    else:
                        val -= 12.0 + 6.0 * pressure
                else:
                    # Distant Stars (d >= 4) are severe entropy debt
                    val -= (22.0 + 16.0 * pressure) * (d - 1)

        # Evaluate each unique orthogonal bridge cell once, weighted by shared-hub multiplicity
        for b in bridge_cells:
            hits = bridge_hits[b]
            mult = 1.0 + 0.45 * ((hits if hits <= 3 else 3) - 1)
            bv = grid[b]
            if bv == 0:
                # Golden bridge pad: empty and ready for 6-merge or 5->6->★ blast
                has_empty_adj = False
                for nb in NEIGHBORS4[b]:
                    if grid[nb] == 0:
                        has_empty_adj = True
                        break
                val += ((28.0 + 10.0 * pressure) + (6.0 if has_empty_adj else 0.0)) * mult
            elif bv == 6:
                if in_pair[b] or bridged[b] or empty_nb[b] > 0:
                    val += (22.0 + 8.0 * pressure) * mult
                else:
                    # Entombed 6 on a bridge is still better than clutter, but needs unlocking
                    val += 5.0 * mult
            elif bv == 5:
                if in_pair[b] or bridged[b]:
                    val += 4.0 * mult
                else:
                    val -= (8.0 + 5.0 * pressure) * mult
            elif bv < STAR_NUM:
                # Clutter 1..4 wedged inside a Star bridge cell: heavy penalty
                clutter_pen = (26.0 + 16.0 * pressure) + (0.0 if (in_pair[b] or bridged[b]) else 8.0)
                val -= clutter_pen * mult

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
    """Coverage-aware and Star-blast-aware reroll policy avoiding zero-coverage waste."""
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    if best_delta > 0 and best_after_empty >= 4:
        return False

    distinct_k, blast_ways = _board_coverage_info(state.grid)

    # High-leverage Star-blast opportunity: reroll a dead piece when a 6 (or 5->6 chain) immediately blasts
    if blast_ways >= 2 and best_delta == 0 and empty_now <= 11:
        return True
    if (
        blast_ways >= 1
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
        else:
            # Conserve final reroll for genuine high-EV survival crisis
            if empty_now <= 4 and p_hit >= 0.50:
                return True

    return False
