"""Gen 4 Reroll & Endgame Refiner Genome.

Preserves gen2_double_coverage's #1 100-seed champion afterstate evaluator intact while
systematically upgrading its late-game survival and 3-reroll chip policy:
1. Exact open-board (has_adj: 27.8% / 51.1%) vs. Island (16.7% / 33.3%) probability
   asymmetry and adjacent-empty-pair preservation (losing_adj_risk).
2. Full Star-blast rescue window detection covering 6->★, 5->6->★, and 4->5->6->★
   chains (plus 2-step cascade rescues) with exact draw probability p_blast and 3x3
   clear-yield estimation, eliminating the isolated 5.6% single-only blast trap.
3. Strict zero-waste discipline when the current piece already produces a safe merge
   or when the board has zero live merge triggers (unless lethal / double single-dodge).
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
    "id": "gen4_reroll_refined",
    "generation": 4,
    "parents": ["gen2_double_coverage"],
    "role": "RerollRefiner",
    "hypothesis": (
        "完整保留百种子冠军 gen2_double_coverage 的 score_afterstate 落子评估引擎，"
        "系统升级残局生存与 3 次重抽芯片策略 should_reroll："
        "(1) 精确刻画 has_adj 开放盘（27.8% / 51.1%）与孤岛盘（16.7% / 33.3%）的概率优势不对称，"
        "在双块或最后相邻空位对即将破坏 has_adj 前抢占高胜率重抽窗口，并避免在孤岛 5-6 空位期过早耗尽重抽；"
        "(2) 扩展星爆救援检测至 6->★、5->6->★ 及 4->5->6->★ 连消星爆与 2-step 连消窗口，"
        "以精确命中率 p_blast 与 3x3 清场数门控，根治孤立单格 5.6% 假星爆误抽；"
        "(3) 严守安全消除不浪费与零触发盘不空抽（非致死/非双块保命）纪律，最大化残局翻转率。"
    ),
}

# Precomputed 9 inner 3x3 patches for local value-diversity (entropy) evaluation
_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)

# Precomputed popcount lookup for 8-bit masks (0..255)
_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))

# Exact double-piece hit probability: 1 - C(6 - k_double, 2) / 15 for k_double in 0..6
_DOUBLE_HIT_PROB: tuple[float, ...] = (
    0.0,
    5.0 / 15.0,
    9.0 / 15.0,
    12.0 / 15.0,
    14.0 / 15.0,
    15.0 / 15.0,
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

# Active 2-step chain trigger bonuses indexed by triggering value v in 1..5
_CHAIN2_BONUS: tuple[float, ...] = (0.0, 26.0, 28.0, 32.0, 38.0, 46.0)
# 1-step merge landing next to v+1 (forming a new v+1 pair) indexed by v in 1..5
_CHAIN1_BONUS: tuple[float, ...] = (0.0, 11.0, 12.0, 14.0, 16.0, 20.0)


def _board_reroll_profile(grid: list[int]) -> tuple[int, int, int, int, int, int, int, int]:
    """Compute exact reroll draw-profile in O(25).

    Returns:
        (k_single, k_double, kb_single, kb_double, kc_single, kc_double,
         max_blast_clear_double, max_blast_clear_single)
    where:
        - k_single / k_double: distinct 1..6 values triggering any merge (all vs. double-accessible)
        - kb_single / kb_double: distinct 1..6 values triggering a Star blast
          (1-step 6->★, 2-step 5->6->★, or 3-step 4->5->6->★)
        - kc_single / kc_double: distinct 1..6 values triggering a 2+ step cascade or Star blast
        - max_blast_clear_*: max occupied cells inside the 3x3 blast zone of a Star-blast trigger
    """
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
    blast_single_mask = 0
    blast_double_mask = 0
    cascade_single_mask = 0
    cascade_double_mask = 0
    max_blast_clear_double = 0
    max_blast_clear_single = 0

    for idx in range(25):
        if grid[idx] != 0:
            continue

        cnt = [0, 0, 0, 0, 0, 0, 0]
        pair_mask = 0
        star_nbs = 0
        paired_star_nb = False
        has_empty_nb = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
                continue
            if nv < STAR_NUM:
                cnt[nv] += 1
                if in_pair[nb]:
                    pair_mask |= 1 << nv
            else:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        can6 = cnt[6] >= 2 or bool(pair_mask & (1 << 6))
        can5 = cnt[5] >= 2 or bool(pair_mask & (1 << 5))
        star_blast_ready = star_nbs >= 2 or paired_star_nb
        occ3x3 = -1

        for v in range(1, 7):
            v_bit = 1 << v
            if cnt[v] < 2 and not (pair_mask & v_bit):
                continue

            single_cov_mask |= v_bit
            if has_empty_nb:
                double_cov_mask |= v_bit

            is_blast = False
            if star_blast_ready:
                if v == 6:
                    is_blast = True
                elif v == 5 and can6:
                    is_blast = True
                elif v == 4 and can5 and can6:
                    is_blast = True

            if is_blast:
                blast_single_mask |= v_bit
                cascade_single_mask |= v_bit
                if occ3x3 < 0:
                    occ3x3 = 0
                    for b in AREA3X3[idx]:
                        if grid[b] != 0:
                            occ3x3 += 1
                if occ3x3 > max_blast_clear_single:
                    max_blast_clear_single = occ3x3
                if has_empty_nb:
                    blast_double_mask |= v_bit
                    cascade_double_mask |= v_bit
                    if occ3x3 > max_blast_clear_double:
                        max_blast_clear_double = occ3x3
            elif v <= 5:
                nxt = v + 1
                if cnt[nxt] >= 2 or (pair_mask & (1 << nxt)):
                    cascade_single_mask |= v_bit
                    if has_empty_nb:
                        cascade_double_mask |= v_bit

    return (
        _POPCOUNT[single_cov_mask],
        _POPCOUNT[double_cov_mask],
        _POPCOUNT[blast_single_mask],
        _POPCOUNT[blast_double_mask],
        _POPCOUNT[cascade_single_mask],
        _POPCOUNT[cascade_double_mask],
        max_blast_clear_double,
        max_blast_clear_single,
    )


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    """Exact double-coverage, ergonomic-pair, multi-step chain & anti-pocket afterstate evaluator."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)
    is_open = adj_empty > 0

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
    cascade_pair_bonus = 0.0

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

    # Edge-level pair, ladder, and adjacent 2-group cascade setup accounting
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
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 26.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                hi = v if v > nv else nv
                ladder_links += 3.0 + hi * 0.7
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 10.0 + hi * 1.8

    # Pass 2: Empty-cell exact single/double merge coverage, multi-step chains & dead 1-cell pockets
    single_cov_mask = 0
    double_cov_mask = 0
    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0
    dead_pocket_penalty = 0.0

    # Per-empty-cell summaries for Pass 2b (double-piece ergonomics)
    e_trig = [0] * 25
    e_nb_num = [0] * 25
    e_empty_deg = [0] * 25

    for idx in range(25):
        if grid[idx] != 0:
            continue

        cnt = [0, 0, 0, 0, 0, 0, 0]
        pair_mask = 0
        nb_mask = 0
        star_nbs = 0
        paired_star_nb = False
        e_deg = 0

        nbs = NEIGHBORS4[idx]
        for nb in nbs:
            nv = grid[nb]
            if nv == 0:
                e_deg += 1
                continue
            nb_mask |= 1 << nv
            nb_is_pair = in_pair[nb]
            if nb_is_pair:
                pair_mask |= 1 << nv
            if nv < STAR_NUM:
                cnt[nv] += 1
            else:
                star_nbs += 1
                if nb_is_pair:
                    paired_star_nb = True

        e_empty_deg[idx] = e_deg
        e_nb_num[idx] = nb_mask & 0x7E  # bits 1..6 only

        # Mark cells participating in an open 2-step bridge (counts >= 2) as supported
        if (
            cnt[1] >= 2
            or cnt[2] >= 2
            or cnt[3] >= 2
            or cnt[4] >= 2
            or cnt[5] >= 2
            or cnt[6] >= 2
        ):
            for nb in nbs:
                nv = grid[nb]
                if 1 <= nv <= 6 and cnt[nv] >= 2:
                    bridged[nb] = True

        # Accessibility multiplier: double-accessible (or island board) vs single-only isolated cell
        access_scale = 1.0 if (e_deg > 0 or not is_open) else 0.45

        trig_mask = 0
        for v in range(1, 7):
            v_bit = 1 << v
            if cnt[v] >= 2 or (pair_mask & v_bit):
                trig_mask |= v_bit
                total_triggers += 1

                if v == 6:
                    if star_nbs >= 2 or paired_star_nb:
                        star_trigger_bonus += 145.0 * access_scale
                    elif star_nbs == 1:
                        star_trigger_bonus += 54.0 * access_scale
                else:
                    nxt = v + 1
                    nxt_bit = 1 << nxt
                    if nb_mask & nxt_bit:
                        if cnt[nxt] >= 2 or (pair_mask & nxt_bit):
                            # Guaranteed 2-step chain: v -> v+1 -> v+2
                            chain_trigger_bonus += _CHAIN2_BONUS[v] * access_scale
                            # Check 3rd-step cascade!
                            if nxt == 6:
                                if star_nbs >= 2 or paired_star_nb:
                                    star_trigger_bonus += 95.0 * access_scale
                                elif star_nbs == 1:
                                    star_trigger_bonus += 36.0 * access_scale
                            else:
                                nxt2 = nxt + 1
                                nxt2_bit = 1 << nxt2
                                if cnt[nxt2] >= 2 or (pair_mask & nxt2_bit):
                                    chain_trigger_bonus += 22.0 * access_scale
                                elif nb_mask & nxt2_bit:
                                    chain_trigger_bonus += 10.0 * access_scale
                        else:
                            # 1-step merge creating a new (v+1) pair
                            chain_trigger_bonus += _CHAIN1_BONUS[v] * access_scale

        e_trig[idx] = trig_mask
        if trig_mask:
            single_cov_mask |= trig_mask
            if e_deg > 0:
                double_cov_mask |= trig_mask
        elif e_deg == 0:
            # Isolated non-trigger empty cell (cannot accept any double, cannot complete any merge)
            deg_occ = len(nbs)
            distinct_occ = _POPCOUNT[nb_mask]
            if is_open:
                if distinct_occ == deg_occ and deg_occ == 4:
                    # Pure dead 1-cell pocket surrounded by 4 distinct incompatible values
                    dead_pocket_penalty += 17.0 + 15.0 * pressure
                elif distinct_occ == deg_occ and deg_occ == 3:
                    # Edge dead 1-cell pocket surrounded by 3 distinct incompatible values
                    dead_pocket_penalty += 11.0 + 10.0 * pressure
                else:
                    # General isolated non-trigger pocket
                    dead_pocket_penalty += 7.0 + 7.0 * pressure
            else:
                # Island board: still penalize pure clutter pockets with 3-4 distinct incompatible values
                if distinct_occ >= 3 and distinct_occ == deg_occ:
                    dead_pocket_penalty += 6.0 + 6.0 * pressure

    # Pass 2b: Double-piece ergonomics across adjacent empty pairs (e1, e2)
    ergonomic_bonus = 0.0
    if is_open:
        for idx in range(25):
            t1 = e_trig[idx]
            if t1 == 0 or e_empty_deg[idx] == 0:
                continue

            comp_trig = 0
            comp_match = 0
            max_comp_deg = 0
            for nb in NEIGHBORS4[idx]:
                if grid[nb] != 0:
                    continue
                comp_trig |= e_trig[nb]
                comp_match |= e_nb_num[nb]
                d_nb = e_empty_deg[nb]
                if d_nb > max_comp_deg:
                    max_comp_deg = d_nb

            # Companion double-merge values: if t1 has >=2 triggers, any companion trigger can pair;
            # if t1 has 1 trigger, companion trigger must differ from t1 (since doubles have a != b).
            t1_cnt = _POPCOUNT[t1]
            dual_k = _POPCOUNT[comp_trig] if t1_cnt >= 2 else _POPCOUNT[comp_trig & ~t1]
            match_k = _POPCOUNT[comp_match & ~t1] if t1_cnt == 1 else _POPCOUNT[comp_match]

            ergonomic_bonus += dual_k * 5.0 + (match_k if match_k <= 3 else 3) * 2.2
            if max_comp_deg >= 2:
                ergonomic_bonus += 3.0
            else:
                # Only adjacent to a dead-end empty cell with no extra breathing room
                ergonomic_bonus -= 2.5

        # Clean non-trigger double-pairing slots (both cells touch compatible distinct numbers)
        clean_double_slots = 0
        for a, b in ALL_ADJ_EDGES:
            if grid[a] == 0 and grid[b] == 0:
                if e_trig[a] == 0 and e_trig[b] == 0:
                    na = e_nb_num[a]
                    nb_m = e_nb_num[b]
                    if na and nb_m and _POPCOUNT[na | nb_m] >= 2:
                        clean_double_slots += 1
        if clean_double_slots > 0:
            ergonomic_bonus += (clean_double_slots if clean_double_slots <= 6 else 6) * 2.0

    # 3. Exact next-turn merge-completion probability from single vs. double coverage
    k_single = _POPCOUNT[single_cov_mask]
    k_double = _POPCOUNT[double_cov_mask]
    if is_open:
        p_merge = (k_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
    else:
        p_merge = _ISLAND_MERGE_PROB[k_single]
    val += p_merge * (112.0 + 140.0 * pressure)

    # Diminishing-return redundancy + accessibility-weighted high-tier trigger value
    extra_triggers = total_triggers - k_single
    if extra_triggers > 0:
        val += (extra_triggers if extra_triggers <= 6 else 6) * 4.0

    active_high_mask = double_cov_mask if is_open else single_cov_mask
    if active_high_mask & (1 << 4):
        val += 6.0
    elif single_cov_mask & (1 << 4):
        val += 2.5
    if active_high_mask & (1 << 5):
        val += 12.0
    elif single_cov_mask & (1 << 5):
        val += 5.0
    if active_high_mask & (1 << 6):
        val += 18.0
    elif single_cov_mask & (1 << 6):
        val += 7.5

    val += chain_trigger_bonus + star_trigger_bonus + ergonomic_bonus - dead_pocket_penalty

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

    # 5. Star convergence vs. stranded-Star entropy debt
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

        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    if empty_nb[s1] + empty_nb[s2] > 0:
                        val += 88.0
                    else:
                        val -= 38.0
                elif d == 2:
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
                        val -= 22.0 + 14.0 * pressure
                else:
                    val -= (24.0 + 18.0 * pressure) * (d - 1)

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
    val += ladder_links + cascade_pair_bonus + tile_value + center_pull + entropy_adj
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
    """Probability-exact open-vs-island & Star-blast/cascade aware reroll policy."""
    # 1. Lethal guard: always reroll if best placement fills the board
    if best_after_empty == 0:
        return True

    # 2. Never waste chips on wide-open boards
    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    # 3. Safe-merge discipline: never waste a reroll when current piece produces a safe merge
    if best_delta > 0:
        if best_after_empty >= 3:
            return False
        # At best_after_empty == 2 with a merge, only reroll if a net-0 double on an open
        # board actively destroys a live 27.8%+ Star-blast rescue window.
        if not (has_adj and piece.kind == "double" and empty_now == 2):
            return False
        _, _, kb_single, kb_double, _, _, _, _ = _board_reroll_profile(state.grid)
        p_blast = (kb_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[kb_double]
        return p_blast >= 0.25 and (cur_val - best_val) > 120.0

    # From here on, best_delta == 0 and empty_now <= 11
    (
        k_single,
        k_double,
        kb_single,
        kb_double,
        kc_single,
        kc_double,
        max_blast_clear_double,
        max_blast_clear_single,
    ) = _board_reroll_profile(state.grid)

    # 4. Zero-coverage discipline: rerolling cannot hit a merge.
    # Only spend a chip on a double at empty_now == 3 (best_after_empty == 1) to dodge
    # a 2-cell placement via the 33.3% single-piece draw.
    if k_single == 0:
        return piece.kind == "double" and best_after_empty <= 1

    # Exact next-draw hit probabilities under current board topology
    if has_adj:
        p_hit = (k_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
        p_blast = (kb_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[kb_double]
        p_cascade = (kc_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[kc_double]
        blast_clear = max_blast_clear_double
        adj_empty = count_adjacent_empty_pairs(state.grid)
    else:
        p_hit = _ISLAND_MERGE_PROB[k_single]
        p_blast = _ISLAND_MERGE_PROB[kb_single]
        p_cascade = _ISLAND_MERGE_PROB[kc_single]
        blast_clear = max_blast_clear_single
        adj_empty = 0

    is_double = piece.kind == "double"
    val_drop = cur_val - best_val
    # Placing this non-merging piece risks collapsing has_adj (27.8%/51.1% -> 16.7%/33.3%)
    losing_adj_risk = has_adj and ((is_double and adj_empty <= 2) or (not is_double and adj_empty == 1))

    # 5. High-leverage Star-blast rescue windows (6->★, 5->6->★, 4->5->6->★; clears 5-9 cells)
    if p_blast >= 0.45:
        # Dual-trigger Star-blast window (e.g., 6->★ + 5->6->★ on open board = 51.1%)
        if empty_now <= 10 and (rerolls_left >= 2 or empty_now <= 7):
            if not (empty_now >= 9 and not is_double and val_drop < 50.0):
                return True
    elif p_blast >= 0.25:
        # Accessible Star-blast window: open board 27.8% or Island dual-blast 33.3%
        if rerolls_left >= 2:
            if empty_now <= 8:
                return True
            if empty_now <= 10 and (is_double or val_drop > 95.0 or blast_clear >= 5):
                return True
        else:
            # Final chip: take the 27.8%+ blast shot when tight or before losing has_adj
            if empty_now <= 6 or (empty_now <= 7 and losing_adj_risk):
                return True
    elif (not has_adj) and p_blast >= 0.16:
        # Island single-target Star-blast (16.7%): conserve unless near-lethal or plugging blast
        if best_after_empty <= 1:
            return True
        if best_after_empty <= 2 and (rerolls_left >= 2 or val_drop > 120.0):
            return True
        if best_after_empty <= 3 and rerolls_left >= 2 and val_drop > 150.0:
            return True

    # 6. Death's-door survival (best_after_empty <= 1, with live coverage k_single >= 1)
    if best_after_empty <= 1:
        return True

    # 7. Tight survival (best_after_empty == 2): distinguish open-board 27.8%/51.1% vs Island 16.7%/33.3%
    if best_after_empty == 2:
        if has_adj:
            if p_hit >= 0.30:
                return True
            # Capture the exact 27.8% (k_double == 1) open-board advantage before dropping to 2 cells / Island
            if p_hit >= 0.27 and (
                losing_adj_risk
                or p_cascade >= 0.25
                or (is_double and rerolls_left >= 2)
                or val_drop > 150.0
            ):
                return True
        else:
            # Island (empty_now == 3 -> 2): require 33.3%+ (k_single >= 2) unless plugging a key trigger
            if p_hit >= 0.33:
                return True
            if rerolls_left >= 2 and (p_cascade >= 0.16 or val_drop > 120.0):
                return True

    # 8. Mid-late high-EV conversion (best_after_empty >= 3, empty_now <= 8)
    if has_adj:
        if rerolls_left >= 2:
            if empty_now <= 6 and p_hit >= 0.50:
                return True
            if (
                empty_now <= 6
                and losing_adj_risk
                and p_hit >= 0.27
                and (p_cascade >= 0.25 or val_drop > 130.0)
            ):
                return True
            if is_double and empty_now <= 8 and p_hit >= 0.65 and val_drop > 85.0:
                return True
            if (
                is_double
                and empty_now <= 7
                and p_hit >= 0.50
                and (val_drop > 135.0 or p_cascade >= 0.45)
            ):
                return True
        else:
            # Final chip on open board: require 51.1%+ hit rate under genuine squeeze
            if empty_now <= 4 and p_hit >= 0.50:
                return True
            if empty_now <= 5 and is_double and p_hit >= 0.50 and (losing_adj_risk or p_cascade >= 0.25):
                return True
    else:
        # Island board with empty_now >= 4 (best_after_empty >= 3): singles cost only 1 cell
        # and hit rates are lower, so conserve chips unless 50%+ coverage at empty_now == 4.
        if rerolls_left >= 2 and empty_now <= 4 and p_hit >= 0.50:
            return True

    return False
