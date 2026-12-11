"""Gen 8 Apex Hybrid (star_apex_v1): Synthesizing all 4 Evolutionary Swarm Specialists.

Combines the exact orthogonal breakthroughs validated on 100 seeds:
1. From Swarm 3 (antistrand — >=1: 82%, >=2: 55%, P25: 359, CV: 0.53):
   - Double-Accessible Pad Priority (distinguishing 27.8% double-accessible vs 5.6% single-only pads)
   - Positive-Only 5-and-6 Gravity Funnel aimed at priority Detonation Pads
2. From Swarm 2 (continuity — MeanBlasts: 2.04, 1->2: 67.5%, 2->3: 61.5%, Max: 2762):
   - Multi-step 6->★ / 5->6->★ / 4->5->6->★ / 3->4->5->6->★ exact distinct-trigger p_blast & p_star2
   - Blast-Aftermath Rim Preservation (preserving 5/6 fuel outside the 3x3 blast zone while clearing
     1..4 clutter inside) + Central-Cross Star Factory anchor
3. From Swarm 4 (ev_reroll — Mean: 597.8, P10: 242):
   - True Exact 21-Deal / 6-Deal EV_reroll with scale-calibrated adaptive chip_cost
   - High-yield Star-blast payoff synergy
"""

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
    "id": "star_apex_v1",
    "generation": 8,
    "parents": [
        "star_swarm_antistrand",
        "star_swarm_continuity",
        "star_swarm_ev_reroll",
        "star_swarm_21deal",
    ],
    "role": "Gen8ApexHybrid",
    "hypothesis": (
        "将 4 个群体智能专家验证有效的正交机制无重叠融合："
        "(1) 双块可达靶位优先 + 5/6 正向重力漏斗（保底线与首爆率）；"
        "(2) 多步连消精确引爆概率 p_blast + 炸前外圈留燃料/内圈塞杂块（保连爆与上限）；"
        "(3) 21 种随机发牌精确期望值重抽 EV_reroll + 校准筹码成本。"
    ),
}

_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)
_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))
_DOUBLE_HIT_PROB: tuple[float, ...] = (
    0.0, 5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0, 14.0 / 15.0, 15.0 / 15.0, 1.0,
)
_ISLAND_MERGE_PROB: tuple[float, ...] = (
    0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0,
)
_LOW_TILE_POT: tuple[float, ...] = (0.0, 1.5, 4.0, 7.5, 12.0)
_CHAIN2_BONUS: tuple[float, ...] = (0.0, 26.0, 28.0, 32.0, 38.0, 46.0)
_CHAIN1_BONUS: tuple[float, ...] = (0.0, 11.0, 12.0, 14.0, 16.0, 20.0)
_INNER_3X3 = frozenset(y * 5 + x for y in (1, 2, 3) for x in (1, 2, 3))
_CENTRAL_CROSS = frozenset((7, 11, 12, 13, 17))
_CORNERS = frozenset((0, 4, 20, 24))


def _star_window_info(grid: list[int], has_adj: bool) -> tuple[bool, bool]:
    """Return (has_accessible_star_blast, has_accessible_star_fusion) including 5->6->★."""
    in_pair = [False] * 25
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == v:
                in_pair[idx] = True
                break

    has_blast = False
    has_fusion = False

    for idx in range(25):
        if grid[idx] != 0:
            continue
        c4 = c5 = c6 = 0
        p4 = p5 = p6 = False
        star_nbs = 0
        paired_star_nb = False
        has_empty_nb = False
        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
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
            elif nv == STAR_NUM:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        if has_adj and not has_empty_nb:
            continue

        t6 = c6 >= 2 or p6
        t5 = c5 >= 2 or p5
        t4 = c4 >= 2 or p4
        can_birth_star = t6 or (t5 and t6) or (t4 and t5 and t6)
        if can_birth_star:
            if star_nbs >= 2 or paired_star_nb:
                has_blast = True
            elif star_nbs == 1:
                has_fusion = True

    return has_blast, has_fusion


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
    is_open = adj_empty > 0
    pressure = 0.0 if empty >= 14 else (14.0 - empty) / 13.0
    star_disc = 1.0 - 0.55 * pressure

    # 1. Dynamic survival & space flexibility
    val = empty * (40.0 + 25.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure)
    if empty <= 6:
        d = 7 - empty
        val -= d * d * 29.0

    # 2. Immediate score & high-yield Star 3x3 blast payoff (with post-blast fuel bonus)
    val += score_delta * (10.2 + 3.5 * pressure)
    if star_blasts > 0:
        bystanders = max(0, blast_cleared - star_blasts)
        val += star_blasts * (245.0 + 50.0 * pressure) + bystanders * (36.0 + 10.0 * pressure)
        # Reward surviving 5/6/Star fuel left intact outside the 3x3 blast zone for Blast #2!
        surv_fuel = 0.0
        for idx in range(25):
            gv = grid[idx]
            if gv == 6:
                surv_fuel += 14.0
            elif gv == 5:
                surv_fuel += 7.0
            elif gv == STAR_NUM:
                surv_fuel += 16.0
        val += surv_fuel if surv_fuel <= 55.0 else 55.0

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

    n_stars = len(stars)

    # Identify adjacent Star pairs & d=2 Star bridges
    adj_stars: set[int] = set()
    d2_bridges: set[int] = set()
    if n_stars >= 2:
        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    adj_stars.add(s1)
                    adj_stars.add(s2)
                elif d == 2:
                    for nb in NEIGHBORS4[s1]:
                        if nb in NEIGHBORS4[s2]:
                            d2_bridges.add(nb)

    landing_pads: dict[int, int] = {}
    for s in stars:
        for nb in NEIGHBORS4[s]:
            if grid[nb] == 0:
                prio = 2 if (s in adj_stars or nb in d2_bridges) else 1
                if prio > landing_pads.get(nb, 0):
                    landing_pads[nb] = prio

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
                ladder_links += 6.0
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 24.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                hi = v if v > nv else nv
                ladder_links += 3.0 + hi * 0.7
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 10.0 + hi * 1.8

    # Pass 2: Empty-cell exact single/double merge coverage, multi-step chains & Star Landing Pads
    single_cov_mask = 0
    double_cov_mask = 0
    det_single_mask = 0
    det_double_mask = 0
    star2_single_mask = 0
    star2_double_mask = 0
    armed_det_pads: list[int] = []

    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0
    dead_pocket_penalty = 0.0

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
        e_nb_num[idx] = nb_mask & 0x7E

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

        # Double-accessible vs single-only scaling (Swarm 3: 0.35 on Star triggers/feeders)
        access_scale = 1.0 if (e_deg > 0 or not is_open) else 0.45
        star_access = 1.0 if (e_deg > 0 or not is_open) else 0.35

        can_trig = [False] * 7
        for v in range(1, 7):
            if cnt[v] >= 2 or (pair_mask & (1 << v)):
                can_trig[v] = True

        # Ring-2 Feeder Bonus into empty Landing Pads
        pad_prio = landing_pads.get(idx, 0)
        if pad_prio > 0:
            if cnt[6] == 1 and not (pair_mask & (1 << 6)):
                star_trigger_bonus += (44.0 if pad_prio == 2 else 24.0) * star_access
            elif cnt[5] >= 1 and cnt[6] == 0:
                star_trigger_bonus += (14.0 if pad_prio == 2 else 7.0) * star_access

        is_det_pad = star_nbs >= 2 or paired_star_nb
        is_star2_pad = (not is_det_pad) and (star_nbs == 1)

        trig_mask = 0
        for v in range(1, 7):
            if not can_trig[v]:
                continue
            v_bit = 1 << v
            trig_mask |= v_bit
            total_triggers += 1

            if v == 6:
                if is_det_pad:
                    det_single_mask |= v_bit
                    if e_deg > 0:
                        det_double_mask |= v_bit
                    armed_det_pads.append(idx)
                    inner_boost = 18.0 if idx in _INNER_3X3 else 0.0
                    star_trigger_bonus += (120.0 + inner_boost) * star_access
                elif is_star2_pad:
                    star2_single_mask |= v_bit
                    if e_deg > 0:
                        star2_double_mask |= v_bit
                    star_trigger_bonus += 62.0 * star_access
                elif n_stars >= 1:
                    star_trigger_bonus -= 40.0 * star_disc * access_scale
                else:
                    if idx in _CENTRAL_CROSS:
                        star_trigger_bonus += 26.0 * access_scale
                    elif idx in _INNER_3X3:
                        star_trigger_bonus += 20.0 * access_scale
                    elif idx in _CORNERS:
                        star_trigger_bonus -= 16.0 * access_scale
            else:
                nxt = v + 1
                nxt_bit = 1 << nxt
                if nb_mask & nxt_bit:
                    if can_trig[nxt]:
                        chain_trigger_bonus += _CHAIN2_BONUS[v] * access_scale
                        if nxt == 6:
                            if is_det_pad:
                                det_single_mask |= v_bit
                                if e_deg > 0:
                                    det_double_mask |= v_bit
                                armed_det_pads.append(idx)
                                star_trigger_bonus += 72.0 * star_access
                            elif is_star2_pad:
                                star2_single_mask |= v_bit
                                if e_deg > 0:
                                    star2_double_mask |= v_bit
                                star_trigger_bonus += 42.0 * star_access
                            elif n_stars >= 1:
                                star_trigger_bonus -= 20.0 * star_disc * access_scale
                            elif idx in _CENTRAL_CROSS:
                                star_trigger_bonus += 10.0 * access_scale
                        else:
                            nxt2 = nxt + 1
                            nxt2_bit = 1 << nxt2
                            if can_trig[nxt2]:
                                chain_trigger_bonus += 22.0 * access_scale
                                # 4 -> 5 -> 6 -> ★ 3-step Star-Feeder Chain!
                                if nxt2 == 6:
                                    if is_det_pad:
                                        det_single_mask |= v_bit
                                        if e_deg > 0:
                                            det_double_mask |= v_bit
                                        armed_det_pads.append(idx)
                                        star_trigger_bonus += 48.0 * star_access
                                    elif is_star2_pad:
                                        star2_single_mask |= v_bit
                                        if e_deg > 0:
                                            star2_double_mask |= v_bit
                                        star_trigger_bonus += 26.0 * star_access
                                elif nxt2 == 5 and can_trig[6] and is_det_pad:
                                    det_single_mask |= v_bit
                                    if e_deg > 0:
                                        det_double_mask |= v_bit
                                    star_trigger_bonus += 30.0 * star_access
                            elif nb_mask & nxt2_bit:
                                chain_trigger_bonus += 10.0 * access_scale
                    else:
                        chain_trigger_bonus += _CHAIN1_BONUS[v] * access_scale

        e_trig[idx] = trig_mask
        if trig_mask:
            single_cov_mask |= trig_mask
            if e_deg > 0:
                double_cov_mask |= trig_mask
        elif e_deg == 0:
            deg_occ = len(nbs)
            distinct_occ = _POPCOUNT[nb_mask]
            if is_open:
                if distinct_occ == deg_occ and deg_occ == 4:
                    dead_pocket_penalty += 17.0 + 15.0 * pressure
                elif distinct_occ == deg_occ and deg_occ == 3:
                    dead_pocket_penalty += 11.0 + 10.0 * pressure
                else:
                    dead_pocket_penalty += 7.0 + 7.0 * pressure
            else:
                if distinct_occ >= 3 and distinct_occ == deg_occ:
                    dead_pocket_penalty += 6.0 + 6.0 * pressure

    # Exact next-turn Star-blast & Star#2 probabilities across DISTINCT trigger numbers (Swarm 2)
    if det_single_mask:
        k_ds = _POPCOUNT[det_single_mask]
        k_dd = _POPCOUNT[det_double_mask]
        if is_open:
            p_blast = (k_ds / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_dd]
        else:
            p_blast = _ISLAND_MERGE_PROB[k_ds]
        star_trigger_bonus += p_blast * (240.0 + 65.0 * pressure)

    if star2_single_mask:
        k_s2s = _POPCOUNT[star2_single_mask]
        k_s2d = _POPCOUNT[star2_double_mask]
        if is_open:
            p_star2 = (k_s2s / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_s2d]
        else:
            p_star2 = _ISLAND_MERGE_PROB[k_s2s]
        star_trigger_bonus += p_star2 * 55.0

    # Pre-Blast Rim Preservation & 3x3 Fodder Packing (Swarm 2)
    if armed_det_pads:
        best_pad = min(armed_det_pads, key=lambda p: DIST_CENTER[p])
        blast_zone = set(AREA3X3[best_pad])
        rim_fuel_bonus = 0.0
        fodder_bonus = 0.0
        for idx in range(25):
            v = grid[idx]
            if v == 0:
                continue
            if idx not in blast_zone:
                if v == 6:
                    rim_fuel_bonus += 13.0
                elif v == 5:
                    rim_fuel_bonus += 7.0
            else:
                if 1 <= v <= 4:
                    fodder_bonus += 3.0
        star_trigger_bonus += (rim_fuel_bonus if rim_fuel_bonus <= 42.0 else 42.0) + (
            fodder_bonus if fodder_bonus <= 18.0 else 18.0
        )

    # Pass 2b: Double-piece ergonomics across adjacent empty pairs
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

            t1_cnt = _POPCOUNT[t1]
            dual_k = _POPCOUNT[comp_trig] if t1_cnt >= 2 else _POPCOUNT[comp_trig & ~t1]
            match_k = _POPCOUNT[comp_match & ~t1] if t1_cnt == 1 else _POPCOUNT[comp_match]

            ergonomic_bonus += dual_k * 5.0 + (match_k if match_k <= 3 else 3) * 2.2
            if max_comp_deg >= 2:
                ergonomic_bonus += 3.0
            else:
                ergonomic_bonus -= 2.5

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

    # 3. Exact next-turn merge-completion probability
    k_single = _POPCOUNT[single_cov_mask]
    k_double = _POPCOUNT[double_cov_mask]
    if is_open:
        p_merge = (k_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
    else:
        p_merge = _ISLAND_MERGE_PROB[k_single]
    val += p_merge * (115.0 + 145.0 * pressure)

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
    if n_stars == 0:
        if active_high_mask & (1 << 6):
            val += 18.0
        elif single_cov_mask & (1 << 6):
            val += 7.5
    else:
        if pressure > 0.5 and (active_high_mask & (1 << 6)):
            val += 10.0 * pressure

    val += chain_trigger_bonus + star_trigger_bonus + ergonomic_bonus - dead_pocket_penalty

    # 4. Conditional tile potential + Positive-Only 5-and-6 Gravity Funnel (Swarm 3)
    tile_value = 0.0
    center_pull = 0.0
    det_pad_list = [p for p, pr in landing_pads.items() if pr == 2]
    pad_list = det_pad_list if det_pad_list else list(landing_pads.keys())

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
            if pad_list:
                ix, iy = idx % 5, idx // 5
                best_d = min(abs(ix - (p % 5)) + abs(iy - (p // 5)) for p in pad_list)
                if best_d == 1:
                    tile_value += 6.0
                elif best_d == 2:
                    tile_value += 2.0
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 21.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)
            if pad_list:
                ix, iy = idx % 5, idx // 5
                best_d = min(abs(ix - (p % 5)) + abs(iy - (p // 5)) for p in pad_list)
                if best_d == 1:
                    tile_value += 15.0
                elif best_d >= 3:
                    tile_value -= (best_d - 2) * 9.0 * star_disc

    # 5. Star-Project Convergence & Double-Accessible Pad Protection (Swarm 3)
    pad_pen_scale = 0.5 + 0.5 * star_disc
    if n_stars == 1:
        s0 = stars[0]
        val += 28.0 + (4 - DIST_CENTER[s0]) * 6.0
        if s0 in _CENTRAL_CROSS:
            val += 6.0
        elif s0 in _CORNERS:
            val -= 18.0
        dbl_pads = sum(1 for nb in NEIGHBORS4[s0] if grid[nb] == 0 and e_empty_deg[nb] >= 1)
        if empty_nb[s0] == 0:
            val -= 52.0
        elif is_open and dbl_pads == 0:
            val -= 14.0 * pad_pen_scale
        elif dbl_pads >= 2:
            val += 20.0
        elif dbl_pads == 1:
            val += 8.0
    elif n_stars >= 2:
        if n_stars >= 3:
            val -= (n_stars - 2) * (125.0 * star_disc + 25.0)

        dbl_det = sum(1 for p, pr in landing_pads.items() if pr == 2 and e_empty_deg[p] >= 1)
        sgl_det = sum(1 for p, pr in landing_pads.items() if pr == 2 and e_empty_deg[p] == 0)
        if dbl_det > 0:
            val += (dbl_det if dbl_det <= 3 else 3) * 18.0 + (sgl_det if sgl_det <= 2 else 2) * 6.0
        elif sgl_det > 0:
            val += (sgl_det if sgl_det <= 2 else 2) * 6.0 - (
                10.0 * pad_pen_scale if is_open else 0.0
            )

        for s in stars:
            val += 15.0 + (4 - DIST_CENTER[s]) * 4.0
            if s in _CORNERS:
                val -= 14.0
            if empty_nb[s] == 0:
                val -= 28.0

        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    if empty_nb[s1] + empty_nb[s2] > 0:
                        val += 118.0
                    else:
                        val -= 58.0
                elif d == 2:
                    bridges = [nb for nb in NEIGHBORS4[s1] if nb in NEIGHBORS4[s2]]
                    open_empty = sum(1 for b in bridges if grid[b] == 0)
                    has_six = sum(1 for b in bridges if grid[b] == 6)
                    if open_empty > 0:
                        val += 24.0 if n_stars == 2 else 8.0
                    elif has_six > 0:
                        val -= 6.0
                    else:
                        val -= 42.0 + 18.0 * pressure
                else:
                    val -= (46.0 * star_disc + 18.0) * (d - 1)

        for b in d2_bridges:
            bv = grid[b]
            if 1 <= bv <= 5:
                val -= 24.0

    # 6. Local 3x3 neighborhood entropy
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


def _exact_reroll_ev(
    state: FastState,
    has_adj: bool,
    turn: int,
    rerolls_after: int,
) -> float:
    """Compute exact 1-ply expected afterstate value over all 21 open or 6 island deals."""
    grid = state.grid
    empty_indices = [i for i in range(25) if grid[i] == 0]
    if has_adj:
        adj_edges = [(a, b) for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0]
        outcomes = OPEN_CHANCE_OUTCOMES
    else:
        adj_edges = []
        outcomes = ISLAND_CHANCE_OUTCOMES

    ev = 0.0
    for kind, n1, n2, prob in outcomes:
        best_v = -1e18
        if kind == "single":
            for idx in empty_indices:
                ns, delta, blasts, cleared = apply_placement(state, idx, n1)
                v = score_afterstate(ns, delta, blasts, cleared, turn, rerolls_after)
                if v > best_v:
                    best_v = v
        else:
            for a, b in adj_edges:
                ns1, d1, b1, c1 = apply_placement(state, a, n1, b, n2)
                v1 = score_afterstate(ns1, d1, b1, c1, turn, rerolls_after)
                if v1 > best_v:
                    best_v = v1
                ns2, d2, b2, c2 = apply_placement(state, b, n1, a, n2)
                v2 = score_afterstate(ns2, d2, b2, c2, turn, rerolls_after)
                if v2 > best_v:
                    best_v = v2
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
    """Exact 21-deal / 6-deal EV reroll decision with scale-calibrated adaptive chip cost."""
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now > 11:
        return False

    if best_delta >= 21:
        return False

    has_star_blast, has_star_fusion = _star_window_info(state.grid, has_adj)

    if best_delta > 0 and best_after_empty >= 6 and not has_star_blast:
        return False

    ev_reroll = _exact_reroll_ev(state, has_adj, turn, rerolls_left - 1)
    reroll_gain = ev_reroll - best_val

    if rerolls_left >= 3:
        base_cost = 130.0
    elif rerolls_left == 2:
        base_cost = 165.0
    else:
        base_cost = 240.0

    space_cost = max(0, empty_now - 5) * 25.0
    island_cost = 0.0 if has_adj else 15.0
    window_discount = 45.0 if has_star_blast else (15.0 if has_star_fusion else 0.0)

    chip_cost = base_cost + space_cost + island_cost - window_discount
    return reroll_gain > chip_cost
