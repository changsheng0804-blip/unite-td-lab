"""Star-Swarm Continuity Strategy: Post-Blast Rim Preservation, Central-Axis Star Factory & Multi-Trigger Chains.

Designed to maximize Multi-Blast Continuity (1->2, 2->3, >=3 blasts) and High-Score Ceiling
while preserving or improving P25/CV stability over star_project_v3:
1. Blast-Aftermath Rim Preservation:
   - Rewards star_blasts > 0 scaled by BOTH bystanders cleared AND surviving 5/6/Star fuel
     outside the 3x3 blast zone so Blast #1 immediately seeds Blast #2.
   - When an armed detonation pad exists, rewards parking spare 5s/6s OUTSIDE its 3x3 blast
     zone and tolerates/rewards 1..4 clutter fodder INSIDE its 3x3 blast zone.
2. Central-Axis Star Factory:
   - Strongly anchors 5s, 6s, Star #1, and Detonation Pads onto the central cross
     (C3, B3, C2, D3, C4) so blasts consistently land inside the inner 3x3 and clear 6-8 cells.
3. Multi-Step Star-Feeder Chains & Exact Multi-Trigger Detonation Probability (p_blast):
   - Recognizes 6->Star, 5->6->Star, 4->5->6->Star, and 3->4->5->6->Star detonation cascades,
     plus 4->5 and 5->6 feeder ladders into empty Landing Pads.
   - Computes exact next-turn blast probability p_blast over distinct trigger values, pushing
     multi-trigger setups (27.8% -> 51.1% -> 70.0% next-turn detonation) and guiding rerolls.
"""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    AREA3X3,
    DIST_CENTER,
    NEIGHBORS4,
    STAR_NUM,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
    count_adjacent_empty_pairs,
)
from engine.models import Piece

GENOME_META = {
    "id": "star_swarm_continuity",
    "generation": 7,
    "parents": ["star_project_v3"],
    "role": "PostBlastContinuityArchitect",
    "hypothesis": (
        "在 star_project_v3 基础上强化多连爆（1->2, 2->3, >=3）与高分上限："
        "(1) 爆后边缘高阶燃料保留（Blast-Aftermath Rim Preservation），在3x3清杂的同时保留外圈5/6直接续接下一次星爆；"
        "(2) 中轴十字造星工厂（C3/B3/C2/D3/C4），强制高阶块与首星居中，提升内圈高清理量星爆比例；"
        "(3) 多级连环引爆链（4->5->6->★、5->6->★）与精确下回合星爆概率 p_blast 奖励，将引爆命中率从 27.8% 推升至 51.1%+。"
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
_CENTRAL_CROSS = frozenset((7, 11, 12, 13, 17))  # C2, B3, C3, D3, C4
_CENTER = 12  # C3
_CORNERS = frozenset((0, 4, 20, 24))


def _board_coverage_info(grid: list[int]) -> tuple[int, int, int, int]:
    """Compute (k_single, k_double, k_det_single, k_det_double) in O(25)."""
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
    det_single_mask = 0
    det_double_mask = 0

    for idx in range(25):
        if grid[idx] != 0:
            continue

        c1 = c2 = c3 = c4 = c5 = c6 = 0
        p1 = p2 = p3 = p4 = p5 = p6 = False
        star_nbs = 0
        paired_star_nb = False
        has_empty_nb = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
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
            else:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        t1 = c1 >= 2 or p1
        t2 = c2 >= 2 or p2
        t3 = c3 >= 2 or p3
        t4 = c4 >= 2 or p4
        t5 = c5 >= 2 or p5
        t6 = c6 >= 2 or p6

        trig = 0
        if t1:
            trig |= 1 << 1
        if t2:
            trig |= 1 << 2
        if t3:
            trig |= 1 << 3
        if t4:
            trig |= 1 << 4
        if t5:
            trig |= 1 << 5
        if t6:
            trig |= 1 << 6

        if trig:
            single_cov_mask |= trig
            if has_empty_nb:
                double_cov_mask |= trig

        if t6 and (star_nbs >= 2 or paired_star_nb):
            dmask = 1 << 6
            if t5:
                dmask |= 1 << 5
                if t4:
                    dmask |= 1 << 4
                    if t3:
                        dmask |= 1 << 3
            det_single_mask |= dmask
            if has_empty_nb:
                det_double_mask |= dmask

    return (
        _POPCOUNT[single_cov_mask],
        _POPCOUNT[double_cov_mask],
        _POPCOUNT[det_single_mask],
        _POPCOUNT[det_double_mask],
    )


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
    # Discipline factor: 1.0 on open boards (strict Star hygiene), tapers to 0.45 in survival crisis
    star_disc = 1.0 - 0.55 * pressure

    # 1. Dynamic survival & space flexibility
    val = empty * (40.0 + 25.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure)
    if empty <= 6:
        d = 7 - empty
        val -= d * d * 29.0

    # 2. Immediate score & high-yield Star 3x3 blast payoff
    val += score_delta * (10.2 + 3.5 * pressure)

    # Pass 1: Local structural properties per occupied cell
    in_pair = [False] * 25
    empty_nb = [0] * 25
    has_feeder = [False] * 25
    has_ladder = [False] * 25
    bridged = [False] * 25
    stars: list[int] = []
    cnt_5 = 0
    cnt_6 = 0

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
        elif v == 6:
            cnt_6 += 1
        elif v == 5:
            cnt_5 += 1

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

    # 2b. Blast-Aftermath Rim Preservation Payoff (when a 3-Star blast actually fired!)
    if star_blasts > 0:
        bystanders = max(0, blast_cleared - star_blasts)
        val += star_blasts * (235.0 + 50.0 * pressure) + bystanders * (38.0 + 10.0 * pressure)
        # Reward surviving 5/6/Star fuel outside the blast zone to jumpstart Blast #2/#3
        surv_6 = cnt_6 if cnt_6 <= 4 else 4
        surv_5 = cnt_5 if cnt_5 <= 4 else 4
        surv_star = n_stars if n_stars <= 2 else 2
        val += surv_6 * 26.0 + surv_5 * 13.0 + surv_star * 30.0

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

    landing_pads: dict[int, int] = {}  # empty cell -> 2 (detonation pad) or 1 (Star#2 pad)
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

        access_scale = 1.0 if (e_deg > 0 or not is_open) else 0.45

        can_trig = [False] * 7
        for v in range(1, 7):
            if cnt[v] >= 2 or (pair_mask & (1 << v)):
                can_trig[v] = True

        is_det_pad = star_nbs >= 2 or paired_star_nb
        is_star2_pad = (not is_det_pad) and (star_nbs == 1)

        # Ring-2 & Multi-Step Feeder Bonus into empty Landing Pads / Detonation Pads
        pad_prio = landing_pads.get(idx, 0)
        if pad_prio > 0:
            if cnt[6] == 1 and not can_trig[6]:
                star_trigger_bonus += (44.0 if pad_prio == 2 else 24.0) * access_scale
                if can_trig[5]:
                    # 5-trigger next to a single 6 on a Star pad -> creates 6-6 pair on pad!
                    star_trigger_bonus += (26.0 if pad_prio == 2 else 14.0) * access_scale
                elif cnt[5] >= 1:
                    star_trigger_bonus += (10.0 if pad_prio == 2 else 5.0) * access_scale
            elif cnt[6] == 0:
                if can_trig[5]:
                    # 5-trigger feeds a fresh 6 directly onto the Star pad
                    star_trigger_bonus += (24.0 if pad_prio == 2 else 12.0) * access_scale
                    if can_trig[4]:
                        star_trigger_bonus += (14.0 if pad_prio == 2 else 7.0) * access_scale
                elif cnt[5] >= 1:
                    star_trigger_bonus += (14.0 if pad_prio == 2 else 7.0) * access_scale
                    if can_trig[4]:
                        star_trigger_bonus += (10.0 if pad_prio == 2 else 5.0) * access_scale

        trig_mask = 0
        for v in range(1, 7):
            if not can_trig[v]:
                continue
            v_bit = 1 << v
            trig_mask |= v_bit
            total_triggers += 1

            if v == 6:
                if is_det_pad:
                    armed_det_pads.append(idx)
                    det_single_mask |= v_bit
                    if e_deg > 0:
                        det_double_mask |= v_bit
                    # Central-Axis boost for high-yield inner 3x3 blast
                    if idx == _CENTER:
                        loc_boost = 34.0
                    elif idx in _CENTRAL_CROSS:
                        loc_boost = 26.0
                    elif idx in _INNER_3X3:
                        loc_boost = 16.0
                    else:
                        loc_boost = -8.0
                    star_trigger_bonus += (120.0 + loc_boost) * access_scale
                elif is_star2_pad:
                    star2_single_mask |= v_bit
                    if e_deg > 0:
                        star2_double_mask |= v_bit
                    loc_boost = 14.0 if idx in _CENTRAL_CROSS else (8.0 if idx in _INNER_3X3 else 0.0)
                    star_trigger_bonus += (76.0 + loc_boost) * access_scale
                elif n_stars >= 1:
                    star_trigger_bonus -= 42.0 * star_disc * access_scale
                else:
                    # Central-Axis Star #1 Factory
                    if idx == _CENTER:
                        star_trigger_bonus += 40.0 * access_scale
                    elif idx in _CENTRAL_CROSS:
                        star_trigger_bonus += 28.0 * access_scale
                    elif idx in _INNER_3X3:
                        star_trigger_bonus += 16.0 * access_scale
                    elif idx in _CORNERS:
                        star_trigger_bonus -= 22.0 * access_scale
            else:
                nxt = v + 1
                nxt_bit = 1 << nxt
                if nb_mask & nxt_bit:
                    if can_trig[nxt]:
                        chain_trigger_bonus += _CHAIN2_BONUS[v] * access_scale
                        if nxt == 6:
                            # 5 -> 6 -> ★ cascade!
                            if is_det_pad:
                                det_single_mask |= v_bit
                                if e_deg > 0:
                                    det_double_mask |= v_bit
                                star_trigger_bonus += 75.0 * access_scale
                            elif is_star2_pad:
                                star2_single_mask |= v_bit
                                if e_deg > 0:
                                    star2_double_mask |= v_bit
                                star_trigger_bonus += 48.0 * access_scale
                            elif n_stars >= 1:
                                star_trigger_bonus -= 22.0 * star_disc * access_scale
                            elif idx in _CENTRAL_CROSS:
                                star_trigger_bonus += 12.0 * access_scale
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
                                        star_trigger_bonus += 55.0 * access_scale
                                    elif is_star2_pad:
                                        star2_single_mask |= v_bit
                                        if e_deg > 0:
                                            star2_double_mask |= v_bit
                                        star_trigger_bonus += 30.0 * access_scale
                                    elif n_stars == 0 and idx in _CENTRAL_CROSS:
                                        star_trigger_bonus += 8.0 * access_scale
                                elif nxt2 == 5 and can_trig[6]:
                                    # 3 -> 4 -> 5 -> 6 -> ★ 4-step cascade!
                                    if is_det_pad:
                                        det_single_mask |= v_bit
                                        if e_deg > 0:
                                            det_double_mask |= v_bit
                                        star_trigger_bonus += 35.0 * access_scale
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

    # Exact next-turn Star-blast & Star#2 probabilities over DISTINCT trigger numbers
    if det_single_mask:
        k_ds = _POPCOUNT[det_single_mask]
        k_dd = _POPCOUNT[det_double_mask]
        if is_open:
            p_blast = (k_ds / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_dd]
        else:
            p_blast = _ISLAND_MERGE_PROB[k_ds]
        # 1 trigger (0.278) -> +72; 2 distinct triggers (0.511) -> +133; 3 triggers (0.700) -> +182
        star_trigger_bonus += p_blast * (260.0 + 70.0 * pressure)

    if star2_single_mask:
        k_s2s = _POPCOUNT[star2_single_mask]
        k_s2d = _POPCOUNT[star2_double_mask]
        if is_open:
            p_star2 = (k_s2s / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_s2d]
        else:
            p_star2 = _ISLAND_MERGE_PROB[k_s2s]
        star_trigger_bonus += p_star2 * 60.0

    # Pre-Blast Rim Preservation & 3x3 Fodder Packing when an armed detonation pad is ready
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
                    rim_fuel_bonus += 14.0
                elif v == 5:
                    rim_fuel_bonus += 7.5
            else:
                if 1 <= v <= 4:
                    fodder_bonus += 3.5
        star_trigger_bonus += (rim_fuel_bonus if rim_fuel_bonus <= 45.0 else 45.0) + (
            fodder_bonus if fodder_bonus <= 21.0 else 21.0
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

    # 4. Conditional tile potential vs. isolated high-tile entropy debt + Central-Axis Factory pull
    tile_value = 0.0
    center_pull = 0.0
    pad_list = list(landing_pads.keys())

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
                center_pull += (4 - DIST_CENTER[idx]) * 2.2
                if n_stars == 0 and idx in _CENTRAL_CROSS:
                    center_pull += 3.5
            else:
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 21.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 3.8
                if n_stars == 0:
                    if idx == _CENTER:
                        center_pull += 8.0
                    elif idx in _CENTRAL_CROSS:
                        center_pull += 5.0
            else:
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)
            if pad_list:
                ix, iy = idx % 5, idx // 5
                best_d = min(abs(ix - (p % 5)) + abs(iy - (p // 5)) for p in pad_list)
                if best_d == 1:
                    tile_value += 15.0
                elif best_d >= 3:
                    tile_value -= (best_d - 2) * 9.0 * star_disc

    # 5. Central-Axis Star-Project Convergence vs. Pressure-Aware Wild-Star Prohibition
    if n_stars == 1:
        s0 = stars[0]
        val += 28.0 + (4 - DIST_CENTER[s0]) * 7.5
        if s0 == _CENTER:
            val += 18.0
        elif s0 in _CENTRAL_CROSS:
            val += 9.0
        elif s0 in _CORNERS:
            val -= 20.0
        if empty_nb[s0] == 0:
            val -= 48.0
        elif empty_nb[s0] >= 2:
            val += 14.0
    elif n_stars >= 2:
        if n_stars >= 3:
            val -= (n_stars - 2) * (125.0 * star_disc + 25.0)

        det_pads = sum(1 for p in landing_pads.values() if p == 2)
        if det_pads > 0:
            val += (det_pads if det_pads <= 3 else 3) * 14.0

        for s in stars:
            val += 15.0 + (4 - DIST_CENTER[s]) * 5.0
            if s in _CENTRAL_CROSS:
                val += 6.0
            elif s in _CORNERS:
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
                        val += 24.0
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



def _star_window_info(grid: list[int], has_adj: bool) -> tuple[bool, bool]:
    """Return (has_star_blast_window, has_star_fusion_window) accessible on current board."""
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

        c5 = c6 = 0
        p5 = p6 = False
        star_nbs = 0
        paired_star_nb = False
        has_empty_nb = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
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
            # In open mode, 2/3 of deals are doubles; isolated cell only reachable by 1/3 singles
            continue

        can_make_star = (c6 >= 2 or p6) or ((c5 >= 2 or p5) and (c6 >= 2 or p6))
        if can_make_star:
            if star_nbs >= 2 or paired_star_nb:
                has_blast = True
            elif star_nbs == 1:
                has_fusion = True

    return has_blast, has_fusion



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
    """Exact 21-deal / 6-deal EV reroll decision with adaptive chip cost."""
    # Always escape guaranteed lethal
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now > 11:
        return False

    # Already achieved a Star blast or huge combo (>= 21 pts): never reroll
    if best_delta >= 21:
        return False

    has_star_blast, has_star_fusion = _star_window_info(state.grid, has_adj)

    # Fast exit: on spacious boards with a decent merge and no Star-blast window, keep the play
    if best_delta > 0 and best_after_empty >= 6 and not has_star_blast:
        return False

    ev_reroll = _exact_reroll_ev(state, has_adj, turn, rerolls_left - 1)
    reroll_gain = ev_reroll - best_val

    # Calibrated adaptive chip cost matching score_afterstate's magnitude:
    # - Chip #1 & #2 require strong EV gain so chips aren't bled on spacious boards
    # - Final chip (rerolls_left=1) carries a strong reserve premium for lethal/crisis rescue
    if rerolls_left >= 3:
        base_cost = 130.0
    elif rerolls_left == 2:
        base_cost = 165.0
    else:
        base_cost = 240.0

    # Higher bar when board still has plenty of space
    space_cost = max(0, empty_now - 5) * 25.0
    island_cost = 0.0 if has_adj else 15.0

    # Discount when a Star-blast or 2-Star-fusion window is open on the board
    window_discount = 0.0
    if has_star_blast:
        window_discount = 45.0
    elif has_star_fusion:
        window_discount = 15.0

    chip_cost = base_cost + space_cost + island_cost - window_discount
    return reroll_gain > chip_cost
