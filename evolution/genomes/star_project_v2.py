"""Star-Project Strategy v2: Surgical Star-Convergence & Landing-Pad Upgrade over gen2_double_coverage.

Diagnostic finding on gen2_double_coverage (100 seeds):
- 41/100 games died with 0 Star explosions.
- Of those 41 zero-blast deaths, 36/41 (87.8%) ALREADY had >=3 Stars on the board (20 of them even
  had an adjacent 2-Star pair!), meaning it died from birthing disconnected "Wild Stars" rather than
  failing to produce 6s.

Surgical upgrades over gen2_double_coverage (keeping 100% of its proven double-coverage, Pass 2b
ergonomics, dead-pocket penalties, and p_hit-gated reroll backbone):
1. max(tag) Empty-Landing-Pad + Ring-2 Feeder Law:
   - Keep Star-adjacent cells EMPTY as Landing Pads (do NOT reward parking a 6 directly on a Star's
     neighbor if it poisons the pad!).
   - Reward Ring-2 feeder 6s (and 5-pairs) aimed straight into empty Landing Pads / Detonation Pads.
2. Strong Wild-Star Prohibition:
   - Penalize 3+ disconnected Stars and d>=3 Wild Stars strongly enough to outweigh naive 6-merge
     score_delta when safe alternatives exist.
   - Do NOT reward non-pad 6-triggers when a Star already exists (steering 6-merges onto Landing Pads).
3. Sacred d=2 Bridge & Detonation-Pad Protection:
   - Distinguish truly empty d=2 bridges (instant detonation pads) from blocked bridges.
   - Recognize 5->6->★ 2-step double-accessible blast triggers in should_reroll.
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
    "id": "star_project_v2",
    "generation": 5,
    "parents": ["gen2_double_coverage", "star_project_v1"],
    "role": "StarProjectV2",
    "hypothesis": (
        "在保留 gen2_double_coverage 精确双块覆盖、双块人体工学与理性重抽底座的前提下，"
        "针对“88%零星爆死局其实场上已有≥3颗散落野星”的根因，精准注入："
        "(1) max(tag) 空靶位 + Ring-2 喂子6几何；(2) 强力野星禁令与非靶位6合星抑制；"
        "(3) d=2 桥梁保护与 5->6->★ 双步星爆重抽识别。"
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
_CORNERS = frozenset((0, 4, 20, 24))


def _board_coverage_info(grid: list[int]) -> tuple[int, int, bool, bool]:
    """Compute (k_single, k_double, has_double_star_blast, has_single_star_blast) in O(25)."""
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
    has_double_star_blast = False
    has_single_star_blast = False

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

        trig = 0
        if c1 >= 2 or p1:
            trig |= 1 << 1
        if c2 >= 2 or p2:
            trig |= 1 << 2
        if c3 >= 2 or p3:
            trig |= 1 << 3
        if c4 >= 2 or p4:
            trig |= 1 << 4
        if c5 >= 2 or p5:
            trig |= 1 << 5
            # 2-step 5 -> 6 -> ★ detonation window!
            if (c6 >= 2 or p6) and (star_nbs >= 2 or paired_star_nb):
                has_single_star_blast = True
                if has_empty_nb:
                    has_double_star_blast = True
        if c6 >= 2 or p6:
            trig |= 1 << 6
            if star_nbs >= 2 or paired_star_nb:
                has_single_star_blast = True
                if has_empty_nb:
                    has_double_star_blast = True

        if trig:
            single_cov_mask |= trig
            if has_empty_nb:
                double_cov_mask |= trig

    return (
        _POPCOUNT[single_cov_mask],
        _POPCOUNT[double_cov_mask],
        has_double_star_blast,
        has_single_star_blast,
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

    # 1. Dynamic survival & space flexibility
    val = empty * (40.0 + 24.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure)
    if empty <= 6:
        d = 7 - empty
        val -= d * d * 28.0

    # 2. Immediate score & amplified Star 3x3 blast payoff
    val += score_delta * (10.0 + 3.5 * pressure)
    if star_blasts > 0:
        bystanders = max(0, blast_cleared - star_blasts)
        val += star_blasts * (210.0 + 50.0 * pressure) + bystanders * (28.0 + 8.0 * pressure)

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
    star_set = set(stars)

    # Pre-identify Landing Pads & Detonation Pads for Star-Project awareness in Pass 2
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
                # Mild ladder link (not over-rewarded since a 6 directly on a Star blocks a Landing Pad)
                ladder_links += 4.0
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 22.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                hi = v if v > nv else nv
                ladder_links += 3.0 + hi * 0.7
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 10.0 + hi * 1.8

    # Pass 2: Empty-cell exact single/double merge coverage, multi-step chains & Star Landing Pads
    single_cov_mask = 0
    double_cov_mask = 0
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

        # Ring-2 Feeder Bonus: empty Landing Pad already being fed by a single 6 or 5!
        pad_prio = landing_pads.get(idx, 0)
        if pad_prio > 0:
            if cnt[6] == 1 and not (pair_mask & (1 << 6)):
                star_trigger_bonus += (42.0 if pad_prio == 2 else 22.0) * access_scale
            elif cnt[5] >= 1 and cnt[6] == 0:
                star_trigger_bonus += (14.0 if pad_prio == 2 else 7.0) * access_scale

        trig_mask = 0
        for v in range(1, 7):
            v_bit = 1 << v
            if cnt[v] >= 2 or (pair_mask & v_bit):
                trig_mask |= v_bit
                total_triggers += 1

                if v == 6:
                    if star_nbs >= 2 or paired_star_nb:
                        # Instant 3-Star Explosion Pad!
                        star_trigger_bonus += 185.0 * access_scale
                    elif star_nbs == 1:
                        # Star #2 Landing Pad directly touching Star #1!
                        star_trigger_bonus += 82.0 * access_scale
                    elif n_stars >= 1:
                        # WILD STAR WARNING: 6-merge here births a disconnected Star!
                        star_trigger_bonus -= (38.0 + 18.0 * pressure) * access_scale
                    else:
                        # Phase 0: prefer birthing Star #1 in the inner 3x3!
                        if idx in _INNER_3X3:
                            star_trigger_bonus += 24.0 * access_scale
                        elif idx in _CORNERS:
                            star_trigger_bonus -= 16.0 * access_scale
                else:
                    nxt = v + 1
                    nxt_bit = 1 << nxt
                    if nb_mask & nxt_bit:
                        if cnt[nxt] >= 2 or (pair_mask & nxt_bit):
                            chain_trigger_bonus += _CHAIN2_BONUS[v] * access_scale
                            if nxt == 6:
                                if star_nbs >= 2 or paired_star_nb:
                                    star_trigger_bonus += 115.0 * access_scale
                                elif star_nbs == 1:
                                    star_trigger_bonus += 52.0 * access_scale
                                elif n_stars >= 1:
                                    star_trigger_bonus -= 20.0 * access_scale
                            else:
                                nxt2 = nxt + 1
                                nxt2_bit = 1 << nxt2
                                if cnt[nxt2] >= 2 or (pair_mask & nxt2_bit):
                                    chain_trigger_bonus += 22.0 * access_scale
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

    # Pass 2b: Double-piece ergonomics across adjacent empty pairs (preserved 100% from gen2_double_coverage)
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
    val += p_merge * (112.0 + 140.0 * pressure)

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
    # Only reward generic 6-coverage when no Star exists yet (otherwise Star Landing Pads handle it!)
    if n_stars == 0:
        if active_high_mask & (1 << 6):
            val += 18.0
        elif single_cov_mask & (1 << 6):
            val += 7.5

    val += chain_trigger_bonus + star_trigger_bonus + ergonomic_bonus - dead_pocket_penalty

    # 4. Conditional tile potential vs. isolated high-tile entropy debt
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
                center_pull += (4 - DIST_CENTER[idx]) * 1.8
            else:
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 20.0 * (1.0 - 0.25 * pressure)
                center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)
            # Guide 6s toward active empty Landing Pads (Ring-2 Feeder alignment!)
            if pad_list:
                ix, iy = idx % 5, idx // 5
                best_d = min(abs(ix - (p % 5)) + abs(iy - (p // 5)) for p in pad_list)
                if best_d == 1:
                    tile_value += 14.0
                elif best_d >= 3:
                    tile_value -= (best_d - 2) * 10.0

    # 5. Star-Project Convergence vs. Wild-Star Prohibition
    if n_stars == 1:
        s0 = stars[0]
        val += 28.0 + (4 - DIST_CENTER[s0]) * 6.0
        if s0 in _CORNERS:
            val -= 18.0
        if empty_nb[s0] == 0:
            val -= 55.0
        elif empty_nb[s0] >= 2:
            val += 14.0
    elif n_stars >= 2:
        # Severe penalty for 3+ unexploded Stars clogging the board!
        if n_stars >= 3:
            val -= (n_stars - 2) * (130.0 + 45.0 * pressure)

        for s in stars:
            val += 14.0 + (4 - DIST_CENTER[s]) * 4.0
            if s in _CORNERS:
                val -= 14.0
            if empty_nb[s] == 0:
                val -= 32.0

        for i in range(n_stars):
            s1 = stars[i]
            x1, y1 = s1 % 5, s1 // 5
            for j in range(i + 1, n_stars):
                s2 = stars[j]
                x2, y2 = s2 % 5, s2 // 5
                d = abs(x1 - x2) + abs(y1 - y2)
                if d == 1:
                    if empty_nb[s1] + empty_nb[s2] > 0:
                        val += 115.0
                    else:
                        val -= 65.0
                elif d == 2:
                    bridges = [nb for nb in NEIGHBORS4[s1] if nb in NEIGHBORS4[s2]]
                    open_empty = sum(1 for b in bridges if grid[b] == 0)
                    has_six = sum(1 for b in bridges if grid[b] == 6)
                    if open_empty > 0:
                        val += 24.0
                    elif has_six > 0:
                        val -= 10.0
                    else:
                        val -= 48.0 + 22.0 * pressure
                else:
                    # Hard Wild-Star penalty!
                    val -= (48.0 + 26.0 * pressure) * (d - 1)

        # Penalize clutter sitting directly on sacred d=2 bridges
        for b in d2_bridges:
            bv = grid[b]
            if 1 <= bv <= 5:
                val -= 28.0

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
    """Exact double-coverage and 1/2-step Star-blast aware reroll policy."""
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    if best_delta > 0 and best_after_empty >= 4:
        return False

    k_single, k_double, has_double_star_blast, has_single_star_blast = _board_coverage_info(
        state.grid
    )

    # High-leverage Star-blast opportunity (including 5->6->★ 2-step blasts!)
    accessible_star_blast = has_double_star_blast if has_adj else has_single_star_blast
    if (
        accessible_star_blast
        and best_delta == 0
        and empty_now <= 11
        and (rerolls_left >= 2 or empty_now <= 7)
    ):
        return True

    if best_delta == 0:
        if k_single == 0:
            return piece.kind == "double" and best_after_empty <= 1

        if has_adj:
            p_hit = (k_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
        else:
            p_hit = _ISLAND_MERGE_PROB[k_single]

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
            if empty_now <= 4 and (p_hit >= 0.50 or has_single_star_blast):
                return True

    return False
