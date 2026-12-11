"""Star-Swarm 21-Deal Exact Probability Strategy.

Upgrades star_project_v3 by replacing its crude p_merge + ergonomic_bonus heuristics
with an EXACT 21-Deal Random-Spawn Outcome Probability Evaluation inside both
score_afterstate and should_reroll:

On an open board (has adjacent empty pair):
  - 6 singles v in 1..6, each with exact prob 1/18 = 5/90
  - 15 unordered doubles (a, b) with 1 <= a < b <= 6, each with exact prob 2/45 = 4/90
On an island board (no adjacent empty pair):
  - 6 singles v in 1..6, each with exact prob 1/6

Using O(25) per-cell bitwise masks (blast, star2, wild_star, clean_trig, nb_num)
plus O(25) neighbor partner aggregation and an O(15) exact double loop, computes:
  - P_blast:          exact prob next deal triggers a 3-Star explosion (6->★, 5->6->★, 4->5->6->★)
  - P_inner_blast:    exact prob next deal triggers an inner-3x3 3-Star explosion
  - P_star2:          exact prob next deal fuses Star#2 onto Star#1 (excl. blast)
  - P_dual_merge:     exact prob a double triggers TWO simultaneous non-wild merges
  - P_clean_merge:    exact prob a deal merges AND its companion half matches a neighbor (zero trash)
  - P_any_merge:      exact prob next deal triggers any non-wild merge
  - P_wild_only:      exact prob next deal can ONLY merge by birthing a Wild Star
  - P_clean_fallback: exact prob a non-merging deal still places cleanly (both halves pair / single pairs)
  - P_brick:          exact prob next deal can NEITHER merge NOR form any adjacent pair (forced trash)
"""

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
    "id": "star_swarm_21deal",
    "generation": 7,
    "parents": ["star_project_v3"],
    "role": "Exact21DealProbabilityArchitect",
    "hypothesis": (
        "用精确的 21 种随机发牌结果概率分布（P_blast, P_inner_blast, P_star2, P_dual_merge, "
        "P_clean_merge, P_any_merge, P_wild_only, P_clean_fallback, P_brick）"
        "替换 star_project_v3 中的粗略 p_merge 与 ergonomic_bonus 启发式，"
        "同时在 should_reroll 中采用精确 21 牌期望触发概率决策。"
    ),
}

_PATCHES_3X3: tuple[tuple[int, ...], ...] = tuple(
    AREA3X3[y * 5 + x] for y in (1, 2, 3) for x in (1, 2, 3)
)
_POPCOUNT: tuple[int, ...] = tuple(bin(i).count("1") for i in range(256))
_LOW_TILE_POT: tuple[float, ...] = (0.0, 1.5, 4.0, 7.5, 12.0)
_CHAIN2_BONUS: tuple[float, ...] = (0.0, 26.0, 28.0, 32.0, 38.0, 46.0)
_CHAIN1_BONUS: tuple[float, ...] = (0.0, 11.0, 12.0, 14.0, 16.0, 20.0)
_INNER_3X3 = frozenset(y * 5 + x for y in (1, 2, 3) for x in (1, 2, 3))
_CORNERS = frozenset((0, 4, 20, 24))

# Lookup from single-bit mask (1 << v) for v in 1..6 to integer value v
_BIT_TO_NUM: tuple[int, ...] = tuple(
    (i.bit_length() - 1) if i else 0 for i in range(128)
)

# All 15 unordered doubles: (a, b, 1<<a, 1<<b)
_DOUBLE_PAIRS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 2, 4),
    (1, 3, 2, 8),
    (1, 4, 2, 16),
    (1, 5, 2, 32),
    (1, 6, 2, 64),
    (2, 3, 4, 8),
    (2, 4, 4, 16),
    (2, 5, 4, 32),
    (2, 6, 4, 64),
    (3, 4, 8, 16),
    (3, 5, 8, 32),
    (3, 6, 8, 64),
    (4, 5, 16, 32),
    (4, 6, 16, 64),
    (5, 6, 32, 64),
)

_INV_90 = 1.0 / 90.0
_INV_6 = 1.0 / 6.0


def _reroll_21deal_probs(
    grid: list[int], is_open: bool
) -> tuple[float, float, float, float, float]:
    """Compute exact (p_blast, p_any_nonwild, p_any_all, p_clean_merge, p_brick) for reroll."""
    in_pair = [False] * 25
    n_stars = 0
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        if v == STAR_NUM:
            n_stars += 1
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == v:
                in_pair[idx] = True
                break

    s_blast = d_blast = 0
    s_clean = d_clean = 0
    s_trig = d_trig = 0
    s_match = d_match = 0

    e_clean_trig = [0] * 25
    e_nb_num = [0] * 25
    e_has_empty = [False] * 25

    for idx in range(25):
        if grid[idx] != 0:
            continue

        c1 = c2 = c3 = c4 = c5 = c6 = 0
        pair_mask = 0
        nb_mask = 0
        star_nbs = 0
        paired_star_nb = False
        has_empty_nb = False

        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                has_empty_nb = True
                continue
            nb_mask |= 1 << nv
            if nv < STAR_NUM:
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
                else:
                    c6 += 1
                if in_pair[nb]:
                    pair_mask |= 1 << nv
            else:
                star_nbs += 1
                if in_pair[nb]:
                    paired_star_nb = True

        nb_num = nb_mask & 0x7E
        e_nb_num[idx] = nb_num
        e_has_empty[idx] = has_empty_nb

        t1 = c1 >= 2 or bool(pair_mask & 2)
        t2 = c2 >= 2 or bool(pair_mask & 4)
        t3 = c3 >= 2 or bool(pair_mask & 8)
        t4 = c4 >= 2 or bool(pair_mask & 16)
        t5 = c5 >= 2 or bool(pair_mask & 32)
        t6 = c6 >= 2 or bool(pair_mask & 64)

        trig = (
            (2 if t1 else 0)
            | (4 if t2 else 0)
            | (8 if t3 else 0)
            | (16 if t4 else 0)
            | (32 if t5 else 0)
            | (64 if t6 else 0)
        )

        blast = 0
        wild = 0
        if t6:
            if star_nbs >= 2 or paired_star_nb:
                blast |= 64
                if t5:
                    blast |= 32
                    if t4:
                        blast |= 16
            elif star_nbs == 0 and n_stars >= 1:
                wild |= 64
                if t5:
                    wild |= 32

        clean = trig & ~wild
        e_clean_trig[idx] = clean

        s_blast |= blast
        s_clean |= clean
        s_trig |= trig
        s_match |= nb_num
        if has_empty_nb:
            d_blast |= blast
            d_clean |= clean
            d_trig |= trig
            d_match |= nb_num

    if not is_open:
        p_blast = _POPCOUNT[s_blast] * _INV_6
        p_any_nonwild = _POPCOUNT[s_clean] * _INV_6
        p_any_all = _POPCOUNT[s_trig] * _INV_6
        p_clean_merge = p_any_nonwild
        p_brick = (6 - _POPCOUNT[s_match]) * _INV_6
        return p_blast, p_any_nonwild, p_any_all, p_clean_merge, p_brick

    clean_partner = [0, 0, 0, 0, 0, 0, 0]
    for idx in range(25):
        if grid[idx] != 0 or not e_has_empty[idx]:
            continue
        ct = e_clean_trig[idx]
        if not ct:
            continue
        nb_nm = 0
        for nb in NEIGHBORS4[idx]:
            if grid[nb] == 0:
                nb_nm |= e_nb_num[nb]
        if nb_nm:
            m = ct
            while m:
                lsb = m & -m
                clean_partner[_BIT_TO_NUM[lsb]] |= nb_nm
                m ^= lsb

    w_blast = _POPCOUNT[s_blast] * 5
    w_any_nonwild = _POPCOUNT[s_clean] * 5
    w_any_all = _POPCOUNT[s_trig] * 5
    w_clean_merge = w_any_nonwild
    w_brick = (6 - _POPCOUNT[s_match]) * 5

    for a, b, ba, bb in _DOUBLE_PAIRS:
        ab = ba | bb
        if d_blast & ab:
            w_blast += 4
        if d_trig & ab:
            w_any_all += 4
        if d_clean & ab:
            w_any_nonwild += 4
            if (clean_partner[a] & bb) or (clean_partner[b] & ba):
                w_clean_merge += 4
        elif (d_trig & ab) == 0 and (d_match & ab) == 0:
            w_brick += 4

    return (
        w_blast * _INV_90,
        w_any_nonwild * _INV_90,
        w_any_all * _INV_90,
        w_clean_merge * _INV_90,
        w_brick * _INV_90,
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
    if star_blasts > 0:
        bystanders = max(0, blast_cleared - star_blasts)
        val += star_blasts * (220.0 + 50.0 * pressure) + bystanders * (34.0 + 10.0 * pressure)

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

    # Pass 2: Empty-cell bitwise masks for exact 21-deal evaluation + multi-step chains
    s_blast = d_blast = 0
    s_inner_blast = d_inner_blast = 0
    s_star2 = d_star2 = 0
    s_clean = d_clean = 0
    s_trig = d_trig = 0
    s_match = d_match = 0

    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0
    dead_pocket_penalty = 0.0

    e_clean_trig = [0] * 25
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
        nb_num = nb_mask & 0x7E
        e_nb_num[idx] = nb_num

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

        # Ring-2 Feeder Bonus: empty Landing Pad already fed by a single 6 or 5!
        pad_prio = landing_pads.get(idx, 0)
        if pad_prio > 0:
            if cnt[6] == 1 and not (pair_mask & 64):
                star_trigger_bonus += (44.0 if pad_prio == 2 else 24.0) * access_scale
            elif cnt[5] >= 1 and cnt[6] == 0:
                star_trigger_bonus += (14.0 if pad_prio == 2 else 7.0) * access_scale

        trig_mask = 0
        blast_mask = 0
        star2_mask = 0
        wild_mask = 0
        can_blast_here = star_nbs >= 2 or paired_star_nb
        is_inner = idx in _INNER_3X3

        for v in range(1, 7):
            v_bit = 1 << v
            if cnt[v] >= 2 or (pair_mask & v_bit):
                trig_mask |= v_bit
                total_triggers += 1

                if v == 6:
                    if can_blast_here:
                        blast_mask |= 64
                        # Per-pad spatial backup bonus (main payoff comes from exact P_blast)
                        star_trigger_bonus += (68.0 + (18.0 if is_inner else 0.0)) * access_scale
                    elif star_nbs == 1:
                        star2_mask |= 64
                        star_trigger_bonus += 30.0 * access_scale
                    elif n_stars >= 1:
                        wild_mask |= 64
                        # Reduced per-cell penalty since wild 6 is also excluded from non-wild P_any_merge
                        star_trigger_bonus -= 20.0 * star_disc * access_scale
                    else:
                        if is_inner:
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
                                if can_blast_here:
                                    blast_mask |= 32
                                    star_trigger_bonus += 36.0 * access_scale
                                elif star_nbs == 1:
                                    star2_mask |= 32
                                    star_trigger_bonus += 16.0 * access_scale
                                elif n_stars >= 1:
                                    wild_mask |= 32
                                    star_trigger_bonus -= 10.0 * star_disc * access_scale
                            else:
                                nxt2 = nxt + 1
                                nxt2_bit = 1 << nxt2
                                if cnt[nxt2] >= 2 or (pair_mask & nxt2_bit):
                                    chain_trigger_bonus += 22.0 * access_scale
                                    if nxt2 == 6 and can_blast_here:
                                        blast_mask |= 16
                                elif nb_mask & nxt2_bit:
                                    chain_trigger_bonus += 10.0 * access_scale
                        else:
                            chain_trigger_bonus += _CHAIN1_BONUS[v] * access_scale

        clean_trig = trig_mask & ~wild_mask
        e_clean_trig[idx] = clean_trig

        s_match |= nb_num
        if e_deg > 0:
            d_match |= nb_num

        if trig_mask:
            s_trig |= trig_mask
            s_clean |= clean_trig
            s_blast |= blast_mask
            s_star2 |= star2_mask
            if is_inner and blast_mask:
                s_inner_blast |= blast_mask
            if e_deg > 0:
                d_trig |= trig_mask
                d_clean |= clean_trig
                d_blast |= blast_mask
                d_star2 |= star2_mask
                if is_inner and blast_mask:
                    d_inner_blast |= blast_mask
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

    # 3. EXACT 21-Deal Random-Spawn Outcome Probability Evaluation
    corridor_bonus = 0.0
    if is_open:
        dual_partner = [0, 0, 0, 0, 0, 0, 0]
        clean_partner = [0, 0, 0, 0, 0, 0, 0]
        pair_partner = [0, 0, 0, 0, 0, 0, 0]

        for idx in range(25):
            if grid[idx] != 0 or e_empty_deg[idx] == 0:
                continue
            ct = e_clean_trig[idx]
            nm = e_nb_num[idx]
            if ct == 0 and nm == 0:
                continue
            nb_ct = 0
            nb_nm = 0
            max_comp_deg = 0
            for nb in NEIGHBORS4[idx]:
                if grid[nb] == 0:
                    nb_ct |= e_clean_trig[nb]
                    nb_nm |= e_nb_num[nb]
                    d_nb = e_empty_deg[nb]
                    if d_nb > max_comp_deg:
                        max_comp_deg = d_nb
            if ct:
                corridor_bonus += 3.0 if max_comp_deg >= 2 else -2.5
                m = ct
                while m:
                    lsb = m & -m
                    v = _BIT_TO_NUM[lsb]
                    dual_partner[v] |= nb_ct
                    clean_partner[v] |= nb_nm
                    m ^= lsb
            if nm and nb_nm:
                m = nm
                while m:
                    lsb = m & -m
                    pair_partner[_BIT_TO_NUM[lsb]] |= nb_nm
                    m ^= lsb

        # Singles: 6 deals, weight 5 each (5/90 = 1/18)
        w_blast = _POPCOUNT[s_blast] * 5
        w_inner_blast = _POPCOUNT[s_inner_blast] * 5
        w_star2 = _POPCOUNT[s_star2 & ~s_blast] * 5
        w_any_merge = _POPCOUNT[s_clean] * 5
        w_clean_merge = w_any_merge
        w_wild_only = _POPCOUNT[s_trig & ~s_clean] * 5
        w_dual_merge = 0
        w_brick = (6 - _POPCOUNT[s_match]) * 5
        w_clean_fallback = _POPCOUNT[s_match & ~s_trig] * 5

        # Doubles: 15 unordered pairs (a < b), weight 4 each (4/90 = 2/45)
        for a, b, ba, bb in _DOUBLE_PAIRS:
            ab = ba | bb
            if d_blast & ab:
                w_blast += 4
                if d_inner_blast & ab:
                    w_inner_blast += 4
            elif d_star2 & ab:
                w_star2 += 4

            if d_clean & ab:
                w_any_merge += 4
                if dual_partner[a] & bb:
                    w_dual_merge += 4
                    w_clean_merge += 4
                elif (clean_partner[a] & bb) or (clean_partner[b] & ba):
                    w_clean_merge += 4
            elif d_trig & ab:
                w_wild_only += 4
            elif (d_match & ab) == 0:
                w_brick += 4
            elif pair_partner[a] & bb:
                w_clean_fallback += 4

        p_blast = w_blast * _INV_90
        p_inner_blast = w_inner_blast * _INV_90
        p_star2 = w_star2 * _INV_90
        p_any_merge = w_any_merge * _INV_90
        p_clean_merge = w_clean_merge * _INV_90
        p_wild_only = w_wild_only * _INV_90
        p_dual_merge = w_dual_merge * _INV_90
        p_brick = w_brick * _INV_90
        p_clean_fallback = w_clean_fallback * _INV_90
    else:
        # Island board: 6 singles, weight 1/6 each
        p_blast = _POPCOUNT[s_blast] * _INV_6
        p_inner_blast = _POPCOUNT[s_inner_blast] * _INV_6
        p_star2 = _POPCOUNT[s_star2 & ~s_blast] * _INV_6
        p_any_merge = _POPCOUNT[s_clean] * _INV_6
        p_clean_merge = p_any_merge
        p_wild_only = _POPCOUNT[s_trig & ~s_clean] * _INV_6
        p_dual_merge = 0.0
        p_brick = (6 - _POPCOUNT[s_match]) * _INV_6
        p_clean_fallback = _POPCOUNT[s_match & ~s_trig] * _INV_6

    # Value exact 21-deal probability distribution (calibrated to avoid trigger-hoarding)
    val += p_blast * (650.0 + 180.0 * pressure) + p_inner_blast * 95.0
    val += p_star2 * (280.0 + 60.0 * pressure)
    val += p_any_merge * (90.0 + 135.0 * pressure)
    val += p_clean_merge * (34.0 + 30.0 * pressure)
    val += p_dual_merge * (48.0 + 38.0 * pressure)
    val += p_clean_fallback * (18.0 + 12.0 * pressure)
    val -= p_brick * (50.0 + 70.0 * pressure)
    if p_wild_only > 0.0 and pressure > 0.25:
        val += p_wild_only * (110.0 * pressure)
    val += corridor_bonus

    k_single = _POPCOUNT[s_clean]
    extra_triggers = total_triggers - k_single
    if extra_triggers > 0:
        val += (extra_triggers if extra_triggers <= 6 else 6) * 3.5

    active_high_mask = d_clean if is_open else s_clean
    if active_high_mask & 16:
        val += 6.0
    elif s_clean & 16:
        val += 2.5
    if active_high_mask & 32:
        val += 12.0
    elif s_clean & 32:
        val += 5.0
    if n_stars == 0:
        if active_high_mask & 64:
            val += 18.0
        elif s_clean & 64:
            val += 7.5

    val += chain_trigger_bonus + star_trigger_bonus - dead_pocket_penalty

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

    # 5. Star-Project Convergence vs. Pressure-Aware Wild-Star Prohibition
    if n_stars == 1:
        s0 = stars[0]
        val += 28.0 + (4 - DIST_CENTER[s0]) * 6.0
        if s0 in _CORNERS:
            val -= 16.0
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
            val += 15.0 + (4 - DIST_CENTER[s]) * 4.0
            if s in _CORNERS:
                val -= 12.0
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
    """Exact 21-deal probability reroll policy."""
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    if empty_now >= 12:
        return False

    if best_delta > 0 and best_after_empty >= 4:
        return False

    p_blast, p_any_nonwild, p_any_all, p_clean_merge, p_brick = _reroll_21deal_probs(
        state.grid, has_adj
    )

    # High-EV Star Blast reroll: exact probability check across all 21 deals
    if best_delta == 0 and p_blast >= 0.25 and empty_now <= 11:
        if rerolls_left >= 2 or empty_now <= 7 or p_blast >= 0.45:
            return True

    if best_delta == 0:
        p_hit = p_any_all if empty_now <= 5 else p_any_nonwild
        if p_any_all == 0.0 and p_blast == 0.0:
            return piece.kind == "double" and best_after_empty <= 1

        if best_after_empty <= 1:
            return True
        if best_after_empty <= 2 and p_hit >= 0.28:
            return True

        if rerolls_left >= 2:
            if empty_now <= 6 and p_hit >= 0.48:
                return True
            if (
                piece.kind == "double"
                and empty_now <= 8
                and p_clean_merge >= 0.50
                and (cur_val - best_val) > 85.0
            ):
                return True
        else:
            if empty_now <= 4 and (p_hit >= 0.48 or p_blast >= 0.05):
                return True

    return False
