"""Gen 3 Apex Cross-Niche Hybrid Genome.

Fuses Gen 2 MAP-Elites champions:
- gen2_hybrid: Star-Magnet field, per-Star breathing room, clutter-blocked bridge penalties,
  Golden Blast Pad readiness, empty-space bitmask cohesion, and topology-degradation reroll guard.
- gen2_double_coverage: Exact single-vs-double merge probability (k_single/18 + 2/3 * P_double),
  adjacent empty-pair double ergonomics, 2-step/3-step cascade chains (including 5->6->★),
  context-aware dead 1-cell pocket penalties, and double-accessible Star-blast reroll gating.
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
    "id": "gen3_apex_hybrid",
    "generation": 3,
    "parents": ["gen2_hybrid", "gen2_double_coverage"],
    "role": "ApexHybridizer",
    "hypothesis": (
        "深度融合 Gen 2 双流派冠军 gen2_hybrid 与 gen2_double_coverage 的正交优势并消除重叠双计："
        "(1) 保留 gen2_hybrid 的星星磁力场（有星后将 5/6 牵引极点切换至最近星星）、每星呼吸空间、"
        "双星对角/间隔杂格阻隔重罚、金色引爆垫与空位连通分量凝聚度；"
        "(2) 接入 gen2_double_coverage 的精确单/双块合并概率 P_merge = k_single/18 + (2/3)*P_double(k_double)、"
        "相邻空位对双块落子人体工学、2-step/3-step 连消链（含 5->6->★ 星爆连消）与相邻双对子连消桥；"
        "(3) 将孤立空位惩罚与死单格口袋（Dead 1-Cell Pockets）合并为单一去重机制，并在重抽策略中同时采用"
        "双块可达星爆门控与拓扑恶化保护。"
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
            else:  # STAR_NUM == 7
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
        _POPCOUNT8[single_cov_mask],
        _POPCOUNT8[double_cov_mask],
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
    """Apex 1-ply afterstate evaluator fusing Star-Magnet topology with exact double-coverage & chains."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)
    is_open = adj_empty > 0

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

    # 2. Empty-Space Connected-Component Cohesion (bitmask flood-fill in O(25))
    # Preserves continuous breathing corridors (e.g. Seed 22); isolated-cell pocket penalties
    # are handled contextually in Pass 2 so we never double-count dead 1-cell pockets.
    if empty >= 2:
        unvisited = empty_mask
        empty_components = 0
        largest_empty_comp = 0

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

        val += largest_empty_comp * (1.8 + 1.0 * pressure)
        val -= (empty_components - 1) * (4.5 + 5.5 * pressure)

    # Edge-level pair, ladder, and adjacent 2-group cascade bridge accounting
    open_same_pairs = 0.0
    dead_same_pairs = 0
    ladder_links = 0.0
    cascade_pair_bonus = 0.0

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
                # Moderate edge bonus; primary Star-6 convergence is driven by the Star-Magnet field
                ladder_links += 8.0
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 20.0
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                hi = v if v > nv else nv
                ladder_links += 3.0 + hi * 0.7
                if in_pair[idx] and in_pair[nb] and (empty_nb[idx] + empty_nb[nb] > 0):
                    cascade_pair_bonus += 8.0 + hi * 1.5

    # Pass 2: Empty-cell exact single/double merge coverage, multi-step chains,
    # Golden Blast Pad readiness & deduplicated dead 1-cell pocket penalties
    single_cov_mask = 0
    double_cov_mask = 0
    total_triggers = 0
    chain_trigger_bonus = 0.0
    star_trigger_bonus = 0.0
    star_pad_bonus = 0.0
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
                        star_trigger_bonus += 55.0 * access_scale
                else:
                    nxt = v + 1
                    nxt_bit = 1 << nxt
                    if nb_mask & nxt_bit:
                        if cnt[nxt] >= 2 or (pair_mask & nxt_bit):
                            # Guaranteed 2-step chain: v -> v+1 -> v+2
                            chain_trigger_bonus += _CHAIN2_BONUS[v] * access_scale
                            # Check 3rd-step cascade (including 5 -> 6 -> ★ Star blast!)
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

        # Golden Blast Pad & Star Landing Pad readiness (keeps blast pads open before two 6s arrive)
        pad_scale = 1.0 if (e_deg > 0 or not is_open) else 0.6
        if star_nbs >= 2 or paired_star_nb:
            star_pad_bonus += (18.0 + (16.0 if cnt[6] == 1 else 0.0) + (5.0 if cnt[5] >= 1 else 0.0)) * pad_scale
        elif star_nbs == 1:
            if cnt[6] == 1:
                star_pad_bonus += 9.0 * pad_scale
            elif cnt[5] >= 1:
                star_pad_bonus += 3.0 * pad_scale

        e_trig[idx] = trig_mask
        if trig_mask:
            single_cov_mask |= trig_mask
            if e_deg > 0:
                double_cov_mask |= trig_mask
            elif is_open:
                # Mild incremental penalty for isolated single-only trigger (component penalty already paid)
                dead_pocket_penalty += 2.0 + 1.5 * pressure
        elif e_deg == 0:
            # Isolated non-trigger empty cell: incremental dead-pocket penalty (net of component penalty)
            deg_occ = len(nbs)
            distinct_occ = _POPCOUNT8[nb_mask]
            if is_open:
                if distinct_occ == deg_occ and deg_occ == 4:
                    # Pure dead 1-cell pocket surrounded by 4 distinct incompatible values
                    dead_pocket_penalty += 12.5 + 10.0 * pressure
                elif distinct_occ == deg_occ and deg_occ == 3:
                    # Edge dead 1-cell pocket surrounded by 3 distinct incompatible values
                    dead_pocket_penalty += 7.0 + 6.0 * pressure
                else:
                    # General isolated non-trigger pocket
                    dead_pocket_penalty += 3.5 + 2.5 * pressure
            else:
                # Island board: still penalize pure clutter pockets with 3-4 distinct incompatible values
                if distinct_occ >= 3 and distinct_occ == deg_occ:
                    dead_pocket_penalty += 5.5 + 5.0 * pressure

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

            # Companion double-merge values: doubles always have a != b
            t1_cnt = _POPCOUNT8[t1]
            dual_k = _POPCOUNT8[comp_trig] if t1_cnt >= 2 else _POPCOUNT8[comp_trig & ~t1]
            match_k = _POPCOUNT8[comp_match & ~t1] if t1_cnt == 1 else _POPCOUNT8[comp_match]

            ergonomic_bonus += dual_k * 4.5 + (match_k if match_k <= 3 else 3) * 2.0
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
                    if na and nb_m and _POPCOUNT8[na | nb_m] >= 2:
                        clean_double_slots += 1
        if clean_double_slots > 0:
            ergonomic_bonus += (clean_double_slots if clean_double_slots <= 6 else 6) * 1.8

    # 3. Exact next-turn merge-completion probability from single vs. double coverage
    k_single = _POPCOUNT8[single_cov_mask]
    k_double = _POPCOUNT8[double_cov_mask]
    if is_open:
        p_merge = (k_single / 18.0) + (2.0 / 3.0) * _DOUBLE_HIT_PROB[k_double]
    else:
        p_merge = _ISLAND_MERGE_PROB[k_single]
    val += p_merge * (110.0 + 138.0 * pressure)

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

    val += (
        chain_trigger_bonus
        + star_trigger_bonus
        + star_pad_bonus
        + ergonomic_bonus
        - dead_pocket_penalty
    )

    # 4. Conditional tile potential vs. isolated high-tile entropy debt
    tile_value = 0.0
    n_stars = len(stars)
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
                # Isolated 5 is entropy debt that worsens under pressure
                tile_value -= (6.0 + 14.0 * pressure) + (8.0 if e_nb == 0 else 0.0)
        else:  # v == 6
            if supported or has_ladder[idx]:
                tile_value += 22.0 * (1.0 - 0.25 * pressure)
                if n_stars == 0:
                    center_pull += (4 - DIST_CENTER[idx]) * 3.0
            else:
                # Isolated 6 is heavy entropy debt
                tile_value -= (10.0 + 20.0 * pressure) + (12.0 if e_nb == 0 else 0.0)

    # 5. Star-Magnet Field, Per-Star Breathing Room & Anti-Clutter-Stranding Topology
    star_topology = 0.0
    if n_stars >= 1:
        # Per-Star base value, breathing room (anti-entombment), and central anchoring
        base_star_val = 22.0 if n_stars == 1 else 14.0
        center_w = 4.5 if n_stars == 1 else 3.5
        for s in stars:
            star_topology += base_star_val + (4 - DIST_CENTER[s]) * center_w
            s_empty = empty_nb[s]
            if s_empty == 0:
                star_topology -= 34.0 + 10.0 * pressure
            else:
                star_topology += 8.0 * (s_empty if s_empty <= 2 else 2) + (2.0 if s_empty >= 3 else 0.0)

        # Multi-Star cohesion vs. clutter-blocked diagonal/gap & far-stranded penalties
        if n_stars >= 2:
            for i in range(n_stars):
                s1 = stars[i]
                for j in range(i + 1, n_stars):
                    s2 = stars[j]
                    d = _MANHATTAN[s1][s2]
                    if d == 1:
                        pair_libs = _POPCOUNT_MASK((_NB_MASKS[s1] | _NB_MASKS[s2]) & empty_mask)
                        if pair_libs > 0:
                            star_topology += 75.0 + (pair_libs if pair_libs <= 3 else 3) * 7.0
                        else:
                            star_topology -= 40.0 + 10.0 * pressure
                    elif d == 2:
                        # Inspect all shortest-path bridge cells (1 if orthogonal, 2 if diagonal)
                        empty_bridges = 0
                        six_bridges = 0
                        for b in _BRIDGE_CELLS[s1][s2]:
                            bv = grid[b]
                            if bv == 0:
                                empty_bridges += 1
                            elif bv == 6:
                                six_bridges += 1
                        if empty_bridges > 0:
                            star_topology += 14.0 + (6.0 if empty_bridges == 2 else 0.0)
                        elif six_bridges > 0:
                            # Occupied by 6: clearable, but cannot directly receive a new Star until merged
                            star_topology -= 6.0 + 4.0 * pressure
                        else:
                            # All bridge cells blocked by clutter (1..5)
                            star_topology -= 42.0 + 20.0 * pressure
                    else:
                        # Far-stranded Stars (Manhattan distance >= 3)
                        star_topology -= (28.0 + 18.0 * pressure) * (d - 1)

        # Star-Magnet Field: pull 6s and 5s toward the nearest existing Star instead of board center
        for idx in sixes:
            min_d = 9
            for s in stars:
                d = _MANHATTAN[idx][s]
                if d < min_d:
                    min_d = d
            if min_d == 1:
                star_topology += 18.0
            elif min_d == 2:
                star_topology += 7.0
            else:
                star_topology -= (9.0 + 5.0 * pressure) * (min_d - 2)

        for idx in fives:
            min_d = 9
            for s in stars:
                d = _MANHATTAN[idx][s]
                if d < min_d:
                    min_d = d
            if min_d <= 2:
                star_topology += 4.5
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
    val += ladder_links + cascade_pair_bonus + tile_value + center_pull + star_topology + entropy_adj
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
    """Exact double-coverage, accessible-Star-blast, and topology-degradation aware reroll policy."""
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

    # High-leverage Star-blast opportunity: require double-accessible trigger on open boards
    accessible_star_blast = has_double_star_blast if has_adj else has_single_star_blast
    if (
        accessible_star_blast
        and best_delta == 0
        and empty_now <= 10
        and (rerolls_left >= 2 or empty_now <= 6)
    ):
        return True

    if best_delta == 0:
        # Zero-coverage board: rerolling cannot trigger a merge; only reroll a double at death's door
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
            # Avoid forced placements that severely degrade Star/empty topology when merge hit prob is solid
            if empty_now <= 8 and p_hit >= 0.45 and (cur_val - best_val) > 105.0:
                return True
        else:
            # Conserve final reroll for genuine high-EV survival crisis
            if empty_now <= 4 and (p_hit >= 0.50 or has_single_star_blast):
                return True

    return False
