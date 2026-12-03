"""Ultra-fast flat-board UNITE! simulator & calibrated afterstate evaluator."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import UniteEngine

STAR_NUM = 7

# Precomputed geometry for 5x5 flat board (idx = y * 5 + x)
NEIGHBORS4: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        ny * 5 + nx
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
        if 0 <= nx < 5 and 0 <= ny < 5
    )
    for y in range(5)
    for x in range(5)
)

AREA3X3: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        ny * 5 + nx
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if 0 <= (nx := x + dx) < 5 and 0 <= (ny := y + dy) < 5
    )
    for y in range(5)
    for x in range(5)
)

ALL_ADJ_EDGES: tuple[tuple[int, int], ...] = tuple(
    [(y * 5 + x, y * 5 + (x + 1)) for y in range(5) for x in range(4)]
    + [(y * 5 + x, (y + 1) * 5 + x) for y in range(4) for x in range(5)]
)

COL_MAJOR_ORDER: tuple[int, ...] = tuple(y * 5 + x for x in range(5) for y in range(5))

DIST_CENTER: tuple[int, ...] = tuple(abs(x - 2) + abs(y - 2) for y in range(5) for x in range(5))

# Exact canonical chance tables:
# Open board: 1/3 single (each num 1/18), 2/3 unordered double (each of 15 pairs = 2/45)
OPEN_CHANCE_OUTCOMES: tuple[tuple[str, int, int, float], ...] = tuple(
    [("single", v, 0, 1.0 / 18.0) for v in range(1, 7)]
    + [("double", a, b, 2.0 / 45.0) for a in range(1, 7) for b in range(a + 1, 7)]
)

# Island board: 100% forced single (each num 1/6)
ISLAND_CHANCE_OUTCOMES: tuple[tuple[str, int, int, float], ...] = tuple(
    ("single", v, 0, 1.0 / 6.0) for v in range(1, 7)
)

# Sub-dominant latent tile potential (1..7) so merging 3x★ -> 3x3 blast is strictly net positive
TILE_POTENTIAL: tuple[float, ...] = (0.0, 2.0, 5.0, 9.0, 14.0, 21.0, 30.0, 42.0)


class FastState:
    """Compact flat-array board state optimized for search inner loops."""

    __slots__ = ("grid", "tags", "tag_counter", "score", "rerolls_left", "empty_count")

    def __init__(
        self,
        grid: list[int],
        tags: list[int],
        tag_counter: int,
        score: int,
        rerolls_left: int,
        empty_count: int,
    ) -> None:
        self.grid = grid
        self.tags = tags
        self.tag_counter = tag_counter
        self.score = score
        self.rerolls_left = rerolls_left
        self.empty_count = empty_count

    @classmethod
    def from_engine(cls, engine: UniteEngine) -> FastState:
        """Convert a UniteEngine board state into a FastState."""
        grid = [v for row in engine.grid for v in row]
        tags = [t for row in engine.tags for t in row]
        empty = grid.count(0)
        return cls(
            grid=grid,
            tags=tags,
            tag_counter=engine.tag_counter,
            score=engine.score,
            rerolls_left=engine.rerolls_left,
            empty_count=empty,
        )


def has_adjacent_empty_pair(grid: list[int]) -> bool:
    """Return True if any two orthogonally adjacent cells are empty."""
    for a, b in ALL_ADJ_EDGES:
        if grid[a] == 0 and grid[b] == 0:
            return True
    return False


def count_adjacent_empty_pairs(grid: list[int]) -> int:
    """Count unordered pairs of orthogonally adjacent empty cells."""
    cnt = 0
    for a, b in ALL_ADJ_EDGES:
        if grid[a] == 0 and grid[b] == 0:
            cnt += 1
    return cnt


def apply_placement(
    state: FastState,
    idx1: int,
    num1: int,
    idx2: int = -1,
    num2: int = 0,
) -> tuple[FastState, int, int, int]:
    """Apply a legal single or double placement and resolve all merges/explosions.

    Returns (new_state, score_delta, star_blasts, blast_cleared_cells).
    Bit-for-bit equivalent to UniteEngine.step(..., generate_next=False).
    """
    grid = state.grid[:]
    tags = state.tags[:]
    tag_counter = state.tag_counter
    empty = state.empty_count

    if idx2 < 0:
        tag_counter += 1
        grid[idx1] = num1
        tags[idx1] = tag_counter
        empty -= 1
        may_merge = any(grid[nb] == num1 for nb in NEIGHBORS4[idx1])
    else:
        # idx1 < idx2 guarantees left-before-right (horizontal) and top-before-bottom (vertical)
        if idx1 < idx2:
            a_idx, a_num, b_idx, b_num = idx1, num1, idx2, num2
        else:
            a_idx, a_num, b_idx, b_num = idx2, num2, idx1, num1
        tag_counter += 1
        grid[a_idx] = a_num
        tags[a_idx] = tag_counter
        tag_counter += 1
        grid[b_idx] = b_num
        tags[b_idx] = tag_counter
        empty -= 2
        may_merge = any(grid[nb] == a_num for nb in NEIGHBORS4[a_idx]) or any(
            grid[nb] == b_num for nb in NEIGHBORS4[b_idx]
        )

    if not may_merge:
        return (
            FastState(grid, tags, tag_counter, state.score, state.rerolls_left, empty),
            0,
            0,
            0,
        )

    score_delta = 0
    star_blasts = 0
    blast_cleared = 0

    while True:
        merged_any = False
        for idx in COL_MAJOR_ORDER:
            src_num = grid[idx]
            if src_num == 0:
                continue

            # 4-dir BFS
            group = [idx]
            seen = {idx}
            head = 0
            while head < len(group):
                cur = group[head]
                head += 1
                for nb in NEIGHBORS4[cur]:
                    if nb not in seen and grid[nb] == src_num:
                        seen.add(nb)
                        group.append(nb)

            if len(group) < 3:
                continue

            # Target is cell with max tag
            target = group[0]
            max_tag = tags[target]
            for g in group[1:]:
                gt = tags[g]
                if gt > max_tag:
                    max_tag = gt
                    target = g

            count = len(group)
            delta = src_num * count
            score_delta += delta

            for g in group:
                if g != target:
                    grid[g] = 0
                    tags[g] = 0
                    empty += 1

            if src_num < STAR_NUM:
                tag_counter += 1
                grid[target] = src_num + 1
                tags[target] = tag_counter
            else:
                star_blasts += 1
                for b in AREA3X3[target]:
                    if grid[b] != 0:
                        grid[b] = 0
                        tags[b] = 0
                        empty += 1
                        blast_cleared += 1

            merged_any = True
            break

        if not merged_any:
            break

    return (
        FastState(
            grid=grid,
            tags=tags,
            tag_counter=tag_counter,
            score=state.score + score_delta,
            rerolls_left=state.rerolls_left,
            empty_count=empty,
        ),
        score_delta,
        star_blasts,
        blast_cleared,
    )


def evaluate_afterstate(
    state: FastState,
    score_delta: int = 0,
    star_blasts: int = 0,
    blast_cleared: int = 0,
) -> float:
    """Calibrated afterstate evaluation balancing survival, merges, and Star 3x3 blasts."""
    empty = state.empty_count
    if empty == 0:
        return -100000.0

    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)

    # Survival & empty flexibility
    val = empty * 46.0 + adj_empty * 4.0
    if empty <= 7:
        d = 8 - empty
        val -= d * d * 22.0

    # Direct score + strong explicit incentive for triggering center Star 3x3 blasts
    val += score_delta * 11.0 + star_blasts * 90.0 + blast_cleared * 18.0

    open_same_pairs = 0.0
    dead_same_pairs = 0
    two_step_bridges = 0.0
    ladder_links = 0.0
    star_synergy = 0.0
    frag_penalty = 0.0
    tile_pot = 0.0
    center_pull = 0.0

    pts_by_val: list[list[int]] = [[] for _ in range(8)]

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            # Check if empty cell immediately bridges >= 2 same-valued neighbors
            c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0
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
                elif nv == 6:
                    c6 += 1
                elif nv == 7:
                    c7 += 1
            for nv, cnt in ((1, c1), (2, c2), (3, c3), (4, c4), (5, c5), (6, c6), (7, c7)):
                if cnt >= 2:
                    two_step_bridges += 13.0 + nv * 2.2
            continue

        pts_by_val[v].append(idx)
        tile_pot += TILE_POTENTIAL[v]

        dist_c = DIST_CENTER[idx]
        if v >= 5:
            # Guide 5, 6, and ★ toward center (C3 / inner 3x3) for high-yield blasts
            center_pull += (4 - dist_c) * (1.8 if v == 5 else (3.0 if v == 6 else 5.0))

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
                            star_synergy += 55.0
                        else:
                            open_same_pairs += 14.0 + v * 1.5
                    else:
                        dead_same_pairs += 1
            elif v == STAR_NUM and nv == 6:
                star_synergy += 20.0
                has_ladder = True
            elif v == 6 and nv == STAR_NUM:
                has_ladder = True
            elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                has_ladder = True
                if nb > idx:
                    ladder_links += 3.5 + max(v, nv) * 0.8

        if not has_same and not has_ladder:
            frag_penalty += 3.0 + (7.5 if empty_nb == 0 else 0.0)

        if v == STAR_NUM:
            occ_around = -1  # exclude center itself
            for b in AREA3X3[idx]:
                if grid[b] != 0:
                    occ_around += 1
            val += occ_around * 4.0

    # Reward compact clustering of identical numbers (Manhattan distance <= 2)
    cluster_bonus = 0.0
    for v in range(1, 8):
        pts = pts_by_val[v]
        m = len(pts)
        if m >= 2:
            w = 1.4 + v * 0.45
            for i in range(m):
                ix, iy = pts[i] % 5, pts[i] // 5
                for j in range(i + 1, m):
                    jx, jy = pts[j] % 5, pts[j] // 5
                    d = abs(ix - jx) + abs(iy - jy)
                    if d <= 2:
                        cluster_bonus += (3 - d) * w

    val += open_same_pairs - dead_same_pairs * 8.0
    val += two_step_bridges + ladder_links + star_synergy
    val += tile_pot + center_pull + cluster_bonus - frag_penalty
    return val
