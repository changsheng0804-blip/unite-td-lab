"""路线共用的盘面特征与打分函数。

- leaf_base：原项目 fast_sim 的打分（对照组用）。
- leaf_conn：base + 空格连通性奖励（路线 R1）。
- leaf_dedup：去重打分，只留结构量、去掉与搜索重复的 1 步展望类特征（路线 R5）。
- extract_features：给自学路线（R6）用的特征向量，含连通性量。
"""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    DIST_CENTER,
    NEIGHBORS4,
    TILE_POTENTIAL,
    count_adjacent_empty_pairs,
    evaluate_afterstate,
)


def connectivity_stats(grid):
    """空格连通分量统计：返回 (最大连通块大小, 分量数, 单格分量数, 最大块内相邻边数)。"""
    seen = [False] * 25
    sizes = []
    comp_of = [-1] * 25
    for i in range(25):
        if grid[i] != 0 or seen[i]:
            continue
        cid = len(sizes)
        stack = [i]
        seen[i] = True
        cells = []
        while stack:
            c = stack.pop()
            cells.append(c)
            comp_of[c] = cid
            for nb in NEIGHBORS4[c]:
                if grid[nb] == 0 and not seen[nb]:
                    seen[nb] = True
                    stack.append(nb)
        sizes.append(len(cells))
    if not sizes:
        return 0, 0, 0, 0
    largest_cid = sizes.index(max(sizes))
    edges_in_largest = sum(1 for a, b in ALL_ADJ_EDGES if comp_of[a] == largest_cid and comp_of[b] == largest_cid)
    return max(sizes), len(sizes), sum(1 for s in sizes if s == 1), edges_in_largest


def leaf_base(state, delta, blasts, cleared):
    return evaluate_afterstate(state, delta, blasts, cleared)


def leaf_conn(state, delta, blasts, cleared, strength=1.0):
    v = evaluate_afterstate(state, delta, blasts, cleared)
    if state.empty_count == 0:
        return v
    largest, ncomp, size1, edges_largest = connectivity_stats(state.grid)
    v += strength * (12.0 * largest - 30.0 * (ncomp - 1) - 20.0 * size1 + 4.0 * edges_largest)
    return v


def leaf_dedup(state, delta, blasts, cleared):
    """只留结构量：空格、相邻空格、低空位罚、即时分、星爆、方块潜力、中心引力。
    去掉：桥、覆盖、阶梯、碎片、聚集、对子等与搜索重复的 1 步展望项。"""
    empty = state.empty_count
    if empty == 0:
        return -100000.0
    grid = state.grid
    adj_empty = count_adjacent_empty_pairs(grid)
    val = empty * 46.0 + adj_empty * 4.0
    if empty <= 7:
        d = 8 - empty
        val -= d * d * 22.0
    val += delta * 11.0 + blasts * 90.0 + cleared * 18.0
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        val += TILE_POTENTIAL[v]
        if v >= 5:
            val += (4 - DIST_CENTER[idx]) * (1.8 if v == 5 else (3.0 if v == 6 else 5.0))
    return val


def extract_features(state):
    """自学路线用的特征向量（顺序固定，训练与预测共用）。"""
    grid = state.grid
    empty = state.empty_count
    adj_pairs = count_adjacent_empty_pairs(grid)
    counts = [0] * 8
    tile_pot = 0.0
    center_pull = 0.0
    open_w = dead_pairs = 0
    ladder = frag = iso_high = 0
    positions = [[] for _ in range(8)]
    stars, sixes = [], []
    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        counts[v] += 1
        positions[v].append(idx)
        tile_pot += TILE_POTENTIAL[v]
        if v == 7:
            stars.append(idx)
        if v == 6:
            sixes.append(idx)
        if v >= 5:
            d = DIST_CENTER[idx]
            center_pull += (4 - d) * (v - 3)
        empty_nb = same_nb = 0
        has_ladder = False
        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv == 0:
                empty_nb += 1
            elif nv == v:
                same_nb += 1
                if nb > idx:
                    nb_empty = empty_nb + sum(1 for n2 in NEIGHBORS4[nb] if grid[n2] == 0)
                    if nb_empty > 0:
                        open_w += 1.0 + v * 0.2
                    else:
                        dead_pairs += 1
            elif abs(nv - v) == 1 and v < 7 and nv < 7:
                has_ladder = True
                if nb > idx:
                    ladder += 1.0
        if same_nb == 0 and not has_ladder:
            frag += 1.0
        if v >= 5 and same_nb == 0:
            iso_high += 1

    bridges = 0.0
    coverage_vals = set()
    dead_pockets = 0
    for idx in range(25):
        if grid[idx] != 0:
            continue
        c: dict[int, int] = {}
        distinct = 0
        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv != 0:
                if c.get(nv, 0) == 0:
                    distinct += 1
                c[nv] = c.get(nv, 0) + 1
        hit = False
        for nv, cnt in c.items():
            if cnt >= 2:
                bridges += 1.0 + nv * 0.15
                coverage_vals.add(nv)
                hit = True
        if not hit and distinct >= 3:
            dead_pockets += 1

    cluster = 0.0
    for v in range(1, 8):
        pts = positions[v]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = abs(pts[i] % 5 - pts[j] % 5) + abs(pts[i] // 5 - pts[j] // 5)
                if d <= 2:
                    cluster += 3 - d

    star_adj = star_diag = 0
    for i in range(len(stars)):
        for j in range(i + 1, len(stars)):
            d = abs(stars[i] % 5 - stars[j] % 5) + abs(stars[i] // 5 - stars[j] // 5)
            if d == 1:
                star_adj += 1
            elif d == 2:
                star_diag += 1
    six_near_star = 0
    for sx in sixes:
        if any(abs(sx % 5 - s % 5) + abs(sx // 5 - s // 5) <= 1 for s in stars):
            six_near_star += 1

    largest, ncomp, size1, edges_largest = connectivity_stats(grid)
    return [
        float(empty), float(adj_pairs), float(max(0, 8 - empty)),
        float(counts[1]), float(counts[2]), float(counts[3]), float(counts[4]),
        float(counts[5]), float(counts[6]), float(counts[7]),
        tile_pot, center_pull, float(open_w), float(dead_pairs), bridges,
        float(len(coverage_vals)), float(ladder), float(frag), float(iso_high),
        float(dead_pockets), cluster, float(star_adj), float(star_diag),
        float(six_near_star), float(largest), float(ncomp), float(size1), float(edges_largest),
    ]
