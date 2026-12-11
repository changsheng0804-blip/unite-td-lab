"""Muse Ember 实验：参数化打法方案库。

每个方案 = 一组打分权重 + 一组换牌规则。方案由快速模型批量生成，
好坏不由模型嘴上决定，只由后面的批量对局成绩决定。
"""

from __future__ import annotations

import random

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    DIST_CENTER,
    NEIGHBORS4,
    TILE_POTENTIAL,
    FastState,
    apply_placement,
    count_adjacent_empty_pairs,
)
from engine.models import Action
from engine.search import _legal_raw_placements

DEFAULT = dict(
    w_empty=40.0, w_adj=3.0, w_low_pen=20.0,
    w_delta=10.0, w_blast=120.0, w_clear=15.0,
    w_tile=1.0, w_center=2.0,
    w_open=12.0, w_deadpair=8.0, w_bridge=10.0, w_coverage=25.0,
    w_ladder=5.0, w_frag=4.0, w_iso_high=15.0, w_dead_pocket=18.0,
    w_cluster=3.0,
    w_star_adj_pair=60.0, w_star_diag=40.0, w_star_far=15.0,
    w_six_near_star=18.0, w_landing=15.0, w_iso_landing=10.0,
    w_six_pair_extra=20.0,
    w_newstar_adj=0.0, w_newstar_diag=0.0, w_newstar_far=0.0,
    # 侦察层新增结构特征（默认 0 = 关闭，不影响旧方案结果）
    w_conn_largest=0.0, w_conn_comp_pen=0.0, w_iso_empty_pen=0.0,
    w_fuel_outside=0.0, w_clutter_inside_pen=0.0, w_star_cluster_pot=0.0,
    # 修正版结构特征（第二轮大筛）
    w_conn_share=0.0, w_iso_late_pen=0.0, w_fuel_armed=0.0, w_clutter_armed_pen=0.0,
    w_bridge_star=0.0, w_ladder2=0.0,
    reroll_useless_empty=0, reroll_star_miss_empty=0,
    reroll_open=12, reroll_tight=6, reroll_lethal_after=2,
)


def _score(state: FastState, delta: int, blasts: int, cleared: int, p: dict) -> float:
    grid = state.grid
    empty = state.empty_count
    if empty == 0:
        return -100000.0
    adj_pairs = count_adjacent_empty_pairs(grid)
    val = p["w_empty"] * empty + p["w_adj"] * adj_pairs
    if empty <= 7:
        d = 8 - empty
        val -= p["w_low_pen"] * d * d
    val += p["w_delta"] * delta + p["w_blast"] * blasts + p["w_clear"] * cleared

    # 空格是否在相邻空位对中（双块可达）
    in_pair = [False] * 25
    for a, b in ALL_ADJ_EDGES:
        if grid[a] == 0 and grid[b] == 0:
            in_pair[a] = in_pair[b] = True

    tile_pot = 0.0
    center_pull = 0.0
    open_w = 0.0
    dead_pairs = 0
    ladder = 0.0
    ladder2_count = 0
    frag = 0.0
    iso_high = 0
    six_pair_extra = 0.0
    positions: list[list[int]] = [[] for _ in range(8)]
    stars: list[int] = []
    sixes: list[int] = []

    for idx in range(25):
        v = grid[idx]
        if v == 0:
            continue
        positions[v].append(idx)
        tile_pot += TILE_POTENTIAL[v]
        if v == 7:
            stars.append(idx)
        if v == 6:
            sixes.append(idx)
        if v >= 5:
            d = DIST_CENTER[idx]
            center_pull += (4 - d) * (v - 3)
        # 邻居统计
        empty_nb = 0
        same_nb = 0
        has_ladder = False
        has_p1 = has_p2 = False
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
                        if v == 6:
                            six_pair_extra += 1.0
                    else:
                        dead_pairs += 1
            elif abs(nv - v) == 1 and v < 7 and nv < 7:
                has_ladder = True
                if nv == v + 1:
                    has_p1 = True
                if nb > idx:
                    ladder += 1.0
            if v < 6 and nv == v + 2:
                has_p2 = True
        if has_p1 and has_p2:
            ladder2_count += 1
        if same_nb == 0 and not has_ladder:
            frag += 1.0
        if v >= 5 and same_nb == 0:
            iso_high += 1

    # 空格：桥（≥2个同数邻居）和覆盖（值听牌种类）
    bridges = 0.0
    coverage_vals = set()
    dead_pockets = 0
    for idx in range(25):
        if grid[idx] != 0:
            continue
        counts: dict[int, int] = {}
        distinct = 0
        for nb in NEIGHBORS4[idx]:
            nv = grid[nb]
            if nv != 0:
                if counts.get(nv, 0) == 0:
                    distinct += 1
                counts[nv] = counts.get(nv, 0) + 1
        hit = False
        for nv, c in counts.items():
            if c >= 2:
                bridges += 1.0 + nv * 0.15
                coverage_vals.add(nv)
                hit = True
        if not hit and distinct >= 3:
            dead_pockets += 1

    # 同数聚集（曼哈顿距离≤2）
    cluster = 0.0
    for v in range(1, 8):
        pts = positions[v]
        for i in range(len(pts)):
            ix, iy = pts[i] % 5, pts[i] // 5
            for j in range(i + 1, len(pts)):
                d = abs(ix - pts[j] % 5) + abs(iy - pts[j] // 5)
                if d <= 2:
                    cluster += 3 - d

    # 星星相关
    star_adj_pair = star_diag = star_far = 0
    six_near_star = 0
    landing_double = 0
    landing_iso = 0
    if stars:
        for i in range(len(stars)):
            ax, ay = stars[i] % 5, stars[i] // 5
            for j in range(i + 1, len(stars)):
                d = abs(ax - stars[j] % 5) + abs(ay - stars[j] // 5)
                if d == 1:
                    star_adj_pair += 1
                elif d == 2:
                    star_diag += 1
                elif d >= 4:
                    star_far += 1
        star_set = set(stars)
        for s in stars:
            for nb in NEIGHBORS4[s]:
                if grid[nb] == 0:
                    if in_pair[nb]:
                        landing_double += 1
                    else:
                        landing_iso += 1
        for sx in sixes:
            if any(abs(sx % 5 - s % 5) + abs(sx // 5 - s // 5) <= 1 for s in stars):
                six_near_star += 1

    val += p["w_tile"] * tile_pot
    val += p["w_center"] * center_pull
    val += p["w_open"] * open_w + p["w_six_pair_extra"] * six_pair_extra
    val -= p["w_deadpair"] * dead_pairs
    val += p["w_bridge"] * bridges
    val += p["w_coverage"] * len(coverage_vals)
    val += p["w_ladder"] * ladder
    val -= p["w_frag"] * frag
    val -= p["w_iso_high"] * iso_high
    val -= p["w_dead_pocket"] * dead_pockets
    val += p["w_cluster"] * cluster
    val += p["w_star_adj_pair"] * star_adj_pair
    val -= p["w_star_diag"] * star_diag
    val -= p["w_star_far"] * star_far
    val += p["w_six_near_star"] * six_near_star
    val += p["w_landing"] * landing_double
    val -= p["w_iso_landing"] * landing_iso

    # 第二轮新增：刚刚造出的新星落在哪（靠标签最大者判断是不是刚生成的）
    if len(stars) >= 2 and (p["w_newstar_adj"] or p["w_newstar_diag"] or p["w_newstar_far"]):
        newest = max(range(25), key=lambda i: state.tags[i])
        if grid[newest] == 7 and newest in star_set:
            nx, ny = newest % 5, newest // 5
            dmin = min(abs(nx - s % 5) + abs(ny - s // 5) for s in stars if s != newest)
            if dmin == 1:
                val += p["w_newstar_adj"]
            elif dmin == 2:
                val -= p["w_newstar_diag"]
            else:
                val -= p["w_newstar_far"]

    # 侦察层结构特征（仅当对应权重非零时计算；p.get 兼容旧参数表）
    if (p.get("w_conn_largest") or p.get("w_conn_comp_pen") or p.get("w_iso_empty_pen")
            or p.get("w_conn_share") or p.get("w_iso_late_pen")):
        seen = [False] * 25
        sizes = []
        for i0 in range(25):
            if grid[i0] != 0 or seen[i0]:
                continue
            stack = [i0]
            seen[i0] = True
            sz = 0
            while stack:
                c = stack.pop()
                sz += 1
                for nb in NEIGHBORS4[c]:
                    if grid[nb] == 0 and not seen[nb]:
                        seen[nb] = True
                        stack.append(nb)
            sizes.append(sz)
        if sizes:
            val += p.get("w_conn_largest", 0.0) * max(sizes)
            val -= p.get("w_conn_comp_pen", 0.0) * (len(sizes) - 1)
            val -= p.get("w_iso_empty_pen", 0.0) * sum(1 for s in sizes if s == 1)
            # 修正版：份额奖（最大块占空格比例）+ 晚期孤岛罚（仅空格≤9时）
            val += p.get("w_conn_share", 0.0) * (max(sizes) / max(empty, 1))
            if empty <= 9:
                val -= p.get("w_iso_late_pen", 0.0) * sum(1 for s in sizes if s == 1)
    val += p.get("w_ladder2", 0.0) * ladder2_count
    if stars and (p.get("w_fuel_outside") or p.get("w_clutter_inside_pen") or p.get("w_star_cluster_pot")
                  or p.get("w_fuel_armed") or p.get("w_clutter_armed_pen") or p.get("w_bridge_star")):
        zone = set()
        for s in stars:
            sx, sy = s % 5, s // 5
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = sx + dx, sy + dy
                    if 0 <= nx < 5 and 0 <= ny < 5:
                        zone.add(ny * 5 + nx)
        fuel_out = sum(1 for i, v in enumerate(grid) if v in (5, 6) and i not in zone)
        clutter_in = sum(1 for i, v in enumerate(grid) if 1 <= v <= 4 and i in zone)
        val += p.get("w_fuel_outside", 0.0) * fuel_out
        val -= p.get("w_clutter_inside_pen", 0.0) * clutter_in
        if p.get("w_star_cluster_pot") and len(stars) >= 2:
            clustered = 0
            for s in stars:
                dmin = min(abs(s % 5 - o % 5) + abs(s // 5 - o // 5) for o in stars if o != s)
                if dmin <= 2:
                    clustered += 1
            val += p["w_star_cluster_pot"] * clustered
        # 修正版：双星以上才生效的武装燃料区 + 双星桥格（空位同时邻接≥2星）
        if len(stars) >= 2:
            val += p.get("w_fuel_armed", 0.0) * fuel_out
            val -= p.get("w_clutter_armed_pen", 0.0) * clutter_in
        if p.get("w_bridge_star"):
            star_set2 = set(stars)
            bridge_cells = 0
            for i, v in enumerate(grid):
                if v == 0 and sum(1 for nb in NEIGHBORS4[i] if nb in star_set2) >= 2:
                    bridge_cells += 1
            val += p["w_bridge_star"] * bridge_cells
    return val


def _should_reroll(state, piece, cur_val, best_val, best_ns, best_delta, p, turn_rerolls=0) -> bool:
    if best_ns.empty_count == 0:
        return True
    empty_now = state.empty_count
    if empty_now >= p["reroll_open"]:
        return False
    if best_delta > 0 and best_ns.empty_count >= 5:
        return False
    has_adj = any(state.grid[a] == 0 and state.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
    if best_ns.empty_count <= p["reroll_lethal_after"] and best_delta == 0:
        return True
    # 修正版重抽条款（参数为 0 = 关闭）：废牌重抽 / 双星错失窗口重抽
    if best_delta == 0 and turn_rerolls == 0 and p.get("reroll_useless_empty", 0) and empty_now <= p["reroll_useless_empty"]:
        nums = [piece.num1] + ([piece.num2] if piece.num2 is not None else [])
        if all(state.grid.count(n) == 0 for n in nums):
            return True
    if best_delta == 0 and turn_rerolls == 0 and p.get("reroll_star_miss_empty", 0) and empty_now <= p["reroll_star_miss_empty"]:
        if state.grid.count(7) >= 2 and piece.num1 not in (5, 6) and (piece.num2 is None or piece.num2 not in (5, 6)):
            return True
    if empty_now <= p["reroll_tight"] and best_delta == 0 and has_adj:
        return True
    if piece.kind == "double" and empty_now <= 9 and best_delta == 0 and (cur_val - best_val) > 65.0:
        return True
    return False


class VariantPolicy:
    """执行一个参数化方案的棋手（与具体对局无关，可跨进程传递参数 dict）。"""

    def __init__(self, params: dict):
        self.p = dict(params)
        self.name = "variant"

    def reset(self):
        pass

    def select_action(self, engine):
        piece = engine.current_piece
        state = FastState.from_engine(engine)
        raw = _legal_raw_placements(state.grid, piece.kind, piece.num1, piece.num2 or 0)
        best_action, best_val, best_ns, best_delta = raw[0][0], -1e18, None, 0
        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(state, i1, n1, i2, n2)
            v = _score(ns, delta, blasts, cleared, self.p)
            if v > best_val:
                best_val, best_action, best_ns, best_delta = v, act, ns, delta
        if engine.rerolls_left > 0 and best_ns is not None:
            cur_val = _score(state, 0, 0, 0, self.p)
            if _should_reroll(state, piece, cur_val, best_val, best_ns, best_delta, self.p,
                              turn_rerolls=engine.turn_rerolls):
                return Action.reroll()
        return best_action


def build_variants() -> list[tuple[str, str, dict]]:
    """生成 48 个方案：16 个定向方案 + 32 个随机组合方案。返回 (编号, 说明, 参数)。"""
    variants: list[tuple[str, str, dict]] = []

    def add(name, desc, **kw):
        p = dict(DEFAULT)
        p.update(kw)
        variants.append((name, desc, p))

    add("S00_基线", "默认权重，无特别倾向")
    add("S01_覆盖翻倍", "大幅奖励一格就能合成的听牌种类", w_coverage=55.0, w_bridge=18.0)
    add("S02_覆盖三倍", "听牌覆盖拉满", w_coverage=80.0, w_bridge=22.0)
    add("S03_星星磁力", "奖励6靠近星星、奖励星旁双块可达空位", w_six_near_star=45.0, w_landing=35.0, w_star_adj_pair=120.0)
    add("S04_防对角星", "重罚对角和远距离的星组合", w_star_diag=120.0, w_star_far=45.0, w_star_adj_pair=110.0)
    add("S05_保命优先", "大幅奖励空位、低空位重罚", w_empty=65.0, w_low_pen=45.0, w_adj=6.0)
    add("S06_贪眼前分", "当步得分和星爆奖励翻倍", w_delta=22.0, w_blast=260.0, w_clear=30.0)
    add("S07_换牌保守", "很晚才用换牌", reroll_open=8, reroll_tight=4, reroll_lethal_after=1)
    add("S08_换牌激进", "较早开始用换牌", reroll_open=16, reroll_tight=9, reroll_lethal_after=3)
    add("S09_聚集优先", "同数字抱团奖励三倍", w_cluster=10.0, w_open=20.0)
    add("S10_避死口袋", "重罚被杂数围住的死空格", w_dead_pocket=55.0)
    add("S11_避孤高块", "重罚孤零零的高数字", w_iso_high=45.0, w_frag=9.0)
    add("S12_高块值钱", "高数字本身价值翻倍", w_tile=2.2)
    add("S13_往中间靠", "高数字往中心靠的奖励三倍", w_center=6.0)
    add("S14_星爆燃料", "保星旁空位+6靠星+双星贴合全拉满", w_landing=40.0, w_six_near_star=40.0, w_star_adj_pair=150.0, w_iso_landing=25.0)
    add("S15_均衡加强", "覆盖、星星、避死口袋同时加强", w_coverage=45.0, w_star_adj_pair=110.0, w_six_near_star=35.0, w_dead_pocket=35.0, w_landing=25.0)

    rng = random.Random(42)
    keys = ["w_empty", "w_adj", "w_low_pen", "w_delta", "w_blast", "w_clear", "w_tile",
            "w_center", "w_open", "w_bridge", "w_coverage", "w_ladder", "w_frag",
            "w_iso_high", "w_dead_pocket", "w_cluster", "w_star_adj_pair", "w_star_diag",
            "w_six_near_star", "w_landing", "w_iso_landing", "w_six_pair_extra"]
    for i in range(1, 33):
        p = dict(DEFAULT)
        desc_parts = []
        for k in keys:
            if rng.random() < 0.55:
                mult = rng.choice([0.4, 0.6, 0.8, 1.3, 1.7, 2.2, 3.0])
                p[k] = round(DEFAULT[k] * mult, 2)
                desc_parts.append(f"{k}x{mult}")
        if rng.random() < 0.4:
            p["reroll_open"] = rng.choice([9, 11, 13, 15])
            p["reroll_tight"] = rng.choice([4, 6, 8])
            desc_parts.append(f"换牌门槛{p['reroll_open']}/{p['reroll_tight']}")
        desc = "随机组合：" + "，".join(desc_parts[:6]) + ("…" if len(desc_parts) > 6 else "")
        variants.append((f"R{i:02d}_随机", desc, p))
    return variants


def build_gen2() -> list[tuple[str, str, dict]]:
    """第二轮：针对第一轮死因（死时平均滞留约3颗星）加入'新星落点'特征。

    新星必须落在老星正交旁边；落在对角或远处重罚。并与第一轮唯一
    复测不跌的 S09（聚集优先）组合。
    """
    out: list[tuple[str, str, dict]] = []

    def add(name, desc, base=None, **kw):
        p = dict(DEFAULT)
        if base:
            p.update(base)
        p.update(kw)
        out.append((name, desc, p))

    s09 = dict(w_cluster=10.0, w_open=20.0)
    add("G01_落点轻", "新星贴老星奖40，对角罚20，远罚40",
        w_newstar_adj=40.0, w_newstar_diag=20.0, w_newstar_far=40.0)
    add("G02_落点中", "新星贴老星奖100，对角罚60，远罚100",
        w_newstar_adj=100.0, w_newstar_diag=60.0, w_newstar_far=100.0)
    add("G03_落点重", "新星贴老星奖200，对角罚120，远罚220",
        w_newstar_adj=200.0, w_newstar_diag=120.0, w_newstar_far=220.0)
    add("G04_落点中+聚集", "落点中 + S09聚集",
        base=s09, w_newstar_adj=100.0, w_newstar_diag=60.0, w_newstar_far=100.0)
    add("G05_落点重+聚集", "落点重 + S09聚集",
        base=s09, w_newstar_adj=200.0, w_newstar_diag=120.0, w_newstar_far=220.0)
    add("G06_落点重+磁力", "落点重 + 6靠星 + 星旁空位",
        w_newstar_adj=200.0, w_newstar_diag=120.0, w_newstar_far=220.0,
        w_six_near_star=45.0, w_landing=35.0, w_star_adj_pair=120.0)
    add("G07_落点中+磁力+聚集", "落点中 + 磁力 + 聚集三合一",
        base=s09, w_newstar_adj=100.0, w_newstar_diag=60.0, w_newstar_far=100.0,
        w_six_near_star=45.0, w_landing=35.0, w_star_adj_pair=120.0)
    add("G08_只奖不罚", "只奖新星贴老星，不罚远落点",
        w_newstar_adj=150.0)
    add("G09_只罚远落点", "不奖贴合，只重罚远落点",
        w_newstar_diag=80.0, w_newstar_far=180.0)
    add("G10_落点中+覆盖", "落点中 + 覆盖翻倍",
        w_newstar_adj=100.0, w_newstar_diag=60.0, w_newstar_far=100.0,
        w_coverage=55.0, w_bridge=18.0)
    add("G11_落点极重", "新星落点压倒一切",
        w_newstar_adj=350.0, w_newstar_diag=200.0, w_newstar_far=380.0)
    add("G12_落点中+防孤", "落点中 + 重罚孤高块",
        w_newstar_adj=100.0, w_newstar_diag=60.0, w_newstar_far=100.0,
        w_iso_high=45.0, w_frag=9.0)
    return out
