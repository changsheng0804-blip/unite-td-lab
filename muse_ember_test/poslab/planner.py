"""纯算法逆向成爆路线规划器 + 目标引导推演对照原型。

不依赖 LLM、不依赖固定状态机：
1. plan_routes(snap): 从 2★（或 1★）星团逆向枚举所有 3 连 6 成爆结构模板，
   识别已有 6、前置 5/4/3 升级链、通道格（禁堵）与卡点格（需合走），按最小缺口成本排序。
2. guided_rollout_compare(snap, action, route, n_per): 在完全配对的随机发牌流上，
   对比「通用 TD 盲打」与「按显式路线引导的策略」从当前手落子后的目标成爆率。
"""

from __future__ import annotations

import statistics
from typing import Any

from engine import UniteEngine
from engine.env import parse_action
from engine.fast_sim import FastState, apply_placement
from engine.search import _legal_raw_placements
from muse_ember_test.variants import _score as _variant_score


def _params():
    from muse_ember_test.explore.directions import DIRECTIONS
    return DIRECTIONS["BASE_S09"]["params"]


def _neighbors(x: int, y: int):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < 5 and 0 <= ny < 5:
            yield nx, ny


def _lab(x: int, y: int) -> str:
    return "ABCDE"[x] + str(y + 1)


def _xy(lab: str) -> tuple[int, int]:
    return "ABCDE".index(lab[0]), int(lab[1]) - 1


def _components(grid: list[list[int]], value: int) -> list[list[tuple[int, int]]]:
    seen, comps = set(), []
    for y in range(5):
        for x in range(5):
            if grid[y][x] != value or (x, y) in seen:
                continue
            comp, stack = [], [(x, y)]
            seen.add((x, y))
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                for nx, ny in _neighbors(cx, cy):
                    if grid[ny][nx] == value and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
            comps.append(comp)
    return comps


def _cell_upgrade_analysis(
    grid: list[list[int]],
    cell: tuple[int, int],
    comps_by_val: dict[int, list[list[tuple[int, int]]]],
    is_trigger: bool,
    hand_vals: set[int],
) -> tuple[float, list[str], list[str]]:
    """估算把 cell 变成 6 的结构成本，并返回(成本, 提示步骤, 需清除的卡点)。"""
    x, y = cell
    v = grid[y][x]
    clab = _lab(x, y)
    if v == 6:
        return (99.0, [], []) if is_trigger else (0.0, [f"{clab}(已有6)"], [])

    # 统计直接挨着 cell 的 5 组件、4 组件、3 对子
    adj5_pairs = []
    adj5_singles = []
    for comp in comps_by_val.get(5, []):
        if any(abs(cx - x) + abs(cy - y) == 1 for cx, cy in comp):
            if len(comp) >= 2:
                adj5_pairs.append(comp)
            else:
                adj5_singles.append(comp)

    adj4_cells = [
        (nx, ny) for nx, ny in _neighbors(x, y) if grid[ny][nx] == 4
    ]
    adj_pairs_low = []
    for lv in (1, 2, 3, 4):
        for comp in comps_by_val.get(lv, []):
            if len(comp) >= 2 and any(abs(cx - x) + abs(cy - y) == 1 for cx, cy in comp):
                adj_pairs_low.append((lv, comp))

    if v == 0:
        if adj5_pairs:
            src = "+".join(_lab(cx, cy) for cx, cy in adj5_pairs[0])
            return 0.9, [f"{clab}放5(借{src}双5合6)"], []
        if adj5_singles and adj4_cells:
            return 1.5, [f"{clab}造6(借旁5/4)"], []
        if adj5_singles:
            return 1.7, [f"{clab}造6(旁有单5)"], []
        if adj4_cells:
            h_txt = "手牌4可用" if 4 in hand_vals else "借旁4"
            return 2.0, [f"{clab}做4→5→6({h_txt})"], []
        return 2.4, [f"{clab}等6/造6"], []

    # 格子里已有 1..5 的数字（卡点 or 可合并升级点）
    if v == 5:
        # 5 只要旁边凑出双 5，合走它本身即可（或邻居合走它变成空格）
        empty_nb = [_lab(nx, ny) for nx, ny in _neighbors(x, y) if grid[ny][nx] == 0]
        if empty_nb:
            return 1.3, [f"{clab}(已有5，合走或升6)"], [clab]
        return 2.2, [f"{clab}(已有5但缺邻空)"], [clab]

    # v in 1..4：必须先通过相邻合并清掉它（如果正好能合走并把邻居升上去更好）
    same_nb = [(nx, ny) for nx, ny in _neighbors(x, y) if grid[ny][nx] == v]
    empty_nb = [(nx, ny) for nx, ny in _neighbors(x, y) if grid[ny][nx] == 0]
    if same_nb and empty_nb:
        # 已经是一对（如 D4+D5=3），只需 1 张 v 放在空邻位即可清掉 clab！
        spots = "/".join(_lab(nx, ny) for nx, ny in empty_nb[:2])
        return 1.4, [f"先消卡点{clab}(在{spots}放{v}清掉)"], [clab]
    if v in hand_vals and empty_nb:
        spots = "/".join(_lab(nx, ny) for nx, ny in empty_nb[:2])
        return 1.8, [f"借手牌{v}放{spots}引出{clab}({v})"], [clab]
    return 2.6 + (4 - v) * 0.25, [f"需先合并清掉卡点{clab}({v})"], [clab]


def plan_routes(snap: dict[str, Any], max_routes: int = 5) -> dict[str, Any]:
    """从当前盘面逆向搜索高价值成爆路线（纯组合图搜索）。"""
    eng = UniteEngine.from_snapshot(snap)
    st = FastState.from_engine(eng)
    grid = [st.grid[y * 5:(y + 1) * 5] for y in range(5)]
    piece = eng.current_piece
    hand_vals = set()
    if piece:
        hand_vals.add(piece.num1)
        if piece.num2:
            hand_vals.add(piece.num2)

    star_comps = _components(grid, 7)
    if not star_comps:
        return {"routes": [], "target_stars": 0, "note": "盘面暂无星星"}

    star_comps.sort(key=lambda c: -len(c))
    comps_by_val = {v: _components(grid, v) for v in range(1, 7)}

    routes = []
    seen_sig = set()

    # 优先对 2★ 团规划直接成爆路线；若无 2★ 团则对最大 1★ 团规划升 2★ 路线
    target_comps = [c for c in star_comps if len(c) >= 2] or star_comps[:1]
    for cl in target_comps:
        cl_labs = [_lab(x, y) for x, y in cl]
        is_2star = len(cl) >= 2
        # 触发格 T：紧邻目标星团、且目前不是星也不是6（因为6不能作为最后触发合并的落点）
        triggers = sorted({
            (nx, ny)
            for (x, y) in cl
            for nx, ny in _neighbors(x, y)
            if grid[ny][nx] not in (6, 7)
        })
        for tx, ty in triggers:
            t_cost, t_steps, t_block = _cell_upgrade_analysis(grid, (tx, ty), comps_by_val, True, hand_vals)
            # 枚举包含 T 的所有 3 连格形状：
            # 形态1: a - T - b (T 在中间，a,b 均为 T 邻居)
            nbs_t = [(nx, ny) for nx, ny in _neighbors(tx, ty) if grid[ny][nx] != 7]
            trios: list[tuple[tuple[int, int], tuple[int, int]]] = []
            for i in range(len(nbs_t)):
                for j in range(i + 1, len(nbs_t)):
                    trios.append((nbs_t[i], nbs_t[j]))
            # 形态2: T - a - b (T 在一端，a 邻 T，b 邻 a 且 b != T 且 b 不在 nbs_t 中重复)
            for ax, ay in nbs_t:
                for bx, by in _neighbors(ax, ay):
                    if (bx, by) != (tx, ty) and grid[by][bx] != 7 and (bx, by) not in nbs_t:
                        trios.append(((ax, ay), (bx, by)))

            for a, b in trios:
                sig = (tuple(cl_labs), (tx, ty), tuple(sorted([a, b])))
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)

                c_a, steps_a, blk_a = _cell_upgrade_analysis(grid, a, comps_by_val, False, hand_vals)
                c_b, steps_b, blk_b = _cell_upgrade_analysis(grid, b, comps_by_val, False, hand_vals)

                # 若已有 6 在 (a, b) 上，直接省掉一步；若触发格旁本身有非本路径的 6，也合法（只会连成 >=4 颗6）
                total_cost = round(t_cost + c_a + c_b, 2)
                # 如果 T 本身有卡点阻挡（>0），稍微加重惩罚，优先保留空触发格
                if grid[ty][tx] != 0:
                    total_cost += 0.6

                core = [_lab(*a), _lab(*b), _lab(tx, ty)]
                already6 = [_lab(cx, cy) for cx, cy in (a, b) if grid[cy][cx] == 6]
                keep_open = [_lab(cx, cy) for cx, cy in (a, b, (tx, ty)) if grid[cy][cx] == 0]
                blockers = blk_a + blk_b + t_block
                # 把所有辅助提示去重排序：先清卡点/已有6 -> 造另外一颗6 -> 最后触发格爆
                plan_steps = []
                for s in steps_a + steps_b:
                    if s not in plan_steps:
                        plan_steps.append(s)
                plan_steps.append(f"最终在{_lab(tx, ty)}落/合6 → {'+'.join(cl_labs)}星爆" if is_2star
                                  else f"最终在{_lab(tx, ty)}合成第2颗★")

                # 计算当前手牌与该路线的直接契合点
                hand_help = []
                for hv in sorted(hand_vals):
                    for cx, cy in (a, b, (tx, ty)):
                        for nx, ny in _neighbors(cx, cy):
                            if grid[ny][nx] == 0 and any(grid[my][mx] == hv for mx, my in _neighbors(nx, ny)):
                                lab = _lab(nx, ny)
                                if lab not in keep_open:
                                    hand_help.append(f"手牌{hv}可放{lab}助推")
                                    break
                        if hand_help:
                            break

                routes.append({
                    "id": f"R{len(routes)+1}",
                    "target_cluster": cl_labs,
                    "is_starburst": is_2star,
                    "trigger": _lab(tx, ty),
                    "trio": core,
                    "already6": already6,
                    "keep_open": keep_open,
                    "blockers": blockers,
                    "cost": total_cost,
                    "steps": plan_steps,
                    "hand_help": hand_help[:2],
                })

    routes.sort(key=lambda r: (0 if r["is_starburst"] else 1, r["cost"], len(r["blockers"])))
    for i, r in enumerate(routes[:max_routes]):
        r["id"] = f"路线{i+1}"
    return {"routes": routes[:max_routes], "total_candidates": len(routes)}


def _guided_action(eng: UniteEngine, route: dict[str, Any], params: dict[str, float]):
    """按给定显式路线引导选步的策略（1步路线目标加权 + 生存缓冲）。"""
    piece = eng.current_piece
    st = FastState.from_engine(eng)
    trig_idx = _xy(route["trigger"])[1] * 5 + _xy(route["trigger"])[0]
    trio_idxs = {_xy(l)[1] * 5 + _xy(l)[0] for l in route["trio"]}
    blocker_idxs = {_xy(l)[1] * 5 + _xy(l)[0] for l in route["blockers"]}
    target_stars = {_xy(l)[1] * 5 + _xy(l)[0] for l in route["target_cluster"]}
    # 与 trio 相邻的辅助区（用来提前养 5 / 清卡点）
    support_idxs = set()
    for idx in trio_idxs:
        tx, ty = idx % 5, idx // 5
        for nx, ny in _neighbors(tx, ty):
            nidx = ny * 5 + nx
            if nidx not in trio_idxs and nidx not in target_stars:
                support_idxs.add(nidx)

    # 统计当前状态基准
    base_6_on_trio = sum(1 for i in trio_idxs if st.grid[i] == 6)
    base_5_near = sum(1 for i in (trio_idxs | support_idxs) if st.grid[i] == 5)
    base_blockers_left = sum(1 for i in blocker_idxs if st.grid[i] in (1, 2, 3, 4))

    best_act = None
    best_sc = -1e18
    for act, i1, n1, i2, n2 in _legal_raw_placements(st.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, b, c = apply_placement(st, i1, n1, i2, n2)
        sc = _variant_score(ns, d, b, c, params)

        # 1. 星爆直达
        if b > 0:
            sc += 500.0 * b

        # 2. 保护最终触发格（除非直接爆，否则严禁往触发格塞 < 6 杂牌）
        if b == 0 and ns.grid[trig_idx] not in (0, 6, 7):
            sc -= 140.0

        # 3. 保护通道格（非卡点）不被低数字占死
        placed = [idx for idx in (i1, i2) if idx is not None and idx >= 0]
        for idx in placed:
            if idx in trio_idxs and idx != trig_idx and 0 < ns.grid[idx] < 5:
                sc -= 70.0

        # 4. 奖励路线进度：trio 上出 6、周边出 5、清掉卡点
        new_6 = sum(1 for i in trio_idxs if ns.grid[i] == 6)
        new_5 = sum(1 for i in (trio_idxs | support_idxs) if ns.grid[i] == 5)
        new_blk = sum(1 for i in blocker_idxs if ns.grid[i] in (1, 2, 3, 4))
        sc += (new_6 - base_6_on_trio) * 95.0
        sc += (new_5 - base_5_near) * 32.0
        sc += (base_blockers_left - new_blk) * 45.0

        # 5. 在不占关键通道前提下，轻微偏爱能腾出空格的合并缓冲
        if d > 0 and all(idx not in trio_idxs for idx in placed):
            sc += 18.0

        if sc > best_sc:
            best_sc = sc
            best_act = act

    if best_act is None and eng.rerolls_left > 0:
        from engine.models import Action
        return Action.reroll()
    return best_act


def compare_guided_vs_td(snap: dict[str, Any], route: dict[str, Any], n_per: int = 30, first_action: str | None = None) -> dict[str, Any]:
    """用完全配对发牌，对比「按路线引导」vs「通用 TD 盲打」的成爆率与回合寿命。"""
    from muse_ember_test.poslab.worker import _td_action

    params = _params()
    target_set = set(route["target_cluster"])
    act0 = parse_action(first_action) if first_action else None

    def _run_mode(mode: str):
        rows = []
        for idx in range(n_per):
            s = dict(snap)
            s["seed"] = 920000 + idx
            eng = UniteEngine.from_snapshot(s)
            if act0 is not None:
                res0 = eng.step(act0)
                if not res0.ok:
                    raise RuntimeError(res0.error_message)
                start_score = eng.score
                blasts = [ev for ev in res0.events if ev["type"] == "explosion"]
            else:
                start_score = eng.score
                blasts = []
            turns = 0
            target_turn = 0 if any(set(ev["star_cells"]) & target_set for ev in blasts) else None
            any_turn = 0 if blasts else None
            while not eng.game_over and turns < 150:
                act = _guided_action(eng, route, params) if mode == "guided" else _td_action(eng)
                if act is None:
                    break
                res = eng.step(act)
                if not res.ok:
                    break
                turns += 1
                for ev in res.events:
                    if ev["type"] == "explosion":
                        if any_turn is None:
                            any_turn = turns
                        if (set(ev["star_cells"]) & target_set) and target_turn is None:
                            target_turn = turns
            rows.append({
                "target_blast": target_turn is not None,
                "target_turn": target_turn,
                "any_blast": any_turn is not None,
                "died": bool(eng.game_over),
                "turns": turns,
                "gain": eng.score - start_score,
            })
        tb_turns = [r["target_turn"] for r in rows if r["target_turn"] is not None]
        return {
            "mode": mode,
            "n": len(rows),
            "target_blast_pct": round(100 * sum(1 for r in rows if r["target_blast"]) / len(rows), 1),
            "any_blast_pct": round(100 * sum(1 for r in rows if r["any_blast"]) / len(rows), 1),
            "death_pct": round(100 * sum(1 for r in rows if r["died"]) / len(rows), 1),
            "median_blast_turn": statistics.median(tb_turns) if tb_turns else None,
            "mean_gain": round(statistics.mean([r["gain"] for r in rows]), 1),
            "median_turns": statistics.median([r["turns"] for r in rows]),
        }

    return {
        "route_id": route["id"],
        "trio": route["trio"],
        "trigger": route["trigger"],
        "guided": _run_mode("guided"),
        "td_blind": _run_mode("td"),
    }
