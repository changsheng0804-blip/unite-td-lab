"""多路探路的棋手策略。

统一框架（2 步搜索，与原项目 Python Expectimax 的 1 层机会节点同构）：
根候选先按叶子打分排序取 beam → 对每个候选枚举下一张牌的全部可能（21/6 种）
→ 每种可能取最佳应答的叶子分 → 聚合（平均，或风险调整）选根步。
区别只在路线配置：叶子函数、beam 选法、聚合方式、重抽规则各改一处。

另有 LearnedPolicy：1 步贪心 + 自学线性价值（路线 R6）。
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
    count_adjacent_empty_pairs,
)
from engine.models import Action
from engine.search import _legal_raw_placements

from .features import connectivity_stats, extract_features, leaf_base, leaf_conn, leaf_dedup

TERMINAL_CLIP = -2000.0
DISCOUNT = 0.85


def _clip(v):
    return TERMINAL_CLIP if v <= -100000.0 else v


def _leaf_fn(kind):
    if kind == "base":
        return leaf_base
    if kind == "dedup":
        return leaf_dedup
    # 第一轮旧名别名锁定：第一轮运行时 conn1=1.0、conn2=2.2（显式 lambda），
    # 后改通用解析后必须保持一致，否则旧配方不可复现。
    _alias = {"conn1": 1.0, "conn2": 2.2}
    if kind in _alias:
        s = _alias[kind]
        return lambda st, d, b, c, s=s: leaf_conn(st, d, b, c, s)
    if kind.startswith("conn") and kind[4:].isdigit():
        strength = float(kind[4:]) / 10.0  # conn05=0.5, conn10=1.0, conn15=1.5, conn32=3.2
        return lambda st, d, b, c, s=strength: leaf_conn(st, d, b, c, s)
    if kind == "conn_iso":
        def _conn_iso(st, d, b, c):
            v = leaf_base(st, d, b, c)
            if st.empty_count == 0:
                return v
            _largest, _ncomp, size1, _e = connectivity_stats(st.grid)
            return v - 30.0 * size1
        return _conn_iso
    if kind == "conn_share":
        def _conn_share(st, d, b, c):
            v = leaf_base(st, d, b, c)
            if st.empty_count == 0:
                return v
            largest, ncomp, _s1, _e = connectivity_stats(st.grid)
            return v + 60.0 * (largest / max(st.empty_count, 1)) - 15.0 * (ncomp - 1)
        return _conn_share
    if kind.startswith("variant:"):
        from muse_ember_test.explore.directions import DIRECTIONS as _DIRS
        from muse_ember_test.variants import _score as _variant_score
        _params = _DIRS[kind.split(":", 1)[1]]["params"]
        return lambda st, d, b, c, _p=_params: _variant_score(st, d, b, c, _p)
    if kind == "learned2":
        _lp = LearnedPolicy(str(Path(__file__).resolve().parent / "results" / "learned_weights_v2.json"))
        def _learned_leaf(st, d, b, c):
            if st.empty_count == 0:
                return -100000.0
            return d * 1.0 + _lp._predict_future(st)
        return _learned_leaf
    raise ValueError(kind)


def _outcomes(grid):
    has_adj = any(grid[a] == 0 and grid[b] == 0 for a, b in ALL_ADJ_EDGES)
    return OPEN_CHANCE_OUTCOMES if has_adj else ISLAND_CHANCE_OUTCOMES


def _best_reply(state, outcome, leaf):
    """对给定的下一张牌，返回 (最佳叶子分, 是否死局, 是否星爆)。"""
    kind, n1, n2, _prob = outcome
    best_v, best_dead, best_blast = -1e18, True, False
    if kind == "single":
        for idx in range(25):
            if state.grid[idx] != 0:
                continue
            ns, d, b, c = apply_placement(state, idx, n1)
            v = leaf(ns, d, b, c)
            if v > best_v:
                best_v, best_dead, best_blast = v, ns.empty_count == 0, b >= 1
    else:
        for a, bb in ALL_ADJ_EDGES:
            if state.grid[a] != 0 or state.grid[bb] != 0:
                continue
            for (i1, v1, i2, v2) in ((a, n1, bb, n2), (bb, n1, a, n2)):
                ns, d, b, c = apply_placement(state, i1, v1, i2, v2)
                v = leaf(ns, d, b, c)
                if v > best_v:
                    best_v, best_dead, best_blast = v, ns.empty_count == 0, b >= 1
    return _clip(best_v), best_dead, best_blast


def _outcome_dist(state, leaf):
    """在 state 上枚举下一张牌全部可能，返回 [(概率, 最佳叶子分, 死?, 星爆?), ...]。"""
    dist = []
    for oc in _outcomes(state.grid):
        v, dead, blast = _best_reply(state, oc, leaf)
        dist.append((oc[3], v, dead, blast))
    return dist


def _aggregate(dist_q, risk_lambda):
    """dist_q: [(概率, q值)]。返回均值，或风险调整值（均值 − λ×(均值−最差20%均值)）。"""
    mean = sum(p * q for p, q in dist_q)
    if risk_lambda <= 0:
        return mean
    ordered = sorted(dist_q, key=lambda t: t[1])
    acc, wsum, vsum = 0.0, 0.0, 0.0
    for p, q in ordered:
        take = min(p, 0.20 - acc)
        if take <= 0:
            break
        wsum += take
        vsum += take * q
        acc += take
    downside = vsum / wsum if wsum else mean
    return mean - risk_lambda * (mean - downside)


class RoutePolicy:
    def __init__(self, leaf="base", risk_lambda=0.0, beam="pure", reroll="standard",
                 risk_mode="tail", death_lambda=0.0):
        self.leaf = _leaf_fn(leaf)
        self.risk_lambda = risk_lambda
        self.risk_mode = risk_mode
        self.death_lambda = death_lambda
        self.beam = beam
        self.reroll_mode = reroll
        self.name = f"route(leaf={leaf},risk={risk_lambda}/{risk_mode},beam={beam},reroll={reroll})"

    def reset(self):
        pass

    # 海选：纯打分前8，或多样性保送
    def _select_beam(self, cands):
        # cands: list of dict(v1, action, ns, delta, blasts, cleared)
        cands.sort(key=lambda c: c["v1"], reverse=True)
        if self.beam == "pure":
            return cands[:8]
        picked, seen = [], set()

        def take(c):
            if c is None:
                return
            key = id(c)
            if key not in seen and len(picked) < 8:  # beam 定额 8，与对照组一致（审查修正）
                seen.add(key)
                picked.append(c)

        for c in cands[:5]:
            take(c)
        if self.beam == "diverse2":
            # v2：保送名额只从打分前 8 名之外选，强制与海选冠军拉开距离
            pool = cands[8:]
            if pool:
                take(max(pool, key=lambda c: (c["ns"].empty_count, c["v1"])))
                take(max(pool, key=lambda c: (count_adjacent_empty_pairs(c["ns"].grid), c["v1"])))
                take(max(pool, key=lambda c: (sum(1 for v in c["ns"].grid if v == 7),
                                               sum(1 for v in c["ns"].grid if v == 6), c["v1"])))
                zd = [c for c in pool if c["delta"] == 0]
                if zd:
                    take(max(zd, key=lambda c: c["v1"]))
            # 定额补足：桶冠军不足时按打分序从池中补到 8（或池耗尽）
            for c in pool:
                if len(picked) >= 8:
                    break
                take(c)
            return picked
        # 保命桶：落子后空格最多
        take(max(cands, key=lambda c: (c["ns"].empty_count, c["v1"])))
        # 通畅桶：落子后相邻空格对最多
        take(max(cands, key=lambda c: (count_adjacent_empty_pairs(c["ns"].grid), c["v1"])))
        # 星桶：落子后星最多、其次6贴星最多（粗略用 7 的个数+6 的个数代替）
        take(max(cands, key=lambda c: (sum(1 for v in c["ns"].grid if v == 7),
                                       sum(1 for v in c["ns"].grid if v == 6), c["v1"])))
        # 退一步桶：即时分最低的几步里挑打分最高的（先退一步海阔天空）
        zero_delta = [c for c in cands if c["delta"] == 0]
        if zero_delta:
            take(max(zero_delta, key=lambda c: c["v1"]))
        for c in cands:
            if len(picked) >= 8:
                break
            take(c)
        return picked

    def _candidate_qdist(self, cand):
        """根候选在下一张牌各可能下的 q 值分布（带死/爆标记）。"""
        ns, delta, blasts, cleared = cand["ns"], cand["delta"], cand["blasts"], cand["cleared"]
        if ns.empty_count == 0:
            return [(1.0, -100000.0 + delta * 11.0, True, False)]
        imm = delta * 11.0 + blasts * 90.0 + cleared * 18.0
        dist = []
        for prob, v, dead, blast in _outcome_dist(ns, self.leaf):
            dist.append((prob, imm + DISCOUNT * v, dead, blast))
        return dist

    def select_action(self, engine):
        piece = engine.current_piece
        state = FastState.from_engine(engine)
        raw = _legal_raw_placements(state.grid, piece.kind, piece.num1, piece.num2 or 0)
        dedup: dict[tuple, dict] = {}
        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(state, i1, n1, i2, n2)
            v1 = self.leaf(ns, delta, blasts, cleared)
            key = (tuple(ns.grid), delta)
            if key not in dedup or v1 > dedup[key]["v1"]:
                dedup[key] = dict(v1=v1, action=act, ns=ns, delta=delta, blasts=blasts, cleared=cleared)
        cands = list(dedup.values())
        beam = self._select_beam(cands)

        best, best_score, best_dist = None, -1e18, None
        for cand in beam:
            dist = self._candidate_qdist(cand)
            if self.risk_mode == "death":
                mean_q = sum(p * q for p, q, _, _ in dist)
                death_prob = sum(p for p, _, dead, _ in dist if dead)
                score = mean_q - self.death_lambda * death_prob * 800.0
            else:
                score = _aggregate([(p, q) for p, q, _, _ in dist], self.risk_lambda)
            if score > best_score:
                best, best_score, best_dist = cand, score, dist

        if engine.rerolls_left > 0 and best is not None:
            if self.reroll_mode == "standard":
                if best["ns"].empty_count == 0:
                    return Action.reroll()
                if state.empty_count <= 11:
                    reroll_ev = sum(p * v for p, v, _, _ in _outcome_dist(state, self.leaf))
                    has_adj = any(state.grid[a] == 0 and state.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
                    chip = (130.0 if engine.rerolls_left >= 3 else (165.0 if engine.rerolls_left == 2 else 240.0)) \
                        + max(0, state.empty_count - 5) * 25.0 + (0.0 if has_adj else 15.0)
                    if reroll_ev - best["v1"] > chip:
                        return Action.reroll()
            elif self.reroll_mode.startswith("survival"):
                thresh = float(self.reroll_mode.replace("survival", "") or 0.15)
                if best["ns"].empty_count == 0:
                    return Action.reroll()
                if state.empty_count <= 11:
                    death_cur = sum(p for p, _, dead, _ in best_dist if dead)
                    rdist = _outcome_dist(state, self.leaf)
                    death_reroll = sum(p for p, _, dead, _ in rdist if dead)
                    blast_cur = sum(p for p, _, _, blast in best_dist if blast)
                    blast_reroll = sum(p for p, _, _, blast in rdist if blast)
                    if death_cur - death_reroll >= thresh or (
                            death_cur >= 0.30 and blast_reroll - blast_cur >= 0.40):
                        return Action.reroll()
        return best["action"]


class LearnedPolicy:
    """路线 R6：自学线性价值，1 步选择（delta + 预测未来得分）。"""

    def __init__(self, weights_path):
        w = json.loads(Path(weights_path).read_text(encoding="utf-8"))
        self.mean, self.std = w["mean"], w["std"]
        self.coef, self.intercept = w["coef"], w["intercept"]
        self.squares = bool(w.get("squares"))
        self.name = "route(learned1ply)"

    def reset(self):
        pass

    def _predict_future(self, state):
        feats = extract_features(state)
        zs = [((x - m) / s if s > 0 else 0.0) for x, m, s in zip(feats, self.mean, self.std)]
        if self.squares:
            zs = zs + [v * v for v in zs]
        return self.intercept + sum(c * v for c, v in zip(self.coef, zs))

    def select_action(self, engine):
        piece = engine.current_piece
        state = FastState.from_engine(engine)
        raw = _legal_raw_placements(state.grid, piece.kind, piece.num1, piece.num2 or 0)
        best_action, best_val, best_ns, best_delta = raw[0][0], -1e18, None, 0
        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(state, i1, n1, i2, n2)
            if ns.empty_count == 0:
                val = delta - 100000.0
            else:
                val = delta * 1.0 + self._predict_future(ns)
            if val > best_val:
                best_val, best_action, best_ns, best_delta = val, act, ns, delta
        # 重抽：预测未来太低且不是必死才考虑（简单规则）
        if engine.rerolls_left > 0 and best_ns is not None and best_ns.empty_count == 0:
            return Action.reroll()
        return best_action


ROUTES = {
    # 对照：纯打分海选 + 纯平均 + 标准重抽 + 原始打分表
    "C0_对照组": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="standard"),
    # R1：空格连通性进打分表（两档强度）
    "R1a_连通弱": dict(kind="expectimax", leaf="conn1", risk_lambda=0.0, beam="pure", reroll="standard"),
    "R1b_连通强": dict(kind="expectimax", leaf="conn2", risk_lambda=0.0, beam="pure", reroll="standard"),
    # R2：机会节点风险调整（看最差20%的未来）
    "R2a_避险0.7": dict(kind="expectimax", leaf="base", risk_lambda=0.7, beam="pure", reroll="standard"),
    "R2b_避险1.5": dict(kind="expectimax", leaf="base", risk_lambda=1.5, beam="pure", reroll="standard"),
    # R3：海选多样性保送
    "R3_海选保送": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="diverse", reroll="standard"),
    # R4：重抽看暴毙率差
    "R4_重抽看生死": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="survival0.15"),
    # R5：去重打分表
    "R5_打分去重": dict(kind="expectimax", leaf="dedup", risk_lambda=0.0, beam="pure", reroll="standard"),
    # R6：自学价值 1 步
    "R6_自学价值": dict(kind="learned"),
    # ---- 第二轮深化（剂量扫描 + 修正版）----
    "R1c_连通0.5": dict(kind="expectimax", leaf="conn05", risk_lambda=0.0, beam="pure", reroll="standard"),
    "R1d_连通1.0": dict(kind="expectimax", leaf="conn10", risk_lambda=0.0, beam="pure", reroll="standard"),
    "R1e_连通1.5": dict(kind="expectimax", leaf="conn15", risk_lambda=0.0, beam="pure", reroll="standard"),
    "R1f_连通3.2": dict(kind="expectimax", leaf="conn32", risk_lambda=0.0, beam="pure", reroll="standard"),
    "D1_只罚死0.5": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="standard",
                         risk_mode="death", death_lambda=0.5),
    "D2_只罚死1.0": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="standard",
                         risk_mode="death", death_lambda=1.0),
    "D3_只罚死2.0": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="standard",
                         risk_mode="death", death_lambda=2.0),
    "R3v2_保送出圈": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="diverse2", reroll="standard"),
    "R4b_生死0.10": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="survival0.10"),
    "R4c_生死0.25": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="pure", reroll="survival0.25"),
    "R6v2_强老师平方": dict(kind="learned", weights="learned_weights_v2.json"),
    # ---- 第三轮（大筛配套）：学习叶子同骨架 / 定额保送 / 连通修正形态 ----
    "L1_学习叶子": dict(kind="expectimax", leaf="learned2", risk_lambda=0.0, beam="pure", reroll="standard"),
    "R3v3_定额保送": dict(kind="expectimax", leaf="base", risk_lambda=0.0, beam="diverse2", reroll="standard"),
    "C1_连通仅孤岛": dict(kind="expectimax", leaf="conn_iso", risk_lambda=0.0, beam="pure", reroll="standard"),
    "C2_连通份额": dict(kind="expectimax", leaf="conn_share", risk_lambda=0.0, beam="pure", reroll="standard"),
    # ---- 深一层验证：1 步层幸存者移植到 2 步搜索（叶 = variants._score 参数组）----
    "V0_S09叶子": dict(kind="expectimax", leaf="variant:BASE_S09", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V1_X23精简": dict(kind="expectimax", leaf="variant:V1_X23精简", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V2_X23原样": dict(kind="expectimax", leaf="variant:X23_随机组合", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V3_F11对子28": dict(kind="expectimax", leaf="variant:F11_对子28", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V4_F06空格48": dict(kind="expectimax", leaf="variant:F06_空格48", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V5_F17中心3.5": dict(kind="expectimax", leaf="variant:F17_中心3.5", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V6_覆盖12.5": dict(kind="expectimax", leaf="variant:V6_覆盖12.5", risk_lambda=0.0, beam="pure", reroll="standard"),
    "V7_全家桶": dict(kind="expectimax", leaf="variant:V7_全家桶", risk_lambda=0.0, beam="pure", reroll="standard"),
}
