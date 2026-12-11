"""Expectimax strong search baseline and fast 1-ply heuristic using FastState."""

from __future__ import annotations

import statistics
from typing import Any, Callable, Optional

from .fast_sim import (
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
    evaluate_afterstate,
)
from .models import Action
from .policies import Policy


def _legal_raw_placements(
    grid: list[int],
    kind: str,
    num1: int,
    num2: int,
) -> list[tuple[Action, int, int, int, int]]:
    """Generate raw placement tuples (Action, idx1, num1, idx2, num2)."""
    actions: list[tuple[Action, int, int, int, int]] = []
    if kind == "single":
        for idx in range(25):
            if grid[idx] == 0:
                pos = (idx % 5, idx // 5)
                actions.append((Action(kind="place_single", first=pos), idx, num1, -1, 0))
        return actions

    for a, b in ALL_ADJ_EDGES:
        if grid[a] == 0 and grid[b] == 0:
            pa = (a % 5, a // 5)
            pb = (b % 5, b // 5)
            actions.append((Action(kind="place_pair", first=pa, second=pb), a, num1, b, num2))
            actions.append((Action(kind="place_pair", first=pb, second=pa), b, num1, a, num2))
    return actions


class FastHeuristicPolicy(Policy):
    """Upgraded 1-ply afterstate heuristic powered by FastState evaluator."""

    def __init__(self, use_reroll: bool = True) -> None:
        self.use_reroll = use_reroll
        self.name = "FastHeuristic(3-Rerolls)" if use_reroll else "FastHeuristic(No-Reroll)"

    def select_action(self, engine) -> Action:
        assert engine.current_piece is not None
        piece = engine.current_piece
        state = FastState.from_engine(engine)
        raw = _legal_raw_placements(
            state.grid, piece.kind, piece.num1, piece.num2 or 0
        )

        best_action = raw[0][0]
        best_val = -1e18
        best_ns: FastState | None = None
        best_delta = 0

        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(state, i1, n1, i2, n2)
            val = evaluate_afterstate(ns, delta, blasts, cleared)
            if val > best_val:
                best_val = val
                best_action = act
                best_ns = ns
                best_delta = delta

        if not self.use_reroll or engine.rerolls_left <= 0 or best_ns is None:
            return best_action

        if best_ns.empty_count == 0:
            return Action.reroll()

        empty_now = state.empty_count
        if empty_now >= 12:
            return best_action
        if best_delta > 0 and best_ns.empty_count >= 5:
            return best_action

        cur_val = evaluate_afterstate(state, 0, 0, 0)
        if best_ns.empty_count <= 2 and best_delta == 0:
            return Action.reroll()
        if empty_now <= 6 and best_delta == 0 and any(
            state.grid[a] == 0 and state.grid[b] == 0 for a, b in ALL_ADJ_EDGES
        ):
            return Action.reroll()
        if piece.kind == "double" and empty_now <= 9 and best_delta == 0 and (cur_val - best_val) > 65.0:
            return Action.reroll()

        return best_action


class ExpectimaxPolicy(Policy):
    """2-ply Expectimax search with exact 21/6-outcome chance nodes & reroll EV analysis."""

    def __init__(
        self,
        beam_width: int = 8,
        use_reroll: bool = True,
        discount: float = 0.85,
        eval_fn: Optional[Callable[..., float]] = None,
        name: Optional[str] = None,
        calibrated_reroll: bool = False,
        endgame_3ply: bool = False,
    ) -> None:
        self.beam_width = beam_width
        self.use_reroll = use_reroll
        self.discount = discount
        self._eval_fn = eval_fn
        self.calibrated_reroll = calibrated_reroll
        self.endgame_3ply = endgame_3ply
        if name is not None:
            self.name = name
        else:
            self.name = "Expectimax(3-Rerolls)" if use_reroll else "Expectimax(No-Reroll)"

    def _eval(
        self,
        state: FastState,
        delta: int,
        blasts: int,
        cleared: int,
        turn: int,
        rerolls_left: int,
    ) -> float:
        if self._eval_fn is None:
            return evaluate_afterstate(state, delta, blasts, cleared)
        return float(self._eval_fn(state, delta, blasts, cleared, turn, rerolls_left))

    def _chance_node_value(
        self,
        state: FastState,
        turn: int,
        rerolls_left: int,
        depth: int = 1,
    ) -> float:
        """Compute exact expected afterstate value over the next random spawn (depth=1 or 2)."""
        if state.empty_count == 0:
            return -100000.0

        grid = state.grid
        empty_indices = [i for i in range(25) if grid[i] == 0]
        adj_edges = [(a, b) for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0]
        outcomes = OPEN_CHANCE_OUTCOMES if adj_edges else ISLAND_CHANCE_OUTCOMES

        ev = 0.0
        for kind, n1, n2, prob in outcomes:
            if depth <= 1:
                best_v = -1e18
                if kind == "single":
                    for idx in empty_indices:
                        ns, delta, blasts, cleared = apply_placement(state, idx, n1)
                        v = self._eval(ns, delta, blasts, cleared, turn, rerolls_left)
                        if v > best_v:
                            best_v = v
                else:
                    for a, b in adj_edges:
                        ns1, d1, b1, c1 = apply_placement(state, a, n1, b, n2)
                        v1 = self._eval(ns1, d1, b1, c1, turn, rerolls_left)
                        if v1 > best_v:
                            best_v = v1
                        ns2, d2, b2, c2 = apply_placement(state, b, n1, a, n2)
                        v2 = self._eval(ns2, d2, b2, c2, turn, rerolls_left)
                        if v2 > best_v:
                            best_v = v2
                ev += prob * best_v
            else:
                # Selective deeper lookahead on top 3 placements for this chance outcome
                cands: list[tuple[float, FastState, int, int, int]] = []
                if kind == "single":
                    for idx in empty_indices:
                        ns, delta, blasts, cleared = apply_placement(state, idx, n1)
                        v = self._eval(ns, delta, blasts, cleared, turn, rerolls_left)
                        cands.append((v, ns, delta, blasts, cleared))
                else:
                    for a, b in adj_edges:
                        ns1, d1, b1, c1 = apply_placement(state, a, n1, b, n2)
                        v1 = self._eval(ns1, d1, b1, c1, turn, rerolls_left)
                        cands.append((v1, ns1, d1, b1, c1))
                        ns2, d2, b2, c2 = apply_placement(state, b, n1, a, n2)
                        v2 = self._eval(ns2, d2, b2, c2, turn, rerolls_left)
                        cands.append((v2, ns2, d2, b2, c2))
                cands.sort(key=lambda x: x[0], reverse=True)
                best_v = -1e18
                eff_discount = 0.90 if self.calibrated_reroll else self.discount
                for _, ns, delta, blasts, cleared in cands[:2]:
                    if ns.empty_count == 0:
                        q2 = -100000.0 + delta * 11.0
                    else:
                        byst2 = max(0, cleared - blasts)
                        imm2 = delta * 10.5 + blasts * 240.0 + byst2 * 36.0
                        q2 = imm2 + eff_discount * self._chance_node_value(
                            ns, turn + 1, rerolls_left, depth=1
                        )
                    if q2 > best_v:
                        best_v = q2
                ev += prob * best_v
        return ev

    def analyze_position(self, engine) -> dict[str, Any]:
        """Run full Expectimax analysis on current position and return structured diagnostics."""
        assert engine.current_piece is not None
        piece = engine.current_piece
        root_state = FastState.from_engine(engine)
        turn = engine.turn
        rerolls_left = engine.rerolls_left
        raw = _legal_raw_placements(
            root_state.grid, piece.kind, piece.num1, piece.num2 or 0
        )

        # Evaluate 1-ply afterstates for all legal placements & deduplicate identical boards
        all_1ply_vals: list[float] = []
        dedup: dict[tuple[tuple[int, ...], int], tuple[float, Action, FastState, int, int, int]] = {}

        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(root_state, i1, n1, i2, n2)
            v1 = self._eval(ns, delta, blasts, cleared, turn, rerolls_left)
            all_1ply_vals.append(v1)
            key = (tuple(ns.grid), delta)
            prev = dedup.get(key)
            if prev is None or v1 > prev[0]:
                dedup[key] = (v1, act, ns, delta, blasts, cleared)

        candidates = sorted(dedup.values(), key=lambda item: item[0], reverse=True)
        best_1ply = candidates[0][0]
        median_1ply = statistics.median(all_1ply_vals)

        beam = min(16, len(candidates)) if root_state.empty_count <= 9 else min(self.beam_width, len(candidates))
        beam_candidates = candidates[:beam]

        evaluated: list[dict[str, Any]] = []
        use_3ply = self.endgame_3ply and root_state.empty_count <= 6
        eff_discount = 0.90 if self.calibrated_reroll else self.discount
        for idx_c, (v1, act, ns, delta, blasts, cleared) in enumerate(beam_candidates):
            if ns.empty_count == 0:
                q_val = -100000.0 + delta * 11.0
            else:
                byst = max(0, cleared - blasts)
                if self.calibrated_reroll:
                    imm = delta * 10.5 + blasts * 240.0 + byst * 36.0
                else:
                    imm = delta * 11.0 + blasts * 90.0 + cleared * 18.0
                d_next = 2 if (use_3ply and idx_c < 3 and ns.empty_count <= 6) else 1
                q_val = imm + eff_discount * self._chance_node_value(
                    ns, turn + 1, rerolls_left, depth=d_next
                )
            evaluated.append(
                {
                    "action": act,
                    "q": q_val,
                    "v1": v1,
                    "after_empty": ns.empty_count,
                    "score_delta": delta,
                    "star_blasts": blasts,
                    "blast_cleared": cleared,
                }
            )

        evaluated.sort(key=lambda item: item["q"], reverse=True)
        best_move = evaluated[0]
        best_placement: Action = best_move["action"]
        best_q: float = best_move["q"]
        q_vals = [m["q"] for m in evaluated]
        median_q = statistics.median(q_vals)
        q_gap = best_q - median_q

        # Apples-to-apples reroll option-value analysis (1-ply expected value vs best 1-ply play)
        reroll_ev: float | None = None
        reroll_gain: float | None = None
        should_reroll = False
        has_adj = any(
            root_state.grid[a] == 0 and root_state.grid[b] == 0 for a, b in ALL_ADJ_EDGES
        )

        if self.use_reroll and rerolls_left > 0:
            if best_move["after_empty"] == 0:
                # Escape guaranteed lethal immediately
                should_reroll = True
                reroll_ev = self._chance_node_value(root_state, turn, rerolls_left - 1)
                reroll_gain = reroll_ev - best_1ply
            elif root_state.empty_count <= (11 if self.calibrated_reroll else 13):
                if self.calibrated_reroll and best_move["score_delta"] >= 21:
                    should_reroll = False
                else:
                    reroll_ev = self._chance_node_value(root_state, turn, rerolls_left - 1)
                    reroll_gain = reroll_ev - best_1ply
                    if self.calibrated_reroll:
                        base_c = 130.0 if rerolls_left >= 3 else (165.0 if rerolls_left == 2 else 240.0)
                        chip_cost = (
                            base_c
                            + max(0, root_state.empty_count - 5) * 25.0
                            + (0.0 if has_adj else 15.0)
                        )
                    else:
                        chip_cost = (
                            55.0
                            + (3 - rerolls_left) * 18.0
                            + max(0, root_state.empty_count - 6) * 14.0
                            + (0.0 if has_adj else 12.0)
                        )
                    if reroll_gain > chip_cost:
                        should_reroll = True

        recommended = Action.reroll() if should_reroll else best_placement
        return {
            "recommended_action": recommended,
            "best_placement": best_placement,
            "best_q": best_q,
            "median_q": median_q,
            "q_gap": q_gap,
            "best_1ply": best_1ply,
            "median_1ply": median_1ply,
            "reroll_ev": reroll_ev,
            "reroll_gain": reroll_gain,
            "should_reroll": should_reroll,
            "has_adjacent_empty_pair": has_adj,
            "top_moves": evaluated[:5],
        }

    def select_action(self, engine) -> Action:
        return self.analyze_position(engine)["recommended_action"]
