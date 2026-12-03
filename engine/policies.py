"""Tier 0 algorithmic baseline policies for UNITE!"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from .coords import BOARD_SIZE, area3x3, neighbors4
from .core import STAR_NUM, UniteEngine
from .models import Action


class Policy(ABC):
    """Unified policy interface for plugging algorithms or agents into UniteEngine."""

    name: str = "BasePolicy"

    def reset(self) -> None:
        """Reset any per-game state before starting a new episode."""

    @abstractmethod
    def select_action(self, engine: UniteEngine) -> Action:
        """Choose a legal action for the given engine state."""


class RandomPolicy(Policy):
    """Uniform random legal placement baseline (optional random reroll)."""

    def __init__(self, seed: int = 0, reroll_prob: float = 0.0) -> None:
        self.base_seed = seed
        self.reroll_prob = reroll_prob
        self.rng = random.Random(seed)
        self.name = "Random" if reroll_prob == 0.0 else f"Random(p={reroll_prob:.2f})"

    def reset(self) -> None:
        self.rng = random.Random(self.base_seed)

    def select_action(self, engine: UniteEngine) -> Action:
        placements = engine.legal_actions(include_reroll=False)
        if self.reroll_prob > 0.0 and engine.rerolls_left > 0 and self.rng.random() < self.reroll_prob:
            return Action.reroll()
        return self.rng.choice(placements)


class GreedyScorePolicy(Policy):
    """Single-step greedy baseline maximizing immediate merge score, then free space."""

    name = "GreedyScore"

    def select_action(self, engine: UniteEngine) -> Action:
        placements = engine.legal_actions(include_reroll=False)
        best_action = placements[0]
        best_key: tuple[int, int, float] = (-1, -1, -999.0)

        for action in placements:
            sim, res = engine.preview_action(action)
            empty_after = sim.empty_count()
            assert action.first is not None
            dist_center = abs(action.first[0] - 2) + abs(action.first[1] - 2)
            key = (res.score_delta, empty_after, -float(dist_center))
            if key > best_key:
                best_key = key
                best_action = action

        return best_action


def _evaluate_board_health(engine: UniteEngine) -> float:
    """Evaluate afterstate structural health based on UNITE! mechanics."""
    grid = engine.grid
    empty = engine.empty_count()
    if empty == 0:
        return -100000.0

    adj_empty = len(engine.adjacent_empty_pairs())

    # Strong survival weight on empty space + adjacent empty flexibility
    score = empty * 38.0 + adj_empty * 3.5
    if empty <= 6:
        score -= (7 - empty) * (7 - empty) * 22.0

    open_same_pairs = 0
    dead_same_pairs = 0
    two_step_bridges = 0  # empty cell adjacent to >=2 tiles of the same value!
    ladder_links = 0.0
    frag_penalty = 0.0
    tile_value_score = 0.0
    center_gravity = 0.0

    # Track coordinates by value to reward compact clustering instead of corner scattering
    positions_by_val: dict[int, list[tuple[int, int]]] = {v: [] for v in range(1, STAR_NUM + 1)}

    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            v = grid[y][x]
            if v == 0:
                # Check if this empty cell can immediately complete a 3-merge for any number
                nb_vals: dict[int, int] = {}
                for nx, ny in neighbors4(x, y):
                    nv = grid[ny][nx]
                    if nv != 0:
                        nb_vals[nv] = nb_vals.get(nv, 0) + 1
                for nv, cnt in nb_vals.items():
                    if cnt >= 2:
                        two_step_bridges += 1 + nv * 0.4
                continue

            positions_by_val[v].append((x, y))

            # High tiles carry latent merge & star-progression value
            tile_value_score += (v * v) * 2.5

            dist_c = abs(x - 2) + abs(y - 2)
            # Keep high tiles (5, 6, Star) near center so 3x3 blast covers maximum cells
            if v >= 5:
                center_gravity += (4 - dist_c) * (v - 4) * 2.0

            nbs = neighbors4(x, y)
            empty_nb = sum(1 for nx, ny in nbs if grid[ny][nx] == 0)
            has_same = False
            has_ladder = False

            for nx, ny in nbs:
                nv = grid[ny][nx]
                if nv == 0:
                    continue
                if nv == v:
                    has_same = True
                    if (nx > x) or (ny > y):
                        nb_empty = empty_nb + sum(1 for mx, my in neighbors4(nx, ny) if grid[my][mx] == 0)
                        if nb_empty > 0:
                            open_same_pairs += 1
                        else:
                            dead_same_pairs += 1
                elif abs(nv - v) == 1 and v < STAR_NUM and nv < STAR_NUM:
                    has_ladder = True
                    if (nx > x) or (ny > y):
                        hi = max(v, nv)
                        ladder_links += 1.0 + hi * 0.7

            if not has_same and not has_ladder:
                frag_penalty += 3.0 + (6.0 if empty_nb == 0 else 0.0)

            if v == STAR_NUM:
                occ_around = sum(1 for ax, ay in area3x3(x, y) if grid[ay][ax] != 0) - 1
                score += occ_around * 4.5

    # Reward keeping identical values close together (reduces fragmentation across board)
    cluster_bonus = 0.0
    for v, pts in positions_by_val.items():
        if len(pts) >= 2:
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d = abs(pts[i][0] - pts[j][0]) + abs(pts[i][1] - pts[j][1])
                    if d <= 2:
                        cluster_bonus += (3 - d) * (1.2 + v * 0.3)

    score += open_same_pairs * 12.0
    score -= dead_same_pairs * 6.0
    score += two_step_bridges * 9.0
    score += ladder_links * 5.0
    score += tile_value_score
    score += center_gravity
    score += cluster_bonus
    score -= frag_penalty
    return score


class HeuristicAfterstatePolicy(Policy):
    """Domain-informed System-1 afterstate heuristic with optional strategic reroll."""

    def __init__(self, use_reroll: bool = True) -> None:
        self.use_reroll = use_reroll
        self.name = "Heuristic(3-Rerolls)" if use_reroll else "Heuristic(No-Reroll)"

    def _score_afterstate(self, sim: UniteEngine, score_delta: int) -> float:
        health = _evaluate_board_health(sim)
        return health + score_delta * 6.0

    def select_action(self, engine: UniteEngine) -> Action:
        placements = engine.legal_actions(include_reroll=False)
        best_action = placements[0]
        best_val = -1e18
        best_sim: UniteEngine | None = None
        best_delta = 0

        for action in placements:
            sim, res = engine.preview_action(action)
            val = self._score_afterstate(sim, res.score_delta)
            if val > best_val:
                best_val = val
                best_action = action
                best_sim = sim
                best_delta = res.score_delta

        if not self.use_reroll or engine.rerolls_left <= 0 or best_sim is None:
            return best_action

        # Strategic reroll rules:
        # 1. Never burn chips on an open early board (empty >= 11).
        empty_now = engine.empty_count()
        if empty_now >= 11:
            return best_action

        # 2. If the best placement triggers a merge or leaves ample space, keep chips in reserve.
        empty_after = best_sim.empty_count()
        if best_delta > 0 and empty_after >= 5:
            return best_action

        # 3. Critical survival / high-leverage window:
        cur_health = _evaluate_board_health(engine)
        health_drop = cur_health - best_val
        is_double = engine.current_piece is not None and engine.current_piece.kind == "double"

        if empty_after <= 2 and best_delta == 0:
            return Action.reroll()
        if empty_now <= 6 and best_delta == 0 and engine.has_adjacent_empty_pair():
            return Action.reroll()
        if is_double and empty_now <= 8 and best_delta == 0 and health_drop > 65.0:
            return Action.reroll()

        return best_action
