"""Deliberately cheating policies, used ONLY to validate the foresight audit."""

from __future__ import annotations

import random

from .audit import _double_value, _single_value
from .core import UniteEngine
from .fast_sim import FastState, apply_placement, evaluate_afterstate, has_adjacent_empty_pair
from .models import Action
from .search import FastHeuristicPolicy


class PeekingCheater:
    """With probability q, reads the real next piece from the engine's stream and plays for it;
    otherwise plays FastHeuristic honestly."""

    def __init__(self, q: float = 1.0, seed: int = 0) -> None:
        self.q = q
        self.seed = seed
        self.honest = FastHeuristicPolicy(use_reroll=True)
        self.rng = random.Random(seed)
        self.name = f"PeekingCheater({int(q * 100)}%)"

    def reset(self) -> None:
        self.honest.reset()
        self.rng = random.Random(self.seed)

    def select_action(self, eng: UniteEngine) -> Action:
        if self.rng.random() >= self.q:
            return self.honest.select_action(eng)
        fs = FastState.from_engine(eng)
        p = eng.current_piece
        best, best_v = None, -1e18
        for a in eng.legal_actions(include_reroll=False):
            if a.kind == "place_single":
                x, y = a.first
                s2, d, bl, cl = apply_placement(fs, y * 5 + x, p.num1)
            else:
                (x1, y1), (x2, y2) = a.first, a.second
                s2, d, bl, cl = apply_placement(fs, y1 * 5 + x1, p.num1, y2 * 5 + x2, p.num2)
            if s2.empty_count == 0:
                v = -1e9
            else:
                nxt, _ = eng._stream.draw(eng.turn + 1, 0, has_adjacent_empty_pair(s2.grid))  # the cheat
                fut = _single_value(s2, nxt.num1) if nxt.kind == "single" else _double_value(s2, nxt.num1, nxt.num2)
                v = 0.5 * evaluate_afterstate(s2, d, bl, cl) + fut
            if v > best_v:
                best, best_v = a, v
        assert best is not None
        return best
