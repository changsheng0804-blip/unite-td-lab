"""Agent-facing environment: the ONLY surface LLM / Agent evaluations should touch.

Leak rules (Tier 1-3):
* The agent never receives the engine object, the seed, or any RNG.
* ``preview`` runs on a sealed clone: it settles merges deterministically and
  raises instead of drawing a future piece.
* In-process wrappers cannot truly hide Python attributes. For Tier 3 (agents that
  can run code), run the env in a separate process via ``engine/env_server.py``
  and give the agent only the pipe.
"""

from __future__ import annotations

from typing import Any, Optional

from .coords import to_label
from .core import UniteEngine
from .models import Action, StepResult
from .renderer import format_step_trace, render_board_ascii, render_observation


def parse_action(text: str) -> Action:
    """Parse 'reroll' | 'C3' | 'place(C3)' | 'C3 D3' | 'place_pair(C3, D3)'."""
    raw = text.strip()
    low = raw.lower()
    if low in ("r", "reroll", "reroll()"):
        return Action.reroll()
    cleaned = low.replace("place_pair(", "").replace("place(", "").replace(")", "").replace(",", " ")
    tokens = [t for t in cleaned.split() if t]
    if len(tokens) == 1:
        return Action.place(tokens[0])
    if len(tokens) == 2:
        return Action.place_pair(tokens[0], tokens[1])
    raise ValueError(f"无法解析动作: {text!r}")


class UniteEnv:
    """Seed-free, RNG-free facade over UniteEngine."""

    __slots__ = ("_engine", "_last", "preview_budget_per_turn", "_previews_this_turn", "_preview_turn_key")

    def __init__(
        self,
        seed: Optional[int] = None,
        initial_rerolls: int = 3,
        preview_budget_per_turn: Optional[int] = None,
    ) -> None:
        self._engine = UniteEngine(seed=seed, initial_rerolls=initial_rerolls, record_history=True)
        self._last: Optional[StepResult] = None
        self.preview_budget_per_turn = preview_budget_per_turn
        self._previews_this_turn = 0
        self._preview_turn_key = (0, 0)

    # ---- observation -------------------------------------------------
    def observe(self) -> str:
        return render_observation(self._engine, self._last)

    def state(self) -> dict[str, Any]:
        """Public state with the seed and RNG removed."""
        d = self._engine.to_state_dict()
        d.pop("seed", None)
        return d

    @property
    def done(self) -> bool:
        return self._engine.game_over

    @property
    def score(self) -> int:
        return self._engine.score

    def legal_actions(self) -> list[str]:
        return [a.format() for a in self._engine.legal_actions(include_reroll=True)]

    # ---- acting ------------------------------------------------------
    def step(self, action: str | Action) -> str:
        """Apply an action; returns the closed-loop trace (or a correction message)."""
        try:
            act = parse_action(action) if isinstance(action, str) else action
        except ValueError as exc:
            self._engine.stats.invalid_attempts += 1
            return f"[非法动作拦截] (PARSE_ERROR) {exc}"
        res = self._engine.step(act)
        self._last = res
        return format_step_trace(res)

    def preview(self, action: str | Action) -> str:
        """Deterministic one-step what-if on the current piece. No future-piece information."""
        key = (self._engine.turn, self._engine.turn_rerolls)
        if key != self._preview_turn_key:
            self._preview_turn_key = key
            self._previews_this_turn = 0
        if self.preview_budget_per_turn is not None and self._previews_this_turn >= self.preview_budget_per_turn:
            return f"[预演预算已用完] 本回合最多 {self.preview_budget_per_turn} 次。"
        act = parse_action(action) if isinstance(action, str) else action
        if act.kind == "reroll":
            return "[预演拒绝] reroll 的结果是随机的，不能预演。"
        self._previews_this_turn += 1
        sim, res = self._engine.preview_action(act)
        if not res.ok:
            return format_step_trace(res)
        return format_step_trace(res) + "\n" + render_board_ascii(sim)

    def stats(self) -> dict[str, Any]:
        return self._engine.stats.to_dict()


__all__ = ["UniteEnv", "parse_action", "to_label"]
