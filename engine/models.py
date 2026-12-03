"""Data models for pieces, actions, step results, and game statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from .coords import coerce_pos, to_label

PieceKind = Literal["single", "double"]
ActionKind = Literal["place_single", "place_pair", "reroll"]


@dataclass(frozen=True)
class Piece:
    """Represents a spawnable single or double tile indicator."""

    kind: PieceKind
    num1: int
    num2: Optional[int] = None
    direction: int = 0  # 0=horizontal, 1=vertical (matches original engine)

    def to_dict(self) -> dict[str, Any]:
        """Serialize piece to a JSON-friendly dictionary."""
        return {
            "kind": self.kind,
            "num1": self.num1,
            "num2": self.num2 if self.kind == "double" else None,
            "direction": self.direction if self.kind == "double" else 0,
        }

    def describe(self) -> str:
        """Return a human/LLM-readable summary of the current piece."""
        if self.kind == "single":
            return f"单块 [{self.num1}]"
        return f"双块 [{self.num1}, {self.num2}]（两格可放在任意一对上下或左右相邻的空位）"


@dataclass(frozen=True)
class Action:
    """Represents a player or agent action in concrete A1-E5 board space."""

    kind: ActionKind
    first: Optional[tuple[int, int]] = None
    second: Optional[tuple[int, int]] = None

    @classmethod
    def place(cls, cell: str | tuple[int, int]) -> Action:
        """Create a single-tile placement action."""
        return cls(kind="place_single", first=coerce_pos(cell))

    @classmethod
    def place_pair(
        cls,
        first: str | tuple[int, int],
        second: str | tuple[int, int],
    ) -> Action:
        """Create a double-tile placement action binding num1->first, num2->second."""
        return cls(kind="place_pair", first=coerce_pos(first), second=coerce_pos(second))

    @classmethod
    def reroll(cls) -> Action:
        """Create a reroll action consuming one reroll chip."""
        return cls(kind="reroll")

    def format(self) -> str:
        """Format action in canonical human/LLM-friendly notation."""
        if self.kind == "reroll":
            return "reroll()"
        if self.kind == "place_single" and self.first is not None:
            return f"place({to_label(*self.first)})"
        if self.kind == "place_pair" and self.first is not None and self.second is not None:
            return f"place_pair({to_label(*self.first)}, {to_label(*self.second)})"
        return f"Action({self.kind!r}, {self.first!r}, {self.second!r})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize action to a JSON-friendly dictionary."""
        return {
            "kind": self.kind,
            "first": to_label(*self.first) if self.first is not None else None,
            "second": to_label(*self.second) if self.second is not None else None,
        }


@dataclass
class StepResult:
    """Closed-loop outcome returned after executing one action."""

    ok: bool
    action: Action
    score_delta: int
    total_score: int
    events: list[dict[str, Any]]
    game_over: bool
    turn: int
    rerolls_left: int
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize step result to a JSON-friendly dictionary."""
        return {
            "ok": self.ok,
            "action": self.action.to_dict(),
            "score_delta": self.score_delta,
            "total_score": self.total_score,
            "events": self.events,
            "game_over": self.game_over,
            "turn": self.turn,
            "rerolls_left": self.rerolls_left,
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


@dataclass
class GameStats:
    """Detailed diagnostic statistics collected over a single game."""

    turns: int = 0
    rerolls_used: int = 0
    rerolls_left: int = 3
    rerolls_used_open_board: int = 0  # reroll spent while empty >= OPEN_BOARD_EMPTY (13)
    rerolls_used_with_adjacent_empty: int = 0
    rerolls_used_on_island: int = 0
    invalid_attempts: int = 0
    total_cells_placed: int = 0
    total_merges: int = 0
    chain_merges: int = 0
    max_chain_in_turn: int = 0
    merges_by_num: dict[int, int] = field(
        default_factory=lambda: {i: 0 for i in range(1, 8)}
    )
    star_merges: int = 0
    star_blast_cells_cleared: int = 0
    star_total_cells_removed: int = 0
    forced_single_spawns: int = 0
    max_tile_reached: int = 0
    max_score_in_turn: int = 0

    def copy(self) -> GameStats:
        """Return an independent deep copy of the statistics."""
        return GameStats(
            turns=self.turns,
            rerolls_used=self.rerolls_used,
            rerolls_left=self.rerolls_left,
            rerolls_used_open_board=self.rerolls_used_open_board,
            rerolls_used_with_adjacent_empty=self.rerolls_used_with_adjacent_empty,
            rerolls_used_on_island=self.rerolls_used_on_island,
            invalid_attempts=self.invalid_attempts,
            total_cells_placed=self.total_cells_placed,
            total_merges=self.total_merges,
            chain_merges=self.chain_merges,
            max_chain_in_turn=self.max_chain_in_turn,
            merges_by_num=dict(self.merges_by_num),
            star_merges=self.star_merges,
            star_blast_cells_cleared=self.star_blast_cells_cleared,
            star_total_cells_removed=self.star_total_cells_removed,
            forced_single_spawns=self.forced_single_spawns,
            max_tile_reached=self.max_tile_reached,
            max_score_in_turn=self.max_score_in_turn,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize stats to a JSON-friendly dictionary."""
        return {
            "turns": self.turns,
            "rerolls_used": self.rerolls_used,
            "rerolls_left": self.rerolls_left,
            "rerolls_used_open_board": self.rerolls_used_open_board,
            "rerolls_used_with_adjacent_empty": self.rerolls_used_with_adjacent_empty,
            "rerolls_used_on_island": self.rerolls_used_on_island,
            "invalid_attempts": self.invalid_attempts,
            "total_cells_placed": self.total_cells_placed,
            "total_merges": self.total_merges,
            "chain_merges": self.chain_merges,
            "max_chain_in_turn": self.max_chain_in_turn,
            "merges_by_num": dict(self.merges_by_num),
            "star_merges": self.star_merges,
            "star_blast_cells_cleared": self.star_blast_cells_cleared,
            "star_total_cells_removed": self.star_total_cells_removed,
            "forced_single_spawns": self.forced_single_spawns,
            "max_tile_reached": self.max_tile_reached,
            "max_score_in_turn": self.max_score_in_turn,
        }
