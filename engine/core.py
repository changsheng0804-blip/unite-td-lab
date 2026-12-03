"""Core deterministic UNITE! game simulation engine faithful to the original binary."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Optional

from .coords import BOARD_SIZE, area3x3, in_bounds, is_adjacent4, neighbors4, to_label
from .models import Action, GameStats, Piece, StepResult
from .rng import PieceStream, SealedStream

STAR_NUM = 7
INITIAL_TAG_COUNTER = 100
# A reroll spent while >= this many cells are empty counts as "open-board" (wasteful-tendency metric).
OPEN_BOARD_EMPTY = 13


class UniteEngine:
    """Deterministic simulation of UNITE! core gameplay mechanics."""

    def __init__(
        self,
        seed: Optional[int] = None,
        initial_rerolls: int = 3,
        record_history: bool = True,
    ) -> None:
        self.seed = seed
        self.initial_rerolls = initial_rerolls
        self.record_history = record_history
        # Counter-based stream: piece at (turn, attempt) depends only on (seed, turn, attempt).
        self._stream: PieceStream | SealedStream = PieceStream(seed)
        self.turn_rerolls: int = 0  # rerolls already spent on the current turn

        self.grid: list[list[int]] = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.tags: list[list[int]] = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.tag_counter: int = INITIAL_TAG_COUNTER
        self.score: int = 0
        self.turn: int = 0
        self.rerolls_left: int = initial_rerolls
        self.game_over: bool = False
        self.stats: GameStats = GameStats(rerolls_left=initial_rerolls)
        self.history: list[dict[str, Any]] = []

        piece, forced = self._generate_piece()
        self.current_piece: Optional[Piece] = piece
        if forced:
            self.stats.forced_single_spawns += 1

    # ------------------------------------------------------------------
    # Board queries
    # ------------------------------------------------------------------

    def empty_cells(self) -> list[tuple[int, int]]:
        """Return all empty (x, y) coordinates in column-major order."""
        cells: list[tuple[int, int]] = []
        for x in range(BOARD_SIZE):
            for y in range(BOARD_SIZE):
                if self.grid[y][x] == 0:
                    cells.append((x, y))
        return cells

    def empty_count(self) -> int:
        """Return the number of empty cells on the board."""
        return sum(1 for row in self.grid for cell in row if cell == 0)

    def adjacent_empty_pairs(self) -> list[tuple[tuple[int, int], tuple[int, int]]]:
        """Return all unordered pairs of orthogonally adjacent empty cells."""
        pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if self.grid[y][x] != 0:
                    continue
                if x + 1 < BOARD_SIZE and self.grid[y][x + 1] == 0:
                    pairs.append(((x, y), (x + 1, y)))
                if y + 1 < BOARD_SIZE and self.grid[y + 1][x] == 0:
                    pairs.append(((x, y), (x, y + 1)))
        return pairs

    def has_adjacent_empty_pair(self) -> bool:
        """Return True if at least two orthogonally adjacent cells are empty."""
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if self.grid[y][x] != 0:
                    continue
                if x + 1 < BOARD_SIZE and self.grid[y][x + 1] == 0:
                    return True
                if y + 1 < BOARD_SIZE and self.grid[y + 1][x] == 0:
                    return True
        return False

    def legal_actions(self, include_reroll: bool = True) -> list[Action]:
        """Return all legal actions for the current board and piece."""
        if self.game_over or self.current_piece is None:
            return []

        actions: list[Action] = []
        if self.current_piece.kind == "single":
            for pos in self.empty_cells():
                actions.append(Action(kind="place_single", first=pos))
        else:
            for p1, p2 in self.adjacent_empty_pairs():
                actions.append(Action(kind="place_pair", first=p1, second=p2))
                actions.append(Action(kind="place_pair", first=p2, second=p1))

        if include_reroll and self.rerolls_left > 0:
            actions.append(Action(kind="reroll"))
        return actions

    # ------------------------------------------------------------------
    # Piece spawning (exact match to 0x10000b8e8 + 0x10000cce0)
    # ------------------------------------------------------------------

    def _generate_piece(self) -> tuple[Piece, bool]:
        """Draw the piece for (turn, turn_rerolls) with the original probabilities and rules."""
        return self._stream.draw(self.turn, self.turn_rerolls, self.has_adjacent_empty_pair())

    # ------------------------------------------------------------------
    # Validation & execution
    # ------------------------------------------------------------------

    def validate_action(self, action: Action) -> tuple[bool, Optional[str], Optional[str]]:
        """Validate an action without mutating state. Returns (ok, error_code, message)."""
        if self.game_over or self.current_piece is None:
            return False, "GAME_OVER", "游戏已结束，无法继续执行动作。"

        if action.kind == "reroll":
            if self.rerolls_left <= 0:
                return False, "NO_REROLLS_LEFT", "重抽次数已用完（剩余 0 次），必须落子。"
            return True, None, None

        if self.current_piece.kind == "single":
            if action.kind != "place_single" or action.first is None:
                return (
                    False,
                    "ACTION_PIECE_MISMATCH",
                    f"当前手牌为单块 [{self.current_piece.num1}]，请使用 place(<格位>)。",
                )
            x, y = action.first
            if not in_bounds(x, y):
                return False, "OUT_OF_BOUNDS", f"坐标 ({x}, {y}) 超出 5x5 棋盘范围。"
            if self.grid[y][x] != 0:
                occ = self.grid[y][x]
                occ_str = "★" if occ == STAR_NUM else str(occ)
                return (
                    False,
                    "CELL_OCCUPIED",
                    f"格位 {to_label(x, y)} 已被 [{occ_str}] 占用，当前还有 {self.empty_count()} 个空位。",
                )
            return True, None, None

        # Current piece is double
        if action.kind != "place_pair" or action.first is None or action.second is None:
            return (
                False,
                "ACTION_PIECE_MISMATCH",
                (
                    f"当前手牌为双块 [{self.current_piece.num1}, {self.current_piece.num2}]，"
                    "请使用 place_pair(<主格>, <副格>)。"
                ),
            )

        p1, p2 = action.first, action.second
        if not in_bounds(*p1) or not in_bounds(*p2):
            return False, "OUT_OF_BOUNDS", "双块坐标超出 5x5 棋盘范围。"
        if p1 == p2:
            return False, "SAME_CELL", f"双块的两个格位不能相同（均为 {to_label(*p1)}）。"
        if not is_adjacent4(p1, p2):
            return (
                False,
                "NOT_ADJACENT",
                f"格位 {to_label(*p1)} 与 {to_label(*p2)} 不相邻（仅支持上下或左右邻接）。",
            )
        if self.grid[p1[1]][p1[0]] != 0:
            occ = self.grid[p1[1]][p1[0]]
            occ_str = "★" if occ == STAR_NUM else str(occ)
            return False, "CELL_OCCUPIED", f"主格 {to_label(*p1)} 已被 [{occ_str}] 占用。"
        if self.grid[p2[1]][p2[0]] != 0:
            occ = self.grid[p2[1]][p2[0]]
            occ_str = "★" if occ == STAR_NUM else str(occ)
            return False, "CELL_OCCUPIED", f"副格 {to_label(*p2)} 已被 [{occ_str}] 占用。"

        return True, None, None

    def step(self, action: Action, generate_next: bool = True) -> StepResult:
        """Execute one action and return a full closed-loop StepResult."""
        ok, err_code, err_msg = self.validate_action(action)
        if not ok:
            self.stats.invalid_attempts += 1
            return StepResult(
                ok=False,
                action=action,
                score_delta=0,
                total_score=self.score,
                events=[],
                game_over=self.game_over,
                turn=self.turn,
                rerolls_left=self.rerolls_left,
                error_code=err_code,
                error_message=err_msg,
            )

        assert self.current_piece is not None
        events: list[dict[str, Any]] = []

        if action.kind == "reroll":
            old_piece = self.current_piece
            had_adj = self.has_adjacent_empty_pair()
            self.rerolls_left -= 1
            self.turn_rerolls += 1
            self.stats.rerolls_used += 1
            self.stats.rerolls_left = self.rerolls_left
            if self.empty_count() >= OPEN_BOARD_EMPTY:
                self.stats.rerolls_used_open_board += 1
            if had_adj:
                self.stats.rerolls_used_with_adjacent_empty += 1
            else:
                self.stats.rerolls_used_on_island += 1

            new_piece: Optional[Piece] = None
            forced = False
            if generate_next:
                new_piece, forced = self._generate_piece()
                self.current_piece = new_piece
                if forced:
                    self.stats.forced_single_spawns += 1

            events.append(
                {
                    "type": "reroll",
                    "old_piece": old_piece.to_dict(),
                    "new_piece": new_piece.to_dict() if new_piece else None,
                    "forced_single": forced,
                    "had_adjacent_empty_pair": had_adj,
                    "rerolls_left": self.rerolls_left,
                }
            )
            result = StepResult(
                ok=True,
                action=action,
                score_delta=0,
                total_score=self.score,
                events=events,
                game_over=self.game_over,
                turn=self.turn,
                rerolls_left=self.rerolls_left,
            )
            if self.record_history:
                self.history.append(result.to_dict())
            return result

        # Placement action
        placements: list[tuple[tuple[int, int], int]]
        if action.kind == "place_single":
            assert action.first is not None
            placements = [(action.first, self.current_piece.num1)]
        else:
            assert action.first is not None and action.second is not None
            assert self.current_piece.num2 is not None
            raw = [
                (action.first, self.current_piece.num1),
                (action.second, self.current_piece.num2),
            ]
            # Exact write order from 0x10000be8c:
            # horizontal -> left-to-right (x ascending); vertical -> top-to-bottom (y ascending)
            if raw[0][0][1] == raw[1][0][1]:
                raw.sort(key=lambda item: item[0][0])
            else:
                raw.sort(key=lambda item: item[0][1])
            placements = raw

        placed_records: list[dict[str, Any]] = []
        for (px, py), num in placements:
            self.tag_counter += 1
            self.grid[py][px] = num
            self.tags[py][px] = self.tag_counter
            self.stats.total_cells_placed += 1
            if num > self.stats.max_tile_reached:
                self.stats.max_tile_reached = num
            placed_records.append(
                {
                    "cell": to_label(px, py),
                    "num": num,
                    "tag": self.tag_counter,
                }
            )

        events.append({"type": "placed", "cells": placed_records})

        score_delta, settle_events = self._settle_board()
        events.extend(settle_events)

        if score_delta > self.stats.max_score_in_turn:
            self.stats.max_score_in_turn = score_delta

        self.turn += 1
        self.turn_rerolls = 0
        self.stats.turns = self.turn

        if self.empty_count() == 0:
            self.game_over = True
            self.current_piece = None
            events.append({"type": "game_over", "final_score": self.score, "turns": self.turn})
        elif generate_next:
            new_piece, forced = self._generate_piece()
            self.current_piece = new_piece
            if forced:
                self.stats.forced_single_spawns += 1
            events.append(
                {
                    "type": "next_piece",
                    "piece": new_piece.to_dict(),
                    "forced_single": forced,
                }
            )

        result = StepResult(
            ok=True,
            action=action,
            score_delta=score_delta,
            total_score=self.score,
            events=events,
            game_over=self.game_over,
            turn=self.turn,
            rerolls_left=self.rerolls_left,
        )
        if self.record_history:
            self.history.append(result.to_dict())
        return result

    # ------------------------------------------------------------------
    # Merge & star explosion settlement (0x10000ab30, 0x10000cddc, 0x10000d31c, 0x10000dd8c)
    # ------------------------------------------------------------------

    def _find_connected_group(self, start_x: int, start_y: int) -> list[tuple[int, int]]:
        """4-directional BFS for connected tiles sharing the same value."""
        target_num = self.grid[start_y][start_x]
        if target_num == 0:
            return []

        visited = {(start_x, start_y)}
        queue = deque([(start_x, start_y)])
        group: list[tuple[int, int]] = []

        while queue:
            cx, cy = queue.popleft()
            group.append((cx, cy))
            for nx, ny in neighbors4(cx, cy):
                if (nx, ny) not in visited and self.grid[ny][nx] == target_num:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
        return group

    def _settle_board(self) -> tuple[int, list[dict[str, Any]]]:
        """Repeatedly resolve the first merge group in column-major 'x-y' order."""
        total_delta = 0
        events: list[dict[str, Any]] = []
        merges_in_turn = 0

        while True:
            merged_any = False
            # Column-major 'x-y' lexicographical order matching std::map<string, Cell*>
            for x in range(BOARD_SIZE):
                for y in range(BOARD_SIZE):
                    src_num = self.grid[y][x]
                    if src_num == 0:
                        continue
                    group = self._find_connected_group(x, y)
                    if len(group) < 3:
                        continue

                    target = max(group, key=lambda p: self.tags[p[1]][p[0]])
                    tx, ty = target
                    count = len(group)
                    delta = src_num * count
                    total_delta += delta
                    self.score += delta

                    self.stats.total_merges += 1
                    self.stats.merges_by_num[src_num] = (
                        self.stats.merges_by_num.get(src_num, 0) + 1
                    )
                    if merges_in_turn >= 1:
                        self.stats.chain_merges += 1
                    merges_in_turn += 1
                    if merges_in_turn > self.stats.max_chain_in_turn:
                        self.stats.max_chain_in_turn = merges_in_turn

                    # Clear non-target cells first
                    for gx, gy in group:
                        if (gx, gy) != target:
                            self.grid[gy][gx] = 0
                            self.tags[gy][gx] = 0

                    if src_num < STAR_NUM:
                        new_num = src_num + 1
                        self.tag_counter += 1
                        self.grid[ty][tx] = new_num
                        self.tags[ty][tx] = self.tag_counter
                        if new_num > self.stats.max_tile_reached:
                            self.stats.max_tile_reached = new_num

                        events.append(
                            {
                                "type": "merge",
                                "chain_step": merges_in_turn,
                                "source_num": src_num,
                                "new_num": new_num,
                                "cells": [to_label(gx, gy) for gx, gy in group],
                                "target": to_label(tx, ty),
                                "target_tag": self.tag_counter,
                                "score_delta": delta,
                            }
                        )
                    else:
                        # Star merge -> 3x3 explosion centered at target (no chain explosions, no bonus score)
                        self.stats.star_merges += 1
                        cleared: list[dict[str, Any]] = []
                        for bx, by in area3x3(tx, ty):
                            bnum = self.grid[by][bx]
                            if bnum != 0:
                                cleared.append({"cell": to_label(bx, by), "num": bnum})
                                self.grid[by][bx] = 0
                                self.tags[by][bx] = 0

                        self.stats.star_blast_cells_cleared += len(cleared)
                        self.stats.star_total_cells_removed += (count - 1) + len(cleared)

                        events.append(
                            {
                                "type": "explosion",
                                "chain_step": merges_in_turn,
                                "star_cells": [to_label(gx, gy) for gx, gy in group],
                                "center": to_label(tx, ty),
                                "blast_cleared": cleared,
                                "blast_cleared_count": len(cleared),
                                "total_removed_count": (count - 1) + len(cleared),
                                "score_delta": delta,
                            }
                        )

                    merged_any = True
                    break
                if merged_any:
                    break

            if not merged_any:
                break

        return total_delta, events

    # ------------------------------------------------------------------
    # Cloning, zero-leakage simulation, and serialization
    # ------------------------------------------------------------------

    def clone(self, record_history: bool = False, sealed: bool = False) -> UniteEngine:
        """Create an independent copy. ``sealed=True`` strips the seed and forbids future draws."""
        copy_eng = UniteEngine.__new__(UniteEngine)
        copy_eng.seed = None if sealed else self.seed
        copy_eng.initial_rerolls = self.initial_rerolls
        copy_eng.record_history = record_history
        copy_eng._stream = SealedStream() if sealed else self._stream
        copy_eng.turn_rerolls = self.turn_rerolls
        copy_eng.grid = [row[:] for row in self.grid]
        copy_eng.tags = [row[:] for row in self.tags]
        copy_eng.tag_counter = self.tag_counter
        copy_eng.score = self.score
        copy_eng.turn = self.turn
        copy_eng.rerolls_left = self.rerolls_left
        copy_eng.game_over = self.game_over
        copy_eng.stats = self.stats.copy()
        copy_eng.current_piece = self.current_piece
        copy_eng.history = [dict(item) for item in self.history] if record_history else []
        return copy_eng

    def preview_action(self, action: Action) -> tuple[UniteEngine, StepResult]:
        """Deterministically simulate a placement on a sealed clone (cannot reveal future pieces)."""
        if action.kind == "reroll":
            raise ValueError("preview_action only supports deterministic placement actions, not reroll.")
        sim = self.clone(record_history=False, sealed=True)
        res = sim.step(action, generate_next=False)
        return sim, res

    def to_state_dict(self) -> dict[str, Any]:
        """Export full board, tags, piece, and stats as a serializable dictionary."""
        return {
            "seed": self.seed,
            "initial_rerolls": self.initial_rerolls,
            "turn": self.turn,
            "turn_rerolls": self.turn_rerolls,
            "score": self.score,
            "rerolls_left": self.rerolls_left,
            "game_over": self.game_over,
            "tag_counter": self.tag_counter,
            "grid": [row[:] for row in self.grid],
            "tags": [row[:] for row in self.tags],
            "current_piece": self.current_piece.to_dict() if self.current_piece else None,
            "empty_count": self.empty_count(),
            "adjacent_empty_pairs": len(self.adjacent_empty_pairs()),
            "stats": self.stats.to_dict(),
        }

    @classmethod
    def from_snapshot(
        cls,
        snapshot: dict[str, Any],
        record_history: bool = True,
    ) -> UniteEngine:
        """Restore a UniteEngine instance from a snapshot dict (e.g., to_state_dict())."""
        eng = cls.__new__(cls)
        eng.seed = snapshot.get("seed")
        eng.initial_rerolls = int(snapshot.get("initial_rerolls", 3))
        eng.record_history = record_history

        # seed=None (e.g. public puzzles) -> continuation uses a fresh, unpredictable seed.
        # Legacy "rng_state" fields from the old shared-stream design are ignored.
        eng._stream = PieceStream(eng.seed)
        eng.turn_rerolls = int(snapshot.get("turn_rerolls", 0))

        grid_in = snapshot["grid"]
        if len(grid_in) != BOARD_SIZE or any(len(r) != BOARD_SIZE for r in grid_in):
            raise ValueError("Snapshot grid must be 5x5.")
        eng.grid = [[int(v) for v in row] for row in grid_in]

        tags_in = snapshot.get("tags")
        if tags_in is not None:
            if len(tags_in) != BOARD_SIZE or any(len(r) != BOARD_SIZE for r in tags_in):
                raise ValueError("Snapshot tags must be 5x5.")
            eng.tags = [[int(v) for v in row] for row in tags_in]
            max_tag = max(v for row in eng.tags for v in row)
        else:
            eng.tags = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
            t = INITIAL_TAG_COUNTER
            for y in range(BOARD_SIZE):
                for x in range(BOARD_SIZE):
                    if eng.grid[y][x] != 0:
                        t += 1
                        eng.tags[y][x] = t
            max_tag = t

        eng.tag_counter = int(snapshot.get("tag_counter", max(INITIAL_TAG_COUNTER, max_tag)))
        eng.score = int(snapshot.get("score", 0))
        eng.turn = int(snapshot.get("turn", 0))
        eng.rerolls_left = int(snapshot.get("rerolls_left", eng.initial_rerolls))
        eng.game_over = bool(snapshot.get("game_over", False))

        piece_dict = snapshot.get("current_piece")
        if piece_dict is None:
            eng.current_piece = None
        else:
            eng.current_piece = Piece(
                kind=piece_dict["kind"],
                num1=int(piece_dict["num1"]),
                num2=int(piece_dict["num2"]) if piece_dict.get("num2") is not None else None,
                direction=int(piece_dict.get("direction", 0)),
            )

        stats_in = snapshot.get("stats") or {}
        merges_by_num_raw = stats_in.get("merges_by_num") or {}
        merges_by_num = {i: int(merges_by_num_raw.get(str(i), merges_by_num_raw.get(i, 0))) for i in range(1, 8)}
        eng.stats = GameStats(
            turns=int(stats_in.get("turns", eng.turn)),
            rerolls_used=int(stats_in.get("rerolls_used", max(0, eng.initial_rerolls - eng.rerolls_left))),
            rerolls_left=eng.rerolls_left,
            rerolls_used_open_board=int(stats_in.get("rerolls_used_open_board", 0)),
            rerolls_used_with_adjacent_empty=int(stats_in.get("rerolls_used_with_adjacent_empty", 0)),
            rerolls_used_on_island=int(stats_in.get("rerolls_used_on_island", 0)),
            invalid_attempts=int(stats_in.get("invalid_attempts", 0)),
            total_cells_placed=int(stats_in.get("total_cells_placed", 0)),
            total_merges=int(stats_in.get("total_merges", 0)),
            chain_merges=int(stats_in.get("chain_merges", 0)),
            max_chain_in_turn=int(stats_in.get("max_chain_in_turn", 0)),
            merges_by_num=merges_by_num,
            star_merges=int(stats_in.get("star_merges", 0)),
            star_blast_cells_cleared=int(stats_in.get("star_blast_cells_cleared", 0)),
            star_total_cells_removed=int(stats_in.get("star_total_cells_removed", 0)),
            forced_single_spawns=int(stats_in.get("forced_single_spawns", 0)),
            max_tile_reached=int(stats_in.get("max_tile_reached", max((v for row in eng.grid for v in row), default=0))),
            max_score_in_turn=int(stats_in.get("max_score_in_turn", 0)),
        )
        eng.history = []
        return eng

    def save_history_jsonl(self, path: str | Path) -> None:
        """Write full turn-by-turn history to a JSONL file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            header = {
                "type": "meta",
                "seed": self.seed,
                "initial_rerolls": self.initial_rerolls,
                "final_score": self.score,
                "stats": self.stats.to_dict(),
            }
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
            for entry in self.history:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
