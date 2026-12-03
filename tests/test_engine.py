"""Comprehensive unit tests for the UNITE! core engine and reverse-engineered rules."""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import (
    BOARD_SIZE,
    STAR_NUM,
    Action,
    Piece,
    UniteEngine,
    parse_label,
    render_observation,
    to_label,
)


def _set_cell(eng: UniteEngine, label: str, num: int, tag: int) -> None:
    x, y = parse_label(label)
    eng.grid[y][x] = num
    eng.tags[y][x] = tag
    if tag > eng.tag_counter:
        eng.tag_counter = tag


class TestUniteEngine(unittest.TestCase):
    def test_coordinate_roundtrip_and_invalid_labels(self) -> None:
        seen: set[str] = set()
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                lbl = to_label(x, y)
                seen.add(lbl)
                self.assertEqual(parse_label(lbl), (x, y))
                self.assertEqual(parse_label(lbl.lower()), (x, y))
        self.assertEqual(len(seen), 25)
        self.assertEqual(to_label(2, 2), "C3")
        for bad in ("", "F1", "A6", "A0", "11", "C33"):
            with self.assertRaises(ValueError):
                parse_label(bad)

    def test_seed_determinism_and_clone_independence(self) -> None:
        e1 = UniteEngine(seed=12345)
        e2 = UniteEngine(seed=12345)
        self.assertEqual(e1.current_piece, e2.current_piece)

        for _ in range(8):
            if e1.game_over:
                break
            a1 = e1.legal_actions(include_reroll=False)[0]
            a2 = e2.legal_actions(include_reroll=False)[0]
            r1 = e1.step(a1)
            r2 = e2.step(a2)
            self.assertEqual(r1.score_delta, r2.score_delta)
            self.assertEqual(e1.grid, e2.grid)
            self.assertEqual(e1.tags, e2.tags)
            self.assertEqual(e1.current_piece, e2.current_piece)

        self.assertFalse(e1.game_over)
        cloned = e1.clone()
        act = cloned.legal_actions(include_reroll=False)[0]
        cloned.step(act)
        self.assertNotEqual(cloned.turn, e1.turn)

    def test_spawn_probabilities_and_double_mutual_exclusion(self) -> None:
        from engine import PieceStream

        stream = PieceStream(2026)
        kind_counts: Counter[str] = Counter()
        single_nums: Counter[int] = Counter()
        double_nums: Counter[int] = Counter()
        dirs: Counter[int] = Counter()

        n_samples = 20000
        for i in range(n_samples):
            p, forced = stream.draw(turn=i, attempt=i % 3, has_adjacent_empty_pair=True)
            self.assertFalse(forced)
            kind_counts[p.kind] += 1
            self.assertIn(p.num1, range(1, 7))
            if p.kind == "single":
                single_nums[p.num1] += 1
            else:
                self.assertIsNotNone(p.num2)
                assert p.num2 is not None
                self.assertIn(p.num2, range(1, 7))
                self.assertNotEqual(p.num1, p.num2)
                double_nums[p.num1] += 1
                double_nums[p.num2] += 1
                dirs[p.direction] += 1

        double_ratio = kind_counts["double"] / n_samples
        self.assertAlmostEqual(double_ratio, 2 / 3, delta=0.02)
        self.assertAlmostEqual(dirs[0] / kind_counts["double"], 0.5, delta=0.02)
        for v in range(1, 7):
            self.assertAlmostEqual(single_nums[v] / kind_counts["single"], 1 / 6, delta=0.02)
            self.assertAlmostEqual(double_nums[v] / (2 * kind_counts["double"]), 1 / 6, delta=0.015)

    def test_island_forced_single_spawn(self) -> None:
        eng = UniteEngine(seed=7)
        # Checkerboard pattern: (x + y) % 2 == 0 occupied -> remaining 12 empty cells are all isolated
        tag = 100
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if (x + y) % 2 == 0:
                    tag += 1
                    eng.grid[y][x] = ((x + y) % 6) + 1
                    eng.tags[y][x] = tag
        eng.tag_counter = tag

        self.assertFalse(eng.has_adjacent_empty_pair())
        for i in range(500):
            eng.turn = i
            p, forced = eng._generate_piece()
            self.assertTrue(forced)
            self.assertEqual(p.kind, "single")
            self.assertIsNone(p.num2)

    def test_pair_write_order_and_tag_assignment(self) -> None:
        # Horizontal: left -> right
        eng_h = UniteEngine(seed=1)
        eng_h.current_piece = Piece(kind="double", num1=2, num2=5, direction=0)
        res_h = eng_h.step(Action.place_pair("D3", "C3"), generate_next=False)
        self.assertTrue(res_h.ok)
        # C3 (x=2) written before D3 (x=3), so D3 has higher tag
        self.assertEqual(eng_h.grid[2][2], 5)
        self.assertEqual(eng_h.grid[2][3], 2)
        self.assertGreater(eng_h.tags[2][3], eng_h.tags[2][2])

        # Vertical: top -> bottom
        eng_v = UniteEngine(seed=1)
        eng_v.current_piece = Piece(kind="double", num1=2, num2=5, direction=1)
        res_v = eng_v.step(Action.place_pair("C4", "C3"), generate_next=False)
        self.assertTrue(res_v.ok)
        # C3 (y=2) written before C4 (y=3), so C4 has higher tag
        self.assertEqual(eng_v.grid[2][2], 5)
        self.assertEqual(eng_v.grid[3][2], 2)
        self.assertGreater(eng_v.tags[3][2], eng_v.tags[2][2])

    def test_max_tag_determines_merge_target(self) -> None:
        eng = UniteEngine(seed=1)
        _set_cell(eng, "B2", 3, 101)
        _set_cell(eng, "C2", 3, 102)
        eng.current_piece = Piece(kind="single", num1=3)

        # Placing at B3 (newest tag=103) merges [B2, C2, B3] onto B3
        res = eng.step(Action.place("B3"), generate_next=False)
        self.assertTrue(res.ok)
        self.assertEqual(res.score_delta, 9)
        self.assertEqual(eng.grid[2][1], 4)  # B3 -> 4
        self.assertEqual(eng.grid[1][1], 0)  # B2 cleared
        self.assertEqual(eng.grid[1][2], 0)  # C2 cleared

    def test_column_major_lexicographical_multi_merge_order(self) -> None:
        eng = UniteEngine(seed=1)
        # Two disjoint 2-groups waiting for a shared double placement at C2 (left) and D2 (right)
        _set_cell(eng, "A2", 2, 101)
        _set_cell(eng, "B2", 2, 102)
        _set_cell(eng, "D1", 5, 103)
        _set_cell(eng, "E2", 5, 104)
        eng.current_piece = Piece(kind="double", num1=2, num2=5, direction=0)

        res = eng.step(Action.place_pair("C2", "D2"), generate_next=False)
        self.assertTrue(res.ok)
        merges = [ev for ev in res.events if ev["type"] == "merge"]
        self.assertEqual(len(merges), 2)
        # Column A (A2) comes before column D (D1), so the '2' group resolves first!
        self.assertEqual(merges[0]["source_num"], 2)
        self.assertEqual(merges[1]["source_num"], 5)
        self.assertEqual(res.score_delta, 2 * 3 + 5 * 3)

    def test_chain_merge_linear_scoring_and_star_creation(self) -> None:
        eng = UniteEngine(seed=1)
        # Set up 4 -> 5 -> 6 -> Star(7) chain anchored at C3
        _set_cell(eng, "C1", 4, 101)
        _set_cell(eng, "C2", 4, 102)
        _set_cell(eng, "B3", 5, 103)
        _set_cell(eng, "D3", 5, 104)
        _set_cell(eng, "C4", 6, 105)
        _set_cell(eng, "C5", 6, 106)
        eng.current_piece = Piece(kind="single", num1=4)

        res = eng.step(Action.place("C3"), generate_next=False)
        self.assertTrue(res.ok)
        merges = [ev for ev in res.events if ev["type"] == "merge"]
        self.assertEqual([m["source_num"] for m in merges], [4, 5, 6])
        self.assertEqual([m["target"] for m in merges], ["C3", "C3", "C3"])
        self.assertEqual(eng.grid[2][2], STAR_NUM)  # C3 becomes Star (7)
        # Strict linear score (no combo multiplier): 4*3 + 5*3 + 6*3 = 45
        self.assertEqual(res.score_delta, 45)
        self.assertEqual(eng.stats.chain_merges, 2)

    def test_star_3x3_explosion_no_bonus_and_no_chain_detonation(self) -> None:
        eng = UniteEngine(seed=1)
        # 3 stars merging at C3: B3, C4 (existing), C3 (new -> highest tag)
        _set_cell(eng, "B3", STAR_NUM, 101)
        _set_cell(eng, "C4", STAR_NUM, 102)
        # Occupants inside 3x3 around C3 (B2..D4) that should be cleared with 0 bonus
        _set_cell(eng, "B2", 1, 103)
        _set_cell(eng, "D4", 6, 104)
        # An unconnected diagonal Star at D2 inside 3x3 (not adjacent to B3 or C4)
        # should be destroyed WITHOUT secondary blast
        _set_cell(eng, "D2", STAR_NUM, 105)
        # Occupant outside 3x3 around C3 (E2 is adjacent to D2, NOT to C3) -> must survive!
        _set_cell(eng, "E2", 4, 106)

        eng.current_piece = Piece(kind="single", num1=STAR_NUM)
        res = eng.step(Action.place("C3"), generate_next=False)
        self.assertTrue(res.ok)

        explosions = [ev for ev in res.events if ev["type"] == "explosion"]
        self.assertEqual(len(explosions), 1)
        self.assertEqual(explosions[0]["center"], "C3")
        # Only 7 * 3 = 21 points (surrounding B2, D2, D4 give 0 extra points)
        self.assertEqual(res.score_delta, 21)
        self.assertEqual(eng.grid[1][1], 0)  # B2 cleared
        self.assertEqual(eng.grid[1][3], 0)  # D2 (unconnected star) cleared
        self.assertEqual(eng.grid[3][3], 0)  # D4 cleared
        self.assertEqual(eng.grid[1][4], 4)  # E2 survived (proves D2 did NOT secondary-explode)

    def test_game_over_only_when_empty_zero_after_settlement(self) -> None:
        # Case A: Filling 25th cell triggers a merge -> game continues!
        eng = UniteEngine(seed=1)
        tag = 100
        pattern = [
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6],
            [3, 4, 5, 6, 1],
            [4, 5, 6, 1, 2],
            [5, 6, 1, 2, 0],  # E5 empty, D5=2, E4=2 -> placing 2 at E5 merges 3 twos!
        ]
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if pattern[y][x] != 0:
                    tag += 1
                    eng.grid[y][x] = pattern[y][x]
                    eng.tags[y][x] = tag
        eng.tag_counter = tag
        eng.current_piece = Piece(kind="single", num1=2)

        res = eng.step(Action.place("E5"), generate_next=True)
        self.assertTrue(res.ok)
        self.assertFalse(res.game_over)
        self.assertEqual(eng.empty_count(), 2)

        # Case B: Filling 25th cell with no merge -> game over
        eng2 = UniteEngine(seed=1)
        tag = 100
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                if (x, y) != (4, 4):
                    tag += 1
                    # Alternating pattern avoiding any 3-in-a-row
                    eng2.grid[y][x] = ((x * 2 + y * 3) % 5) + 1
                    eng2.tags[y][x] = tag
        eng2.tag_counter = tag
        eng2.current_piece = Piece(kind="single", num1=6)
        res2 = eng2.step(Action.place("E5"), generate_next=True)
        self.assertTrue(res2.ok)
        self.assertTrue(res2.game_over)
        self.assertIsNone(eng2.current_piece)

    def test_reroll_limits_stats_and_no_turn_advance(self) -> None:
        eng = UniteEngine(seed=99)
        self.assertEqual(eng.rerolls_left, 3)
        self.assertEqual(eng.turn, 0)

        for i in range(3):
            res = eng.step(Action.reroll())
            self.assertTrue(res.ok)
            self.assertEqual(eng.turn, 0)
            self.assertEqual(eng.rerolls_left, 2 - i)

        self.assertEqual(eng.stats.rerolls_used, 3)
        self.assertEqual(eng.stats.rerolls_used_open_board, 3)
        self.assertEqual(eng.stats.rerolls_used_with_adjacent_empty, 3)

        res4 = eng.step(Action.reroll())
        self.assertFalse(res4.ok)
        self.assertEqual(res4.error_code, "NO_REROLLS_LEFT")
        self.assertEqual(eng.stats.invalid_attempts, 1)

    def test_illegal_action_interception_preserves_state(self) -> None:
        eng = UniteEngine(seed=10)
        _set_cell(eng, "C3", 4, 101)
        eng.current_piece = Piece(kind="double", num1=1, num2=2, direction=0)
        snap_grid = [row[:] for row in eng.grid]

        # Occupied cell
        r1 = eng.step(Action.place_pair("C3", "D3"))
        self.assertFalse(r1.ok)
        self.assertEqual(r1.error_code, "CELL_OCCUPIED")

        # Non-adjacent cells
        r2 = eng.step(Action.place_pair("A1", "E5"))
        self.assertFalse(r2.ok)
        self.assertEqual(r2.error_code, "NOT_ADJACENT")

        # Wrong action kind
        r3 = eng.step(Action.place("A1"))
        self.assertFalse(r3.ok)
        self.assertEqual(r3.error_code, "ACTION_PIECE_MISMATCH")

        self.assertEqual(eng.grid, snap_grid)
        self.assertEqual(eng.turn, 0)
        self.assertEqual(eng.stats.invalid_attempts, 3)

    def test_preview_action_is_sealed_and_renderer(self) -> None:
        eng = UniteEngine(seed=42)
        eng.current_piece = Piece(kind="single", num1=3)
        piece_before = eng.current_piece

        sim, res = eng.preview_action(Action.place("C3"))
        self.assertTrue(res.ok)
        self.assertEqual(eng.grid[2][2], 0)
        self.assertEqual(sim.grid[2][2], 3)
        self.assertEqual(eng.current_piece, piece_before)
        # A sealed clone carries no seed and refuses to draw future pieces.
        self.assertIsNone(sim.seed)
        sim.current_piece = Piece(kind="single", num1=1)
        with self.assertRaises(RuntimeError):
            sim.step(Action.place("A1"), generate_next=True)
        with self.assertRaises(RuntimeError):
            sim.step(Action.reroll())

        obs = render_observation(sim, res)
        self.assertIn("C3", obs)
        self.assertIn("得分", obs)


if __name__ == "__main__":
    unittest.main()
