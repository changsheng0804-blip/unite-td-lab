"""Phase 2 tests: fast_sim exact equivalence, Expectimax search, and snapshot loading."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import (
    STAR_NUM,
    Action,
    ExpectimaxPolicy,
    FastState,
    Piece,
    UniteEngine,
    apply_placement,
    parse_label,
)
from engine.fast_sim import ISLAND_CHANCE_OUTCOMES, OPEN_CHANCE_OUTCOMES


def _set_cell(eng: UniteEngine, label: str, num: int, tag: int) -> None:
    x, y = parse_label(label)
    eng.grid[y][x] = num
    eng.tags[y][x] = tag
    if tag > eng.tag_counter:
        eng.tag_counter = tag


def _assert_fast_matches_engine(test: unittest.TestCase, eng: UniteEngine, action: Action) -> None:
    fs = FastState.from_engine(eng)
    sim, res = eng.preview_action(action)
    assert res.ok and action.first is not None

    i1 = action.first[1] * 5 + action.first[0]
    n1 = eng.current_piece.num1  # type: ignore[union-attr]
    if action.kind == "place_single":
        fs2, delta, blasts, cleared = apply_placement(fs, i1, n1)
    else:
        assert action.second is not None and eng.current_piece is not None and eng.current_piece.num2 is not None
        i2 = action.second[1] * 5 + action.second[0]
        n2 = eng.current_piece.num2
        fs2, delta, blasts, cleared = apply_placement(fs, i1, n1, i2, n2)

    flat_sim_grid = [v for row in sim.grid for v in row]
    flat_sim_tags = [t for row in sim.tags for t in row]

    test.assertEqual(fs2.grid, flat_sim_grid)
    test.assertEqual(fs2.tags, flat_sim_tags)
    test.assertEqual(fs2.tag_counter, sim.tag_counter)
    test.assertEqual(fs2.score, sim.score)
    test.assertEqual(delta, res.score_delta)
    test.assertEqual(fs2.empty_count, sim.empty_count())

    eng_blasts = sum(1 for ev in res.events if ev["type"] == "explosion")
    eng_cleared = sum(ev["blast_cleared_count"] for ev in res.events if ev["type"] == "explosion")
    test.assertEqual(blasts, eng_blasts)
    test.assertEqual(cleared, eng_cleared)


class TestPhase2SearchAndFastSim(unittest.TestCase):
    def test_fast_sim_exact_equivalence_fuzz(self) -> None:
        rng = random.Random(202612)
        total_steps = 0
        for seed in range(1, 20):
            eng = UniteEngine(seed=seed)
            while not eng.game_over and eng.turn < 100:
                actions = eng.legal_actions(include_reroll=False)
                # Verify a random sample of actions via fast_sim vs UniteEngine
                for act in rng.sample(actions, min(4, len(actions))):
                    _assert_fast_matches_engine(self, eng, act)
                chosen = rng.choice(actions)
                eng.step(chosen)
                total_steps += 1
        self.assertGreater(total_steps, 300)

    def test_fast_sim_edge_cases_equivalence(self) -> None:
        # 1. Column-major concurrent merges + horizontal/vertical write tags
        eng = UniteEngine(seed=1)
        _set_cell(eng, "A2", 2, 101)
        _set_cell(eng, "B2", 2, 102)
        _set_cell(eng, "D1", 5, 103)
        _set_cell(eng, "E2", 5, 104)
        eng.current_piece = Piece(kind="double", num1=2, num2=5, direction=0)
        _assert_fast_matches_engine(self, eng, Action.place_pair("C2", "D2"))
        _assert_fast_matches_engine(self, eng, Action.place_pair("D2", "C2"))

        # 2. Star 3x3 blast with unconnected adjacent star
        eng2 = UniteEngine(seed=1)
        _set_cell(eng2, "B3", STAR_NUM, 101)
        _set_cell(eng2, "C4", STAR_NUM, 102)
        _set_cell(eng2, "B2", 1, 103)
        _set_cell(eng2, "D2", STAR_NUM, 104)
        _set_cell(eng2, "E2", 4, 105)
        eng2.current_piece = Piece(kind="single", num1=STAR_NUM)
        _assert_fast_matches_engine(self, eng2, Action.place("C3"))

    def test_chance_distributions_sum_to_one(self) -> None:
        self.assertEqual(len(OPEN_CHANCE_OUTCOMES), 21)
        self.assertEqual(len(ISLAND_CHANCE_OUTCOMES), 6)
        self.assertAlmostEqual(sum(o[3] for o in OPEN_CHANCE_OUTCOMES), 1.0, places=12)
        self.assertAlmostEqual(sum(o[3] for o in ISLAND_CHANCE_OUTCOMES), 1.0, places=12)
        for kind, n1, n2, _ in OPEN_CHANCE_OUTCOMES:
            if kind == "double":
                self.assertNotEqual(n1, n2)
                self.assertIn(n1, range(1, 7))
                self.assertIn(n2, range(1, 7))

    def test_expectimax_finds_star_explosion(self) -> None:
        eng = UniteEngine(seed=1)
        # 2 Stars at B3 and C2, two 6s at C4 and D3 -> placing 6 at C3 chains 6->★ then 3x★ 3x3 blast!
        _set_cell(eng, "B3", STAR_NUM, 101)
        _set_cell(eng, "C2", STAR_NUM, 102)
        _set_cell(eng, "C4", 6, 103)
        _set_cell(eng, "D3", 6, 104)
        _set_cell(eng, "B2", 1, 105)
        _set_cell(eng, "D2", 2, 106)
        _set_cell(eng, "D4", 3, 107)
        eng.current_piece = Piece(kind="single", num1=6)

        policy = ExpectimaxPolicy(beam_width=8, use_reroll=True)
        act = policy.select_action(eng)
        self.assertEqual(act, Action.place("C3"))

    def test_expectimax_uses_reroll_on_lethal_trap(self) -> None:
        eng = UniteEngine(seed=5, initial_rerolls=3)
        # Only 1 empty cell left (E5) with no merges possible -> placing causes immediate Game Over
        tag = 100
        for y in range(5):
            for x in range(5):
                if (x, y) != (4, 4):
                    tag += 1
                    eng.grid[y][x] = ((x * 2 + y * 3) % 5) + 1
                    eng.tags[y][x] = tag
        eng.tag_counter = tag
        eng.current_piece = Piece(kind="single", num1=6)

        policy = ExpectimaxPolicy(beam_width=8, use_reroll=True)
        act = policy.select_action(eng)
        self.assertEqual(act, Action.reroll())

    def test_snapshot_roundtrip_continues_identically(self) -> None:
        eng = UniteEngine(seed=77)
        for _ in range(10):
            eng.step(eng.legal_actions(include_reroll=False)[0])
        eng.step(Action.reroll())  # mid-turn reroll must survive the snapshot too

        snap = eng.to_state_dict()
        restored = UniteEngine.from_snapshot(snap)
        self.assertEqual(restored.grid, eng.grid)
        self.assertEqual(restored.tags, eng.tags)
        self.assertEqual(restored.score, eng.score)
        self.assertEqual(restored.turn, eng.turn)
        self.assertEqual(restored.turn_rerolls, eng.turn_rerolls)
        self.assertEqual(restored.rerolls_left, eng.rerolls_left)
        self.assertEqual(restored.current_piece, eng.current_piece)

        for _ in range(8):
            if eng.game_over:
                break
            act = eng.legal_actions(include_reroll=False)[0]
            r1 = eng.step(act)
            r2 = restored.step(act)
            self.assertEqual(r1.score_delta, r2.score_delta)
            self.assertEqual(restored.grid, eng.grid)
            self.assertEqual(restored.current_piece, eng.current_piece)


if __name__ == "__main__":
    unittest.main()
