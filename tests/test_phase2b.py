"""Review fixes (2026-12): common random numbers, leak guards, env facade, star-heavy fuzz."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import (  # noqa: E402
    STAR_NUM,
    Action,
    FastState,
    Piece,
    UniteEngine,
    UniteEnv,
    apply_placement,
)
from engine.search import FastHeuristicPolicy  # noqa: E402
from engine.policies import GreedyScorePolicy  # noqa: E402


def _piece_trace(policy, seed: int) -> dict[tuple[int, int], tuple]:
    """Map (turn, attempt) -> piece offered, for one full game."""
    eng = UniteEngine(seed=seed, record_history=False)
    policy.reset()
    seen = {}
    while not eng.game_over and eng.turn < 400:
        p = eng.current_piece
        seen[(eng.turn, eng.turn_rerolls)] = (p.num1, p.kind)
        eng.step(policy.select_action(eng))
    return seen


class TestCommonRandomNumbers(unittest.TestCase):
    def test_same_seed_same_num1_every_shared_turn(self) -> None:
        """Two different policies see the same num1 at every (turn, attempt) both reach,
        even after one of them rerolls. Kind may differ only via the island rule."""
        for seed in range(1, 8):
            a = _piece_trace(GreedyScorePolicy(), seed)
            b = _piece_trace(FastHeuristicPolicy(use_reroll=True), seed)
            shared = set(a) & set(b)
            self.assertGreater(len(shared), 10)
            for key in shared:
                self.assertEqual(a[key][0], b[key][0], f"seed {seed} key {key}")

    def test_reroll_does_not_shift_later_turns(self) -> None:
        e1 = UniteEngine(seed=5)
        e2 = UniteEngine(seed=5)
        e2.step(Action.reroll())
        e1.step(e1.legal_actions(include_reroll=False)[0])
        e2.step(e2.legal_actions(include_reroll=False)[0])
        # Different pieces were placed on turn 0, yet turn 1 offers the same number.
        self.assertEqual((e1.turn, e1.turn_rerolls), (e2.turn, e2.turn_rerolls))
        self.assertEqual(e1.current_piece.num1, e2.current_piece.num1)


class TestLeakGuards(unittest.TestCase):
    def test_env_state_has_no_seed(self) -> None:
        env = UniteEnv(seed=123)
        st = env.state()
        self.assertNotIn("seed", st)
        self.assertNotIn("rng_state", st)

    def test_env_preview_budget_and_reroll_refusal(self) -> None:
        env = UniteEnv(seed=3, preview_budget_per_turn=1)
        act = env.legal_actions()[0]
        self.assertNotIn("预算", env.preview(act))
        self.assertIn("预算", env.preview(act))
        self.assertIn("不能预演", UniteEnv(seed=3).preview("reroll"))

    def test_env_parse_error_counts_invalid(self) -> None:
        env = UniteEnv(seed=3)
        self.assertIn("PARSE_ERROR", env.step("Z9"))
        self.assertEqual(env.stats()["invalid_attempts"], 1)

    def test_env_server_roundtrip(self) -> None:
        reqs = "\n".join(json.dumps(r) for r in [{"cmd": "legal"}, {"cmd": "state"}]) + "\n"
        out = subprocess.run(
            [sys.executable, "-m", "engine.env_server", "--seed", "9"],
            input=reqs, capture_output=True, text=True, cwd=ROOT, timeout=30,
        ).stdout.strip().splitlines()
        self.assertEqual(len(out), 2)
        legal = json.loads(out[0])
        state = json.loads(out[1])
        self.assertTrue(legal["ok"])
        self.assertNotIn("seed", state["result"])

    def test_public_puzzles_carry_no_future(self) -> None:
        path = ROOT / "datasets" / "endgame_puzzles.json"
        if not path.exists():
            self.skipTest("no puzzle file")
        for p in json.loads(path.read_text(encoding="utf-8"))["puzzles"]:
            self.assertIsNone(p["snapshot"].get("seed"))
            self.assertNotIn("rng_state", p["snapshot"])


class TestStarHeavyFuzz(unittest.TestCase):
    """The original fuzz used random play, which never makes stars. This one does."""

    def test_fast_sim_matches_engine_on_high_tile_boards(self) -> None:
        rng = random.Random(1)
        blasts = 0
        cases = 0
        while cases < 3000:
            eng = UniteEngine(seed=0)
            tags = list(range(101, 126))
            rng.shuffle(tags)
            fill = rng.uniform(0.3, 0.85)
            for y in range(5):
                for x in range(5):
                    if rng.random() < fill:
                        eng.grid[y][x] = rng.choice([1, 2, 3, 4, 5, 6, 6, 7, 7, 7])
                        eng.tags[y][x] = tags[y * 5 + x]
            eng.tag_counter = 125
            if eng.empty_count() < 2 or any(
                len(eng._find_connected_group(x, y)) >= 3
                for y in range(5) for x in range(5) if eng.grid[y][x]
            ):
                continue
            if eng.has_adjacent_empty_pair() and rng.random() < 0.6:
                a, b = rng.sample(range(1, 8), 2)
                eng.current_piece = Piece("double", a, b, 0)
            else:
                eng.current_piece = Piece("single", rng.randint(1, STAR_NUM))
            act = rng.choice(eng.legal_actions(include_reroll=False))
            fs = FastState.from_engine(eng)
            sim, res = eng.preview_action(act)
            i1 = act.first[1] * 5 + act.first[0]
            p = eng.current_piece
            if act.kind == "place_single":
                fs2, d, bl, _ = apply_placement(fs, i1, p.num1)
            else:
                fs2, d, bl, _ = apply_placement(fs, i1, p.num1, act.second[1] * 5 + act.second[0], p.num2)
            self.assertEqual(fs2.grid, [v for r in sim.grid for v in r])
            self.assertEqual(fs2.tags, [t for r in sim.tags for t in r])
            self.assertEqual(d, res.score_delta)
            eb = sum(1 for ev in res.events if ev["type"] == "explosion")
            self.assertEqual(bl, eb)
            blasts += eb
            cases += 1
        self.assertGreater(blasts, 50)


if __name__ == "__main__":
    unittest.main()
