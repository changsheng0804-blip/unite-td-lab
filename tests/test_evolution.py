"""Unit tests for the semantic evolutionary swarm harness (genome, sandbox, attribution, archive)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evolution import (
    EvolutionArchive,
    GenomePolicy,
    diagnose_worst_seeds,
    evaluate_genome,
    find_fork_point,
)

GENOMES_DIR = Path(__file__).resolve().parent.parent / "evolution" / "genomes"


class TestEvolutionHarness(unittest.TestCase):
    def test_load_and_evaluate_genomes_small_suite(self) -> None:
        g0 = GENOMES_DIR / "gen0_baseline.py"
        g2 = GENOMES_DIR / "gen2_hybrid.py"
        self.assertTrue(g0.exists())
        self.assertTrue(g2.exists())

        p0 = GenomePolicy(g0)
        p2 = GenomePolicy(g2)
        self.assertEqual(p0.name, "gen0_baseline")
        self.assertEqual(p2.name, "gen2_hybrid")

        r0 = evaluate_genome(g0, train_seeds=(1, 2, 3), holdout_seeds=(101, 102), workers=1)
        r2 = evaluate_genome(g2, train_seeds=(1, 2, 3), holdout_seeds=(101, 102), workers=1)
        self.assertEqual(r0["train"]["games"], 3)
        self.assertEqual(r0["holdout"]["games"], 2)
        self.assertIn("mean_score", r2["train"])

        worst = diagnose_worst_seeds(g0, r0["train_per_seed"], top_k=1)
        self.assertEqual(len(worst), 1)
        self.assertIn("final_board", worst[0])

        fork = find_fork_point(g2, g0, r2["train_per_seed"], r0["train_per_seed"], seeds=(1, 2, 3))
        if fork is not None:
            self.assertNotEqual(fork["winner_action"], fork["loser_action"])

    def test_map_elites_archive_persistence(self) -> None:
        g0 = GENOMES_DIR / "gen0_baseline.py"
        r0 = evaluate_genome(g0, train_seeds=(1, 2), holdout_seeds=(101, 102), workers=1)
        with tempfile.TemporaryDirectory() as tmp:
            arch = EvolutionArchive(tmp)
            won = arch.register(r0, lesson_note="test lesson")
            self.assertIn("overall_champion", won)
            self.assertTrue((Path(tmp) / "archive.json").exists())
            self.assertTrue((Path(tmp) / "EVOLUTION_LEDGER.md").exists())


if __name__ == "__main__":
    unittest.main()
