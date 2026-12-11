"""Parallel objective sandbox evaluator for PolicyGenome plugins (Train + Holdout)."""

from __future__ import annotations

import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

from engine import UniteEngine

from .genome import GenomePolicy


def _run_single_seed(args: tuple[str, int, int]) -> dict[str, Any]:
    """Worker: run one seed for a genome with safety guards."""
    genome_path, seed, max_turns = args
    policy = GenomePolicy(genome_path)
    eng = UniteEngine(seed=seed, record_history=False)

    reroll_guard = 0
    while not eng.game_over and eng.turn < max_turns:
        action = policy.select_action(eng)
        res = eng.step(action)
        if not res.ok:
            raise RuntimeError(f"Illegal action {action} by {policy.name}: {res.error_message}")
        if action.kind == "reroll":
            reroll_guard += 1
            if reroll_guard > 10:
                raise RuntimeError("Reroll guard exceeded")

    return {
        "seed": seed,
        "score": eng.score,
        "stats": eng.stats.to_dict(),
    }


def _aggregate(runs: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    n = len(runs)
    scores = [r["score"] for r in runs]
    turns = [r["stats"]["turns"] for r in runs]
    merges = [r["stats"]["total_merges"] for r in runs]
    chains = [r["stats"]["chain_merges"] for r in runs]
    stars = [r["stats"]["star_merges"] for r in runs]
    blast_cleared = [r["stats"]["star_blast_cells_cleared"] for r in runs]
    cells_placed = [r["stats"]["total_cells_placed"] for r in runs]
    rerolls_used = [r["stats"]["rerolls_used"] for r in runs]
    rerolls_early = [
        r["stats"].get("rerolls_used_open_board", r["stats"].get("rerolls_used_early", 0))
        for r in runs
    ]
    rerolls_left = [r["stats"]["rerolls_left"] for r in runs]
    rerolls_adj = [r["stats"]["rerolls_used_with_adjacent_empty"] for r in runs]
    forced_singles = [r["stats"]["forced_single_spawns"] for r in runs]
    max_tiles = [r["stats"]["max_tile_reached"] for r in runs]

    total_merges_sum = sum(merges)
    total_stars_sum = sum(stars)
    total_cells_sum = sum(cells_placed)
    total_rerolls_sum = sum(rerolls_used)

    return {
        "games": n,
        "mean_score": round(statistics.mean(scores), 2),
        "median_score": round(statistics.median(scores), 2),
        "max_score": max(scores),
        "min_score": min(scores),
        "mean_turns": round(statistics.mean(turns), 2),
        "chain_rate": round((sum(chains) / total_merges_sum * 100.0) if total_merges_sum else 0.0, 2),
        "mean_stars": round(statistics.mean(stars), 3),
        "star_blast_game_pct": round(sum(1 for st in stars if st >= 1) / n * 100.0, 2),
        "avg_blast_clear": round((sum(blast_cleared) / total_stars_sum) if total_stars_sum else 0.0, 2),
        "score_per_cell": round((sum(scores) / total_cells_sum) if total_cells_sum else 0.0, 3),
        "mean_rerolls_used": round(statistics.mean(rerolls_used), 2),
        "early_reroll_pct": round((sum(rerolls_early) / total_rerolls_sum * 100.0) if total_rerolls_sum else 0.0, 2),
        "unused_rerolls_at_death": round(statistics.mean(rerolls_left), 2),
        "adj_window_reroll_pct": round((sum(rerolls_adj) / total_rerolls_sum * 100.0) if total_rerolls_sum else 0.0, 2),
        "mean_forced_singles": round(statistics.mean(forced_singles), 2),
        "reach_star_pct": round(sum(1 for m in max_tiles if m >= 7) / n * 100.0, 2),
        "games_per_sec": round(n / elapsed, 1) if elapsed > 0 else 0.0,
    }


def evaluate_genome(
    genome_path: str | Path,
    train_seeds: Sequence[int] = tuple(range(1, 31)),
    holdout_seeds: Sequence[int] = tuple(range(101, 131)),
    workers: int = 8,
    max_turns: int = 3000,
) -> dict[str, Any]:
    """Evaluate a genome plugin on both training and holdout seed suites."""
    path_str = str(Path(genome_path).resolve())
    # Smoke-load in main process first to catch syntax/import errors cleanly
    policy = GenomePolicy(path_str)

    def _run_suite(seeds: Sequence[int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        t0 = time.perf_counter()
        tasks = [(path_str, int(s), max_turns) for s in seeds]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                runs = list(pool.map(_run_single_seed, tasks))
        else:
            runs = [_run_single_seed(t) for t in tasks]
        elapsed = time.perf_counter() - t0
        return _aggregate(runs, elapsed), runs

    train_summary, train_runs = _run_suite(train_seeds)
    holdout_summary, _ = _run_suite(holdout_seeds)

    return {
        "id": policy.name,
        "path": path_str,
        "meta": policy.meta,
        "train": train_summary,
        "holdout": holdout_summary,
        "train_per_seed": {
            str(r["seed"]): {
                "score": r["score"],
                "turns": r["stats"]["turns"],
                "star_merges": r["stats"]["star_merges"],
                "rerolls_left": r["stats"]["rerolls_left"],
            }
            for r in train_runs
        },
    }
