"""CLI runner to evaluate one or more genomes, update archive, and write attribution report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evolution import (
    EvolutionArchive,
    diagnose_worst_seeds,
    evaluate_genome,
    find_fork_point,
    format_attribution_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate UNITE! PolicyGenomes in parallel sandbox.")
    parser.add_argument("genomes", nargs="+", help="Paths to genome .py files to evaluate.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    parser.add_argument("--train-count", type=int, default=30, help="Number of training seeds (1..N).")
    parser.add_argument("--holdout-count", type=int, default=30, help="Number of holdout seeds (101..100+M).")
    parser.add_argument("--lesson", type=str, default="", help="Optional lesson note (when evaluating 1 genome).")
    args = parser.parse_args()

    train_seeds = tuple(range(1, 1 + args.train_count))
    holdout_seeds = tuple(range(101, 101 + args.holdout_count))

    evo_root = Path(__file__).resolve().parent
    archive = EvolutionArchive(evo_root)
    evals: list[dict] = []

    for gpath in args.genomes:
        res = evaluate_genome(
            gpath,
            train_seeds=train_seeds,
            holdout_seeds=holdout_seeds,
            workers=args.workers,
        )
        tr = res["train"]
        ho = res["holdout"]
        note = args.lesson
        if not note:
            hyp = res["meta"].get("hypothesis", "")
            note = (
                f"Train={tr['mean_score']} (星爆{tr['star_blast_game_pct']}%, Turns={tr['mean_turns']}), "
                f"Holdout={ho['mean_score']} (星爆{ho['star_blast_game_pct']}%) | 假说: {hyp}"
            )
        won = archive.register(res, lesson_note=note)
        evals.append(res)
        print(
            f"[{res['id']}] Train Mean={tr['mean_score']} (Med={tr['median_score']}, Max={tr['max_score']}, "
            f"Blast={tr['star_blast_game_pct']}%, Turns={tr['mean_turns']}) | "
            f"Holdout Mean={ho['mean_score']} (Blast={ho['star_blast_game_pct']}%) | "
            f"Niches={won} ({tr['games_per_sec']} g/s)"
        )

    # Identify overall champion and generate fresh attribution report
    champ_id = archive.data["niches"].get("overall_champion")
    champ_eval = next((e for e in evals if e["id"] == champ_id), None)
    if champ_eval is None and champ_id:
        champ_entry = archive.get_entry(champ_id)
        if champ_entry:
            champ_eval = evaluate_genome(champ_entry["path"], workers=args.workers)

    if champ_eval is not None:
        worst = diagnose_worst_seeds(champ_eval["path"], champ_eval["train_per_seed"], top_k=3)
        # Find best fork comparison against lowest-scoring genome in this batch (or gen0_baseline)
        fork = None
        others = [e for e in evals if e["id"] != champ_eval["id"]]
        if not others:
            gen0 = archive.get_entry("gen0_baseline")
            if gen0 and gen0["id"] != champ_eval["id"]:
                others = [evaluate_genome(gen0["path"], workers=args.workers)]
        if others:
            loser = min(others, key=lambda e: e["train"]["mean_score"])
            fork = find_fork_point(
                champ_eval["path"],
                loser["path"],
                champ_eval["train_per_seed"],
                loser["train_per_seed"],
            )

        report_md = format_attribution_markdown(champ_eval, worst, fork)
        (evo_root / "latest_attribution.md").write_text(report_md + "\n", encoding="utf-8")
        print(f"\n已更新归因报告: {evo_root / 'latest_attribution.md'}")
        print(f"已更新信息素账本: {evo_root / 'EVOLUTION_LEDGER.md'}")


if __name__ == "__main__":
    main()
