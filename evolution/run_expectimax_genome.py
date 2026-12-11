"""Compare 2-step Expectimax powered by evolved genome evaluators vs hand-written baseline."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import ExpectimaxPolicy, UniteEngine
from evolution.genome import load_genome_module


def _run_seed(args: tuple[str | None, int, int]) -> dict[str, Any]:
    genome_path, seed, beam = args
    if genome_path:
        mod = load_genome_module(genome_path)
        policy = ExpectimaxPolicy(
            beam_width=beam,
            use_reroll=True,
            eval_fn=mod.score_afterstate,
            name=f"Expectimax+{Path(genome_path).stem}",
        )
    else:
        policy = ExpectimaxPolicy(beam_width=beam, use_reroll=True, name="Expectimax(HandWritten)")

    eng = UniteEngine(seed=seed, record_history=False)
    reroll_guard = 0
    while not eng.game_over and eng.turn < 5000:
        act = policy.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"Illegal action {act}: {res.error_message}")
        if act.kind == "reroll":
            reroll_guard += 1
            if reroll_guard > 10:
                break
    return {"seed": seed, "score": eng.score, "stats": eng.stats.to_dict()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 2-step Expectimax with evolved genome evaluator.")
    parser.add_argument("--genome", type=str, required=True, help="Path to evolved genome .py file.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of seeds to test.")
    parser.add_argument("--seed-start", type=int, default=1, help="Starting seed.")
    parser.add_argument("--beam", type=int, default=6, help="Beam width for Expectimax.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes.")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    configs: list[tuple[str, str | None]] = [
        ("Expectimax(原手写打分)", None),
        (f"Expectimax+{Path(args.genome).stem}", str(Path(args.genome).resolve())),
    ]

    for label, gpath in configs:
        t0 = time.perf_counter()
        tasks = [(gpath, s, args.beam) for s in seeds]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = list(pool.map(_run_seed, tasks))
        dt = time.perf_counter() - t0
        scores = [r["score"] for r in runs]
        turns = [r["stats"]["turns"] for r in runs]
        stars = [r["stats"]["star_merges"] for r in runs]
        blast_pct = sum(1 for st in stars if st >= 1) / len(runs) * 100.0
        print(
            f"[{label}] ({args.seeds}局, {dt:.1f}s) | "
            f"平均分={statistics.mean(scores):.1f} | 中位分={statistics.median(scores):.1f} | "
            f"最高分={max(scores)} | 平均回合={statistics.mean(turns):.1f} | "
            f"平均星爆={statistics.mean(stars):.2f}次 | 星爆局占比={blast_pct:.1f}%"
        )


if __name__ == "__main__":
    main()
