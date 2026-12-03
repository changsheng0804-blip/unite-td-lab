"""Tier 0 baseline & Expectimax search benchmark runner for UNITE!."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from engine import (
    ExpectimaxPolicy,
    FastHeuristicPolicy,
    GreedyScorePolicy,
    HeuristicAfterstatePolicy,
    Policy,
    RandomPolicy,
    UniteEngine,
    salted_seed,
)


def make_policy(spec: str) -> Policy:
    """Instantiate a policy by canonical name for multiprocessing safety."""
    if spec == "Random":
        return RandomPolicy(seed=42)
    if spec == "GreedyScore":
        return GreedyScorePolicy()
    if spec == "Heuristic(No-Reroll)":
        return HeuristicAfterstatePolicy(use_reroll=False)
    if spec == "Heuristic(3-Rerolls)":
        return HeuristicAfterstatePolicy(use_reroll=True)
    if spec == "FastHeuristic(No-Reroll)":
        return FastHeuristicPolicy(use_reroll=False)
    if spec == "FastHeuristic(3-Rerolls)":
        return FastHeuristicPolicy(use_reroll=True)
    if spec == "Expectimax(No-Reroll)":
        return ExpectimaxPolicy(beam_width=8, use_reroll=False)
    if spec == "Expectimax(3-Rerolls)":
        return ExpectimaxPolicy(beam_width=8, use_reroll=True)
    raise ValueError(f"Unknown policy spec: {spec}")


def play_episode(
    policy: Policy,
    seed: int,
    max_turns: int = 5000,
    max_rerolls_guard: int = 10,
    record_history: bool = False,
) -> dict[str, Any]:
    """Run one complete game episode and return collected diagnostics."""
    # UNITE_SECRET_SALT (referee-only) maps public seed ids to unguessable stream seeds,
    # so baselines can be compared against MCP agents on exactly the same deals.
    eng = UniteEngine(seed=salted_seed(seed, os.environ.get("UNITE_SECRET_SALT")), record_history=record_history)
    policy.reset()

    reroll_guard = 0
    while not eng.game_over and eng.turn < max_turns:
        action = policy.select_action(eng)
        res = eng.step(action)
        if not res.ok:
            raise RuntimeError(
                f"Policy {policy.name} produced illegal action {action}: {res.error_message}"
            )
        if action.kind == "reroll":
            reroll_guard += 1
            if reroll_guard > max_rerolls_guard:
                raise RuntimeError("Reroll guard exceeded")

    return {
        "seed": seed,
        "score": eng.score,
        "stats": eng.stats.to_dict(),
        "engine": eng if record_history else None,
    }


def _worker_play(args: tuple[str, int, str]) -> dict[str, Any]:
    """Top-level multiprocessing worker for running one seed."""
    policy_spec, seed, replay_path = args
    policy = make_policy(policy_spec)
    record = bool(replay_path)
    res = play_episode(policy, seed=seed, record_history=record)
    if record and res["engine"] is not None:
        res["engine"].save_history_jsonl(replay_path)
        res["engine"] = None
    return res


def summarize_results(policy_name: str, runs: list[dict[str, Any]], elapsed_sec: float) -> dict[str, Any]:
    """Aggregate multi-seed benchmark metrics."""
    n = len(runs)
    scores = [r["score"] for r in runs]
    turns = [r["stats"]["turns"] for r in runs]
    merges = [r["stats"]["total_merges"] for r in runs]
    chains = [r["stats"]["chain_merges"] for r in runs]
    stars = [r["stats"]["star_merges"] for r in runs]
    blast_cleared = [r["stats"]["star_blast_cells_cleared"] for r in runs]
    cells_placed = [r["stats"]["total_cells_placed"] for r in runs]
    rerolls_used = [r["stats"]["rerolls_used"] for r in runs]
    rerolls_open = [r["stats"]["rerolls_used_open_board"] for r in runs]
    rerolls_left = [r["stats"]["rerolls_left"] for r in runs]
    rerolls_adj = [r["stats"]["rerolls_used_with_adjacent_empty"] for r in runs]
    forced_singles = [r["stats"]["forced_single_spawns"] for r in runs]
    max_tiles = [r["stats"]["max_tile_reached"] for r in runs]

    total_merges_sum = sum(merges)
    total_stars_sum = sum(stars)
    total_cells_sum = sum(cells_placed)
    total_rerolls_sum = sum(rerolls_used)

    return {
        "policy": policy_name,
        "games": n,
        "mean_score": statistics.mean(scores),
        "sd_score": statistics.stdev(scores) if n > 1 else 0.0,
        "ci95_score": 1.96 * statistics.stdev(scores) / n ** 0.5 if n > 1 else 0.0,
        "median_score": statistics.median(scores),
        "max_score": max(scores),
        "mean_turns": statistics.mean(turns),
        "mean_merges": statistics.mean(merges),
        "chain_rate": (sum(chains) / total_merges_sum * 100.0) if total_merges_sum else 0.0,
        "mean_stars": statistics.mean(stars),
        "avg_blast_clear": (sum(blast_cleared) / total_stars_sum) if total_stars_sum else 0.0,
        "score_per_cell": (sum(scores) / total_cells_sum) if total_cells_sum else 0.0,
        "mean_rerolls_used": statistics.mean(rerolls_used),
        "open_board_reroll_pct": (sum(rerolls_open) / total_rerolls_sum * 100.0) if total_rerolls_sum else 0.0,
        "unused_rerolls_at_death": statistics.mean(rerolls_left),
        "adj_window_reroll_pct": (sum(rerolls_adj) / total_rerolls_sum * 100.0) if total_rerolls_sum else 0.0,
        "mean_forced_singles": statistics.mean(forced_singles),
        "reach_star_pct": sum(1 for m in max_tiles if m >= 7) / n * 100.0,
        "star_blast_game_pct": sum(1 for st in stars if st >= 1) / n * 100.0,
        "elapsed_sec": elapsed_sec,
        "games_per_sec": n / elapsed_sec if elapsed_sec > 0 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run UNITE! Tier 0 baseline & Expectimax benchmarks.")
    # Seeds 1-99 are the DEV range (heuristics may be tuned on them).
    # Report results on the HELD-OUT range (default 1001+), never on dev seeds.
    parser.add_argument("--seeds", type=int, default=200, help="Number of fixed seeds to evaluate (>=200 for claims).")
    parser.add_argument("--seed-start", type=int, default=1001, help="Starting seed (1001+ = held-out).")
    parser.add_argument("--suite", choices=("basic", "full"), default="full", help="Policy suite to run.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--save-replays", type=str, default="", help="Optional directory to save sample JSONL replays.")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to write full benchmark JSON.")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    if args.suite == "basic":
        policy_specs = [
            "Random",
            "GreedyScore",
            "Heuristic(No-Reroll)",
            "Heuristic(3-Rerolls)",
        ]
    else:
        policy_specs = [
            "Random",
            "GreedyScore",
            "Heuristic(3-Rerolls)",
            "FastHeuristic(3-Rerolls)",
            "Expectimax(No-Reroll)",
            "Expectimax(3-Rerolls)",
        ]

    summaries: list[dict[str, Any]] = []
    per_policy_runs: dict[str, list[dict[str, Any]]] = {}
    replay_dir = Path(args.save_replays) if args.save_replays else None

    for spec in policy_specs:
        t0 = time.perf_counter()
        tasks: list[tuple[str, int, str]] = []
        for idx, s in enumerate(seeds):
            rpath = ""
            if replay_dir is not None and idx == 0:
                safe_name = spec.replace("(", "_").replace(")", "").replace(" ", "_")
                rpath = str(replay_dir / f"{safe_name}_seed{s}.jsonl")
            tasks.append((spec, s, rpath))

        if args.workers > 1 and spec != "Random":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                runs = list(pool.map(_worker_play, tasks))
        else:
            runs = [_worker_play(t) for t in tasks]

        dt = time.perf_counter() - t0
        summaries.append(summarize_results(spec, runs, dt))
        per_policy_runs[spec] = runs

    print(
        f"\nUNITE! 基线评测结果（Seeds {args.seed_start}..{args.seed_start + args.seeds - 1}, "
        f"共 {args.seeds} 局, suite={args.suite}）\n"
    )
    headers = [
        "Policy",
        "MeanScore",
        "±95%CI",
        "Median",
        "MaxScore",
        "MeanTurns",
        "Chain%",
        "MeanStars",
        "BlastGame%",
        "BlastClear",
        "Score/Cell",
        "RerollUsed",
        "UnusedDeath",
        "AdjWin%",
        "Speed(g/s)",
    ]
    rows = [
        [
            s["policy"],
            f"{s['mean_score']:.1f}",
            f"±{s['ci95_score']:.1f}",
            f"{s['median_score']:.1f}",
            f"{s['max_score']}",
            f"{s['mean_turns']:.1f}",
            f"{s['chain_rate']:.1f}%",
            f"{s['mean_stars']:.2f}",
            f"{s['star_blast_game_pct']:.1f}%",
            f"{s['avg_blast_clear']:.2f}",
            f"{s['score_per_cell']:.2f}",
            f"{s['mean_rerolls_used']:.2f}",
            f"{s['unused_rerolls_at_death']:.2f}",
            f"{s['adj_window_reroll_pct']:.1f}%",
            f"{s['games_per_sec']:.1f}",
        ]
        for s in summaries
    ]

    col_widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    print("| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |")
    print("| " + " | ".join("-" * col_widths[i] for i in range(len(headers))) + " |")
    for r in rows:
        print("| " + " | ".join(r[i].ljust(col_widths[i]) for i in range(len(headers))) + " |")

    print("\n补充诊断：")
    for s in summaries:
        print(
            f"- {s['policy']}: 到星率(≥1★)={s['reach_star_pct']:.1f}%, "
            f"引发星爆率={s['star_blast_game_pct']:.1f}%, "
            f"开阔盘面重抽(空位≥13)={s['open_board_reroll_pct']:.1f}%, "
            f"平均孤岛单块={s['mean_forced_singles']:.2f}次/局"
        )

    # Paired comparisons (same seeds => common random numbers, much tighter than unpaired CIs)
    names = [s["policy"] for s in summaries]
    if len(names) >= 2:
        print("\n相邻策略配对差（同 seed，均值 ±95%CI，胜局数）：")
        for a, b in zip(names[1:], names[:-1]):
            da = {r["seed"]: r["score"] for r in per_policy_runs[a]}
            db = {r["seed"]: r["score"] for r in per_policy_runs[b]}
            diffs = [da[k] - db[k] for k in da]
            if len(diffs) > 1:
                m = statistics.mean(diffs)
                ci = 1.96 * statistics.stdev(diffs) / len(diffs) ** 0.5
                wins = sum(1 for d in diffs if d > 0)
                print(f"- {a} − {b}: {m:+.1f} ±{ci:.1f}（{wins}/{len(diffs)} 局更高）")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seed_start": args.seed_start,
            "seeds_count": args.seeds,
            "suite": args.suite,
            "summaries": summaries,
            "runs": per_policy_runs,
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\n已保存评测结果 JSON: {out_path}")


if __name__ == "__main__":
    main()
