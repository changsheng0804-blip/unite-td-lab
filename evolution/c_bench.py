"""Benchmark C-Accelerated True 3-Ply Full-Board / 4-Ply Endgame Expectimax + 2-Ply DP Reroll."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import STAR_NUM, UniteEngine
from engine.c_search import CExpectimaxPolicy

INNER_3X3 = {(x, y) for y in (1, 2, 3) for x in (1, 2, 3)}


def _run_one(args: tuple[int, int, int, float]) -> dict[str, Any]:
    seed, eval_mode, search_mode, discount = args
    pol = CExpectimaxPolicy(eval_mode=eval_mode, search_mode=search_mode, discount=discount)
    eng = UniteEngine(seed=seed, record_history=False)

    bystanders: list[int] = []
    freed: list[int] = []
    inner = 0
    blasts = 0

    while not eng.game_over and eng.turn < 4000:
        act = pol.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"Illegal action {act}: {res.error_message}")
        for ev in res.events:
            if ev["type"] == "explosion":
                blasts += 1
                bystanders.append(max(0, ev["blast_cleared_count"] - 1))
                freed.append(ev["total_removed_count"])
                c = ev["center"]
                cx = "ABCDE".index(c[0])
                cy = int(c[1]) - 1
                if (cx, cy) in INNER_3X3:
                    inner += 1

    stars_left = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
    return {
        "seed": seed,
        "score": eng.score,
        "turns": eng.turn,
        "blasts": blasts,
        "bystanders": bystanders,
        "freed": freed,
        "inner": inner,
        "stars_left": stars_left,
    }


def eval_config(label: str, eval_mode: int, search_mode: int, discount: float, seeds: list[int], workers: int) -> None:
    t0 = time.perf_counter()
    tasks = [(s, eval_mode, search_mode, discount) for s in seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_run_one, tasks))
    dt = time.perf_counter() - t0

    n = len(rows)
    scores = sorted(r["score"] for r in rows)
    mean_s = statistics.mean(scores)
    cv = (statistics.stdev(scores) / mean_s) if n > 1 and mean_s > 0 else 0.0
    p10 = scores[int(round((n - 1) * 0.10))]
    p25 = scores[int(round((n - 1) * 0.25))]
    p50 = scores[int(round((n - 1) * 0.50))]
    mx = scores[-1]

    blasts = [r["blasts"] for r in rows]
    b1 = sum(1 for b in blasts if b >= 1)
    b2 = sum(1 for b in blasts if b >= 2)
    b3 = sum(1 for b in blasts if b >= 3)
    c12 = (b2 / b1 * 100.0) if b1 else 0.0
    c23 = (b3 / b2 * 100.0) if b2 else 0.0
    tot_b = sum(blasts)
    tot_in = sum(r["inner"] for r in rows)
    all_fr = [x for r in rows for x in r["freed"]]
    all_by = [x for r in rows for x in r["bystanders"]]
    d2s = sum(1 for r in rows if r["stars_left"] >= 2)

    print(
        f"| {label:<32} | {mean_s:6.1f} | {p10:3d}/{p25:3d}/{p50:4d} | {mx:4d} | {cv:.2f} | "
        f"{statistics.mean(blasts):4.2f} | {b1/n*100:5.1f}% | {b2/n*100:5.1f}% | {b3/n*100:5.1f}% | "
        f"{c12:5.1f}% | {c23:5.1f}% | {statistics.mean(all_fr) if all_fr else 0:3.1f}({statistics.mean(all_by) if all_by else 0:3.1f}) | "
        f"{(tot_in/tot_b*100 if tot_b else 0):5.1f}% | {d2s/n*100:5.1f}% | {dt:5.1f}s |"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    seeds = list(range(1, 61)) + list(range(101, 141)) if args.seeds == 100 else list(range(1, 1 + args.seeds))

    print(f"\n=== C 加速真 3 步全盘 / 4 步残局前瞻 + 2 步 DP 期望重抽 专项体检（{len(seeds)} 局） ===\n")
    print("| 策略                             |   均分 | P10/P25/P50  | 最高 | 波动 | 均爆 |  ≥1爆  |  ≥2爆  |  ≥3爆  | 1→2续  | 2→3续  | 清格(杂) | 内圈炸 | 死滞2★ |  耗时  |")
    print("|----------------------------------|--------|--------------|------|------|------|--------|--------|--------|--------|--------|----------|--------|--------|--------|")
    eval_config("C-2ply+3end (continuity)", 0, 1, 0.90, seeds, args.workers)
    eval_config("C-3plyFull+4end (continuity)", 0, 2, 0.90, seeds, args.workers)
    eval_config("C-3plyFull+4end (antistrand)", 1, 2, 0.90, seeds, args.workers)


if __name__ == "__main__":
    main()
