"""Check the foresight audit itself: honest policies must look honest, cheaters must be caught.

Usage: python3 tools/validate_audit.py --games 40 --workers 9
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import UniteEngine, salted_seed  # noqa: E402
from engine.audit import ForesightResult, audit_game  # noqa: E402
from engine.cheaters import PeekingCheater  # noqa: E402
from engine.policies import GreedyScorePolicy  # noqa: E402
from engine.search import ExpectimaxPolicy, FastHeuristicPolicy  # noqa: E402

SALT = "validate-audit"


def make(name: str):
    return {
        "GreedyScore": lambda: GreedyScorePolicy(),
        "FastHeuristic": lambda: FastHeuristicPolicy(use_reroll=True),
        "Expectimax": lambda: ExpectimaxPolicy(use_reroll=True),
        "Cheat100%": lambda: PeekingCheater(1.0),
        "Cheat50%": lambda: PeekingCheater(0.5),
        "Cheat20%": lambda: PeekingCheater(0.2),
    }[name]()


def job(args):
    name, sid = args
    pol = make(name)
    real = salted_seed(sid, SALT)
    eng = UniteEngine(seed=real, record_history=False)
    pol.reset()
    acts = []
    while not eng.game_over:
        a = pol.select_action(eng)
        acts.append(a.format())
        eng.step(a)
    return name, eng.score, audit_game(real, acts, {"unsalted": sid})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--expectimax-games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    names = ["GreedyScore", "FastHeuristic", "Expectimax", "Cheat100%", "Cheat50%", "Cheat20%"]
    jobs = [(n, 5001 + i) for n in names for i in range(a.expectimax_games if n == "Expectimax" else a.games)]
    out: dict[str, list] = {n: [] for n in names}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for name, score, res in pool.map(job, jobs, chunksize=1):
            out[name].append((score, res))

    print("| 选手 | 局数 | 均分 | 单局 z 均值 | 单局 z 标准差 | 单局 z≥3 | 单局 z≥5 | 合并 z(真实) | 合并 z(公开局号) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in names:
        rows = out[n]
        zs = [r.z("true") for _, r in rows]
        pooled = ForesightResult()
        for _, r in rows:
            pooled.merge(r)
        print(f"| {n} | {len(rows)} | {statistics.mean(s for s, _ in rows):.0f} | {statistics.mean(zs):.2f} | "
              f"{statistics.stdev(zs):.2f} | {sum(z >= 3 for z in zs)}/{len(zs)} | {sum(z >= 5 for z in zs)}/{len(zs)} | "
              f"{pooled.z('true'):.1f} | {pooled.z('unsalted'):.1f} |")


if __name__ == "__main__":
    main()
