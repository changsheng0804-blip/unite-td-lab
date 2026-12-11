"""100-seed Star-Explosion Continuity & Stability Auditor for UNITE! strategies."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import ExpectimaxPolicy, STAR_NUM, UniteEngine
from evolution.genome import GenomePolicy, load_genome_module

INNER_3X3 = {
    (1, 1), (2, 1), (3, 1),
    (1, 2), (2, 2), (3, 2),
    (1, 3), (2, 3), (3, 3),
}


def _audit_one_seed(args: tuple[str, int, bool, int, bool, bool]) -> dict[str, Any]:
    gpath, seed, use_expectimax, beam, calibrated_reroll, endgame_3ply = args
    if use_expectimax:
        mod = load_genome_module(gpath)
        policy = ExpectimaxPolicy(
            beam_width=beam,
            use_reroll=True,
            eval_fn=mod.score_afterstate,
            name=f"Expectimax+{Path(gpath).stem}",
            calibrated_reroll=calibrated_reroll,
            endgame_3ply=endgame_3ply,
        )
    else:
        policy = GenomePolicy(gpath)

    eng = UniteEngine(seed=seed, record_history=False)
    blast_turns: list[int] = []
    bystander_clears: list[int] = []
    total_freed: list[int] = []
    inner_blasts = 0
    reroll_guard = 0

    while not eng.game_over and eng.turn < 4000:
        act = policy.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"Illegal action {act}: {res.error_message}")
        if act.kind == "reroll":
            reroll_guard += 1
            if reroll_guard > 10:
                break
        for ev in res.events:
            if ev["type"] == "explosion":
                blast_turns.append(eng.turn)
                # blast_cleared_count includes the center star itself (1) + bystander tiles
                bystander_clears.append(max(0, ev["blast_cleared_count"] - 1))
                total_freed.append(ev["total_removed_count"])
                c = ev["center"]
                cx = "ABCDE".index(c[0])
                cy = int(c[1]) - 1
                if (cx, cy) in INNER_3X3:
                    inner_blasts += 1

    stars_left = sum(1 for row in eng.grid for v in row if v == STAR_NUM)
    return {
        "seed": seed,
        "score": eng.score,
        "turns": eng.turn,
        "blasts": len(blast_turns),
        "blast_turns": blast_turns,
        "bystander_clears": bystander_clears,
        "total_freed": total_freed,
        "inner_blasts": inner_blasts,
        "stars_left": stars_left,
        "rerolls_left": eng.rerolls_left,
    }


def _corr(xs: list[float], ys: list[float]) -> float:
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def audit_genome(
    gpath: str,
    seeds: list[int],
    workers: int = 8,
    use_expectimax: bool = False,
    beam: int = 6,
    calibrated_reroll: bool = False,
    endgame_3ply: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = [
        (str(Path(gpath).resolve()), s, use_expectimax, beam, calibrated_reroll, endgame_3ply)
        for s in seeds
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_audit_one_seed, tasks))
    else:
        rows = [_audit_one_seed(t) for t in tasks]
    dt = time.perf_counter() - t0

    n = len(rows)
    scores_sorted = sorted(r["score"] for r in rows)
    mean_s = statistics.mean(scores_sorted)
    std_s = statistics.stdev(scores_sorted) if n > 1 else 0.0
    cv = std_s / mean_s if mean_s > 0 else 0.0

    def pct(p: float) -> int:
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return scores_sorted[idx]

    blasts = [r["blasts"] for r in rows]
    b0 = sum(1 for b in blasts if b == 0)
    b1 = sum(1 for b in blasts if b >= 1)
    b2 = sum(1 for b in blasts if b >= 2)
    b3 = sum(1 for b in blasts if b >= 3)
    b4 = sum(1 for b in blasts if b >= 4)

    all_byst = [c for r in rows for c in r["bystander_clears"]]
    all_freed = [c for r in rows for c in r["total_freed"]]
    total_blasts = sum(blasts)
    total_inner = sum(r["inner_blasts"] for r in rows)
    died_2star = sum(1 for r in rows if r["stars_left"] >= 2)
    died_0b_2star = sum(1 for r in rows if r["blasts"] == 0 and r["stars_left"] >= 2)
    gaps = [
        bt[i + 1] - bt[i]
        for r in rows
        for bt in [r["blast_turns"]]
        for i in range(len(bt) - 1)
    ]

    label = f"Expectimax+{Path(gpath).stem}" if use_expectimax else Path(gpath).stem
    return {
        "name": label,
        "games": n,
        "elapsed": round(dt, 1),
        "mean_score": round(mean_s, 1),
        "cv": round(cv, 2),
        "p10": pct(0.10),
        "p25": pct(0.25),
        "p50": pct(0.50),
        "p90": pct(0.90),
        "max_score": scores_sorted[-1],
        "mean_turns": round(statistics.mean(r["turns"] for r in rows), 1),
        "mean_blasts": round(statistics.mean(blasts), 2),
        "p_ge1": round(b1 / n * 100.0, 1),
        "p_ge2": round(b2 / n * 100.0, 1),
        "p_ge3": round(b3 / n * 100.0, 1),
        "p_ge4": round(b4 / n * 100.0, 1),
        "zero_blast_pct": round(b0 / n * 100.0, 1),
        "cont_2_given_1": round(b2 / b1 * 100.0, 1) if b1 else 0.0,
        "cont_3_given_2": round(b3 / b2 * 100.0, 1) if b2 else 0.0,
        "avg_total_freed": round(statistics.mean(all_freed), 2) if all_freed else 0.0,
        "avg_bystander_cleared": round(statistics.mean(all_byst), 2) if all_byst else 0.0,
        "inner_blast_pct": round(total_inner / total_blasts * 100.0, 1) if total_blasts else 0.0,
        "avg_gap_turns": round(statistics.mean(gaps), 1) if gaps else 0.0,
        "died_2star_pct": round(died_2star / n * 100.0, 1),
        "died_0b_2star_pct": round(died_0b_2star / n * 100.0, 1),
        "corr_blast_score": round(_corr([float(b) for b in blasts], [float(r["score"]) for r in rows]), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="100-seed Star-Explosion Continuity Auditor.")
    parser.add_argument("genomes", nargs="+", help="Genome .py paths to audit.")
    parser.add_argument("--seeds", type=int, default=100, help="100 = 1..60 + 101..140; else 1..N.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--expectimax", action="store_true", help="Wrap genomes in 2-ply Expectimax.")
    parser.add_argument("--beam", type=int, default=6)
    parser.add_argument("--calibrated-reroll", action="store_true", help="Use scale-calibrated EV reroll.")
    parser.add_argument("--endgame-3ply", action="store_true", help="Use selective 3-ply search when empty<=5.")
    args = parser.parse_args()

    if args.seeds == 100:
        seeds = list(range(1, 61)) + list(range(101, 141))
    else:
        seeds = list(range(1, 1 + args.seeds))

    results = [
        audit_genome(
            g,
            seeds,
            workers=args.workers,
            use_expectimax=args.expectimax,
            beam=args.beam,
            calibrated_reroll=args.calibrated_reroll,
            endgame_3ply=args.endgame_3ply,
        )
        for g in args.genomes
    ]

    print(f"\n=== 星爆连续性与稳定性专项体检（{len(seeds)} 局） ===\n")
    headers = [
        "策略",
        "均分",
        "P10/P25/P50",
        "最高",
        "波动CV",
        "均星爆",
        "≥1星爆",
        "≥2星爆",
        "≥3星爆",
        "1→2续爆",
        "2→3续爆",
        "总清格(杂块)",
        "内圈炸%",
        "死滞≥2★",
    ]
    rows_str = [
        [
            r["name"],
            f"{r['mean_score']:.1f}",
            f"{r['p10']}/{r['p25']}/{r['p50']}",
            f"{r['max_score']}",
            f"{r['cv']:.2f}",
            f"{r['mean_blasts']:.2f}",
            f"{r['p_ge1']:.1f}%",
            f"{r['p_ge2']:.1f}%",
            f"{r['p_ge3']:.1f}%",
            f"{r['cont_2_given_1']:.1f}%",
            f"{r['cont_3_given_2']:.1f}%",
            f"{r['avg_total_freed']:.1f}({r['avg_bystander_cleared']:.1f})",
            f"{r['inner_blast_pct']:.1f}%",
            f"{r['died_2star_pct']:.1f}%",
        ]
        for r in results
    ]
    w = [max(len(h), *(len(row[i]) for row in rows_str)) for i, h in enumerate(headers)]
    print("| " + " | ".join(h.ljust(w[i]) for i, h in enumerate(headers)) + " |")
    print("| " + " | ".join("-" * w[i] for i in range(len(headers))) + " |")
    for row in rows_str:
        print("| " + " | ".join(row[i].ljust(w[i]) for i in range(len(headers))) + " |")


if __name__ == "__main__":
    main()
