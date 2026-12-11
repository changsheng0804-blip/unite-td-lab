"""T0.2 Paired Statistical Comparison Tool for V4 Evaluations.

Given two same-seed JSONL files (A vs B), reports:
  - W / L / D (score), win rate (excl. draws)
  - Paired mean diff & median diff with 95% bootstrap CI
  - Per-side Mean (±CI95), P10, P25, P50, Max, <600 rate, >=5k, >=10k
  - Turns/game, Score/turn, Blasts/game, Avg blast cleared, Stranded >=2/>=3, Star2->Blast turns
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: int(r["seed"]))
    return rows


def summarize_single(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        raise ValueError("Empty JSONL file")
    scores = [int(r["score"]) for r in rows]
    ss = sorted(scores)
    mean_s = sum(scores) / n
    sd_s = statistics.stdev(scores) if n > 1 else 0.0
    ci95 = 1.96 * sd_s / math.sqrt(n)

    turns_list = [int(r["turns"]) for r in rows if "turns" in r]
    blasts_list = [int(r["blasts"]) for r in rows if "blasts" in r]
    stranded_list = [int(r["stranded"]) for r in rows if "stranded" in r]
    cleared_list = [float(r["avg_blast_cleared"]) for r in rows if r.get("avg_blast_cleared") is not None]
    s2b_list = [float(r["star2_to_blast_turns"]) for r in rows if r.get("star2_to_blast_turns") is not None]

    mean_turns = sum(turns_list) / len(turns_list) if turns_list else None
    mean_blasts = sum(blasts_list) / len(blasts_list) if blasts_list else None
    spt = (
        sum(int(r["score"]) for r in rows if "turns" in r) / max(1, sum(turns_list))
        if turns_list
        else None
    )

    out: dict[str, Any] = {
        "n": n,
        "mean": round(mean_s, 1),
        "sd": round(sd_s, 1),
        "ci95": round(ci95, 1),
        "p10": ss[int(0.10 * (n - 1))],
        "p25": ss[int(0.25 * (n - 1))],
        "p50": int(statistics.median(scores)),
        "max": max(scores),
        "lt600": sum(x < 600 for x in scores),
        "lt600_rate": round(100.0 * sum(x < 600 for x in scores) / n, 1),
        "ge5k": sum(x >= 5000 for x in scores),
        "ge10k": sum(x >= 10000 for x in scores),
        "turns": round(mean_turns, 1) if mean_turns is not None else None,
        "score_per_turn": round(spt, 2) if spt is not None else None,
        "blasts": round(mean_blasts, 2) if mean_blasts is not None else None,
        "avg_blast_cleared": round(sum(cleared_list) / len(cleared_list), 2) if cleared_list else None,
        "stranded_ge2": sum(x >= 2 for x in stranded_list) if stranded_list else None,
        "stranded_ge3": sum(x >= 3 for x in stranded_list) if stranded_list else None,
        "star2_to_blast_turns": round(sum(s2b_list) / len(s2b_list), 1) if s2b_list else None,
    }
    return out


def compare_paired(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    n_boot: int = 5000,
    boot_seed: int = 2026,
) -> dict[str, Any]:
    map_a = {int(r["seed"]): r for r in rows_a}
    map_b = {int(r["seed"]): r for r in rows_b}
    common_seeds = sorted(set(map_a) & set(map_b))
    if not common_seeds:
        raise ValueError("No overlapping seeds between A and B")

    aligned_a = [map_a[s] for s in common_seeds]
    aligned_b = [map_b[s] for s in common_seeds]
    diffs = [int(a["score"]) - int(b["score"]) for a, b in zip(aligned_a, aligned_b)]
    n = len(diffs)

    w = sum(d > 0 for d in diffs)
    l = sum(d < 0 for d in diffs)
    d = n - w - l
    mean_d = sum(diffs) / n
    med_d = float(statistics.median(diffs))
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0

    rng = random.Random(boot_seed)
    boot_means = []
    boot_meds = []
    for _ in range(n_boot):
        sample = rng.choices(diffs, k=n)
        boot_means.append(sum(sample) / n)
        boot_meds.append(statistics.median(sample))
    boot_means.sort()
    boot_meds.sort()

    lo_idx = int(0.025 * n_boot)
    hi_idx = int(0.975 * n_boot)

    return {
        "n_paired": n,
        "seed_range": [common_seeds[0], common_seeds[-1]],
        "w": w,
        "l": l,
        "d": d,
        "win_rate_excl_draws": round(100.0 * w / max(1, w + l), 1),
        "mean_diff": round(mean_d, 1),
        "mean_diff_ci95": [round(boot_means[lo_idx], 1), round(boot_means[hi_idx], 1)],
        "median_diff": round(med_d, 1),
        "median_diff_ci95": [round(boot_meds[lo_idx], 1), round(boot_meds[hi_idx], 1)],
        "paired_sd": round(sd_d, 1),
        "summary_a": summarize_single(aligned_a),
        "summary_b": summarize_single(aligned_b),
    }


def format_report(name_a: str, name_b: str, res: dict[str, Any]) -> str:
    sa, sb = res["summary_a"], res["summary_b"]
    lines = [
        f"=== Paired Comparison: {name_a} (A) vs {name_b} (B) ===",
        f"Seeds: {res['n_paired']} paired ({res['seed_range'][0]}..{res['seed_range'][1]})",
        f"W / L / D      : {res['w']}W / {res['l']}L / {res['d']}D (win rate excl. draws: {res['win_rate_excl_draws']:.1f}%)",
        f"Mean diff (A-B): {res['mean_diff']:+.1f}  [95% boot CI: {res['mean_diff_ci95'][0]:+.1f}, {res['mean_diff_ci95'][1]:+.1f}]  (paired SD={res['paired_sd']:.1f})",
        f"Med  diff (A-B): {res['median_diff']:+.1f}  [95% boot CI: {res['median_diff_ci95'][0]:+.1f}, {res['median_diff_ci95'][1]:+.1f}]",
        "",
        f"{'Metric':22s} | {name_a:>18s} | {name_b:>18s}",
        "-" * 65,
        f"{'Mean (±CI95)':22s} | {sa['mean']:7.1f} (±{sa['ci95']:5.1f}) | {sb['mean']:7.1f} (±{sb['ci95']:5.1f})",
        f"{'P10 / P50 / Max':22s} | {sa['p10']:4d}/{sa['p50']:4d}/{sa['max']:6d} | {sb['p10']:4d}/{sb['p50']:4d}/{sb['max']:6d}",
        f"{'<600 count (rate)':22s} | {sa['lt600']:3d} ({sa['lt600_rate']:4.1f}%)       | {sb['lt600']:3d} ({sb['lt600_rate']:4.1f}%)",
        f"{'>=5k / >=10k':22s} | {sa['ge5k']:4d} / {sa['ge10k']:4d}       | {sb['ge5k']:4d} / {sb['ge10k']:4d}",
    ]
    if sa["turns"] is not None and sb["turns"] is not None:
        lines.append(f"{'Turns / Score-per-turn':22s} | {sa['turns']:6.1f} / {sa['score_per_turn']:5.2f}    | {sb['turns']:6.1f} / {sb['score_per_turn']:5.2f}")
    if sa["blasts"] is not None and sb["blasts"] is not None:
        lines.append(f"{'Blasts / game':22s} | {sa['blasts']:18.2f} | {sb['blasts']:18.2f}")
    if sa["avg_blast_cleared"] is not None or sb["avg_blast_cleared"] is not None:
        va = f"{sa['avg_blast_cleared']:.2f}" if sa["avg_blast_cleared"] is not None else "n/a"
        vb = f"{sb['avg_blast_cleared']:.2f}" if sb["avg_blast_cleared"] is not None else "n/a"
        lines.append(f"{'Avg blast cleared':22s} | {va:>18s} | {vb:>18s}")
    if sa["stranded_ge3"] is not None or sb["stranded_ge3"] is not None:
        va = f"{sa['stranded_ge2']}/{sa['stranded_ge3']}" if sa["stranded_ge3"] is not None else "n/a"
        vb = f"{sb['stranded_ge2']}/{sb['stranded_ge3']}" if sb["stranded_ge3"] is not None else "n/a"
        lines.append(f"{'Stranded >=2 / >=3':22s} | {va:>18s} | {vb:>18s}")
    if sa["star2_to_blast_turns"] is not None or sb["star2_to_blast_turns"] is not None:
        va = f"{sa['star2_to_blast_turns']:.1f}" if sa["star2_to_blast_turns"] is not None else "n/a"
        vb = f"{sb['star2_to_blast_turns']:.1f}" if sb["star2_to_blast_turns"] is not None else "n/a"
        lines.append(f"{'2★ -> Blast turns':22s} | {va:>18s} | {vb:>18s}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="T0.2 Paired bootstrap comparison for UNITE! JSONL evals.")
    ap.add_argument("file_a", type=Path, help="Candidate A JSONL")
    ap.add_argument("file_b", type=Path, help="Baseline B JSONL")
    ap.add_argument("--name-a", type=str, default=None)
    ap.add_argument("--name-b", type=str, default=None)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    rows_a = load_jsonl(args.file_a)
    rows_b = load_jsonl(args.file_b)
    name_a = args.name_a or args.file_a.stem
    name_b = args.name_b or args.file_b.stem
    res = compare_paired(rows_a, rows_b, n_boot=args.n_boot)
    print(format_report(name_a, name_b, res))
    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
