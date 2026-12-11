"""Analyze per-turn trace JSONL produced by v4_eval.py --trace.

Reports:
  1. Empty-count distribution across all turns (for T1.3 / T2.1 diagnostics)
  2. Reroll empty-count distribution
  3. §14 Critical Fork analysis (6/★ progress vs normal merge), stratified by empty bucket & §14.2 flags
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze V4 trace JSONL.")
    ap.add_argument("trace_file", type=Path)
    args = ap.parse_args()

    empty_hist: Counter[str] = Counter()
    reroll_empty: Counter[int] = Counter()
    total_turns = 0
    forks_by_bucket: dict[tuple[str, str], list[int]] = defaultdict(list)
    forks_total = 0

    with args.trace_file.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            total_turns += 1
            emp = int(r["empty"])
            if emp <= 4:
                eb = "empty<=4"
            elif emp <= 8:
                eb = "empty 5..8"
            elif emp <= 12:
                eb = "empty 9..12"
            else:
                eb = "empty>=13"
            empty_hist[eb] += 1

            if r["action"] == "reroll":
                reroll_empty[emp] += 1

            fk = r.get("fork")
            if fk is not None:
                forks_total += 1
                f_eb = "endgame(<=6)" if emp <= 6 else ("tight(7..10)" if emp <= 10 else "open(>=11)")
                forks_by_bucket[(f_eb, fk["chosen"])].append(int(fk["turns_after"]))

    print(f"=== Trace Analysis: {args.trace_file.name} ({total_turns} turns) ===")
    print("\n1. Turn Empty-Count Distribution:")
    for k in ("empty<=4", "empty 5..8", "empty 9..12", "empty>=13"):
        c = empty_hist[k]
        print(f"  {k:12s}: {c:6d} ({100.0 * c / max(1, total_turns):5.1f}%)")

    print("\n2. Rerolls by Empty Count:")
    for emp in sorted(reroll_empty):
        print(f"  empty={emp:2d}: {reroll_empty[emp]:4d}")

    print(f"\n3. §14 Critical Forks (both 6/★ progress & normal merge available): {forks_total} turns")
    for f_eb in ("endgame(<=6)", "tight(7..10)", "open(>=11)"):
        print(f"  [{f_eb}]")
        for cat in ("star_blast", "star_build", "normal_merge", "other"):
            vals = forks_by_bucket.get((f_eb, cat), [])
            if vals:
                print(
                    f"    {cat:13s}: n={len(vals):4d} | mean turns_after={sum(vals)/len(vals):6.1f} "
                    f"| median={statistics.median(vals):5.1f}"
                )


if __name__ == "__main__":
    main()
