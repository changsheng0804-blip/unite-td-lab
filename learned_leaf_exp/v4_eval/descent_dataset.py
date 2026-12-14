"""Aggregate descent episodes into an escape-training dataset & paired CRN comparator.

Input : descent_sim.py JSONL (entry x deal x rep), plus optional `--entries` bank
        containing full board snapshots (`grid, tags, tc, piece`).
Output: one row per descent entry, with unambiguous failure/recovery naming:
          - fail_hat    = 1 - stable_hat  (PRIMARY danger label, aligned with E-037 q(s))
          - died_rate   = P(died before stabilizing)
          - timeout_rate= P(hit max_turns without dying or stabilizing)
          - recover_hat = P(touched >=12 at least once)
          - stable5_hat = P(stayed >=12 for 5 turns)
          - stable_hat  = P(stayed >=12 for `stable_turns` turns)
          - layer reach rates (min_empty <= 8 / <= 6 / <= 4 / <= 2 / 0)
          - entry features (empty0, stars0, adj0, rr0, v_leaf, mu1_net, p_stall)
          - full board state (`grid, tags, tc, piece`) when `--entries` is provided
        plus a seed-disjoint train/val split (no entry leaks across splits).

Optional `--compare <baseline.jsonl>` runs a paired entry-level CRN bootstrap test
against a baseline descent run (for E-043 Criterion #1: >=15% relative failure drop
with 95% CI lower bound > 0).

Usage:
  python3 v4_eval/descent_dataset.py --in /tmp/descents.jsonl \
      --entries /tmp/entries.jsonl --out-dir /tmp/ds --val-frac 0.3

  python3 v4_eval/descent_dataset.py --in /tmp/descents_cand.jsonl \
      --compare /tmp/descents_base.jsonl --out-dir /tmp/ds_cmp
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path


def icc_binary(groups: list[list[int]]) -> float:
    k = len(groups)
    N = sum(len(g) for g in groups)
    if k < 2 or N <= k:
        return float("nan")
    grand = sum(sum(g) for g in groups) / N
    msb = sum(len(g) * (st.mean(g) - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(sum((x - st.mean(g)) ** 2 for x in g) for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return (msb - msw) / den if den else float("nan")


def aggregate_episodes(rows: list[dict], entry_bank: dict[int, dict]) -> tuple[list[dict], dict[int, list[dict]]]:
    by: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["entry_id"]].append(r)

    entries = []
    for eid, g in by.items():
        x = g[0]
        n = len(g)
        recover_hat = sum(r["recover12"] for r in g) / n
        stable_hat = sum(r["stable"] for r in g) / n
        stable5_hat = sum(r.get("stable5", r["stable"]) for r in g) / n
        died_rate = sum(r.get("died", int(r["min_empty"] == 0)) for r in g) / n
        timeout_rate = sum(r.get("timeout", 0) for r in g) / n
        fail_hat = 1.0 - stable_hat
        trs = sorted(r["turns"] for r in g)

        row = dict(
            entry_id=eid,
            seed=x["seed"],
            turn=x["turn"],
            empty0=x["empty0"],
            stars0=x["stars0"],
            adj0=x["adj0"],
            rr0=x["rr0"],
            v_leaf=x["v_leaf"],
            mu1_net=x.get("mu1_net", 0.0),
            p_stall=x.get("p_stall", 0.0),
            n=n,
            fail_hat=fail_hat,
            died_rate=died_rate,
            timeout_rate=timeout_rate,
            recover_hat=recover_hat,
            stable5_hat=stable5_hat,
            stable_hat=stable_hat,
            turns_mean=st.mean(trs),
            turns_p10=trs[int(0.1 * (n - 1))],
            reached8=sum(1 for r in g if r["min_empty"] <= 8) / n,
            reached6=sum(1 for r in g if r["min_empty"] <= 6) / n,
            reached4=sum(1 for r in g if r["min_empty"] <= 4) / n,
            reached2=sum(1 for r in g if r["min_empty"] <= 2) / n,
        )
        snap = entry_bank.get(eid)
        if snap is not None:
            row["grid"] = snap["grid"]
            row["tags"] = snap["tags"]
            row["tc"] = snap["tc"]
            row["piece"] = snap["piece"]
        entries.append(row)
    entries.sort(key=lambda e: (e["seed"], e["turn"]))
    return entries, by


def paired_compare(cand_entries: list[dict], base_entries: list[dict], n_boot: int = 5000) -> None:
    bmap = {e["entry_id"]: e for e in base_entries}
    pairs = [(c, bmap[c["entry_id"]]) for c in cand_entries if c["entry_id"] in bmap]
    if not pairs:
        print("\n[COMPARE] No overlapping entry_ids found.")
        return

    rng = random.Random(20261213)
    k = len(pairs)
    print(f"\n=== Paired CRN Comparison ({k} shared entries) ===")
    for metric in ("fail_hat", "died_rate"):
        b_vals = [b[metric] for _, b in pairs]
        c_vals = [c[metric] for c, _ in pairs]
        b_mean = st.mean(b_vals)
        c_mean = st.mean(c_vals)
        abs_drop = b_mean - c_mean
        rel_drop = (abs_drop / b_mean) if b_mean > 0 else 0.0

        boot_abs = []
        boot_rel = []
        for _ in range(n_boot):
            idxs = [rng.randrange(k) for _ in range(k)]
            bm = sum(b_vals[i] for i in idxs) / k
            cm = sum(c_vals[i] for i in idxs) / k
            boot_abs.append(bm - cm)
            if bm > 0:
                boot_rel.append((bm - cm) / bm)
        boot_abs.sort()
        boot_rel.sort()
        lo_abs, hi_abs = boot_abs[int(0.025 * n_boot)], boot_abs[int(0.975 * n_boot)]
        lo_rel = boot_rel[int(0.025 * len(boot_rel))] if boot_rel else float("nan")
        hi_rel = boot_rel[int(0.975 * len(boot_rel))] if boot_rel else float("nan")
        wins = sum(1 for c, b in pairs if c[metric] < b[metric] - 1e-9)
        losses = sum(1 for c, b in pairs if c[metric] > b[metric] + 1e-9)
        ties = k - wins - losses
        passed = (rel_drop >= 0.15 and lo_abs > 0.0)
        print(
            f"  {metric:10s}: base={b_mean:.4f} -> cand={c_mean:.4f} | "
            f"drop={abs_drop:+.4f} (95% CI [{lo_abs:+.4f}, {hi_abs:+.4f}]) | "
            f"rel={rel_drop * 100:+.1f}% (CI [{lo_rel * 100:+.1f}%, {hi_rel * 100:+.1f}%]) | "
            f"W/L/T={wins}/{losses}/{ties} | E043_GATE={'PASS' if passed else 'FAIL'}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", type=Path, required=True)
    ap.add_argument("--entries", type=Path, default=None, help="Optional entry bank JSONL to attach grid/tags/tc/piece")
    ap.add_argument("--compare", type=Path, default=None, help="Optional baseline episodes JSONL for paired CRN test")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.3)
    args = ap.parse_args()

    entry_bank: dict[int, dict] = {}
    if args.entries is not None:
        for line in open(args.entries):
            if line.strip():
                e = json.loads(line)
                entry_bank[e["entry_id"]] = e

    rows = [json.loads(line) for line in open(args.input) if line.strip()]
    entries, by = aggregate_episodes(rows, entry_bank)

    seeds = sorted({e["seed"] for e in entries})
    n_val = max(1, int(round(len(seeds) * args.val_frac)))
    val_seeds = set(seeds[::max(1, len(seeds) // n_val)][:n_val]) if n_val < len(seeds) else set(seeds)
    train = [e for e in entries if e["seed"] not in val_seeds]
    val = [e for e in entries if e["seed"] in val_seeds]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(args.out_dir / f"descent_{name}.jsonl", "w") as f:
            for e in part:
                f.write(json.dumps(e) + "\n")

    fh = [e["fail_hat"] for e in entries]
    dr = [e["died_rate"] for e in entries]
    print(f"entries={len(entries)}  from {len(seeds)} seeds  (train {len(train)} / val {len(val)})  "
          f"has_board_state={bool(entry_bank)}")
    print(f"fail_hat(1-stable): mean {st.mean(fh):.4f}  p50 {st.median(fh):.2f}  p90 {sorted(fh)[int(.9*len(fh))]:.2f}")
    print(f"died_rate         : mean {st.mean(dr):.4f}  p50 {st.median(dr):.2f}  p90 {sorted(dr)[int(.9*len(dr))]:.2f}")
    for th in (0.1, 0.2, 0.5):
        print(f"  entries with fail_hat >= {th}: {sum(1 for x in fh if x >= th)/len(fh):.0%}   "
              f"died_rate >= {th}: {sum(1 for x in dr if x >= th)/len(dr):.0%}")
    print(f"ICC(stable)={icc_binary([[r['stable'] for r in by[e['entry_id']]] for e in entries]):.3f}  "
          f"ICC(died)={icc_binary([[r.get('died', int(r['min_empty']==0)) for r in by[e['entry_id']]] for e in entries]):.3f}")

    mn = [r["min_empty"] for r in rows]
    for a, b in ((11, 8), (8, 6), (6, 4), (4, 2), (2, 0)):
        reached = [x for x in mn if x <= a]
        drop = [x for x in reached if x <= b]
        print(f"P(reach <={b} | reached <={a}) = {len(drop)/max(len(reached),1):.3f}  (episodes {len(reached)})")

    if args.compare is not None:
        base_rows = [json.loads(line) for line in open(args.compare) if line.strip()]
        base_entries, _ = aggregate_episodes(base_rows, entry_bank)
        paired_compare(entries, base_entries)


if __name__ == "__main__":
    main()
