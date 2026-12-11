"""侦察层编排器：Popen 分片并发跑全部方向，汇总配对成绩表。

用法：
  python3 -m muse_ember_test.explore.run_explore --smoke
  python3 -m muse_ember_test.explore.run_explore            # 13001-13040 全方向
  python3 -m muse_ember_test.explore.run_explore --prefix ex2 --seed-start 14001 --seed-count 100  # 复测层
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = HERE / "results"
RAW = RESULTS / "raw_explore"

from muse_ember_test.explore.directions import DIRECTIONS  # noqa: E402


def _pct(sorted_scores, p):
    return sorted_scores[int(round((len(sorted_scores) - 1) * p))]


def summarize(rows):
    scores = sorted(r["score"] for r in rows)
    n = len(scores)
    sd = statistics.stdev(scores) if n > 1 else 0.0
    return {
        "games": n, "mean": round(statistics.mean(scores), 1),
        "ci95": round(1.96 * sd / n ** 0.5, 1),
        "p25": _pct(scores, .25), "median": _pct(scores, .50), "max": max(scores),
        "avg_turns": round(statistics.mean(r["turns"] for r in rows), 1),
        "blast_ge1_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 1) / n, 1),
        "blast_ge3_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 3) / n, 1),
        "avg_blasts": round(statistics.mean(r["blasts"] for r in rows), 2),
        "stranded_ge3_pct": round(100 * sum(1 for r in rows if r["stranded_stars"] >= 3) / n, 1),
        "early_death_lt600_pct": round(100 * sum(1 for r in rows if r["score"] < 600) / n, 1),
        "avg_rerolls": round(statistics.mean(r["rerolls_used"] for r in rows), 2),
        "cpu_seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
    }


def run_tasks(tasks, workers):
    pending = []
    for tid, name, lo, hi, out in tasks:
        if out.exists() and sum(1 for _ in out.open(encoding="utf-8")) == hi - lo + 1:
            print(f"  [跳过已完成] {tid}", flush=True)
            continue
        pending.append((tid, name, lo, hi, out))
    RAW.mkdir(parents=True, exist_ok=True)
    running, idx, t0 = {}, 0, time.time()
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < workers:
            tid, name, lo, hi, out = pending[idx]
            log_f = open(RAW / f"{tid}.log", "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-m", "muse_ember_test.explore.worker",
                 "--direction", name, "--seeds", f"{lo}-{hi}", "--out", str(out)],
                cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
            running[proc] = (tid, out)
            idx += 1
        time.sleep(0.5)
        for proc in list(running):
            rc = proc.poll()
            if rc is None:
                continue
            tid, out = running.pop(proc)
            if rc != 0:
                raise RuntimeError(f"任务 {tid} 失败 rc={rc}，看 {RAW}/{tid}.log")
            print(f"  [完成] {tid}，用时 {time.time()-t0:.0f}s", flush=True)
    return time.time() - t0


def collect(names, prefix, expected_seeds):
    rows = []
    for p in sorted(RAW.glob(f"{prefix}_*_shard*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["direction"] in names:
                rows.append(r)
    by = {}
    for r in rows:
        by.setdefault(r["direction"], []).append(r["seed"])
    for name in names:
        got = by.get(name, [])
        if sorted(got) != sorted(expected_seeds):
            raise RuntimeError(f"种子完整性失败 {name}: 应 {len(expected_seeds)} 局，实际 {len(got)}（唯一 {len(set(got))}）")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefix", default="ex1")
    ap.add_argument("--seed-start", type=int, default=13001)
    ap.add_argument("--seed-count", type=int, default=40)
    ap.add_argument("--directions", default="all")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    names = list(DIRECTIONS) if args.directions == "all" else args.directions.split(",")
    if args.smoke:
        out = RAW / "smoke_b04.jsonl"
        run_tasks([("smoke", "B04_连通归一", 13001, 13003, out)], 1)
        print(out.read_text(encoding="utf-8")[:600])
        return

    lo0, hi0 = args.seed_start, args.seed_start + args.seed_count - 1
    tasks = []
    for name in names:
        s, i = lo0, 0
        while s <= hi0:
            e = min(s + 9, hi0)
            tasks.append((f"{args.prefix}_{name}_shard{i:02d}", name, s, e,
                          RAW / f"{args.prefix}_{name}_shard{i:02d}.jsonl"))
            s, i = e + 1, i + 1
    print(f"方向 {len(names)} 个，牌段 {lo0}-{hi0}，分片 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, args.workers)
    rows = collect(set(names), args.prefix, set(range(lo0, hi0 + 1)))
    by = {}
    for r in rows:
        by.setdefault(r["direction"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}

    paired = {}
    if "BASE_S09" in by:
        base = {r["seed"]: r["score"] for r in by["BASE_S09"]}
        for n, rs in by.items():
            m = {r["seed"]: r["score"] for r in rs}
            common = [s for s in base if s in m]
            pd = [m[s] - base[s] for s in common]
            paired[n] = {
                "wins": sum(1 for x in pd if x > 0), "losses": sum(1 for x in pd if x < 0),
                "draws": sum(1 for x in pd if x == 0),
                "paired_mean_diff": round(statistics.mean(pd), 1) if pd else 0,
                "paired_se": round(statistics.stdev(pd) / len(pd) ** 0.5, 1) if len(pd) > 1 else 0,
            }

    cols = ["direction", "family", "desc", "games", "mean", "ci95", "median", "max",
            "avg_turns", "blast_ge1_pct", "blast_ge3_pct", "avg_blasts",
            "stranded_ge3_pct", "early_death_lt600_pct", "avg_rerolls", "cpu_seconds",
            "vs基线胜", "vs基线负", "vs基线平", "配对差", "配对差SE"]
    with open(RESULTS / f"{args.prefix}_screening.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for n in names:
            s = summary[n]
            p = paired.get(n, {})
            w.writerow({
                "direction": n, "family": DIRECTIONS[n]["family"], "desc": DIRECTIONS[n]["desc"],
                "games": s["games"], "mean": s["mean"], "ci95": s["ci95"], "median": s["median"],
                "max": s["max"], "avg_turns": s["avg_turns"], "blast_ge1_pct": s["blast_ge1_pct"],
                "blast_ge3_pct": s["blast_ge3_pct"], "avg_blasts": s["avg_blasts"],
                "stranded_ge3_pct": s["stranded_ge3_pct"], "early_death_lt600_pct": s["early_death_lt600_pct"],
                "avg_rerolls": s["avg_rerolls"], "cpu_seconds": s["cpu_seconds"],
                "vs基线胜": p.get("wins", ""), "vs基线负": p.get("losses", ""), "vs基线平": p.get("draws", ""),
                "配对差": p.get("paired_mean_diff", ""), "配对差SE": p.get("paired_se", ""),
            })
    payload = {"prefix": args.prefix, "seeds": [lo0, hi0], "elapsed_sec": round(elapsed, 1),
               "summary": summary, "paired_vs_BASE": paired,
               "directions": {n: {"family": DIRECTIONS[n]["family"], "desc": DIRECTIONS[n]["desc"],
                                  "params": DIRECTIONS[n]["params"]} for n in names}}
    (RESULTS / f"{args.prefix}_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成，用时 {elapsed:.0f}s。结果 {RESULTS}/{args.prefix}_screening.csv", flush=True)
    ranked = sorted(summary.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    for n, s in ranked:
        p = paired.get(n, {})
        print(f"  {n:24s} 平均 {s['mean']:7.1f} 配对差 {p.get('paired_mean_diff', 0):+7.1f}±{p.get('paired_se', 0)}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
