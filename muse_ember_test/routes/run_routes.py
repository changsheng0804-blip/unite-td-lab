"""多路探路编排器：Popen 分片并发跑全部路线，汇总成表。

用法：
  python3 -m muse_ember_test.routes.run_routes --smoke     # 只跑对照组 2 局计时
  python3 -m muse_ember_test.routes.run_routes             # 正式初筛（11001-11040）
断点续跑：已完成分片自动跳过。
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
RAW = RESULTS / "raw_routes"
SCREEN_SEEDS = (11001, 11040)
WEIGHTS = RESULTS / "learned_weights.json"

from muse_ember_test.routes.policy import ROUTES  # noqa: E402


def _pct(sorted_scores, p):
    return sorted_scores[int(round((len(sorted_scores) - 1) * p))]


def summarize(rows):
    scores = sorted(r["score"] for r in rows)
    n = len(scores)
    sd = statistics.stdev(scores) if n > 1 else 0.0
    return {
        "games": n, "mean": round(statistics.mean(scores), 1),
        "ci95": round(1.96 * sd / n ** 0.5, 1),
        "p10": _pct(scores, .10), "p25": _pct(scores, .25), "median": _pct(scores, .50),
        "max": max(scores), "min": min(scores),
        "avg_turns": round(statistics.mean(r["turns"] for r in rows), 1),
        "blast_ge3_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 3) / n, 1),
        "avg_blasts": round(statistics.mean(r["blasts"] for r in rows), 2),
        "stranded_ge3_pct": round(100 * sum(1 for r in rows if r["stranded_stars"] >= 3) / n, 1),
        "avg_stranded": round(statistics.mean(r["stranded_stars"] for r in rows), 2),
        "early_death_lt600_pct": round(100 * sum(1 for r in rows if r["score"] < 600) / n, 1),
        "avg_rerolls": round(statistics.mean(r["rerolls_used"] for r in rows), 2),
        "cpu_seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
    }


def run_tasks(tasks, workers):
    pending = []
    for tid, route, lo, hi, out in tasks:
        if out.exists() and sum(1 for _ in out.open(encoding="utf-8")) == hi - lo + 1:
            print(f"  [跳过已完成] {tid}", flush=True)
            continue
        pending.append((tid, route, lo, hi, out))
    RAW.mkdir(parents=True, exist_ok=True)
    running = {}
    idx = 0
    t0 = time.time()
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < workers:
            tid, route, lo, hi, out = pending[idx]
            log_f = open(RAW / f"{tid}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-m", "muse_ember_test.routes.worker",
                   "--route", route, "--seeds", f"{lo}-{hi}", "--out", str(out)]
            if ROUTES[route]["kind"] == "learned":
                cmd += ["--weights", str(WEIGHTS)]
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
            running[proc] = (tid, out)
            print(f"  [启动] {tid} ({lo}-{hi})", flush=True)
            idx += 1
        time.sleep(1.0)
        for proc in list(running):
            rc = proc.poll()
            if rc is None:
                continue
            tid, out = running.pop(proc)
            if rc != 0:
                raise RuntimeError(f"任务 {tid} 失败 rc={rc}，看日志 {RAW}/{tid}.log")
            print(f"  [完成] {tid}，用时 {time.time()-t0:.0f}s", flush=True)
    return time.time() - t0


def collect(route_names, prefix="scr", expected_seeds=None):
    rows = []
    for p in sorted(RAW.glob(f"{prefix}_*_shard*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["route"] in route_names:
                rows.append(r)
    if expected_seeds is not None:
        by_route = {}
        for r in rows:
            by_route.setdefault(r["route"], []).append(r["seed"])
        for name in route_names:
            got = by_route.get(name, [])
            if sorted(got) != sorted(expected_seeds):
                raise RuntimeError(
                    f"种子完整性校验失败 route={name}: 应有 {len(expected_seeds)} 局"
                    f"（{min(expected_seeds)}-{max(expected_seeds)}），实际 {len(got)} 局"
                    f"（唯一 {len(set(got))}）")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--routes", default="all")
    ap.add_argument("--prefix", default="scr")
    ap.add_argument("--seed-start", type=int, default=11001)
    ap.add_argument("--seed-count", type=int, default=40)
    ap.add_argument("--out-csv", default="routes_screening.csv")
    ap.add_argument("--out-json", default="routes_summary.json")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    route_names = list(ROUTES) if args.routes == "all" else args.routes.split(",")
    if args.smoke:
        tasks = [("scr_C0_对照组_shard99", "C0_对照组", 11001, 11002, RAW / "smoke_c0.jsonl")]
        run_tasks(tasks, 1)
        rows = [json.loads(l) for l in (RAW / "smoke_c0.jsonl").open(encoding="utf-8")]
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return

    for _n in route_names:
        if ROUTES[_n]["kind"] == "learned":
            _wf = RESULTS / ROUTES[_n].get("weights", "learned_weights.json")
            if not _wf.exists():
                raise SystemExit(f"缺少自学权重 {_wf}，请先跑 train_learned")

    lo0, hi0 = args.seed_start, args.seed_start + args.seed_count - 1
    tasks = []
    for name in route_names:
        s, i = lo0, 0
        while s <= hi0:
            e = min(s + 9, hi0)
            tasks.append((f"{args.prefix}_{name}_shard{i:02d}", name, s, e,
                          RAW / f"{args.prefix}_{name}_shard{i:02d}.jsonl"))
            s, i = e + 1, i + 1
    print(f"路线 {route_names}，牌段 {lo0}-{hi0}，分片任务 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, args.workers)
    rows = collect(set(route_names), args.prefix, expected_seeds=set(range(lo0, hi0 + 1)))
    by = {}
    for r in rows:
        by.setdefault(r["route"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}

    paired = {}
    if "C0_对照组" in by:
        base = {r["seed"]: r["score"] for r in by["C0_对照组"]}
        diffs = []
        for n, rs in by.items():
            m = {r["seed"]: r["score"] for r in rs}
            common = [s for s in base if s in m]
            w = sum(1 for s in common if m[s] > base[s])
            l = sum(1 for s in common if m[s] < base[s])
            d = len(common) - w - l
            pd = [m[s] - base[s] for s in common]
            paired[n] = {"wins": w, "losses": l, "draws": d,
                         "paired_mean_diff": round(statistics.mean(pd), 1) if pd else 0,
                         "paired_se": round(statistics.stdev(pd) / len(pd) ** 0.5, 1) if len(pd) > 1 else 0}

    cols = ["route", "games", "mean", "ci95", "p10", "p25", "median", "max",
            "blast_ge3_pct", "stranded_ge3_pct", "early_death_lt600_pct", "avg_blasts", "avg_turns", "cpu_seconds"]
    with open(RESULTS / args.out_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=cols + ["vs_C0_胜", "vs_C0_负", "vs_C0_平", "配对差", "配对差SE"])
        wcsv.writeheader()
        for n in route_names:
            if n not in summary:
                continue
            row = {k: summary[n].get(k, "") for k in cols}
            row["route"] = n
            p = paired.get(n, {})
            row.update({"vs_C0_胜": p.get("wins", ""), "vs_C0_负": p.get("losses", ""),
                        "vs_C0_平": p.get("draws", ""), "配对差": p.get("paired_mean_diff", ""),
                        "配对差SE": p.get("paired_se", "")})
            wcsv.writerow(row)

    payload = {"seeds": [lo0, hi0], "elapsed_sec": round(elapsed, 1),
               "summary": summary, "paired_vs_C0": paired,
               "route_configs": {n: ROUTES[n] for n in route_names}}
    (RESULTS / args.out_json).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成，用时 {elapsed:.0f}s。结果：{RESULTS/args.out_csv}", flush=True)
    for n in route_names:
        if n in summary:
            s = summary[n]
            print(f"  {n}: 平均 {s['mean']}（±{s['ci95']}）中位 {s['median']} ≥3爆 {s['blast_ge3_pct']}% 滞留≥3★ {s['stranded_ge3_pct']}% <600分 {s['early_death_lt600_pct']}%", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
