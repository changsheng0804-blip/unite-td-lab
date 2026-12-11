"""方案 R3 的执行器（快速模型角色）：只实现和跑批，不改参数、不改方向。

- 每个子进程（subprocess.Popen 分片）开头调用一次 engine.c_search.configure_c_engine，
  然后构造 CExpectimaxPolicy(eval_mode=0, search_mode=..., discount=0.90) 跑完自己那一片牌。
- C 源码零改动；重抽参数不碰（reroll_params=None 走 C 默认）。
- 阶段：stage1（7001..7100, mode1 筛 H00-H09）→ stage2（1001..1100, mode2 复测）
        → graduate（2001..2100，仅阶段2成功冠军）。
- 用法见 COLLABORATION.md；结果写 results/r3_*.csv/json，最后一键回填方案书第 7 节。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
RAW = RESULTS / "r3_raw"
PROPOSAL = HERE / "proposals" / "proposal_r3_hybrid_deep_search.md"

BASE_SEARCH = dict(endgame_4ply_empty=5, k3_full=6, k4_end=4)  # C 默认（方案书原值）

A_VARIANTS = {
    # name: (说明, pad_hygiene_w, tile5_funnel_w, star3_pen_scale, rim_fuel_w)
    "H00": ("基线对照（纯连爆派）", 0.0, 0.0, 1.00, 1.0),
    "H01": ("轻度护口", 0.5, 0.0, 1.00, 1.0),
    "H02": ("全量护口", 1.0, 0.0, 1.00, 1.0),
    "H03": ("轻度 5-引流", 0.0, 0.6, 1.00, 1.0),
    "H04": ("全量 5-引流", 0.0, 1.0, 1.00, 1.0),
    "H05": ("轻度融合", 0.5, 0.5, 1.00, 1.0),
    "H06": ("标准融合", 0.8, 0.8, 1.00, 1.0),
    "H07": ("强力融合", 1.0, 1.0, 1.00, 1.0),
    "H08": ("标准融合+严惩≥3野星", 0.8, 0.8, 1.25, 1.0),
    "H09": ("强力融合+严惩≥3野星+轻余韵", 1.0, 1.0, 1.30, 0.7),
}

S_VARIANTS = {
    # name: (说明, endgame_4ply_empty, k3_full, k4_end)；特征底座 = A 组初筛第一名
    "S01": ("4步前移≤6（k4=3）", 6, 6, 3),
    "S02": ("4步前移≤6（k4=4）", 6, 6, 4),
    "S03": ("4步前移≤7（k4=3）", 7, 6, 3),
}


def hybrid_cfg(pad, tile5, star3, rim):
    return dict(pad_hygiene_w=pad, tile5_funnel_w=tile5, star3_pen_scale=star3, rim_fuel_w=rim)


# ---------------------------------------------------------------- worker 子进程
def worker_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", required=True, help="如 7001-7025")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    a, b = args.seeds.split("-")
    seeds = range(int(a), int(b) + 1)

    from engine import UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine

    configure_c_engine(
        pad_hygiene_w=cfg["pad_hygiene_w"], tile5_funnel_w=cfg["tile5_funnel_w"],
        star3_pen_scale=cfg["star3_pen_scale"], rim_fuel_w=cfg["rim_fuel_w"],
        endgame_4ply_empty=cfg["endgame_4ply_empty"], k3_full=cfg["k3_full"], k4_end=cfg["k4_end"],
        reroll_params=None,  # 不碰重抽参数，走 C 默认（方案书第 3 节注意事项）
    )
    policy = CExpectimaxPolicy(eval_mode=0, search_mode=cfg["search_mode"], discount=0.90)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for seed in seeds:
            t0 = time.time()
            eng = UniteEngine(seed=seed, record_history=False)
            guard = 0
            while not eng.game_over and eng.turn < 5000:
                res = eng.step(policy.select_action(eng))
                if not res.ok:
                    raise RuntimeError(f"illegal action seed={seed}: {res.error_message}")
                if guard > 20 and res.action.kind == "reroll":
                    guard += 1  # 只计数观察，不干预
            board = ["".join("." if v == 0 else ("*" if v == 7 else str(v)) for v in row) for row in eng.grid]
            stranded = sum(1 for row in eng.grid for v in row if v == 7)
            f.write(json.dumps({
                "variant": cfg["name"], "seed": seed, "score": eng.score, "turns": eng.turn,
                "blasts": eng.stats.star_merges, "stranded_stars": stranded,
                "rerolls_used": eng.stats.rerolls_used, "final_board": board,
                "seconds": round(time.time() - t0, 2),
            }, ensure_ascii=False) + "\n")
            f.flush()
    return 0


# ---------------------------------------------------------------- 编排器（Popen 分片并发）
def _pct(sorted_scores, p):
    return sorted_scores[int(round((len(sorted_scores) - 1) * p))]


def summarize(rows):
    scores = sorted(r["score"] for r in rows)
    n = len(scores)
    sd = statistics.stdev(scores) if n > 1 else 0.0
    return {
        "games": n,
        "mean": round(statistics.mean(scores), 1),
        "ci95": round(1.96 * sd / n ** 0.5, 1),
        "p10": _pct(scores, 0.10), "p25": _pct(scores, 0.25), "median": _pct(scores, 0.50),
        "max": max(scores), "min": min(scores),
        "avg_turns": round(statistics.mean(r["turns"] for r in rows), 1),
        "blast_ge1_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 1) / n, 1),
        "blast_ge2_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 2) / n, 1),
        "blast_ge3_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 3) / n, 1),
        "avg_blasts": round(statistics.mean(r["blasts"] for r in rows), 2),
        "stranded_ge3_pct": round(100 * sum(1 for r in rows if r["stranded_stars"] >= 3) / n, 1),
        "avg_stranded": round(statistics.mean(r["stranded_stars"] for r in rows), 2),
        "early_death_lt600_pct": round(100 * sum(1 for r in rows if r["score"] < 600) / n, 1),
        "avg_rerolls": round(statistics.mean(r["rerolls_used"] for r in rows), 2),
        "cpu_seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
    }


def run_tasks(tasks, workers):
    """tasks: [(task_id, config, seed_lo, seed_hi, out_path)]；Popen 并发，断点续跑。"""
    pending = []
    for tid, cfg, lo, hi, out in tasks:
        expected = hi - lo + 1
        if out.exists() and sum(1 for _ in out.open(encoding="utf-8")) == expected:
            print(f"  [跳过已完成] {tid}", flush=True)
            continue
        pending.append((tid, cfg, lo, hi, out))

    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "configs").mkdir(exist_ok=True)
    running: dict[subprocess.Popen, tuple] = {}
    idx = 0
    t0 = time.time()
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < workers:
            tid, cfg, lo, hi, out = pending[idx]
            cfg_path = RAW / "configs" / f"{tid}.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            log_path = RAW / f"{tid}.log"
            log_f = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-m", "muse_ember_test.r3_experiment", "worker",
                 "--config", str(cfg_path), "--seeds", f"{lo}-{hi}", "--out", str(out)],
                cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT,
            )
            running[proc] = (tid, out, log_path)
            print(f"  [启动] {tid} ({lo}-{hi})", flush=True)
            idx += 1
        time.sleep(1.0)
        for proc in list(running):
            rc = proc.poll()
            if rc is None:
                continue
            tid, out, log_path = running.pop(proc)
            if rc != 0 or not out.exists():
                raise RuntimeError(f"任务 {tid} 失败 rc={rc}，日志 {log_path}")
            print(f"  [完成] {tid}，已完成 {len(tasks) - (len(pending) - idx) - len(running)}/{len(tasks)}，用时 {time.time()-t0:.0f}s", flush=True)
    return time.time() - t0


def collect(stage, variant_names):
    rows = []
    for p in sorted(RAW.glob(f"{stage}_*_shard*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["variant"] in variant_names:
                rows.append(r)
    return rows


def shards(name, cfg, lo, hi, size, stage):
    tasks, s = [], lo
    i = 0
    while s <= hi:
        e = min(s + size - 1, hi)
        tasks.append((f"{stage}_{name}_shard{i:02d}", cfg, s, e, RAW / f"{stage}_{name}_shard{i:02d}.jsonl"))
        s, i = e + 1, i + 1
    return tasks


def write_csv(path, summary_by_name, order_hint=None):
    cols = ["variant", "games", "mean", "ci95", "p10", "p25", "median", "max",
            "blast_ge3_pct", "stranded_ge3_pct", "early_death_lt600_pct", "avg_blasts", "avg_turns", "cpu_seconds"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name in (order_hint or summary_by_name):
            if name in summary_by_name:
                w.writerow({k: summary_by_name[name].get(k, name if k == "variant" else "") for k in cols})


# ---------------------------------------------------------------- 阶段
def stage1(workers):
    tasks = []
    cfgs = {}
    for name, (desc, pad, tile5, star3, rim) in A_VARIANTS.items():
        cfg = dict(name=name, desc=desc, search_mode=1, **hybrid_cfg(pad, tile5, star3, rim), **BASE_SEARCH)
        cfgs[name] = cfg
        tasks += shards(name, cfg, 7001, 7100, 25, "s1")
    print(f"阶段1：{len(A_VARIANTS)} 个变体 × 100 局，分片任务 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("s1", set(A_VARIANTS))
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}
    write_csv(RESULTS / "r3_stage1.csv", summary, list(A_VARIANTS))

    h00_median = summary["H00"]["median"]
    ranked = sorted(
        ((n, s) for n, s in summary.items() if n != "H00" and s["median"] >= h00_median - 50),
        key=lambda kv: kv[1]["mean"], reverse=True,
    )
    top3 = [n for n, _ in ranked[:3]]
    payload = {
        "stage": "s1", "seeds": [7001, 7100], "search_mode": 1, "elapsed_sec": round(elapsed, 1),
        "sorting": {n: summary[n] for n in A_VARIANTS}, "h00_median": h00_median,
        "promoted_top3": top3, "top1": top3[0] if top3 else None,
        "configs": cfgs,
    }
    (RESULTS / "r3_stage1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"阶段1完成，用时 {elapsed:.0f}s。H00 中位 {h00_median}，晋级 Top3：{top3}", flush=True)
    return payload


def stage2(workers):
    s1 = json.loads((RESULTS / "r3_stage1.json").read_text(encoding="utf-8"))
    top3, top1 = s1["promoted_top3"], s1["top1"]
    s1cfg = s1["configs"]
    variants = {}  # name -> cfg（mode2）
    for n in ["H00"] + top3:
        c = dict(s1cfg[n]); c["search_mode"] = 2
        c.update(BASE_SEARCH)  # 复测用 C 默认搜索参数（方案书 S 组才改前移参数）
        variants[n] = c
    base = s1cfg[top1]
    for n, (desc, e4, k3, k4) in S_VARIANTS.items():
        variants[n] = dict(base, name=n, desc=desc, search_mode=2,
                           endgame_4ply_empty=e4, k3_full=k3, k4_end=k4)
    tasks = []
    for name, cfg in variants.items():
        tasks += shards(name, cfg, 1001, 1100, 10, "s2")
    print(f"阶段2：{list(variants)}，分片任务 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("s2", set(variants))
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}

    h00_scores = {r["seed"]: r["score"] for r in by["H00"]}
    paired, verdict = {}, {}
    for n, rs in by.items():
        if n == "H00":
            paired[n] = {"wins": 0, "losses": 0, "draws": 100}
            continue
        m = {r["seed"]: r["score"] for r in rs}
        w = sum(1 for s in h00_scores if m[s] > h00_scores[s])
        l = sum(1 for s in h00_scores if m[s] < h00_scores[s])
        d = 100 - w - l
        paired[n] = {"wins": w, "losses": l, "draws": d,
                     "win_rate_all": round(w / 100, 3),
                     "win_rate_decisive": round(w / (w + l), 3) if w + l else 0}
        s = summary[n]
        verdict[n] = bool(s["mean"] >= 1960 and s["median"] >= 1680 and paired[n]["win_rate_all"] >= 0.55)
    write_csv(RESULTS / "r3_stage2.csv", summary, list(variants))

    champion = max((n for n in summary if n != "H00"), key=lambda n: summary[n]["mean"])
    passing = [n for n, ok in verdict.items() if ok]
    grad_champion = max(passing, key=lambda n: summary[n]["mean"]) if passing else None

    payload = {"stage": "s2", "seeds": [1001, 1100], "search_mode": 2, "elapsed_sec": round(elapsed, 1),
               "s_base_top1": top1, "promoted_top3": top3, "summary": summary,
               "paired_vs_h00": paired, "success": verdict, "passing": passing,
               "stage2_champion": champion, "graduation_champion": grad_champion,
               "configs": variants}
    (RESULTS / "r3_stage2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # 冠军最惨 3 盘（阶段2冠军，死因初分类只是表层归类）
    worst = sorted(by[champion], key=lambda r: r["score"])[:3]
    lines = [f"# R3 阶段2冠军 {champion} 在复测牌（1001–1100）上最惨的 3 盘\n"]
    for r in worst:
        stars = [(chr(65 + x), y + 1) for y, row in enumerate(r["final_board"]) for x, ch in enumerate(row) if ch == "*"]
        fives_sixes = sum(row.count("5") + row.count("6") for row in r["final_board"])
        if r["stranded_stars"] >= 3:
            cause = "散星滞留死（终局 ≥3★ 未汇合）"
        elif r["stranded_stars"] >= 1:
            cause = "有星未汇合死（终局有星但没凑成引爆）"
        else:
            cause = "无滞留星死（纯堵死）"
        lines += [f"## 牌号 {r['seed']}：得分 {r['score']}，回合 {r['turns']}，星爆 {r['blasts']} 次，死时滞留星 {r['stranded_stars']} 颗（{stars}），终局 5/6 共 {fives_sixes} 块",
                  f"初分类：{cause}", "```", "    A B C D E"]
        lines += [f"  {i} " + " ".join(row) for i, row in enumerate(r["final_board"], 1)]
        lines += ["```\n"]
    (RESULTS / "r3_worst_boards.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"阶段2完成，用时 {elapsed:.0f}s。冠军 {champion}，通过成功线：{passing}", flush=True)
    return payload


def graduate(workers):
    s2 = json.loads((RESULTS / "r3_stage2.json").read_text(encoding="utf-8"))
    champ = s2["graduation_champion"]
    if not champ:
        print("没有变体通过阶段2成功线，毕业大考不触发。", flush=True)
        return None
    cfg = s2["configs"][champ]
    tasks = shards(champ, cfg, 2001, 2100, 10, "grad")
    print(f"毕业大考：{champ} × 100 局（2001–2100），分片 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("grad", {champ})
    summary = summarize(rows)
    write_csv(RESULTS / "r3_graduation.csv", {champ: summary}, [champ])
    payload = {"stage": "grad", "seeds": [2001, 2100], "champion": champ, "config": cfg,
               "elapsed_sec": round(elapsed, 1), "summary": summary, "rows": rows}
    (RESULTS / "r3_graduation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"毕业大考完成：{champ} 平均 {summary['mean']}，中位 {summary['median']}", flush=True)
    return payload


# ---------------------------------------------------------------- 回填方案书第 7 节
def _fmt_table(summary, order, paired=None, verdict=None):
    head = ["| 变体 | 平均分 | ±95% | P10/P25/P50 | 最高 | ≥3爆局% | 滞留≥3★% | <600分% | 平均星爆 | 平均回合 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    lines = list(head)
    for n in order:
        if n not in summary:
            continue
        s = summary[n]
        extra = ""
        if paired is not None:
            p = paired.get(n, {})
            if n == "H00":
                extra = " 基准"
            else:
                extra = f" 对H00 {p.get('wins')}胜/{p.get('losses')}负/{p.get('draws')}平（胜率all {p.get('win_rate_all')}）"
            if verdict is not None and n != "H00":
                extra += " 通过成功线" if verdict.get(n) else " 未通过"
        lines.append(f"| {n}{extra} | {s['mean']} | ±{s['ci95']} | {s['p10']}/{s['p25']}/{s['median']} | {s['max']} | {s['blast_ge3_pct']}% | {s['stranded_ge3_pct']}% | {s['early_death_lt600_pct']}% | {s['avg_blasts']} | {s['avg_turns']} |")
    return lines


def fill_proposal(workers=8):
    s1 = json.loads((RESULTS / "r3_stage1.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS / "r3_stage2.json").read_text(encoding="utf-8"))
    order2 = ["H00"] + s2["promoted_top3"] + ["S01", "S02", "S03"]
    lines = ["## 7. 跑完之后（由快速模型 Muse Ember 填写）\n"]
    lines.append(f"执行方式：每个分片一个全新子进程（subprocess.Popen 并发 {workers} 路），"
                 "子进程内先调 `configure_c_engine(...)` 再构造 `CExpectimaxPolicy(eval_mode=0, discount=0.90)`；"
                 "C 源码零改动，重抽参数未触碰（C 默认）。S 组底座按方案书 B 组说明取 A 组初筛第一名 "
                 f"`{s2['s_base_top1']}` 的特征参数，仅改残局搜索参数。\n")
    lines.append("### 7.1 阶段 1 初筛（Seeds 7001–7100，100 局/变体，search_mode=1）\n")
    lines.append(f"耗时 {s1['elapsed_sec']} 秒（墙钟）。晋级规则：H01–H09 中中位数不低于 H00（{s1['h00_median']}）超过 50 分者里按均分取前 3 → **{s1['promoted_top3']}**（第一名 {s1['top1']}）。\n")
    lines += _fmt_table(s1["sorting"], list(A_VARIANTS))
    lines.append(f"\n### 7.2 阶段 2 复测（Seeds 1001–1100，100 局/变体，search_mode=2）\n")
    lines.append(f"耗时 {s2['elapsed_sec']} 秒（墙钟）。成功线（事前定死）：均分 ≥1960 且 P50 ≥1680 且对 H00 胜局数 ≥55/100。\n")
    lines += _fmt_table(s2["summary"], order2, paired=s2["paired_vs_h00"], verdict=s2["success"])
    means = [s2["summary"][n]["mean"] for n in order2 if n != "H00"]
    lines.append(f"\n阶段2冠军（非基线最高均分）：**{s2['stage2_champion']}**（平均 {s2['summary'][s2['stage2_champion']]['mean']}）。"
                 f"通过成功线：{s2['passing'] or '无'}。")
    if max(means) < 1900:
        lines.append("按方案书失败线：非基线变体最高均分 <1900，**假设 A/B 在本次配置下判失败**，"
                     "建议架构师转向方案书所指的「全新深算精简评估函数」方向（这是建议，不是执行者结论）。")
    lines.append("\n### 7.3 冠军最惨 3 盘\n")
    lines.append("见 `results/r3_worst_boards.md`（含终局棋面、滞留星位置与表层死因初分类）。\n")
    lines.append("### 7.4 毕业大考（Seeds 2001–2100）\n")
    grad_path = RESULTS / "r3_graduation.json"
    if grad_path.exists():
        g = json.loads(grad_path.read_text(encoding="utf-8"))
        s = g["summary"]
        lines.append(f"触发对象（阶段2通过者中均分最高）：**{g['champion']}**。search_mode=2，100 局，耗时 {g['elapsed_sec']} 秒。")
        lines += _fmt_table({g["champion"]: s}, [g["champion"]])
    else:
        lines.append("无变体同时通过阶段 2 成功线，未触发毕业大考（按方案书第 5 节阶段 3 定义）。")
    lines.append("\n### 7.5 原始数据\n")
    lines.append("- `results/r3_stage1.csv` / `r3_stage1.json`\n- `results/r3_stage2.csv` / `r3_stage2.json`（含配对胜负、每局分数与终局棋面）\n"
                 "- `results/r3_graduation.csv` / `r3_graduation.json`（若触发）\n- 分片原始文件：`results/r3_raw/*.jsonl`（断点续跑用）\n"
                 "- 耗时为分片子进程内部计时之和（cpu_seconds 在各 csv 中），墙钟以 json 的 elapsed_sec 为准。")
    text = PROPOSAL.read_text(encoding="utf-8")
    marker = "## 7. 跑完之后（由快速模型 Muse Ember 填写）"
    head = text.split(marker)[0]
    PROPOSAL.write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    print("已回填方案书第 7 节", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        return worker_main(argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "stage2", "graduate", "all", "fill"], default="all")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 8))
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage in ("stage1", "all"):
        stage1(args.workers)
    if args.stage in ("stage2", "all"):
        # stage2 依赖 stage1 产物；若单独跑 stage2 而无产物则报错退出（不擅自重筛）
        stage2(args.workers)
    if args.stage in ("graduate", "all"):
        graduate(args.workers)
    if args.stage in ("all", "fill"):
        fill_proposal(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
