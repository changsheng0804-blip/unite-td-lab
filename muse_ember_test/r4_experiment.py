"""方案 R4 执行器：S03 底座上验证 V1 移植（cov_scale / star_pad_scale / empty_scale）。

- 子进程分片（subprocess.Popen），每分片开头 configure_c_engine 一次（S03 底座参数固定，
  只变三个缩放旋钮），然后 CExpectimaxPolicy(eval_mode=0, discount=0.90)。
- 阶段：equiv（1001-1005 逐分等价）→ stage1（21001-21100, mode1 初筛）
        → stage2（1001-1100, mode2 复测）→ graduate（2001-2100，仅成功冠军）→ fill（回填方案书第 7 节）。
- 严禁在 1001-1100 上调参；重抽参数不碰。
"""

from __future__ import annotations

import argparse
import csv
import glob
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
RAW = RESULTS / "r4_raw"
PROPOSAL = HERE / "proposals" / "proposal_r4_v1_port_to_c.md"

S03_BASE = dict(pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
                endgame_4ply_empty=7, k3_full=6, k4_end=3)

# name: (说明, cov_scale, star_pad_scale, empty_scale)
VARIANTS = {
    "B0_S03": ("基线（R3 冠军原样）", 1.00, 1.00, 1.00),
    "R4_C1": ("只调覆盖 0.80", 0.80, 1.00, 1.00),
    "R4_C2": ("只调覆盖 0.65", 0.65, 1.00, 1.00),
    "R4_C3": ("只调覆盖 0.50", 0.50, 1.00, 1.00),
    "R4_P1": ("只调落点 0.80", 1.00, 0.80, 1.00),
    "R4_P2": ("只调落点 0.65", 1.00, 0.65, 1.00),
    "R4_P3": ("只调落点 0.50", 1.00, 0.50, 1.00),
    "R4_V1": ("双轻降 0.80/0.80", 0.80, 0.80, 1.00),
    "R4_V2": ("双中降 0.65/0.65", 0.65, 0.65, 1.00),
    "R4_V3": ("双减半 0.50/0.50", 0.50, 0.50, 1.00),
    "R4_V4": ("非对称 0.65/0.50", 0.65, 0.50, 1.00),
    "R4_E1": ("次级：空格权重 1.15", 1.00, 1.00, 1.15),
}


def _cfg(name, search_mode):
    desc, cov, pad, emp = VARIANTS[name]
    return dict(name=name, desc=desc, search_mode=search_mode, cov_scale=cov,
                star_pad_scale=pad, empty_scale=emp)


# ---------------------------------------------------------------- worker
def worker_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    a, b = args.seeds.split("-")

    from engine import UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine

    configure_c_engine(**S03_BASE, cov_scale=cfg["cov_scale"],
                       star_pad_scale=cfg["star_pad_scale"], empty_scale=cfg["empty_scale"],
                       reroll_params=None)
    policy = CExpectimaxPolicy(eval_mode=0, search_mode=cfg["search_mode"], discount=0.90)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for seed in range(int(a), int(b) + 1):
            t0 = time.time()
            eng = UniteEngine(seed=seed, record_history=False)
            while not eng.game_over and eng.turn < 5000:
                res = eng.step(policy.select_action(eng))
                if not res.ok:
                    raise RuntimeError(f"illegal seed={seed}: {res.error_message}")
            board = ["".join("." if v == 0 else ("*" if v == 7 else str(v)) for v in row) for row in eng.grid]
            f.write(json.dumps({
                "variant": cfg["name"], "seed": seed, "score": eng.score, "turns": eng.turn,
                "blasts": eng.stats.star_merges,
                "stranded_stars": sum(1 for row in eng.grid for v in row if v == 7),
                "rerolls_used": eng.stats.rerolls_used, "final_board": board,
                "seconds": round(time.time() - t0, 2),
            }, ensure_ascii=False) + "\n")
            f.flush()
    return 0


# ---------------------------------------------------------------- 编排
def run_tasks(tasks, workers):
    pending = []
    for tid, cfg, lo, hi, out in tasks:
        if out.exists() and sum(1 for _ in out.open(encoding="utf-8")) == hi - lo + 1:
            print(f"  [跳过已完成] {tid}", flush=True)
            continue
        pending.append((tid, cfg, lo, hi, out))
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "configs").mkdir(exist_ok=True)
    running, idx, t0 = {}, 0, time.time()
    while idx < len(pending) or running:
        while idx < len(pending) and len(running) < workers:
            tid, cfg, lo, hi, out = pending[idx]
            cfg_path = RAW / "configs" / f"{tid}.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            log_f = open(RAW / f"{tid}.log", "w", encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, "-m", "muse_ember_test.r4_experiment", "worker",
                 "--config", str(cfg_path), "--seeds", f"{lo}-{hi}", "--out", str(out)],
                cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
            running[proc] = (tid, out)
            print(f"  [启动] {tid} ({lo}-{hi})", flush=True)
            idx += 1
        time.sleep(1.0)
        for proc in list(running):
            if proc.poll() is None:
                continue
            tid, out = running.pop(proc)
            rc = proc.returncode
            if rc != 0 or not out.exists():
                raise RuntimeError(f"任务 {tid} 失败 rc={rc}，日志 {RAW}/{tid}.log")
            print(f"  [完成] {tid}，用时 {time.time()-t0:.0f}s", flush=True)
    return time.time() - t0


def _pct(ss, p):
    return ss[int(round((len(ss) - 1) * p))]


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
        "blast_ge1_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 1) / n, 1),
        "blast_ge2_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 2) / n, 1),
        "blast_ge3_pct": round(100 * sum(1 for r in rows if r["blasts"] >= 3) / n, 1),
        "avg_blasts": round(statistics.mean(r["blasts"] for r in rows), 2),
        "stranded_ge3_pct": round(100 * sum(1 for r in rows if r["stranded_stars"] >= 3) / n, 1),
        "avg_stranded": round(statistics.mean(r["stranded_stars"] for r in rows), 2),
        "early_death_lt600_pct": round(100 * sum(1 for r in rows if r["score"] < 600) / n, 1),
        "cpu_seconds": round(sum(r.get("seconds", 0) for r in rows), 1),
    }


def collect(stage, names):
    rows = []
    for p in sorted(RAW.glob(f"{stage}_*_shard*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r["variant"] in names:
                rows.append(r)
    return rows


def shards(name, cfg, lo, hi, size, stage):
    tasks, s, i = [], lo, 0
    while s <= hi:
        e = min(s + size - 1, hi)
        tasks.append((f"{stage}_{name}_shard{i:02d}", cfg, s, e, RAW / f"{stage}_{name}_shard{i:02d}.jsonl"))
        s, i = e + 1, i + 1
    return tasks


def write_csv(path, summary, order):
    cols = ["variant", "games", "mean", "ci95", "p10", "p25", "median", "max",
            "blast_ge3_pct", "stranded_ge3_pct", "early_death_lt600_pct", "avg_blasts", "avg_turns", "cpu_seconds"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for n in order:
            if n in summary:
                w.writerow({k: summary[n].get(k, n if k == "variant" else "") for k in cols})


def _paired(scores_by_seed, base_by_seed):
    common = [s for s in base_by_seed if s in scores_by_seed]
    pd = [scores_by_seed[s] - base_by_seed[s] for s in common]
    w = sum(1 for x in pd if x > 0)
    l = sum(1 for x in pd if x < 0)
    return {"wins": w, "losses": l, "draws": len(common) - w - l,
            "paired_mean_diff": round(statistics.mean(pd), 1) if pd else 0,
            "paired_se": round(statistics.stdev(pd) / len(pd) ** 0.5, 1) if len(pd) > 1 else 0}


def _load_r3_scores(variant, stage_prefix="s2"):
    out = {}
    for p in glob.glob(str(RESULTS / f"r3_raw/{stage_prefix}_{variant}_shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            out[r["seed"]] = r["score"]
    return out


# ---------------------------------------------------------------- 阶段
def equiv_stage():
    cache = RESULTS / "r4_equivalence.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        if d.get("pass"):
            print("等价校验已有通过记录，跳过。", flush=True)
            return d
    ref = {s: v for s, v in _load_r3_scores("S03").items() if s <= 1005}
    from engine import UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    configure_c_engine(**S03_BASE, cov_scale=1.0, star_pad_scale=1.0, empty_scale=1.0, reroll_params=None)
    pol = CExpectimaxPolicy(eval_mode=0, search_mode=2, discount=0.90)
    rows = []
    for seed in range(1001, 1006):
        eng = UniteEngine(seed=seed, record_history=False)
        while not eng.game_over:
            res = eng.step(pol.select_action(eng))
            assert res.ok, res.error_message
        rows.append({"seed": seed, "new": eng.score, "ref_r3_s03": ref.get(seed), "match": eng.score == ref.get(seed)})
        print(f"  equiv seed {seed}: new={eng.score} ref={ref.get(seed)}", flush=True)
    payload = {"pass": all(r["match"] for r in rows), "rows": rows, "config": "S03 base + scales(1,1,1) mode2"}
    cache.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    if not payload["pass"]:
        raise SystemExit("等价校验失败，停止开跑（见 r4_equivalence.json）")
    print("等价校验 PASS", flush=True)
    return payload


def stage1(workers):
    tasks = []
    for name in VARIANTS:
        tasks += shards(name, _cfg(name, 1), 21001, 21100, 25, "s1")
    print(f"R4 阶段1：{len(VARIANTS)} 变体 ×100 局 mode1，分片 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("s1", set(VARIANTS))
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}
    write_csv(RESULTS / "r4_stage1.csv", summary, list(VARIANTS))
    b0med = summary["B0_S03"]["median"]
    cand = sorted(
        ((n, s) for n, s in summary.items() if n != "B0_S03" and s["median"] >= b0med - 40),
        key=lambda kv: kv[1]["mean"], reverse=True)
    promoted = [n for n, _ in cand[:4]]
    if "R4_E1" in [n for n, _ in cand] and "R4_E1" not in promoted \
            and summary["R4_E1"]["mean"] > summary["B0_S03"]["mean"] and len(promoted) < 5:
        promoted.append("R4_E1")
    payload = {"stage": "s1", "seeds": [21001, 21100], "search_mode": 1, "elapsed_sec": round(elapsed, 1),
               "summary": summary, "b0_median": b0med, "promoted": promoted}
    (RESULTS / "r4_stage1.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"阶段1完成 {elapsed:.0f}s，B0中位 {b0med}，晋级 {promoted}", flush=True)
    return payload


def stage2(workers):
    s1 = json.loads((RESULTS / "r4_stage1.json").read_text(encoding="utf-8"))
    names = ["B0_S03"] + s1["promoted"]
    tasks = []
    for n in names:
        tasks += shards(n, _cfg(n, 2), 1001, 1100, 10, "s2")
    print(f"R4 阶段2：{names} mode2，分片 {len(tasks)}", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("s2", set(names))
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    summary = {n: summarize(rs) for n, rs in by.items()}
    write_csv(RESULTS / "r4_stage2.csv", summary, names)

    b0 = {r["seed"]: r["score"] for r in by["B0_S03"]}
    h00 = _load_r3_scores("H00")
    paired_b0, paired_h00, success = {}, {}, {}
    for n, rs in by.items():
        m = {r["seed"]: r["score"] for r in rs}
        paired_b0[n] = _paired(m, b0)
        paired_h00[n] = _paired(m, h00) if h00 else {}
        s = summary[n]
        success[n] = bool(n != "B0_S03" and s["mean"] >= 2230 and s["median"] >= 1850
                          and paired_b0[n]["wins"] >= 55)
    passing = [n for n, ok in success.items() if ok]
    nonbase = [n for n in names if n != "B0_S03"]
    champion_overall = max(nonbase, key=lambda n: summary[n]["mean"]) if nonbase else None
    grad_champion = max(passing, key=lambda n: summary[n]["mean"]) if passing else None
    payload = {"stage": "s2", "seeds": [1001, 1100], "search_mode": 2, "elapsed_sec": round(elapsed, 1),
               "summary": summary, "paired_vs_B0": paired_b0, "paired_vs_H00_hist": paired_h00,
               "success": success, "passing": passing,
               "champion_overall": champion_overall, "graduation_champion": grad_champion,
               "promoted": s1["promoted"]}
    (RESULTS / "r4_stage2.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # 冠军最惨 3 盘（通过者最高均分；若无通过者用非基线最高均分并在文件中注明）
    champ = grad_champion or champion_overall
    worst = sorted(by[champ], key=lambda r: r["score"])[:3]
    lines = [f"# R4 阶段2冠军 {champ} 在复测牌（1001-1100）上最惨的 3 盘\n",
             f"（{'通过成功线冠军' if grad_champion else '无变体通过成功线，此为非基线最高均分变体'}）\n"]
    for r in worst:
        stars = [(chr(65 + x), y + 1) for y, row in enumerate(r["final_board"]) for x, ch in enumerate(row) if ch == "*"]
        fs = sum(row.count("5") + row.count("6") for row in r["final_board"])
        cause = "散星滞留死（终局 ≥3★ 未汇合）" if r["stranded_stars"] >= 3 else \
            ("有星未汇合死" if r["stranded_stars"] >= 1 else "无滞留星死（纯堵死）")
        lines += [f"## 牌号 {r['seed']}：得分 {r['score']}，回合 {r['turns']}，星爆 {r['blasts']} 次，死时滞留星 {r['stranded_stars']} 颗（{stars}），终局 5/6 共 {fs} 块",
                  f"初分类：{cause}", "```", "    A B C D E"]
        lines += [f"  {i} " + " ".join(row) for i, row in enumerate(r["final_board"], 1)]
        lines += ["```\n"]
    (RESULTS / "r4_worst_boards.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"阶段2完成 {elapsed:.0f}s。通过成功线：{passing}；总冠军(非基线最高)：{champion_overall}", flush=True)
    return payload


def graduate(workers):
    s2 = json.loads((RESULTS / "r4_stage2.json").read_text(encoding="utf-8"))
    champ = s2["graduation_champion"]
    if not champ:
        print("无变体通过阶段2成功线，毕业大考不触发。", flush=True)
        return None
    tasks = shards(champ, _cfg(champ, 2), 2001, 2100, 10, "grad")
    print(f"毕业大考：{champ} ×100 局（2001-2100）", flush=True)
    elapsed = run_tasks(tasks, workers)
    rows = collect("grad", {champ})
    summary = summarize(rows)
    write_csv(RESULTS / "r4_graduation.csv", {champ: summary}, [champ])
    # 与 R3 的 S03 毕业成绩同牌配对
    r3grad = json.loads((RESULTS / "r3_graduation.json").read_text(encoding="utf-8"))
    r3scores = {r["seed"]: r["score"] for r in r3grad["rows"]}
    paired = _paired({r["seed"]: r["score"] for r in rows}, r3scores)
    payload = {"stage": "grad", "seeds": [2001, 2100], "champion": champ,
               "elapsed_sec": round(elapsed, 1), "summary": summary,
               "paired_vs_R3S03_grad": paired, "rows": rows}
    (RESULTS / "r4_graduation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"毕业大考完成：{champ} 平均 {summary['mean']} 中位 {summary['median']}，对R3-S03配对 {paired}", flush=True)
    return payload


def _fmt(summary, order, paired=None, success=None):
    lines = ["| 变体 | 平均分 | ±95% | P10/P25/P50 | 最高 | ≥3爆% | 滞留≥3★% | <600% | 平均星爆 | 平均回合 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        if n not in summary:
            continue
        s = summary[n]
        extra = ""
        if paired is not None and n != order[0]:
            p = paired.get(n, {})
            extra = f" 对基线 {p.get('wins')}胜/{p.get('losses')}负/{p.get('draws')}平（差{p.get('paired_mean_diff')}±{p.get('paired_se')}）"
            if success is not None:
                extra += " 通过成功线" if success.get(n) else " 未通过"
        lines.append(f"| {n}{extra} | {s['mean']} | ±{s['ci95']} | {s['p10']}/{s['p25']}/{s['median']} | {s['max']} | {s['blast_ge3_pct']}% | {s['stranded_ge3_pct']}% | {s['early_death_lt600_pct']}% | {s['avg_blasts']} | {s['avg_turns']} |")
    return lines


def fill_proposal(workers=8):
    s1 = json.loads((RESULTS / "r4_stage1.json").read_text(encoding="utf-8"))
    s2 = json.loads((RESULTS / "r4_stage2.json").read_text(encoding="utf-8"))
    eq = json.loads((RESULTS / "r4_equivalence.json").read_text(encoding="utf-8"))
    lines = ["## 7. 跑完之后（由快速模型 Muse Ember 填写）\n"]
    lines.append("执行方式：`engine/_fast_sim_c.c` 新增 `HYB_COV_SCALE/HYB_STAR_PAD_SCALE/HYB_EMPTY_SCALE` "
                 "与 `c_set_v1_scales(...)`（仅 eval_mode=0 生效，默认 1.0），`engine/c_search.py` 的 "
                 "`configure_c_engine` 透传三参数；底座固定 R3 冠军 S03 配置；重抽参数未触碰。"
                 f"每个分片一个全新子进程（subprocess.Popen 并发 {workers} 路），分片内 configure 一次。\n")
    lines.append("### 7.1 等价性校验\n")
    eqrows = "；".join(f"{r['seed']}: {r['new']} vs R3 {r['ref_r3_s03']}" for r in eq["rows"])
    lines.append(f"三旋钮全 1.0 时 Seeds 1001–1005 与 R3 S03 逐局一致：**{'通过' if eq['pass'] else '未通过'}**（{eqrows}）。\n")
    lines.append("### 7.2 阶段 1 初筛（Seeds 21001–21100，100 局/变体，search_mode=1）\n")
    lines.append(f"耗时 {s1['elapsed_sec']} 秒（墙钟）。晋级规则执行结果：基线 B0 中位 {s1['b0_median']}，"
                 f"晋级 {s1['promoted']}（中位不低于基线 40 分内按均分前 4，E1 额外保送不超过 5 个非基线）。\n")
    lines += _fmt(s1["summary"], list(VARIANTS))
    order2 = ["B0_S03"] + s2["promoted"]
    lines.append(f"\n### 7.3 阶段 2 复测（Seeds 1001–1100，100 局/变体，search_mode=2）\n")
    lines.append(f"耗时 {s2['elapsed_sec']} 秒（墙钟）。成功线（事前定死）：均分 ≥2230 且 中位 ≥1850 且 对 B0_S03 胜局 ≥55/100。\n")
    lines += _fmt(s2["summary"], order2, paired=s2["paired_vs_B0"], success=s2["success"])
    champ = s2["champion_overall"]
    if champ:
        cs = s2["summary"][champ]
        pb = s2["paired_vs_B0"][champ]
        ph = s2["paired_vs_H00_hist"].get(champ, {})
        lines.append(f"\n阶段2非基线最高均分：**{champ}** {cs['mean']}（中位 {cs['median']}），对 B0 {pb['wins']}胜/{pb['losses']}负/{pb['draws']}平，"
                     f"对历史 H00 {ph.get('wins')}胜/{ph.get('losses')}负/{ph.get('draws')}平。通过成功线：{s2['passing'] or '无'}。")
        if cs["mean"] < 2170 or pb["wins"] < 50:
            lines.append("按方案书失败线：最高均分 <2170 或配对胜局 <50，**判定 V1 降权方向在 C 深算底座失效**，"
                         "后续转向第 8 节强教师学习叶子路线（执行者只报判定所依据的数字，拍板归架构师）。")
    lines.append("\n### 7.4 冠军最惨 3 盘\n")
    lines.append("见 `results/r4_worst_boards.md`（含终局棋面、滞留星位置与表层死因初分类）。\n")
    lines.append("### 7.5 毕业大考（Seeds 2001–2100）\n")
    gp = RESULTS / "r4_graduation.json"
    if gp.exists():
        g = json.loads(gp.read_text(encoding="utf-8"))
        s = g["summary"]
        p = g["paired_vs_R3S03_grad"]
        lines.append(f"触发对象（通过成功线者中均分最高）：**{g['champion']}**，耗时 {g['elapsed_sec']} 秒。"
                     f"对 R3 S03 毕业同牌配对 {p['wins']}胜/{p['losses']}负/{p['draws']}平（差 {p['paired_mean_diff']}±{p['paired_se']}）。")
        lines += _fmt({g["champion"]: s}, [g["champion"]])
    else:
        lines.append("无变体同时通过阶段 2 成功线，未触发毕业大考（按方案书第 5 节阶段 3 定义）。")
    lines.append("\n### 7.6 原始数据\n")
    lines.append("- `results/r4_stage1.csv` / `r4_stage1.json`\n- `results/r4_stage2.csv` / `r4_stage2.json`（含每局分数与终局棋面、对 B0 与历史 H00 配对）\n"
                 "- `results/r4_graduation.csv` / `r4_graduation.json`（若触发）\n- `results/r4_equivalence.json`\n"
                 "- 分片原始文件：`results/r4_raw/*.jsonl`（断点续跑用）")
    text = PROPOSAL.read_text(encoding="utf-8")
    head = text.split("## 7. 跑完之后（由快速模型 Muse Ember 填写）")[0]
    tail = "## 8. 学习叶子下一步规格（独立路线，禁止与 V1 主规格混跑）"
    tail_text = tail + text.split(tail, 1)[1] if tail in text else ""
    PROPOSAL.write_text(head + "\n".join(lines) + "\n\n" + tail_text, encoding="utf-8")
    print("已回填方案书第 7 节", flush=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        return worker_main(argv[1:])
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["equiv", "stage1", "stage2", "graduate", "all", "fill"], default="all")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 8))
    args = ap.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.stage in ("equiv", "stage1", "stage2", "graduate", "all"):
        equiv_stage()
    if args.stage in ("stage1", "all"):
        stage1(args.workers)
    if args.stage in ("stage2", "all"):
        stage2(args.workers)
    if args.stage in ("graduate", "all"):
        graduate(args.workers)
    if args.stage in ("all", "fill"):
        fill_proposal(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
