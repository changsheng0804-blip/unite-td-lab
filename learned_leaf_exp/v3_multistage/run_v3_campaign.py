"""V3 Multi-Stage + Ensemble + Adaptive Endgame Deep-Search Campaign (Target: 5,000+).

Stages:
  Stage 1: 8-core parallel pre-training (8 x 2,000,000 = 16,000,000 1-ply TD(lambda) games)
           + Dev Arena eval (Seeds 22001..22100, zero reroll, Mode 1)
  Stage 2: Top-4 Stage-1 winners -> 4 parallel 2-ply Expectimax TD(lambda) marathons
           (4 x 120,000 2-ply search games, 200-game low-noise checkpointing)
           + Dev Arena eval of singles + Top-3 Ensemble across Mode 1 / 2 / 3 (5-ply end)
  Stage 3: Same-depth 3-reroll EV threshold calibration on Dev (Seeds 22001..22100)
  Stage 4: Untouched Blind 100-Game Showdown (Seeds 1001..1100, 3 rerolls)
           vs S03 (2,150.7) and V2 Champion (4,194.4)
  Stage 5: Untouched Graduation Exam (Seeds 2001..2100, 3 rerolls) + V3_REPORT.md
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
MODELS_DIR = EXP_DIR / "models"
LOGS_DIR = EXP_DIR / "logs"
EVAL_DIR = EXP_DIR / "evals"
BIN_PATH = EXP_DIR / "td_train_v3"
LIB_PATH = EXP_DIR / "libtd_v3.dylib"
REPORT_PATH = EXP_DIR / "V3_REPORT.md"

V2_BLIND_JSONL = ROOT / "learned_leaf_exp/overnight_td/evals/blind_TD_m3_r3.jsonl"
V2_S03_JSONL = ROOT / "learned_leaf_exp/overnight_td/evals/blind_S03_m2_r3.jsonl"
V2_GRAD_JSONL = ROOT / "learned_leaf_exp/overnight_td/evals/grad_TD_m3_r3.jsonl"

STAGE1_CONFIGS = [
    {"name": "V3_A1_g99_l70",  "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.990, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "seed": 301},
    {"name": "V3_A2_g99_l70",  "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.990, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "seed": 302},
    {"name": "V3_B1_g995_l70", "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.995, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "seed": 303},
    {"name": "V3_B2_g995_l70", "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.995, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "seed": 304},
    {"name": "V3_C1_g99_l75",  "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.990, "lam": 0.75, "eps": 0.05, "eps_end": 0.005, "seed": 305},
    {"name": "V3_C2_g99_l75",  "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.990, "lam": 0.75, "eps": 0.05, "eps_end": 0.005, "seed": 306},
    {"name": "V3_D1_g995_l80", "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.995, "lam": 0.80, "eps": 0.05, "eps_end": 0.005, "seed": 307},
    {"name": "V3_D2_g995_l80", "games": 2000000, "lr": 0.12, "lr_end": 0.008, "gamma": 0.995, "lam": 0.80, "eps": 0.05, "eps_end": 0.005, "seed": 308},
]


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_v3_lib(model_paths: list[str]) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_init_tables.restype = None
    lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.td_load_weights_slot.restype = ctypes.c_int
    lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
    lib.td_set_ensemble_count.restype = None
    lib.td_select_action.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action.restype = ctypes.c_int
    lib.td_init_tables()
    for slot, mp in enumerate(model_paths):
        rc = lib.td_load_weights_slot(mp.encode("utf-8"), ctypes.c_int(slot))
        if rc != 0:
            raise RuntimeError(f"Failed to load V3 model {mp} into slot {slot}: rc={rc}")
    lib.td_set_ensemble_count(ctypes.c_int(len(model_paths)))
    return lib


def eval_worker(
    model_paths: list[str],
    gamma: float,
    search_mode: int,
    initial_rerolls: int,
    r1: float, r2: float, r3: float,
    seeds: list[int],
    out_file: Path,
) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from engine.fast_sim import FastState
    from engine.models import Action

    lib = load_v3_lib(model_paths)
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, initial_rerolls=initial_rerolls, record_history=False)
        blasts = 0
        while not eng.game_over and eng.turn < 5000:
            p = eng.current_piece
            st = FastState.from_engine(eng)
            g_arr = (ctypes.c_int8 * 25)(*st.grid)
            t_arr = (ctypes.c_int32 * 25)(*st.tags)
            oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
            res_k = lib.td_select_action(
                g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
                ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
                ctypes.c_int(eng.rerolls_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
                ctypes.c_double(r1), ctypes.c_double(r2), ctypes.c_double(r3),
                ctypes.byref(oi1), ctypes.byref(oi2),
            )
            if res_k == 2:
                act = Action(kind="reroll")
            elif res_k == 0:
                act = Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
            else:
                act = Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action on seed {s}: {res.error_message}")
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts += 1
        dt = time.perf_counter() - t0
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        rows.append({
            "seed": s, "score": int(eng.score), "turns": int(eng.turn),
            "blasts": int(blasts), "stranded": int(stranded),
            "rerolls_used": int(eng.stats.rerolls_used), "sec": round(dt, 3),
        })
    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def summarize_rows(rows: list[dict], wall_sec: float) -> dict:
    scores = [r["score"] for r in rows]
    ss = sorted(scores)
    n = len(scores)
    mean = sum(scores) / n
    sd = statistics.stdev(scores) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    return {
        "n": n, "mean": round(mean, 1), "ci95": round(1.96 * se, 1),
        "p10": ss[int(0.10 * (n - 1))], "p25": ss[int(0.25 * (n - 1))],
        "p50": int(statistics.median(scores)), "max": max(scores),
        "lt600": sum(x < 600 for x in scores),
        "ge3k": sum(x >= 3000 for x in scores),
        "ge5k": sum(x >= 5000 for x in scores),
        "ge10k": sum(x >= 10000 for x in scores),
        "blasts": round(sum(r["blasts"] for r in rows) / n, 2),
        "turns": round(sum(r["turns"] for r in rows) / n, 1),
        "stranded_ge3": sum(r.get("stranded", 0) >= 3 for r in rows),
        "rerolls_used": round(sum(r.get("rerolls_used", 0) for r in rows) / n, 2),
        "wall_sec": round(wall_sec, 1),
    }


def paired_stats(rows_a: list[dict], rows_b: list[dict]) -> dict:
    diffs = [a["score"] - b["score"] for a, b in zip(rows_a, rows_b)]
    n = len(diffs)
    w = sum(d > 0 for d in diffs)
    l = sum(d < 0 for d in diffs)
    d = n - w - l
    mean_d = sum(diffs) / n
    rng = random.Random(2026)
    boots = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(5000))
    return {
        "w": w, "l": l, "d": d, "diff": round(mean_d, 1),
        "boot_lo": round(boots[int(0.025 * len(boots))], 1),
        "boot_hi": round(boots[int(0.975 * len(boots))], 1),
    }


def run_parallel_eval(
    label: str,
    model_paths: list[str],
    gamma: float,
    search_mode: int,
    initial_rerolls: int,
    r_thresh: tuple[float, float, float],
    seeds: list[int],
    workers: int = 8,
) -> tuple[list[dict], dict]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = EVAL_DIR / f"{label}.jsonl"
    meta_file = EVAL_DIR / f"{label}.meta.json"
    if cache_file.exists() and meta_file.exists():
        rows = [json.loads(line) for line in cache_file.read_text().splitlines() if line.strip()]
        if len(rows) == len(seeds):
            st = json.loads(meta_file.read_text())
            log(f"  [CACHED {label:30s}] mean={st['mean']:6.1f} | P50={st['p50']:4d} | >=5k={st['ge5k']:2d} | {st['wall_sec']:5.1f}s")
            return rows, st

    chunks = [seeds[i::workers] for i in range(workers)]
    procs, part_files = [], []
    t0 = time.perf_counter()
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        pf = EVAL_DIR / f"{label}_part{idx}.jsonl"
        part_files.append(pf)
        procs.append(subprocess.Popen([
            sys.executable, str(Path(__file__).resolve()),
            "--eval-worker",
            "--models-json", json.dumps(model_paths),
            "--gamma", str(gamma),
            "--search-mode", str(search_mode),
            "--rerolls", str(initial_rerolls),
            "--r1", str(r_thresh[0]), "--r2", str(r_thresh[1]), "--r3", str(r_thresh[2]),
            "--seeds-json", json.dumps(ch),
            "--out", str(pf),
        ]))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"Eval worker failed for {label}")

    rows = []
    for pf in part_files:
        for line in pf.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
        pf.unlink(missing_ok=True)
    rows.sort(key=lambda r: r["seed"])
    dt = time.perf_counter() - t0
    st = summarize_rows(rows, dt)
    cache_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta_file.write_text(json.dumps(st, indent=2))
    log(
        f"  [{label:36s}] {dt:5.1f}s | mean={st['mean']:6.1f} (±{st['ci95']:4.1f}) "
        f"| P10/P50={st['p10']:3d}/{st['p50']:4d} | max={st['max']:5d} "
        f"| <600={st['lt600']:2d} | >=5k={st['ge5k']:2d} | blasts={st['blasts']:4.2f}"
    )
    return rows, st


def run_parallel_train(jobs: list[dict]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    procs = []
    for job in jobs:
        out_best = MODELS_DIR / f"{job['name']}_best.bin"
        out_final = MODELS_DIR / f"{job['name']}_final.bin"
        log_f = LOGS_DIR / f"{job['name']}.log"
        done_marker = MODELS_DIR / f"{job['name']}.done"
        if done_marker.exists() and out_best.exists() and out_final.exists():
            log(f"  [SKIP DONE] {job['name']}")
            continue
        cmd = [
            str(BIN_PATH),
            "--games", str(job["games"]),
            "--lr", str(job["lr"]),
            "--lr-end", str(job["lr_end"]),
            "--gamma", str(job["gamma"]),
            "--lambda", str(job["lam"]),
            "--eps", str(job["eps"]),
            "--eps-end", str(job["eps_end"]),
            "--ply", str(job.get("ply", 1)),
            "--eval-every", str(job.get("eval_every", 250000)),
            "--eval-games", str(job.get("eval_games", 200)),
            "--seed", str(job["seed"]),
            "--out", str(out_best),
            "--final-out", str(out_final),
        ]
        if job.get("init"):
            cmd.extend(["--init", str(job["init"])])
        fp = log_f.open("w")
        log(f"  [LAUNCH] {job['name']} ({job['games']:,} games, ply={job.get('ply', 1)}, gamma={job['gamma']}, lam={job['lam']})")
        p = subprocess.Popen(cmd, stdout=fp, stderr=subprocess.STDOUT)
        procs.append((job["name"], p, fp, done_marker))

    for name, p, fp, done_marker in procs:
        rc = p.wait()
        fp.close()
        if rc != 0:
            raise RuntimeError(f"Training job {name} failed with rc={rc}")
        done_marker.write_text(datetime.datetime.now().isoformat())
        log(f"  [FINISHED] {name}")


def write_v3_report(data: dict) -> None:
    lines = [
        "# V3 分阶段查表 + 轻量多模型集成 + 自适应残局深搜实验报告\n",
        f"- 完成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 总耗时：{data['total_minutes']:.1f} 分钟\n",
        "## 1. 阶段一：8 核 1,600 万局 1 步预训练（Dev `22001..22100`，无重抽 Mode 1）\n",
        "| 模型 | γ / λ | best 均分 | final 均分 | 晋级权重 |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for it in data["stage1_ranked"]:
        lines.append(
            f"| `{it['cfg']['name']}` | {it['cfg']['gamma']}/{it['cfg']['lam']} | {it['best_m1']['mean']} | {it['final_m1']['mean']} | `{Path(it['pick_model']).name}` |"
        )
    lines.append("\n## 2. 阶段二：前 4 名 2 步搜索自对弈马拉松（各 12 万局）+ 3 模型集成（Dev `22001..22100`，无重抽）\n")
    lines.append("| 参赛规格 | Mode 1 (2步+3残) | Mode 2 (3步+4残) | Mode 3 (自适应4~5步) | Mode 2 耗时 | Mode 3 耗时 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for m in data["stage2_evals"]:
        lines.append(
            f"| `{m['label']}` | {m['m1']['mean']} | **{m['m2']['mean']}** | **{m['m3']['mean']}** | {m['m2']['wall_sec']}s | {m['m3']['wall_sec']}s |"
        )
    lines.append("\n## 3. 阶段三：同深度 3 次重抽校准（Dev `22001..22100`，Mode 3）\n")
    lines.append(f"- 冠军规格：`{data['dev_champ']['label']}`")
    lines.append(f"- 最优同深度重抽阈值：`{data['best_reroll']['thresh']}` → Dev 均分 **{data['best_reroll']['stats']['mean']}**（P50={data['best_reroll']['stats']['p50']}，≥5k={data['best_reroll']['stats']['ge5k']} 局）\n")

    lines.append("## 4. 阶段四：终极 100 局完全未见盲测（`Seeds 1001..1100`，含 3 次重抽）\n")
    lines.append("| 选手 | 均分 (±95% CI) | P10 / P50 | 最高分 | <600 | ≥3k / ≥5k / ≥10k | 平均炸星 | 耗时 | 配对 vs V2 (4,194.4) |")
    lines.append("| --- | ---: | :---: | ---: | ---: | :---: | ---: | ---: | --- |")
    lines.append("| 旧手工冠军 `S03` (Mode 2) | 2150.7 (±300.9) | 407 / 1835 | 7245 | 16 | 29 / 4 / 0 | 9.66 | 399.9s | -2043.7 |")
    lines.append("| V2 冠军 `M3` (Mode 3) | **4194.4** (±621.7) | 751 / 3596 | 13876 | 4 | 61 / 32 / 8 | 19.20 | 1152.0s | 基准 |")
    for key, title in [
        ("blind_v3_m2", "V3 集成 (Mode 2 极速)"),
        ("blind_v3_m3", "V3 集成 (Mode 3 自适应4~5步)"),
        ("blind_v3_m4", "V3 集成 (Mode 4 超深4~5步)"),
    ]:
        st = data[key]["stats"]
        pv = data[key]["vs_v2"]
        lines.append(
            f"| **{title}** | **{st['mean']}** (±{st['ci95']}) | {st['p10']} / {st['p50']} | {st['max']} | {st['lt600']} | {st['ge3k']} / {st['ge5k']} / {st['ge10k']} | {st['blasts']} | {st['wall_sec']}s | **{pv['w']}W/{pv['l']}L/{pv['d']}D** ({pv['diff']:+.1f}, CI [{pv['boot_lo']:+.1f}, {pv['boot_hi']:+.1f}]) |"
        )

    g = data["grad_exam"]
    gv = g["vs_v2"]
    lines.append("\n## 5. 阶段五：完全未见毕业大考（`Seeds 2001..2100`，100 局，含 3 次重抽）\n")
    lines.append(f"- 参赛规格：`{g['label']}`")
    lines.append(
        f"- 毕业考成绩：均分 **{g['stats']['mean']}** (±{g['stats']['ci95']})，P10/P50 = {g['stats']['p10']}/{g['stats']['p50']}，"
        f"最高 **{g['stats']['max']}**，<600 崩盘 {g['stats']['lt600']} 局，≥5k {g['stats']['ge5k']} 局，平均炸星 {g['stats']['blasts']} 次"
    )
    lines.append(f"- 配对对战 V2 冠军（3,438.7）：**{gv['w']}W/{gv['l']}L/{gv['d']}D** ({gv['diff']:+.1f}, CI [{gv['boot_lo']:+.1f}, {gv['boot_hi']:+.1f}])\n")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote V3 report to {REPORT_PATH}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-worker", action="store_true")
    ap.add_argument("--models-json", type=str)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--search-mode", type=int, default=1)
    ap.add_argument("--rerolls", type=int, default=0)
    ap.add_argument("--r1", type=float, default=0.0)
    ap.add_argument("--r2", type=float, default=0.0)
    ap.add_argument("--r3", type=float, default=0.0)
    ap.add_argument("--seeds-json", type=str)
    ap.add_argument("--out", type=str)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.eval_worker:
        eval_worker(
            json.loads(args.models_json), args.gamma, args.search_mode, args.rerolls,
            args.r1, args.r2, args.r3, json.loads(args.seeds_json), Path(args.out),
        )
        return

    t_all = time.perf_counter()
    dev_seeds = list(range(22001, 22101))
    blind_seeds = list(range(1001, 1101))
    grad_seeds = list(range(2001, 2101))

    log("======================================================================")
    log("STARTING V3 MULTI-STAGE + ENSEMBLE + 5-PLY ENDGAME CAMPAIGN (8 CORES)")
    log("======================================================================")

    # STAGE 1: 8 x 2,000,000 games
    log("\n--- STAGE 1: 8-Core Parallel Pre-Training (8 x 2,000,000 = 16,000,000 games) ---")
    s1_jobs = [dict(c, ply=1, eval_every=400000, eval_games=200) for c in STAGE1_CONFIGS]
    run_parallel_train(s1_jobs)

    log("\n--- STAGE 1 EVAL: Comparing *_best vs *_final on Dev (Seeds 22001..22100, Mode 1) ---")
    s1_ranked = []
    for cfg in STAGE1_CONFIGS:
        mb = str(MODELS_DIR / f"{cfg['name']}_best.bin")
        mf = str(MODELS_DIR / f"{cfg['name']}_final.bin")
        _, sb = run_parallel_eval(f"s1_{cfg['name']}_best_m1", [mb], cfg["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        _, sf = run_parallel_eval(f"s1_{cfg['name']}_final_m1", [mf], cfg["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        pick_m = mb if sb["mean"] >= sf["mean"] else mf
        pick_s = sb if sb["mean"] >= sf["mean"] else sf
        s1_ranked.append({"cfg": cfg, "best_m1": sb, "final_m1": sf, "pick_model": pick_m, "pick_score": pick_s["mean"]})
    s1_ranked.sort(key=lambda x: x["pick_score"], reverse=True)
    (EXP_DIR / "stage1_summary.json").write_text(json.dumps(s1_ranked, indent=2))

    top4 = s1_ranked[:4]
    log("\n>>> STAGE 1 TOP-4: " + " | ".join(f"{x['cfg']['name']}({x['pick_score']})" for x in top4))

    # STAGE 2: Top-4 -> 120,000 2-ply Expectimax self-play games each (4 parallel cores)
    log("\n--- STAGE 2: Top-4 2-Ply Expectimax Self-Play Marathon (4 x 120,000 games) ---")
    s2_jobs = []
    for idx, item in enumerate(top4, 1):
        c = item["cfg"]
        s2_jobs.append({
            "name": f"S2_T{idx}_{c['name']}_2ply120k",
            "games": 120000, "lr": 0.025, "lr_end": 0.002,
            "gamma": c["gamma"], "lam": c["lam"],
            "eps": 0.020, "eps_end": 0.002,
            "ply": 2, "eval_every": 20000, "eval_games": 200,
            "seed": 400 + idx, "init": item["pick_model"],
        })
    run_parallel_train(s2_jobs)

    log("\n--- STAGE 2 EVAL: Selecting best checkpoint per branch & testing Top-3 / Top-4 Ensemble ---")
    branch_best = []
    for job in s2_jobs:
        mb = str(MODELS_DIR / f"{job['name']}_best.bin")
        mf = str(MODELS_DIR / f"{job['name']}_final.bin")
        _, sb = run_parallel_eval(f"s2_{job['name']}_best_m1", [mb], job["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        _, sf = run_parallel_eval(f"s2_{job['name']}_final_m1", [mf], job["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        pick = mb if sb["mean"] >= sf["mean"] else mf
        branch_best.append({"name": job["name"], "model": pick, "gamma": job["gamma"], "m1_score": max(sb["mean"], sf["mean"])})
    branch_best.sort(key=lambda x: x["m1_score"], reverse=True)

    stage2_evals = []
    candidates = [
        ("Single_Top1", [branch_best[0]["model"]], branch_best[0]["gamma"]),
        ("Ensemble_Top3", [b["model"] for b in branch_best[:3]], 0.992),
        ("Ensemble_Top4", [b["model"] for b in branch_best[:4]], 0.992),
    ]
    for label, mlist, gam in candidates:
        _, m1 = run_parallel_eval(f"s2_{label}_m1", mlist, gam, 1, 0, (0, 0, 0), dev_seeds, args.workers)
        _, m2 = run_parallel_eval(f"s2_{label}_m2", mlist, gam, 2, 0, (0, 0, 0), dev_seeds, args.workers)
        _, m3 = run_parallel_eval(f"s2_{label}_m3", mlist, gam, 3, 0, (0, 0, 0), dev_seeds, args.workers)
        stage2_evals.append({"label": label, "models": mlist, "gamma": gam, "m1": m1, "m2": m2, "m3": m3})
    stage2_evals.sort(key=lambda x: x["m3"]["mean"], reverse=True)
    dev_champ = stage2_evals[0]
    (EXP_DIR / "stage2_summary.json").write_text(json.dumps(stage2_evals, indent=2))
    log(f"\n>>> STAGE 2 DEV CHAMPION: {dev_champ['label']} (Mode2={dev_champ['m2']['mean']}, Mode3={dev_champ['m3']['mean']})")

    # STAGE 3: Same-depth 3-reroll threshold calibration on Dev (Mode 3)
    log("\n--- STAGE 3: Same-Depth 3-Reroll Calibration on Dev (Seeds 22001..22100, Mode 3) ---")
    rr_grid = [
        ("R0_death_only",  (0.0, 0.0, 0.0)),
        ("R1_50_80_120",   (50.0, 80.0, 120.0)),
        ("R2_80_120_170",  (80.0, 120.0, 170.0)),
        ("R3_110_160_220", (110.0, 160.0, 220.0)),
    ]
    best_rr = None
    for rname, rth in rr_grid:
        _, rst = run_parallel_eval(
            f"s3_rr_{rname}", dev_champ["models"], dev_champ["gamma"],
            3, 3, rth, dev_seeds, args.workers,
        )
        if best_rr is None or rst["mean"] > best_rr["stats"]["mean"]:
            best_rr = {"name": rname, "thresh": rth, "stats": rst}
    log(f"\n>>> BEST SAME-DEPTH REROLL: {best_rr['name']} {best_rr['thresh']} -> Dev Mode3 mean={best_rr['stats']['mean']}")

    # STAGE 4: Final Untouched Blind Showdown (Seeds 1001..1100, 3 rerolls)
    log("\n--- STAGE 4: UNTOUCHED BLIND 100-GAME SHOWDOWN (Seeds 1001..1100, 3 rerolls) ---")
    v2_blind_rows = [json.loads(l) for l in V2_BLIND_JSONL.read_text().splitlines() if l.strip()]
    v2_grad_rows = [json.loads(l) for l in V2_GRAD_JSONL.read_text().splitlines() if l.strip()]

    r_m2, st_m2 = run_parallel_eval("blind_v3_m2", dev_champ["models"], dev_champ["gamma"], 2, 3, best_rr["thresh"], blind_seeds, args.workers)
    r_m3, st_m3 = run_parallel_eval("blind_v3_m3", dev_champ["models"], dev_champ["gamma"], 3, 3, best_rr["thresh"], blind_seeds, args.workers)
    r_m4, st_m4 = run_parallel_eval("blind_v3_m4", dev_champ["models"], dev_champ["gamma"], 4, 3, best_rr["thresh"], blind_seeds, args.workers)

    p_m2 = paired_stats(r_m2, v2_blind_rows)
    p_m3 = paired_stats(r_m3, v2_blind_rows)
    p_m4 = paired_stats(r_m4, v2_blind_rows)
    log(f">>> BLIND Mode 2 vs V2(4194.4): {p_m2['w']}W/{p_m2['l']}L/{p_m2['d']}D ({p_m2['diff']:+.1f})")
    log(f">>> BLIND Mode 3 vs V2(4194.4): {p_m3['w']}W/{p_m3['l']}L/{p_m3['d']}D ({p_m3['diff']:+.1f})")
    log(f">>> BLIND Mode 4 vs V2(4194.4): {p_m4['w']}W/{p_m4['l']}L/{p_m4['d']}D ({p_m4['diff']:+.1f})")

    # STAGE 5: Untouched Graduation Exam (Seeds 2001..2100) using best blind mode
    best_mode = max([(2, st_m2["mean"]), (3, st_m3["mean"]), (4, st_m4["mean"])], key=lambda x: x[1])[0]
    log(f"\n--- STAGE 5: UNTOUCHED GRADUATION EXAM (Seeds 2001..2100, Mode {best_mode}) ---")
    r_grad, st_grad = run_parallel_eval(f"grad_v3_m{best_mode}", dev_champ["models"], dev_champ["gamma"], best_mode, 3, best_rr["thresh"], grad_seeds, args.workers)
    p_grad = paired_stats(r_grad, v2_grad_rows)
    log(f">>> GRAD Mode {best_mode} vs V2(3438.7): {p_grad['w']}W/{p_grad['l']}L/{p_grad['d']}D ({p_grad['diff']:+.1f})")

    total_min = (time.perf_counter() - t_all) / 60.0
    final_data = {
        "total_minutes": round(total_min, 1),
        "stage1_ranked": s1_ranked,
        "stage2_evals": stage2_evals,
        "dev_champ": dev_champ,
        "best_reroll": best_rr,
        "blind_v3_m2": {"stats": st_m2, "vs_v2": p_m2},
        "blind_v3_m3": {"stats": st_m3, "vs_v2": p_m3},
        "blind_v3_m4": {"stats": st_m4, "vs_v2": p_m4},
        "grad_exam": {"label": f"{dev_champ['label']} (Mode {best_mode})", "stats": st_grad, "vs_v2": p_grad},
    }
    (EXP_DIR / "v3_final.json").write_text(json.dumps(final_data, indent=2))
    write_v3_report(final_data)
    log(f"=== V3 CAMPAIGN COMPLETE IN {total_min:.1f} MINUTES ===")


if __name__ == "__main__":
    main()
