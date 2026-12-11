"""Overnight 6-Hour Pure-C Self-Play TD(lambda) N-Tuple Campaign for UNITE! (5x5).

Stages:
  Stage 1: 8-core parallel sweep (1,000,000 games x 8 configs = 8,000,000 games)
           + Dev Arena eval (Seeds 22001..22100, zero reroll, 1-ply & 2-ply+3end)
  Stage 2: Deep Marathon on Top-2 Stage-1 winners (4 parallel branches):
           - 2x 5,000,000 more 1-ply TD(lambda) games
           - 2x 40,000 2-ply Expectimax TD(lambda) self-play games
           + Dev Arena eval across 1-ply / 2-ply+3end / 3-ply+4end / 4-ply deep
  Stage 3: Learned 3-Reroll EV threshold calibration on Dev (Seeds 22001..22100)
  Stage 4: Final Untouched Blind 100-Game Showdown (Seeds 1001..1100, 3 rerolls)
           vs S03 (2,150.7), testing both Mode 2 (same depth) & Mode 3 (4-ply deep)
  Stage 5: Auto-Graduation Exam (Seeds 2001..2100) if blind champion beats S03,
           + auto-generated MORNING_REPORT.md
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
BIN_PATH = EXP_DIR / "td_train"
LIB_PATH = EXP_DIR / "libtd_ntuple.dylib"
REPORT_PATH = EXP_DIR / "MORNING_REPORT.md"

STAGE1_CONFIGS = [
    {"name": "C1_lam05_g99_tc",   "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.990, "lam": 0.50, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 101},
    {"name": "C2_lam07_g99_tc",   "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.990, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 102},
    {"name": "C3_lam085_g99_tc",  "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.990, "lam": 0.85, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 103},
    {"name": "C4_lam07_g995_tc",  "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.995, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 104},
    {"name": "C5_lam085_g995_tc", "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.995, "lam": 0.85, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 105},
    {"name": "C6_lam07_g98_tc",   "games": 1000000, "lr": 0.15, "lr_end": 0.010, "gamma": 0.980, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "tc": 1, "seed": 106},
    {"name": "C7_lam07_g99_notc", "games": 1000000, "lr": 0.10, "lr_end": 0.005, "gamma": 0.990, "lam": 0.70, "eps": 0.05, "eps_end": 0.005, "tc": 0, "seed": 107},
    {"name": "C8_lam07_g99_hilr", "games": 1000000, "lr": 0.25, "lr_end": 0.005, "gamma": 0.990, "lam": 0.70, "eps": 0.08, "eps_end": 0.005, "tc": 1, "seed": 108},
]


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_td_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_init_tables.restype = None
    lib.td_load_weights.argtypes = [ctypes.c_char_p]
    lib.td_load_weights.restype = ctypes.c_int
    lib.td_select_action.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action.restype = ctypes.c_int
    lib.td_init_tables()
    return lib


def eval_worker(
    engine_kind: str,
    model_path: str,
    gamma: float,
    search_mode: int,
    initial_rerolls: int,
    r1: float,
    r2: float,
    r3: float,
    seeds: list[int],
    out_file: Path,
) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    from engine.fast_sim import FastState
    from engine.models import Action

    if engine_kind == "S03":
        configure_c_engine(
            pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
            endgame_4ply_empty=7, k3_full=6, k4_end=3,
        )
        pol_c = CExpectimaxPolicy(
            eval_mode=0, search_mode=search_mode, discount=0.90,
            use_reroll=(initial_rerolls > 0),
        )
        lib_td = None
    else:
        lib_td = load_td_lib()
        rc = lib_td.td_load_weights(model_path.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"Failed to load TD weights {model_path}: rc={rc}")
        pol_c = None

    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, initial_rerolls=initial_rerolls, record_history=False)
        blasts = 0
        while not eng.game_over and eng.turn < 4000:
            if pol_c is not None:
                act = pol_c.select_action(eng)
            else:
                piece = eng.current_piece
                st = FastState.from_engine(eng)
                grid_arr = (ctypes.c_int8 * 25)(*st.grid)
                tags_arr = (ctypes.c_int32 * 25)(*st.tags)
                oi1 = ctypes.c_int(-1)
                oi2 = ctypes.c_int(-1)
                res_k = lib_td.td_select_action(
                    grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1),
                    ctypes.c_int32(st.empty_count),
                    ctypes.c_int(1 if piece.kind == "double" else 0),
                    ctypes.c_int(piece.num1), ctypes.c_int(piece.num2 or 0),
                    ctypes.c_int(eng.rerolls_left),
                    ctypes.c_int(search_mode), ctypes.c_double(gamma),
                    ctypes.c_double(r1), ctypes.c_double(r2), ctypes.c_double(r3),
                    ctypes.byref(oi1), ctypes.byref(oi2),
                )
                if res_k == 2:
                    act = Action(kind="reroll")
                elif res_k == 0:
                    i1 = oi1.value
                    act = Action(kind="place_single", first=(i1 % 5, i1 // 5))
                else:
                    i1, i2 = oi1.value, oi2.value
                    act = Action(kind="place_pair", first=(i1 % 5, i1 // 5), second=(i2 % 5, i2 // 5))
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action on seed {s}: {res.error_message}")
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts += 1
        dt = time.perf_counter() - t0
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        rows.append({
            "seed": s,
            "score": int(eng.score),
            "turns": int(eng.turn),
            "blasts": int(blasts),
            "stranded": int(stranded),
            "rerolls_used": int(eng.stats.rerolls_used),
            "sec": round(dt, 3),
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
        "n": n,
        "mean": round(mean, 1),
        "ci95": round(1.96 * se, 1),
        "p10": ss[int(0.10 * (n - 1))],
        "p25": ss[int(0.25 * (n - 1))],
        "p50": int(statistics.median(scores)),
        "max": max(scores),
        "lt600": sum(x < 600 for x in scores),
        "ge3k": sum(x >= 3000 for x in scores),
        "blasts": round(sum(r["blasts"] for r in rows) / n, 2),
        "turns": round(sum(r["turns"] for r in rows) / n, 1),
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
        "w": w, "l": l, "d": d,
        "diff": round(mean_d, 1),
        "boot_lo": round(boots[int(0.025 * len(boots))], 1),
        "boot_hi": round(boots[int(0.975 * len(boots))], 1),
    }


def run_parallel_eval(
    label: str,
    engine_kind: str,
    model_path: str,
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
            log(f"  [CACHED {label:28s}] mean={st['mean']:6.1f} | P50={st['p50']:4d} | blasts={st['blasts']:4.2f} | {st['wall_sec']:5.1f}s")
            return rows, st

    chunks = [seeds[i::workers] for i in range(workers)]
    procs = []
    part_files = []
    t0 = time.perf_counter()
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        pf = EVAL_DIR / f"{label}_part{idx}.jsonl"
        part_files.append(pf)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--eval-worker",
            "--engine-kind", engine_kind,
            "--model-path", model_path,
            "--gamma", str(gamma),
            "--search-mode", str(search_mode),
            "--rerolls", str(initial_rerolls),
            "--r1", str(r_thresh[0]), "--r2", str(r_thresh[1]), "--r3", str(r_thresh[2]),
            "--seeds-json", json.dumps(ch),
            "--out", str(pf),
        ]
        procs.append(subprocess.Popen(cmd))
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
        f"  [{label:35s}] {dt:5.1f}s | mean={st['mean']:6.1f} (±{st['ci95']:4.1f}) "
        f"| P10/P50={st['p10']:3d}/{st['p50']:4d} | max={st['max']:4d} "
        f"| <600={st['lt600']:2d} | >=3k={st['ge3k']:2d} | blasts={st['blasts']:4.2f}"
    )
    return rows, st


def run_parallel_train(jobs: list[dict]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    procs = []
    for job in jobs:
        out_m = MODELS_DIR / f"{job['name']}.bin"
        log_f = LOGS_DIR / f"{job['name']}.log"
        done_marker = MODELS_DIR / f"{job['name']}.done"
        if done_marker.exists() and out_m.exists():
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
            "--tc", str(job["tc"]),
            "--ply", str(job.get("ply", 1)),
            "--eval-every", str(job.get("eval_every", 100000)),
            "--seed", str(job["seed"]),
            "--out", str(out_m),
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


def write_morning_report(data: dict) -> None:
    lines = []
    lines.append("# 夜间纯 C 自对弈 TD(λ) 学习叶子实验报告\n")
    lines.append(f"- 完成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 总耗时：{data['total_minutes']:.1f} 分钟\n")

    lines.append("## 1. 阶段一：8 核并行大筛（每组 100 万局，共 800 万局自对弈）")
    lines.append("Dev 盲测集：`Seeds 22001..22100`（100 局，关闭重抽，纯拼叶子眼光）：\n")
    lines.append("| 配置名 | γ / λ / TC | 1 步直选均分 | 2 步+残局 3 步均分 | 中位数 | 平均炸星 | 耗时 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    s03_dev = data["s03_dev_m1"]
    lines.append(f"| **基准 `S03`** | 手工启发式 | — | **{s03_dev['mean']}** | {s03_dev['p50']} | {s03_dev['blasts']} | {s03_dev['wall_sec']}s |")
    for item in data["stage1_ranked"]:
        c = item["cfg"]
        e1 = item["eval_m0"]
        e2 = item["eval_m1"]
        lines.append(
            f"| `{c['name']}` | {c['gamma']}/{c['lam']}/TC={c['tc']} | {e1['mean']} | **{e2['mean']}** | {e2['p50']} | {e2['blasts']} | {e2['wall_sec']}s |"
        )
    lines.append("")

    lines.append("## 2. 阶段二：前两名深度马拉松（500 万局 1 步续训 + 4 万局 2 步搜索自对弈）")
    lines.append("Dev 盲测集：`Seeds 22001..22100`（100 局，关闭重抽）：\n")
    lines.append("| 模型 | Mode 0 (1步) | Mode 1 (2步+3残) | Mode 2 (3步+4残) | Mode 3 (4步深搜) | Mode 2 耗时 | Mode 3 耗时 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| **基准 `S03`** | — | {data['s03_dev_m1']['mean']} | **{data['s03_dev_m2']['mean']}** | — | {data['s03_dev_m2']['wall_sec']}s | — |"
    )
    for m in data["stage2_results"]:
        lines.append(
            f"| `{m['name']}` | {m['m0']['mean']} | {m['m1']['mean']} | **{m['m2']['mean']}** | **{m['m3']['mean']}** | {m['m2']['wall_sec']}s | {m['m3']['wall_sec']}s |"
        )
    lines.append("")

    lines.append("## 3. 阶段三：学习叶子 3 次重抽阈值校准（Dev `22001..22100`，Mode 2）\n")
    lines.append(f"- 晋级冠军模型：`{data['dev_champ']['name']}`（γ={data['dev_champ']['gamma']}）")
    lines.append(f"- 最优重抽阈值：`{data['best_reroll']['thresh']}` → Dev 均分 **{data['best_reroll']['stats']['mean']}**（P50={data['best_reroll']['stats']['p50']}，平均用重抽 {data['best_reroll']['stats']['rerolls_used']} 次）\n")

    lines.append("## 4. 阶段四：终极 100 局完全未见盲测对决（`Seeds 1001..1100`，含 3 次重抽）\n")
    lines.append("| 参赛选手 | 均分 (±95% CI) | P10 / P25 / P50 | 最高分 | <600 崩盘 | ≥3000 局 | 平均炸星 | 100 局耗时 | 配对对战 `S03` |")
    lines.append("| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |")
    b_s03 = data["blind_s03"]
    lines.append(
        f"| **卫冕冠军 `S03` (Mode 2)** | **{b_s03['mean']}** (±{b_s03['ci95']}) | {b_s03['p10']}/{b_s03['p25']}/{b_s03['p50']} | {b_s03['max']} | {b_s03['lt600']} | {b_s03['ge3k']} | {b_s03['blasts']} | {b_s03['wall_sec']}s | 基准 |"
    )
    for key, label in [("blind_td_m2", "纯自对弈学习叶子 (Mode 2 同深)"), ("blind_td_m3", "纯自对弈学习叶子 (Mode 3 4步深搜)")]:
        st = data[key]["stats"]
        pr = data[key]["paired"]
        lines.append(
            f"| **{label}** | **{st['mean']}** (±{st['ci95']}) | {st['p10']}/{st['p25']}/{st['p50']} | {st['max']} | {st['lt600']} | {st['ge3k']} | {st['blasts']} | {st['wall_sec']}s | **{pr['w']}W/{pr['l']}L/{pr['d']}D** ({pr['diff']:+.1f}, CI [{pr['boot_lo']:+.1f}, {pr['boot_hi']:+.1f}]) |"
        )
    lines.append("")

    if data.get("grad_exam"):
        g = data["grad_exam"]
        lines.append("## 5. 阶段五：自动毕业大考（`Seeds 2001..2100`，100 局，含 3 次重抽）\n")
        lines.append(f"- 晋级规格：`{g['label']}`")
        lines.append(f"- 毕业考成绩：均分 **{g['stats']['mean']}** (±{g['stats']['ci95']})，P10/P50 = {g['stats']['p10']}/{g['stats']['p50']}，最高分 {g['stats']['max']}，<600 崩盘 {g['stats']['lt600']} 局，平均炸星 {g['stats']['blasts']} 次")
        lines.append(f"- 对照 `S03` 历史毕业考成绩：均分 2034.2，P10/P50 = 495/1465\n")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote morning report to {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-worker", action="store_true")
    parser.add_argument("--engine-kind", type=str)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--search-mode", type=int, default=1)
    parser.add_argument("--rerolls", type=int, default=0)
    parser.add_argument("--r1", type=float, default=0.0)
    parser.add_argument("--r2", type=float, default=0.0)
    parser.add_argument("--r3", type=float, default=0.0)
    parser.add_argument("--seeds-json", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.eval_worker:
        eval_worker(
            args.engine_kind, args.model_path, args.gamma, args.search_mode,
            args.rerolls, args.r1, args.r2, args.r3,
            json.loads(args.seeds_json), Path(args.out),
        )
        return

    t_campaign = time.perf_counter()
    dev_seeds = list(range(22001, 22101))
    blind_seeds = list(range(1001, 1101))
    grad_seeds = list(range(2001, 2101))

    log("=================================================================")
    log("STARTING OVERNIGHT PURE-C TD(LAMBDA) N-TUPLE CAMPAIGN (8 CORES)")
    log("=================================================================")

    # Dev S03 baselines (zero reroll, Mode 1 & Mode 2)
    log("\n--- Baseline: S03 on Dev Arena (Seeds 22001..22100, zero reroll) ---")
    _, s03_dev_m1 = run_parallel_eval("dev_S03_m1_r0", "S03", "", 0.90, 1, 0, (0, 0, 0), dev_seeds, args.workers)
    _, s03_dev_m2 = run_parallel_eval("dev_S03_m2_r0", "S03", "", 0.90, 2, 0, (0, 0, 0), dev_seeds, args.workers)

    # STAGE 1: 8 configs x 1,000,000 games in parallel
    log("\n--- STAGE 1: 8-Core Parallel Sweep (8 x 1,000,000 = 8,000,000 games) ---")
    s1_jobs = [dict(cfg, ply=1, eval_every=200000) for cfg in STAGE1_CONFIGS]
    run_parallel_train(s1_jobs)

    log("\n--- STAGE 1 EVAL: Dev Arena (Seeds 22001..22100, zero reroll) ---")
    stage1_ranked = []
    for cfg in STAGE1_CONFIGS:
        mpath = str(MODELS_DIR / f"{cfg['name']}.bin")
        _, e0 = run_parallel_eval(f"s1_{cfg['name']}_m0", "TD", mpath, cfg["gamma"], 0, 0, (0, 0, 0), dev_seeds, args.workers)
        _, e1 = run_parallel_eval(f"s1_{cfg['name']}_m1", "TD", mpath, cfg["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        stage1_ranked.append({"cfg": cfg, "model": mpath, "eval_m0": e0, "eval_m1": e1})
    stage1_ranked.sort(key=lambda x: x["eval_m1"]["mean"], reverse=True)
    (EXP_DIR / "stage1_summary.json").write_text(json.dumps(stage1_ranked, indent=2))

    top1 = stage1_ranked[0]
    top2 = stage1_ranked[1]
    log(f"\n>>> STAGE 1 TOP-2: 1) {top1['cfg']['name']} ({top1['eval_m1']['mean']}) | 2) {top2['cfg']['name']} ({top2['eval_m1']['mean']})")

    # STAGE 2: Deep Marathon (5M 1-ply continuation + 40k 2-ply Expectimax self-play)
    log("\n--- STAGE 2: Deep Marathon (2x 5,000,000 1-ply + 2x 40,000 2-ply Expectimax self-play) ---")
    s2_jobs = [
        {
            "name": f"M1_{top1['cfg']['name']}_5M",
            "games": 5000000, "lr": 0.020, "lr_end": 0.002,
            "gamma": top1["cfg"]["gamma"], "lam": top1["cfg"]["lam"],
            "eps": 0.015, "eps_end": 0.002, "tc": top1["cfg"]["tc"],
            "ply": 1, "eval_every": 500000, "seed": 201, "init": top1["model"],
        },
        {
            "name": f"M2_{top2['cfg']['name']}_5M",
            "games": 5000000, "lr": 0.020, "lr_end": 0.002,
            "gamma": top2["cfg"]["gamma"], "lam": top2["cfg"]["lam"],
            "eps": 0.015, "eps_end": 0.002, "tc": top2["cfg"]["tc"],
            "ply": 1, "eval_every": 500000, "seed": 202, "init": top2["model"],
        },
        {
            "name": f"M3_{top1['cfg']['name']}_2plySP",
            "games": 40000, "lr": 0.030, "lr_end": 0.003,
            "gamma": top1["cfg"]["gamma"], "lam": top1["cfg"]["lam"],
            "eps": 0.020, "eps_end": 0.003, "tc": top1["cfg"]["tc"],
            "ply": 2, "eval_every": 5000, "seed": 203, "init": top1["model"],
        },
        {
            "name": f"M4_{top2['cfg']['name']}_2plySP",
            "games": 40000, "lr": 0.030, "lr_end": 0.003,
            "gamma": top2["cfg"]["gamma"], "lam": top2["cfg"]["lam"],
            "eps": 0.020, "eps_end": 0.003, "tc": top2["cfg"]["tc"],
            "ply": 2, "eval_every": 5000, "seed": 204, "init": top2["model"],
        },
    ]
    run_parallel_train(s2_jobs)

    log("\n--- STAGE 2 EVAL: Dev Arena across Mode 0 / 1 / 2 / 3 (zero reroll) ---")
    stage2_results = []
    for job in s2_jobs:
        mpath = str(MODELS_DIR / f"{job['name']}.bin")
        _, m0 = run_parallel_eval(f"s2_{job['name']}_m0", "TD", mpath, job["gamma"], 0, 0, (0, 0, 0), dev_seeds, args.workers)
        _, m1 = run_parallel_eval(f"s2_{job['name']}_m1", "TD", mpath, job["gamma"], 1, 0, (0, 0, 0), dev_seeds, args.workers)
        _, m2 = run_parallel_eval(f"s2_{job['name']}_m2", "TD", mpath, job["gamma"], 2, 0, (0, 0, 0), dev_seeds, args.workers)
        _, m3 = run_parallel_eval(f"s2_{job['name']}_m3", "TD", mpath, job["gamma"], 3, 0, (0, 0, 0), dev_seeds, args.workers)
        stage2_results.append({
            "name": job["name"], "model": mpath, "gamma": job["gamma"],
            "m0": m0, "m1": m1, "m2": m2, "m3": m3,
        })
    stage2_results.sort(key=lambda x: max(x["m2"]["mean"], x["m3"]["mean"]), reverse=True)
    (EXP_DIR / "stage2_summary.json").write_text(json.dumps(stage2_results, indent=2))
    dev_champ = stage2_results[0]
    log(f"\n>>> STAGE 2 DEV CHAMPION: {dev_champ['name']} (Mode2={dev_champ['m2']['mean']}, Mode3={dev_champ['m3']['mean']})")

    # STAGE 3: Reroll Threshold Calibration on Dev (Seeds 22001..22100, 3 rerolls, Mode 2)
    log("\n--- STAGE 3: Learned 3-Reroll EV Threshold Calibration on Dev (Seeds 22001..22100) ---")
    reroll_grid = [
        ("R0_death_only", (0.0, 0.0, 0.0)),
        ("R1_40_60_90",   (40.0, 60.0, 90.0)),
        ("R2_60_90_130",  (60.0, 90.0, 130.0)),
        ("R3_90_130_180", (90.0, 130.0, 180.0)),
        ("R4_130_180_250", (130.0, 180.0, 250.0)),
    ]
    best_rr = None
    for rname, rth in reroll_grid:
        _, rst = run_parallel_eval(
            f"s3_rr_{rname}", "TD", dev_champ["model"], dev_champ["gamma"],
            2, 3, rth, dev_seeds, args.workers,
        )
        if best_rr is None or rst["mean"] > best_rr["stats"]["mean"]:
            best_rr = {"name": rname, "thresh": rth, "stats": rst}
    log(f"\n>>> BEST REROLL CONFIG: {best_rr['name']} {best_rr['thresh']} -> Dev mean={best_rr['stats']['mean']}")

    # STAGE 4: Final Untouched Blind Showdown on Seeds 1001..1100 (3 rerolls)
    log("\n--- STAGE 4: UNTOUCHED BLIND 100-GAME SHOWDOWN (Seeds 1001..1100, 3 rerolls) ---")
    rows_s03, st_s03 = run_parallel_eval("blind_S03_m2_r3", "S03", "", 0.90, 2, 3, (0, 0, 0), blind_seeds, args.workers)
    rows_td2, st_td2 = run_parallel_eval(
        "blind_TD_m2_r3", "TD", dev_champ["model"], dev_champ["gamma"],
        2, 3, best_rr["thresh"], blind_seeds, args.workers,
    )
    rows_td3, st_td3 = run_parallel_eval(
        "blind_TD_m3_r3", "TD", dev_champ["model"], dev_champ["gamma"],
        3, 3, best_rr["thresh"], blind_seeds, args.workers,
    )
    p_m2 = paired_stats(rows_td2, rows_s03)
    p_m3 = paired_stats(rows_td3, rows_s03)
    log(f">>> BLIND HEAD-TO-HEAD Mode 2 vs S03: {p_m2['w']}W/{p_m2['l']}L/{p_m2['d']}D (diff={p_m2['diff']:+.1f}, CI [{p_m2['boot_lo']:+.1f}, {p_m2['boot_hi']:+.1f}])")
    log(f">>> BLIND HEAD-TO-HEAD Mode 3 vs S03: {p_m3['w']}W/{p_m3['l']}L/{p_m3['d']}D (diff={p_m3['diff']:+.1f}, CI [{p_m3['boot_lo']:+.1f}, {p_m3['boot_hi']:+.1f}])")

    # STAGE 5: Auto-Graduation Exam if either beats S03!
    grad_exam = None
    best_blind_mode = 3 if st_td3["mean"] >= st_td2["mean"] else 2
    best_blind_mean = max(st_td2["mean"], st_td3["mean"])
    if best_blind_mean > st_s03["mean"]:
        log(f"\n--- STAGE 5: AUTO-GRADUATION EXAM (Seeds 2001..2100, Mode {best_blind_mode}) ---")
        _, st_grad = run_parallel_eval(
            f"grad_TD_m{best_blind_mode}_r3", "TD", dev_champ["model"], dev_champ["gamma"],
            best_blind_mode, 3, best_rr["thresh"], grad_seeds, args.workers,
        )
        grad_exam = {"label": f"{dev_champ['name']} (Mode {best_blind_mode})", "stats": st_grad}

    total_min = (time.perf_counter() - t_campaign) / 60.0
    final_data = {
        "total_minutes": round(total_min, 1),
        "s03_dev_m1": s03_dev_m1,
        "s03_dev_m2": s03_dev_m2,
        "stage1_ranked": stage1_ranked,
        "stage2_results": stage2_results,
        "dev_champ": dev_champ,
        "best_reroll": best_rr,
        "blind_s03": st_s03,
        "blind_td_m2": {"stats": st_td2, "paired": p_m2},
        "blind_td_m3": {"stats": st_td3, "paired": p_m3},
        "grad_exam": grad_exam,
    }
    (EXP_DIR / "overnight_final.json").write_text(json.dumps(final_data, indent=2))
    write_morning_report(final_data)
    log(f"=== OVERNIGHT CAMPAIGN COMPLETE IN {total_min:.1f} MINUTES ===")


if __name__ == "__main__":
    main()
