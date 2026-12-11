"""V3.1 Zero-Retraining Search Speedup + Survival Optimization Sweep.

Reuses the 4 V3 champion weights (Ensemble_Top4) with libtd_v31.dylib:
  - 5.3x faster per turn (pre-averaged linear weights + no-merge fast path + persistent TT + margin pruning)
  - Fixes V3's inverted reroll thresholds (r3 <= r2 <= r1, protecting the last life-saving reroll)
  - A/B tests smooth phase blending (empty 8..9) and restored empty=11..12 4-ply window

Strict Zero-Leakage Protocol:
  - Step 1 (Dev 22001..22100): Fast Mode 2 screen of reroll & blend configs (~2.5 min each)
  - Step 2 (Dev 22001..22100): Confirm Top-2 configs on Mode 3 (~7 min each)
  - Step 3 (Untouched Blind 1001..1100): Mode 3 & Mode 4 showdown vs V3 (4,444.2) & V2 (4,194.4)
  - Step 4 (Untouched Grad 2001..2100): Mode 4 graduation exam vs V3 (4,725.8) & V2 (3,438.7)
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
EVAL_DIR = EXP_DIR / "evals"
LIB_PATH = EXP_DIR / "libtd_v31.dylib"
REPORT_PATH = EXP_DIR / "V31_REPORT.md"

V3_FINAL_JSON = ROOT / "learned_leaf_exp/v3_multistage/v3_final.json"
V3_BLIND_M4_JSONL = ROOT / "learned_leaf_exp/v3_multistage/evals/blind_v3_m4.jsonl"
V3_GRAD_M4_JSONL = ROOT / "learned_leaf_exp/v3_multistage/evals/grad_v3_m4.jsonl"
V2_BLIND_JSONL = ROOT / "learned_leaf_exp/overnight_td/evals/blind_TD_m3_r3.jsonl"
V2_GRAD_JSONL = ROOT / "learned_leaf_exp/overnight_td/evals/grad_TD_m3_r3.jsonl"


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_v31_lib(model_paths: list[str], blend_mode: int, prune_m4: float, prune_m5: float) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.td_load_weights_slot.restype = ctypes.c_int
    lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
    lib.td_set_blend_mode.argtypes = [ctypes.c_int]
    lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.td_select_action_v31.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action_v31.restype = ctypes.c_int

    lib.td_init_tables()
    for slot, mp in enumerate(model_paths):
        rc = lib.td_load_weights_slot(mp.encode("utf-8"), ctypes.c_int(slot))
        if rc != 0:
            raise RuntimeError(f"Failed to load V3 model {mp} into slot {slot}: rc={rc}")
    lib.td_set_ensemble_count(ctypes.c_int(len(model_paths)))
    lib.td_set_blend_mode(ctypes.c_int(blend_mode))
    lib.td_set_prune_margins(ctypes.c_double(prune_m4), ctypes.c_double(prune_m5))
    return lib


def eval_worker(
    model_paths: list[str],
    gamma: float,
    search_mode: int,
    blend_mode: int,
    prune_m4: float,
    prune_m5: float,
    r1: float, r2: float, r3: float,
    rmax_emp: int,
    seeds: list[int],
    out_file: Path,
) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from engine.fast_sim import FastState
    from engine.models import Action

    lib = load_v31_lib(model_paths, blend_mode, prune_m4, prune_m5)
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        blasts = 0
        while not eng.game_over and eng.turn < 5000:
            p = eng.current_piece
            st = FastState.from_engine(eng)
            g_arr = (ctypes.c_int8 * 25)(*st.grid)
            t_arr = (ctypes.c_int32 * 25)(*st.tags)
            oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
            res_k = lib.td_select_action_v31(
                g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
                ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
                ctypes.c_int(eng.rerolls_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
                ctypes.c_double(r1), ctypes.c_double(r2), ctypes.c_double(r3), ctypes.c_int(rmax_emp),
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
    blend_mode: int,
    prune_m4: float,
    prune_m5: float,
    r_thresh: tuple[float, float, float],
    rmax_emp: int,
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
            log(f"  [CACHED {label:32s}] mean={st['mean']:6.1f} | P10/P50={st['p10']:4d}/{st['p50']:4d} | <600={st['lt600']:2d} | {st['wall_sec']:5.1f}s")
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
            "--blend-mode", str(blend_mode),
            "--prune-m4", str(prune_m4), "--prune-m5", str(prune_m5),
            "--r1", str(r_thresh[0]), "--r2", str(r_thresh[1]), "--r3", str(r_thresh[2]),
            "--rmax-emp", str(rmax_emp),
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
        f"  [{label:34s}] {dt:5.1f}s | mean={st['mean']:6.1f} (±{st['ci95']:4.1f}) "
        f"| P10/P50={st['p10']:4d}/{st['p50']:4d} | max={st['max']:5d} "
        f"| <600={st['lt600']:2d} | >=5k={st['ge5k']:2d} | blasts={st['blasts']:4.2f}"
    )
    return rows, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-worker", action="store_true")
    ap.add_argument("--models-json", type=str)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--search-mode", type=int, default=3)
    ap.add_argument("--blend-mode", type=int, default=0)
    ap.add_argument("--prune-m4", type=float, default=45.0)
    ap.add_argument("--prune-m5", type=float, default=35.0)
    ap.add_argument("--r1", type=float, default=140.0)
    ap.add_argument("--r2", type=float, default=90.0)
    ap.add_argument("--r3", type=float, default=60.0)
    ap.add_argument("--rmax-emp", type=int, default=9)
    ap.add_argument("--seeds-json", type=str)
    ap.add_argument("--out", type=str)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.eval_worker:
        eval_worker(
            json.loads(args.models_json), args.gamma, args.search_mode,
            args.blend_mode, args.prune_m4, args.prune_m5,
            args.r1, args.r2, args.r3, args.rmax_emp,
            json.loads(args.seeds_json), Path(args.out),
        )
        return

    v3_final = json.loads(V3_FINAL_JSON.read_text())
    models = v3_final["dev_champ"]["models"]
    gamma = v3_final["dev_champ"]["gamma"]

    if args.smoke:
        log("=== V3.1 SMOKE TEST (8 seeds, Mode 3) ===")
        run_parallel_eval("smoke_m3", models, gamma, 3, 0, 45.0, 35.0, (140.0, 90.0, 60.0), 9, list(range(22001, 22009)), args.workers)
        return

    t_all = time.perf_counter()
    dev_seeds = list(range(22001, 22101))
    blind_seeds = list(range(1001, 1101))
    grad_seeds = list(range(2001, 2101))

    log("======================================================================")
    log("STARTING V3.1 ZERO-RETRAINING SPEED + SURVIVAL OPTIMIZATION (8 CORES)")
    log("======================================================================")

    # STEP 1: Fast Mode 2 Dev Screen (2.5 min each -> ~12 min total)
    log("\n--- STEP 1: Fast Dev Screen (Seeds 22001..22100, Mode 2, ~2.5 min each) ---")
    dev_configs = [
        # (name, blend_mode, (r1, r2, r3), rmax_emp)
        ("C0_v3_orig_buggy_50_80_120",  0, (50.0,   80.0, 120.0), 9),
        ("C1_mono_140_90_60_e9",        0, (140.0,  90.0,  60.0), 9),
        ("C2_last_death_9999_85_55_e9", 0, (9999.0, 85.0,  55.0), 9),
        ("C3_last_death_9999_75_45_e7", 0, (9999.0, 75.0,  45.0), 7),
        ("C4_mono_180_100_60_e8",       0, (180.0, 100.0,  60.0), 8),
    ]
    s1_res = []
    for name, bm, rth, rme in dev_configs:
        _, st = run_parallel_eval(f"dev_m2_{name}", models, gamma, 2, bm, 45.0, 35.0, rth, rme, dev_seeds, args.workers)
        s1_res.append({"name": name, "blend": bm, "rth": rth, "rme": rme, "st": st})

    s1_res.sort(key=lambda x: x["st"]["mean"], reverse=True)
    best_s1 = s1_res[0]
    log(f"\n>>> STEP 1 BEST REROLL ON DEV M2: {best_s1['name']} (mean={best_s1['st']['mean']}, <600={best_s1['st']['lt600']})")

    # Test Smooth Phase Blending (blend_mode=1) on best_s1
    log("\n--- STEP 1B: Smooth Phase Blending A/B (blend=1 vs blend=0) on Dev Mode 2 ---")
    _, st_blend = run_parallel_eval(
        f"dev_m2_{best_s1['name']}_blend1", models, gamma, 2, 1, 45.0, 35.0,
        best_s1["rth"], best_s1["rme"], dev_seeds, args.workers,
    )
    use_blend = 1 if st_blend["mean"] > best_s1["st"]["mean"] else 0
    log(f">>> BLEND VERDICT: blend=0 ({best_s1['st']['mean']}) vs blend=1 ({st_blend['mean']}) -> PICK blend={use_blend}")

    # STEP 2: Confirm Top-2 Reroll Configs on V3.1 Mode 3 (restored empty<=12 4-ply!)
    log("\n--- STEP 2: Dev Confirmation on V3.1 Mode 3 (4-ply <=12, 5-ply <=5) ---")
    top2 = s1_res[:2]
    s2_res = []
    for item in top2:
        _, st3 = run_parallel_eval(
            f"dev_m3_{item['name']}_b{use_blend}", models, gamma, 3, use_blend, 45.0, 35.0,
            item["rth"], item["rme"], dev_seeds, args.workers,
        )
        s2_res.append({"name": item["name"], "blend": use_blend, "rth": item["rth"], "rme": item["rme"], "st": st3})
    s2_res.sort(key=lambda x: x["st"]["mean"], reverse=True)
    champ = s2_res[0]
    log(f"\n>>> DEV CHAMPION CONFIG: {champ['name']} (blend={champ['blend']}, rth={champ['rth']}, rme={champ['rme']}) -> Dev M3 mean={champ['st']['mean']}")

    # STEP 3: Untouched Blind 100-Game Showdown (Seeds 1001..1100)
    log("\n--- STEP 3: UNTOUCHED BLIND SHOWDOWN (Seeds 1001..1100, 3 rerolls) ---")
    v3_b4 = [json.loads(l) for l in V3_BLIND_M4_JSONL.read_text().splitlines() if l.strip()]
    v2_b3 = [json.loads(l) for l in V2_BLIND_JSONL.read_text().splitlines() if l.strip()]

    rb_m3, sb_m3 = run_parallel_eval(
        "blind_v31_m3", models, gamma, 3, champ["blend"], 45.0, 35.0,
        champ["rth"], champ["rme"], blind_seeds, args.workers,
    )
    rb_m4, sb_m4 = run_parallel_eval(
        "blind_v31_m4", models, gamma, 4, champ["blend"], 45.0, 35.0,
        champ["rth"], champ["rme"], blind_seeds, args.workers,
    )
    pb3_v3 = paired_stats(rb_m3, v3_b4)
    pb4_v3 = paired_stats(rb_m4, v3_b4)
    pb4_v2 = paired_stats(rb_m4, v2_b3)
    log(f">>> BLIND V3.1 M3 vs V3 M4(4444.2): {pb3_v3['w']}W/{pb3_v3['l']}L ({pb3_v3['diff']:+.1f})")
    log(f">>> BLIND V3.1 M4 vs V3 M4(4444.2): {pb4_v3['w']}W/{pb4_v3['l']}L ({pb4_v3['diff']:+.1f}) | vs V2: {pb4_v2['w']}W/{pb4_v2['l']}L ({pb4_v2['diff']:+.1f})")

    # STEP 4: Untouched Graduation Exam (Seeds 2001..2100)
    log("\n--- STEP 4: UNTOUCHED GRADUATION EXAM (Seeds 2001..2100, Mode 4) ---")
    v3_g4 = [json.loads(l) for l in V3_GRAD_M4_JSONL.read_text().splitlines() if l.strip()]
    v2_g3 = [json.loads(l) for l in V2_GRAD_JSONL.read_text().splitlines() if l.strip()]

    rg_m4, sg_m4 = run_parallel_eval(
        "grad_v31_m4", models, gamma, 4, champ["blend"], 45.0, 35.0,
        champ["rth"], champ["rme"], grad_seeds, args.workers,
    )
    pg4_v3 = paired_stats(rg_m4, v3_g4)
    pg4_v2 = paired_stats(rg_m4, v2_g3)
    log(f">>> GRAD V3.1 M4 vs V3 M4(4725.8): {pg4_v3['w']}W/{pg4_v3['l']}L ({pg4_v3['diff']:+.1f}) | vs V2: {pg4_v2['w']}W/{pg4_v2['l']}L ({pg4_v2['diff']:+.1f})")

    total_min = (time.perf_counter() - t_all) / 60.0
    out_data = {
        "total_minutes": round(total_min, 1),
        "dev_m2_screen": s1_res,
        "dev_m2_blend1": st_blend,
        "use_blend": use_blend,
        "dev_m3_confirm": s2_res,
        "champ_cfg": champ,
        "blind_v31_m3": {"stats": sb_m3, "vs_v3_m4": pb3_v3},
        "blind_v31_m4": {"stats": sb_m4, "vs_v3_m4": pb4_v3, "vs_v2_m3": pb4_v2},
        "grad_v31_m4": {"stats": sg_m4, "vs_v3_m4": pg4_v3, "vs_v2_m3": pg4_v2},
    }
    (EXP_DIR / "v31_final.json").write_text(json.dumps(out_data, indent=2))

    # Write concise report
    lines = [
        "# V3.1 零重训提速与防早死优化报告\n",
        f"- 完成时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 总耗时：{total_min:.1f} 分钟（相比 V3 的 599.4 分钟大幅压缩）\n",
        "## 1. Dev 快速筛查（`22001..22100`，Mode 2）\n",
        "| 方案 | 重抽阈值 `(r1, r2, r3)` / `max_emp` | 均分 | P10 / P50 | `<600` | `≥5k` | 耗时 |",
        "| --- | --- | ---: | :---: | ---: | ---: | ---: |",
    ]
    for it in s1_res:
        st = it["st"]
        lines.append(f"| `{it['name']}` | `{it['rth']}` / `≤{it['rme']}` | **{st['mean']}** | {st['p10']} / {st['p50']} | {st['lt600']} | {st['ge5k']} | {st['wall_sec']}s |")
    lines.append(f"| `{best_s1['name']}_blend1` | 平滑过渡 `blend=1` | **{st_blend['mean']}** | {st_blend['p10']} / {st_blend['p50']} | {st_blend['lt600']} | {st_blend['ge5k']} | {st_blend['wall_sec']}s |\n")

    lines.append("## 2. 未见双盲终极对比（盲测 `1001..1100` + 毕业考 `2001..2100`）\n")
    lines.append("| 选手 | 考卷 | 均分 (±CI) | P10 / P50 | `<600` | `≥5k / ≥10k` | 耗时 | 配对 vs V3 Mode 4 |")
    lines.append("| --- | --- | ---: | :---: | ---: | :---: | ---: | --- |")
    lines.append(f"| V3 Mode 4 (旧) | 盲测 `1001..1100` | 4444.2 (±735.7) | 573 / 3607 | 12 | 39 / 9 | 5035.2s | 基准 |")
    lines.append(f"| **V3.1 Mode 3 (补全≤12)** | 盲测 `1001..1100` | **{sb_m3['mean']}** (±{sb_m3['ci95']}) | {sb_m3['p10']} / {sb_m3['p50']} | {sb_m3['lt600']} | {sb_m3['ge5k']} / {sb_m3['ge10k']} | **{sb_m3['wall_sec']}s** | {pb3_v3['w']}W/{pb3_v3['l']}L ({pb3_v3['diff']:+.1f}) |")
    lines.append(f"| **V3.1 Mode 4 (极速顶配)** | 盲测 `1001..1100` | **{sb_m4['mean']}** (±{sb_m4['ci95']}) | {sb_m4['p10']} / {sb_m4['p50']} | {sb_m4['lt600']} | {sb_m4['ge5k']} / {sb_m4['ge10k']} | **{sb_m4['wall_sec']}s** | {pb4_v3['w']}W/{pb4_v3['l']}L ({pb4_v3['diff']:+.1f}) |")
    lines.append(f"| V3 Mode 4 (旧) | 毕业 `2001..2100` | 4725.8 (±668.7) | 1072 / 4016 | 2 | 37 / 8 | 5485.5s | 基准 |")
    lines.append(f"| **V3.1 Mode 4 (极速顶配)** | 毕业 `2001..2100` | **{sg_m4['mean']}** (±{sg_m4['ci95']}) | {sg_m4['p10']} / {sg_m4['p50']} | {sg_m4['lt600']} | {sg_m4['ge5k']} / {sg_m4['ge10k']} | **{sg_m4['wall_sec']}s** | {pg4_v3['w']}W/{pg4_v3['l']}L ({pg4_v3['diff']:+.1f}) |")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"Wrote V3.1 report to {REPORT_PATH}")
    log(f"=== V3.1 CAMPAIGN COMPLETE IN {total_min:.1f} MINUTES ===")


if __name__ == "__main__":
    main()
