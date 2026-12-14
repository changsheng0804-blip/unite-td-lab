"""Phase 2B Multi-Seed Ensemble Training & Official Val Showdown (Mode 3 & Mode 4).

Trains 3 additional random seeds each for the two Phase 2A winning recipes in parallel (6 cores):
  - V4-Score (A1_rrC0 recipe): r_mode=1 (C0), gamma=0.990, lambda=0.70, reward_mode=0 (score), clip=400
      Seed 1: models/phase2a/P2_A1_rrC0_s2_best.bin (already trained)
      Seeds 2-4: P2B_Score_s2 / s3 / s4 (S1 400k 1-ply -> S2 60k 2-ply, Mode 2 checkpointing)
  - V4-Surv  (C1_surv recipe): r_mode=2 (R table), gamma=0.995, lambda=0.50, reward_mode=1 (+1/turn), clip=50
      Seed 1: models/phase2a/P2_C1_surv_s2_best.bin (already trained)
      Seeds 2-4: P2B_Surv_s2 / s3 / s4 (S1 400k 1-ply -> S2 60k 2-ply, Mode 2 checkpointing)

After training completes:
  1. Evaluates 3 four-model ensembles on V4 `val` (31201..31400, 200 games, Mode 3, gamma=0.992, 8 workers):
       - V4_Score_ens4_val_m3    (C0 50/80/120)
       - V4_Surv_R_ens4_val_m3   (learned R table)
       - V4_Surv_C0_ens4_val_m3  (fixed C0 50/80/120)
     and computes paired comparisons against V3.1 Champion Mode 3 (e009_val_m3_g0992.jsonl, 4750.1).
  2. Automatically runs the top Mode 3 ensemble on V4 `val` Mode 4 (200 games, gamma=0.992, 8 workers)
     against V3.1 Champion Mode 4 (v31_val_m4_g0992.jsonl, 4892.7).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
TRAIN_BIN = V4_TRAIN_DIR / "td_train_v4"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4.dylib"

P2A_MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2a"
MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2b"
LOGS_DIR = V4_TRAIN_DIR / "logs" / "phase2b"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "phase2b"

V31_VAL_M3 = V4_EVAL_DIR / "evals" / "e009" / "e009_val_m3_g0992.jsonl"
V31_VAL_M4 = V4_EVAL_DIR / "evals" / "v31_val_m4_g0992.jsonl"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402

ARMS: list[dict[str, Any]] = [
    {"name": "P2B_Score_s2", "r_mode": 1, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0, "s1_seed": 202624, "s2_seed": 202634},
    {"name": "P2B_Score_s3", "r_mode": 1, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0, "s1_seed": 202644, "s2_seed": 202654},
    {"name": "P2B_Score_s4", "r_mode": 1, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0, "s1_seed": 202664, "s2_seed": 202674},
    {"name": "P2B_Surv_s2",  "r_mode": 2, "gamma": 0.995, "lambda": 0.50, "reward_mode": 1, "clip": 50.0,  "s1_seed": 202624, "s2_seed": 202634},
    {"name": "P2B_Surv_s3",  "r_mode": 2, "gamma": 0.995, "lambda": 0.50, "reward_mode": 1, "clip": 50.0,  "s1_seed": 202644, "s2_seed": 202654},
    {"name": "P2B_Surv_s4",  "r_mode": 2, "gamma": 0.995, "lambda": 0.50, "reward_mode": 1, "clip": 50.0,  "s1_seed": 202664, "s2_seed": 202674},
]


def run_parallel_stage(stage_tag: str, cmds: list[tuple[str, list[str], Path]]) -> dict[str, int]:
    print(f"\n[{time.strftime('%H:%M:%S')}] === START {stage_tag} ({len(cmds)} arms in parallel) ===", flush=True)
    t0 = time.perf_counter()
    procs: list[tuple[str, subprocess.Popen, Any]] = []
    for name, cmd, log_path in cmds:
        fh = log_path.open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((name, p, fh))
        print(f"  launched {name} (pid={p.pid}) -> {log_path.name}", flush=True)

    rcs: dict[str, int] = {}
    for name, p, fh in procs:
        rc = p.wait()
        fh.close()
        rcs[name] = rc
        last_line = ""
        log_path = LOGS_DIR / f"{name}_{stage_tag}.log"
        if log_path.exists():
            lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                last_line = lines[-1]
        print(f"  [{time.strftime('%H:%M:%S')}] finished {name} rc={rc} | {last_line[:110]}", flush=True)

    dt = (time.perf_counter() - t0) / 60.0
    print(f"[{time.strftime('%H:%M:%S')}] === DONE {stage_tag} in {dt:.1f} min ===", flush=True)
    return rcs


def run_val_eval(label: str, model_paths: list[Path], search_mode: int, use_learned_r: bool, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    r_args = ["--r1", "0", "--r2", "0", "--r3", "0"] if use_learned_r else ["--r1", "50", "--r2", "80", "--r3", "120"]
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "val", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(p) for p in model_paths]),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        *r_args,
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def main() -> None:
    t_all = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 1: 400k 1-ply self-play (6 arms in parallel)
    s1_cmds: list[tuple[str, list[str], Path]] = []
    for arm in ARMS:
        name = arm["name"]
        best_out = MODELS_DIR / f"{name}_s1_best.bin"
        final_out = MODELS_DIR / f"{name}_s1_final.bin"
        if best_out.exists() and final_out.exists():
            print(f"[SKIP CACHED S1] {name}", flush=True)
            continue
        cmd = [
            str(TRAIN_BIN),
            "--games", "400000",
            "--lr", "0.10", "--lr-end", "0.005",
            "--gamma", str(arm["gamma"]),
            "--eval-gamma", "0.992",
            "--lambda", str(arm["lambda"]),
            "--eps", "0.05", "--eps-end", "0.005",
            "--err-clip", str(arm["clip"]),
            "--ply", "1",
            "--reward-mode", str(arm["reward_mode"]),
            "--r-mode", str(arm["r_mode"]),
            "--eval-every", "100000",
            "--eval-games", "100",
            "--eval-mode", "2",
            "--seed", str(arm["s1_seed"]),
            "--out", str(best_out),
            "--final-out", str(final_out),
        ]
        s1_cmds.append((name, cmd, LOGS_DIR / f"{name}_s1.log"))
    if s1_cmds:
        rcs1 = run_parallel_stage("s1", s1_cmds)
        if any(v != 0 for v in rcs1.values()):
            raise RuntimeError(f"Stage 1 had failures: {rcs1}")

    # Stage 2: 60k 2-ply fine-tune from S1 best (6 arms in parallel)
    s2_cmds: list[tuple[str, list[str], Path]] = []
    for arm in ARMS:
        name = arm["name"]
        init_bin = MODELS_DIR / f"{name}_s1_best.bin"
        best_out = MODELS_DIR / f"{name}_s2_best.bin"
        final_out = MODELS_DIR / f"{name}_s2_final.bin"
        if best_out.exists() and final_out.exists():
            print(f"[SKIP CACHED S2] {name}", flush=True)
            continue
        cmd = [
            str(TRAIN_BIN),
            "--init", str(init_bin),
            "--games", "60000",
            "--lr", "0.02", "--lr-end", "0.002",
            "--gamma", str(arm["gamma"]),
            "--eval-gamma", "0.992",
            "--lambda", str(arm["lambda"]),
            "--eps", "0.02", "--eps-end", "0.002",
            "--err-clip", str(arm["clip"]),
            "--ply", "2",
            "--reward-mode", str(arm["reward_mode"]),
            "--r-mode", str(arm["r_mode"]),
            "--eval-every", "20000",
            "--eval-games", "100",
            "--eval-mode", "2",
            "--seed", str(arm["s2_seed"]),
            "--out", str(best_out),
            "--final-out", str(final_out),
        ]
        s2_cmds.append((name, cmd, LOGS_DIR / f"{name}_s2.log"))
    if s2_cmds:
        rcs2 = run_parallel_stage("s2", s2_cmds)
        if any(v != 0 for v in rcs2.values()):
            raise RuntimeError(f"Stage 2 had failures: {rcs2}")

    # Assemble 4-model ensembles (Seed 1 from Phase 2A + Seeds 2-4 from Phase 2B)
    score_models = [
        P2A_MODELS_DIR / "P2_A1_rrC0_s2_best.bin",
        MODELS_DIR / "P2B_Score_s2_s2_best.bin",
        MODELS_DIR / "P2B_Score_s3_s2_best.bin",
        MODELS_DIR / "P2B_Score_s4_s2_best.bin",
    ]
    surv_models = [
        P2A_MODELS_DIR / "P2_C1_surv_s2_best.bin",
        MODELS_DIR / "P2B_Surv_s2_s2_best.bin",
        MODELS_DIR / "P2B_Surv_s3_s2_best.bin",
        MODELS_DIR / "P2B_Surv_s4_s2_best.bin",
    ]
    for mp in score_models + surv_models:
        if not mp.exists():
            raise FileNotFoundError(f"Missing ensemble member: {mp}")

    # Stage 3: Official Val Mode 3 Showdown (200 games, gamma=0.992, 8 workers)
    print(f"\n[{time.strftime('%H:%M:%S')}] === START VAL MODE 3 SHOWDOWN (31201..31400, 200 games) ===", flush=True)
    m3_specs: list[tuple[str, list[Path], bool]] = [
        ("V4_Score_ens4_val_m3", score_models, False),
        ("V4_Surv_R_ens4_val_m3", surv_models, True),
        ("V4_Surv_C0_ens4_val_m3", surv_models, False),
    ]
    m3_files: dict[str, Path] = {}
    for label, mpaths, use_r in m3_specs:
        m3_files[label] = run_val_eval(label, mpaths, search_mode=3, use_learned_r=use_r, workers=8)

    v31_m3_rows = load_jsonl(V31_VAL_M3)
    summary: dict[str, Any] = {
        "finished_at": "",
        "total_min": 0.0,
        "val_m3_vs_v31": {},
        "val_m3_head_to_head": {},
        "val_m4_winner": {},
    }

    best_m3_label = ""
    best_m3_mean = -1.0
    for label, _, _ in m3_specs:
        rows = load_jsonl(m3_files[label])
        res = compare_paired(rows, v31_m3_rows)
        summary["val_m3_vs_v31"][label] = res
        print("\n" + format_report(label, "V31_val_m3", res), flush=True)
        m_val = float(res["summary_a"]["mean"])
        if m_val > best_m3_mean:
            best_m3_mean = m_val
            best_m3_label = label

    # Head-to-head among the 3 V4 Mode 3 ensembles
    h2h_pairs = [
        ("V4_Score_ens4_val_m3", "V4_Surv_R_ens4_val_m3"),
        ("V4_Score_ens4_val_m3", "V4_Surv_C0_ens4_val_m3"),
        ("V4_Surv_R_ens4_val_m3", "V4_Surv_C0_ens4_val_m3"),
    ]
    for a, b in h2h_pairs:
        res = compare_paired(load_jsonl(m3_files[a]), load_jsonl(m3_files[b]))
        summary["val_m3_head_to_head"][f"{a}_vs_{b}"] = res
        print("\n" + format_report(a, b, res), flush=True)

    # Stage 4: Run the top Mode 3 winner on Official Val Mode 4 vs V3.1 Mode 4 (4892.7)
    spec_map = {lbl: (mp, ur) for lbl, mp, ur in m3_specs}
    win_models, win_use_r = spec_map[best_m3_label]
    m4_label = best_m3_label.replace("_val_m3", "_val_m4")
    print(f"\n[{time.strftime('%H:%M:%S')}] === START VAL MODE 4 SHOWDOWN: {m4_label} (winner from Mode 3: {best_m3_label}, mean={best_m3_mean:.1f}) ===", flush=True)
    m4_file = run_val_eval(m4_label, win_models, search_mode=4, use_learned_r=win_use_r, workers=8)
    v31_m4_rows = load_jsonl(V31_VAL_M4)
    res_m4 = compare_paired(load_jsonl(m4_file), v31_m4_rows)
    summary["val_m4_winner"] = {
        "selected_from_m3": best_m3_label,
        "label": m4_label,
        "vs_v31_m4": res_m4,
    }
    print("\n" + format_report(m4_label, "V31_val_m4", res_m4), flush=True)

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["total_min"] = round((time.perf_counter() - t_all) / 60.0, 1)
    out_sum = V4_TRAIN_DIR / "phase2b_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPHASE 2B COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
