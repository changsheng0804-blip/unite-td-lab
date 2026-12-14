"""V4.2 Feature Gate Ablation (E-022): feat_v5 (12 globals) vs feat_v6 (14 globals, E-021B signals).

Strictly controlled single-variable A/B (identical seed 202688, 400k 1-ply = 300k fast-rr + 100k full C0,
SWA last 20% every 1000 games, gamma=0.990, lambda=0.70, r_mode=1) across BOTH objectives:
  1. V42_Score_v5 : reward_mode=0, feat_mode=1 (86,740 weights)
  2. V42_Score_v6 : reward_mode=0, feat_mode=2 (86,836 weights: G10->open_same_pairs, +G12, +G13)
  3. V42_Surv_v5  : reward_mode=1, feat_mode=1 (86,740 weights)
  4. V42_Surv_v6  : reward_mode=1, feat_mode=2 (86,836 weights)

Evaluates all 4 SWA checkpoints on official V4 `tune` (31001..31200, 200 games Mode 2, gamma=0.992,
fixed C0=(50,80,120), rmax_emp=9, 8 workers) using libtd_v4_2.dylib.
NEVER touches `val` (31201..31400) or `report_sealed` (41001..41300).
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
TRAIN_BIN = V4_TRAIN_DIR / "td_train_v4_2"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_2.dylib"

MODELS_DIR = V4_TRAIN_DIR / "models" / "v42_feat_abl"
LOGS_DIR = V4_TRAIN_DIR / "logs" / "v42_feat_abl"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "v42_feat_abl"

V31_TUNE_M2 = V4_EVAL_DIR / "evals" / "e009" / "e009_tune_m2_g0992.jsonl"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def run_tune_eval(label: str, model_path: Path, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(model_path)]),
        "--search-mode", "2", "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    arms = [
        {"name": "V42_Score_v5", "reward_mode": 0, "feat_mode": 1, "err_clip": "400.0"},
        {"name": "V42_Score_v6", "reward_mode": 0, "feat_mode": 2, "err_clip": "400.0"},
        {"name": "V42_Surv_v5",  "reward_mode": 1, "feat_mode": 1, "err_clip": "50.0"},
        {"name": "V42_Surv_v6",  "reward_mode": 1, "feat_mode": 2, "err_clip": "50.0"},
    ]

    procs: list[tuple[str, subprocess.Popen, Any]] = []
    print(f"[{time.strftime('%H:%M:%S')}] === START V4.2 feat_v5 vs feat_v6 Ablation (4 arms parallel) ===", flush=True)
    for arm in arms:
        name = arm["name"]
        swa_out = MODELS_DIR / f"{name}_swa.bin"
        if swa_out.exists():
            print(f"[SKIP CACHED TRAIN] {name}", flush=True)
            continue
        cmd = [
            str(TRAIN_BIN),
            "--games", "400000",
            "--fast-rr-until", "300000",
            "--lr", "0.10", "--lr-end", "0.005",
            "--gamma", "0.990", "--eval-gamma", "0.992",
            "--lambda", "0.70",
            "--eps", "0.05", "--eps-end", "0.005",
            "--err-clip", arm["err_clip"],
            "--ply", "1",
            "--reward-mode", str(arm["reward_mode"]),
            "--r-mode", "1",
            "--feat-mode", str(arm["feat_mode"]),
            "--swa-start", "0.80",
            "--swa-every", "1000",
            "--eval-every", "100000",
            "--eval-games", "20",
            "--eval-mode", "1",
            "--seed", "202688",
            "--out", str(MODELS_DIR / f"{name}_best.bin"),
            "--final-out", str(MODELS_DIR / f"{name}_final.bin"),
            "--swa-out", str(swa_out),
        ]
        log_path = LOGS_DIR / f"{name}.log"
        fh = log_path.open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((name, p, fh))
        print(f"  launched {name} (pid={p.pid}, reward={arm['reward_mode']}, feat={arm['feat_mode']}) -> {log_path.name}", flush=True)

    train_logs: dict[str, list[str]] = {}
    for name, p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"Training failed for {name} (rc={rc})")
        lines = [ln for ln in (LOGS_DIR / f"{name}.log").read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_logs[name] = lines[-4:]
        print(f"  [{time.strftime('%H:%M:%S')}] DONE {name} | {lines[-3] if len(lines) >= 3 else lines[-1]}", flush=True)

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(f"\n[{time.strftime('%H:%M:%S')}] === TRAIN COMPLETE ({train_min} min) -> EVAL SWA ON TUNE (200g M2) ===", flush=True)

    eval_files: dict[str, Path] = {}
    for arm in arms:
        name = arm["name"]
        eval_files[name] = run_tune_eval(f"{name}_swa_tune_m2", MODELS_DIR / f"{name}_swa.bin", workers=8)

    rows = {name: load_jsonl(p) for name, p in eval_files.items()}
    r_v31 = load_jsonl(V31_TUNE_M2)

    cmp_score = compare_paired(rows["V42_Score_v6"], rows["V42_Score_v5"])
    cmp_surv = compare_paired(rows["V42_Surv_v6"], rows["V42_Surv_v5"])
    cmp_s6_v31 = compare_paired(rows["V42_Score_v6"], r_v31)
    cmp_s5_v31 = compare_paired(rows["V42_Score_v5"], r_v31)
    cmp_u6_v31 = compare_paired(rows["V42_Surv_v6"], r_v31)
    cmp_u5_v31 = compare_paired(rows["V42_Surv_v5"], r_v31)

    print("\n" + format_report("V42_Score_v6_swa", "V42_Score_v5_swa", cmp_score), flush=True)
    print("\n" + format_report("V42_Surv_v6_swa", "V42_Surv_v5_swa", cmp_surv), flush=True)
    print("\n" + format_report("V42_Score_v6_swa", "V31_tune_m2", cmp_s6_v31), flush=True)
    print("\n" + format_report("V42_Surv_v6_swa", "V31_tune_m2", cmp_u6_v31), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_min": train_min,
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "train_log_tails": train_logs,
        "score_v6_vs_v5": cmp_score,
        "surv_v6_vs_v5": cmp_surv,
        "score_v6_vs_v31": cmp_s6_v31,
        "score_v5_vs_v31": cmp_s5_v31,
        "surv_v6_vs_v31": cmp_u6_v31,
        "surv_v5_vs_v31": cmp_u5_v31,
    }
    out_sum = V4_TRAIN_DIR / "v42_feat_abl_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nV4.2 FEATURE ABLATION COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
