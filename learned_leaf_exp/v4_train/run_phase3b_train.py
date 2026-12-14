"""Phase 3B (E-017): Full-Budget Heterogeneous 6-Model V4.1 Training & Val Screening Pipeline.

Implements all pre-flight refinements audited before launch:
  1. 6 heterogeneous models trained in parallel (3 Score + 3 Survival, spanning gamma & lambda):
       - V41_Score_g990_l70 (reward=0, gamma=0.990, lambda=0.70)
       - V41_Score_g995_l70 (reward=0, gamma=0.995, lambda=0.70)
       - V41_Score_g992_l75 (reward=0, gamma=0.992, lambda=0.75)
       - V41_Surv_g992_l60  (reward=1, gamma=0.992, lambda=0.60)
       - V41_Surv_g995_l50  (reward=1, gamma=0.995, lambda=0.50)
       - V41_Surv_g995_l70  (reward=1, gamma=0.995, lambda=0.70)
  2. Explicit 3-stage LR handoff + tail SWA (with --eval-mode 0 so zero time is wasted on noisy
     single-threaded internal Mode 2 evals; SWA checkpoints are used directly):
       - Stage 1a: 1,500,000 1-ply games (lethal-only fast reroll), lr 0.10 -> 0.010, tail SWA (last 20%)
       - Stage 1b:   500,000 1-ply games (full C0 reroll, warm-start from s1a_swa), lr 0.025 -> 0.003, tail SWA (last 30%)
       - Stage 2 :    40,000 2-ply games (full C0 reroll, warm-start from s1b_swa), lr 0.010 -> 0.001, tail SWA (last 40%)
  3. Automatic resume: skips any stage whose *_swa.bin already exists.
  4. Official V4 `val` (31201..31400, 200 games, gamma=0.992, C0=(50,80,120), rmax_emp=9) screening:
       - Compares raw vs cross-gamma (1-gamma)/(1-0.992) normalized slot scales
       - Tests Score_ens3, Surv_ens3, and Hybrid_ens4 (2xScore + 2xSurv auto-scaled x8.33)
       - Runs Mode 4 confirmation on the Mode 3 winner vs locked V3.1 val Mode 4 (4892.7)
       - Never touches `report_sealed` (41001..41300).

Usage:
  # Preview full plan & exact commands without running:
  python3 learned_leaf_exp/v4_train/run_phase3b_train.py --dry-run

  # Launch with new 12 features (feat_v5=1) or fallback to old 9 features (--feat-v5 0):
  python3 -u learned_leaf_exp/v4_train/run_phase3b_train.py --feat-v5 1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
TRAIN_BIN = V4_TRAIN_DIR / "td_train_v4_1"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_1.dylib"

MODELS_DIR = V4_TRAIN_DIR / "models" / "phase3b"
LOGS_DIR = V4_TRAIN_DIR / "logs" / "phase3b"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "phase3b"

V31_VAL_M3 = V4_EVAL_DIR / "evals" / "e009" / "e009_val_m3_g0992.jsonl"
V31_VAL_M4 = V4_EVAL_DIR / "evals" / "v31_val_m4_g0992.jsonl"

SCORE_PER_TURN_SCALE = 8.33
DEPLOY_GAMMA = 0.992

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl, summarize_single  # noqa: E402


MODEL_SPECS: list[dict[str, Any]] = [
    {"name": "V41_Score_g990_l70", "reward_mode": 0, "gamma": 0.990, "lambda": 0.70, "err_clip": 400.0, "seed": 4101},
    {"name": "V41_Score_g995_l70", "reward_mode": 0, "gamma": 0.995, "lambda": 0.70, "err_clip": 400.0, "seed": 4102},
    {"name": "V41_Score_g992_l75", "reward_mode": 0, "gamma": 0.992, "lambda": 0.75, "err_clip": 400.0, "seed": 4103},
    {"name": "V41_Surv_g992_l60",  "reward_mode": 1, "gamma": 0.992, "lambda": 0.60, "err_clip":  50.0, "seed": 4104},
    {"name": "V41_Surv_g995_l50",  "reward_mode": 1, "gamma": 0.995, "lambda": 0.50, "err_clip":  50.0, "seed": 4105},
    {"name": "V41_Surv_g995_l70",  "reward_mode": 1, "gamma": 0.995, "lambda": 0.70, "err_clip":  50.0, "seed": 4106},
]


def gamma_norm_factor(train_gamma: float, deploy_gamma: float = DEPLOY_GAMMA) -> float:
    """Scale factor normalizing TD value magnitude from train_gamma to deploy_gamma."""
    return round((1.0 - train_gamma) / (1.0 - deploy_gamma), 6)


def build_stage_cmd(spec: dict[str, Any], stage: str, feat_v5: int) -> tuple[list[str], Path, Path]:
    name = spec["name"]
    rm = spec["reward_mode"]
    g = spec["gamma"]
    lam = spec["lambda"]
    clip = spec["err_clip"]
    base_seed = spec["seed"]

    s1a_swa = MODELS_DIR / f"{name}_s1a_swa.bin"
    s1b_swa = MODELS_DIR / f"{name}_s1b_swa.bin"
    s2_swa = MODELS_DIR / f"{name}_s2_swa.bin"

    if stage == "s1a":
        out_swa = s1a_swa
        log_path = LOGS_DIR / f"{name}_s1a.log"
        cmd = [
            str(TRAIN_BIN),
            "--games", "1500000",
            "--fast-rr-until", "1500000",
            "--lr", "0.10", "--lr-end", "0.010",
            "--gamma", f"{g:.3f}", "--eval-gamma", f"{DEPLOY_GAMMA:.3f}",
            "--lambda", f"{lam:.2f}",
            "--eps", "0.05", "--eps-end", "0.010",
            "--err-clip", f"{clip:.1f}",
            "--ply", "1",
            "--reward-mode", str(rm),
            "--r-mode", "1",
            "--feat-v5", str(feat_v5),
            "--swa-start", "0.80",
            "--swa-every", "2000",
            "--eval-every", "300000",
            "--eval-games", "100",
            "--eval-mode", "0",
            "--seed", str(base_seed * 100 + 1),
            "--out", str(MODELS_DIR / f"{name}_s1a_best.bin"),
            "--final-out", str(MODELS_DIR / f"{name}_s1a_final.bin"),
            "--swa-out", str(s1a_swa),
        ]
    elif stage == "s1b":
        out_swa = s1b_swa
        log_path = LOGS_DIR / f"{name}_s1b.log"
        cmd = [
            str(TRAIN_BIN),
            "--init", str(s1a_swa),
            "--games", "500000",
            "--fast-rr-until", "0",
            "--lr", "0.025", "--lr-end", "0.003",
            "--gamma", f"{g:.3f}", "--eval-gamma", f"{DEPLOY_GAMMA:.3f}",
            "--lambda", f"{lam:.2f}",
            "--eps", "0.020", "--eps-end", "0.003",
            "--err-clip", f"{clip:.1f}",
            "--ply", "1",
            "--reward-mode", str(rm),
            "--r-mode", "1",
            "--feat-v5", str(feat_v5),
            "--swa-start", "0.70",
            "--swa-every", "1000",
            "--eval-every", "100000",
            "--eval-games", "100",
            "--eval-mode", "0",
            "--seed", str(base_seed * 100 + 2),
            "--out", str(MODELS_DIR / f"{name}_s1b_best.bin"),
            "--final-out", str(MODELS_DIR / f"{name}_s1b_final.bin"),
            "--swa-out", str(s1b_swa),
        ]
    elif stage == "s2":
        out_swa = s2_swa
        log_path = LOGS_DIR / f"{name}_s2.log"
        cmd = [
            str(TRAIN_BIN),
            "--init", str(s1b_swa),
            "--games", "40000",
            "--fast-rr-until", "0",
            "--lr", "0.010", "--lr-end", "0.001",
            "--gamma", f"{g:.3f}", "--eval-gamma", f"{DEPLOY_GAMMA:.3f}",
            "--lambda", f"{lam:.2f}",
            "--eps", "0.010", "--eps-end", "0.002",
            "--err-clip", f"{clip:.1f}",
            "--ply", "2",
            "--reward-mode", str(rm),
            "--r-mode", "1",
            "--feat-v5", str(feat_v5),
            "--swa-start", "0.60",
            "--swa-every", "200",
            "--eval-every", "10000",
            "--eval-games", "100",
            "--eval-mode", "0",
            "--seed", str(base_seed * 100 + 3),
            "--out", str(MODELS_DIR / f"{name}_s2_best.bin"),
            "--final-out", str(MODELS_DIR / f"{name}_s2_final.bin"),
            "--swa-out", str(s2_swa),
        ]
    else:
        raise ValueError(f"Unknown stage: {stage}")

    return cmd, out_swa, log_path


def run_parallel_stage(stage: str, feat_v5: int, max_parallel: int, dry_run: bool) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] === STAGE {stage.upper()} (feat_v5={feat_v5}, max_parallel={max_parallel}) ===", flush=True)
    queue: list[tuple[str, list[str], Path, Path]] = []
    for spec in MODEL_SPECS:
        cmd, out_swa, log_path = build_stage_cmd(spec, stage, feat_v5)
        if out_swa.exists() and not dry_run:
            print(f"  [SKIP CACHED] {spec['name']} ({out_swa.name})", flush=True)
            continue
        queue.append((spec["name"], cmd, out_swa, log_path))

    if dry_run:
        for name, cmd, out_swa, log_path in queue:
            print(f"  [DRY-RUN] {name} -> {out_swa.name} (log: {log_path.name})")
            print(f"    {' '.join(cmd)}")
        return

    active: list[tuple[str, subprocess.Popen, Any, Path, float]] = []
    while queue or active:
        while queue and len(active) < max_parallel:
            name, cmd, out_swa, log_path = queue.pop(0)
            fh = log_path.open("w", encoding="utf-8")
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            active.append((name, p, fh, log_path, time.perf_counter()))
            print(f"  [{time.strftime('%H:%M:%S')}] launched {name} {stage} (pid={p.pid}) -> {log_path.name}", flush=True)

        time.sleep(2.0)
        still_active = []
        for name, p, fh, log_path, st_t0 in active:
            rc = p.poll()
            if rc is None:
                still_active.append((name, p, fh, log_path, st_t0))
                continue
            fh.close()
            mins = (time.perf_counter() - st_t0) / 60.0
            if rc != 0:
                raise RuntimeError(f"Stage {stage} failed for {name} (rc={rc}). Check {log_path}")
            lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            tail = lines[-1] if lines else ""
            print(f"  [{time.strftime('%H:%M:%S')}] DONE {name} {stage} in {mins:.1f}m | {tail}", flush=True)
        active = still_active


def run_val_eval(
    label: str,
    model_paths: list[Path],
    search_mode: int,
    workers: int,
    slot_scales: list[float] | None = None,
    trace: bool = False,
    dry_run: bool = False,
) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label,
        "--split", "val",
        "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(p) for p in model_paths]),
        "--search-mode", str(search_mode),
        "--gamma", f"{DEPLOY_GAMMA:.3f}",
        "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    if slot_scales is not None:
        cmd.extend(["--slot-scales-json", json.dumps(slot_scales)])
    if trace:
        cmd.append("--trace")

    if dry_run:
        print(f"  [DRY-RUN EVAL] {label} (mode={search_mode}, scales={slot_scales})")
        print(f"    {' '.join(cmd)}")
        return out_jsonl

    if out_jsonl.exists():
        print(f"  [SKIP CACHED EVAL] {out_jsonl.name}", flush=True)
        return out_jsonl

    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def run_eval_matrix(workers: int, skip_m4: bool, dry_run: bool) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] === PHASE 3B VAL SCREENING (200 games Mode 3, gamma=0.992, fixed C0) ===", flush=True)
    by_name = {s["name"]: MODELS_DIR / f"{s['name']}_s2_swa.bin" for s in MODEL_SPECS}
    g_by_name = {s["name"]: s["gamma"] for s in MODEL_SPECS}

    score_names = ["V41_Score_g990_l70", "V41_Score_g995_l70", "V41_Score_g992_l75"]
    surv_names = ["V41_Surv_g992_l60", "V41_Surv_g995_l50", "V41_Surv_g995_l70"]
    hybrid_names = ["V41_Score_g990_l70", "V41_Score_g992_l75", "V41_Surv_g992_l60", "V41_Surv_g995_l70"]

    score_gnorm = [gamma_norm_factor(g_by_name[n]) for n in score_names]
    hybrid_gnorm = [
        gamma_norm_factor(g_by_name[hybrid_names[0]]),
        gamma_norm_factor(g_by_name[hybrid_names[1]]),
        round(SCORE_PER_TURN_SCALE * gamma_norm_factor(g_by_name[hybrid_names[2]]), 6),
        round(SCORE_PER_TURN_SCALE * gamma_norm_factor(g_by_name[hybrid_names[3]]), 6),
    ]

    candidates: list[dict[str, Any]] = [
        {
            "label": "V41_Score_ens3_raw_val_m3",
            "models": [by_name[n] for n in score_names],
            "scales": None,
        },
        {
            "label": "V41_Score_ens3_gnorm_val_m3",
            "models": [by_name[n] for n in score_names],
            "scales": score_gnorm,
        },
        {
            "label": "V41_Surv_ens3_raw_val_m3",
            "models": [by_name[n] for n in surv_names],
            "scales": None,
        },
        {
            "label": "V41_Hybrid_ens4_auto_val_m3",
            "models": [by_name[n] for n in hybrid_names],
            "scales": None,  # libtd_v4_1 auto-applies x8.33 to reward_mode=1 slots
        },
        {
            "label": "V41_Hybrid_ens4_gnorm_val_m3",
            "models": [by_name[n] for n in hybrid_names],
            "scales": hybrid_gnorm,
        },
    ]

    if dry_run:
        for c in candidates:
            run_val_eval(c["label"], c["models"], search_mode=3, workers=workers, slot_scales=c["scales"], dry_run=True)
        if not skip_m4:
            print("  [DRY-RUN EVAL] <Top Mode 3 winner> -> Mode 4 confirmation on val (200 games) vs V3.1 M4 (4892.7)")
        return

    r_v31_m3 = load_jsonl(V31_VAL_M3)
    m3_results: dict[str, Any] = {}
    best_cand: dict[str, Any] | None = None
    best_mean = -1.0

    for c in candidates:
        f_out = run_val_eval(c["label"], c["models"], search_mode=3, workers=workers, slot_scales=c["scales"])
        rows = load_jsonl(f_out)
        summ = summarize_single(rows)
        cmp_v31 = compare_paired(rows, r_v31_m3)
        print("\n" + format_report(c["label"], "V31_val_m3", cmp_v31), flush=True)
        m3_results[c["label"]] = {"summary": summ, "vs_v31_m3": cmp_v31, "scales": c["scales"]}
        if summ["mean"] > best_mean:
            best_mean = summ["mean"]
            best_cand = c

    m4_result: dict[str, Any] | None = None
    if not skip_m4 and best_cand is not None:
        m4_label = best_cand["label"].replace("_val_m3", "_val_m4")
        print(f"\n[{time.strftime('%H:%M:%S')}] === MODE 4 CONFIRMATION FOR WINNER: {m4_label} ===", flush=True)
        f_m4 = run_val_eval(m4_label, best_cand["models"], search_mode=4, workers=workers, slot_scales=best_cand["scales"], trace=True)
        rows_m4 = load_jsonl(f_m4)
        r_v31_m4 = load_jsonl(V31_VAL_M4)
        cmp_m4 = compare_paired(rows_m4, r_v31_m4)
        print("\n" + format_report(m4_label, "V31_val_m4", cmp_m4), flush=True)
        m4_result = {
            "label": m4_label,
            "summary": summarize_single(rows_m4),
            "vs_v31_m4": cmp_m4,
            "scales": best_cand["scales"],
        }

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode3_candidates": m3_results,
        "mode3_winner": best_cand["label"] if best_cand else None,
        "mode4_confirmation": m4_result,
    }
    out_sum = V4_TRAIN_DIR / "phase3b_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPHASE 3B SUMMARY SAVED: {out_sum}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3B (E-017) Full-Budget Heterogeneous V4.1 Trainer & Val Screening")
    ap.add_argument("--feat-v5", type=int, choices=[0, 1], default=1, help="1=new 12 globals (+G9/G10/G11), 0=old 9 globals")
    ap.add_argument("--stage", type=str, choices=["all", "train", "s1a", "s1b", "s2", "eval"], default="all")
    ap.add_argument("--max-parallel", type=int, default=6, help="Max concurrent training processes (6 fits 10-core Apple Silicon)")
    ap.add_argument("--eval-workers", type=int, default=8, help="Parallel worker processes for v4_eval.py")
    ap.add_argument("--skip-m4", action="store_true", help="Skip Mode 4 confirmation after Mode 3 screening")
    ap.add_argument("--dry-run", action="store_true", help="Print commands and exit without running")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not args.dry_run:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        EVALS_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "train", "s1a"):
        run_parallel_stage("s1a", args.feat_v5, args.max_parallel, args.dry_run)
    if args.stage in ("all", "train", "s1b"):
        run_parallel_stage("s1b", args.feat_v5, args.max_parallel, args.dry_run)
    if args.stage in ("all", "train", "s2"):
        run_parallel_stage("s2", args.feat_v5, args.max_parallel, args.dry_run)
    if args.stage in ("all", "eval"):
        run_eval_matrix(args.eval_workers, args.skip_m4, args.dry_run)

    if not args.dry_run:
        print(f"\n[{time.strftime('%H:%M:%S')}] PHASE 3B ({args.stage}) FINISHED in {(time.perf_counter() - t0)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
