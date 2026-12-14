"""Phase 2A Controlled 6-Arm Parallel Retraining & Tune Screening Campaign.

Arms (identical seed & training budget: Stage 1 400k 1-ply -> Stage 2 60k 2-ply, Mode 2 checkpointing):
  1. P2_A0_base : Control (V3 recipe: r_mode=0, gamma=0.99,  lambda=0.70, reward=score)
  2. P2_A1_rrC0 : T2.1    (3 rerolls fixed C0: r_mode=1, gamma=0.99,  lambda=0.70, reward=score)
  3. P2_A2_rrR  : E-011   (3 rerolls learned R: r_mode=2, gamma=0.99,  lambda=0.70, reward=score)
  4. P2_B1_g998 : T2.2    (high gamma=0.998:   r_mode=1, gamma=0.998, lambda=0.50, reward=score)
  5. P2_B2_g100 : T2.2    (undiscounted 1.0:   r_mode=1, gamma=1.000, lambda=0.30, clip=250, reward=score)
  6. P2_C1_surv : E-013   (pure survival +1:   r_mode=2, gamma=0.995, lambda=0.50, reward=survival)

After all 6 arms finish training in parallel (6 cores), evaluates every arm on `tune` (31001..31200,
200 games Mode 2, deployment gamma=0.992, 8 workers) and produces paired comparisons vs P2_A0_base.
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

MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2a"
LOGS_DIR = V4_TRAIN_DIR / "logs" / "phase2a"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "phase2a"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402

ARMS: list[dict[str, Any]] = [
    {"name": "P2_A0_base", "r_mode": 0, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0},
    {"name": "P2_A1_rrC0", "r_mode": 1, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0},
    {"name": "P2_A2_rrR",  "r_mode": 2, "gamma": 0.990, "lambda": 0.70, "reward_mode": 0, "clip": 400.0},
    {"name": "P2_B1_g998", "r_mode": 1, "gamma": 0.998, "lambda": 0.50, "reward_mode": 0, "clip": 400.0},
    {"name": "P2_B2_g100", "r_mode": 1, "gamma": 1.000, "lambda": 0.30, "reward_mode": 0, "clip": 250.0},
    {"name": "P2_C1_surv", "r_mode": 2, "gamma": 0.995, "lambda": 0.50, "reward_mode": 1, "clip": 50.0},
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


def run_tune_eval(label: str, model_path: Path, use_learned_r: bool, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    r_args = ["--r1", "0", "--r2", "0", "--r3", "0"] if use_learned_r else ["--r1", "50", "--r2", "80", "--r3", "120"]
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(model_path)]),
        "--search-mode", "2", "--gamma", "0.992", "--rmax-emp", "9",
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

    # Stage 1: 400k 1-ply self-play (all 6 arms in parallel)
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
            "--seed", "202604",
            "--out", str(best_out),
            "--final-out", str(final_out),
        ]
        s1_cmds.append((name, cmd, LOGS_DIR / f"{name}_s1.log"))
    if s1_cmds:
        rcs1 = run_parallel_stage("s1", s1_cmds)
        if any(v != 0 for v in rcs1.values()):
            raise RuntimeError(f"Stage 1 had failures: {rcs1}")

    # Stage 2: 60k 2-ply fine-tune from S1 best (all 6 arms in parallel)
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
            "--seed", "202614",
            "--out", str(best_out),
            "--final-out", str(final_out),
        ]
        s2_cmds.append((name, cmd, LOGS_DIR / f"{name}_s2.log"))
    if s2_cmds:
        rcs2 = run_parallel_stage("s2", s2_cmds)
        if any(v != 0 for v in rcs2.values()):
            raise RuntimeError(f"Stage 2 had failures: {rcs2}")

    # Stage 3: Tune screening (200 games Mode 2, deployment gamma=0.992, 8 workers)
    print(f"\n[{time.strftime('%H:%M:%S')}] === START TUNE SCREENING (200 games Mode 2, gamma=0.992) ===", flush=True)
    eval_files: dict[str, Path] = {}
    for arm in ARMS:
        name = arm["name"]
        model_bin = MODELS_DIR / f"{name}_s2_best.bin"
        use_r = (arm["r_mode"] == 2)
        eval_files[name] = run_tune_eval(f"{name}_tune_m2", model_bin, use_learned_r=use_r, workers=8)
        # Also evaluate P2_A2_rrR with fixed C0 to decouple board weights vs R-table inference
        if name == "P2_A2_rrR":
            eval_files["P2_A2_rrR_withC0"] = run_tune_eval(
                "P2_A2_rrR_withC0_tune_m2", model_bin, use_learned_r=False, workers=8
            )

    base_rows = load_jsonl(eval_files["P2_A0_base"])
    summary: dict[str, Any] = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t_all) / 60.0, 1),
        "vs_base": {},
        "extra_pairs": {},
    }

    for k, path in eval_files.items():
        if k == "P2_A0_base":
            continue
        res = compare_paired(load_jsonl(path), base_rows)
        summary["vs_base"][f"{k}_vs_A0"] = res
        print("\n" + format_report(k, "P2_A0_base", res), flush=True)

    # Key direct pairs: E-011 (A2 vs A1), E-013 (C1 vs A2), T2.2 (B1/B2 vs A1)
    direct_pairs = [
        ("P2_A2_rrR", "P2_A1_rrC0"),
        ("P2_A2_rrR", "P2_A2_rrR_withC0"),
        ("P2_B1_g998", "P2_A1_rrC0"),
        ("P2_B2_g100", "P2_A1_rrC0"),
        ("P2_C1_surv", "P2_A2_rrR"),
    ]
    for a, b in direct_pairs:
        res = compare_paired(load_jsonl(eval_files[a]), load_jsonl(eval_files[b]))
        summary["extra_pairs"][f"{a}_vs_{b}"] = res
        print("\n" + format_report(a, b, res), flush=True)

    out_sum = V4_TRAIN_DIR / "phase2a_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPHASE 2A COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
