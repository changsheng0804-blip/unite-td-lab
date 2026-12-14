"""Overnight unattended batch runner for Phase 1 wrap-up + V3.1 val Mode 4 baseline.

Pipeline (all fixed at gamma=0.992, exact V3.1 champion config):
  1. Reuse verified identical e9 baselines from e009 into e010/ (saves ~34 min).
  2. E-010a calibrate (Mode 3, deployment mode, 12x30t CRN rollouts + sym2/sym3).
  3. E-010a calibrate (Mode 2, fast comparison against Mode 3).
  4. E-010b gate on tune (200 games Mode 2, rmax_emp in {9, 13, 25}).
  5. E-010b gate-val on val (200 games Mode 3, auto-selects best of {13, 25} vs 9).
  6. V3.1 Mode 4 official val baseline (31201..31400, 200 games, --trace) + trace analysis.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

V4_EVAL_DIR = Path(__file__).resolve().parent
E009_DIR = V4_EVAL_DIR / "evals" / "e009"
E010_DIR = V4_EVAL_DIR / "evals" / "e010"
EVALS_DIR = V4_EVAL_DIR / "evals"


def run_step(name: str, cmd: list[str]) -> tuple[int, float]:
    print(f"\n{'=' * 72}", flush=True)
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] START: {name}", flush=True)
    print(f"CMD: {' '.join(cmd)}", flush=True)
    print(f"{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, check=False).returncode
    dt = time.perf_counter() - t0
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] END: {name} | rc={rc} | {dt/60:.1f} min", flush=True)
    return rc, dt


def main() -> None:
    t_all = time.perf_counter()
    E010_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, dict] = {}

    # Step 1: Seed verified identical e9 baselines from e009
    pairs = [
        (E009_DIR / "e009_tune_m2_g0992.jsonl", E010_DIR / "e010b_tune_m2_g0992_e9.jsonl"),
        (E009_DIR / "e009_val_m3_g0992.jsonl", E010_DIR / "e010b_val_m3_g0992_e9.jsonl"),
    ]
    for src, dst in pairs:
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            print(f"[CACHE] Copied {src.name} -> {dst.name}", flush=True)

    # Step 2: E-010a calibrate Mode 3
    rc, dt = run_step(
        "E-010a Calibrate (Mode 3, gamma=0.992)",
        [
            sys.executable, "-u", str(V4_EVAL_DIR / "run_e010.py"),
            "--part", "calibrate", "--gamma", "0.992", "--search-mode", "3", "--workers", "8",
        ],
    )
    status["e010a_m3"] = {"rc": rc, "min": round(dt / 60, 1)}

    # Step 3: E-010a calibrate Mode 2
    rc, dt = run_step(
        "E-010a Calibrate (Mode 2, gamma=0.992)",
        [
            sys.executable, "-u", str(V4_EVAL_DIR / "run_e010.py"),
            "--part", "calibrate", "--gamma", "0.992", "--search-mode", "2", "--workers", "8",
        ],
    )
    status["e010a_m2"] = {"rc": rc, "min": round(dt / 60, 1)}

    # Step 4: E-010b gate tune (Mode 2, {9, 13, 25})
    rc, dt = run_step(
        "E-010b Gate Tune (Mode 2, rmax in {9,13,25}, gamma=0.992)",
        [
            sys.executable, "-u", str(V4_EVAL_DIR / "run_e010.py"),
            "--part", "gate", "--gamma", "0.992", "--workers", "8",
        ],
    )
    status["e010b_gate_tune"] = {"rc": rc, "min": round(dt / 60, 1)}

    # Step 5: Pick tune winner between 13 and 25, then run E-010b gate-val (Mode 3)
    best_rmax = 13
    tune_sum_path = E010_DIR / "e010b_tune_m2_g0992_summary.json"
    if tune_sum_path.exists():
        ts = json.loads(tune_sum_path.read_text(encoding="utf-8"))
        c13 = ts.get("comparisons", {}).get("e13_vs_e9", {}).get("mean_diff", -1e9)
        c25 = ts.get("comparisons", {}).get("e25_vs_e9", {}).get("mean_diff", -1e9)
        best_rmax = 25 if c25 > c13 else 13
        print(
            f"[AUTO-SELECT] tune mean_diff: e13={c13:+.1f}, e25={c25:+.1f} -> confirming e{best_rmax} on val Mode 3",
            flush=True,
        )
    rc, dt = run_step(
        f"E-010b Gate Val (Mode 3, rmax={best_rmax} vs 9, gamma=0.992)",
        [
            sys.executable, "-u", str(V4_EVAL_DIR / "run_e010.py"),
            "--part", "gate-val", "--gamma", "0.992", "--cand-rmax", str(best_rmax), "--workers", "8",
        ],
    )
    status["e010b_gate_val"] = {"rc": rc, "min": round(dt / 60, 1), "cand_rmax": best_rmax}

    # Step 6: V3.1 Mode 4 official val baseline + full trace
    val_m4_label = "v31_val_m4_g0992"
    val_m4_jsonl = EVALS_DIR / f"{val_m4_label}.jsonl"
    if val_m4_jsonl.exists():
        print(f"[SKIP CACHED] {val_m4_jsonl}", flush=True)
        status["v31_val_m4"] = {"rc": 0, "min": 0.0, "cached": True}
    else:
        rc, dt = run_step(
            "V3.1 Official Val Baseline (Mode 4, 200 games, gamma=0.992, --trace)",
            [
                sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
                "--label", val_m4_label, "--split", "val", "--out-dir", str(EVALS_DIR),
                "--search-mode", "4", "--gamma", "0.992", "--workers", "8", "--trace",
            ],
        )
        status["v31_val_m4"] = {"rc": rc, "min": round(dt / 60, 1)}

    trace_path = EVALS_DIR / f"{val_m4_label}.trace.jsonl"
    if trace_path.exists():
        out_txt = EVALS_DIR / f"{val_m4_label}_trace_summary.txt"
        proc = subprocess.run(
            [sys.executable, str(V4_EVAL_DIR / "analyze_trace.py"), str(trace_path)],
            capture_output=True, text=True, check=False,
        )
        out_txt.write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""), encoding="utf-8")
        print(f"[TRACE] Saved analysis to {out_txt}", flush=True)

    total_min = round((time.perf_counter() - t_all) / 60, 1)
    done_meta = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": total_min,
        "steps": status,
    }
    done_path = EVALS_DIR / "overnight_phase1_done.json"
    done_path.write_text(json.dumps(done_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL OVERNIGHT TASKS FINISHED in {total_min} min. Summary: {done_path}", flush=True)


if __name__ == "__main__":
    main()
