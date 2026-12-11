"""E-009: Zero-Retraining Deployment Gamma Scan (T1.0).

Protocol (per v4_plan/EXPERIMENTS.md E-009 & README.md §11.5, §15.2):
  - Fixed V3.1 champion weights (Ensemble_Top4) & config (C0=(50,80,120), rmax_emp=9, blend=0, prune=45/35).
  - Stage 1 (tune, 31001..31200, 200 games, Mode 2): scan gamma in {0.990, 0.992, 0.995, 1.000};
    enable --trace on baseline 0.992 for 200-game star-blast & §14 fork diagnostics.
  - Stage 2 (val, 31201..31400, 200 games, Mode 3): confirm top candidate vs 0.992 baseline
    (only if Stage 1 shows a plausible signal).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

V4_EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = V4_EVAL_DIR / "evals" / "e009"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def run_one(label: str, split: str, mode: int, gamma: float, workers: int, trace: bool) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / f"{label}.jsonl"
    if jsonl.exists():
        print(f"[SKIP CACHED] {jsonl}", flush=True)
        return jsonl
    cmd = [
        sys.executable, str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label,
        "--split", split,
        "--out-dir", str(OUT_DIR),
        "--search-mode", str(mode),
        "--gamma", str(gamma),
        "--workers", str(workers),
    ]
    if trace:
        cmd.append("--trace")
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E-009 Deployment Gamma Scan")
    ap.add_argument("--stage", choices=["tune", "val"], default="tune")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cand-gamma", type=float, default=None, help="Candidate gamma to confirm on val Mode 3")
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.stage == "tune":
        gammas = [
            ("g0992", 0.992, True),   # baseline + 200-game trace
            ("g0990", 0.990, False),
            ("g0995", 0.995, False),
            ("g1000", 1.000, False),
        ]
        files: dict[str, Path] = {}
        for tag, g, tr in gammas:
            label = f"e009_tune_m2_{tag}"
            files[tag] = run_one(label, "tune", 2, g, args.workers, tr)

        base_rows = load_jsonl(files["g0992"])
        summary = {"stage": "tune_m2", "wall_sec": round(time.perf_counter() - t0, 1), "comparisons": {}}
        print("\n" + "=" * 72, flush=True)
        print("E-009 STAGE 1 (TUNE 31001..31200, 200 GAMES, MODE 2) PAIRED RESULTS", flush=True)
        print("=" * 72, flush=True)
        for tag, g, _ in gammas:
            if tag == "g0992":
                continue
            cand_rows = load_jsonl(files[tag])
            res = compare_paired(cand_rows, base_rows)
            summary["comparisons"][tag] = res
            print("\n" + format_report(f"gamma={g}", "gamma=0.992", res), flush=True)

        (OUT_DIR / "e009_tune_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("\n--- 200-Game Trace Analysis (gamma=0.992 baseline) ---", flush=True)
        subprocess.run(
            [sys.executable, str(V4_EVAL_DIR / "analyze_trace.py"), str(OUT_DIR / "e009_tune_m2_g0992.trace.jsonl")],
            check=False,
        )
        print(f"\nE-009 Stage 1 finished in {(time.perf_counter() - t0)/60:.1f} min.", flush=True)
        return

    if args.cand_gamma is None:
        raise ValueError("--cand-gamma is required for --stage val")
    ctag = f"g{int(round(args.cand_gamma * 1000)):04d}"
    f_base = run_one("e009_val_m3_g0992", "val", 3, 0.992, args.workers, False)
    f_cand = run_one(f"e009_val_m3_{ctag}", "val", 3, args.cand_gamma, args.workers, False)
    res = compare_paired(load_jsonl(f_cand), load_jsonl(f_base))
    print("\n" + format_report(f"gamma={args.cand_gamma}", "gamma=0.992", res), flush=True)
    (OUT_DIR / f"e009_val_{ctag}_summary.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nE-009 Stage 2 finished in {(time.perf_counter() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
