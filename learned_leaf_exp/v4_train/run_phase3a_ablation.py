"""Phase 3A.3 Feature Gate Ablation (E-017 Pre-Gate): Old 9 Globals vs New 12 Globals (+G9/G10/G11).

Strictly controlled A/B (same seed, same 2-stage fast-reroll budget, same SWA, fixed C0):
  - P3A_Abl_old9 : --feat-v5 0 (86,480 weights)
  - P3A_Abl_new12: --feat-v5 1 (86,740 weights: +isolated_stars/star_comps, +high_jam, +max_blast_cover)
Budget: 400k 1-ply (300k lethal-only fast reroll + 100k full C0 reroll) + SWA over last 20%.
Evaluates both SWA checkpoints on official V4 `tune` (31001..31200, 200 games Mode 2, gamma=0.992, 8 workers).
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
TRAIN_BIN = V4_TRAIN_DIR / "td_train_v4_1"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_1.dylib"

MODELS_DIR = V4_TRAIN_DIR / "models" / "phase3a_abl"
LOGS_DIR = V4_TRAIN_DIR / "logs" / "phase3a_abl"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "phase3a_abl"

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
        {"name": "P3A_Abl_old9", "feat_v5": 0},
        {"name": "P3A_Abl_new12", "feat_v5": 1},
    ]

    procs: list[tuple[str, subprocess.Popen, Any]] = []
    print(f"[{time.strftime('%H:%M:%S')}] === START Phase 3A Feature Gate Ablation (2 arms parallel) ===", flush=True)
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
            "--err-clip", "400.0",
            "--ply", "1",
            "--reward-mode", "0",
            "--r-mode", "1",
            "--feat-v5", str(arm["feat_v5"]),
            "--swa-start", "0.80",
            "--swa-every", "1000",
            "--eval-every", "100000",
            "--eval-games", "100",
            "--eval-mode", "2",
            "--seed", "202688",
            "--out", str(MODELS_DIR / f"{name}_best.bin"),
            "--final-out", str(MODELS_DIR / f"{name}_final.bin"),
            "--swa-out", str(swa_out),
        ]
        log_path = LOGS_DIR / f"{name}.log"
        fh = log_path.open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((name, p, fh))
        print(f"  launched {name} (pid={p.pid}, feat_v5={arm['feat_v5']}) -> {log_path.name}", flush=True)

    for name, p, fh in procs:
        rc = p.wait()
        fh.close()
        if rc != 0:
            raise RuntimeError(f"Training failed for {name} (rc={rc})")
        lines = [ln for ln in (LOGS_DIR / f"{name}.log").read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"  [{time.strftime('%H:%M:%S')}] DONE {name} | {lines[-1] if lines else ''}", flush=True)

    print(f"\n[{time.strftime('%H:%M:%S')}] === EVALUATE SWA CHECKPOINTS ON TUNE (200 games Mode 2) ===", flush=True)
    f_old = run_tune_eval("P3A_Abl_old9_swa_tune_m2", MODELS_DIR / "P3A_Abl_old9_swa.bin", workers=8)
    f_new = run_tune_eval("P3A_Abl_new12_swa_tune_m2", MODELS_DIR / "P3A_Abl_new12_swa.bin", workers=8)

    r_old = load_jsonl(f_old)
    r_new = load_jsonl(f_new)
    r_v31 = load_jsonl(V31_TUNE_M2)

    cmp_ab = compare_paired(r_new, r_old)
    cmp_new_v31 = compare_paired(r_new, r_v31)
    cmp_old_v31 = compare_paired(r_old, r_v31)

    print("\n" + format_report("P3A_Abl_new12_swa", "P3A_Abl_old9_swa", cmp_ab), flush=True)
    print("\n" + format_report("P3A_Abl_new12_swa", "V31_tune_m2", cmp_new_v31), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 1),
        "new12_vs_old9": cmp_ab,
        "new12_vs_v31": cmp_new_v31,
        "old9_vs_v31": cmp_old_v31,
    }
    out_sum = V4_TRAIN_DIR / "phase3a_abl_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPHASE 3A ABLATION COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
