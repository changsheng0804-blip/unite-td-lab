"""Phase 2B Zero-Retraining Diagnostic Batch (Official Val Mode 3, 200 games, 8 workers).

Tests 3 surgical hypotheses without spending hours retraining:
  1. V4_Surv_final_C0_val_m3:
       All 4 V4-Surv `s2_final` checkpoints (60k 2-ply) + fixed C0 (50/80/120).
       Isolates the impact of fixing the noisy 100-game checkpointing bug (which picked 20k/40k).
  2. Mix_V31x2_V4Scorex2_val_m3:
       2x V3.1 (T1_A2_g99 + T2_B2_g995) + 2x V4-Score (P2_A1_rrC0 + P2B_Score_s2).
       Tests cross-generation / cross-gamma ensemble diversity.
  3. Mix_V31x2_V4SurvCalx2_val_m3:
       2x V3.1 (T1_A2_g99 + T2_B2_g995) + 2x V4-Surv `s2_final` calibrated to score scale (*8.33).
       Tests combining V3.1 ceiling with V4-Surv floor & star-blast discipline.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4.dylib"

V3_MODELS_DIR = ROOT / "learned_leaf_exp" / "v3_multistage" / "models"
P2A_MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2a"
P2B_MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2b"
DIAG_MODELS_DIR = V4_TRAIN_DIR / "models" / "phase2b_diag"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "phase2b_diag"

V31_VAL_M3 = V4_EVAL_DIR / "evals" / "e009" / "e009_val_m3_g0992.jsonl"
V4_SURV_BEST_M3 = V4_TRAIN_DIR / "evals" / "phase2b" / "V4_Surv_C0_ens4_val_m3.jsonl"

SCORE_PER_TURN_SCALE = 8.33
MAGIC_UNT4 = 0x554E5434

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def calibrate_surv_to_score_scale(src: Path, dst: Path, scale: float = SCORE_PER_TURN_SCALE) -> Path:
    """Convert a survival-mode UNT4 model (reward_mode=1) to score scale (reward_mode=0, use_r_table=0)."""
    data = src.read_bytes()
    magic, ver, nw, nr, gamma, rmode, ur, res0, res1 = struct.unpack_from("<IIIIfiiii", data, 0)
    if magic != MAGIC_UNT4:
        raise ValueError(f"Expected UNT4 magic in {src}, got {hex(magic)}")
    if rmode != 1:
        raise ValueError(f"Expected reward_mode=1 in {src}, got {rmode}")
    w = struct.unpack_from(f"<{nw}f", data, 36)
    w_scaled = [float(x) * scale for x in w]
    dr_zero = [0.0] * nr

    header = struct.pack("<IIIIfiiii", magic, ver, nw, nr, gamma, 0, 0, res0, res1)
    body = struct.pack(f"<{nw}f", *w_scaled) + struct.pack(f"<{nr}f", *dr_zero)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(header + body)
    print(f"[CALIBRATED] {src.name} -> {dst.name} (scale={scale:.2f}, reward_mode=0, use_r_table=0)", flush=True)
    return dst


def run_val_eval(label: str, model_paths: list[Path], workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "val", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(p) for p in model_paths]),
        "--search-mode", "3", "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    t0 = time.perf_counter()
    print(f"\n[{time.strftime('%H:%M:%S')}] START {label} (200 games Mode 3, 8 workers)...", flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    dt = (time.perf_counter() - t0) / 60.0
    print(f"[{time.strftime('%H:%M:%S')}] DONE {label} in {dt:.1f} min", flush=True)
    return out_jsonl


def main() -> None:
    t_all = time.perf_counter()
    DIAG_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    v31_t1 = V3_MODELS_DIR / "S2_T1_V3_A2_g99_l70_2ply120k_final.bin"
    v31_t2 = V3_MODELS_DIR / "S2_T2_V3_B2_g995_l70_2ply120k_best.bin"

    surv_s1_final = P2A_MODELS_DIR / "P2_C1_surv_s2_final.bin"
    surv_s2_final = P2B_MODELS_DIR / "P2B_Surv_s2_s2_final.bin"
    surv_s3_final = P2B_MODELS_DIR / "P2B_Surv_s3_s2_final.bin"
    surv_s4_final = P2B_MODELS_DIR / "P2B_Surv_s4_s2_final.bin"

    score_s1_best = P2A_MODELS_DIR / "P2_A1_rrC0_s2_best.bin"
    score_s2_best = P2B_MODELS_DIR / "P2B_Score_s2_s2_best.bin"

    for p in [v31_t1, v31_t2, surv_s1_final, surv_s2_final, surv_s3_final, surv_s4_final, score_s1_best, score_s2_best]:
        if not p.exists():
            raise FileNotFoundError(f"Missing model: {p}")

    surv_s1_cal = calibrate_surv_to_score_scale(
        surv_s1_final, DIAG_MODELS_DIR / "P2_C1_surv_s2_final_cal833.bin"
    )
    surv_s2_cal = calibrate_surv_to_score_scale(
        surv_s2_final, DIAG_MODELS_DIR / "P2B_Surv_s2_s2_final_cal833.bin"
    )

    specs: list[tuple[str, list[Path]]] = [
        ("V4_Surv_final_C0_val_m3", [surv_s1_final, surv_s2_final, surv_s3_final, surv_s4_final]),
        ("Mix_V31x2_V4Scorex2_val_m3", [v31_t1, v31_t2, score_s1_best, score_s2_best]),
        ("Mix_V31x2_V4SurvCalx2_val_m3", [v31_t1, v31_t2, surv_s1_cal, surv_s2_cal]),
    ]

    v31_m3_rows = load_jsonl(V31_VAL_M3)
    v4_surv_best_rows = load_jsonl(V4_SURV_BEST_M3)

    summary: dict[str, Any] = {
        "finished_at": "",
        "total_min": 0.0,
        "vs_v31_m3": {},
        "surv_final_vs_surv_best": {},
    }

    files: dict[str, Path] = {}
    for label, mpaths in specs:
        f = run_val_eval(label, mpaths, workers=8)
        files[label] = f
        rows = load_jsonl(f)
        res = compare_paired(rows, v31_m3_rows)
        summary["vs_v31_m3"][label] = res
        print("\n" + format_report(label, "V31_val_m3", res), flush=True)

    res_ckpt = compare_paired(load_jsonl(files["V4_Surv_final_C0_val_m3"]), v4_surv_best_rows)
    summary["surv_final_vs_surv_best"] = res_ckpt
    print("\n" + format_report("V4_Surv_final_C0_val_m3", "V4_Surv_C0_ens4_val_m3", res_ckpt), flush=True)

    summary["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["total_min"] = round((time.perf_counter() - t_all) / 60.0, 1)
    out_sum = V4_TRAIN_DIR / "phase2b_diag_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nPHASE 2B DIAGNOSTICS COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
