"""Step 1 Mode 4 Ensemble Validation: Pure Score (ens3_gnorm) & 3-Score+1-Surv (Hybrid31_ens4_gnorm)."""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
MDIR = V4_TRAIN / "models/phase3b"
OUT_DIR = V4_TRAIN / "evals/phase3b"
LIB = V4_TRAIN / "libtd_v4_1.dylib"
V4_EVAL = ROOT / "learned_leaf_exp/v4_eval/v4_eval.py"
PAIRED = ROOT / "learned_leaf_exp/v4_eval/paired_stats.py"
V31_M4 = ROOT / "learned_leaf_exp/v4_eval/evals/v31_val_m4_g0992.jsonl"

M_SC990 = str(MDIR / "V41_Score_g990_l70_s2_swa.bin")
M_SC995 = str(MDIR / "V41_Score_g995_l70_s2_swa.bin")
M_SC992 = str(MDIR / "V41_Score_g992_l75_s2_swa.bin")
M_SV992 = str(MDIR / "V41_Surv_g992_l60_s2_swa.bin")

RUNS = [
    ("V41_Score_ens3_gnorm_val_m4", [M_SC990, M_SC995, M_SC992], [1.25, 0.625, 1.0]),
    ("V41_Hybrid31_ens4_gnorm_val_m4", [M_SC990, M_SC995, M_SC992, M_SV992], [1.25, 0.625, 1.0, 8.33]),
]

for label, models, scales in RUNS:
    print(f"\n[{time.strftime('%H:%M:%S')}] === START {label} (val 200 seeds Mode 4) ===", flush=True)
    cmd = [
        sys.executable, "-u", str(V4_EVAL),
        "--label", label,
        "--split", "val",
        "--search-mode", "4",
        "--gamma", "0.992",
        "--workers", "8",
        "--lib", str(LIB),
        "--models-json", json.dumps(models),
        "--slot-scales-json", json.dumps(scales),
        "--out-dir", str(OUT_DIR),
        "--trace",
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"{label} failed with rc={rc}")
    out_jsonl = OUT_DIR / f"{label}.jsonl"
    subprocess.run([sys.executable, str(PAIRED), str(out_jsonl), str(V31_M4)], check=False)
    print(f"[{time.strftime('%H:%M:%S')}] === DONE {label} ===", flush=True)

print(f"\n[{time.strftime('%H:%M:%S')}] ALL STEP-1 MODE 4 ENSEMBLES COMPLETE.", flush=True)
