"""V4.2 Hybrid Ensemble Gate (E-022B): 75% Score + 25% Surv on `tune` (200g Mode 2).

Compares 3 strictly controlled 2-model hybrids using the 400k SWA checkpoints from E-022:
  1. Ens_S5_U5_75_25 : V42_Score_v5_swa (0.75) + V42_Surv_v5_swa (0.25 * 8.33)  [pure v5]
  2. Ens_S6_U6_75_25 : V42_Score_v6_swa (0.75) + V42_Surv_v6_swa (0.25 * 8.33)  [pure v6]
  3. Ens_S5_U6_75_25 : V42_Score_v5_swa (0.75) + V42_Surv_v6_swa (0.25 * 8.33)  [cross-gen hybrid]

Evaluates ONLY on `tune` (31001..31200, 200 games Mode 2, gamma=0.992, fixed C0=(50,80,120), rmax_emp=9).
NEVER touches `val` (31201..31400) or `report_sealed` (41001..41300).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_2.dylib"

MODELS_DIR = V4_TRAIN_DIR / "models" / "v42_feat_abl"
EVALS_DIR = V4_TRAIN_DIR / "evals" / "v42_ens_abl"
V31_TUNE_M2 = V4_EVAL_DIR / "evals" / "e009" / "e009_tune_m2_g0992.jsonl"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def run_ens_eval(label: str, models: list[Path], scales: list[float], workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(p) for p in models]),
        "--slot-scales-json", json.dumps(scales),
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
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    m_s5 = MODELS_DIR / "V42_Score_v5_swa.bin"
    m_s6 = MODELS_DIR / "V42_Score_v6_swa.bin"
    m_u5 = MODELS_DIR / "V42_Surv_v5_swa.bin"
    m_u6 = MODELS_DIR / "V42_Surv_v6_swa.bin"

    # 0.5 * (1.5 * Score + 4.165 * Surv) = 0.75 * Score + 0.25 * (8.33 * Surv)
    scales_75_25 = [1.5, 4.165]

    arms = [
        ("Ens_S5_U5_75_25_tune_m2", [m_s5, m_u5], scales_75_25),
        ("Ens_S6_U6_75_25_tune_m2", [m_s6, m_u6], scales_75_25),
        ("Ens_S5_U6_75_25_tune_m2", [m_s5, m_u6], scales_75_25),
    ]

    print(f"[{time.strftime('%H:%M:%S')}] === START E-022B V4.2 Hybrid Ensemble Gate (3 arms, tune 200g M2) ===", flush=True)
    eval_files: dict[str, Path] = {}
    for label, models, scales in arms:
        eval_files[label] = run_ens_eval(label, models, scales, workers=8)

    r_s5u5 = load_jsonl(eval_files["Ens_S5_U5_75_25_tune_m2"])
    r_s6u6 = load_jsonl(eval_files["Ens_S6_U6_75_25_tune_m2"])
    r_s5u6 = load_jsonl(eval_files["Ens_S5_U6_75_25_tune_m2"])
    r_v31 = load_jsonl(V31_TUNE_M2)

    cmp_66_55 = compare_paired(r_s6u6, r_s5u5)
    cmp_56_55 = compare_paired(r_s5u6, r_s5u5)
    cmp_56_66 = compare_paired(r_s5u6, r_s6u6)
    cmp_55_v31 = compare_paired(r_s5u5, r_v31)
    cmp_66_v31 = compare_paired(r_s6u6, r_v31)
    cmp_56_v31 = compare_paired(r_s5u6, r_v31)

    print("\n" + format_report("Ens_S6_U6 (pure v6)", "Ens_S5_U5 (pure v5)", cmp_66_55), flush=True)
    print("\n" + format_report("Ens_S5_U6 (cross-gen)", "Ens_S5_U5 (pure v5)", cmp_56_55), flush=True)
    print("\n" + format_report("Ens_S5_U6 (cross-gen)", "Ens_S6_U6 (pure v6)", cmp_56_66), flush=True)
    print("\n" + format_report("Ens_S5_U6 (cross-gen)", "V31_tune_m2", cmp_56_v31), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "scales_75_25": scales_75_25,
        "s6u6_vs_s5u5": cmp_66_55,
        "s5u6_vs_s5u5": cmp_56_55,
        "s5u6_vs_s6u6": cmp_56_66,
        "s5u5_vs_v31": cmp_55_v31,
        "s6u6_vs_v31": cmp_66_v31,
        "s5u6_vs_v31": cmp_56_v31,
    }
    out_sum = V4_TRAIN_DIR / "v42_ens_abl_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-022B COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
