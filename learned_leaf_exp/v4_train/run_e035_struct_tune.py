"""E-035: Full 200-Game Tune Verification of Structural Drift Guard (Modes 17 & 18).

Zero-leakage:
  - Strictly evaluates on `tune` (31001..31200), NEVER touches `val` (31201..31400) or `report_sealed` (41001..41300).
  - Compares against BOTH cached baselines on identical seeds:
      1. V41_Champ_merged_init_tune_m2.jsonl (Mode 2 baseline: 3994.7)
      2. V41_Champ_Rot4Ply_m12_tune.jsonl    (Mode 12 Early 4-Ply baseline: 4320.5)
  - Mode 17: Mode 12 + depth=1 Spatial Calcification Brake (-0.010 * Phi_dead)
  - Mode 18: Mode 12 + depth=1 Throughput & Calcification Guard (+12.0 * Mu1 - 0.010 * Phi_dead)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"

LIB_PATH = V4_TRAIN / "libtd_v4_2.dylib"
INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
BASE_M2_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"
BASE_M12_JSONL = V4_TRAIN / "evals" / "e027_e028" / "V41_Champ_Rot4Ply_m12_tune.jsonl"
EVALS_DIR = V4_TRAIN / "evals" / "e035"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def compile_lib() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Compiling libtd_v4_2.dylib ...", flush=True)
    subprocess.run(
        [
            "clang", "-O3", "-mcpu=native", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Wno-unused-function",
            "-o", str(LIB_PATH), str(V4_TRAIN / "td_v4_2.c"), "-lm",
        ],
        check=True,
    )


def run_eval(label: str, search_mode: int, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(INIT_MODEL)]),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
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
    compile_lib()

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-035A: Mode 17 (Rot4Ply + Phi_dead Brake) on tune 200g ===", flush=True)
    p_m17 = run_eval("V41_Champ_Rot4Ply_PhiDead_m17_tune", search_mode=17, workers=8)

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-035B: Mode 18 (Rot4Ply + Mu1 + Phi_dead) on tune 200g ===", flush=True)
    p_m18 = run_eval("V41_Champ_Rot4Ply_MuPD_m18_tune", search_mode=18, workers=8)

    r_m2 = load_jsonl(BASE_M2_JSONL)
    r_m12 = load_jsonl(BASE_M12_JSONL)
    r_m17 = load_jsonl(p_m17)
    r_m18 = load_jsonl(p_m18)

    cmp_m17_vs_m2 = compare_paired(r_m17, r_m2)
    cmp_m17_vs_m12 = compare_paired(r_m17, r_m12)
    cmp_m18_vs_m2 = compare_paired(r_m18, r_m2)
    cmp_m18_vs_m12 = compare_paired(r_m18, r_m12)

    print("\n" + format_report("E035A_Rot4Ply_PhiDead_m17", "V41_Champ_m2", cmp_m17_vs_m2), flush=True)
    print("\n" + format_report("E035A_Rot4Ply_PhiDead_m17", "E028_Rot4Ply_m12", cmp_m17_vs_m12), flush=True)
    print("\n" + format_report("E035B_Rot4Ply_MuPD_m18", "V41_Champ_m2", cmp_m18_vs_m2), flush=True)
    print("\n" + format_report("E035B_Rot4Ply_MuPD_m18", "E028_Rot4Ply_m12", cmp_m18_vs_m12), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "m17_vs_m2": cmp_m17_vs_m2,
        "m17_vs_m12": cmp_m17_vs_m12,
        "m18_vs_m2": cmp_m18_vs_m2,
        "m18_vs_m12": cmp_m18_vs_m12,
    }
    out_sum = V4_TRAIN / "e035_struct_tune_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-035 COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
