"""E-029: Zero-Retrain Search Ablations on tune (Mode 13 Shield Keep, Mode 14 Dual Reroll Gate)
+ Official val Mode 4 Promotion Test for V42_Champ4_SurvV6 vs Locked V4.1 Champion (5055.1 ± 521.5).

Zero-leakage:
  - Stage 1 (tune 31001..31200, 200g, vs cached E-027 V42_Champ4_SurvV6_tune_m2 = 4271.0 ± 432.4):
      * E-029A (search_mode=13): adj_empty==0 Shield Beam Preservation (root + inner beam)
      * E-029B (search_mode=14): Survival (empty<=5) + Reactor Protection (empty 6..9, 2★+ forced 3rd star or 0 sockets) Dual Reroll Gate
  - Stage 2 (val 31201..31400, 200g Mode 4, vs locked V41_Hybrid31_ens4_gnorm_val_m4 = 5055.1 ± 521.5):
      * V42_Champ4_SurvV6_val_m4: exact apples-to-apples Mode 4 promotion gate (--trace enabled).
  - NEVER touches report_sealed (41001..41300).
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
MDIR_3B = V4_TRAIN / "models" / "phase3b"
MDIR_V6 = V4_TRAIN / "models" / "v42_feat_abl"

TUNE_BASE_JSONL = V4_TRAIN / "evals" / "e027_e028" / "V42_Champ4_SurvV6_tune_m2.jsonl"
VAL_BASE_JSONL = V4_TRAIN / "evals" / "phase3b" / "V41_Hybrid31_ens4_gnorm_val_m4.jsonl"
EVALS_DIR = V4_TRAIN / "evals" / "e029"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def compile_lib() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Compiling libtd_v4_2.dylib ...", flush=True)
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-shared", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-function",
         "-o", str(LIB_PATH), str(V4_TRAIN / "td_v4_2.c"), "-lm"],
        check=True,
    )


def run_eval(
    label: str,
    split: str,
    models: list[Path],
    scales: list[float],
    search_mode: int,
    workers: int = 8,
    trace: bool = False,
) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", split, "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(p) for p in models]),
        "--slot-scales-json", json.dumps(scales),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    if trace:
        cmd.append("--trace")
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def main() -> None:
    t0 = time.perf_counter()
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    compile_lib()

    champ_v6_models = [
        MDIR_3B / "V41_Score_g990_l70_s2_swa.bin",
        MDIR_3B / "V41_Score_g995_l70_s2_swa.bin",
        MDIR_3B / "V41_Score_g992_l75_s2_swa.bin",
        MDIR_V6 / "V42_Surv_v6_swa.bin",
    ]
    champ_v6_scales = [1.25, 0.625, 1.0, 8.33]

    # Stage 1: Fast zero-retrain search ablations on tune (vs E-027 V42_Champ4_SurvV6_tune_m2 = 4271.0)
    print(f"\n[{time.strftime('%H:%M:%S')}] === E-029A: Mode 13 Shield Beam Preservation (tune 200g) ===", flush=True)
    p_m13 = run_eval("V42_Champ4_SurvV6_Shield_m13_tune", "tune", champ_v6_models, champ_v6_scales, search_mode=13, workers=8)

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-029B: Mode 14 Survival/Reactor Dual Reroll Gate (tune 200g) ===", flush=True)
    p_m14 = run_eval("V42_Champ4_SurvV6_DualRR_m14_tune", "tune", champ_v6_models, champ_v6_scales, search_mode=14, workers=8)

    r_tune_base = load_jsonl(TUNE_BASE_JSONL)
    cmp_m13 = compare_paired(load_jsonl(p_m13), r_tune_base)
    cmp_m14 = compare_paired(load_jsonl(p_m14), r_tune_base)

    print("\n" + format_report("E029A_ShieldKeep_m13", "E027_Champ4_SurvV6_m2", cmp_m13), flush=True)
    print("\n" + format_report("E029B_DualRRGate_m14", "E027_Champ4_SurvV6_m2", cmp_m14), flush=True)

    tune_summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stage1_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e029a_shield_keep_vs_e027": cmp_m13,
        "e029b_dual_rr_gate_vs_e027": cmp_m14,
    }
    out_tune = V4_TRAIN / "e029_tune_summary.json"
    out_tune.write_text(json.dumps(tune_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[Stage 1 DONE in {tune_summary['stage1_min']} min] Saved: {out_tune}", flush=True)

    # Stage 2: Official val Mode 4 Promotion Gate (V42_Champ4_SurvV6 vs Locked V4.1 Champion 5055.1)
    print(f"\n[{time.strftime('%H:%M:%S')}] === Stage 2: V42_Champ4_SurvV6 Official val Mode 4 Promotion (200g) ===", flush=True)
    p_val_m4 = run_eval(
        "V42_Champ4_SurvV6_val_m4", "val", champ_v6_models, champ_v6_scales,
        search_mode=4, workers=8, trace=True,
    )

    r_val_base = load_jsonl(VAL_BASE_JSONL)
    cmp_val_m4 = compare_paired(load_jsonl(p_val_m4), r_val_base)
    print("\n" + format_report("V42_Champ4_SurvV6_val_m4", "V41_Champ_val_m4", cmp_val_m4), flush=True)

    full_summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e029a_shield_keep_vs_e027": cmp_m13,
        "e029b_dual_rr_gate_vs_e027": cmp_m14,
        "v42_champ4_survv6_val_m4_vs_v41_champ": cmp_val_m4,
    }
    out_full = V4_TRAIN / "e029_full_summary.json"
    out_full.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-029 + VAL MODE 4 COMPLETE in {full_summary['total_min']} min. Saved: {out_full}", flush=True)


if __name__ == "__main__":
    main()
