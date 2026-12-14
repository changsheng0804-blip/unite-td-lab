"""E-027 (4-Model Champion Surv Slot -> V42_Surv_v6) & E-028 (Mode 12: True 4-Ply Rot-Zone Trigger).

Zero-leakage:
  - Baseline: cached V41_Champ_merged_init_tune_m2.jsonl (3994.7 ± 362.3 on tune 31001..31200, 472.3s).
  - E-027: [V41_Score_g990, V41_Score_g995, V41_Score_g992, V42_Surv_v6_swa] with exact champion scales [1.25, 0.625, 1.0, 8.33] on tune 200g Mode 2.
  - E-028: V41_Champ_merged_init.bin with search_mode=12 (Mode 2 + true 4-ply Expectimax on empty 8..12 close forks <=20pt) on tune 200g.
  - NEVER touches `val` (31201..31400) or `report_sealed` (41001..41300).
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

INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
BASE_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"
EVALS_DIR = V4_TRAIN / "evals" / "e027_e028"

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


def run_eval(label: str, models: list[Path], scales: list[float] | None, search_mode: int, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(p) for p in models]),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    if scales is not None:
        cmd.extend(["--slot-scales-json", json.dumps(scales)])
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def main() -> None:
    t0 = time.perf_counter()
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    compile_lib()

    # E-027: 4-model V4.1 Champion with Survival slot upgraded to V42_Surv_v6_swa
    e027_models = [
        MDIR_3B / "V41_Score_g990_l70_s2_swa.bin",
        MDIR_3B / "V41_Score_g995_l70_s2_swa.bin",
        MDIR_3B / "V41_Score_g992_l75_s2_swa.bin",
        MDIR_V6 / "V42_Surv_v6_swa.bin",
    ]
    e027_scales = [1.25, 0.625, 1.0, 8.33]

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-027: 4-Model Champion + V42_Surv_v6 (tune 200g Mode 2) ===", flush=True)
    p_e027 = run_eval("V42_Champ4_SurvV6_tune_m2", e027_models, e027_scales, search_mode=2, workers=8)

    # E-028: V4.1 Champion + Mode 12 (True 4-Ply Expectimax on empty 8..12 close forks <=20pt)
    print(f"\n[{time.strftime('%H:%M:%S')}] === E-028: V4.1 Champion + Mode 12 True 4-Ply Rot Trigger (tune 200g) ===", flush=True)
    p_e028 = run_eval("V41_Champ_Rot4Ply_m12_tune", [INIT_MODEL], None, search_mode=12, workers=8)

    r_base = load_jsonl(BASE_JSONL)
    r_e027 = load_jsonl(p_e027)
    r_e028 = load_jsonl(p_e028)

    cmp_e027 = compare_paired(r_e027, r_base)
    cmp_e028 = compare_paired(r_e028, r_base)

    print("\n" + format_report("E027_Champ4_SurvV6_m2", "V41_Champ_m2", cmp_e027), flush=True)
    print("\n" + format_report("E028_Champ_Rot4Ply_m12", "V41_Champ_m2", cmp_e028), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e027_surv_v6_vs_base": cmp_e027,
        "e028_rot4ply_m12_vs_base": cmp_e028,
    }
    out_sum = V4_TRAIN / "e027_e028_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-027 + E-028 COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
