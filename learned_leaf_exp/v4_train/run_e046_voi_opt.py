"""E-046: VOI Optimal Stopping + Quiet-Fork Wide-Beam Search (Mode 21) on tune 200g.

Evaluates BOTH score AND compute/speed efficiency (wall_s, ms/turn, games/min)
against:
  - V4.1 Mode 2 baseline (3994.7, ~472.3s)
  - E-028 Mode 12 (4320.5)
  - E-042 Mode 20 (3994.8, ~1989s)

Uses the exact 4 separate V4.1 champion models + scales [1.25, 0.625, 1.0, 8.33]
so 4-model epistemic disagreement (voi_mdis) is active at root.
Zero-leakage: strictly `tune` (31001..31200).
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
V41_MODELS = [
    str(V4_TRAIN / "models" / "phase3b" / "V41_Score_g990_l70_s2_swa.bin"),
    str(V4_TRAIN / "models" / "phase3b" / "V41_Score_g995_l70_s2_swa.bin"),
    str(V4_TRAIN / "models" / "phase3b" / "V41_Score_g992_l75_s2_swa.bin"),
    str(V4_TRAIN / "models" / "phase3b" / "V41_Surv_g992_l60_s2_swa.bin"),
]
V41_SCALES = [1.25, 0.625, 1.0, 8.33]

BASE_M2_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"
BASE_M12_JSONL = V4_TRAIN / "evals" / "e027_e028" / "V41_Champ_Rot4Ply_m12_tune.jsonl"
EVALS_DIR = V4_TRAIN / "evals" / "e046"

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


def run_eval(label: str, search_mode: int, workers: int = 8) -> tuple[Path, float]:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    meta_json = EVALS_DIR / f"{label}.meta.json"
    if out_jsonl.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl, float(meta.get("wall_s", 0.0))
    t0 = time.perf_counter()
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps(V41_MODELS),
        "--slot-scales-json", json.dumps(V41_SCALES),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    rc = subprocess.run(cmd, check=False).returncode
    wall_s = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl, wall_s


def calc_speed(rows: list[dict], wall_s: float) -> dict:
    tot_turns = sum(int(r.get("turns", 0)) for r in rows)
    mean_score = sum(float(r.get("score", 0)) for r in rows) / max(1, len(rows))
    ms_per_turn_wall = (wall_s * 1000.0) / max(1, tot_turns)
    ms_per_turn_core = ms_per_turn_wall * 8.0
    return {
        "wall_s": round(wall_s, 1),
        "wall_min": round(wall_s / 60.0, 2),
        "total_turns": tot_turns,
        "ms_per_turn_8w": round(ms_per_turn_wall, 2),
        "ms_per_turn_1core": round(ms_per_turn_core, 2),
        "mean_score": round(mean_score, 1),
    }


def main() -> None:
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    compile_lib()

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-046: Mode 21 (VOI Optimal Stopping + Quiet Wide-Beam) on tune 200g ===", flush=True)
    p_m21, wall_s = run_eval("V41_Champ_VOI_m21_tune", search_mode=21, workers=8)

    r_m2 = load_jsonl(BASE_M2_JSONL)
    r_m12 = load_jsonl(BASE_M12_JSONL)
    r_m21 = load_jsonl(p_m21)

    cmp_vs_m2 = compare_paired(r_m21, r_m2)
    cmp_vs_m12 = compare_paired(r_m21, r_m12)
    spd = calc_speed(r_m21, wall_s)

    print("\n" + format_report("E046_VOI_m21", "V41_Champ_m2", cmp_vs_m2), flush=True)
    print("\n" + format_report("E046_VOI_m21", "E028_Rot4Ply_m12", cmp_vs_m12), flush=True)
    print(f"\nSPEED & COMPUTE: {json.dumps(spd)}", flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "speed": spd,
        "m21_vs_m2": cmp_vs_m2,
        "m21_vs_m12": cmp_vs_m12,
    }
    out_sum = V4_TRAIN / "e046_voi_opt_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"E-046 COMPLETE. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
