"""E-046 Validation Confirmation: Mode 21 (VOI Optimal Stopping + Quiet Wide-Beam)
head-to-head vs Locked Champion V4.1 Mode 4 (5055.1, 47.4 min) on val (31201..31400, 200g).

Zero-leakage: strictly `val` (31201..31400). NEVER touches `report_sealed` (41001..41300).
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

CHAMP_VAL_M4_JSONL = V4_TRAIN / "evals" / "phase3b" / "V41_Hybrid31_ens4_gnorm_val_m4.jsonl"
CHAMP_VAL_M4_META = V4_TRAIN / "evals" / "phase3b" / "V41_Hybrid31_ens4_gnorm_val_m4.meta.json"
EVALS_DIR = V4_TRAIN / "evals" / "e046"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def calc_speed(rows: list[dict], wall_s: float) -> dict:
    tot_turns = sum(int(r.get("turns", 0)) for r in rows)
    mean_score = sum(float(r.get("score", 0)) for r in rows) / max(1, len(rows))
    ms_per_turn_8w = (wall_s * 1000.0) / max(1, tot_turns)
    return {
        "wall_s": round(wall_s, 1),
        "wall_min": round(wall_s / 60.0, 2),
        "total_turns": tot_turns,
        "ms_per_turn_8w": round(ms_per_turn_8w, 2),
        "ms_per_turn_1core": round(ms_per_turn_8w * 8.0, 2),
        "mean_score": round(mean_score, 1),
    }


def main() -> None:
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    label = "V41_Champ_VOI_m21_val"
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    meta_json = EVALS_DIR / f"{label}.meta.json"

    if out_jsonl.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        wall_s = float(meta.get("wall_sec", 0.0))
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
    else:
        t0 = time.perf_counter()
        cmd = [
            sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
            "--label", label, "--split", "val", "--out-dir", str(EVALS_DIR),
            "--lib", str(LIB_PATH),
            "--models-json", json.dumps(V41_MODELS),
            "--slot-scales-json", json.dumps(V41_SCALES),
            "--search-mode", "21", "--gamma", "0.992", "--rmax-emp", "9",
            "--workers", "8",
            "--r1", "50", "--r2", "80", "--r3", "120",
        ]
        rc = subprocess.run(cmd, check=False).returncode
        wall_s = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")

    r_m4 = load_jsonl(CHAMP_VAL_M4_JSONL)
    r_m21 = load_jsonl(out_jsonl)
    m4_meta = json.loads(CHAMP_VAL_M4_META.read_text(encoding="utf-8"))
    m4_wall_s = float(m4_meta.get("wall_sec", 2841.4))

    cmp_vs_m4 = compare_paired(r_m21, r_m4)
    spd_m21 = calc_speed(r_m21, wall_s)
    spd_m4 = calc_speed(r_m4, m4_wall_s)

    print("\n" + format_report("E046_VOI_m21_val", "V41_Champ_val_m4", cmp_vs_m4), flush=True)
    print(f"\nSPEED E046_m21_val: {json.dumps(spd_m21)}", flush=True)
    print(f"SPEED V41_m4_val  : {json.dumps(spd_m4)}", flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "speed_m21_val": spd_m21,
        "speed_m4_val": spd_m4,
        "m21_vs_m4_val": cmp_vs_m4,
    }
    out_sum = V4_TRAIN / "e046_voi_val_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"E-046 VAL COMPLETE. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
