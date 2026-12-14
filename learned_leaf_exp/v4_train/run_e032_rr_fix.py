"""E-032: Reroll Threshold Inversion Fix & Discipline on Locked V4.1 Champion (tune 200g Mode 2).

Background:
  V4.1 trace anatomy revealed that (r1=50, r2=80, r3=120) was INVERTED in td_v4_1.c / td_v4_2.c:
    rerolls_left == 3 used r3=120 (strict -> lasted 259.1 turns)
    rerolls_left == 2 used r2=80  (looser -> lasted 44.7 turns)
    rerolls_left == 1 used r1=50  (loosest -> lasted 31.8 turns, 66.5% dumped at empty 6..9!)

Zero-leakage controlled ablation on tune (31001..31200, 200g Mode 2) vs V41_Champ_merged_init_tune_m2 (3994.7):
  - E-032A (Pure Inversion Fix):     r3=80,  r2=120, r1=180, rmax_emp=9
  - E-032B (Strict Bottom-Line):     r3=120, r2=160, r1=220, rmax_emp=6
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"

LIB_PATH = V4_TRAIN / "libtd_v4_2.dylib"
INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
BASE_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"
EVALS_DIR = V4_TRAIN / "evals" / "e032"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def run_eval(label: str, r1: float, r2: float, r3: float, rmax_emp: int, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(INIT_MODEL)]),
        "--search-mode", "2", "--gamma", "0.992",
        "--r1", str(r1), "--r2", str(r2), "--r3", str(r3),
        "--rmax-emp", str(rmax_emp),
        "--workers", str(workers),
        "--trace",
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def analyze_trace(trace_path: Path) -> dict:
    if not trace_path.exists():
        return {}
    turns_by_rr = defaultdict(int)
    deaths_by_rr = defaultdict(int)
    rr_ge6 = 0
    rr_tot = 0
    last_rr_by_seed = {}
    with trace_path.open() as f:
        for line in f:
            r = json.loads(line)
            rr = r["rerolls_left"]
            last_rr_by_seed[r["seed"]] = rr
            if r["action"] == "reroll":
                rr_tot += 1
                if r["empty"] >= 6:
                    rr_ge6 += 1
            else:
                turns_by_rr[rr] += 1
    for rr in last_rr_by_seed.values():
        deaths_by_rr[rr] += 1
    n = max(1, len(last_rr_by_seed))
    return {
        "n_games": n,
        "turns_per_game_by_rr": {str(k): round(turns_by_rr[k] / n, 1) for k in (3, 2, 1, 0)},
        "deaths_by_rr": {str(k): deaths_by_rr[k] for k in (3, 2, 1, 0)},
        "rr_spent_total": rr_tot,
        "rr_spent_empty_ge6": rr_ge6,
        "rr_spent_empty_ge6_pct": round(100.0 * rr_ge6 / max(1, rr_tot), 1),
    }


def main() -> None:
    t0 = time.perf_counter()
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] === E-032A: Pure Inversion Fix (r3=80, r2=120, r1=180, rmax=9) ===", flush=True)
    p_a = run_eval("V41_Champ_RRfix_80_120_180_e9_tune_m2", r1=180, r2=120, r3=80, rmax_emp=9, workers=8)

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-032B: Strict Bottom-Line (r3=120, r2=160, r1=220, rmax=6) ===", flush=True)
    p_b = run_eval("V41_Champ_RRfix_120_160_220_e6_tune_m2", r1=220, r2=160, r3=120, rmax_emp=6, workers=8)

    r_base = load_jsonl(BASE_JSONL)
    cmp_a = compare_paired(load_jsonl(p_a), r_base)
    cmp_b = compare_paired(load_jsonl(p_b), r_base)

    print("\n" + format_report("E032A_RRfix_80_120_180_e9", "V41_Champ_m2", cmp_a), flush=True)
    print("\n" + format_report("E032B_RRfix_120_160_220_e6", "V41_Champ_m2", cmp_b), flush=True)

    tr_a = analyze_trace(EVALS_DIR / "V41_Champ_RRfix_80_120_180_e9_tune_m2.trace.jsonl")
    tr_b = analyze_trace(EVALS_DIR / "V41_Champ_RRfix_120_160_220_e6_tune_m2.trace.jsonl")
    print("\n=== TRACE REROLL BREAKDOWN ===", flush=True)
    print("E-032A:", json.dumps(tr_a), flush=True)
    print("E-032B:", json.dumps(tr_b), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e032a_vs_v41": cmp_a,
        "e032b_vs_v41": cmp_b,
        "e032a_trace": tr_a,
        "e032b_trace": tr_b,
    }
    out_sum = V4_TRAIN / "e032_rr_fix_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-032 COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
