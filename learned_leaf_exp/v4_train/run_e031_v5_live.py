"""E-031: V5 Fast+Slow Dual-Brain Live Combat Test on tune 200g Mode 2.

Zero-leakage:
  - Trains 2 tiny 18k-param 5x5 D4-symmetric spatial ConvNets (~25s total in Pure C):
      1) v5_cycle_oracle_board.bin : Pure-board Single-Cycle P(Blast before Death | s) (trained on tune train half 31001..31120)
      2) v5_resid_value.bin        : Residual Deep-Search Value v_teacher - v_init (trained on fresh 600001..600064)
  - Plugs each into locked V4.1 Champion (V41_Champ_merged_init.bin) via Top-6 reranking on tune 200g Mode 2:
      * Arm A (search_mode=15): Cycle-Blast Oracle Top-6 Reranker (empty <= 12)
      * Arm B (search_mode=16): Residual Value 5x5 ConvNet Top-6 Reranker
  - Paired comparison vs cached V41_Champ_merged_init_tune_m2.jsonl (3994.7 ± 362.3).
  - NEVER touches val (31201..31400) or report_sealed (41001..41300).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"

LIB_PATH = V4_TRAIN / "libtd_v4_2.dylib"
TRAIN_BIN = V4_TRAIN / "e031_train_v5_nets"
INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
BASE_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"

DATA_DIR = V4_TRAIN / "datasets"
OUT_MDIR = V4_TRAIN / "models" / "e031_v5"
EVALS_DIR = V4_TRAIN / "evals" / "e031"

NET_CYCLE = OUT_MDIR / "v5_cycle_oracle_board.bin"
NET_RESID = OUT_MDIR / "v5_resid_value.bin"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def compile_all() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Compiling libtd_v4_2.dylib & e031_train_v5_nets ...", flush=True)
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-shared", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-function",
         "-o", str(LIB_PATH), str(V4_TRAIN / "td_v4_2.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function",
         "-o", str(TRAIN_BIN), str(V4_TRAIN / "e031_train_v5_nets.c"), "-lm"],
        check=True,
    )


def run_eval(label: str, search_mode: int, net_path: Path, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    env = os.environ.copy()
    env["UNITE_V5_NET_PATH"] = str(net_path)
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH),
        "--models-json", json.dumps([str(INIT_MODEL)]),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    rc = subprocess.run(cmd, env=env, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def main() -> None:
    t0 = time.perf_counter()
    OUT_MDIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)
    compile_all()

    if not NET_CYCLE.exists() or not NET_RESID.exists():
        print(f"\n[{time.strftime('%H:%M:%S')}] Training V5 Tiny 5x5 Spatial Nets ...", flush=True)
        subprocess.run(
            [
                str(TRAIN_BIN),
                str(DATA_DIR / "e030_cycle_train_120g.bin"),
                str(DATA_DIR / "e030_cycle_probe_60g.bin"),
                str(DATA_DIR / "e024_teacher_80g.bin"),
                str(NET_CYCLE),
                str(NET_RESID),
            ],
            check=True,
        )

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-031A: V4.1 Champ + V5 Cycle-Blast Oracle Top-6 Reranker (tune 200g) ===", flush=True)
    p_a = run_eval("V5_DualBrain_CycleOracle_m15_tune", search_mode=15, net_path=NET_CYCLE, workers=8)

    print(f"\n[{time.strftime('%H:%M:%S')}] === E-031B: V4.1 Champ + V5 Residual Value 5x5 Net Top-6 Reranker (tune 200g) ===", flush=True)
    p_b = run_eval("V5_DualBrain_ResidValue_m16_tune", search_mode=16, net_path=NET_RESID, workers=8)

    r_base = load_jsonl(BASE_JSONL)
    cmp_a = compare_paired(load_jsonl(p_a), r_base)
    cmp_b = compare_paired(load_jsonl(p_b), r_base)

    print("\n" + format_report("E031A_CycleOracle_m15", "V41_Champ_m2", cmp_a), flush=True)
    print("\n" + format_report("E031B_ResidValue_m16", "V41_Champ_m2", cmp_b), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e031a_cycle_oracle_vs_v41": cmp_a,
        "e031b_resid_value_vs_v41": cmp_b,
    }
    out_sum = V4_TRAIN / "e031_v5_live_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-031 LIVE DUAL-BRAIN TEST COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
