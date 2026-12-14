"""E-016: 2-Second Zero-Noise Tactical Micro-Bench Evaluator.

Usage:
  python3 learned_leaf_exp/v4_eval/eval_tactical_bench.py --label V3.1 --models-json '[...]' [--mode 2]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_EVAL_DIR = Path(__file__).resolve().parent
V4_TRAIN_DIR = ROOT / "learned_leaf_exp" / "v4_train"
DEFAULT_LIB = V4_TRAIN_DIR / "libtd_v4_1.dylib"
DEFAULT_BENCH = V4_EVAL_DIR / "tactical_bench_v1.json"
V3_FINAL_JSON = ROOT / "learned_leaf_exp" / "v3_multistage" / "v3_final.json"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from v4_eval import _resolve_model_paths, load_lib  # noqa: E402


def eval_models_on_bench(
    lib_path: Path, model_paths: list[str], bench_path: Path, search_mode: int = 2, gamma: float = 0.992
) -> dict:
    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    puzzles = bench["puzzles"]
    lib = load_lib(lib_path, _resolve_model_paths(model_paths), blend_mode=0, prune_m4=45.0, prune_m5=35.0)

    t0 = time.perf_counter()
    by_cat: dict[str, dict[str, int]] = {}
    tot_good = 0
    tot_bad = 0
    tot_n = len(puzzles)

    for pz in puzzles:
        cat = pz["category"]
        if cat not in by_cat:
            by_cat[cat] = {"n": 0, "good": 0, "bad": 0}
        by_cat[cat]["n"] += 1

        g_arr = (ctypes.c_int8 * 25)(*pz["grid"])
        t_arr = (ctypes.c_int32 * 25)(*pz["tags"])
        oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
        res_k = lib.td_select_action_v31(
            g_arr, t_arr, ctypes.c_int32(pz["next_tag"]), ctypes.c_int32(pz["empty_count"]),
            ctypes.c_int(pz["is_double"]), ctypes.c_int(pz["num1"]), ctypes.c_int(pz["num2"]),
            ctypes.c_int(pz["rerolls_left"]), ctypes.c_int(search_mode), ctypes.c_double(gamma),
            ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0), ctypes.c_int(9),
            ctypes.byref(oi1), ctypes.byref(oi2),
        )
        chosen = [int(res_k), int(oi1.value) if res_k != 2 else -1, int(oi2.value) if res_k == 1 else -1]
        if chosen in pz["good_actions"]:
            tot_good += 1
            by_cat[cat]["good"] += 1
        elif chosen in pz["bad_actions"]:
            tot_bad += 1
            by_cat[cat]["bad"] += 1

    dt = time.perf_counter() - t0
    return {
        "n": tot_n,
        "good": tot_good,
        "good_rate": round(100.0 * tot_good / max(1, tot_n), 1),
        "bad": tot_bad,
        "trap_avoid_rate": round(100.0 * (tot_n - tot_bad) / max(1, tot_n), 1),
        "sec": round(dt, 2),
        "by_cat": by_cat,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", type=str, default="V3.1")
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB)
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--models-json", type=str, default=None)
    ap.add_argument("--mode", type=int, default=2)
    args = ap.parse_args()

    if args.models_json:
        models = json.loads(args.models_json)
    else:
        v3_final = json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))
        models = v3_final["dev_champ"]["models"]

    res = eval_models_on_bench(args.lib, models, args.bench, search_mode=args.mode)
    cat_str = " | ".join(
        f"{k[:4]}:{v['good']}/{v['n']}(trap={v['bad']})" for k, v in res["by_cat"].items()
    )
    print(
        f"[{args.label:22s}] mode={args.mode} | good={res['good']:2d}/{res['n']} ({res['good_rate']:5.1f}%) "
        f"| avoid_trap={res['trap_avoid_rate']:5.1f}% (bad={res['bad']:2d}) | {res['sec']:.2f}s | {cat_str}"
    )


if __name__ == "__main__":
    main()
