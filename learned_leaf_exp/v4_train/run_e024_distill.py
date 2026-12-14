"""E-024: Rot-Zone Deep-Search Value Distillation (Harvest -> Proximal Train -> tune Mode 2 A/B).

Zero-leakage:
  - Teacher harvest uses fresh seeds 600001..600080 (train 600001..600064, holdout 600065..600080).
  - Controlled A/B runs ONLY on `tune` (31001..31200, 200 games Mode 2, gamma=0.992, fixed C0).
  - NEVER touches `val` (31201..31400) or `report_sealed` (41001..41300).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
MDIR = V4_TRAIN / "models" / "phase3b"
OUT_MDIR = V4_TRAIN / "models" / "e024_distill"
DATA_DIR = V4_TRAIN / "datasets"
EVALS_DIR = V4_TRAIN / "evals" / "e024_distill"
LIB_PATH = V4_TRAIN / "libtd_v4_2.dylib"

HARVEST_BIN = V4_TRAIN / "distill_harvest"
TRAIN_BIN = V4_TRAIN / "distill_train"

M_SC990 = str(MDIR / "V41_Score_g990_l70_s2_swa.bin")
M_SC995 = str(MDIR / "V41_Score_g995_l70_s2_swa.bin")
M_SC992 = str(MDIR / "V41_Score_g992_l75_s2_swa.bin")
M_SV992 = str(MDIR / "V41_Surv_g992_l60_s2_swa.bin")

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def run_tune_m2(label: str, model_path: Path, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(model_path)]),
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
    OUT_MDIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compile harvester & trainer
    print(f"[{time.strftime('%H:%M:%S')}] Compiling distill_harvest.c & distill_train.c ...", flush=True)
    for src, dst in [("distill_harvest.c", HARVEST_BIN), ("distill_train.c", TRAIN_BIN)]:
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function",
             "-o", str(dst), str(V4_TRAIN / src), "-lm"],
            check=True,
        )

    # 2. Export exact undistilled V4.1 Champion merged weights
    init_bin = OUT_MDIR / "V41_Champ_merged_init.bin"
    model_args = [
        "--model", M_SC990, "1.25",
        "--model", M_SC995, "0.625",
        "--model", M_SC992, "1.0",
        "--model", M_SV992, "8.33",
    ]
    subprocess.run(
        [str(HARVEST_BIN), "--seed-start", "1", "--seed-end", "0", "--gamma", "0.992",
         "--save-init", str(init_bin), *model_args],
        check=True,
    )

    # 3. Harvest 80 fresh games (600001..600080) across 8 workers
    merged_data = DATA_DIR / "e024_teacher_80g.bin"
    if not merged_data.exists():
        n_workers = 8
        per_w = 10
        seed_base = 600001
        procs = []
        parts = []
        print(f"[{time.strftime('%H:%M:%S')}] Harvesting 80 fresh Mode 2 games (600001..600080) on {n_workers} workers ...", flush=True)
        for w in range(n_workers):
            s0 = seed_base + w * per_w
            s1 = s0 + per_w - 1
            part = DATA_DIR / f"e024_part_{w}.bin"
            parts.append(part)
            cmd = [
                str(HARVEST_BIN),
                "--seed-start", str(s0),
                "--seed-end", str(s1),
                "--gamma", "0.992",
                "--out", str(part),
                *model_args,
            ]
            procs.append(subprocess.Popen(cmd))
        for w, p in enumerate(procs):
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Harvester worker {w} failed (rc={rc})")
        with merged_data.open("wb") as fout:
            for part in parts:
                fout.write(part.read_bytes())
                part.unlink(missing_ok=True)
        print(f"[{time.strftime('%H:%M:%S')}] Harvest complete in {time.perf_counter()-t0:.1f}s -> {merged_data} ({merged_data.stat().st_size} bytes)", flush=True)
    else:
        print(f"[SKIP CACHED] {merged_data}", flush=True)

    # 4. Train 2 anchored distillation profiles and pick best by holdout rot-zone RMSE
    profiles = [
        ("gentle", "0.015", "0.003", "6"),
        ("moderate", "0.035", "0.001", "8"),
    ]
    train_reports = {}
    best_prof = None
    best_va_rot = 1e18

    for name, lr, reg, epochs in profiles:
        out_m = OUT_MDIR / f"V42_Distill_{name}.bin"
        print(f"\n[{time.strftime('%H:%M:%S')}] --- Training profile '{name}' (lr={lr}, reg={reg}, ep={epochs}) ---", flush=True)
        res = subprocess.run(
            [str(TRAIN_BIN),
             "--init", str(init_bin),
             "--data", str(merged_data),
             "--out", str(out_m),
             "--lr", lr, "--reg", reg, "--rot-w", "1.5",
             "--epochs", epochs, "--val-seed-from", "600065"],
            capture_output=True, text=True, check=True,
        )
        print(res.stdout, flush=True)
        train_reports[name] = res.stdout.strip().splitlines()
        # Parse best VA rot RMSE from *BEST* line
        va_rots = [float(m.group(1)) for m in re.finditer(r"VA rmse=[0-9.]+\(rot=([0-9.]+)\)", res.stdout)]
        if va_rots and min(va_rots) < best_va_rot:
            best_va_rot = min(va_rots)
            best_prof = (name, out_m)

    assert best_prof is not None
    best_name, best_model = best_prof
    print(f"\n[{time.strftime('%H:%M:%S')}] Selected best holdout profile: '{best_name}' (VA rot RMSE={best_va_rot:.2f}) -> {best_model.name}", flush=True)

    # 5. Strictly controlled single-variable A/B on `tune` (200g Mode 2)
    print(f"\n[{time.strftime('%H:%M:%S')}] === START TUNE 200g Mode 2 A/B: Distilled ({best_name}) vs Undistilled V4.1 Champ ===", flush=True)
    p_init = run_tune_m2("V41_Champ_merged_init_tune_m2", init_bin, workers=8)
    p_dist = run_tune_m2(f"V42_Distill_{best_name}_tune_m2", best_model, workers=8)

    r_init = load_jsonl(p_init)
    r_dist = load_jsonl(p_dist)
    cmp = compare_paired(r_dist, r_init)
    print("\n" + format_report(f"V42_Distill_{best_name}", "V41_Champ_init", cmp), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "selected_profile": best_name,
        "best_va_rot_rmse": best_va_rot,
        "train_reports": train_reports,
        "distill_vs_init_tune_m2": cmp,
    }
    out_sum = V4_TRAIN / "e024_distill_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-024 COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
