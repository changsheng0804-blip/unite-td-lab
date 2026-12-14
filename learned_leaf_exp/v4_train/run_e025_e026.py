"""E-025 (Direction B: Rot-Aware CRN Rollout Tiebreaker) & E-026 (Direction A: Rot-Zone Endgame Replay TD).

Zero-leakage:
  - Baseline: cached V41_Champ_merged_init_tune_m2.jsonl (3994.7 ± 362.3 on tune 31001..31200).
  - E-026 replay starts mined from fresh seeds 700001..700160 (zero overlap with tune/val/sealed).
  - All evaluations strictly on `tune` (31001..31200, 200 games, gamma=0.992).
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
TRAIN_BIN = V4_TRAIN / "td_train_v4_2"
MINE_BIN = V4_TRAIN / "mine_rot_starts"

INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
BASE_JSONL = V4_TRAIN / "evals" / "e024_distill" / "V41_Champ_merged_init_tune_m2.jsonl"

OUT_MDIR = V4_TRAIN / "models" / "e026_rot_replay"
DATA_DIR = V4_TRAIN / "datasets"
EVALS_DIR = V4_TRAIN / "evals" / "e025_e026"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def compile_all() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Compiling libtd_v4_2.dylib, td_train_v4_2, mine_rot_starts ...", flush=True)
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-shared", "-fPIC", "-Wall", "-Wextra", "-Wno-unused-function",
         "-o", str(LIB_PATH), str(V4_TRAIN / "td_v4_2.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function", "-DTD_STANDALONE",
         "-o", str(TRAIN_BIN), str(V4_TRAIN / "td_v4_2.c"), "-lm"],
        check=True,
    )
    subprocess.run(
        ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function",
         "-o", str(MINE_BIN), str(V4_TRAIN / "mine_rot_starts.c"), "-lm"],
        check=True,
    )


def run_tune_eval(label: str, model_path: Path, search_mode: int, workers: int = 8) -> Path:
    out_jsonl = EVALS_DIR / f"{label}.jsonl"
    if out_jsonl.exists():
        print(f"[SKIP CACHED] {out_jsonl}", flush=True)
        return out_jsonl
    cmd = [
        sys.executable, "-u", str(V4_EVAL_DIR / "v4_eval.py"),
        "--label", label, "--split", "tune", "--out-dir", str(EVALS_DIR),
        "--lib", str(LIB_PATH), "--models-json", json.dumps([str(model_path)]),
        "--search-mode", str(search_mode), "--gamma", "0.992", "--rmax-emp", "9",
        "--workers", str(workers),
        "--r1", "50", "--r2", "80", "--r3", "120",
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
    return out_jsonl


def mine_rot_bank() -> Path:
    bank_path = DATA_DIR / "e026_rot_starts_160g.bin"
    if bank_path.exists():
        print(f"[SKIP CACHED] {bank_path} ({bank_path.stat().st_size} bytes)", flush=True)
        return bank_path
    t0 = time.perf_counter()
    n_workers = 8
    per_w = 20
    seed_base = 700001
    procs = []
    parts = []
    print(f"[{time.strftime('%H:%M:%S')}] Mining rot-zone starts (empty 6..12) from 160 fresh Mode 2 games (700001..700160) ...", flush=True)
    for w in range(n_workers):
        s0 = seed_base + w * per_w
        s1 = s0 + per_w - 1
        part = DATA_DIR / f"e026_rot_part_{w}.bin"
        parts.append(part)
        procs.append(subprocess.Popen([
            str(MINE_BIN), "--model", str(INIT_MODEL), "--out", str(part),
            "--seed-start", str(s0), "--seed-end", str(s1), "--gamma", "0.992", "--subsample", "3",
        ]))
    for w, p in enumerate(procs):
        if p.wait() != 0:
            raise RuntimeError(f"Miner worker {w} failed")
    with bank_path.open("wb") as fout:
        for part in parts:
            fout.write(part.read_bytes())
            part.unlink(missing_ok=True)
    n_states = bank_path.stat().st_size // 140
    print(f"[{time.strftime('%H:%M:%S')}] Mined ~{n_states} rot-zone starts in {time.perf_counter()-t0:.1f}s -> {bank_path}", flush=True)
    return bank_path


def train_rot_replay(bank_path: Path) -> Path:
    swa_model = OUT_MDIR / "V42_RotReplay_150k_swa.bin"
    best_model = OUT_MDIR / "V42_RotReplay_150k_best.bin"
    if swa_model.exists():
        print(f"[SKIP CACHED] {swa_model}", flush=True)
        return swa_model
    print(f"\n[{time.strftime('%H:%M:%S')}] === E-026 (Direction A): Training 150k Rot-Replay Mixed TD (50% rot starts / 50% full games) ===", flush=True)
    cmd = [
        str(TRAIN_BIN),
        "--init", str(INIT_MODEL),
        "--feat-mode", "1",
        "--reward-mode", "0",
        "--r-mode", "1",
        "--games", "150000",
        "--lr", "0.006", "--lr-end", "0.0008",
        "--gamma", "0.992", "--eval-gamma", "0.992",
        "--lambda", "0.70",
        "--eps", "0.03", "--eps-end", "0.005",
        "--fast-rr-until", "150000",
        "--replay-bank", str(bank_path),
        "--replay-prob", "0.50",
        "--swa-start", "0.70", "--swa-every", "1000",
        "--eval-every", "50000", "--eval-games", "80", "--eval-mode", "1",
        "--seed", "2026026",
        "--out", str(best_model),
        "--swa-out", str(swa_model),
    ]
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise RuntimeError(f"E-026 training failed (rc={rc})")
    return swa_model


def main() -> None:
    t0 = time.perf_counter()
    OUT_MDIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EVALS_DIR.mkdir(parents=True, exist_ok=True)

    compile_all()

    # --- Direction B (E-025): Rot-Aware CRN Rollout Tiebreaker (search_mode=10) ---
    print(f"\n[{time.strftime('%H:%M:%S')}] === E-025 (Direction B): tune 200g Mode 10 (Rot-Zone CRN Rollout Tiebreaker) ===", flush=True)
    p_e025 = run_tune_eval("V41_Champ_RotRollout_m10_tune", INIT_MODEL, search_mode=10, workers=8)

    # --- Direction A (E-026): Mine Rot Starts -> 150k Rot-Replay TD -> tune 200g Mode 2 ---
    bank_path = mine_rot_bank()
    swa_model = train_rot_replay(bank_path)
    print(f"\n[{time.strftime('%H:%M:%S')}] === E-026 (Direction A): tune 200g Mode 2 (Rot-Replay 150k SWA) ===", flush=True)
    p_e026 = run_tune_eval("V42_RotReplay_150k_swa_tune_m2", swa_model, search_mode=2, workers=8)

    # --- Paired Comparisons against cached V4.1 Champ Mode 2 baseline ---
    r_base = load_jsonl(BASE_JSONL)
    r_e025 = load_jsonl(p_e025)
    r_e026 = load_jsonl(p_e026)

    cmp_e025 = compare_paired(r_e025, r_base)
    cmp_e026 = compare_paired(r_e026, r_base)

    print("\n" + format_report("E025_RotRollout_m10", "V41_Champ_m2", cmp_e025), flush=True)
    print("\n" + format_report("E026_RotReplay_m2", "V41_Champ_m2", cmp_e026), flush=True)

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_min": round((time.perf_counter() - t0) / 60.0, 2),
        "e025_rot_rollout_vs_base": cmp_e025,
        "e026_rot_replay_vs_base": cmp_e026,
    }
    out_sum = V4_TRAIN / "e025_e026_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nE-025 + E-026 COMPLETE in {summary['total_min']} min. Saved: {out_sum}", flush=True)


if __name__ == "__main__":
    main()
