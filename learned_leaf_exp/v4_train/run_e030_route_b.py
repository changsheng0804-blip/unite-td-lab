"""E-030 (Route B): V4.1 Shared Pool + Cycle-Blast Oracle Harvest + V5 Representation Ceiling Showdown.

Zero-leakage:
  - Benchmark 1 uses existing fresh-seed teacher dataset e024_teacher_80g.bin (600001..600064 train / 600065..600080 holdout).
  - Benchmark 2 & V4.1 Shared Pool strictly split tune per SHARED_SAMPLING_PLAN.md:
      * Train half: 31001..31120 (120 games, 6 workers x 20g) -> e030_cycle_train_120g.bin
      * Probe half: 31141..31200 (60 games, 6 workers x 10g)  -> e030_cycle_probe_60g.bin + e030_v41_shared_pool_probe60g.jsonl
  - NEVER touches val (31201..31400) or report_sealed (41001..41300).
"""

from __future__ import annotations

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

V4_TRAIN = Path(__file__).resolve().parent
DATA_DIR = V4_TRAIN / "datasets"
TMP_DIR = DATA_DIR / "_tmp_e030"

HARVEST_BIN = V4_TRAIN / "e030_cycle_harvest"
BENCH_BIN = V4_TRAIN / "e030_v5_offline_bench"
INIT_MODEL = V4_TRAIN / "models" / "e024_distill" / "V41_Champ_merged_init.bin"
TEACHER_BIN = DATA_DIR / "e024_teacher_80g.bin"

TRAIN_BIN = DATA_DIR / "e030_cycle_train_120g.bin"
PROBE_BIN = DATA_DIR / "e030_cycle_probe_60g.bin"
PROBE_POOL = DATA_DIR / "e030_v41_shared_pool_probe60g.jsonl"


def compile_bins() -> None:
    print(f"[{time.strftime('%H:%M:%S')}] Compiling e030_cycle_harvest & e030_v5_offline_bench ...", flush=True)
    for src, dst in [(V4_TRAIN / "e030_cycle_harvest.c", HARVEST_BIN), (V4_TRAIN / "e030_v5_offline_bench.c", BENCH_BIN)]:
        subprocess.run(
            ["clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function",
             "-o", str(dst), str(src), "-lm"],
            check=True,
        )


def run_shard(seed_start: int, n_games: int, out_bin: Path, out_pool: Path | None) -> str:
    cmd = [
        str(HARVEST_BIN),
        "--model", str(INIT_MODEL),
        "--out-bin", str(out_bin),
        "--seed-start", str(seed_start),
        "--games", str(n_games),
        "--mode", "2",
    ]
    if out_pool is not None:
        cmd.extend(["--out-pool", str(out_pool)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def harvest_split(tag: str, seed0: int, total_games: int, n_workers: int, out_bin: Path, out_pool: Path | None) -> None:
    if out_bin.exists() and (out_pool is None or out_pool.exists()):
        print(f"[SKIP CACHED] {out_bin}", flush=True)
        return
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    per = total_games // n_workers
    tasks = []
    for w in range(n_workers):
        s = seed0 + w * per
        g = per if w < n_workers - 1 else (total_games - w * per)
        b = TMP_DIR / f"{tag}_w{w}.bin"
        p = (TMP_DIR / f"{tag}_w{w}.jsonl") if out_pool is not None else None
        tasks.append((s, g, b, p))

    t0 = time.perf_counter()
    print(f"[{time.strftime('%H:%M:%S')}] Harvesting {tag}: {total_games}g ({seed0}..{seed0+total_games-1}) on {n_workers} workers ...", flush=True)
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(run_shard, s, g, b, p) for (s, g, b, p) in tasks]
        for f in futs:
            print("  " + f.result(), flush=True)

    with out_bin.open("wb") as fout:
        for (_, _, b, _) in tasks:
            fout.write(b.read_bytes())
            b.unlink(missing_ok=True)
    if out_pool is not None:
        n_rows = 0
        with out_pool.open("w", encoding="utf-8") as fout:
            for (_, _, _, p) in tasks:
                assert p is not None
                txt = p.read_text(encoding="utf-8")
                n_rows += txt.count("\n")
                fout.write(txt)
                p.unlink(missing_ok=True)
        print(f"  Merged shared pool: {out_pool} ({n_rows} trigger states)", flush=True)
    print(f"  [{tag} DONE in {time.perf_counter() - t0:.1f}s] {out_bin} ({out_bin.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    compile_bins()

    # Harvest strict train/probe splits with locked V4.1 Champion
    harvest_split("train120", 31001, 120, 6, TRAIN_BIN, None)
    harvest_split("probe60", 31141, 60, 6, PROBE_BIN, PROBE_POOL)

    # Run Offline Showdown (Benchmark 1 + Benchmark 2)
    print(f"\n[{time.strftime('%H:%M:%S')}] Running E-030 Offline Showdown (Bench 1 + Bench 2) ...", flush=True)
    res = subprocess.run(
        [
            str(BENCH_BIN),
            "--teacher", str(TEACHER_BIN),
            "--init", str(INIT_MODEL),
            "--cyc-train", str(TRAIN_BIN),
            "--cyc-probe", str(PROBE_BIN),
        ],
        text=True,
        check=True,
    )
    print(f"\nE-030 ROUTE B COMPLETE in {(time.perf_counter() - t0) / 60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
