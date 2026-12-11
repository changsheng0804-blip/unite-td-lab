"""100-game unseen blind test (Seeds 1001..1100) for T2_Breath vs R3 Champion S03.
Uses dynamic subprocess pool (8 workers, 1-seed-per-task or small batch) to avoid straggler stalls.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"
R3_RAW_DIR = ROOT / "muse_ember_test" / "results" / "r3_raw"

CONFIGS = {
    "T2_Breath_10": {"connectivity_w": 1.0, "desc": "空间呼吸感 w=1.0（48局原版冠军）"},
    "T2_Breath_06": {"connectivity_w": 0.6, "desc": "空间呼吸感 w=0.6（温和版）"},
}


def run_worker(variant: str, seeds: list[int], out_file: Path) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from tradeoff_exp.policy import TradeoffPolicy, configure_tradeoff_engine

    cfg = CONFIGS[variant]
    configure_tradeoff_engine(
        pad_hygiene_w=1.0,
        tile5_funnel_w=1.0,
        star3_pen_scale=1.0,
        rim_fuel_w=1.0,
        endgame_4ply_empty=7,
        k3_full=6,
        k4_end=3,
        oxygen_strength=0.0,
        connectivity_w=cfg["connectivity_w"],
        risk_lambda=0.0,
        risk_alpha=0.25,
        risk_max_empty=25,
    )
    pol = TradeoffPolicy(search_mode=2, discount=0.90, name=variant)
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, record_history=False)
        blasts = 0
        while not eng.game_over and eng.turn < 4000:
            act = pol.select_action(eng)
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action {act}: {res.error_message}")
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts += 1
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        rows.append({
            "variant": variant,
            "seed": s,
            "score": int(eng.score),
            "turns": int(eng.turn),
            "blasts": int(blasts),
            "stranded_stars": int(stranded),
            "sec": round(time.perf_counter() - t0, 3),
        })
    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def load_s03_baseline() -> dict[int, dict]:
    by_seed = {}
    for f in sorted(R3_RAW_DIR.glob("s2_S03_*.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                by_seed[d["seed"]] = d
    assert len(by_seed) == 100, f"Expected 100 S03 seeds, got {len(by_seed)}"
    return by_seed


def run_variant_pool(variant: str, seeds: list[int], workers: int = 8, batch_size: int = 2) -> list[dict]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    batches = [seeds[i:i + batch_size] for i in range(0, len(seeds), batch_size)]
    pending = list(enumerate(batches))
    running: list[tuple[subprocess.Popen, Path]] = []
    done_files: list[Path] = []

    t0 = time.perf_counter()
    while pending or running:
        while pending and len(running) < workers:
            bidx, bseeds = pending.pop(0)
            tf = RESULTS_DIR / f"blind100_{variant}_b{bidx:02d}.jsonl"
            if tf.exists():
                lines = [ln for ln in tf.read_text().splitlines() if ln.strip()]
                if len(lines) == len(bseeds):
                    done_files.append(tf)
                    continue
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--variant", variant,
                "--seeds-json", json.dumps(bseeds),
                "--out", str(tf),
            ]
            running.append((subprocess.Popen(cmd), tf))

        time.sleep(0.5)
        still_running = []
        for proc, tf in running:
            rc = proc.poll()
            if rc is None:
                still_running.append((proc, tf))
            elif rc != 0:
                raise RuntimeError(f"Worker failed for {variant} ({tf.name}) with rc={rc}")
            else:
                done_files.append(tf)
        running = still_running

    rows = []
    for tf in done_files:
        for line in tf.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["seed"])
    assert len(rows) == len(seeds), f"Expected {len(seeds)} rows, got {len(rows)}"
    print(f"[{variant}] finished {len(rows)} games in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def report(variant: str, rows: list[dict], s03: dict[int, dict]) -> dict:
    scores = [r["score"] for r in rows]
    ss = sorted(scores)
    n = len(scores)
    mean = sum(scores) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / (n - 1))
    ci95 = 1.96 * sd / math.sqrt(n)
    p10 = ss[int(0.10 * (n - 1))]
    p25 = ss[int(0.25 * (n - 1))]
    p50 = int(statistics.median(scores))
    lt600 = sum(x < 600 for x in scores)
    ge3k = sum(x >= 3000 for x in scores)
    st3 = sum(r["stranded_stars"] >= 3 for r in rows)
    blasts = sum(r["blasts"] for r in rows) / n
    turns = sum(r["turns"] for r in rows) / n

    w = sum(r["score"] > s03[r["seed"]]["score"] for r in rows)
    l = sum(r["score"] < s03[r["seed"]]["score"] for r in rows)
    d = n - w - l
    diffs = [r["score"] - s03[r["seed"]]["score"] for r in rows]
    md = sum(diffs) / n
    sdd = math.sqrt(sum((x - md) ** 2 for x in diffs) / (n - 1))
    t_stat = md / (sdd / math.sqrt(n)) if sdd > 0 else 0.0
    rng = random.Random(42)
    boots = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(5000))

    summary = {
        "variant": variant,
        "mean": round(mean, 1),
        "ci95": round(ci95, 1),
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "max": max(scores),
        "lt600": lt600,
        "ge3k": ge3k,
        "stranded_ge3": st3,
        "avg_blasts": round(blasts, 2),
        "avg_turns": round(turns, 1),
        "vs_S03": f"{w}W/{l}L/{d}D",
        "diff_vs_S03": round(md, 1),
        "boot_ci95_diff": [round(boots[125], 1), round(boots[4875], 1)],
        "t_stat": round(t_stat, 2),
    }
    print(
        f"RESULT {variant}: mean={summary['mean']} (±{summary['ci95']}) | "
        f"P10/P25/P50={p10}/{p25}/{p50} | max={summary['max']} | "
        f"<600={lt600} | >=3k={ge3k} | st>=3={st3} | blasts={summary['avg_blasts']} | "
        f"vs S03: {summary['vs_S03']} ({summary['diff_vs_S03']:+.1f}, CI {summary['boot_ci95_diff']}, t={summary['t_stat']:+.2f})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", type=str)
    parser.add_argument("--seeds-json", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.worker:
        run_worker(args.variant, json.loads(args.seeds_json), Path(args.out))
        return

    s03 = load_s03_baseline()
    seeds = list(range(1001, 1101))
    all_out = {"seeds": [1001, 1100], "summaries": {}, "rows": {}}
    for v in ["T2_Breath_10", "T2_Breath_06"]:
        rows = run_variant_pool(v, seeds, workers=args.workers, batch_size=2)
        all_out["summaries"][v] = report(v, rows, s03)
        all_out["rows"][v] = rows

    out_path = RESULTS_DIR / "blind100_breath_summary.json"
    out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
