"""Parallel ablation runner for tradeoff_exp (isolated from main engine)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP_DIR / "results"

VARIANTS = {
    "B0_S03": {
        "desc": "基线 S03（无取舍开关）",
        "oxygen_strength": 0.0,
        "connectivity_w": 0.0,
        "risk_lambda": 0.0,
        "risk_alpha": 0.25,
        "risk_max_empty": 25,
    },
    "T1_Oxygen": {
        "desc": "单开：氧气门控（低氧断腕弃蓝图）",
        "oxygen_strength": 0.85,
        "connectivity_w": 0.0,
        "risk_lambda": 0.0,
        "risk_alpha": 0.25,
        "risk_max_empty": 25,
    },
    "T2_Breath": {
        "desc": "单开：空间呼吸感（连通空地保活水）",
        "oxygen_strength": 0.0,
        "connectivity_w": 1.0,
        "risk_lambda": 0.0,
        "risk_alpha": 0.25,
        "risk_max_empty": 25,
    },
    "T3_CVaR": {
        "desc": "单开：搜索防倒霉（<=10格最差25%加权20%）",
        "oxygen_strength": 0.0,
        "connectivity_w": 0.0,
        "risk_lambda": 0.20,
        "risk_alpha": 0.25,
        "risk_max_empty": 10,
    },
    "T4_Combo": {
        "desc": "三合一：氧气门控 + 呼吸感 + 防倒霉",
        "oxygen_strength": 0.75,
        "connectivity_w": 0.8,
        "risk_lambda": 0.20,
        "risk_alpha": 0.25,
        "risk_max_empty": 10,
    },
}


def run_worker(variant_name: str, seeds: list[int], search_mode: int, out_file: Path) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from tradeoff_exp.policy import TradeoffPolicy, configure_tradeoff_engine

    cfg = VARIANTS[variant_name]
    configure_tradeoff_engine(
        pad_hygiene_w=1.0,
        tile5_funnel_w=1.0,
        star3_pen_scale=1.0,
        rim_fuel_w=1.0,
        endgame_4ply_empty=7,
        k3_full=6,
        k4_end=3,
        oxygen_strength=cfg["oxygen_strength"],
        connectivity_w=cfg["connectivity_w"],
        risk_lambda=cfg["risk_lambda"],
        risk_alpha=cfg["risk_alpha"],
        risk_max_empty=cfg["risk_max_empty"],
    )
    pol = TradeoffPolicy(search_mode=search_mode, discount=0.90, name=variant_name)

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
        elapsed = time.perf_counter() - t0
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        rows.append({
            "variant": variant_name,
            "seed": s,
            "score": int(eng.score),
            "turns": int(eng.turn),
            "blasts": int(blasts),
            "stranded_stars": int(stranded),
            "sec": round(elapsed, 3),
        })
    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def summarize(rows: list[dict], base_by_seed: dict[int, int] | None = None) -> dict:
    scores = [r["score"] for r in rows]
    scores_sorted = sorted(scores)
    n = len(scores)
    mean = sum(scores) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / max(1, n - 1))
    ci95 = 1.96 * sd / math.sqrt(n)
    p10 = scores_sorted[max(0, int(0.10 * (n - 1)))]
    p25 = scores_sorted[max(0, int(0.25 * (n - 1)))]
    p50 = int(statistics.median(scores))
    lt600 = sum(x < 600 for x in scores)
    ge3k = sum(x >= 3000 for x in scores)
    avg_blasts = sum(r["blasts"] for r in rows) / n
    avg_turns = sum(r["turns"] for r in rows) / n
    out = {
        "n": n,
        "mean": round(mean, 1),
        "ci95": round(ci95, 1),
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "max": max(scores),
        "lt600": lt600,
        "ge3k": ge3k,
        "avg_blasts": round(avg_blasts, 2),
        "avg_turns": round(avg_turns, 1),
    }
    if base_by_seed is not None:
        w = sum(r["score"] > base_by_seed[r["seed"]] for r in rows)
        l = sum(r["score"] < base_by_seed[r["seed"]] for r in rows)
        d = n - w - l
        diff = sum(r["score"] - base_by_seed[r["seed"]] for r in rows) / n
        out["vs_base"] = f"{w}W/{l}L/{d}D"
        out["diff"] = round(diff, 1)
    return out


def verify_bit_exact() -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    from tradeoff_exp.policy import TradeoffPolicy, configure_tradeoff_engine

    configure_c_engine(
        pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
        endgame_4ply_empty=7, k3_full=6, k4_end=3,
    )
    configure_tradeoff_engine()
    p_main = CExpectimaxPolicy(eval_mode=0, search_mode=1, discount=0.90)
    p_exp = TradeoffPolicy(search_mode=1, discount=0.90)
    for s in [1001, 1002, 1003]:
        e1 = UniteEngine(seed=s, record_history=False)
        while not e1.game_over:
            e1.step(p_main.select_action(e1))
        e2 = UniteEngine(seed=s, record_history=False)
        while not e2.game_over:
            e2.step(p_exp.select_action(e2))
        assert e1.score == e2.score and e1.turn == e2.turn, f"Mismatch on seed {s}: {e1.score} vs {e2.score}"
    print("[OK] Zero-overhead equivalence verified vs main S03 on Seeds 1001..1003!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", type=str)
    parser.add_argument("--seeds-json", type=str)
    parser.add_argument("--out", type=str)
    parser.add_argument("--start", type=int, default=501)
    parser.add_argument("--end", type=int, default=548)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--search-mode", type=int, default=2)
    parser.add_argument("--variants", type=str, default="B0_S03,T1_Oxygen,T2_Breath,T3_CVaR,T4_Combo")
    parser.add_argument("--tag", type=str, default="dev48")
    args = parser.parse_args()

    if args.worker:
        run_worker(args.variant, json.loads(args.seeds_json), args.search_mode, Path(args.out))
        return

    verify_bit_exact()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.start, args.end + 1))
    vlist = [v.strip() for v in args.variants.split(",") if v.strip()]

    all_rows: dict[str, list[dict]] = {}
    t_all = time.perf_counter()

    for v in vlist:
        t0 = time.perf_counter()
        chunks = [seeds[i::args.workers] for i in range(args.workers)]
        procs = []
        tmp_files = []
        for idx, ch in enumerate(chunks):
            if not ch:
                continue
            tf = RESULTS_DIR / f"{args.tag}_{v}_w{idx}.jsonl"
            tmp_files.append(tf)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--variant", v,
                "--seeds-json", json.dumps(ch),
                "--search-mode", str(args.search_mode),
                "--out", str(tf),
            ]
            procs.append(subprocess.Popen(cmd))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker failed for {v} with rc={rc}")
        rows = []
        for tf in tmp_files:
            for line in tf.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        rows.sort(key=lambda r: r["seed"])
        all_rows[v] = rows
        dt = time.perf_counter() - t0
        base_map = {r["seed"]: r["score"] for r in all_rows["B0_S03"]} if "B0_S03" in all_rows and v != "B0_S03" else None
        st = summarize(rows, base_map)
        print(
            f"[{v}] {dt:.1f}s | mean={st['mean']} (±{st['ci95']}) | "
            f"P10/P25/P50={st['p10']}/{st['p25']}/{st['p50']} | "
            f"<600={st['lt600']} | >=3k={st['ge3k']} | "
            f"vsB0={st.get('vs_base', '-')} ({st.get('diff', 0):+.1f})",
            flush=True,
        )

    summary_out = {
        "tag": args.tag,
        "seeds": [args.start, args.end],
        "search_mode": args.search_mode,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "summary": {},
        "rows": all_rows,
    }
    base_map = {r["seed"]: r["score"] for r in all_rows["B0_S03"]} if "B0_S03" in all_rows else None
    for v in vlist:
        summary_out["summary"][v] = summarize(all_rows[v], base_map if v != "B0_S03" else None)

    out_json = RESULTS_DIR / f"{args.tag}_summary.json"
    out_json.write_text(json.dumps(summary_out, indent=2, ensure_ascii=False))
    print(f"Saved summary to {out_json} (total {summary_out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
