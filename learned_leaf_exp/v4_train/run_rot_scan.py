"""E-023: Rollback Counterfactual Rot-Origin Scan & Structural Audit (80 fresh games, seeds 500001..500080).

Zero-leakage: uses ONLY fresh seeds 500001..500080 (never touches tune/val/report_sealed).
1. Compiles rot_scanner.c cleanly.
2. Runs 8 parallel workers with V4.1 Champion (Mode 2) + 24 CRN 1-ply rollouts per candidate branch
   at rollback offsets k in {3, 6, 10, 15, 20, 25, 30, 40, 50} turns before death.
3. Prints the exact Rot Curve by offset k AND runs a paired structural comparison of
   `grid_best` vs `grid_played` on true Rot-Origin Pivots (same pre-move board & piece!).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN = Path(__file__).resolve().parent
MDIR = V4_TRAIN / "models" / "phase3b"
OUT_DIR = V4_TRAIN / "datasets"
BIN = V4_TRAIN / "rot_scanner"
SRC = V4_TRAIN / "rot_scanner.c"

M_SC990 = str(MDIR / "V41_Score_g990_l70_s2_swa.bin")
M_SC995 = str(MDIR / "V41_Score_g995_l70_s2_swa.bin")
M_SC992 = str(MDIR / "V41_Score_g992_l75_s2_swa.bin")
M_SV992 = str(MDIR / "V41_Surv_g992_l60_s2_swa.bin")

NB4 = []
for _y in range(5):
    for _x in range(5):
        _nb = []
        if _x > 0: _nb.append(_y * 5 + _x - 1)
        if _x < 4: _nb.append(_y * 5 + _x + 1)
        if _y > 0: _nb.append((_y - 1) * 5 + _x)
        if _y < 4: _nb.append((_y + 1) * 5 + _x)
        NB4.append(_nb)

EDGES = []
for _y in range(5):
    for _x in range(5):
        _i = _y * 5 + _x
        if _x < 4: EDGES.append((_i, _i + 1))
        if _y < 4: EDGES.append((_i, _i + 5))


def board_features(g: list[int]) -> dict[str, float]:
    empty = sum(1 for v in g if v == 0)
    stars = [i for i, v in enumerate(g) if v == 7]
    n_stars = len(stars)
    n_high = sum(1 for v in g if v in (5, 6))
    n_low = sum(1 for v in g if v in (1, 2))
    n_mid = sum(1 for v in g if v in (3, 4))

    adj_emp = 0
    same_edges = 0
    diff1_edges = 0
    clash_edges = 0
    six_adj_star = 0
    star_edges = 0
    for a, b in EDGES:
        va, vb = g[a], g[b]
        if va == 0 and vb == 0:
            adj_emp += 1
        elif va > 0 and vb > 0:
            if va == vb:
                same_edges += 1
                if va == 7:
                    star_edges += 1
            elif abs(va - vb) == 1:
                diff1_edges += 1
                if (va == 6 and vb == 7) or (va == 7 and vb == 6):
                    six_adj_star += 1
            elif abs(va - vb) >= 3:
                clash_edges += 1

    # Connected components for all non-empty cells
    seen = [False] * 25
    cell_comp = [-1] * 25
    comp_val = []
    comp_sz = []
    open_same_pairs = 0
    closed_same_pairs = 0
    iso_singletons = 0
    iso_high_singletons = 0
    star_comps = 0
    iso_stars = 0

    for i in range(25):
        if g[i] == 0 or seen[i]:
            continue
        val = g[i]
        cid = len(comp_val)
        q = [i]
        seen[i] = True
        has_emp_nb = False
        has_diff1_nb = False
        for cur in q:
            cell_comp[cur] = cid
            for nb in NB4[cur]:
                nv = g[nb]
                if nv == 0:
                    has_emp_nb = True
                elif nv == val and not seen[nb]:
                    seen[nb] = True
                    q.append(nb)
                elif nv > 0 and abs(nv - val) == 1:
                    has_diff1_nb = True
        sz = len(q)
        comp_val.append(val)
        comp_sz.append(sz)
        if val == 7:
            star_comps += 1
            if sz == 1:
                iso_stars += 1
        else:
            if sz >= 2:
                if has_emp_nb:
                    open_same_pairs += 1
                else:
                    closed_same_pairs += 1
            else:
                if not has_emp_nb:
                    iso_singletons += 1
                if val >= 5 and not has_diff1_nb:
                    iso_high_singletons += 1

    # 1-step chain & blast coverage
    chain_vals = set()
    blast_ready = 0
    merge_vals = set()
    for e in range(25):
        if g[e] != 0:
            continue
        adj_sz = defaultdict(int)
        seen_c = set()
        for nb in NB4[e]:
            if g[nb] == 0:
                continue
            cid = cell_comp[nb]
            if cid not in seen_c:
                seen_c.add(cid)
                adj_sz[g[nb]] += comp_sz[cid]
        for v in range(1, 7):
            if adj_sz[v] >= 2:
                merge_vals.add(v)
                if adj_sz[v + 1] >= 2:
                    if v == 6:
                        blast_ready = 1
                    else:
                        chain_vals.add(v)

    # Trapped cells (non-empty cell with 0 empty neighbors) & empty degrees
    trapped_cells = 0
    for i in range(25):
        if g[i] > 0 and all(g[nb] != 0 for nb in NB4[i]):
            trapped_cells += 1

    # Min star distance
    min_sdist = 0
    if n_stars >= 2:
        min_sdist = min(
            abs(a % 5 - b % 5) + abs(a // 5 - b // 5)
            for idx, a in enumerate(stars) for b in stars[idx + 1:]
        )

    # Star-to-center distance (avg Manhattan to center 12)
    star_center_dist = (
        sum(abs(s % 5 - 2) + abs(s // 5 - 2) for s in stars) / n_stars if n_stars > 0 else 0.0
    )

    # Center 3x3 fullness & empty in center 3x3
    center_idxs = [6, 7, 8, 11, 12, 13, 16, 17, 18]
    center_empty = sum(1 for i in center_idxs if g[i] == 0)
    center_high = sum(1 for i in center_idxs if g[i] >= 5)

    # Sum of values (board weight / congestion)
    val_sum = sum(g)
    # Number of distinct open-pair values (1..6 coverage)
    return {
        "empty": float(empty),
        "adj_emp": float(adj_emp),
        "n_stars": float(n_stars),
        "star_comps": float(star_comps),
        "iso_stars": float(iso_stars),
        "min_sdist": float(min_sdist),
        "star_center_dist": float(star_center_dist),
        "n_high_56": float(n_high),
        "n_mid_34": float(n_mid),
        "n_low_12": float(n_low),
        "val_sum": float(val_sum),
        "same_edges": float(same_edges),
        "diff1_edges": float(diff1_edges),
        "clash_edges_ge3": float(clash_edges),
        "six_adj_star": float(six_adj_star),
        "star_edges": float(star_edges),
        "open_same_pairs": float(open_same_pairs),
        "closed_same_pairs": float(closed_same_pairs),
        "merge_cov_1to6": float(len(merge_vals)),
        "cov_chain_num": float(len(chain_vals)),
        "star_blast_ready": float(blast_ready),
        "cov_chain_all": float(len(chain_vals) + blast_ready),
        "iso_singletons_no_emp": float(iso_singletons),
        "iso_high_no_diff1": float(iso_high_singletons),
        "trapped_cells": float(trapped_cells),
        "center_empty": float(center_empty),
        "center_high": float(center_high),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compile rot_scanner
    compile_cmd = [
        "clang", "-O3", "-mcpu=native", "-Wall", "-Wextra", "-Wno-unused-function",
        "-o", str(BIN), str(SRC), "-lm"
    ]
    print(f"[{time.strftime('%H:%M:%S')}] Compiling rot_scanner.c ...", flush=True)
    subprocess.run(compile_cmd, check=True)

    # 2. Launch 8 workers across seeds 500001..500080 (10 games each)
    n_workers = 8
    total_games = 80
    seed_base = 500001
    per_w = total_games // n_workers
    merged = OUT_DIR / "e023_rot_rollback_80g.jsonl"

    if not merged.exists():
        procs = []
        parts = []
        print(f"[{time.strftime('%H:%M:%S')}] Launching {n_workers} workers ({total_games} fresh Mode 2 games, seeds {seed_base}..{seed_base+total_games-1}) ...", flush=True)
        for w in range(n_workers):
            s0 = seed_base + w * per_w
            s1 = s0 + per_w - 1
            part = OUT_DIR / f"e023_part_{w}.jsonl"
            parts.append(part)
            cmd = [
                str(BIN),
                "--seed-start", str(s0),
                "--seed-end", str(s1),
                "--mode", "2",
                "--rollouts", "24",
                "--horizon", "60",
                "--gamma", "0.992",
                "--out", str(part),
                "--model", M_SC990, "1.25",
                "--model", M_SC995, "0.625",
                "--model", M_SC992, "1.0",
                "--model", M_SV992, "8.33",
            ]
            procs.append(subprocess.Popen(cmd))
        for w, p in enumerate(procs):
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {w} failed with rc={rc}")
        with merged.open("w", encoding="utf-8") as fout:
            for part in parts:
                fout.write(part.read_text(encoding="utf-8"))
                part.unlink(missing_ok=True)
        print(f"[{time.strftime('%H:%M:%S')}] Scan complete in {time.perf_counter()-t0:.1f}s -> {merged}", flush=True)
    else:
        print(f"[SKIP CACHED] {merged}", flush=True)

    rows = [json.loads(ln) for ln in merged.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seeds_seen = sorted({r["seed"] for r in rows})
    scores_by_seed = {r["seed"]: r["final_score"] for r in rows}
    turns_by_seed = {r["seed"]: r["death_turn"] for r in rows}
    print(f"\nLoaded {len(rows)} rollback checkpoints across {len(seeds_seen)} games "
          f"(mean score={sum(scores_by_seed.values())/len(scores_by_seed):.1f}, "
          f"mean death_turn={sum(turns_by_seed.values())/len(turns_by_seed):.1f})")

    # 3. Print Rot Curve by offset k
    by_k = defaultdict(list)
    for r in rows:
        by_k[r["k"]].append(r)

    print("\n=== ROT CURVE BY ROLLBACK OFFSET k (turns before death) ===")
    print(f"{'k':>4} | {'n':>3} | {'emp':>5} | {'rr':>4} | {'bestS30':>7} | {'playS30':>7} | {'wrstS30':>7} | "
          f"{'sprdS30':>7} | {'regS30':>7} | {'regT':>6} | {'piv>=8t':>7} | {'piv>=12t':>8}")
    print("-" * 102)
    rot_curve = []
    for k in sorted(by_k.keys(), reverse=True):
        rs = by_k[k]
        n = len(rs)
        emp = sum(r["empty"] for r in rs) / n
        rr = sum(r["rr_left"] for r in rs) / n
        bs = sum(r["best_surv30"] for r in rs) / n
        ps = sum(r["played_surv30"] for r in rs) / n
        ws = sum(r["worst_surv30"] for r in rs) / n
        sp = sum(r["spread_surv30"] for r in rs) / n
        rs30 = sum(r["regret_surv30"] for r in rs) / n
        rt = sum(r["regret_turns"] for r in rs) / n
        p8 = 100.0 * sum(1 for r in rs if r["regret_turns"] >= 8.0) / n
        p12 = 100.0 * sum(1 for r in rs if r["regret_turns"] >= 12.0) / n
        print(f"{k:>4} | {n:>3} | {emp:>5.2f} | {rr:>4.2f} | {bs*100:>6.1f}% | {ps*100:>6.1f}% | {ws*100:>6.1f}% | "
              f"{sp*100:>6.1f}% | {rs30*100:>6.1f}% | {rt:>6.2f} | {p8:>6.1f}% | {p12:>7.1f}%")
        rot_curve.append({
            "k": k, "n": n, "empty": round(emp, 2), "rr": round(rr, 2),
            "best_surv30": round(bs, 4), "played_surv30": round(ps, 4),
            "worst_surv30": round(ws, 4), "spread_surv30": round(sp, 4),
            "regret_surv30": round(rs30, 4), "regret_turns": round(rt, 2),
            "pivot_ge8_pct": round(p8, 1), "pivot_ge12_pct": round(p12, 1),
        })

    # 4. Paired structural audit on true Rot-Origin Pivots:
    # Same pre-move board & piece, where best_alt survived >= 10 turns longer than played!
    pivots = [r for r in rows if r["regret_turns"] >= 10.0]
    print(f"\n=== TRUE ROT-ORIGIN PIVOTS (regret_turns >= 10.0): n={len(pivots)} ===")
    if pivots:
        avg_k = sum(r["k"] for r in pivots) / len(pivots)
        avg_emp = sum(r["empty"] for r in pivots) / len(pivots)
        avg_reg_t = sum(r["regret_turns"] for r in pivots) / len(pivots)
        avg_reg_s = sum(r["regret_surv30"] for r in pivots) / len(pivots)
        avg_eval_gap = sum(r["played_eval"] - r["best_eval"] for r in pivots) / len(pivots)
        print(f"Mean k={avg_k:.1f} turns before death | Mean empty={avg_emp:.2f} | "
              f"Mean regret_turns=+{avg_reg_t:.2f} | Mean regret_surv30=+{avg_reg_s*100:.1f}% | "
              f"Champion 1-ply over-valuation of played vs best: +{avg_eval_gap:.1f} pts")

        diffs = defaultdict(list)
        best_vals = defaultdict(list)
        play_vals = defaultdict(list)
        for r in pivots:
            fb = board_features(r["grid_best"])
            fp = board_features(r["grid_played"])
            for k_f in fb:
                best_vals[k_f].append(fb[k_f])
                play_vals[k_f].append(fp[k_f])
                diffs[k_f].append(fb[k_f] - fp[k_f])

        stats = []
        for k_f, ds in diffs.items():
            n = len(ds)
            mu = sum(ds) / n
            var = sum((x - mu) ** 2 for x in ds) / max(1, n - 1)
            sd = math.sqrt(var)
            t_stat = mu / (sd / math.sqrt(n)) if sd > 1e-9 else 0.0
            win_pct = 100.0 * sum(1 for x in ds if x > 0) / n
            loss_pct = 100.0 * sum(1 for x in ds if x < 0) / n
            stats.append((abs(t_stat), k_f, sum(best_vals[k_f]) / n, sum(play_vals[k_f]) / n, mu, t_stat, win_pct, loss_pct))

        stats.sort(reverse=True)
        print(f"\n{'Feature (grid_best vs grid_played)':<24} | {'Best':>7} | {'Played':>7} | {'Diff(B-P)':>9} | {'t-stat':>7} | {'B>P%':>6} | {'B<P%':>6}")
        print("-" * 82)
        feat_summary = []
        for _, kf, mb, mp, mu, ts, wp, lp in stats:
            print(f"{kf:<24} | {mb:>7.2f} | {mp:>7.2f} | {mu:>+9.3f} | {ts:>+7.2f} | {wp:>5.1f}% | {lp:>5.1f}%")
            feat_summary.append({
                "feature": kf, "best": round(mb, 3), "played": round(mp, 3),
                "diff": round(mu, 3), "t_stat": round(ts, 2),
                "best_gt_played_pct": round(wp, 1), "best_lt_played_pct": round(lp, 1),
            })

        out_sum = V4_TRAIN / "e023_rot_scan_summary.json"
        out_sum.write_text(json.dumps({
            "n_games": len(seeds_seen),
            "n_checkpoints": len(rows),
            "n_pivots_ge10t": len(pivots),
            "rot_curve": rot_curve,
            "pivot_feature_diffs": feat_summary,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved summary: {out_sum}")


if __name__ == "__main__":
    main()
