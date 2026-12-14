"""Deep Game Mechanics Anatomy on UNITE! (80 games on tune 31001..31080, V4.1 Champ Mode 2).

Measures what trace summaries NEVER showed:
  1. Star Spatial Geometry: where 1st/2nd/3rd stars are forged (Corner / Edge / Inner-ring / Center),
     and Manhattan distance between stars when 2nd/3rd star is forged & at death.
  2. Blast Target Economics: where 3x3 explosions land (Corner 4 / Edge 6 / Inner 9),
     and exact tile breakdown of what blasts actually destroy (empty vs 1-3 vs 4 vs 5 vs 6 vs ★).
  3. Death Board Autopsy: exact tile value histogram (1..6, ★) at t-20, t-10, t-5, and death,
     plus for >=2★ deaths: are stars ADJACENT (d=1, starved of 3rd) or SEPARATED (d>=2, bricked)?
  4. Merge Target (max tag) & Garbage Clutter: how many 5s & 6s die in blasts vs merge up,
     and how many distinct disconnected components choke the board before death.
"""

from __future__ import annotations

import ctypes
import json
import multiprocessing as mp
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.coords import BOARD_SIZE, area3x3, parse_label
from engine.core import STAR_NUM, UniteEngine
from engine.models import Action

LIB_PATH = ROOT / "learned_leaf_exp" / "v4_train" / "libtd_v4_2.dylib"
MODEL_PATH = ROOT / "learned_leaf_exp" / "v4_train" / "models" / "e024_distill" / "V41_Champ_merged_init.bin"

_LIB = None


def _init_worker():
    global _LIB
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_load_weights.argtypes = [ctypes.c_char_p]
    lib.td_load_weights.restype = ctypes.c_int
    lib.td_set_blend_mode.argtypes = [ctypes.c_int]
    lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.td_select_action_v31.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action_v31.restype = ctypes.c_int
    lib.td_init_tables()
    assert lib.td_load_weights(str(MODEL_PATH).encode()) == 0
    lib.td_set_blend_mode(0)
    lib.td_set_prune_margins(45.0, 35.0)
    _LIB = lib


def cell_zone(x: int, y: int) -> str:
    if x == 2 and y == 2:
        return "center(1)"
    if 1 <= x <= 3 and 1 <= y <= 3:
        return "inner(8)"
    if (x in (0, 4)) and (y in (0, 4)):
        return "corner(4)"
    return "edge(12)"


def star_positions(grid) -> list[tuple[int, int]]:
    return [(x, y) for y in range(5) for x in range(5) if grid[y][x] == STAR_NUM]


def min_star_dist(stars: list[tuple[int, int]]) -> int:
    if len(stars) < 2:
        return -1
    return min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for i, a in enumerate(stars) for b in stars[i + 1:])


def count_star_comps(stars: list[tuple[int, int]]) -> tuple[int, int]:
    """Return (num_components, max_comp_size)."""
    if not stars:
        return 0, 0
    s_set = set(stars)
    seen = set()
    comps = []
    for st in stars:
        if st in seen:
            continue
        q = [st]
        seen.add(st)
        sz = 0
        while q:
            cx, cy = q.pop()
            sz += 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cx + dx, cy + dy)
                if nb in s_set and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        comps.append(sz)
    return len(comps), max(comps)


def run_seed(seed: int) -> dict:
    eng = UniteEngine(seed=seed, initial_rerolls=3, record_history=False)
    grid_buf = (ctypes.c_int8 * 25)()
    tags_buf = (ctypes.c_int32 * 25)()
    out_i1 = ctypes.c_int(0)
    out_i2 = ctypes.c_int(0)

    star_forge_zones = Counter()
    star2_forge_dists = []
    star3_forge_dists = []

    blast_zones = Counter()
    blast_area_sizes = []
    blast_cleared_by_val = Counter()  # 0=empty in 3x3, 1..7=tile val
    blast_n = 0
    blast_high_cleared = []  # count of 5+6 cleared per blast
    blast_total_nonempty = []

    hist_grids = []  # store (turn, grid_flat, empty)

    while not eng.game_over:
        p = eng.current_piece
        assert p is not None
        idx = 0
        for y in range(5):
            for x in range(5):
                grid_buf[idx] = eng.grid[y][x]
                tags_buf[idx] = eng.tags[y][x]
                idx += 1
        is_d = 1 if p.kind == "double" else 0
        n1 = p.num1
        n2 = p.num2 if is_d else 0
        act_code = _LIB.td_select_action_v31(
            grid_buf, tags_buf, eng.tag_counter + 1, eng.empty_count(),
            is_d, n1, n2, eng.rerolls_left, 2, 0.992,
            50.0, 80.0, 120.0, 9,
            ctypes.byref(out_i1), ctypes.byref(out_i2),
        )
        if act_code == 2:
            action = Action(kind="reroll")
        elif act_code == 0:
            i1 = out_i1.value
            action = Action(kind="place_single", first=(i1 % 5, i1 // 5))
        else:
            i1, i2 = out_i1.value, out_i2.value
            action = Action(kind="place_pair", first=(i1 % 5, i1 // 5), second=(i2 % 5, i2 // 5))

        prev_stars = star_positions(eng.grid)
        res = eng.step(action)
        if action.kind == "reroll":
            continue

        # Inspect merge & explosion events
        for ev in res.events:
            if ev["type"] == "merge" and ev["new_num"] == STAR_NUM:
                tx, ty = parse_label(ev["target"])
                star_forge_zones[cell_zone(tx, ty)] += 1
                cur_stars = star_positions(eng.grid)
                if len(cur_stars) == 2:
                    star2_forge_dists.append(min_star_dist(cur_stars))
                elif len(cur_stars) >= 3:
                    star3_forge_dists.append(min_star_dist(cur_stars))
            elif ev["type"] == "explosion":
                cx, cy = parse_label(ev["center"])
                blast_n += 1
                blast_zones[cell_zone(cx, cy)] += 1
                a_cells = area3x3(cx, cy)
                a_len = len(a_cells)
                blast_area_sizes.append(a_len)
                cleared = ev["blast_cleared"]
                blast_total_nonempty.append(len(cleared))
                hi = 0
                for c in cleared:
                    v = c["num"]
                    blast_cleared_by_val[v] += 1
                    if v in (5, 6):
                        hi += 1
                blast_cleared_by_val[0] += (a_len - len(cleared))
                blast_high_cleared.append(hi)

        flat = [eng.grid[y][x] for y in range(5) for x in range(5)]
        hist_grids.append((eng.turn, flat, eng.empty_count()))

    # Death board & t-20, t-10, t-5 snapshots
    n_t = len(hist_grids)
    snaps = {}
    for off in (0, 5, 10, 20):
        idx = max(0, n_t - 1 - off)
        flat = hist_grids[idx][1]
        snaps[off] = Counter(flat)

    dead_stars = star_positions(eng.grid)
    n_s = len(dead_stars)
    d_min = min_star_dist(dead_stars)
    n_comps, max_csz = count_star_comps(dead_stars)
    dead_star_zones = Counter(cell_zone(x, y) for x, y in dead_stars)

    return {
        "seed": seed,
        "score": eng.score,
        "turns": eng.turn,
        "blasts": blast_n,
        "star_forge_zones": dict(star_forge_zones),
        "star2_forge_dists": star2_forge_dists,
        "star3_forge_dists": star3_forge_dists,
        "blast_zones": dict(blast_zones),
        "blast_area_sizes": blast_area_sizes,
        "blast_cleared_by_val": dict(blast_cleared_by_val),
        "blast_high_cleared": blast_high_cleared,
        "blast_total_nonempty": blast_total_nonempty,
        "snaps": {k: dict(v) for k, v in snaps.items()},
        "dead_n_stars": n_s,
        "dead_min_sdist": d_min,
        "dead_star_comps": n_comps,
        "dead_max_comp_sz": max_csz,
        "dead_star_zones": dict(dead_star_zones),
        "dead_grid": [row[:] for row in eng.grid],
        "merges_5": eng.stats.merges_by_num.get(5, 0),
        "merges_6": eng.stats.merges_by_num.get(6, 0),
    }


def main():
    import argparse, subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=31001)
    ap.add_argument("--end", type=int, default=31081)
    ap.add_argument("--worker-out", type=str, default="")
    args = ap.parse_args()

    if args.worker_out:
        _init_worker()
        res = [run_seed(s) for s in range(args.start, args.end)]
        Path(args.worker_out).write_text(json.dumps(res), encoding="utf-8")
        return

    t0 = time.perf_counter()
    n_workers = 8
    seeds = list(range(args.start, args.end))
    chunk = (len(seeds) + n_workers - 1) // n_workers
    procs = []
    tmp_files = []
    for w in range(n_workers):
        lo = args.start + w * chunk
        hi = min(args.end, lo + chunk)
        if lo >= hi:
            continue
        tf = f"/tmp/unite_anat_w{w}.json"
        tmp_files.append(tf)
        procs.append(subprocess.Popen([
            sys.executable, "-u", __file__,
            "--start", str(lo), "--end", str(hi), "--worker-out", tf
        ]))
    for p in procs:
        assert p.wait() == 0
    results = []
    for tf in tmp_files:
        results.extend(json.loads(Path(tf).read_text(encoding="utf-8")))
        Path(tf).unlink(missing_ok=True)
    dt = time.perf_counter() - t0
    print(f"Analyzed {len(results)} games in {dt:.1f}s | mean_score={statistics.mean(r['score'] for r in results):.1f}")

    # 1. Star Forge Zones (normalized per cell!)
    sfz = Counter()
    for r in results:
        sfz.update(r["star_forge_zones"])
    tot_sf = sum(sfz.values())
    zone_cells = {"center(1)": 1, "inner(8)": 8, "edge(12)": 12, "corner(4)": 4}
    print("\n=== 1. WHERE ARE STARS FORGED? (Total stars forged =", tot_sf, ") ===")
    for z in ["center(1)", "inner(8)", "edge(12)", "corner(4)"]:
        cnt = sfz[z]
        pct = 100 * cnt / tot_sf
        exp_pct = 100 * zone_cells[z] / 25.0
        print(f"  {z:10s}: {cnt:5d} ({pct:5.1f}% vs uniform {exp_pct:4.1f}% | density={pct/exp_pct:.2f}x)")

    s2d = [d for r in results for d in r["star2_forge_dists"]]
    print(f"  Distance when 2nd star is forged (n={len(s2d)}): {dict(sorted(Counter(s2d).items()))}")
    print(f"    -> Adj (d=1): {100*sum(1 for d in s2d if d==1)/len(s2d):.1f}% | d=2: {100*sum(1 for d in s2d if d==2)/len(s2d):.1f}% | d>=3 (far): {100*sum(1 for d in s2d if d>=3)/len(s2d):.1f}%")

    # 2. Blast Target Economics
    bz = Counter()
    bval = Counter()
    b_area = []
    b_hi = []
    b_ne = []
    for r in results:
        bz.update(r["blast_zones"])
        for k, v in r["blast_cleared_by_val"].items():
            bval[int(k)] += v
        b_area.extend(r["blast_area_sizes"])
        b_hi.extend(r["blast_high_cleared"])
        b_ne.extend(r["blast_total_nonempty"])
    tot_b = sum(bz.values())
    print(f"\n=== 2. 3x3 BLAST ECONOMICS (Total blasts = {tot_b}) ===")
    for z in ["center(1)", "inner(8)", "edge(12)", "corner(4)"]:
        cnt = bz[z]
        print(f"  Blast center in {z:10s}: {cnt:4d} ({100*cnt/tot_b:5.1f}%)")
    print(f"  Avg 3x3 theoretical area: {statistics.mean(b_area):.2f} cells (max possible=9.00)")
    print(f"  Avg non-empty cells cleared in 3x3: {statistics.mean(b_ne):.2f} (wasted on empty={statistics.mean(b_area)-statistics.mean(b_ne):.2f})")
    print(f"  Avg HIGH tiles (5+6) cleared per blast: {statistics.mean(b_hi):.2f}")
    print("  Breakdown of what falls inside the 3x3 blast (per blast):")
    for v in [0, 1, 2, 3, 4, 5, 6, 7]:
        lbl = "EMPTY" if v == 0 else ("★" if v == 7 else str(v))
        print(f"    val={lbl:5s}: {bval[v]/tot_b:.2f} cells/blast")

    tot_m5 = sum(r["merges_5"] for r in results)
    tot_m6 = sum(r["merges_6"] for r in results)
    print(f"  5s destroyed by blast: {bval[5]} vs 5s merged to 6: {tot_m5*3} ({100*bval[5]/(bval[5]+tot_m5*3):.1f}% cleared by blast)")
    print(f"  6s destroyed by blast: {bval[6]} vs 6s merged to ★: {tot_m6*3} ({100*bval[6]/(bval[6]+tot_m6*3):.1f}% cleared by blast)")

    # 3. Death Board Autopsy: Tile evolution t-20 -> t-10 -> t-5 -> Death
    print("\n=== 3. BOARD COMPOSITION EVOLUTION BEFORE DEATH (avg cells per board) ===")
    print("  Offset | Empty |  1-3  |   4   |   5   |   6   |   ★   | High(5+6+★)")
    for off in (20, 10, 5, 0):
        c_sum = Counter()
        for r in results:
            for k, v in r["snaps"][str(off)].items():
                c_sum[int(k)] += v
        n = len(results)
        emp = c_sum[0] / n
        low = (c_sum[1] + c_sum[2] + c_sum[3]) / n
        v4 = c_sum[4] / n
        v5 = c_sum[5] / n
        v6 = c_sum[6] / n
        st = c_sum[7] / n
        print(f"  t-{off:2d}   | {emp:5.2f} | {low:5.2f} | {v4:5.2f} | {v5:5.2f} | {v6:5.2f} | {st:5.2f} | {v5+v6+st:5.2f}")

    # 4. Death Star Topology (for >=2★ deaths)
    ge2 = [r for r in results if r["dead_n_stars"] >= 2]
    adj_pair = sum(1 for r in ge2 if r["dead_max_comp_sz"] >= 2)
    all_iso = sum(1 for r in ge2 if r["dead_max_comp_sz"] == 1)
    dz = Counter()
    for r in ge2:
        dz.update(r["dead_star_zones"])
    tot_dz = sum(dz.values())
    print(f"\n=== 4. DEATH STAR TOPOLOGY (n={len(ge2)}/{len(results)} games died with >=2★) ===")
    print(f"  Has an ADJACENT 2★ pair (waiting for 3rd): {adj_pair}/{len(ge2)} ({100*adj_pair/len(ge2):.1f}%)")
    print(f"  ALL stars completely ISOLATED (d>=2):      {all_iso}/{len(ge2)} ({100*all_iso/len(ge2):.1f}%)")
    print(f"  Min star distance at death: {dict(sorted(Counter(r['dead_min_sdist'] for r in ge2).items()))}")
    print(f"  Dead stars location: " + ", ".join(f"{z}={100*dz[z]/tot_dz:.1f}%" for z in ["center(1)", "inner(8)", "edge(12)", "corner(4)"]))

    # 5. Compare High (>=6000) vs Low (<1500) on Blast Economics & Star Placement
    hi_g = [r for r in results if r["score"] >= 6000]
    lo_g = [r for r in results if r["score"] < 1500]
    print(f"\n=== 5. HIGH (>={6000}, n={len(hi_g)}) vs LOW (<1500, n={len(lo_g)}) MECHANICS ===")
    for nm, grp in [("HIGH >=6k", hi_g), ("LOW <1.5k", lo_g)]:
        if not grp:
            continue
        tb = sum(r["blasts"] for r in grp)
        in_b = sum(r["blast_zones"].get("center(1)", 0) + r["blast_zones"].get("inner(8)", 0) for r in grp)
        b_hi_avg = statistics.mean(x for r in grp for x in r["blast_high_cleared"]) if tb else 0
        s2_adj = [d for r in grp for d in r["star2_forge_dists"]]
        s2_adj_pct = 100 * sum(1 for d in s2_adj if d == 1) / len(s2_adj) if s2_adj else 0
        print(f"  [{nm:9s}] blasts/g={tb/len(grp):.1f} | inner_blast={100*in_b/max(1,tb):.1f}% | hi(5+6)_cleared/blast={b_hi_avg:.2f} | 2nd_star_adj(d=1)={s2_adj_pct:.1f}%")


if __name__ == "__main__":
    main()
