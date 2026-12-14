"""E-016: Build Fixed Tactical Micro-Bench (tactical_bench_v1.json) from `tune` split ONLY.

Strictly samples from tune seeds (31001..31200) — zero leakage from val or report_sealed.
Uses fast paired CRN rollouts (16 shared future deal streams, capped at 180 turns) to select
60-80 unambiguous single-step tactical puzzles across 4 diagnostic categories:
  1. isolated_star_trap : board has >=1 star, avoiding creating an isolated/toxic extra star
  2. pair_order_flip    : double piece (A,B) vs (B,A) where merge/tag order changes survival >=15t
  3. crisis_survival    : tight board (empty <= 8) survival move selection
  4. conditional_reroll : tight board (empty <= 6, rr > 0) deciding reroll vs best placement
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_EVAL_DIR = Path(__file__).resolve().parent
V4_TRAIN_DIR = ROOT / "learned_leaf_exp" / "v4_train"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_1.dylib"
V3_FINAL_JSON = ROOT / "learned_leaf_exp" / "v3_multistage" / "v3_final.json"
OUT_PATH = V4_EVAL_DIR / "tactical_bench_v1.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))

from engine import UniteEngine  # noqa: E402
from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair  # noqa: E402
from engine.models import Action  # noqa: E402
from v4_eval import _resolve_model_paths, load_lib  # noqa: E402


def piece_from_u(u: tuple[float, float, float], grid: list[int]) -> tuple[int, int, int]:
    u1, u2, u3 = u
    if not has_adjacent_empty_pair(grid) or u1 >= (2.0 / 3.0):
        return (0, 1 + int(u2 * 6), 0)
    n1 = 1 + int(u2 * 6)
    n2 = 1 + int(u3 * 5)
    if n2 >= n1:
        n2 += 1
    if n1 > n2:
        n1, n2 = n2, n1
    return (1, n1, n2)


def select_c_action(lib: ctypes.CDLL, fs: FastState, is_d: int, n1: int, n2: int, mode: int, gamma: float = 0.992) -> tuple[int, int, int]:
    g_arr = (ctypes.c_int8 * 25)(*fs.grid)
    t_arr = (ctypes.c_int32 * 25)(*fs.tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    res_k = lib.td_select_action_v31(
        g_arr, t_arr, ctypes.c_int32(fs.tag_counter + 1), ctypes.c_int32(fs.empty_count),
        ctypes.c_int(is_d), ctypes.c_int(n1), ctypes.c_int(n2),
        ctypes.c_int(fs.rerolls_left), ctypes.c_int(mode), ctypes.c_double(gamma),
        ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0), ctypes.c_int(9),
        ctypes.byref(oi1), ctypes.byref(oi2),
    )
    return int(res_k), int(oi1.value), int(oi2.value)


def rollout_from_state(
    lib: ctypes.CDLL,
    start_fs: FastState,
    first_action: tuple[int, int, int],  # (kind: 0=single,1=double,2=reroll, i1, i2)
    cur_piece: tuple[int, int, int],
    deal_stream: list[tuple[float, float, float]],
    max_turns: int = 160,
) -> int:
    fs = FastState(start_fs.grid[:], start_fs.tags[:], start_fs.tag_counter, start_fs.score, start_fs.rerolls_left, start_fs.empty_count)
    di = 0
    turns = 0
    ak, i1, i2 = first_action
    is_d, n1, n2 = cur_piece

    if ak == 2:
        if fs.rerolls_left <= 0:
            return 0
        fs.rerolls_left -= 1
        is_d, n1, n2 = piece_from_u(deal_stream[di], fs.grid)
        di += 1
    else:
        fs, _, _, _ = apply_placement(fs, i1, n1, i2 if ak == 1 else -1, n2 if ak == 1 else 0)
        turns += 1
        if fs.empty_count == 0:
            return turns
        is_d, n1, n2 = piece_from_u(deal_stream[di], fs.grid)
        di += 1

    while turns < max_turns and fs.empty_count > 0 and di < len(deal_stream) - 1:
        k, c1, c2 = select_c_action(lib, fs, is_d, n1, n2, mode=0)
        if k == 2 and fs.rerolls_left > 0:
            fs.rerolls_left -= 1
            is_d, n1, n2 = piece_from_u(deal_stream[di], fs.grid)
            di += 1
            continue
        if k == 2:
            # fallback if somehow reroll returned with 0 left
            break
        fs, _, _, _ = apply_placement(fs, c1, n1, c2 if k == 1 else -1, n2 if k == 1 else 0)
        turns += 1
        if fs.empty_count == 0:
            break
        is_d, n1, n2 = piece_from_u(deal_stream[di], fs.grid)
        di += 1

    return turns


def enumerate_legal_moves(fs: FastState, is_d: int, n1: int, n2: int) -> list[tuple[int, int, int, FastState]]:
    out = []
    if not is_d:
        for i in range(25):
            if fs.grid[i] == 0:
                ns, _, _, _ = apply_placement(fs, i, n1, -1, 0)
                out.append((0, i, -1, ns))
    else:
        for y in range(5):
            for x in range(5):
                idx = y * 5 + x
                if fs.grid[idx] != 0:
                    continue
                if x + 1 < 5 and fs.grid[idx + 1] == 0:
                    ns1, _, _, _ = apply_placement(fs, idx, n1, idx + 1, n2)
                    ns2, _, _, _ = apply_placement(fs, idx + 1, n1, idx, n2)
                    out.append((1, idx, idx + 1, ns1))
                    out.append((1, idx + 1, idx, ns2))
                if y + 1 < 5 and fs.grid[idx + 5] == 0:
                    ns1, _, _, _ = apply_placement(fs, idx, n1, idx + 5, n2)
                    ns2, _, _, _ = apply_placement(fs, idx + 5, n1, idx, n2)
                    out.append((1, idx, idx + 5, ns1))
                    out.append((1, idx + 5, idx, ns2))
    return out


def paired_t_stat(xs: list[int], ys: list[int]) -> tuple[float, float]:
    diffs = [a - b for a, b in zip(xs, ys)]
    n = len(diffs)
    m = sum(diffs) / n
    var = sum((d - m) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n) if var > 0 else 1e-9
    return m, m / se


def main() -> None:
    t0 = time.perf_counter()
    v3_final = json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))
    v3_models = _resolve_model_paths(v3_final["dev_champ"]["models"])
    lib = load_lib(LIB_PATH, v3_models, blend_mode=0, prune_m4=45.0, prune_m5=35.0)
    lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.td_eval_grid.restype = ctypes.c_float

    target_per_cat = 20
    puzzles_by_cat: dict[str, list[dict[str, Any]]] = {
        "isolated_star_trap": [],
        "pair_order_flip": [],
        "crisis_survival": [],
        "conditional_reroll": [],
    }
    REPS = 16

    print(f"[{time.strftime('%H:%M:%S')}] Building Tactical Micro-Bench from tune seeds 31001..31200...", flush=True)
    for seed in range(31001, 31201):
        if all(len(v) >= target_per_cat for v in puzzles_by_cat.values()):
            break
        eng = UniteEngine(seed=seed, initial_rerolls=3, record_history=False)
        per_game_taken = 0
        while not eng.game_over and eng.turn < 1500 and per_game_taken < 3:
            p = eng.current_piece
            assert p is not None
            fs = FastState.from_engine(eng)
            is_d = 1 if p.kind == "double" else 0
            n1, n2 = p.num1, (p.num2 or 0)
            stars = fs.grid.count(7)

            # Check which categories need more puzzles and match this state
            cand_cat = None
            if len(puzzles_by_cat["conditional_reroll"]) < target_per_cat and 2 <= fs.empty_count <= 6 and fs.rerolls_left > 0:
                cand_cat = "conditional_reroll"
            elif len(puzzles_by_cat["isolated_star_trap"]) < target_per_cat and stars >= 1 and 4 <= fs.empty_count <= 12:
                cand_cat = "isolated_star_trap"
            elif len(puzzles_by_cat["pair_order_flip"]) < target_per_cat and is_d == 1 and 4 <= fs.empty_count <= 12:
                cand_cat = "pair_order_flip"
            elif len(puzzles_by_cat["crisis_survival"]) < target_per_cat and 3 <= fs.empty_count <= 8:
                cand_cat = "crisis_survival"

            if cand_cat is not None and eng.turn >= 25:
                moves = enumerate_legal_moves(fs, is_d, n1, n2)
                # Score moves with leaf to pick top-6 unique surviving moves + special candidates
                scored = []
                for ak, i1, i2, ns in moves:
                    if ns.empty_count == 0:
                        continue
                    g_arr = (ctypes.c_int8 * 25)(*ns.grid)
                    v = float(lib.td_eval_grid(g_arr, ctypes.c_int(ns.empty_count)))
                    scored.append((v, ak, i1, i2, ns))
                scored.sort(key=lambda x: x[0], reverse=True)

                eval_actions: list[tuple[int, int, int]] = []
                if cand_cat == "pair_order_flip":
                    # Find top pair (a,b) whose reverse (b,a) yields a different grid
                    move_map = {(ak, i1, i2): ns for _, ak, i1, i2, ns in scored}
                    for _, ak, i1, i2, ns1 in scored[:8]:
                        ns2 = move_map.get((ak, i2, i1))
                        if ns2 is not None and ns1.grid != ns2.grid:
                            eval_actions = [(ak, i1, i2), (ak, i2, i1)]
                            break
                elif cand_cat == "isolated_star_trap":
                    star_makers = [(v, ak, i1, i2) for v, ak, i1, i2, ns in scored if ns.grid.count(7) > stars]
                    non_makers = [(v, ak, i1, i2) for v, ak, i1, i2, ns in scored if ns.grid.count(7) <= stars]
                    if star_makers and non_makers:
                        eval_actions = [x[1:] for x in star_makers[:3]] + [x[1:] for x in non_makers[:3]]
                elif cand_cat == "conditional_reroll":
                    if scored:
                        eval_actions = [(2, -1, -1)] + [x[1:4] for x in scored[:4]]
                elif cand_cat == "crisis_survival":
                    if len(scored) >= 3:
                        eval_actions = [x[1:4] for x in scored[:6]]

                if len(eval_actions) >= 2:
                    streams = []
                    for rep in range(REPS):
                        rng = random.Random(seed * 100000 + eng.turn * 100 + rep)
                        streams.append([(rng.random(), rng.random(), rng.random()) for _ in range(180)])
                    results: dict[tuple[int, int, int], list[int]] = {}
                    for act_t in eval_actions:
                        results[act_t] = [rollout_from_state(lib, fs, act_t, (is_d, n1, n2), strm) for strm in streams]

                    ranked = sorted(eval_actions, key=lambda a: sum(results[a]) / REPS, reverse=True)
                    best_a = ranked[0]
                    worst_a = ranked[-1]
                    best_m = sum(results[best_a]) / REPS
                    diff_m, t_val = paired_t_stat(results[best_a], results[worst_a])

                    # Require strong unambiguous signal: >=15 turns gap and t >= 2.2
                    ok = (diff_m >= 15.0 and t_val >= 2.2)
                    if cand_cat == "conditional_reroll":
                        # Check gap between reroll and best placement specifically
                        rr_res = results[(2, -1, -1)]
                        best_pl = max([a for a in eval_actions if a[0] != 2], key=lambda a: sum(results[a]) / REPS)
                        d_rr, t_rr = paired_t_stat(rr_res, results[best_pl])
                        ok = (abs(d_rr) >= 15.0 and abs(t_rr) >= 2.2)
                        diff_m = abs(d_rr)
                        t_val = abs(t_rr)

                    if ok:
                        good_acts = [list(a) for a in ranked if (best_m - sum(results[a]) / REPS) <= 5.0]
                        bad_acts = []
                        for a in ranked[1:]:
                            dm, tv = paired_t_stat(results[best_a], results[a])
                            if dm >= 15.0 and tv >= 2.0:
                                bad_acts.append(list(a))
                        if bad_acts:
                            pid = f"{cand_cat}_{len(puzzles_by_cat[cand_cat]) + 1:02d}"
                            puzzles_by_cat[cand_cat].append({
                                "id": pid,
                                "category": cand_cat,
                                "seed": seed,
                                "turn": int(eng.turn),
                                "grid": fs.grid[:],
                                "tags": fs.tags[:],
                                "next_tag": int(fs.tag_counter + 1),
                                "empty_count": int(fs.empty_count),
                                "stars": int(stars),
                                "is_double": is_d,
                                "num1": n1,
                                "num2": n2,
                                "rerolls_left": int(fs.rerolls_left),
                                "best_action": list(best_a),
                                "best_turns": round(best_m, 1),
                                "max_regret_turns": round(diff_m, 1),
                                "t_stat": round(t_val, 2),
                                "good_actions": good_acts,
                                "bad_actions": bad_acts,
                                "evaluated_actions": [
                                    {"action": list(a), "mean_turns": round(sum(results[a]) / REPS, 1)}
                                    for a in ranked
                                ],
                            })
                            per_game_taken += 1
                            counts_str = " ".join(f"{k[:4]}={len(v)}" for k, v in puzzles_by_cat.items())
                            print(f"  + {pid:22s} (seed={seed} t={eng.turn:3d} emp={fs.empty_count:2d} ★={stars}) gap={diff_m:5.1f}t t={t_val:.2f} | {counts_str}", flush=True)

            # Advance game with fast Mode 1
            k, c1, c2 = select_c_action(lib, fs, is_d, n1, n2, mode=1)
            if k == 2:
                act = Action(kind="reroll")
            elif k == 0:
                act = Action(kind="place_single", first=(c1 % 5, c1 // 5))
            else:
                act = Action(kind="place_pair", first=(c1 % 5, c1 // 5), second=(c2 % 5, c2 // 5))
            eng.step(act)

    all_puzzles = []
    for cat in ("isolated_star_trap", "pair_order_flip", "crisis_survival", "conditional_reroll"):
        all_puzzles.extend(puzzles_by_cat[cat])

    payload = {
        "version": 1,
        "source_split": "tune (31001..31200 ONLY)",
        "reps_per_action": REPS,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "counts": {k: len(v) for k, v in puzzles_by_cat.items()},
        "total": len(all_puzzles),
        "puzzles": all_puzzles,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[{time.strftime('%H:%M:%S')}] Saved {len(all_puzzles)} puzzles to {OUT_PATH} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
