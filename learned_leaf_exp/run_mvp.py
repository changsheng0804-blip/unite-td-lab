"""MVP Pipeline for Pure-C N-Tuple Learned Leaf:
  1) Parallel S03 trajectory sampling (Seeds 30001..31200 + val 32001..32100)
  2) Pure-C 8-fold dihedral symmetry SGD training on discounted future real score
  3) Zero-reroll pure move-quality arena (Seeds 22001..22100):
     - 1-ply N-tuple vs 1-ply S03
     - 2-ply+3end N-tuple vs 2-ply+3end S03
"""

from __future__ import annotations

import argparse
import array
import ctypes
import json
import math
import random
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
LIB_PATH = EXP_DIR / "libntuple.dylib"
WEIGHTS_PATH = EXP_DIR / "ntuple_v1.bin"
GAMMA = 0.96


def load_ntuple_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.nt_init_tables.argtypes = []
    lib.nt_init_tables.restype = None
    lib.nt_reset_weights.argtypes = [ctypes.c_float]
    lib.nt_reset_weights.restype = None
    lib.nt_save_weights.argtypes = [ctypes.c_char_p]
    lib.nt_save_weights.restype = ctypes.c_int
    lib.nt_load_weights.argtypes = [ctypes.c_char_p]
    lib.nt_load_weights.restype = ctypes.c_int
    lib.nt_train_epoch.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
    ]
    lib.nt_train_epoch.restype = ctypes.c_double
    lib.nt_eval_rmse.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.nt_eval_rmse.restype = ctypes.c_double
    lib.nt_select_action.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.nt_select_action.restype = ctypes.c_int
    lib.nt_init_tables()
    return lib


def sample_worker(seeds: list[int], eps: float, out_file: Path) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    from engine.fast_sim import FastState

    configure_c_engine(
        pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
        endgame_4ply_empty=7, k3_full=6, k4_end=3,
    )
    pol = CExpectimaxPolicy(eval_mode=0, search_mode=1, discount=0.90, use_reroll=False)
    rng = random.Random(seeds[0] * 1337 + int(eps * 1000))

    grids_buf = bytearray()
    empties_buf = array.array("i")
    targets_buf = array.array("f")

    for s in seeds:
        eng = UniteEngine(seed=s, record_history=False)
        traj_grids = []
        traj_empties = []
        traj_rewards = []

        while not eng.game_over and eng.turn < 3000:
            if eps > 0.0 and rng.random() < eps:
                legal = eng.legal_actions(include_reroll=False)
                act = rng.choice(legal)
            else:
                act = pol.select_action(eng)
            prev_score = eng.score
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action: {res.error_message}")
            r = float(eng.score - prev_score)
            st = FastState.from_engine(eng)
            if st.empty_count > 0:
                traj_grids.append(bytes(st.grid))
                traj_empties.append(st.empty_count)
                traj_rewards.append(r)

        # Lightning return stroke: propagate discounted future real score backward!
        # For afterstate s_t (right after step t), its value is sum_{k>=1} gamma^(k-1) * r_{t+k}
        g_fut = 0.0
        n = len(traj_grids)
        fut_vals = [0.0] * n
        for i in range(n - 1, -1, -1):
            fut_vals[i] = g_fut
            g_fut = traj_rewards[i] + GAMMA * g_fut

        for i in range(n):
            grids_buf.extend(traj_grids[i])
            empties_buf.append(traj_empties[i])
            targets_buf.append(fut_vals[i])

    # Write compact binary: int32 count, grids(25*N), empties(4*N), targets(4*N)
    n_tot = len(empties_buf)
    with out_file.open("wb") as fp:
        fp.write(struct.pack("<i", n_tot))
        fp.write(grids_buf)
        fp.write(empties_buf.tobytes())
        fp.write(targets_buf.tobytes())


def load_bin_shards(files: list[Path]):
    grids = bytearray()
    empties = array.array("i")
    targets = array.array("f")
    for f in files:
        raw = f.read_bytes()
        (n,) = struct.unpack_from("<i", raw, 0)
        off = 4
        grids.extend(raw[off:off + 25 * n])
        off += 25 * n
        e_arr = array.array("i")
        e_arr.frombytes(raw[off:off + 4 * n])
        empties.extend(e_arr)
        off += 4 * n
        t_arr = array.array("f")
        t_arr.frombytes(raw[off:off + 4 * n])
        targets.extend(t_arr)
    return grids, empties, targets


def eval_worker(engine_kind: str, search_mode: int, seeds: list[int], out_file: Path) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    from engine.fast_sim import FastState
    from engine.models import Action

    if engine_kind == "S03":
        configure_c_engine(
            pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
            endgame_4ply_empty=7, k3_full=6, k4_end=3,
        )
        pol_c = CExpectimaxPolicy(eval_mode=0, search_mode=search_mode, discount=0.90, use_reroll=False)
        lib_nt = None
    else:
        lib_nt = load_ntuple_lib()
        rc = lib_nt.nt_load_weights(str(WEIGHTS_PATH).encode("utf-8"))
        assert rc == 0, f"Failed to load weights from {WEIGHTS_PATH}"
        pol_c = None

    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, record_history=False)
        blasts = 0
        while not eng.game_over and eng.turn < 4000:
            if pol_c is not None:
                act = pol_c.select_action(eng)
            else:
                piece = eng.current_piece
                st = FastState.from_engine(eng)
                grid_arr = (ctypes.c_int8 * 25)(*st.grid)
                tags_arr = (ctypes.c_int32 * 25)(*st.tags)
                oi1 = ctypes.c_int(-1)
                oi2 = ctypes.c_int(-1)
                res_k = lib_nt.nt_select_action(
                    grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1),
                    ctypes.c_int32(st.empty_count),
                    ctypes.c_int(1 if piece.kind == "double" else 0),
                    ctypes.c_int(piece.num1), ctypes.c_int(piece.num2 or 0),
                    ctypes.c_int(0),  # zero rerolls for pure leaf comparison
                    ctypes.c_int(search_mode), ctypes.c_double(GAMMA),
                    ctypes.byref(oi1), ctypes.byref(oi2),
                )
                i1 = oi1.value
                p1 = (i1 % 5, i1 // 5)
                if res_k == 0:
                    act = Action(kind="place_single", first=p1)
                else:
                    i2 = oi2.value
                    act = Action(kind="place_pair", first=p1, second=(i2 % 5, i2 // 5))
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action: {res.error_message}")
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts += 1
        dt = time.perf_counter() - t0
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        rows.append({
            "seed": s, "score": int(eng.score), "turns": int(eng.turn),
            "blasts": int(blasts), "stranded": int(stranded), "sec": round(dt, 3),
        })
    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def run_parallel_sample(tag: str, seeds: list[int], eps: float, workers: int) -> list[Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [seeds[i::workers] for i in range(workers)]
    procs = []
    files = []
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        f = DATA_DIR / f"{tag}_w{idx}.bin"
        files.append(f)
        if f.exists() and f.stat().st_size > 16:
            continue
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--sample-worker", "--seeds-json", json.dumps(ch),
            "--eps", str(eps), "--out", str(f),
        ]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("Sample worker failed")
    return files


def run_parallel_eval(label: str, engine_kind: str, search_mode: int, seeds: list[int], workers: int) -> list[dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [seeds[i::workers] for i in range(workers)]
    procs = []
    files = []
    t0 = time.perf_counter()
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        f = DATA_DIR / f"eval_{label}_w{idx}.jsonl"
        files.append(f)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--eval-worker", "--engine-kind", engine_kind,
            "--search-mode", str(search_mode),
            "--seeds-json", json.dumps(ch), "--out", str(f),
        ]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"Eval worker failed for {label}")
    rows = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["seed"])
    dt = time.perf_counter() - t0
    scores = [r["score"] for r in rows]
    ss = sorted(scores)
    n = len(scores)
    mean = sum(scores) / n
    p10 = ss[int(0.10 * (n - 1))]
    p50 = int(statistics.median(scores))
    lt600 = sum(x < 600 for x in scores)
    blasts = sum(r["blasts"] for r in rows) / n
    print(f"[{label:16s}] {dt:5.1f}s | mean={mean:6.1f} | P10/P50={p10:3d}/{p50:4d} | max={max(scores):4d} | <600={lt600:2d} | blasts={blasts:4.2f}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-worker", action="store_true")
    parser.add_argument("--eval-worker", action="store_true")
    parser.add_argument("--engine-kind", type=str)
    parser.add_argument("--search-mode", type=int, default=1)
    parser.add_argument("--seeds-json", type=str)
    parser.add_argument("--eps", type=float, default=0.0)
    parser.add_argument("--out", type=str)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.sample_worker:
        sample_worker(json.loads(args.seeds_json), args.eps, Path(args.out))
        return
    if args.eval_worker:
        eval_worker(args.engine_kind, args.search_mode, json.loads(args.seeds_json), Path(args.out))
        return

    print("=== STEP 1: Sampling S03 trajectories (900 pure + 300 eps=0.08 + 100 val) ===", flush=True)
    t0 = time.perf_counter()
    f_pure = run_parallel_sample("s03_pure900", list(range(30001, 30901)), 0.0, args.workers)
    f_expl = run_parallel_sample("s03_expl300", list(range(30901, 31201)), 0.08, args.workers)
    f_val = run_parallel_sample("s03_val100", list(range(32001, 32101)), 0.0, args.workers)
    print(f"Sampling done in {time.perf_counter() - t0:.1f}s", flush=True)

    tr_g, tr_e, tr_t = load_bin_shards(f_pure + f_expl)
    va_g, va_e, va_t = load_bin_shards(f_val)
    n_tr = len(tr_e)
    n_va = len(va_e)
    mean_tgt = sum(tr_t) / n_tr
    print(f"Loaded {n_tr:,} train states (x8 sym = {n_tr*8:,}) | {n_va:,} val states | mean discounted future score = {mean_tgt:.1f}", flush=True)

    print("\n=== STEP 2: Pure-C 8-fold Symmetry N-Tuple Training ===", flush=True)
    lib = load_ntuple_lib()
    lib.nt_reset_weights(ctypes.c_float(mean_tgt))

    tr_g_c = (ctypes.c_int8 * len(tr_g)).from_buffer(tr_g)
    tr_e_c = (ctypes.c_int32 * n_tr).from_buffer(tr_e)
    tr_t_c = (ctypes.c_float * n_tr).from_buffer(tr_t)

    va_g_c = (ctypes.c_int8 * len(va_g)).from_buffer(va_g)
    va_e_c = (ctypes.c_int32 * n_va).from_buffer(va_e)
    va_t_c = (ctypes.c_float * n_va).from_buffer(va_t)

    rng = random.Random(42)
    order = list(range(n_tr))
    best_val = 1e18
    t_tr = time.perf_counter()
    for ep in range(1, 13):
        rng.shuffle(order)
        ord_arr = array.array("i", order)
        ord_c = (ctypes.c_int32 * n_tr).from_buffer(ord_arr)
        lr = 0.06 * (0.82 ** (ep - 1))
        tr_rmse = lib.nt_train_epoch(tr_g_c, tr_e_c, tr_t_c, ord_c, n_tr, ctypes.c_float(lr), ctypes.c_float(1e-5), 1)
        va_rmse = lib.nt_eval_rmse(va_g_c, va_e_c, va_t_c, n_va)
        mark = ""
        if va_rmse < best_val:
            best_val = va_rmse
            lib.nt_save_weights(str(WEIGHTS_PATH).encode("utf-8"))
            mark = " *SAVED*"
        print(f"  Epoch {ep:2d} | lr={lr:.4f} | train_rmse={tr_rmse:.1f} | val_rmse={va_rmse:.1f}{mark}", flush=True)
    print(f"Training done in {time.perf_counter() - t_tr:.1f}s (best val_rmse={best_val:.1f})", flush=True)

    print("\n=== STEP 3: Zero-Reroll Pure Leaf Arena (Seeds 22001..22100, 100 unseen games) ===", flush=True)
    test_seeds = list(range(22001, 22101))
    r_nt_1 = run_parallel_eval("NTuple_1ply", "NT", 0, test_seeds, args.workers)
    r_s03_2 = run_parallel_eval("S03_2ply3end", "S03", 1, test_seeds, args.workers)
    r_nt_2 = run_parallel_eval("NTuple_2ply3end", "NT", 1, test_seeds, args.workers)

    # Paired comparison on 2-ply+3end
    w = sum(a["score"] > b["score"] for a, b in zip(r_nt_2, r_s03_2))
    l = sum(a["score"] < b["score"] for a, b in zip(r_nt_2, r_s03_2))
    d = 100 - w - l
    diff = sum(a["score"] - b["score"] for a, b in zip(r_nt_2, r_s03_2)) / 100.0
    print(f"\n>>> HEAD-TO-HEAD (2ply+3end, ZERO REROLL): NTuple vs S03 = {w}W/{l}L/{d}D (diff={diff:+.1f})", flush=True)

    out_summary = {
        "train_states": n_tr,
        "val_states": n_va,
        "best_val_rmse": round(best_val, 2),
        "nt_1ply_mean": round(sum(r["score"] for r in r_nt_1) / 100.0, 1),
        "s03_2ply_mean": round(sum(r["score"] for r in r_s03_2) / 100.0, 1),
        "nt_2ply_mean": round(sum(r["score"] for r in r_nt_2) / 100.0, 1),
        "paired_2ply": f"{w}W/{l}L/{d}D",
        "diff_2ply": round(diff, 1),
    }
    (EXP_DIR / "mvp_summary.json").write_text(json.dumps(out_summary, indent=2))
    print("Saved mvp_summary.json", flush=True)


if __name__ == "__main__":
    main()
