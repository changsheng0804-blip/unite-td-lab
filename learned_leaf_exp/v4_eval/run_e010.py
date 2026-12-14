"""E-010: Reroll Estimator Calibration (Part A) & Empty-Gate Ablation (Part B).

Part A (--part calibrate):
  Samples real decision points from deployment-mode games (default Mode 3) across
  in-gate buckets (empty 3..6, 7..9) and counterfactual bucket (empty 10..13), recording:
    - rerolls_left, passed_gate (empty <= 9 and rerolls_left > 0), actual_action, active C0 thresh
    - Production asymmetric margin  : margin_orig = EV_reroll_orig - Q_cur_orig
    - Primary truncation ref (2-ply): margin_sym2 = EV_reroll_sym2(beam=80) - Q_cur_sym2(exact)
      (Note: at 2-ply Q_cur is already exact; bias_vs_sym2 specifically isolates EV_reroll beam=2 loss.)
    - Secondary approx ref (3-ply)  : margin_sym3 = EV_reroll_sym3(beam=6) - Q_cur_sym3(top-6)
      (Approximation-to-approximation reference only, not ground truth.)
    - True empirical marginal ref   : margin_rollout via paired CRN K-turn rollouts
      (M independent new pieces vs current piece's best move, sharing identical future piece stream,
      capturing both search truncation and multi-turn leaf valuation error.)
  Uncertainty is estimated via seed-clustered bootstrap (resampling games, not dependent turns).
  Flip rates use each point's actual active C0 threshold (r=3->120, r=2->80, r=1->50), split into
  in-gate (empty<=9) vs counterfactual (empty>9).

Part B (--part gate / --part gate-val):
  Defaults to gamma=0.992 (exact V3.1 champion baseline) so E-010b does not entangle with E-009.
  Compares rmax_emp in {9, 13, 25} on tune (200 games, Mode 2) and confirms on val (200 games, Mode 3).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_EVAL_DIR = Path(__file__).resolve().parent
OUT_DIR = V4_EVAL_DIR / "evals" / "e010"
PROBE_LIB_PATH = V4_EVAL_DIR / "libtd_probe_e010.dylib"
V3_FINAL_JSON = ROOT / "learned_leaf_exp/v3_multistage/v3_final.json"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paired_stats import compare_paired, format_report, load_jsonl  # noqa: E402


def load_probe_lib(model_paths: list[str]) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(PROBE_LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.td_load_weights_slot.restype = ctypes.c_int
    lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
    lib.td_set_blend_mode.argtypes = [ctypes.c_int]
    lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.td_eval_grid.restype = ctypes.c_float
    lib.td_select_action_v31.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action_v31.restype = ctypes.c_int
    lib.td_probe_reroll_e010.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.td_init_tables()
    for slot, mp in enumerate(model_paths):
        rc = lib.td_load_weights_slot(mp.encode("utf-8"), ctypes.c_int(slot))
        if rc != 0:
            raise RuntimeError(f"Failed to load model {mp}: rc={rc}")
    lib.td_set_ensemble_count(ctypes.c_int(len(model_paths)))
    lib.td_set_blend_mode(ctypes.c_int(0))
    lib.td_set_prune_margins(ctypes.c_double(45.0), ctypes.c_double(35.0))
    return lib


def _select_placement(lib: ctypes.CDLL, eng: Any, search_mode: int, gamma: float) -> Any:
    """Select best placement (rerolls_left=0 so it always places)."""
    from engine.fast_sim import FastState
    from engine.models import Action

    p = eng.current_piece
    st = FastState.from_engine(eng)
    g_arr = (ctypes.c_int8 * 25)(*st.grid)
    t_arr = (ctypes.c_int32 * 25)(*st.tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    res_k = lib.td_select_action_v31(
        g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
        ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
        ctypes.c_int(0), ctypes.c_int(search_mode), ctypes.c_double(gamma),
        ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_double(0.0), ctypes.c_int(0),
        ctypes.byref(oi1), ctypes.byref(oi2),
    )
    if res_k == 0:
        return Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
    return Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))


def _rollout_from_piece(
    lib: ctypes.CDLL,
    base_eng: Any,
    piece: Any,
    rollout_seed: int,
    horizon: int,
    rollout_mode: int,
    gamma: float,
) -> float:
    """Place `piece` then roll out `horizon` turns with CRN future stream (rerolls=0)."""
    from engine.fast_sim import FastState
    from engine.rng import PieceStream

    sim = base_eng.clone(record_history=False, sealed=False)
    sim.rerolls_left = 0
    sim.current_piece = piece
    sim._stream = PieceStream(rollout_seed)
    sim.turn = 0
    sim.turn_rerolls = 0

    disc_ret = 0.0
    g_pow = 1.0
    for _ in range(horizon):
        if sim.game_over or sim.current_piece is None:
            return disc_ret
        act = _select_placement(lib, sim, rollout_mode, gamma)
        res = sim.step(act)
        disc_ret += g_pow * float(res.score_delta)
        g_pow *= gamma
        if sim.game_over:
            return disc_ret

    st = FastState.from_engine(sim)
    if st.empty_count > 0:
        g_arr = (ctypes.c_int8 * 25)(*st.grid)
        disc_ret += g_pow * float(lib.td_eval_grid(g_arr, ctypes.c_int(st.empty_count)))
    return disc_ret


def _paired_crn_rollout_margin(
    lib: ctypes.CDLL,
    eng: Any,
    n_rollouts: int,
    horizon: int,
    rollout_mode: int,
    gamma: float,
    rng: random.Random,
) -> float:
    """Empirical marginal return of redrawing vs placing current piece using paired CRN rollouts."""
    from engine.models import Piece

    has_adj = eng.has_adjacent_empty_pair()
    diffs: list[float] = []
    for _ in range(n_rollouts):
        r_seed = rng.randrange(1, 2**31)
        n1 = rng.randrange(1, 7)
        if has_adj and rng.randrange(3) != 0:
            n2 = [v for v in range(1, 7) if v != n1][rng.randrange(5)]
            new_p = Piece(kind="double", num1=n1, num2=n2, direction=rng.randrange(2))
        else:
            new_p = Piece(kind="single", num1=n1, num2=None, direction=0)

        ret_cur = _rollout_from_piece(lib, eng, eng.current_piece, r_seed, horizon, rollout_mode, gamma)
        ret_new = _rollout_from_piece(lib, eng, new_p, r_seed, horizon, rollout_mode, gamma)
        diffs.append(ret_new - ret_cur)
    return sum(diffs) / len(diffs)


def _calibrate_worker(args_tuple: tuple[Any, ...]) -> list[dict[str, Any]]:
    models, seeds, gamma, search_mode, max_per_bucket_worker, n_rollouts, horizon, rollout_mode = args_tuple
    from engine import UniteEngine
    from engine.fast_sim import FastState
    from engine.models import Action

    lib = load_probe_lib(models)
    samples: list[dict[str, Any]] = []
    bucket_counts: dict[str, int] = defaultdict(int)

    for s in seeds:
        rng = random.Random(s * 1009 + 7)
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        while not eng.game_over and eng.turn < 3000:
            p = eng.current_piece
            assert p is not None
            emp = eng.empty_count()
            rr_left = eng.rerolls_left
            st = FastState.from_engine(eng)
            g_arr = (ctypes.c_int8 * 25)(*st.grid)
            t_arr = (ctypes.c_int32 * 25)(*st.tags)

            oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
            res_k = lib.td_select_action_v31(
                g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
                ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
                ctypes.c_int(rr_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
                ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0), ctypes.c_int(9),
                ctypes.byref(oi1), ctypes.byref(oi2),
            )
            if res_k == 2:
                act = Action(kind="reroll")
            elif res_k == 0:
                act = Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
            else:
                act = Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))

            if 3 <= emp <= 13:
                bkt = "3..6" if emp <= 6 else ("7..9" if emp <= 9 else "10..13")
                sample_prob = 0.22 if bkt == "3..6" else (0.09 if bkt == "7..9" else 0.04)
                if bucket_counts[bkt] < max_per_bucket_worker and rng.random() < sample_prob:
                    c_o, e_o = ctypes.c_double(), ctypes.c_double()
                    c_2, e_2 = ctypes.c_double(), ctypes.c_double()
                    c_3, e_3 = ctypes.c_double(), ctypes.c_double()
                    lib.td_probe_reroll_e010(
                        g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
                        ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
                        ctypes.c_int(search_mode), ctypes.c_double(gamma),
                        ctypes.byref(c_o), ctypes.byref(e_o),
                        ctypes.byref(c_2), ctypes.byref(e_2),
                        ctypes.byref(c_3), ctypes.byref(e_3),
                    )
                    m_orig = e_o.value - c_o.value
                    m_sym2 = e_2.value - c_2.value
                    m_sym3 = e_3.value - c_3.value
                    m_roll = (
                        _paired_crn_rollout_margin(lib, eng, n_rollouts, horizon, rollout_mode, gamma, rng)
                        if n_rollouts > 0
                        else None
                    )
                    active_th = 120.0 if rr_left >= 3 else (80.0 if rr_left == 2 else (50.0 if rr_left == 1 else None))
                    samples.append({
                        "seed": s,
                        "turn": eng.turn,
                        "empty": emp,
                        "bucket": bkt,
                        "rerolls_left": rr_left,
                        "passed_gate": (emp <= 9 and rr_left > 0),
                        "actual_action": "reroll" if res_k == 2 else "place",
                        "active_thresh": active_th,
                        "is_double": p.kind == "double",
                        "margin_orig": round(m_orig, 2),
                        "margin_sym2": round(m_sym2, 2),
                        "margin_sym3": round(m_sym3, 2),
                        "margin_rollout": round(m_roll, 2) if m_roll is not None else None,
                        "bias_vs_sym2": round(m_orig - m_sym2, 2),
                        "bias_vs_sym3": round(m_orig - m_sym3, 2),
                        "bias_vs_rollout": round(m_orig - m_roll, 2) if m_roll is not None else None,
                    })
                    bucket_counts[bkt] += 1

            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action on seed {s}: {res.error_message}")

        if all(bucket_counts[b] >= max_per_bucket_worker for b in ("3..6", "7..9", "10..13")):
            break

    return samples


def cluster_boot_mean_ci(sub: list[dict[str, Any]], key: str, n_boot: int = 2000) -> dict[str, Any]:
    """Seed-clustered bootstrap (resamples games with replacement) for correlated turn samples."""
    by_seed: dict[int, list[float]] = defaultdict(list)
    all_vals: list[float] = []
    for x in sub:
        v = x.get(key)
        if v is not None:
            by_seed[int(x["seed"])].append(float(v))
            all_vals.append(float(v))
    if not all_vals:
        return {"mean": None, "ci_lo": None, "ci_hi": None, "med": None, "n_seeds": 0}
    seeds = sorted(by_seed)
    mean_v = sum(all_vals) / len(all_vals)
    med_v = float(statistics.median(all_vals))
    rng = random.Random(2026)
    boots: list[float] = []
    k_seeds = len(seeds)
    for _ in range(n_boot):
        picked = rng.choices(seeds, k=k_seeds)
        tot = 0.0
        cnt = 0
        for sd in picked:
            vals = by_seed[sd]
            tot += sum(vals)
            cnt += len(vals)
        boots.append(tot / max(1, cnt))
    boots.sort()
    return {
        "mean": round(mean_v, 2),
        "ci_lo": round(boots[int(0.025 * n_boot)], 2),
        "ci_hi": round(boots[int(0.975 * n_boot)], 2),
        "med": round(med_v, 2),
        "n_seeds": k_seeds,
    }


def run_calibration(
    gamma: float,
    search_mode: int,
    n_games: int,
    max_per_bucket: int,
    n_rollouts: int,
    horizon: int,
    rollout_mode: int,
    workers: int,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v3_final = json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))
    models = v3_final["dev_champ"]["models"]

    t0 = time.perf_counter()
    seeds = list(range(31001, 31001 + n_games))
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    per_worker_cap = max(1, (max_per_bucket + len(chunks) - 1) // len(chunks))
    procs = []
    part_files: list[Path] = []
    for idx, ch in enumerate(chunks):
        pf = OUT_DIR / f"_e010a_m{search_mode}_part{idx}.jsonl"
        part_files.append(pf)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--calibrate-worker",
            "--models-json", json.dumps(models),
            "--seeds-json", json.dumps(ch),
            "--gamma", str(gamma),
            "--search-mode", str(search_mode),
            "--max-per-bucket", str(per_worker_cap),
            "--rollout-samples", str(n_rollouts),
            "--rollout-horizon", str(horizon),
            "--rollout-mode", str(rollout_mode),
            "--worker-out", str(pf),
        ]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError(f"E-010a calibrate worker failed (rc={p.returncode})")
    samples: list[dict[str, Any]] = []
    for pf in part_files:
        for line in pf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(json.loads(line))
        pf.unlink(missing_ok=True)
    samples.sort(key=lambda x: (x["seed"], x["turn"]))

    dt = time.perf_counter() - t0
    report: dict[str, Any] = {
        "gamma": gamma,
        "search_mode": search_mode,
        "rollout_cfg": {"n_rollouts": n_rollouts, "horizon": horizon, "rollout_mode": rollout_mode},
        "n_samples": len(samples),
        "n_seeds": len({x["seed"] for x in samples}),
        "wall_sec": round(dt, 1),
        "notes": [
            "At 2-ply, Q_cur is exact over all legal placements while EV_reroll truncates to beam=2; "
            "bias_vs_sym2 specifically measures EV_reroll beam=2 truncation loss.",
            "bias_vs_sym3 is an approximation-to-approximation reference (root=6/inner=2), not ground truth.",
            "bias_vs_rollout compares production margin against paired CRN K-turn rollouts (rerolls=0), "
            "capturing both search truncation and multi-turn leaf valuation error.",
            "All CIs use seed-clustered bootstrap (resampling games, not dependent turns).",
        ],
        "by_bucket": {},
        "by_rerolls_left_ingate": {},
    }

    print(
        f"=== E-010a Reroll Calibration (gamma={gamma}, mode={search_mode}, "
        f"rollout={n_rollouts}x{horizon}t@m{rollout_mode}, n={len(samples)} across {report['n_seeds']} games, {dt:.1f}s) ==="
    )
    print("Note: bias_vs_sym2 = EV_reroll beam=2 truncation loss (Q_cur exact at 2-ply); sym3 = approx ref only.")
    print("      bias_vs_rollout = production margin minus paired CRN K-turn rollout empirical marginal.")
    print(
        f"\n{'Group':16s} | {'n(g)':>8s} | {'vs Sym2 (cluster 95%CI)':>24s} | "
        f"{'vs Rollout (cluster 95%CI)':>26s} | {'vs Sym3(ref)':>13s} | {'Flip(act-th)':>12s}"
    )
    print("-" * 112)

    groups = [
        ("in-gate 3..6", [x for x in samples if x["bucket"] == "3..6"]),
        ("in-gate 7..9", [x for x in samples if x["bucket"] == "7..9"]),
        ("IN-GATE (<=9)", [x for x in samples if x["empty"] <= 9]),
        ("COUNTERF (>9)", [x for x in samples if x["empty"] > 9]),
    ]
    for gname, sub in groups:
        if not sub:
            continue
        b2 = cluster_boot_mean_ci(sub, "bias_vs_sym2")
        br = cluster_boot_mean_ci(sub, "bias_vs_rollout")
        b3 = cluster_boot_mean_ci(sub, "bias_vs_sym3")
        elig = [x for x in sub if x["active_thresh"] is not None]
        flips = sum(
            (x["margin_orig"] > x["active_thresh"]) != (x["margin_sym2"] > x["active_thresh"])
            for x in elig
        )
        flips_roll = (
            sum(
                (x["margin_orig"] > x["active_thresh"]) != (x["margin_rollout"] > x["active_thresh"])
                for x in elig
                if x["margin_rollout"] is not None
            )
            if n_rollouts > 0
            else None
        )
        report["by_bucket"][gname] = {
            "n": len(sub),
            "n_seeds": b2["n_seeds"],
            "bias_vs_sym2": b2,
            "bias_vs_rollout": br,
            "bias_vs_sym3_ref": b3,
            "flip_vs_sym2_active_th": f"{flips}/{len(elig)}",
            "flip_vs_rollout_active_th": f"{flips_roll}/{len(elig)}" if flips_roll is not None else None,
        }
        s_r = f"{br['mean']:+6.1f} [{br['ci_lo']:+6.1f},{br['ci_hi']:+6.1f}]" if br["mean"] is not None else "n/a"
        print(
            f"{gname:16s} | {len(sub):3d}({b2['n_seeds']:2d}) | "
            f"{b2['mean']:+6.1f} [{b2['ci_lo']:+5.1f},{b2['ci_hi']:+5.1f}] | "
            f"{s_r:>26s} | {b3['mean']:+7.1f} (med{b3['med']:+5.0f}) | "
            f"{flips:2d}/{len(elig):3d} (r:{flips_roll if flips_roll is not None else '-'})"
        )

    print("\nConditional Breakdown by rerolls_left (in-gate empty<=9 only):")
    for rr in (3, 2, 1, 0):
        sub = [x for x in samples if x["empty"] <= 9 and x["rerolls_left"] == rr]
        if not sub:
            continue
        b2 = cluster_boot_mean_ci(sub, "bias_vs_sym2")
        br = cluster_boot_mean_ci(sub, "bias_vs_rollout")
        n_rr_act = sum(x["actual_action"] == "reroll" for x in sub)
        report["by_rerolls_left_ingate"][str(rr)] = {
            "n": len(sub), "actual_rerolls": n_rr_act, "bias_vs_sym2": b2, "bias_vs_rollout": br
        }
        sr = f"{br['mean']:+6.1f} [{br['ci_lo']:+6.1f},{br['ci_hi']:+6.1f}]" if br["mean"] is not None else "n/a"
        print(f"  rr_left={rr}: n={len(sub):3d} (actual_reroll={n_rr_act:2d}) | vs_sym2={b2['mean']:+6.1f} | vs_rollout={sr}")

    gtag = f"g{int(round(gamma * 1000)):04d}"
    out_path = OUT_DIR / f"e010a_calibration_m{search_mode}_{gtag}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / f"e010a_samples_m{search_mode}_{gtag}.jsonl").write_text(
        "\n".join(json.dumps(x) for x in samples) + "\n", encoding="utf-8"
    )
    print(f"\nSaved report to {out_path}")


def run_gate(gamma: float, split: str, mode: int, rmax_list: list[int], workers: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gtag = f"g{int(round(gamma * 1000)):04d}"
    files: dict[int, Path] = {}
    for rme in rmax_list:
        label = f"e010b_{split}_m{mode}_{gtag}_e{rme}"
        jsonl = OUT_DIR / f"{label}.jsonl"
        if jsonl.exists():
            print(f"[SKIP CACHED] {jsonl}", flush=True)
        else:
            cmd = [
                sys.executable, str(V4_EVAL_DIR / "v4_eval.py"),
                "--label", label, "--split", split, "--out-dir", str(OUT_DIR),
                "--search-mode", str(mode), "--gamma", str(gamma),
                "--rmax-emp", str(rme), "--workers", str(workers),
            ]
            rc = subprocess.run(cmd, check=False).returncode
            if rc != 0:
                raise RuntimeError(f"v4_eval failed for {label} (rc={rc})")
        files[rme] = jsonl

    base_rme = rmax_list[0]
    base_rows = load_jsonl(files[base_rme])
    summary: dict[str, Any] = {"gamma": gamma, "split": split, "mode": mode, "comparisons": {}}
    for rme in rmax_list[1:]:
        res = compare_paired(load_jsonl(files[rme]), base_rows)
        summary["comparisons"][f"e{rme}_vs_e{base_rme}"] = res
        print("\n" + format_report(f"rmax_emp={rme}", f"rmax_emp={base_rme}", res), flush=True)

    out_path = OUT_DIR / f"e010b_{split}_m{mode}_{gtag}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="E-010 Reroll Calibration & Empty-Gate Ablation")
    ap.add_argument("--calibrate-worker", action="store_true")
    ap.add_argument("--part", choices=["calibrate", "gate", "gate-val"], default=None)
    ap.add_argument("--gamma", type=float, default=0.992, help="Default 0.992 (V3.1 champion baseline)")
    ap.add_argument("--search-mode", type=int, default=3, help="Default 3 (deployment search mode)")
    ap.add_argument("--n-games", type=int, default=40)
    ap.add_argument("--max-per-bucket", type=int, default=80)
    ap.add_argument("--rollout-samples", type=int, default=12, help="Paired CRN new-piece rollouts per point")
    ap.add_argument("--rollout-horizon", type=int, default=30, help="Rollout turns before leaf eval")
    ap.add_argument("--rollout-mode", type=int, default=1, help="Search mode inside rollout (1=fast 2-ply)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cand-rmax", type=int, default=13)
    ap.add_argument("--models-json", type=str, default=None)
    ap.add_argument("--seeds-json", type=str, default=None)
    ap.add_argument("--worker-out", type=Path, default=None)
    args = ap.parse_args()

    if args.calibrate_worker:
        rows = _calibrate_worker((
            json.loads(args.models_json),
            json.loads(args.seeds_json),
            args.gamma,
            args.search_mode,
            args.max_per_bucket,
            args.rollout_samples,
            args.rollout_horizon,
            args.rollout_mode,
        ))
        args.worker_out.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
        return

    if not args.part:
        ap.error("--part is required")
    if args.part == "calibrate":
        run_calibration(
            args.gamma, args.search_mode, args.n_games, args.max_per_bucket,
            args.rollout_samples, args.rollout_horizon, args.rollout_mode, args.workers,
        )
    elif args.part == "gate":
        run_gate(args.gamma, "tune", 2, [9, 13, 25], args.workers)
    else:
        run_gate(args.gamma, "val", 3, [9, args.cand_rmax], args.workers)


if __name__ == "__main__":
    main()
