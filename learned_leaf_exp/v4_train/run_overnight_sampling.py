"""Overnight Multi-Purpose `tune` Sampler ("一鱼四吃" — Strictly Zero Leakage).

Runs ONLY on official V4 `tune` seeds (31001..31200) — NEVER touches `val` or `report_sealed`.
From a single shared full-board trajectory collection pass (8 parallel workers), builds:
  1. E-019 Stop-Drop Case-Control Library (`datasets/e019_stopdrop_case_control.jsonl`):
       Excursions entering empty in {4,5,6}, stratified 1:1 balanced between
       case (reached empty==1 or died) vs control (recovered to empty>=9), with full grid + tags.
  2. E-018 Distillation & Ranking Pool (`datasets/e018_distill_pool.jsonl`):
       ~1,500 high-value tight/3+star/pair-order states labeled with Mode 3 teacher vs Mode 0 leaf
       best move & disagreement flags, directly ready for Phase 4 Ranking/Value Distillation.
  3. Two-Stage Tactical Micro-Bench v2 (`../v4_eval/tactical_bench_v2.json`):
       Stage 1 (Mode 0 x 16 CRN) filters out trivial puzzles -> Stage 2 (Mode 1 x 24 CRN)
       locks 60-80 high-confidence puzzles (regret >= 12t, 95% CI > 0) and benchmarks
       V3.1 vs V4.1 champion vs weak baseline to verify discrimination.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_EVAL_DIR = ROOT / "learned_leaf_exp" / "v4_eval"
LIB_PATH = V4_TRAIN_DIR / "libtd_v4_1.dylib"
DATASETS_DIR = V4_TRAIN_DIR / "datasets"
PHASE3B_SUMMARY = V4_TRAIN_DIR / "phase3b_summary.json"
V3_FINAL_JSON = ROOT / "learned_leaf_exp/v3_multistage/v3_final.json"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from splits import get_seeds  # noqa: E402
from v4_eval import _resolve_model_paths, load_lib  # noqa: E402


def _get_champion_config() -> tuple[str, list[str], list[float] | None]:
    """Load Phase 3B champion models + scales if available, else fall back to V3.1."""
    if PHASE3B_SUMMARY.exists():
        data = json.loads(PHASE3B_SUMMARY.read_text(encoding="utf-8"))
        winner = data.get("mode3_winner")
        m4 = data.get("mode4_confirmation") or {}
        if winner:
            meta_p = V4_TRAIN_DIR / "evals" / "phase3b" / f"{winner}.meta.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                cfg = meta["config"]
                return winner, cfg["models"], cfg.get("slot_scales")
        if m4.get("label"):
            meta_p = V4_TRAIN_DIR / "evals" / "phase3b" / f"{m4['label']}.meta.json"
            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                cfg = meta["config"]
                return m4["label"], cfg["models"], cfg.get("slot_scales")
    v3 = json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))
    return "V31_fallback", _resolve_model_paths(v3["dev_champ"]["models"]), None


def _select_action(
    lib: ctypes.CDLL,
    grid: list[int],
    tags: list[int],
    next_tag: int,
    empty_count: int,
    is_double: int,
    n1: int,
    n2: int,
    rr_left: int,
    search_mode: int,
    gamma: float = 0.992,
) -> tuple[int, int, int]:
    g_arr = (ctypes.c_int8 * 25)(*grid)
    t_arr = (ctypes.c_int32 * 25)(*tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    act = lib.td_select_action_v31(
        g_arr, t_arr, ctypes.c_int32(next_tag), ctypes.c_int32(empty_count),
        ctypes.c_int(is_double), ctypes.c_int(n1), ctypes.c_int(n2),
        ctypes.c_int(rr_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
        ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0), ctypes.c_int(9),
        ctypes.byref(oi1), ctypes.byref(oi2),
    )
    return int(act), int(oi1.value), int(oi2.value)


def collect_worker(
    models: list[str],
    slot_scales: list[float] | None,
    seeds: list[int],
    search_mode: int,
    out_stopdrop: Path,
    out_cands: Path,
) -> None:
    from engine import STAR_NUM, UniteEngine
    from engine.fast_sim import FastState
    from engine.models import Action

    lib = load_lib(LIB_PATH, models, 0, 45.0, 35.0, slot_scales=slot_scales)
    stopdrop_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []

    for s in seeds:
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        # Track excursions (empty <= 8) for E-019 stop-drop case-control
        in_exc = False
        exc_entry_snap: dict[str, Any] | None = None
        exc_min_emp = 25

        while not eng.game_over and eng.turn < 4000:
            p = eng.current_piece
            assert p is not None
            st = FastState.from_engine(eng)
            emp = st.empty_count
            adj = len(eng.adjacent_empty_pairs())
            stars = sum(1 for v in st.grid if v == STAR_NUM)
            is_d = 1 if p.kind == "double" else 0
            n1, n2 = p.num1, (p.num2 or 0)

            snap = {
                "seed": s,
                "turn": int(eng.turn),
                "grid": list(st.grid),
                "tags": list(st.tags),
                "next_tag": int(st.tag_counter + 1),
                "empty": int(emp),
                "adj_empty": int(adj),
                "is_open": int(adj > 0),
                "stars": int(stars),
                "rerolls_left": int(eng.rerolls_left),
                "is_double": is_d,
                "n1": int(n1),
                "n2": int(n2),
            }

            # Excursion tracking for E-019
            if emp <= 8:
                if not in_exc:
                    in_exc = True
                    exc_min_emp = emp
                    exc_entry_snap = None
                else:
                    if emp < exc_min_emp:
                        exc_min_emp = emp
                if exc_entry_snap is None and emp in (4, 5, 6):
                    exc_entry_snap = dict(snap)
            elif in_exc and emp >= 9:
                if exc_entry_snap is not None:
                    exc_entry_snap["outcome"] = "case" if exc_min_emp <= 1 else "control"
                    exc_entry_snap["exc_min_empty"] = int(exc_min_emp)
                    stopdrop_rows.append(exc_entry_snap)
                in_exc = False
                exc_entry_snap = None
                exc_min_emp = 25

            act_k, i1, i2 = _select_action(
                lib, list(st.grid), list(st.tags), st.tag_counter + 1, emp,
                is_d, n1, n2, eng.rerolls_left, search_mode,
            )

            # Collect candidate states for E-018 distillation & tactical bench v2
            # Focus on decision-time visible high-leverage zones (zero outcome leakage):
            if emp <= 12 and (stars >= 2 or emp <= 7 or is_d == 1):
                if (stars >= 3 and emp <= 12) or emp <= 6 or (eng.turn % 3 == 0):
                    cand = dict(snap)
                    cand["played_act"] = [act_k, i1, i2]
                    cand_rows.append(cand)

            if act_k == 2:
                act = Action(kind="reroll")
            elif act_k == 0:
                act = Action(kind="place_single", first=(i1 % 5, i1 // 5))
            else:
                act = Action(kind="place_pair", first=(i1 % 5, i1 // 5), second=(i2 % 5, i2 // 5))

            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action on seed {s}: {res.error_message}")

        # If game ended while inside an excursion, record as case
        if in_exc and exc_entry_snap is not None:
            exc_entry_snap["outcome"] = "case"
            exc_entry_snap["exc_min_empty"] = 0
            stopdrop_rows.append(exc_entry_snap)

    out_stopdrop.write_text("\n".join(json.dumps(r) for r in stopdrop_rows) + ("\n" if stopdrop_rows else ""), encoding="utf-8")
    out_cands.write_text("\n".join(json.dumps(r) for r in cand_rows) + ("\n" if cand_rows else ""), encoding="utf-8")


def label_distill_worker(
    models: list[str],
    slot_scales: list[float] | None,
    in_cands: Path,
    out_labeled: Path,
) -> None:
    lib = load_lib(LIB_PATH, models, 0, 45.0, 35.0, slot_scales=slot_scales)
    rows = [json.loads(ln) for ln in in_cands.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        leaf_act = _select_action(
            lib, r["grid"], r["tags"], r["next_tag"], r["empty"],
            r["is_double"], r["n1"], r["n2"], r["rerolls_left"], search_mode=0,
        )
        teacher_act = _select_action(
            lib, r["grid"], r["tags"], r["next_tag"], r["empty"],
            r["is_double"], r["n1"], r["n2"], r["rerolls_left"], search_mode=3,
        )
        r["leaf_act"] = list(leaf_act)
        r["teacher_act"] = list(teacher_act)
        r["disagree"] = int(leaf_act != teacher_act)
        r["pair_flip"] = int(
            r["is_double"] == 1
            and leaf_act[0] == 1 and teacher_act[0] == 1
            and leaf_act[1] == teacher_act[2] and leaf_act[2] == teacher_act[1]
        )
        out_rows.append(r)
    out_labeled.write_text("\n".join(json.dumps(r) for r in out_rows) + ("\n" if out_rows else ""), encoding="utf-8")


def _crn_rollout_diff(
    lib: ctypes.CDLL,
    state_row: dict[str, Any],
    act_a: tuple[int, int, int],
    act_b: tuple[int, int, int],
    n_reps: int,
    rollout_mode: int,
    base_seed: int,
) -> tuple[float, float]:
    """Return (mean_turn_diff_a_minus_b, ci95_half_width) via paired CRN rollouts."""
    from engine.fast_sim import FastState, apply_placement

    def sim_branch(act: tuple[int, int, int], rng_seed: int) -> int:
        rng = random.Random(rng_seed)
        rr = int(state_row["rerolls_left"])
        st = FastState(
            grid=list(state_row["grid"]),
            tags=list(state_row["tags"]),
            tag_counter=int(state_row["next_tag"]) - 1,
            score=0,
            rerolls_left=rr,
            empty_count=int(state_row["empty"]),
        )
        turns = 0
        if act[0] == 2:
            rr = max(0, rr - 1)
        else:
            st, _, _, _ = apply_placement(st, act[1], state_row["n1"], act[2] if act[0] == 1 else -1, state_row["n2"] if act[0] == 1 else 0)
            turns += 1

        while st.empty_count > 0 and turns < 250:
            # Check open board
            open_b = False
            for y in range(5):
                for x in range(5):
                    idx = y * 5 + x
                    if st.grid[idx] == 0:
                        if (x + 1 < 5 and st.grid[idx + 1] == 0) or (y + 1 < 5 and st.grid[idx + 5] == 0):
                            open_b = True
                            break
                if open_b:
                    break
            # Draw piece
            for _ in range(4):
                if (not open_b) or rng.randint(0, 2) == 0:
                    is_d, n1, n2 = 0, rng.randint(1, 6), 0
                else:
                    is_d = 1
                    a = rng.randint(1, 6)
                    b = rng.randint(1, 5)
                    if b >= a:
                        b += 1
                    n1, n2 = (a, b) if a < b else (b, a)
                ak, i1, i2 = _select_action(
                    lib, st.grid, st.tags, st.tag_counter + 1, st.empty_count,
                    is_d, n1, n2, rr, rollout_mode,
                )
                if ak == 2 and rr > 0:
                    rr -= 1
                    continue
                st, _, _, _ = apply_placement(st, i1, n1, i2 if ak == 1 else -1, n2 if ak == 1 else 0)
                turns += 1
                break
        return turns

    diffs: list[float] = []
    for k in range(n_reps):
        sd = base_seed + k * 7919
        ta = sim_branch(act_a, sd)
        tb = sim_branch(act_b, sd)
        diffs.append(float(ta - tb))

    mean_d = sum(diffs) / len(diffs)
    if len(diffs) > 1:
        var = sum((x - mean_d) ** 2 for x in diffs) / (len(diffs) - 1)
        ci95 = 1.96 * math.sqrt(var / len(diffs))
    else:
        ci95 = 0.0
    return mean_d, ci95


def bench_worker(
    models: list[str],
    slot_scales: list[float] | None,
    in_cands: Path,
    out_puzzles: Path,
) -> None:
    lib = load_lib(LIB_PATH, models, 0, 45.0, 35.0, slot_scales=slot_scales)
    rows = [json.loads(ln) for ln in in_cands.read_text(encoding="utf-8").splitlines() if ln.strip()]
    verified: list[dict[str, Any]] = []

    for idx, r in enumerate(rows):
        t_act = tuple(r["teacher_act"])
        l_act = tuple(r["leaf_act"])
        if t_act == l_act:
            continue
        # Stage 1: fast Mode 0 x 16 CRN screen
        m1, ci1 = _crn_rollout_diff(lib, r, t_act, l_act, n_reps=16, rollout_mode=0, base_seed=910000 + idx * 100)
        if m1 < 8.0 or (m1 - ci1) <= 0.0:
            continue
        # Stage 2: stronger Mode 1 x 24 CRN verification (avoids 1-ply blindspot false positives)
        m2, ci2 = _crn_rollout_diff(lib, r, t_act, l_act, n_reps=24, rollout_mode=1, base_seed=950000 + idx * 100)
        if m2 >= 12.0 and (m2 - ci2) > 0.0:
            puz = {
                "seed": r["seed"],
                "turn": r["turn"],
                "grid": r["grid"],
                "tags": r["tags"],
                "next_tag": r["next_tag"],
                "empty": r["empty"],
                "stars": r["stars"],
                "rerolls_left": r["rerolls_left"],
                "is_double": r["is_double"],
                "n1": r["n1"],
                "n2": r["n2"],
                "best_act": list(t_act),
                "wrong_act": list(l_act),
                "pair_flip": r.get("pair_flip", 0),
                "crn_m0_diff": round(m1, 2),
                "crn_m1_diff": round(m2, 2),
                "crn_m1_ci95": round(ci2, 2),
            }
            verified.append(puz)

    out_puzzles.write_text("\n".join(json.dumps(p) for p in verified) + ("\n" if verified else ""), encoding="utf-8")


def eval_bench_v2(puzzles: list[dict[str, Any]], label: str, models: list[str], slot_scales: list[float] | None = None) -> dict[str, Any]:
    lib = load_lib(LIB_PATH, models, 0, 45.0, 35.0, slot_scales=slot_scales)
    hits = 0
    for p in puzzles:
        act = list(_select_action(
            lib, p["grid"], p["tags"], p["next_tag"], p["empty"],
            p["is_double"], p["n1"], p["n2"], p["rerolls_left"], search_mode=0,
        ))
        if act == p["best_act"]:
            hits += 1
    rate = round(100.0 * hits / max(1, len(puzzles)), 1)
    return {"label": label, "hits": hits, "total": len(puzzles), "acc_pct": rate}


def run_master(workers: int) -> None:
    t0 = time.perf_counter()
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = DATASETS_DIR / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    champ_label, champ_models, champ_scales = _get_champion_config()
    tune_seeds = get_seeds("tune", allow_sealed=False)
    print(f"[{time.strftime('%H:%M:%S')}] === START Overnight Multi-Purpose Sampler (tune 200 seeds, champ={champ_label}) ===", flush=True)

    # 1. Parallel full-board collection on tune (200 games, Mode 2)
    chunks = [tune_seeds[i::workers] for i in range(workers)]
    procs = []
    sd_parts: list[Path] = []
    cd_parts: list[Path] = []
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        ps = tmp_dir / f"stopdrop_p{idx}.jsonl"
        pc = tmp_dir / f"cands_p{idx}.jsonl"
        sd_parts.append(ps)
        cd_parts.append(pc)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "collect",
            "--models-json", json.dumps(champ_models),
            "--seeds-json", json.dumps(ch),
            "--out-a", str(ps),
            "--out-b", str(pc),
        ]
        if champ_scales is not None:
            cmd.extend(["--slot-scales-json", json.dumps(champ_scales)])
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("collect worker failed")

    all_sd: list[dict[str, Any]] = []
    for pf in sd_parts:
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_sd.append(json.loads(ln))
        pf.unlink(missing_ok=True)

    all_cands: list[dict[str, Any]] = []
    for pf in cd_parts:
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_cands.append(json.loads(ln))
        pf.unlink(missing_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] Collected {len(all_sd)} stop-drop excursions & {len(all_cands)} tight candidates from tune.", flush=True)

    # Strict tune seed-half isolation (SHARED_SAMPLING_PLAN §6):
    #   train/distill half: 31001..31140 (140 seeds) -> E-019 stop-drop + E-018 distill pool ONLY
    #   probe/bench half:   31141..31200 (60 seeds)  -> tactical_bench_v2 ONLY (zero seed overlap)
    TRAIN_SEED_MAX = 31140
    sd_train = [r for r in all_sd if r["seed"] <= TRAIN_SEED_MAX]
    cands_train = [r for r in all_cands if r["seed"] <= TRAIN_SEED_MAX]
    cands_probe = [r for r in all_cands if r["seed"] > TRAIN_SEED_MAX]

    # 2. Build E-019 1:1 stratified case-control library (train half ONLY)
    rng = random.Random(20261212)
    strata: dict[tuple[int, int, int], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"case": [], "control": []})
    for r in sd_train:
        key = (r["empty"], min(r["stars"], 3), r["is_open"])
        strata[key][r["outcome"]].append(r)

    balanced_e019: list[dict[str, Any]] = []
    for key, grp in sorted(strata.items()):
        n_pair = min(len(grp["case"]), len(grp["control"]))
        if n_pair == 0:
            continue
        rng.shuffle(grp["case"])
        rng.shuffle(grp["control"])
        balanced_e019.extend(grp["case"][:n_pair])
        balanced_e019.extend(grp["control"][:n_pair])

    e019_path = DATASETS_DIR / "e019_stopdrop_case_control.jsonl"
    e019_path.write_text("\n".join(json.dumps(r) for r in balanced_e019) + ("\n" if balanced_e019 else ""), encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] Saved E-019 Stop-Drop Case-Control (seeds <= {TRAIN_SEED_MAX}): {len(balanced_e019)} balanced states ({len(balanced_e019)//2} pairs) -> {e019_path.name}", flush=True)

    # 3. Sample diverse candidates separately from train half (E-018) and probe half (bench v2)
    def _select_stratified(pool: list[dict[str, Any]], cap_star: int, cap_crisis: int, cap_other: int, total_cap: int) -> list[dict[str, Any]]:
        pool_copy = list(pool)
        rng.shuffle(pool_copy)
        p_star = [r for r in pool_copy if r["stars"] >= 3 and r["empty"] <= 12]
        p_crisis = [r for r in pool_copy if r["empty"] <= 6 and not (r["stars"] >= 3)]
        p_other = [r for r in pool_copy if r["empty"] > 6 and r["stars"] < 3]
        sel = p_star[:cap_star] + p_crisis[:cap_crisis] + p_other[:cap_other]
        if len(sel) < total_cap:
            used_keys = {(r["seed"], r["turn"]) for r in sel}
            for r in pool_copy:
                if (r["seed"], r["turn"]) not in used_keys:
                    sel.append(r)
                    used_keys.add((r["seed"], r["turn"]))
                    if len(sel) >= total_cap:
                        break
        return sel

    selected_train = _select_stratified(cands_train, 520, 520, 360, 1400)
    selected_probe = _select_stratified(cands_probe, 180, 180, 90, 450)
    selected_all = selected_train + selected_probe

    c_chunks = [selected_all[i::workers] for i in range(workers)]
    procs = []
    lbl_parts: list[Path] = []
    for idx, ch in enumerate(c_chunks):
        if not ch:
            continue
        pin = tmp_dir / f"distill_in_p{idx}.jsonl"
        pout = tmp_dir / f"distill_out_p{idx}.jsonl"
        pin.write_text("\n".join(json.dumps(r) for r in ch) + "\n", encoding="utf-8")
        lbl_parts.append(pout)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "distill",
            "--models-json", json.dumps(champ_models),
            "--in-a", str(pin),
            "--out-a", str(pout),
        ]
        if champ_scales is not None:
            cmd.extend(["--slot-scales-json", json.dumps(champ_scales)])
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("distill worker failed")

    all_labeled: list[dict[str, Any]] = []
    for idx, pf in enumerate(lbl_parts):
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_labeled.append(json.loads(ln))
        pf.unlink(missing_ok=True)
        (tmp_dir / f"distill_in_p{idx}.jsonl").unlink(missing_ok=True)

    distill_rows = [r for r in all_labeled if r["seed"] <= TRAIN_SEED_MAX]
    probe_rows = [r for r in all_labeled if r["seed"] > TRAIN_SEED_MAX]

    e018_path = DATASETS_DIR / "e018_distill_pool.jsonl"
    e018_path.write_text("\n".join(json.dumps(r) for r in distill_rows) + ("\n" if distill_rows else ""), encoding="utf-8")
    n_disagree = sum(r["disagree"] for r in distill_rows)
    n_pflip = sum(r["pair_flip"] for r in distill_rows)
    print(f"[{time.strftime('%H:%M:%S')}] Saved E-018 Distillation Pool (seeds <= {TRAIN_SEED_MAX}): {len(distill_rows)} states (disagree={n_disagree}, pair_flip={n_pflip}) -> {e018_path.name}", flush=True)

    # 4. Build Two-Stage Tactical Micro-Bench v2 STRICTLY from probe half (31141..31200)
    disagree_pool = [r for r in probe_rows if r["disagree"] == 1]
    rng.shuffle(disagree_pool)
    bench_inputs = disagree_pool[:240]
    b_chunks = [bench_inputs[i::workers] for i in range(workers)]
    procs = []
    b_parts: list[Path] = []
    for idx, ch in enumerate(b_chunks):
        if not ch:
            continue
        pin = tmp_dir / f"bench_in_p{idx}.jsonl"
        pout = tmp_dir / f"bench_out_p{idx}.jsonl"
        pin.write_text("\n".join(json.dumps(r) for r in ch) + "\n", encoding="utf-8")
        b_parts.append(pout)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "bench",
            "--models-json", json.dumps(champ_models),
            "--in-a", str(pin),
            "--out-a", str(pout),
        ]
        if champ_scales is not None:
            cmd.extend(["--slot-scales-json", json.dumps(champ_scales)])
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("bench worker failed")

    puzzles: list[dict[str, Any]] = []
    for idx, pf in enumerate(b_parts):
        for ln in pf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                puzzles.append(json.loads(ln))
        pf.unlink(missing_ok=True)
        (tmp_dir / f"bench_in_p{idx}.jsonl").unlink(missing_ok=True)

    puzzles.sort(key=lambda x: x["crn_m1_diff"], reverse=True)
    puzzles = puzzles[:80]
    bench_v2_path = V4_EVAL_DIR / "tactical_bench_v2.json"
    bench_v2_path.write_text(
        json.dumps(
            {
                "version": 2,
                "source_split": "tune_probe_half_31141_31200",
                "seed_isolation": "disjoint from e018/e019 train half (31001..31140)",
                "puzzles": puzzles,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Quick discrimination check on tactical_bench_v2
    v3_models = _resolve_model_paths(json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))["dev_champ"]["models"])
    disc_checks = []
    if puzzles:
        disc_checks.append(eval_bench_v2(puzzles, "V3.1_champ", v3_models))
        disc_checks.append(eval_bench_v2(puzzles, champ_label, champ_models, champ_scales))
        weak_m = V4_TRAIN_DIR / "models" / "phase3a_abl" / "P3A_Abl_old9_best.bin"
        if weak_m.exists():
            disc_checks.append(eval_bench_v2(puzzles, "Weak_old9_400k", [str(weak_m)]))

    summary = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "wall_min": round((time.perf_counter() - t0) / 60.0, 1),
        "champion_used": champ_label,
        "seed_split": {
            "train_distill_half": f"31001..{TRAIN_SEED_MAX}",
            "probe_bench_half": f"{TRAIN_SEED_MAX + 1}..31200",
        },
        "e019_stopdrop": {
            "path": str(e019_path),
            "raw_excursions": len(sd_train),
            "balanced_states": len(balanced_e019),
            "balanced_pairs": len(balanced_e019) // 2,
        },
        "e018_distill_pool": {
            "path": str(e018_path),
            "total_states": len(distill_rows),
            "disagree_states": n_disagree,
            "pair_flip_states": n_pflip,
        },
        "tactical_bench_v2": {
            "path": str(bench_v2_path),
            "n_puzzles": len(puzzles),
            "discrimination": disc_checks,
        },
    }
    out_sum = V4_TRAIN_DIR / "overnight_sampling_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] OVERNIGHT SAMPLING DONE in {summary['wall_min']}m -> {out_sum.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Overnight Multi-Purpose tune Sampler")
    ap.add_argument("--worker", type=str, choices=["collect", "distill", "bench"], default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--models-json", type=str, default=None)
    ap.add_argument("--slot-scales-json", type=str, default=None)
    ap.add_argument("--seeds-json", type=str, default=None)
    ap.add_argument("--in-a", type=Path, default=None)
    ap.add_argument("--out-a", type=Path, default=None)
    ap.add_argument("--out-b", type=Path, default=None)
    args = ap.parse_args()

    if args.worker is None:
        run_master(args.workers)
        return

    models = json.loads(args.models_json)
    scales = json.loads(args.slot_scales_json) if args.slot_scales_json else None
    if args.worker == "collect":
        collect_worker(models, scales, json.loads(args.seeds_json), 2, args.out_a, args.out_b)
    elif args.worker == "distill":
        label_distill_worker(models, scales, args.in_a, args.out_a)
    elif args.worker == "bench":
        bench_worker(models, scales, args.in_a, args.out_a)


if __name__ == "__main__":
    main()
