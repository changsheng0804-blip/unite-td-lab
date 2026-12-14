"""T0.1 + T0.1b Unified V4 Evaluation Harness (with Star-Blast Diagnostics & Trace Mode).

Features:
  - Enforces V4 seed splits (tune/val published; report_sealed range kept private locally)
  - Default baseline: V3.1 Champion (Ensemble_Top4, C0=(50,80,120), rmax_emp=9, blend=0, prune=45/35)
  - Full T0.1 + T0.1b per-game & aggregate metrics:
      mean, CI95, P10, P25, P50, max, <600 rate, >=5k, >=10k, turns, score_per_turn,
      blasts, avg_blast_cleared (total cells removed per blast), stranded >=2 / >=3,
      star2_to_blast_turns (mean turns from >=2 stars on board to a blast)
  - Optional --trace mode:
      logs per-turn state (empty, adj_empty, stars, rerolls_left, piece, action, score_delta)
      plus §14 critical-fork detection (simultaneous 6/★ progress move vs normal merge move)
      with §14.2 boundary conditions & post-hoc turns_survived_after.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
V4_EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = V4_EVAL_DIR / "evals"
DEFAULT_LIB_PATH = ROOT / "learned_leaf_exp/v3_1_opt/libtd_v31.dylib"
V3_FINAL_JSON = ROOT / "learned_leaf_exp/v3_multistage/v3_final.json"

if str(V4_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(V4_EVAL_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paired_stats import summarize_single  # noqa: E402
from splits import get_seeds  # noqa: E402


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def load_lib(
    lib_path: Path,
    model_paths: list[str],
    blend_mode: int,
    prune_m4: float,
    prune_m5: float,
    slot_scales: list[float] | None = None,
) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.td_init_tables.argtypes = []
    lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.td_load_weights_slot.restype = ctypes.c_int
    lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
    lib.td_set_blend_mode.argtypes = [ctypes.c_int]
    lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
    lib.td_select_action_v31.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action_v31.restype = ctypes.c_int

    lib.td_init_tables()
    for slot, mp in enumerate(model_paths):
        rc = lib.td_load_weights_slot(mp.encode("utf-8"), ctypes.c_int(slot))
        if rc != 0:
            raise RuntimeError(f"Failed to load model {mp} into slot {slot}: rc={rc}")
    if slot_scales:
        lib.td_set_slot_scale.argtypes = [ctypes.c_int, ctypes.c_double]
        for slot, sc in enumerate(slot_scales):
            lib.td_set_slot_scale(ctypes.c_int(slot), ctypes.c_double(sc))
    lib.td_set_ensemble_count(ctypes.c_int(len(model_paths)))
    lib.td_set_blend_mode(ctypes.c_int(blend_mode))
    lib.td_set_prune_margins(ctypes.c_double(prune_m4), ctypes.c_double(prune_m5))
    return lib


def _board_star_features(grid: list[list[int]]) -> tuple[int, bool, int, bool]:
    """Return (n_stars, stars_connected, max_star_blast_cover, has_6_pair)."""
    stars = [(x, y) for y in range(5) for x in range(5) if grid[y][x] == 7]
    n_stars = len(stars)
    stars_connected = False
    max_cover = 0
    for i, (x1, y1) in enumerate(stars):
        cov = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                nx, ny = x1 + dx, y1 + dy
                if 0 <= nx < 5 and 0 <= ny < 5 and grid[ny][nx] != 0:
                    cov += 1
        if cov > max_cover:
            max_cover = cov
        for x2, y2 in stars[i + 1:]:
            if abs(x1 - x2) + abs(y1 - y2) == 1:
                stars_connected = True

    has_6_pair = False
    for y in range(5):
        for x in range(5):
            if grid[y][x] == 6:
                if (x + 1 < 5 and grid[y][x + 1] == 6) or (y + 1 < 5 and grid[y + 1][x] == 6):
                    has_6_pair = True
                    break
        if has_6_pair:
            break
    return n_stars, stars_connected, max_cover, has_6_pair


def _classify_fork(eng: Any, chosen_action: Any) -> dict[str, Any] | None:
    """Detect §14 critical fork: both a 6/★-progress move and a normal-merge move exist."""
    from engine.fast_sim import FastState, apply_placement

    if chosen_action.kind == "reroll" or eng.current_piece is None:
        return None

    st = FastState.from_engine(eng)
    p = eng.current_piece
    n_stars_before, stars_conn_before, max_cover_before, has_6_pair_before = _board_star_features(eng.grid)
    star_pairs_before = sum(
        1 for y in range(5) for x in range(5)
        if eng.grid[y][x] == 7 and (
            (x + 1 < 5 and eng.grid[y][x + 1] == 7) or (y + 1 < 5 and eng.grid[y + 1][x] == 7)
        )
    )

    # Enumerate legal placement actions via FastState (fast)
    moves: list[tuple[int, int, int, int]] = []
    if p.kind == "single":
        for i in range(25):
            if st.grid[i] == 0:
                moves.append((i, p.num1, -1, 0))
        chosen_key = (chosen_action.first[1] * 5 + chosen_action.first[0], -1)
    else:
        for y in range(5):
            for x in range(5):
                idx = y * 5 + x
                if st.grid[idx] != 0:
                    continue
                if x + 1 < 5 and st.grid[idx + 1] == 0:
                    moves.append((idx, p.num1, idx + 1, p.num2))
                    moves.append((idx + 1, p.num1, idx, p.num2))
                if y + 1 < 5 and st.grid[idx + 5] == 0:
                    moves.append((idx, p.num1, idx + 5, p.num2))
                    moves.append((idx + 5, p.num1, idx, p.num2))
        chosen_key = (
            chosen_action.first[1] * 5 + chosen_action.first[0],
            chosen_action.second[1] * 5 + chosen_action.second[0],
        )

    has_star_move = False
    has_normal_merge = False
    star_move_survives = False
    normal_move_survives = False
    chosen_cat = "other"

    for i1, n1, i2, n2 in moves:
        ns, delta, s_blasts, _ = apply_placement(st, i1, n1, i2, n2)
        if delta == 0:
            continue
        stars_after = sum(1 for v in ns.grid if v == 7)
        did_blast = s_blasts > 0
        made_star = stars_after > n_stars_before
        new_star_pair = False
        if made_star:
            sp_after = 0
            for y in range(5):
                for x in range(5):
                    idx = y * 5 + x
                    if ns.grid[idx] == 7:
                        if x + 1 < 5 and ns.grid[idx + 1] == 7:
                            sp_after += 1
                        if y + 1 < 5 and ns.grid[idx + 5] == 7:
                            sp_after += 1
            new_star_pair = sp_after > star_pairs_before

        is_star_prog = did_blast or made_star or new_star_pair
        if is_star_prog:
            has_star_move = True
            if ns.empty_count > 0:
                star_move_survives = True
            cat = "star_blast" if did_blast else "star_build"
        else:
            has_normal_merge = True
            if ns.empty_count > 0:
                normal_move_survives = True
            cat = "normal_merge"

        if (i1, i2) == chosen_key:
            chosen_cat = cat

    if not (has_star_move and has_normal_merge):
        return None

    return {
        "chosen": chosen_cat,
        "stars_before": n_stars_before,
        "stars_connected": stars_conn_before,
        "max_blast_cover": max_cover_before,
        "has_6_pair": has_6_pair_before,
        "normal_only_survival": normal_move_survives and (not star_move_survives),
    }


def eval_worker(
    lib_path: Path,
    model_paths: list[str],
    gamma: float,
    search_mode: int,
    blend_mode: int,
    prune_m4: float,
    prune_m5: float,
    r1: float, r2: float, r3: float,
    rmax_emp: int,
    seeds: list[int],
    out_file: Path,
    trace_file: Path | None,
    slot_scales: list[float] | None = None,
) -> None:
    from engine import STAR_NUM, UniteEngine
    from engine.fast_sim import FastState
    from engine.models import Action

    lib = load_lib(lib_path, model_paths, blend_mode, prune_m4, prune_m5, slot_scales=slot_scales)
    rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    for s in seeds:
        t0 = time.perf_counter()
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        blasts = 0
        blast_total_removed = 0
        star2_since_turn: int | None = None
        star2_conv_turns: list[int] = []
        game_traces: list[dict[str, Any]] = []

        while not eng.game_over and eng.turn < 5000:
            p = eng.current_piece
            assert p is not None
            empty_before = eng.empty_count()
            adj_before = len(eng.adjacent_empty_pairs())
            stars_before = sum(1 for row in eng.grid for v in row if v == STAR_NUM)
            if stars_before >= 2 and star2_since_turn is None:
                star2_since_turn = eng.turn
            elif stars_before < 2:
                star2_since_turn = None

            st = FastState.from_engine(eng)
            g_arr = (ctypes.c_int8 * 25)(*st.grid)
            t_arr = (ctypes.c_int32 * 25)(*st.tags)
            oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
            res_k = lib.td_select_action_v31(
                g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
                ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
                ctypes.c_int(eng.rerolls_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
                ctypes.c_double(r1), ctypes.c_double(r2), ctypes.c_double(r3), ctypes.c_int(rmax_emp),
                ctypes.byref(oi1), ctypes.byref(oi2),
            )
            if res_k == 2:
                act = Action(kind="reroll")
            elif res_k == 0:
                act = Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
            else:
                act = Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))

            fork_info = _classify_fork(eng, act) if trace_file is not None else None
            turn_before = eng.turn
            rerolls_before = eng.rerolls_left
            piece_str = f"{p.num1}" if p.kind == "single" else f"{p.num1}-{p.num2}"

            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"Illegal action on seed {s}: {res.error_message}")

            turn_blast_removed = 0
            did_blast_this_turn = False
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts += 1
                    did_blast_this_turn = True
                    rem = int(ev["total_removed_count"])
                    blast_total_removed += rem
                    turn_blast_removed += rem

            if did_blast_this_turn and star2_since_turn is not None:
                star2_conv_turns.append(max(1, eng.turn - star2_since_turn))
                stars_after = sum(1 for row in eng.grid for v in row if v == STAR_NUM)
                star2_since_turn = eng.turn if stars_after >= 2 else None

            if trace_file is not None:
                tr: dict[str, Any] = {
                    "seed": s,
                    "turn": turn_before,
                    "empty": empty_before,
                    "adj_empty": adj_before,
                    "stars": stars_before,
                    "rerolls_left": rerolls_before,
                    "piece": piece_str,
                    "action": act.kind,
                    "delta": int(res.score_delta),
                    "blast_rem": turn_blast_removed,
                }
                if fork_info is not None:
                    tr["fork"] = fork_info
                game_traces.append(tr)

        dt = time.perf_counter() - t0
        final_turn = int(eng.turn)
        stranded = sum(1 for y in range(5) for x in range(5) if eng.grid[y][x] == STAR_NUM)
        avg_bc = round(blast_total_removed / blasts, 2) if blasts > 0 else None
        s2b = round(sum(star2_conv_turns) / len(star2_conv_turns), 1) if star2_conv_turns else None
        rows.append({
            "seed": s,
            "score": int(eng.score),
            "turns": final_turn,
            "score_per_turn": round(eng.score / max(1, final_turn), 2),
            "blasts": int(blasts),
            "blast_total_removed": int(blast_total_removed),
            "avg_blast_cleared": avg_bc,
            "stranded": int(stranded),
            "rerolls_used": int(eng.stats.rerolls_used),
            "rerolls_open_board": int(eng.stats.rerolls_used_open_board),
            "rerolls_island": int(eng.stats.rerolls_used_on_island),
            "star2_conversions": len(star2_conv_turns),
            "star2_to_blast_turns": s2b,
            "sec": round(dt, 3),
        })
        if trace_file is not None:
            for tr in game_traces:
                if "fork" in tr:
                    tr["fork"]["turns_after"] = final_turn - tr["turn"]
            trace_rows.extend(game_traces)

    out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if trace_file is not None:
        trace_file.write_text("\n".join(json.dumps(r) for r in trace_rows) + "\n", encoding="utf-8")


def _resolve_model_paths(model_paths: list[str]) -> list[str]:
    """Resolve model paths portably.

    Paths recorded in v3_final.json may be absolute on the original author's
    machine, and the full ``models/`` working directory is not published.
    Fall back by basename to the published champion weights.
    """
    champ_dir = ROOT / "learned_leaf_exp/v3_multistage/champion_weights"
    models_dir = ROOT / "learned_leaf_exp/v3_multistage/models"
    resolved: list[str] = []
    for p in model_paths:
        cand = Path(p)
        if not cand.is_absolute():
            cand = ROOT / cand
        if cand.exists():
            resolved.append(str(cand))
            continue
        found = None
        for base in (models_dir, champ_dir):
            alt = base / cand.name
            if alt.exists():
                found = alt
                break
        if found is None:
            raise FileNotFoundError(
                f"Model file not found: {p} (also looked in {models_dir} and {champ_dir})"
            )
        resolved.append(str(found))
    return resolved


def run_eval(args: argparse.Namespace) -> None:
    if args.models_json:
        model_paths = json.loads(args.models_json)
    else:
        v3_final = json.loads(V3_FINAL_JSON.read_text(encoding="utf-8"))
        model_paths = v3_final["dev_champ"]["models"]
    model_paths = _resolve_model_paths(model_paths)

    seeds = get_seeds(args.split, allow_sealed=args.allow_sealed_report)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_file = out_dir / f"{args.label}.jsonl"
    meta_file = out_dir / f"{args.label}.meta.json"
    trace_out = (out_dir / f"{args.label}.trace.jsonl") if args.trace else None

    if cache_file.exists() and not args.force:
        raise FileExistsError(f"{cache_file} already exists (pass --force to overwrite).")

    log(f"Running V4 eval '{args.label}' | split={args.split} ({len(seeds)} seeds) | mode={args.search_mode} | gamma={args.gamma} | workers={args.workers} | trace={args.trace}")
    t0 = time.perf_counter()
    chunks = [seeds[i::args.workers] for i in range(args.workers)]
    parts: list[dict[str, Any]] = []

    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        pf = out_dir / f"{args.label}_part{idx}.jsonl"
        tf = (out_dir / f"{args.label}_part{idx}.trace.jsonl") if trace_out is not None else None
        # stale parts from an earlier interrupted run must not be mistaken for this run's output
        pf.unlink(missing_ok=True)
        if tf is not None:
            tf.unlink(missing_ok=True)
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--eval-worker",
            "--lib", str(args.lib),
            "--models-json", json.dumps(model_paths),
            "--gamma", str(args.gamma),
            "--search-mode", str(args.search_mode),
            "--blend-mode", str(args.blend_mode),
            "--prune-m4", str(args.prune_m4),
            "--prune-m5", str(args.prune_m5),
            "--r1", str(args.r1), "--r2", str(args.r2), "--r3", str(args.r3),
            "--rmax-emp", str(args.rmax_emp),
            "--seeds-json", json.dumps(ch),
            "--out", str(pf),
        ]
        if args.slot_scales_json:
            cmd.extend(["--slot-scales-json", args.slot_scales_json])
        if tf is not None:
            cmd.extend(["--trace-out", str(tf)])
        parts.append({"idx": idx, "part": pf, "trace": tf, "cmd": cmd,
                      "proc": subprocess.Popen(cmd)})

    for item in parts:
        rc = item["proc"].wait()
        if rc != 0:
            raise RuntimeError(f"Eval worker {item['idx']} failed for {args.label} (rc={rc})")

    # A worker can exit 0 without producing its part file (observed repeatedly).
    # Retry such chunks once, synchronously, and surface the worker's stderr if it fails again.
    for item in parts:
        if item["part"].exists():
            continue
        log(f"missing part{item['idx']} for {args.label}; retrying chunk once")
        retry = subprocess.run(item["cmd"], capture_output=True, text=True)
        if retry.returncode != 0 or not item["part"].exists():
            raise RuntimeError(
                f"Eval worker {item['idx']} produced no output for {args.label} "
                f"(rc={retry.returncode}); stderr tail: {(retry.stderr or '')[-800:]}"
            )

    rows: list[dict[str, Any]] = []
    for item in parts:
        for line in item["part"].read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        item["part"].unlink(missing_ok=True)
    got = {int(r["seed"]) for r in rows}
    missing = [s for s in seeds if s not in got]
    if missing:
        raise RuntimeError(f"{args.label}: {len(missing)} seeds missing after merge, e.g. {missing[:5]}")
    rows.sort(key=lambda r: int(r["seed"]))

    if trace_out is not None:
        with trace_out.open("w", encoding="utf-8") as fout:
            for item in parts:
                tf = item["trace"]
                if tf is not None and tf.exists():
                    fout.write(tf.read_text(encoding="utf-8"))
                    tf.unlink(missing_ok=True)

    dt = time.perf_counter() - t0
    summary = summarize_single(rows)
    meta = {
        "label": args.label,
        "split": args.split,
        "seed_range": [seeds[0], seeds[-1]],
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "wall_sec": round(dt, 1),
        "config": {
            "lib": str(args.lib),
            "models": model_paths,
            "slot_scales": json.loads(args.slot_scales_json) if args.slot_scales_json else None,
            "gamma": args.gamma,
            "search_mode": args.search_mode,
            "blend_mode": args.blend_mode,
            "prune_m4": args.prune_m4,
            "prune_m5": args.prune_m5,
            "r_thresh": [args.r1, args.r2, args.r3],
            "rmax_emp": args.rmax_emp,
            "trace": bool(args.trace),
        },
        "summary": summary,
    }
    cache_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    log(
        f"DONE [{args.label}] {dt:.1f}s | mean={summary['mean']} (±{summary['ci95']}) "
        f"| P10/P50={summary['p10']}/{summary['p50']} | <600={summary['lt600']} ({summary['lt600_rate']}%) "
        f"| blasts={summary['blasts']} (cleared={summary['avg_blast_cleared']}) "
        f"| stranded>=2/>=3={summary['stranded_ge2']}/{summary['stranded_ge3']} "
        f"| 2★->blast={summary['star2_to_blast_turns']}t"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="V4 Unified Evaluation Harness (T0.1 + T0.1b)")
    ap.add_argument("--eval-worker", action="store_true")
    ap.add_argument("--label", type=str, default="v4_eval_run")
    ap.add_argument("--split", type=str, default="smoke", help="smoke | tune | val | report_sealed | blind_legacy | grad_legacy")
    ap.add_argument("--allow-sealed-report", action="store_true", help="Required guard to unlock report_sealed")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB_PATH)
    ap.add_argument("--models-json", type=str, default=None)
    ap.add_argument("--slot-scales-json", type=str, default=None, help="Optional JSON list of per-slot scales for td_set_slot_scale")
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--search-mode", type=int, default=3)
    ap.add_argument("--blend-mode", type=int, default=0)
    ap.add_argument("--prune-m4", type=float, default=45.0)
    ap.add_argument("--prune-m5", type=float, default=35.0)
    ap.add_argument("--r1", type=float, default=50.0)
    ap.add_argument("--r2", type=float, default=80.0)
    ap.add_argument("--r3", type=float, default=120.0)
    ap.add_argument("--rmax-emp", type=int, default=9)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--trace", action="store_true", help="Record per-turn trace & §14 fork diagnostics")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output file")
    # Worker-only args
    ap.add_argument("--seeds-json", type=str, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trace-out", type=Path, default=None)
    args = ap.parse_args()

    if args.eval_worker:
        eval_worker(
            args.lib, json.loads(args.models_json), args.gamma, args.search_mode,
            args.blend_mode, args.prune_m4, args.prune_m5,
            args.r1, args.r2, args.r3, args.rmax_emp,
            json.loads(args.seeds_json), args.out, args.trace_out,
            slot_scales=json.loads(args.slot_scales_json) if args.slot_scales_json else None,
        )
        return

    run_eval(args)


if __name__ == "__main__":
    main()
