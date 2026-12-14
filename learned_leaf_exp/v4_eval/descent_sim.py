"""Descent simulator: treat every "drop below 12 empty" as a short episode.

Supports two workflows:
  1. Collect descent entries from fresh games (default seed0=700001, zero leakage
     with tune 31001..31200 / val 31201..31400 / sealed 41001..41300) and save full
     board snapshots to `--entries-out`.
  2. Replay a fixed entry bank (`--entries-in`) under any policy (`v41` or `v31`,
     any search mode) with identical CRN deal streams for paired A/B evaluation.

For each descent entry, runs R independent deal streams until:
  - `stable`: stayed >= 12 empty for `stable_turns` consecutive turns (default 10)
  - `died`: board full (empty == 0) or no legal placement
  - `timeout`: hit `max_turns` (default 400) without dying or stabilizing

Usage:
  # Collect + replay with V4.1 champion on fresh seeds:
  python3 v4_eval/descent_sim.py --policy v41 --games 40 --seed0 700001 \
      --entry-mode 2 --cont-mode 2 --reps 16 \
      --entries-out /tmp/entries.jsonl --out /tmp/descents_v41.jsonl

  # Paired CRN replay of another policy/mode on the exact same entry bank:
  python3 v4_eval/descent_sim.py --policy v41 --entries-in /tmp/entries.jsonl \
      --cont-mode 12 --reps 16 --out /tmp/descents_m12.jsonl
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from engine import UniteEngine  # noqa: E402
from engine.fast_sim import (  # noqa: E402
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
    has_adjacent_empty_pair,
)
from engine.search import _legal_raw_placements  # noqa: E402
from muse_ember_test.game_ui.server import (  # noqa: E402
    V31Policy,
    V41Policy,
    _load_v31_lib,
    _load_v41_lib,
)

_EVAL_LIBS: dict[str, ctypes.CDLL] = {}


def make_policy(policy_name: str, search_mode: int):
    if policy_name == "v41":
        return V41Policy(search_mode=search_mode)
    if policy_name == "v31":
        return V31Policy(search_mode=search_mode)
    raise ValueError(f"Unknown policy: {policy_name}")


def leaf_value(policy_name: str, grid: list[int], empty: int) -> float:
    lib = _EVAL_LIBS.get(policy_name)
    if lib is None:
        lib = _load_v41_lib() if policy_name == "v41" else _load_v31_lib()
        lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
        lib.td_eval_grid.restype = ctypes.c_float
        _EVAL_LIBS[policy_name] = lib
    g = (ctypes.c_int8 * 25)(*grid)
    return float(lib.td_eval_grid(g, ctypes.c_int(empty)))


def compute_dynamic_features(grid: list[int], tags: list[int], tc: int, rr: int, empty: int) -> tuple[float, float]:
    """Compute exact single-step `mu1_net` (expected max net empty delta) and `p_stall` (P(no merge))."""
    if empty <= 0:
        return 0.0, 1.0
    fs = FastState(grid[:], tags[:], tc, 0, rr, empty)
    empties = [i for i in range(25) if grid[i] == 0]
    adj_pairs = [(a, b) for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0]
    outcomes = OPEN_CHANCE_OUTCOMES if adj_pairs else ISLAND_CHANCE_OUTCOMES

    mu1_net = 0.0
    p_stall = 0.0
    for kind, n1, n2, prob in outcomes:
        best_de = -2 if kind == "double" else -1
        can_merge = False
        if kind == "single":
            for idx in empties:
                ns, d, _bl, _cl = apply_placement(fs, idx, n1)
                if d > 0:
                    can_merge = True
                de = ns.empty_count - empty
                if de > best_de:
                    best_de = de
        else:
            for a, b in adj_pairs:
                ns1, d1, _bl1, _cl1 = apply_placement(fs, a, n1, b, n2)
                if d1 > 0:
                    can_merge = True
                de1 = ns1.empty_count - empty
                if de1 > best_de:
                    best_de = de1

                ns2, d2, _bl2, _cl2 = apply_placement(fs, b, n1, a, n2)
                if d2 > 0:
                    can_merge = True
                de2 = ns2.empty_count - empty
                if de2 > best_de:
                    best_de = de2
        mu1_net += prob * best_de
        if not can_merge:
            p_stall += prob
    return round(mu1_net, 5), round(p_stall, 5)


def piece_from_uniforms(u, grid):
    u1, u2, u3 = u
    if not has_adjacent_empty_pair(grid):
        return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)
    if u1 < 2 / 3:
        n1 = 1 + int(u2 * 6)
        rest = [v for v in range(1, 7) if v != n1]
        return SimpleNamespace(kind="double", num1=n1, num2=rest[int(u3 * 5)])
    return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)


def check_seed_leakage(seed0: int, games: int) -> None:
    s_hi = seed0 + games - 1
    reserved = [
        ("tune", 31001, 31200),
        ("val", 31201, 31400),
        ("report_sealed", 41001, 41300),
    ]
    for name, lo, hi in reserved:
        if not (s_hi < lo or seed0 > hi):
            print(
                f"[WARN] seed range {seed0}..{s_hi} overlaps reserved split '{name}' ({lo}..{hi})! "
                "Do NOT use these entries for training.",
                file=sys.stderr,
                flush=True,
            )


def collect_entries(
    policy_name: str,
    games: int,
    seed0: int,
    entry_mode: int,
    entry_max_empty: int = 11,
) -> list[dict]:
    pol = make_policy(policy_name, entry_mode)
    entries = []
    eid = 0
    for gi in range(games):
        seed = seed0 + gi
        eng = UniteEngine(seed=seed, record_history=False)
        prev = 25
        while not eng.game_over:
            grid = [v for row in eng.grid for v in row]
            e = sum(1 for v in grid if v == 0)
            if prev >= 12 and e <= entry_max_empty:
                tags = [t for row in eng.tags for t in row]
                mu1_net, p_stall = compute_dynamic_features(grid, tags, eng.tag_counter, eng.rerolls_left, e)
                entries.append(dict(
                    entry_id=eid,
                    seed=seed,
                    turn=eng.turn,
                    grid=grid,
                    tags=tags,
                    tc=eng.tag_counter,
                    rr=eng.rerolls_left,
                    empty=e,
                    stars=sum(1 for v in grid if v == 7),
                    adj=sum(1 for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0),
                    v_leaf=round(leaf_value(policy_name, grid, e), 3),
                    mu1_net=mu1_net,
                    p_stall=p_stall,
                    piece=dict(
                        kind=eng.current_piece.kind,
                        num1=eng.current_piece.num1,
                        num2=eng.current_piece.num2,
                    ),
                ))
                eid += 1
            prev = e
            eng.step(pol.select_action(eng))
    return entries


def run_episode(entry: dict, deal_us: list[tuple[float, float, float]], pol, stable_turns: int = 10, max_turns: int = 400) -> dict:
    fs = FastState(entry["grid"][:], entry["tags"][:], entry["tc"], 0, entry["rr"], entry["empty"])
    pc = entry["piece"]
    piece = SimpleNamespace(kind=pc["kind"], num1=pc["num1"], num2=pc["num2"])
    di = 0
    turns = 0
    blasts = 0
    min_empty_all = fs.empty_count
    min_empty_pre = fs.empty_count
    recovered = False
    stable5 = False
    stable = False
    died = False
    stable_count = 0

    def next_piece():
        nonlocal di
        p = piece_from_uniforms(deal_us[di], fs.grid)
        di += 1
        return p

    for _ in range(max_turns):
        if fs.empty_count == 0:
            died = True
            min_empty_all = 0
            if not recovered:
                min_empty_pre = 0
            break
        if fs.empty_count >= 12:
            recovered = True
            stable_count += 1
            if stable_count >= 5:
                stable5 = True
            if stable_count >= stable_turns:
                stable = True
                break
        else:
            stable_count = 0

        fake = SimpleNamespace(
            grid=[fs.grid[i * 5:(i + 1) * 5] for i in range(5)],
            tags=[fs.tags[i * 5:(i + 1) * 5] for i in range(5)],
            tag_counter=fs.tag_counter,
            rerolls_left=fs.rerolls_left,
            score=fs.score,
            current_piece=piece,
        )
        act = pol.select_action(fake)
        if act.kind == "reroll" and fs.rerolls_left > 0:
            fs.rerolls_left -= 1
            piece = next_piece()
            continue
        if act.kind == "reroll":
            legal = _legal_raw_placements(fs.grid, piece.kind, piece.num1, piece.num2 or 0)
            if not legal:
                died = True
                min_empty_all = 0
                if not recovered:
                    min_empty_pre = 0
                break
            _, i1, n1, i2, n2 = legal[0]
            fs, _d, bl, _cl = apply_placement(fs, i1, n1, i2, n2)
        elif act.kind == "place_single":
            i1 = act.first[1] * 5 + act.first[0]
            fs, _d, bl, _cl = apply_placement(fs, i1, piece.num1)
        else:
            i1 = act.first[1] * 5 + act.first[0]
            i2 = act.second[1] * 5 + act.second[0]
            fs, _d, bl, _cl = apply_placement(fs, i1, piece.num1, i2, piece.num2 or 0)

        turns += 1
        blasts += bl
        if fs.empty_count < min_empty_all:
            min_empty_all = fs.empty_count
        if not recovered and fs.empty_count < min_empty_pre:
            min_empty_pre = fs.empty_count
        if fs.empty_count == 0:
            died = True
            break
        piece = next_piece()

    if not died and not stable and fs.empty_count >= 12:
        recovered = True
        stable_count += 1
        if stable_count >= 5:
            stable5 = True
        if stable_count >= stable_turns:
            stable = True

    timeout = int(not died and not stable)
    return dict(
        turns=turns,
        blasts=blasts,
        score=fs.score,
        min_empty=min_empty_all,
        min_empty_pre=min_empty_pre,
        recover12=int(recovered),
        stable5=int(stable5),
        stable=int(stable),
        died=int(died),
        timeout=timeout,
    )


def icc_binary(groups: list[list[int]]) -> float:
    k = len(groups)
    N = sum(len(g) for g in groups)
    if k < 2 or N <= k:
        return float("nan")
    grand = sum(sum(g) for g in groups) / N
    msb = sum(len(g) * (st.mean(g) - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(sum((x - st.mean(g)) ** 2 for x in g) for g in groups) / (N - k)
    n0 = (N - sum(len(g) ** 2 for g in groups) / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return (msb - msw) / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("v41", "v31"), default="v41")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=700001, help="Default fresh training seeds (700001+)")
    ap.add_argument("--entry-mode", type=int, default=2)
    ap.add_argument("--entry-max-empty", type=int, default=11)
    ap.add_argument("--cont-mode", type=int, default=2)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--stable-turns", type=int, default=10)
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--deal-seed-base", type=int, default=900000)
    ap.add_argument("--entries-in", type=Path, default=None, help="Replay fixed entry bank for paired CRN eval")
    ap.add_argument("--entries-out", type=Path, default=None, help="Save collected entry bank (with full grid/tags/piece)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.entries_in is not None:
        entries = [json.loads(line) for line in open(args.entries_in) if line.strip()]
        print(f"loaded {len(entries)} fixed entries from {args.entries_in}", flush=True)
    else:
        check_seed_leakage(args.seed0, args.games)
        entries = collect_entries(args.policy, args.games, args.seed0, args.entry_mode, args.entry_max_empty)
        print(f"collected {len(entries)} descent entries from {args.games} games ({args.policy} m{args.entry_mode})", flush=True)
        if args.entries_out is not None:
            args.entries_out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.entries_out, "w") as ef:
                for e in entries:
                    ef.write(json.dumps(e) + "\n")
            print(f"saved entry bank to {args.entries_out}", flush=True)

    pol = make_policy(args.policy, args.cont_mode)
    per_entry_stable = defaultdict(list)
    per_entry_died = defaultdict(list)
    layers = defaultdict(int)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as out:
        for entry in entries:
            ei = entry["entry_id"]
            for rep in range(args.reps):
                rng = random.Random(args.deal_seed_base + ei * 1000 + rep)
                deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(args.max_turns + 20)]
                r = run_episode(entry, deal_us, pol, stable_turns=args.stable_turns, max_turns=args.max_turns)
                out.write(json.dumps(dict(
                    entry_id=ei,
                    seed=entry["seed"],
                    turn=entry["turn"],
                    policy=args.policy,
                    cont_mode=args.cont_mode,
                    empty0=entry["empty"],
                    stars0=entry["stars"],
                    adj0=entry["adj"],
                    rr0=entry["rr"],
                    v_leaf=entry["v_leaf"],
                    mu1_net=entry.get("mu1_net", 0.0),
                    p_stall=entry.get("p_stall", 0.0),
                    rep=rep,
                    **r,
                )) + "\n")
                per_entry_stable[ei].append(r["stable"])
                per_entry_died[ei].append(r["died"])
                layers[min(r["min_empty"] // 2 * 2, 12)] += 1

    groups_st = [v for v in per_entry_stable.values() if len(v) >= 2]
    groups_di = [v for v in per_entry_died.values() if len(v) >= 2]
    all_st = [x for g in groups_st for x in g]
    all_di = [x for g in groups_di for x in g]
    if not all_st:
        print("no episodes")
        return
    st_rate = sum(all_st) / len(all_st)
    di_rate = sum(all_di) / len(all_di)
    print(f"\nentries={len(groups_st)} reps={args.reps} policy={args.policy} m{args.cont_mode} stable_turns={args.stable_turns}")
    print(f"stable_hat={st_rate:.4f}  fail_hat(1-stable)={1.0 - st_rate:.4f}  died_rate={di_rate:.4f}")
    print(f"ICC(stable)={icc_binary(groups_st):.3f}  ICC(died)={icc_binary(groups_di):.3f}")
    print("min-empty distribution:", dict(sorted(layers.items())))
    print("per-entry fail_hat range: %.2f .. %.2f" % (
        min(1.0 - st.mean(g) for g in groups_st),
        max(1.0 - st.mean(g) for g in groups_st),
    ))


if __name__ == "__main__":
    main()
