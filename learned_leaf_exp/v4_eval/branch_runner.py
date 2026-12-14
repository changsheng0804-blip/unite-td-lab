"""Shared CRN branch runner + paired analysis (V4 sampling infrastructure, P1).

Reads a state pool (from pool_build.py), and for every state runs a common set of
first-action branches against the SAME future deal streams (CRN):

  base : the best 1-ply placement
  reroll: discard the piece first (E-015)
  alt1..alt3: the 2nd..4th best placements (E-016 / E-019)
  flip : for doubles, swap the two cells (E-016)

Continuation uses the V3.1 policy at --cont-mode. Results are one JSONL row per
(state, rep, branch); --analyze prints paired branch-vs-base comparisons with a
seed-clustered bootstrap CI.

Usage:
  python3 v4_eval/branch_runner.py run --pool /tmp/pool.jsonl --reps 4 --out /tmp/br.jsonl
  python3 v4_eval/branch_runner.py analyze --in /tmp/br.jsonl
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

from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair  # noqa: E402
from engine.search import _legal_raw_placements  # noqa: E402
from muse_ember_test.game_ui.server import V31Policy, _load_v31_lib  # noqa: E402

GAMMA = 0.992
BRANCHES = ["base", "reroll", "alt1", "alt2", "alt3", "flip"]


class FakeEng:
    pass


def fake_from(fs, piece):
    e = FakeEng()
    e.grid = [fs.grid[i * 5:(i + 1) * 5] for i in range(5)]
    e.tags = [fs.tags[i * 5:(i + 1) * 5] for i in range(5)]
    e.tag_counter = fs.tag_counter
    e.rerolls_left = fs.rerolls_left
    e.score = fs.score
    e.current_piece = piece
    return e


def piece_from_uniforms(u, grid):
    u1, u2, u3 = u
    if not has_adjacent_empty_pair(grid):
        return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)
    if u1 < 2 / 3:
        n1 = 1 + int(u2 * 6)
        rest = [v for v in range(1, 7) if v != n1]
        return SimpleNamespace(kind="double", num1=n1, num2=rest[int(u3 * 5)])
    return SimpleNamespace(kind="single", num1=1 + int(u2 * 6), num2=None)


def eval_grid(lib, grid, empty):
    g = (ctypes.c_int8 * 25)(*grid)
    return float(lib.td_eval_grid(g, ctypes.c_int(empty)))


def ranked_candidates(fs, piece, lib):
    seen = {}
    for _, i1, n1, i2, n2 in _legal_raw_placements(fs.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, bl, cl = apply_placement(fs, i1, n1, i2, n2)
        v = d + (GAMMA * eval_grid(lib, ns.grid, ns.empty_count) if ns.empty_count else 0.0)
        key = tuple(ns.grid)
        if key not in seen or v > seen[key][0]:
            seen[key] = (v, i1, n1, i2, n2)
    return sorted(seen.values(), key=lambda x: -x[0])


def rollout(row, deal_us, first, pol):
    b, vis = row["board"], row["visible"]
    fs = FastState(b["grid"][:], b["tags"][:], b["next_tag"] - 1, 0,
                   vis["rerolls_left"], vis["empty"])
    pc = row["piece"]
    piece = SimpleNamespace(kind=pc["kind"], num1=pc["num1"], num2=pc["num2"])
    di = 0
    turns = blasts = 0
    maxe = mine = fs.empty_count

    def next_piece():
        nonlocal di
        u = deal_us[di]
        di += 1
        return piece_from_uniforms(u, fs.grid)

    if first == "reroll":
        if fs.rerolls_left <= 0:
            return None
        fs.rerolls_left -= 1
        piece = next_piece()
    else:
        i1, n1, i2, n2 = first
        fs, d, bl, cl = apply_placement(fs, i1, n1, i2, n2)
        turns += 1
        blasts += bl
        maxe = max(maxe, fs.empty_count)
        mine = min(mine, fs.empty_count)

    for _ in range(3000):
        if fs.empty_count == 0:
            break
        act = pol.select_action(fake_from(fs, piece))
        if act.kind == "reroll" and fs.rerolls_left > 0:
            fs.rerolls_left -= 1
            piece = next_piece()
            continue
        if act.kind == "reroll":
            act = None
        if act is None:
            v, i1, n1, i2, n2 = ranked_candidates(fs, piece, _LIB)[0]
        elif act.kind == "place_single":
            i1, i2 = act.first[1] * 5 + act.first[0], -1
            n1, n2 = piece.num1, 0
        else:
            i1, i2 = act.first[1] * 5 + act.first[0], act.second[1] * 5 + act.second[0]
            n1, n2 = piece.num1, piece.num2 or 0
        fs, d, bl, cl = apply_placement(fs, i1, n1, i2, n2)
        turns += 1
        blasts += bl
        maxe = max(maxe, fs.empty_count)
        mine = min(mine, fs.empty_count)
        piece = next_piece()
    return dict(turns=turns, score=fs.score, blasts=blasts, max_empty=maxe,
                min_empty=mine, touched_one=int(mine <= 1))


_LIB = None


def cmd_run(args):
    global _LIB
    _LIB = _load_v31_lib()
    _LIB.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    _LIB.td_eval_grid.restype = ctypes.c_float
    pol = V31Policy(search_mode=args.cont_mode)
    rows = [json.loads(l) for l in open(args.pool) if l.strip()][:args.max_states]
    out = open(args.out, "w")
    n = 0
    for si, row in enumerate(rows):
        b, pc = row["board"], row["piece"]
        fs0 = FastState(b["grid"][:], b["tags"][:], b["next_tag"] - 1, 0,
                        row["visible"]["rerolls_left"], row["visible"]["empty"])
        piece = SimpleNamespace(kind=pc["kind"], num1=pc["num1"], num2=pc["num2"])
        rc = ranked_candidates(fs0, piece, _LIB)
        acts = {"base": rc[0][1:] if rc else None,
                "reroll": "reroll",
                "alt1": rc[1][1:] if len(rc) > 1 else None,
                "alt2": rc[2][1:] if len(rc) > 2 else None,
                "alt3": rc[3][1:] if len(rc) > 3 else None,
                "flip": None}
        if pc["kind"] == "double" and rc:
            _, i1, n1, i2, n2 = rc[0]
            for _, j1, m1, j2, m2 in rc:
                if j1 == i2 and j2 == i1:
                    acts["flip"] = (j1, m1, j2, m2)
                    break
        for rep in range(args.reps):
            rng = random.Random(900000 + si * 1000 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(3000)]
            for br in args.branches.split(","):
                first = acts[br]
                if first is None:
                    continue
                res = rollout(row, deal_us, first, pol)
                if res is None:
                    continue
                out.write(json.dumps(dict(state_id=row["state_id"], seed=row["source"]["seed"],
                                          empty=row["visible"]["empty"], stars=row["visible"]["stars"],
                                          adj=row["visible"]["adj"],
                                          rr=row["visible"]["rerolls_left"],
                                          v_leaf=eval_grid(_LIB, b["grid"], row["visible"]["empty"]),
                                          rep=rep, branch=br, **res)) + "\n")
                n += 1
    out.close()
    print(f"wrote {n} branch rollouts to {args.out}")


def cmd_analyze(args):
    rows = [json.loads(l) for l in open(args.input) if l.strip()]
    by = defaultdict(dict)
    seed_of = {}
    for r in rows:
        by[(r["state_id"], r["rep"])][r["branch"]] = r
        seed_of[r["state_id"]] = r["seed"]
    for alt in ["reroll", "alt1", "alt2", "alt3", "flip"]:
        diffs, per_seed = [], defaultdict(list)
        for (sid, rep), d in by.items():
            if "base" in d and alt in d:
                x = d[alt]["turns"] - d["base"]["turns"]
                diffs.append(x)
                per_seed[seed_of[sid]].append(x)
        if len(diffs) < 10:
            continue
        w = sum(x > 0 for x in diffs)
        l = sum(x < 0 for x in diffs)
        t = sum(x == 0 for x in diffs)
        seeds = list(per_seed)
        rng = random.Random(7)
        boots = []
        for _ in range(2000):
            pick = [seeds[rng.randrange(len(seeds))] for _ in seeds]
            vals = [x for s in pick for x in per_seed[s]]
            boots.append(sum(vals) / len(vals))
        boots.sort()
        print(f"{alt:>7s} vs base: n={len(diffs)} W/L/D={w}/{l}/{t} "
              f"mean={st.mean(diffs):+.1f} CI=[{boots[50]:+.1f},{boots[1950]:+.1f}] "
              f"median={st.median(diffs):+.0f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--pool", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--reps", type=int, default=4)
    r.add_argument("--max-states", type=int, default=100)
    r.add_argument("--cont-mode", type=int, default=0)
    r.add_argument("--branches", default=",".join(BRANCHES))
    a = sub.add_parser("analyze")
    a.add_argument("--in", dest="input", type=Path, required=True)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_analyze(args)


if __name__ == "__main__":
    main()
