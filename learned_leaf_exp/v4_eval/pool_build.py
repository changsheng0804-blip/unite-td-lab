"""Shared state pool builder (V4 sampling infrastructure, P0).

Plays deterministic games with the V3.1 champion policy, records every turn in
memory, and after the game selects at most one state per trigger type:

  crisis   : first turn with empty <= 6 and rerolls left        (E-015)
  stop     : first turn entering empty in {4,5,6} while below 9 (E-019)
  pre_blast: 8 turns before the first star blast                (E-012)
  pre_death: 8 turns before death when >= 2 stars on board      (E-012)
  flip     : first double where (A,B) and (B,A) both legal and differ (E-016)

Rows are JSONL. Outcome fields are for sampling/diagnostics only and must never
be used as model inputs.

Usage:
  python3 v4_eval/pool_build.py --games 40 --seed0 31001 --mode 2 --out /tmp/pool.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from engine import UniteEngine  # noqa: E402
from engine.fast_sim import NEIGHBORS4, ALL_ADJ_EDGES, FastState  # noqa: E402
from engine.search import _legal_raw_placements  # noqa: E402
from engine.models import Action  # noqa: E402
from muse_ember_test.game_ui.server import V31Policy  # noqa: E402


def comps(cells, ok):
    seen, out = set(), []
    for s in cells:
        if s in seen:
            continue
        st, seen, size = [s], seen | {s}, 0
        while st:
            c = st.pop()
            size += 1
            for nb in NEIGHBORS4[c]:
                if nb not in seen and ok(nb):
                    seen.add(nb)
                    st.append(nb)
        out.append(size)
    return out


def board_feats(grid, piece):
    empty_cells = [i for i in range(25) if grid[i] == 0]
    empty = len(empty_cells)
    adj = sum(1 for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0)
    ecomps = comps(empty_cells, lambda i: grid[i] == 0)
    dead = sum(1 for i in range(25)
               if grid[i] and not any(grid[n] == 0 for n in NEIGHBORS4[i])
               and all(grid[n] != grid[i] for n in NEIGHBORS4[i]))
    legal = len(_legal_raw_placements(grid, piece.kind, piece.num1, piece.num2 or 0)) if piece else 0
    return dict(empty=empty, adj=adj, stars=sum(1 for v in grid if v == 7),
                largest=max(ecomps) if ecomps else 0,
                islands=sum(1 for c in ecomps if c == 1), ncomp=len(ecomps),
                dead=dead, legal=legal)


def pick_triggers(traj, final_turns, probe_empty=None):
    chosen = {}
    descent = False
    for i, r in enumerate(traj):
        f, e = r["feats"], r["feats"]["empty"]
        if e <= 8:
            descent = True
        if e >= 9:
            descent = False
        if "crisis" not in chosen and e <= 6 and r["rr"] > 0:
            chosen["crisis"] = i
        if "stop" not in chosen and descent and e in (4, 5, 6):
            chosen["stop"] = i
        if "flip" not in chosen and r["piece"].kind == "double":
            grid = r["grid"]
            cands = _legal_raw_placements(grid, "double", r["piece"].num1, r["piece"].num2)
            ab = {(a[1], a[3]) for a in cands}
            if any((b, a) in ab and a != b for a, b in ab):
                chosen["flip"] = i
    if probe_empty is not None:
        for i, r in enumerate(traj):
            if r["feats"]["empty"] == probe_empty and i not in chosen.values():
                chosen[f"probe{probe_empty}"] = i
                break
    blasts = [i for i, r in enumerate(traj) if r["blast"] > 0]
    if blasts:
        j = blasts[0]
        if j >= 8:
            chosen.setdefault("pre_blast", j - 8)
    if traj and traj[-1]["feats"]["stars"] >= 2 and len(traj) > 9:
        chosen.setdefault("pre_death", len(traj) - 9)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed0", type=int, default=31001)
    ap.add_argument("--mode", type=int, default=2)
    ap.add_argument("--split", default="tune")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--probe-empty", type=int, default=None,
                    help="also emit the first state at this empty count (trigger name probe<N>)")
    args = ap.parse_args()

    pol = V31Policy(search_mode=args.mode)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(args.out, "w") as out:
        for gi in range(args.games):
            seed = args.seed0 + gi
            eng = UniteEngine(seed=seed, record_history=False)
            traj = []
            while not eng.game_over:
                grid = [v for row in eng.grid for v in row]
                tags = [t for row in eng.tags for t in row]
                piece = eng.current_piece
                traj.append(dict(turn=eng.turn, grid=grid, tags=tags, tc=eng.tag_counter,
                                 piece=piece, rr=eng.rerolls_left, score=eng.score,
                                 feats=board_feats(grid, piece), blast=0))
                res = eng.step(pol.select_action(eng))
                traj[-1]["blast"] = sum(1 for ev in res.events if ev.get("type") == "explosion")
            final_score, final_turns = eng.score, eng.turn
            max_stars = max((r["feats"]["stars"] for r in traj), default=0)
            touched_one = any(r["feats"]["empty"] == 1 for r in traj)
            blasts = sum(r["blast"] for r in traj)
            stranded = traj[-1]["feats"]["stars"] if traj else 0
            for trig, i in pick_triggers(traj, final_turns, args.probe_empty).items():
                r = traj[i]
                out.write(json.dumps({
                    "state_id": f"{args.split}-{seed}-{r['turn']}-{trig}",
                    "source": {"split": args.split, "seed": seed, "turn": r["turn"], "policy": f"V31_M{args.mode}"},
                    "board": {"grid": r["grid"], "tags": r["tags"], "next_tag": r["tc"] + 1},
                    "piece": {"kind": r["piece"].kind, "num1": r["piece"].num1, "num2": r["piece"].num2},
                    "visible": dict(r["feats"], rerolls_left=r["rr"]),
                    "outcome": {"final_score": final_score, "final_turns": final_turns,
                                "touched_one": touched_one, "max_stars": max_stars,
                                "blasts": blasts, "stranded_final": stranded},
                    "flags": {trig: True},
                }) + "\n")
                n_rows += 1
            print(f"seed {seed}: score={final_score} turns={final_turns}", flush=True)
    print(f"wrote {n_rows} states to {args.out}")


if __name__ == "__main__":
    main()
