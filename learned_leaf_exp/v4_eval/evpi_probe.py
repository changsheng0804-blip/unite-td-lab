"""EVPI probe: how much would knowing the next card be worth at a descent entry?

For every descent entry (same sampling as descent_sim.py) this computes, over the
exact 21-card deal distribution:

  EVPI_1     = E_p[max_a U(a,p)] - max_a E_p[U(a,p)]
  eff_action = effective number of distinct best moves across the 21 cards
  p_stall    = P(no placement merges anything for the next card)
  spread     = best - 2nd best of E_p[U(a,p)]

and then runs K descent episodes per entry to get the failure rate, so we can ask:
does EVPI predict failure, and does it add over V_leaf / empty?

Usage:
  python3 v4_eval/evpi_probe.py --games 20 --reps 16 --out /tmp/evpi.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.fast_sim import FastState, apply_placement, has_adjacent_empty_pair  # noqa: E402
from engine.search import _legal_raw_placements  # noqa: E402
from descent_sim import collect_entries, leaf_value, run_episode, make_policy  # noqa: E402

GAMMA = 0.992


def outcomes(grid):
    """Exact deal distribution in the engine's grouping: 6 singles + 15 unordered pairs."""
    if not has_adjacent_empty_pair(grid):
        return [(1 / 6, "single", v, 0) for v in range(1, 7)]
    out = [(1 / 18, "single", v, 0) for v in range(1, 7)]
    out += [(2 / 45, "double", a, b) for a in range(1, 7) for b in range(a + 1, 7)]
    return out


def placements(fs, kind, n1, n2):
    """Deduped legal placements as (i1, n1, i2, n2, next_state, delta)."""
    seen = {}
    for _, i1, a, i2, b in _legal_raw_placements(fs.grid, kind, n1, n2):
        ns, d, bl, cl = apply_placement(fs, i1, a, i2, b)
        key = (tuple(ns.grid), tuple(ns.tags))
        if key not in seen or d > seen[key][1]:
            seen[key] = (d, i1, a, i2, b, ns)
    return [(v[1], v[2], v[3], v[4], v[5], v[0]) for v in seen.values()]


def evpi_features(entry, policy):
    fs = FastState(entry["grid"][:], entry["tags"][:], entry["tc"], 0, entry["rr"], entry["empty"])
    pc = entry["piece"]
    roots = placements(fs, pc["kind"], pc["num1"], pc["num2"])
    if len(roots) < 2:
        return None
    # cap root candidates by 1-ply value
    roots.sort(key=lambda x: x[5] + (GAMMA * leaf_value(policy, x[4].grid, x[4].empty_count) if x[4].empty_count else 0), reverse=True)
    roots = roots[:16]
    nA = len(roots)
    # one reference deal distribution (the entry board) for a well-defined EVPI;
    # the open/island switch after a placement only changes it marginally.
    outs = outcomes(entry["grid"])
    probs = [pr for pr, *_ in outs] + [0.0] * (21 - len(outs))
    U = [[0.0] * nA for _ in range(21)]
    pstall = 0.0
    for ai, (i1, n1, i2, n2, sa, ra) in enumerate(roots):
        for pi, (pr, kind, a, b) in enumerate(outs):
            bs = placements(sa, kind, a, b)
            best = -1e18
            merged = False
            for j1, m1, j2, m2, sb, rb in bs:
                if rb > 0:
                    merged = True
                v = rb + (GAMMA * leaf_value(policy, sb.grid, sb.empty_count) if sb.empty_count else 0.0)
                if v > best:
                    best = v
            U[pi][ai] = ra + GAMMA * best
            if not merged:
                pstall += pr
    pstall /= nA
    ev = [sum(probs[p] * U[p][a] for p in range(21)) for a in range(nA)]
    order = sorted(range(nA), key=lambda a: -ev[a])
    spread = ev[order[0]] - ev[order[1]]
    oracle = sum(probs[p] * max(U[p][a] for a in range(nA)) for p in range(21))
    evpi = oracle - ev[order[0]]
    # effective number of distinct best moves across cards
    mass = defaultdict(float)
    for p in range(21):
        if probs[p] == 0:
            continue
        a = max(range(nA), key=lambda a: U[p][a])
        mass[a] += probs[p]
    H = -sum(w * math.log(w) for w in mass.values() if w > 0)
    return dict(n_a=nA, evpi1=evpi, eff_action=math.exp(H), p_stall=pstall,
                spread=spread, ev_best=ev[order[0]])


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = rk(x), rk(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=31001)
    ap.add_argument("--policy", default="v31")
    ap.add_argument("--entry-mode", type=int, default=0)
    ap.add_argument("--cont-mode", type=int, default=0)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    entries = collect_entries(args.policy, args.games, args.seed0, args.entry_mode)
    pol = make_policy(args.policy, args.cont_mode)
    rows = []
    for ei, entry in enumerate(entries):
        f = evpi_features(entry, args.policy)
        if f is None:
            continue
        succ = []
        for rep in range(args.reps):
            rng = random.Random(700000 + ei * 1000 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(2000)]
            r = run_episode(entry, deal_us, pol)
            succ.append(r["recover12"])
        rows.append(dict(seed=entry["seed"], turn=entry["turn"], empty0=entry["empty"],
                         stars0=entry["stars"], adj0=entry["adj"], rr0=entry["rr"],
                         v_leaf=entry["v_leaf"], entry_mu1=entry["mu1_net"],
                         entry_p_stall=entry["p_stall"], fail=1 - sum(succ) / len(succ), **f))
    with open(args.out, "w") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")

    print(f"entries={len(rows)}  reps={args.reps}")
    for k in ["evpi1", "eff_action", "p_stall", "spread"]:
        v = sorted(r[k] for r in rows)
        print(f"  {k:11s} p10 {v[int(.1*len(v))]:8.3f}  p50 {st.median(v):8.3f}  p90 {v[int(.9*len(v))]:8.3f}")
    y = [r["fail"] for r in rows]
    for k in ["evpi1", "eff_action", "p_stall", "spread", "v_leaf", "empty0", "rr0"]:
        print(f"  spearman({k:11s}, fail) = {spearman([r[k] for r in rows], y):+.3f}")
    # EVPI quartiles
    s = sorted(rows, key=lambda r: r["evpi1"])
    for i in range(4):
        g = s[i * len(s) // 4:(i + 1) * len(s) // 4]
        print(f"  EVPI quartile {i+1}: mean fail {st.mean(r['fail'] for r in g):.3f}  "
              f"median EVPI {st.median([r['evpi1'] for r in g]):.1f}")


if __name__ == "__main__":
    main()
