"""Ignition-socket probe: full-board per-turn features + outcome labels.

Plays G games with the V3.1 Mode-2 policy and records, for every turn:
  - basic: empty, adj, stars, largest empty comp, islands, dead tiles, legal moves
  - star structure: star components (size 1 / 2), isolated stars
  - ignition socket (for size-2 star groups):
      socket_n      : empty 4-neighbours of the 2-star group
      socket_cover  : max occupied cells in the 3x3 centred on a socket
      socket_feed   : max number of adjacent 6-pairs that can feed a star into a socket
      socket_blocked: 1 if a 2-star group has no empty neighbour
Output: JSONL, one row per turn, with `rem` = turns remaining in that game.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/Users/changsheng/AI工作区/反重力工作区/逆向测试区/unite_game")
sys.path.insert(0, str(ROOT))
from engine import UniteEngine  # noqa: E402
from engine.fast_sim import NEIGHBORS4, ALL_ADJ_EDGES  # noqa: E402
from engine.search import _legal_raw_placements  # noqa: E402
from muse_ember_test.game_ui.server import V31Policy  # noqa: E402

OUT = Path(sys.argv[1])
G = int(sys.argv[2]) if len(sys.argv) > 2 else 24
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 33001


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


def area3(i):
    x, y = i % 5, i // 5
    return [yy * 5 + xx for yy in range(max(0, y - 1), min(5, y + 2))
            for xx in range(max(0, x - 1), min(5, x + 2))]


def feats(grid, piece):
    empty_cells = [i for i in range(25) if grid[i] == 0]
    empty = len(empty_cells)
    adj = sum(1 for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0)
    ecomps = comps(empty_cells, lambda i: grid[i] == 0)
    star_cells = [i for i in range(25) if grid[i] == 7]
    # star components (4-connected)
    seen, sgroups = set(), []
    for s in star_cells:
        if s in seen:
            continue
        st, seen, grp = [s], seen | {s}, []
        while st:
            c = st.pop()
            grp.append(c)
            for nb in NEIGHBORS4[c]:
                if nb not in seen and grid[nb] == 7:
                    seen.add(nb)
                    st.append(nb)
        sgroups.append(grp)
    six = [i for i in range(25) if grid[i] == 6]
    six_pairs = sum(1 for a, b in ALL_ADJ_EDGES if grid[a] == 6 and grid[b] == 6)
    socket_n = socket_cover = socket_feed = 0
    blocked = 0
    for grp in sgroups:
        if len(grp) != 2:
            continue
        socks = sorted({nb for c in grp for nb in NEIGHBORS4[c] if grid[nb] == 0})
        if not socks:
            blocked = 1
        socket_n = max(socket_n, len(socks))
        for sk in socks:
            cover = sum(1 for c in area3(sk) if grid[c] != 0)
            socket_cover = max(socket_cover, cover)
            feed = 0
            for e in ALL_ADJ_EDGES:
                a, b = e
                if grid[a] == 6 and grid[b] == 6 and (a in area3(sk) or b in area3(sk)):
                    feed += 1
            socket_feed = max(socket_feed, feed)
    dead = sum(1 for i in range(25)
               if grid[i] and not any(grid[n] == 0 for n in NEIGHBORS4[i])
               and all(grid[n] != grid[i] for n in NEIGHBORS4[i]))
    legal = len(_legal_raw_placements(grid, piece.kind, piece.num1, piece.num2 or 0)) if piece else 0
    return dict(empty=empty, adj=adj, stars=len(star_cells), star_comps=len(sgroups),
                n2=sum(1 for g in sgroups if len(g) == 2), n1=sum(1 for g in sgroups if len(g) == 1),
                isolated_stars=sum(1 for g in sgroups if len(g) == 1),
                socket_n=socket_n, socket_cover=socket_cover, socket_feed=socket_feed,
                socket_blocked=blocked, six_pairs=six_pairs,
                largest=max(ecomps) if ecomps else 0, islands=sum(1 for c in ecomps if c == 1),
                ncomp=len(ecomps), dead=dead, legal=legal)


def main():
    pol = V31Policy(search_mode=2)
    with open(OUT, "w") as out:
        for gi in range(G):
            seed = SEED0 + gi
            eng = UniteEngine(seed=seed, record_history=False)
            rows = []
            while not eng.game_over:
                grid = [v for row in eng.grid for v in row]
                rows.append((eng.turn, feats(grid, eng.current_piece), eng.rerolls_left))
                eng.step(pol.select_action(eng))
            total = eng.turn
            for turn, f, rr in rows:
                out.write(json.dumps(dict(seed=seed, turn=turn, rem=total - 1 - turn,
                                          rr=rr, final=eng.score, **f)) + "\n")
            print(f"seed {seed}: score={eng.score} turns={total}", flush=True)


if __name__ == "__main__":
    main()
