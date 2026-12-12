# UNITE! — a small game you can play, and a hard question for AI

[中文版](README.zh-CN.md)

This repository is the story of one small board, learned in four steps:

1. **Rules first.** A greedy player that only grabs points in front of it
   dies within a few dozen moves.
2. **Hand-tuned, then evolved rules** learned to cluster matching tiles and
   save stars for the right moment (≈2150 points).
3. **Self-play learning.** Instead of copying human scores, the AI played
   millions of games against itself and learned judgment from real endings
   (≈3309 at the same search depth).
4. **Refinement without retraining.** Better search, pruning, and reroll
   timing on the *same* learned weights took it to **5052.9** (deepest
   search, blind deals).

You can watch that final AI play — or play the board yourself — right in
your browser (link in Part 1). **Part 1 is a playable game; Part 2 is the
research the game made possible.** You can use Part 1 without reading Part 2.

---

## Part 1 — Play the game

A 5×5 puzzle: every turn you place a dealt tile (or two tiles) on the board.
Three or more connected equal numbers merge upward (1→2→…→6→★); three
connected stars explode a 3×3 area clear. You get 3 rerolls per game.
The board filling up ends the game. Full rules:
[`game/MECHANICS.md`](game/MECHANICS.md) ·
[中文版](game/MECHANICS.zh-CN.md) ·
standalone game guide: [`game/README.md`](game/README.md)

**Play it in your browser (no install)** — the visual test bench is published as a
static page: <https://changsheng0804-blip.github.io/unite-td-lab/> — manual play,
candidate comparison, and the V3.1 champion AI auto-playing (the same C core
compiled to WebAssembly; batch evaluation remains in the local Python version,
[`muse_ember_test/game_ui/`](muse_ember_test/game_ui/README.md)).

**Play it yourself in a terminal** (no build needed for this):

```sh
python3 play_cli.py
# type a cell like C3 (single), C3 D3 (two tiles), or reroll
```

**Play it from code** (the game is a plain Python library):

```python
from engine import RandomPolicy, UniteEngine

eng = UniteEngine(seed=42)          # same seed = same deals, every time
pol = RandomPolicy(seed=0)          # swap in your own player here
while not eng.game_over:
    eng.step(pol.select_action(eng))
print(eng.score, eng.turn)          # final score, turns survived
```

**Let an AI play it** (text in, text out — no engine objects leak):

```python
from engine import UniteEnv

env = UniteEnv(seed=42)
print(env.observe())                 # board + hand + score, as text
print(env.step(env.legal_actions()[0]))  # reply is a step-by-step explanation
```

For tool-using agents there is also an MCP server
(`python3 -m engine.mcp_server --tier 2 --seeds 1001-1020`); see `MCP.md`.
A built-in audit can statistically catch agents that peek at future deals.

## Part 2 — Execution and judgment: what this game can (and cannot) teach AI

[`research/README.md`](research/README.md) · [中文版](research/README.zh-CN.md)

Scope first: using AI fails in three ways — not knowing what is wanted,
knowing the goal but executing it badly over a long horizon, and being
unable to verify the result. Part 2 studies the **middle layer** (plus
verification), not intent understanding.

This game trains exactly that layer: it can only be played well with
global planning — no local greed, different guiding principles per stage,
constant trade-offs between following the plan and abandoning it to
survive. Today's AI left to itself does the opposite (greedy per step, no
global view, drifting from its own plan) and dies quickly. Part 2 tests
five ways to lend it those abilities from outside — externalize the state,
write stage guidelines into the scorer, externalize lookahead into search,
split architect from executor with an error atlas, and learn judgment from
millions of real outcomes (**3309.6 vs 2150.7** for the hand-written
champion at equal depth, Mode 2, blind seeds 1001–1100). Later generations
kept that protocol: V3 at Mode 4 reached 4444.2, and V3.1 — zero-retraining
search optimization on the V3 weights — reached **5052.9** on the same blind
seeds and **5023.8** on graduation deals (2001–2100) at Mode 4. The
transferable payload is the method, not the
tuned numbers — and the boundary matters: intent, values and changing
rules are outside what this laboratory can teach.

## Build & test

```sh
sh scripts/build.sh                      # build the C accelerators (optional for basic play)
python3 -m unittest discover -s tests    # 36 tests
```

Python 3.10+, standard library only. Primary platform macOS/Apple Silicon;
Linux builds with `-O3` (see `scripts/build.sh`).

## Repository map

| Path | What it is |
|---|---|
| `game/` | **Part 1:** playable game guide + full rules (bilingual) |
| `engine/`, `benchmark.py`, `play_cli.py`, `endgame_extractor.py`, `datasets/`, `tests/`, `tools/` | Simulator, baselines, benchmark, puzzles, tests |
| `research/` | **Part 2:** research index (bilingual) |
| `learned_leaf_exp/` | The self-play TD learned leaf + its V3.1 champion (the browser demo's auto-play AI) |
| `muse_ember_test/` | Reconnaissance funnel: screens, dose sweeps, R3/R4 confirmations, error atlas |
| `evolution/` | Earlier hand-evolved scorer genomes |
| `tradeoff_exp/` | Connectivity ablation (negative result, kept on purpose) |

## Caveats

- Rules come from reverse engineering the original app and have not yet
  been validated against real-device traces (`game/MECHANICS.md` header).
- Seed protocol: tuning on 1–99, reporting on 1001+, graduation on 2001+;
  use a fresh range (e.g. 31001+) for any new "untouched" claim.
- MIT licensed — see `LICENSE`.
