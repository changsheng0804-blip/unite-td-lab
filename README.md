# UNITE! — a small game you can play, and a hard question for AI

[中文版](README.zh-CN.md)

This repository has two parts. **Part 1 is a playable game.**
**Part 2 is a research topic that uses the game to ask what AI is good at.**
You can use Part 1 without reading Part 2.

---

## Part 1 — Play the game

A 5×5 puzzle: every turn you place a dealt tile (or two tiles) on the board.
Three or more connected equal numbers merge upward (1→2→…→6→★); three
connected stars explode a 3×3 area clear. You get 3 rerolls per game.
The board filling up ends the game. Full rules:
[`game/MECHANICS.md`](game/MECHANICS.md) ·
[中文版](game/MECHANICS.zh-CN.md) ·
standalone game guide: [`game/README.md`](game/README.md)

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

## Part 2 — What this game means for AI

[`research/README.md`](research/README.md) · [中文版](research/README.zh-CN.md)

The game is small, but it stresses something AI systems are bad at:
**planning ahead without painting yourself into a corner.** The board is
tiny, so every committed plan consumes space you may need later. We study
that tension three ways — an AI playing bare (pure reasoning), an AI with a
scratchpad tool (reasoning + checking), and an AI that writes a program
before the game starts (strategy design). Headline findings:

- A program that **learned its judgment from millions of self-played games**
  beats the best hand-written rules by a wide margin at equal search depth
  (3309.6 vs 2150.7 on untouched deals; 4194.4 with deeper search).
  Learning from real outcomes beats hand-crafting scoring rules.
- Ideas that look good in shallow play routinely **reverse** at deeper
  search — the "right balance" moves with how much thinking you can afford.
  Several folk beliefs (e.g. "keep empty space connected") were tested in
  three independent frameworks and falsified.
- Evaluating AI honestly needs the exam itself to be cheat-proof:
  hidden deals, sealed previews, and result-based audits are part of the repo.

Why it matters beyond this game: the core difficulty — committing to a
plan vs keeping options open — is the same judgment needed in software
architecture and most real planning. This repo is a small, fully
reproducible laboratory for that trade-off.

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
| `learned_leaf_exp/` | The self-play TD learned leaf (headline result) + its v3 successor (still training at archive time) |
| `muse_ember_test/` | Reconnaissance funnel: screens, dose sweeps, R3/R4 confirmations, error atlas |
| `evolution/` | Earlier hand-evolved scorer genomes |
| `tradeoff_exp/` | Connectivity ablation (negative result, kept on purpose) |

## Caveats

- Rules come from reverse engineering the original app and have not yet
  been validated against real-device traces (`game/MECHANICS.md` header).
- Seed protocol: tuning on 1–99, reporting on 1001+, graduation on 2001+;
  use a fresh range (e.g. 31001+) for any new "untouched" claim.
- MIT licensed — see `LICENSE`.
