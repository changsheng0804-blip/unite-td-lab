# Part 1 — The Game (UNITE! reconstruction & benchmark)

[中文版](README.zh-CN.md) · **Standalone introduction to the game itself.**
Everything needed to run and understand the game, without the research
experiments in `../research/` (which build on top of this part).

## What the game is

A 5×5 puzzle game (reverse-engineered from the iOS app `com.sning.unite` v1.3,
monetization stripped). Each turn you place a dealt single tile or domino
onto empty cells. Three or more orthogonally connected equal numbers merge
into the next number, chaining upward 1→…→6→★. Three connected stars
explode a 3×3 area clear. You have 3 rerolls per game; the game ends when
the board fills up. The full rules — dealing probabilities, the `max(tag)`
landing rule, column-major settlement order, scoring, explosions — are in
[**MECHANICS.md**](MECHANICS.md) (中文：[MECHANICS.zh-CN.md](MECHANICS.zh-CN.md)).

> Rules are from binary reverse engineering and are not yet validated
> against real-device traces (see the verification note in MECHANICS.md).

## Run it (from the repository root)

```sh
sh scripts/build.sh   # builds the C accelerator used by search baselines (optional for basic play)
python3 play_cli.py   # interactive terminal play (A1–E5 coordinates)
python3 -m unittest discover -s tests   # engine test suite
```

## Code map (game part)

| Path | Contents |
|---|---|
| `../engine/core.py` | Deterministic simulator: placement, merges, chains, explosions, scoring |
| `../engine/rng.py` | Counter-based piece stream — same deal for every policy on a seed |
| `../engine/fast_sim.py`, `../engine/_fast_sim_c.c`, `../engine/c_search.py` | Fast flat simulator and C expectimax search (bit-exact vs `core.py`, guarded by tests) |
| `../engine/policies.py`, `../engine/search.py` | Tier-0 baselines: Random → Greedy → Heuristic → Expectimax |
| `../engine/env.py`, `../engine/env_server.py`, `../engine/mcp_server.py` | Agent-facing environments (Tier 1–3); see `../MCP.md` |
| `../engine/audit.py` | Foresight audit: statistically detects agents that peek at future deals |
| `../benchmark.py` | Held-out benchmark (seeds 1001+, 95% CI + paired differences) |
| `../datasets/` | Held-out benchmark data (1001–1200), MC-verified endgame puzzles (seedless) |
| `../tools/replay_golden.py` | Replay real-device traces against the engine (first divergence = rule to fix) |
| `../tests/` | Engine, phase-2, MCP, audit and C-equivalence tests |

Coordinates shown to humans/agents are `A1`–`E5` (column A–E, row 1–5, center
`C3`); doubles are placed with explicit cell binding (`place_pair(first, second)`),
and every step returns a causal trace (tags, merge targets, blast cells).
