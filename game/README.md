# The Game — play it standalone

[中文版](README.zh-CN.md) · Full rules: [MECHANICS.md](MECHANICS.md)
([中文版](MECHANICS.zh-CN.md)). This part stands alone: you do not need the
research experiments in `../research/` to play, embed, or benchmark this game.

## The game in one paragraph

On a 5×5 board you place dealt tiles — one tile sometimes, two different
tiles more often. Three or more connected equal numbers merge into the next
number (1→2→3→4→5→6→★), freeing space and scoring num×count. Three connected
stars explode the surrounding 3×3 area clear (no extra points for bystanders,
no chain detonations). New tiles are random: 1/3 single, 2/3 double with two
different numbers; if no two empty cells touch, a single is forced, so you
can never be stuck with nowhere to put a tile. Three rerolls per game.
Full board after settling = game over. Coordinates are `A1`–`E5`
(columns A–E, rows 1–5, center `C3`).

## Three ways to use it

### 1. Play it yourself (terminal, no build)

```sh
python3 play_cli.py --seed 42
# C3        place the single tile at C3
# C3 D3     place the two tiles (first number → first cell)
# reroll    swap the current hand (3 per game)
# help/quit
```

### 2. Use it as a Python library

```python
from engine import RandomPolicy, UniteEngine

eng = UniteEngine(seed=42)       # same seed = same deals, reproducible
policy = RandomPolicy(seed=0)    # any object with select_action(engine) -> Action
while not eng.game_over:
    result = eng.step(policy.select_action(eng))
    # result.events explains every merge / chain / explosion of that turn
print(eng.score, eng.turn, eng.stats.to_dict())
```

Useful pieces: `eng.legal_actions()` (every legal move), `eng.preview_action(a)`
(simulate one placement on a sealed copy — no future deals leak),
`eng.clone()`, `render_observation(eng, last_result)` for a text board,
and ready-made players in `engine.policies` / `engine.search`
(a ladder from Random → Greedy → Heuristic → Expectimax search).

### 3. Give it to an AI

Text-only interface (the AI never sees engine objects, seeds, or future deals):

```python
from engine import UniteEnv

env = UniteEnv(seed=42, preview_budget_per_turn=3)
print(env.observe())                      # board + hand + score + rerolls left
print(env.preview("C3"))                  # try one move on a sealed copy
print(env.step("C3 D3"))                  # commit; reply explains what happened
print(env.step("reroll"))                 # or swap the hand
```

For tool-using agents (Claude Code, Cursor, Gemini CLI, …) there is an
MCP server (`python3 -m engine.mcp_server --tier 2 --seeds 1001-1020`,
config example in `../MCP.md`), and a process-isolated pipe variant
(`engine/env_server.py`) for agents that can run code. Invalid moves are
rejected with a specific reason instead of ending the game.

## Benchmarking players

```sh
python3 benchmark.py --suite basic --seeds 50 --seed-start 1001
# held-out deals, mean ± 95% CI, median, and paired differences between neighbours
```

Higher tiers and anti-cheat auditing are documented in `../MCP.md` and
`../AI_ROADMAP.md`. Endgame puzzles (seedless, verified answers) live in
`../datasets/endgame_puzzles.json` and load via `play_cli.py --puzzle`.
