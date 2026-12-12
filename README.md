# UNITE! — One small board, from grabbing the next point to planning ahead

[中文版](README.zh-CN.md)

**[👉 Play right in your browser (no install, includes the 5,000+ point AI)](https://changsheng0804-blip.github.io/unite-td-lab/)**

---

## What is this game?

A simple-to-learn, hard-to-master 5×5 number-merging puzzle:
- Each turn you are dealt **1 or 2** numbered tiles (1–6) to place on empty cells.
- **Three or more connected matching numbers** merge upward (`1 → 2 → … → 6 → ★`).
- **Three connected stars (★)** trigger a starburst, clearing a 3×3 area for big points.
- You get **3 rerolls** per game. When the board fills up, the game ends.

Anyone can learn the rules in 10 seconds, but scoring thousands of points is tough because random deals can easily trap key cells. Full rules: [`game/MECHANICS.md`](game/MECHANICS.md).

---

## How we trained the AI step by step

This repository tracks four stages of teaching an AI to master the board — from dying in a few dozen moves to averaging **5,000+ points**:

| Stage | How the AI plays | Avg Score | Why the gap? |
|---|---|---:|---|
| **1. Pure greedy** | Always grabs the most points right now, ignoring the future | ~100 | Blocks itself and dies quickly |
| **2. Hand-written, then evolved rules** | Human heuristics (keep high tiles centered, preserve space, build stars), tuned by evolution | ~2,150 | Knows the basics, but formulas break in messy endgames |
| **3. Machine learning (self-play)** | No hand-written formulas — plays millions of games against itself to learn board intuition | ~3,300 | Intuition learned from real endings beats hand-tuned rules |
| **4. Intuition + deeper lookahead** | Same learned weights (no retraining), plus 4–5 step lookahead when space gets tight and smarter rerolls | **5,000+**<br>(graduation-deal max 28,807) | Strong intuition + deep search avoids dead ends |

The browser demo runs Stage 4 live. You can watch it chain starbursts, or pause at any moment and play the exact same deck yourself.

---

## How does the AI actually work? (Lightweight machine learning, not an LLM)

It is not a giant neural network or LLM — it uses classic, ultra-fast **reinforcement learning (TD self-play with N-tuple lookup tables)**:

1. **A compact "intuition notebook"**: The 5×5 board is split into small local shapes (like 2×2 blocks and 4-cell lines), each mapped to a score table (only a few hundred KB total).
2. **Millions of self-play games**: Patterns that lead to high scores get rewarded; patterns that lead to early death get penalized. Over millions of games, the table becomes sharp board intuition.
3. **Lookahead search**: On each turn, the AI simulates future random deals several moves ahead and picks the move with the best expected outcome.

Because it is just fast C table lookups + search (compiled to WebAssembly), it runs smoothly right inside your browser with zero backend required.

---

## 3 biggest takeaways

1. **Short-term greed kills**: The real secret isn't grabbing points every turn — it's **keeping options open** so you don't die to a streak of bad deals.
2. **Self-play beats human rules**: Humans struggle to judge whether a move will cause a deadlock 5 turns later; millions of self-play games learn that balance naturally.
3. **Good intuition + selective deep search = a huge leap**: Fast moves on an open board, deeper lookahead in tight endgames — jumping from 3,300 to 5,000+ on the exact same weights.

---

## Run locally

- **Play in your terminal** (Python 3.10+, standard library only):
  ```sh
  python3 play_cli.py
  # Enter coordinates like C3 (single), C3 D3 (double), or reroll
  ```
- **Run the full local visual bench** (sound effects, multi-generation AI comparison, batch stats):
  ```sh
  sh scripts/build.sh
  python3 -m muse_ember_test.game_ui.server --port 8765
  ```
- **Run tests**:
  ```sh
  python3 -m unittest discover -s tests
  ```
- **Use as a Python library or MCP server for LLM agents**: see [`game/README.md`](game/README.md) and [`MCP.md`](MCP.md).

---

## Repository map

| Path | What's inside |
|---|---|
| `game/` | Full game rules & standalone guide (bilingual) |
| `engine/`, `play_cli.py`, `tests/` | Core game engine, CLI mode, and automated tests |
| `learned_leaf_exp/` | Self-play ML training code, final 5,000+ weights, and eval reports |
| `muse_ember_test/game_ui/` | Local visual test bench (source for the web demo) |
| `evolution/` | Earlier rule-based and evolved AI versions |
| `research/` | Full experiment logs and methodology notes (for deep dives) |

*Note: Game mechanics are reverse-engineered. MIT licensed — see [`LICENSE`](LICENSE).*
