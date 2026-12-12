# One small board, from grabbing the next point to planning ahead

[中文版](README.zh-CN.md)

**[👉 Play right in your browser (no install, includes the 5,000+ point AI)](https://changsheng0804-blip.github.io/unite-td-lab/)**

---

## What is this game?

A simple-to-learn, hard-to-master 5×5 number-merging puzzle:
- Each turn you are dealt **1 or 2** numbered tiles (1–6) to place on empty cells.
- **Three or more connected matching numbers** merge upward (`1 → 2 → … → 6 → ★`).
- **Three connected stars (★)** trigger a starburst, clearing a 3×3 area for big points.
- You get **3 rerolls** per game. When the board fills up, the game ends.

Anyone can learn the rules in 10 seconds, but scoring thousands of points is tough because random deals can easily trap key cells. Full rules: [`game/MECHANICS.md`](game/MECHANICS.md). (The original game is called UNITE!.)

**How is it different from 2048? (And why is 5,000 points here a big deal when 2048 scores hit 100,000+?)**

- **Totally different scoring scale**: 2048 doubles every merge — making a single `16384` tile gives +16,384 points in one move, so scores easily reach hundreds of thousands. Here, tiles cap at **6 → ★**: merging three `1`s gives just **+3 points**, and even a hard-earned 3-star blast gives only **+21 points** (cleared neighbors score 0). Reaching **5,000 points** means surviving hundreds of turns and chaining dozens of starbursts.
- **Once placed, tiles never move**: 2048 gives you 4 directions to slide and reorganize the whole board, so memorizing the "keep your biggest tile in a corner" trick goes a long way. Here, it's like **pasting jigsaw pieces**: you pick from dozens of spots each turn, and **every tile stays welded where you drop it** — one bad drop can choke the board ten turns later.
- **Build toward the center, not a corner**: Deals jump randomly between 1 and 6, you need **3+ connected** tiles to merge, and a 3-star blast clears the surrounding 3×3 patch — so **stars belong in the middle, not tucked in a corner**. Keeping open space, lining up triples, growing center stars, and saving your 3 rerolls pull against each other every turn, leaving no fixed routine to memorize.

| Comparison | 2048 | This game |
|---|---|---|
| How points grow | Doubles every merge (100,000+ scores are common) | Caps at 6→★; even a starburst is only **+21** (5,000 = hundreds of turns) |
| How you move | 4 slide directions; tiles shift together | Dozens of placement spots & orders; **tiles never move once placed** |
| Merge rule | Any 2 matching tiles | **3+ connected** matching tiles, landing on the last tile placed (can chain) |
| Making space | Park big tiles in a corner (fixed pattern) | 3 ★ blast a 3×3 patch — stars must be built toward the **center** |
| Luck & recovery | Almost always spawns 2s and 4s | Random 1–6 singles/pairs + only **3 rerolls** per game |

---

## How we trained the AI step by step

This repository tracks four stages of teaching an AI to master the board — from dying in a few dozen moves to averaging **5,000+ points**:

| Stage | How the AI plays | Avg Score | Why the gap? |
|---|---|---:|---|
| **1. Pure greedy** | Always grabs the most points right now, ignoring the future | ~100 | Blocks itself and dies quickly |
| **2. Hand-written, then evolved rules** | Human heuristics (keep high tiles centered, preserve space, build stars), tuned by evolution | ~2,150 | Knows the basics, but formulas break in messy endgames |
| **3. Machine learning (self-play)** | No hand-written formulas — over 10 million self-play games (8M screening + 5M continuation) to learn board intuition | ~3,300 | Intuition learned from real endings beats hand-tuned rules where formulas trade off hopelessly |
| **4. Intuition + deeper lookahead** | Same learned weights (from V3 training — its first wave alone screened 16M self-play games, 8 configs × 2M; no retraining in this stage), plus deeper lookahead when space gets tight and smarter rerolls | **5,000+**<br>(graduation-deal max 28,807) | Strong intuition + deep search avoids dead ends |

The browser demo runs Stage 4 live. You can watch it chain starbursts, or pause at any moment and play the exact same deck yourself.

---

## First, what it is not: no neural network — an experience ledger

<img src="diagrams/mechanism.en.svg" width="100%" alt="Diagram: a concrete position (hold a 6, place at D3 to chain merge into a star and blast), how the ledger scores that move, and the training loop below">

Most people hear "AI" and picture a large model or deep neural network. **This is neither.** There are no layers of artificial neurons here. What it has is an experience ledger that gets sharper with use — the classic machine-learning style called *reinforcement learning*: learning from real outcomes (reward and penalty) instead of being taught answers:

1. **How the ledger works**: the board is cut into many small shapes (2×2 blocks, short lines, and the like), and every shape has a score in the ledger. Reading a position means adding up the relevant shape scores — that sum is its intuition. Four such ledgers total about 1.3 MB.
2. **How it learned**: it played against itself — the first wave (V2) alone ran 8M screening + 5M continuation games. After each game it settles accounts: patterns along high-scoring games gain points, patterns that led to early death lose them. After millions of games the ledger knows which positions are dangerous and which have a future.
3. **How it plays**: it scores every candidate move from the ledger (intuition), then simulates the next few deals to pick the safest, most explosive continuation (simulation).

**Why is it stronger than a human at this one game?** Not because it reasons in language, but because of volume, specialization, and tirelessness: it has played over ten million games (a human lifetime is a thousandth of that), and it only ever practiced this board. In the auto demo you can watch it reserve star positions near the center and avoid isolated holes several moves ahead — computed, not lucky.

**Its limits, stated plainly**: it knows only this board and these rules — take it elsewhere and it knows nothing; it cannot explain its reasons (the ledger's numbers have no verbal meaning to it); change the rules and it must relearn from scratch. It is not general intelligence. It is a specialist that practiced one game until the experience became instinct.

Because all of this is just table lookups plus a little simulation, written in C and compiled to WebAssembly, **it runs smoothly in a phone or laptop browser with no server at all**.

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
