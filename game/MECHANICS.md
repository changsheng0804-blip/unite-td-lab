# UNITE! Core Mechanics Specification (de-commercialized rules only)

> **About this document:** derived from reverse engineering the local
> `UNITE!.app` (`com.sning.unite`, v1.3). It is the rule baseline for the
> reimplementation, simulator and AI benchmarks in this repository.
> All monetization (coins, ads, IAP, sharing) has been stripped; only core
> gameplay remains. Chinese original: [MECHANICS.zh-CN.md](MECHANICS.zh-CN.md).
>
> **Verification status (added 2026-12 review; player-confirmed update
> 2026-12-10):** these rules come from binary reverse engineering. Unit
> tests only prove "the code matches this document", **not** that this
> document matches a real device. Confirmed by an experienced player
> (several years of play, 2026-12-10) and matching the current engine:
> **star explosions clear the center cell**, **forced-single also applies
> to rerolls on island boards**, **game over is judged only after
> settlement when empty cells == 0 (a final placement that merges and
> frees cells continues the game)**, and **chain merges land on the most
> recently placed/generated cell (max-tag continuation)**. Still
> not runtime-verified on device; both remaining items were closed by
> direct code inspection on 2026-12-10 (Ghidra decompilation of the
> settlement chain `0x10000ab30`/`0x10000cddc`/`0x10000d31c`/`0x10000e23c`
> and the dealing chain `0x10000b8e8`/`0x10000cce0`; pseudocode kept
> local, not committed): (a) **deal distribution** — the spawn function's
> only board input is whether an adjacent empty pair exists (none ⇒
> single; otherwise `arc4random` with `r % 3 != 0` ⇒ double, p=2/3),
> `num1 = arc4random % 6 + 1`, `num2` uniform over the remaining five
> values, direction = lowest random bit; score/turn are never read, so
> there is no hidden difficulty adjustment (modulo bias ~2⁻³²,
> negligible). (b) **the complex case** where both tiles of a double each
> trigger a merge whose results then combine — the code is fully
> deterministic: the driver scans the board map in key order
> (`"%d-%d"` string keys, i.e. column-major), resolves only the first
> group of ≥3, erases its other cells immediately, applies the upgrade
> after an animation-delay callback (fresh tag from the incremented
> global counter, score += old num × group size, reinserted into the
> map), then rescans from the beginning. The second group is therefore
> settled against the modified board — possibly including the just-upgraded
> tile with its fresh maximum tag, which then becomes that group's landing
> cell (max-tag getter, first maximum wins ties). The "random" feel on
> device comes from invisible tags, staggered animation delays, and an
> `_rand()` used only for explosion particle jitter (visual only); the
> settlement path itself contains no randomness. To verify at runtime: record
> 3–5 real-device games, write deals/placements as traces, replay them step
> by step through the engine (template: `../datasets/golden_traces/README.md`).
>
> **RNG note:** the real game uses `arc4random`; this engine replaces it with
> a counter-based stream derived from `(seed, turn, rerolls used this turn)`
> (`engine/rng.py`) so results are reproducible and comparable. The
> per-draw probability distribution in §2 is unchanged.

## 1. Overview

- **Board:** 5×5 grid, 25 cells (`PlaceHolder`). Coordinates x ∈ {0..4}
  left→right, y ∈ {0..4} top→bottom. A new game starts completely empty.
- **Tiles:** numbers 1–6, plus the star tile (internal value 7).
- **Loop:** each turn you receive one single tile or a domino (two tiles),
  place it on legal empty cells; auto-merges and chain reactions resolve
  (6 merges into a star; three connected stars trigger a 3×3 explosion);
  then the next piece is dealt. The game ends when the board is full.

## 2. Piece generation (`CellIndicator`)

The original uses a cryptographic RNG (`arc4random`) with **no** hidden
difficulty adjustment — no dependence on score, turn, board maximum, or
combo state, and no deck/shoe. Only two hard structural rules exist:

### 2.1 Single vs double

First check whether at least one pair of orthogonally adjacent empty cells
exists (`hasAdjacentEmptyPair`):

1. **Normal board (adjacent empty pair exists):**
   - Double (`type=1`): **2/3** (original logic: `r % 3 != 0`)
   - Single (`type=0`): **1/3**
2. **Island board (all remaining empties mutually non-adjacent):**
   **100% forced single** — guarantees the player can always place the piece.

Expected cells placed per turn on a normal board: 1/3·1 + 2/3·2 = 5/3 ≈ 1.67.

### 2.2 Values and mutual exclusion

- Values come only from {1..6}; a star is **never** dealt directly.
- Single: `num1` uniform over {1..6} (each 1/6).
- Double: `num1` uniform over {1..6}; `num2` uniform over the remaining
  five values. Hence **`num1 != num2` always** (never [3,3] or [6,6]);
  30 ordered pairs at 1/30 each, 15 unordered pairs at 1/15 each.

### 2.3 Initial orientation

For doubles, orientation is 50/50: horizontal (num1 left, num2 right) or
vertical (num1 top, num2 bottom). Given the ordered pair is already
symmetric, the four orientations end up uniform.

## 3. Controls and placement

### 3.1 Rotation

Singles have no orientation. Doubles rotate clockwise through 4 states:
0 = horizontal (num1 main, num2 right), 1 = vertical (num1 main, num2 below),
2 = horizontal flipped (num2 main, num1 right), 3 = vertical flipped
(num2 main, num1 below).

### 3.2 Write order and `tag` assignment

- A global counter `tagCounter` starts at 100. Every freshly placed tile and
  every merge-upgraded tile gets `tag = ++tagCounter` (globally unique,
  increasing).
- A double is written in fixed spatial order: horizontal → left-to-right
  (x ascending); vertical → top-to-bottom (y ascending). The right/bottom
  tile therefore carries the larger tag.

## 4. Merging, landing cell, and chain settlement

After each placement (and after every merge/explosion), the whole board is
settled repeatedly:

### 4.1 Connectivity

4-directional (no diagonals) BFS over equal numbers. A connected group of
**≥ 3** tiles merges; fewer than 3 does nothing.

### 4.2 Landing cell (`max(tag)` rule)

A merge produces exactly one upgraded tile (`num+1`), placed at the cell
whose tile has the **maximum tag** inside the group. Consequences:

- the just-placed tile (largest tag) absorbs the group and stays;
- with doubles, write order (§3.2) decides which cell wins;
- in chains, the upgraded tile receives a fresh maximum tag, so the next
  link also lands on that same cell.

### 4.3 Upgrade path and multi-group order

- Upgrade path: 1→2→3→4→5→6→Star(7).
- Groups are found by scanning board keys `"%d-%d"` in string order, i.e.
  **column-major**: (0,0)→(0,1)→…→(0,4)→(1,0)→…→(4,4).
- Only the **first** qualifying group is resolved, then the scan restarts
  from the beginning, until no group of ≥3 remains (this yields chain
  reactions naturally).

## 5. Scoring and star explosions

### 5.1 Score formula

ΔScore = num × count, where `num` is the pre-merge value (1–6, or 7 for
stars) and `count` is the number of tiles in the group (≥3).
**No combo multiplier** — every chain step scores independently and linearly.

### 5.2 Star 3×3 explosion

When ≥3 connected stars merge, no "8" is produced. Instead, centered at the
landing cell (max-tag star), a 3×3 blast clears every occupied cell within
|x−x_c|≤1, |y−y_c|≤1 (clipped at edges/corners to 6 or 4 cells).

- The stars' own merge score still counts (7 × star count); other tiles
  cleared by the blast give **no bonus score**.
- **No chain detonation:** another star inside the blast area is destroyed
  directly; it does not trigger a secondary explosion.

## 6. Game over and the completeness invariant

Game over: after a turn's merges/chains/explosions fully settle, if empty
cells == 0 the game ends.

Invariant: because of the island rule (§2.1), whenever at least one cell is
empty, the dealt piece always has a legal placement (the piece is dealt
from the same board it will be placed on). The player can never be stuck
holding an unplaceable double with empties remaining.

## 7. Optional reroll (de-commercialized form)

The original `DeleteItem` button, stripped of commerce, is: discard the
current piece and immediately deal a new one under §2 (no board space
consumed, no turn advance). The original grants **3 free rerolls** per game
(later purchases were monetization and are removed here). In this repo the
count is a configurable parameter (e.g. 3 standard, 0 hardcore).

## 8. Open questions for AI-benchmark design

1. **Mode settings:** original parameters (0 vs 3 rerolls; keep column-major
   scan and `max(tag)` details?) and fixed-seed comparison (implemented:
   counter-based RNG, see header).
2. **Observation/action format:** 5×5 matrix + current piece (± per-cell
   tag / age order), and actions as explicit cells `(x, y, dir)` vs
   agent-issued multi-step plans with step-wise correction.
3. **Skill dimensions:** spatial planning under domino constraints and
   pre-planned blast centers; probability/E​V decisions under the
   `num1 != num2` rule and 1/3 singles; causal prediction of `max(tag)`
   landings and multi-step chains rather than one-step greed.
4. **Metrics:** beyond final score and survival turns — average cells
   cleared per blast, score per placed cell, illegal-action rate
   (instruction following / spatial grounding), and plan consistency.
