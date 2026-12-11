# Part 2 — Research: what this game means for AI

[中文版](README.zh-CN.md) · This part is a standalone research topic built on
Part 1 ([`../game/`](../game/README.md)). The game itself is finished;
the open question is what playing it reveals about AI.

## The one-minute version

Why use a tiny puzzle game to study AI? Because it compresses a generic
hard problem into 25 cells: **you must plan ahead, but every plan consumes
the board space you will need later.** Commit too much and your own layout
walls you in; plan too little and you waste every opening. That single
tension — commitment vs keeping options open — is the same judgment that
makes software architecture, scheduling, and strategy hard. The game lets
us measure it cheaply: a full game takes milliseconds to simulate, deals are
reproducible by seed, and luck can be averaged out over hundreds of games.

We ask the question three ways, which are also the three exam tiers:

1. **Bare brain** — the AI sees only text and answers each move itself.
   Measures live spatial reasoning and lookahead-in-your-head.
2. **Brain + scratchpad** — same, plus a one-step trial tool and a plan memo.
   Measures reasoning with cognitive aids.
3. **Write a program first** — the AI designs rules/search *before* the game;
   a fast program then plays every move. Measures strategy distillation:
   turning understanding into something testable.

Most public "AI plays a game" results mix these up. Keeping them separate
is the point of this repository.

## What we found (plain conclusions, details linked)

1. **Learning from real outcomes beats hand-written judgment.**
   A leaf scorer trained by millions of self-played games (no human rules in
   the loop) beats the best hand-written scorer at equal search depth:
   3309.6 vs 2150.7 on untouched deals, and it collapses early far less
   often (5% vs 16%). An earlier version that merely *imitated* hand scores
   failed badly (292 vs 914) — copying lessons is not learning.
   (`../learned_leaf_exp/overnight_td/MORNING_REPORT.md`)
2. **The right balance moves with thinking depth.**
   Parameter settings that win under shallow search routinely lose under
   deep search, and vice versa. "The optimal trade-off" is not a constant;
   it is a function of how much computation stands behind the judgment.
   (R4 confirmation failure: `../muse_ember_test/proposals/proposal_r4_v1_port_to_c.md` §7)
3. **Several folk beliefs about this game are simply wrong.**
   "Keep empty space connected", "penalize boards whose next-card outcomes
   look bad", "keep diverse-looking moves in the beam" — each was tested in
   multiple independent frameworks and falsified or found inert.
   Deaths are usually *small star clusters that never grow a third member*,
   not scattered stars, and not piles of high tiles.
4. **Failures are an asset when recorded properly.**
   Every screened direction is kept in an error atlas with its verdict and
   the conditions under which it might deserve a retry
   (`../muse_ember_test/explore/ERROR_ATLAS.md`). The funnel that produces
   them — screen dozens of directions cheaply, retest survivors on fresh
   deals, ablate the winners — is documented as a reusable protocol in
   `../muse_ember_test/COLLABORATION.md` §8.

## Why this matters outside the game

- **Architecture and planning:** the hard part is rarely generating a plan;
  it is deciding which commitments are worth their irreversibility.
  This game makes that judgment measurable in minutes.
- **Learning vs hand-crafting:** wherever a simulator is fast, letting a
  system learn values from real outcomes can replace thousands of fragile
  hand-tuned rules — if the evaluation is honest enough to prove it.
- **Honest evaluation:** if the evaluated system can see or compute the
  future, the exam is meaningless. Hidden deals, sealed previews and
  result-based cheating audits (`../engine/audit.py`) are reusable design
  patterns for any agent benchmark.

## Where things live

| Path | What to read there |
|---|---|
| `../learned_leaf_exp/overnight_td/MORNING_REPORT.md` | The TD breakthrough, full protocol |
| `../muse_ember_test/COLLABORATION.md` | Roles (architect vs executor), evidence rules, recon protocol v2 |
| `../muse_ember_test/routes/ANALYSIS_DEEPER.md` | Deep-layer verdicts on the funnel survivors |
| `../muse_ember_test/explore/ANALYSIS_EXPLORE2.md`, `ERROR_ATLAS.md` | The 102-direction screen and its error atlas |
| `../muse_ember_test/proposals/` | R3 (pass) and R4 (fail) C-depth confirmations, filled in §7 |
| `../evolution/` | Earlier generation of evolved hand scorers (historical layer) |
| `../tradeoff_exp/` | Connectivity ablation at C depth (negative, kept deliberately) |
