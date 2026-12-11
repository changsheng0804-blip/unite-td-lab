# Part 2 — Execution and judgment: what this game can (and cannot) teach AI

[中文版](README.zh-CN.md) · A standalone research topic built on Part 1
([`../game/`](../game/README.md)).

> **Scope notice.** Using AI in real work fails in three different ways:
> (1) not knowing what is wanted, (2) knowing the goal but executing it
> badly over a long horizon, (3) being unable to verify the result.
> This repository studies **layer (2), plus the verification part of (3)**.
> It does not study layer (1) — intent, ambiguity, and stakeholder values.
> Everything below should be read inside that boundary.

## Why this game, for this question

The game compresses the execution-layer problem into 25 cells: the goal is
fixed and measurable, but reaching it requires *global planning under
constant trade-offs*. Every placement is irreversible (until merges free
space), empty space is a finite resource that gets fragmented by your own
decisions, and the payoff of good setups arrives many turns later.
Anyone who has played it for years learns the same lesson: local greed
dies, and each stage has different guiding principles.

| Stage | Guiding principle |
|---|---|
| Opening (plenty of space) | Stay flexible: keep space connected, build options, don't hoard, don't burn rerolls |
| Midgame (space tightening) | Converge: pull 5s/6s toward stars, keep landing cells open, prepare blast geometry |
| Endgame (few cells left) | Survive first: free space by any merge, spend rerolls only to escape death or lock a blast, break your own setups without hesitation |

## Why bare AI fails here

Left alone with the board as text, a general AI is greedy (it takes the
immediately attractive move), viewless (it re-derives the state from prose
every turn and loses hidden details), and drift-prone (a plan written at
turn 5 is forgotten by turn 60). Measured on this board: random play ≈ 20
points, pure one-step greed ≈ 70, and bare prompt-loop play stays in the
low hundreds — orders of magnitude below scaffolded play. The failure is
structural, not a lack of intelligence: the state, the plan, the judgment
and the memory are all stored in the one place that decays — the context.

## Five externalizations that fix it (each measured, not asserted)

1. **State outside the model.** The environment owns the board; the model
   reads a clean rendering and the legal-move list. State stops being
   reconstructed from memory and stops drifting.
2. **Stage guidelines in the scorer.** Hand-evolved evaluators encode the
   three principles above as weights that shift with space pressure.
   Alone, this lifts shallow play from ~70 to ~550.
3. **Anti-greedy verification outside the model.** Search enumerates future
   deals exactly; a one-step trial tool checks a move before committing.
   This works — with a warning label: the right balance *moves* with search
   depth. Settings that win shallow routinely lose deep (our R4 port failed
   at C depth after passing two shallower layers), so winners must be
   re-earned at each depth.
4. **Learn judgment from real outcomes.** A scorer trained on millions of
   self-played games — from actual endings, not from human-written scores —
   beats the best hand-written scorer at equal search depth
   (3309.6 vs 2150.7; early collapses 5% vs 16%). Imitating hand scores had
   failed badly (292 vs 914). The learned scorer internalizes the
   trade-offs — when to hoard, when to cash in, when to break a setup —
   that hand-rule stacking kept getting wrong, including several folk
   beliefs falsified in three independent frameworks.
5. **Split architect from executor, and keep an error atlas.**
   A reasoning model proposes; fast executors screen hundreds of
   directions; every failure is recorded with its verdict and the
   conditions under which it may deserve a retry. The funnel found that
   most first-round "winners" are luck — fresh-deal retests reversed the
   leaders of the first 34-direction screen, while the survivors of the
   102-direction screen held across three independent deal sets.

The common pattern: **move each capability out of the fragile context** —
state into the environment, criteria into scorers and checklists,
verification into independent tools, judgment into weights, memory into
ledgers — where it becomes exact, persistent, and testable.

## What this does not cover

- **Intent:** what the user actually wants when the request is vague.
  The game's goal is unambiguous; most real difficulty is not.
- **Values beyond score:** safety, cost, taste, stakeholder conflicts have
  no single scalar here.
- **Open worlds:** new rules, new goals, distribution shift. Lessons
  learned in a closed world expire when the world changes — our own
  shallow-to-deep reversals are a miniature of that.
- **Irreversible real costs:** in the game, failure costs compute.
  In the world, it costs money, time, trust.

Transfer the *methods*, not the *parameters*: stage criteria, external
state, budgeted verification, explicit trade-off budgets, and error
atlases travel well; exact weights tuned here do not.

## Reading map

| Path | What to read there |
|---|---|
| `../learned_leaf_exp/overnight_td/MORNING_REPORT.md` | The TD breakthrough, full protocol |
| `../muse_ember_test/COLLABORATION.md` | Roles, evidence rules, recon protocol v2 |
| `../muse_ember_test/routes/ANALYSIS_DEEPER.md` | Deep-layer verdicts on funnel survivors |
| `../muse_ember_test/explore/ANALYSIS_EXPLORE2.md`, `ERROR_ATLAS.md` | The 102-direction screen and its error atlas |
| `../muse_ember_test/proposals/` | R3 (pass) and R4 (fail) C-depth confirmations, filled in §7 |
| `../evolution/` | Earlier generation of evolved hand scorers (historical layer) |
| `../tradeoff_exp/` | Connectivity ablation at C depth (negative, kept deliberately) |
