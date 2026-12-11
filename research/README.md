# Part 2 — Teaching AI to plan: what a tiny puzzle game reveals

[中文版](README.zh-CN.md) · This part is a standalone research topic built on
Part 1 ([`../game/`](../game/README.md)). The game is finished; this part
asks a question the game happens to expose very clearly:

> **Can an AI that is naturally greedy and drift-prone be given planning,
> architecture, judgment and trade-off ability — and if so, what does
> that teach us about using AI on long-horizon tasks?**

## 1. Why this game is hard: it forces architecture thinking

Anyone who has played this game for years learns the same lesson: every
effective style is a *policy with stages*, not a sequence of greedy moves.

| Stage | Guiding principle |
|---|---|
| Opening (plenty of space) | Stay flexible: keep empty space connected, build pairs and options, don't hoard high tiles, don't burn rerolls |
| Midgame (space tightening) | Converge: pull 5s/6s toward existing stars, keep double-reachable landing cells open, prepare the blast geometry |
| Endgame (few cells left) | Survive first: merge anything that frees space, spend rerolls only to escape death or lock a blast, break your own setups without hesitation if they block you |

Two consequences follow. First, **local optima are traps**: the move that
scores most right now often fills the corridor you need three turns later.
Second, **the right balance moves**: how much to plan versus how much to
react depends on how much space and how much computation you have. The core
skill is neither planning nor improvisation — it is *judgment about
trade-offs*, exercised continuously.

## 2. Why today's AI struggles bare

A general-purpose AI (especially a transformer-based language model) brought
to this board without scaffolding has three characteristic weaknesses:

- **Greedy by default.** It picks what looks best for the immediate step —
  the textual equivalent of always taking the locally highest reward.
  On this board that dies fast: random play scores ~20, pure one-step greed
  ~70, and bare prompt-loop play lands in the same low territory, far below
  any scaffolded player.
- **No global view.** It has no built-in simulator of the board; the state
  must be re-read from text every turn, and hidden details (each tile's age
  order, which decides where merges land) live only in the history it may
  misremember.
- **Drift over long executions.** A game lasts 50–400 turns. A written plan
  ("first build stars in the center") decays as context fills; the model
  quietly stops following it and slides back to per-step greed.

None of this is a defect of intelligence in general — it is what the
architecture is: next-token prediction over a context window, strong at
articulating plans, weak at executing hundreds of exact steps from memory.

## 3. What we tried instead: scaffolding that lends the AI a plan

The repository is, in effect, a series of experiments in *giving* the AI
the missing capabilities from outside, then measuring which gifts work:

1. **Externalize the state.** The environment/program owns the board;
   the AI sees a clean rendering (`A1`–`E5`) and legal moves, and cannot
   misremember the position. State stops being re-derived from prose.
2. **Write the stage guidelines into the scorer.** Hand-evolved evaluators
   encode opening/midgame/endgame principles as weights that shift with
   empty-cell count ("pressure"). This alone lifts play from ~70 to ~550.
3. **Externalize lookahead.** Search enumerates future deals exactly
   instead of imagining them. It works — and reveals that the optimal
   trade-off *moves* with search depth: settings that win shallow routinely
   lose deep (our R4 port failed at C depth after passing two shallower
   layers). Planning depth is itself a trade-off decision.
4. **Learn judgment from real outcomes.** Letting a system play millions of
   self-play games and learn "what is this position worth?" from actual
   endings — instead of from human-written scores — produced the largest
   jump in the project: at equal search depth, **3309.6 vs 2150.7** for the
   best hand-written champion, with early collapses cut from 16% to 5%.
   Imitating hand scores had failed badly (292 vs 914); learning from
   outcomes succeeded. The learned scorer internalizes the trade-offs
   (when to hoard, when to cash in, when to break a setup) that hand rules
   kept getting wrong — including several folk beliefs we falsified in
   three independent frameworks (e.g. "keep empty space connected").
5. **Split architect from executor, and keep an error atlas.**
   A reasoning model proposes strategies; fast executors run hundreds of
   directions in parallel; every failure is recorded with the conditions
   under which it might deserve a retry. The funnel (102 directions →
   fresh-deal retests → ablations) exists because most first-glance
   "winners" are luck, and most dead ends are only valuable if written down.

The pattern across all five: **none of them asks the model to simply "try
harder" at bare play.** Each moves one capability out of the fragile
context — into the environment, the scorer, the search, the weights, or
the process — where it becomes exact, persistent, and testable.

## 4. Why this transfers beyond the game

Long-horizon agent work (writing a large program, running a project,
operating a system) has the same shape as this board: commitments consume
future options, local wins routinely block global goals, and execution
drifts from plan over hundreds of steps. The transferable lessons are
concrete:

- **Stage guidelines beat one-size plans.** Define what "good" means per
  phase (exploration vs convergence vs survival) and check against the
  phase you are actually in.
- **Externalize state.** Keep the authoritative board — files, tests,
  ledgers — outside the model's context; let the model read clean
  renderings instead of reconstructing state from prose.
- **Anti-greedy checks.** Rollouts, tests and lookahead exist to catch
  locally attractive moves that destroy future options. Budget for them.
- **Make trade-offs explicit.** Reroll spending, risk budgets, bail-out
  criteria: decisions that stay implicit get made by drift.
- **Learn from outcomes, keep an error atlas.** Postmortems with verdicts
  and revisit-conditions compound; unrecorded failures repeat.

## 5. Reading map

| Path | What to read there |
|---|---|
| `../learned_leaf_exp/overnight_td/MORNING_REPORT.md` | The TD breakthrough, full protocol and raw data |
| `../muse_ember_test/COLLABORATION.md` | Roles, evidence rules, recon protocol v2 |
| `../muse_ember_test/routes/ANALYSIS_DEEPER.md` | Deep-layer verdicts on funnel survivors |
| `../muse_ember_test/explore/ANALYSIS_EXPLORE2.md`, `ERROR_ATLAS.md` | The 102-direction screen and its error atlas |
| `../muse_ember_test/proposals/` | R3 (pass) and R4 (fail) C-depth confirmations, filled in §7 |
| `../evolution/` | Earlier generation of evolved hand scorers (historical layer) |
| `../tradeoff_exp/` | Connectivity ablation at C depth (negative, kept deliberately) |
