# Part 2 — Research Experiments (built on Part 1)

[中文版](README.zh-CN.md) · This part assumes Part 1 (the game in `../game/`).
Nothing here changes the game rules; everything is strategy research on top
of the simulator. Start with `../muse_ember_test/COLLABORATION.md`, which
defines the roles (architect proposes → executor runs → evidence decides).

## Headline result: self-play TD learned leaf (`../learned_leaf_exp/`)

Pure-C self-play TD(λ) with symmetric N-tuple features, trained on 8M+
self-play games, then specialized with 2-ply self-play. The learned leaf
inside the *same* search skeleton beats the hand-written champion
(nowhere below, seeds 1001–1100, 3 rerolls):

| Player | Mean | P50 | Collapse <600 |
|---|---:|---:|---:|
| Hand-written champion S03 (C expectimax) | 2150.7 | 1847 | 16% |
| Learned leaf, same depth (Mode 2) | **3309.6** | 2516 | 5% |
| Learned leaf + 4-ply search (Mode 3) | **4194.4** | 3596 | 4% |

Details, raw per-game files and reproduction commands:
`../learned_leaf_exp/overnight_td/MORNING_REPORT.md`.
`../learned_leaf_exp/v3_multistage/` is the follow-up campaign (16M-game
pretraining, ensemble, 5-ply endgame) — its weights were still training at
archive time and are intentionally not in this snapshot.

## The funnel (how candidates earn their way deeper)

1. **Reconnaissance screen** (cheap, hundreds of directions):
   `../muse_ember_test/explore/` — 102 directions × 100 fresh games,
   paired vs control; survivors retested on another fresh set, then ablated.
   Result: 4 shallow survivors (X23 combo, w_open=28, w_empty=48, w_center=3.5);
   a 34-direction first screen whose leaders all reversed on retest
   (winner's curse, caught by design). Every verdict is recorded in
   `../muse_ember_test/explore/ERROR_ATLAS.md`.
2. **Dose-response + deepening** (`../muse_ember_test/routes/`):
   single-variable changes inside a 2-ply search skeleton, 4-dose sweeps,
   plus parallel death-cause mining by sub-agents. Results:
   connectivity bonuses fail in every framework tested (three independent
   confirmations, including `../tradeoff_exp/` at C depth);
   learned-leaf-as-leaf confirms (+67±17 pooled vs weak leaf, but −89 vs
   the tuned hand leaf — see `../routes/ANALYSIS_DEEPER.md`).
3. **Confirmation at the real depth** (`../muse_ember_test/r3_experiment.py`,
   `r4_experiment.py`): the shallow survivors ported to the C engine.
   R3 hybrid fusion worked (S03 baseline above); the V1 port (R4) then
   **failed** at C depth — all promoted variants scored 1816–1920 vs the
   2150.7 baseline. Lesson recorded in both proposals' §7: balance points
   move with search depth; shallow winners must be re-earned at depth.
4. **Evolution lab** (`../evolution/`): the earlier generation of hand/evolved
   scorer genomes (26 files) with fork-point attribution — historical layer
   that produced the base scorers the funnel later dissected.

## Reading order

1. `../muse_ember_test/COLLABORATION.md` — roles, evidence rules, recon protocol v2
2. `../learned_leaf_exp/overnight_td/MORNING_REPORT.md` — the TD breakthrough
3. `../muse_ember_test/routes/ANALYSIS_DEEPER.md` — deep-layer verdicts
4. `../muse_ember_test/explore/ANALYSIS_EXPLORE2.md` + `ERROR_ATLAS.md` — the 102-direction screen
5. `../muse_ember_test/proposals/proposal_r3_hybrid_deep_search.md` §7 and
   `proposal_r4_v1_port_to_c.md` §7 — C-depth confirmations (pass and fail)
