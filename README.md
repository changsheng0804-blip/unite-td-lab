# UNITE! — Game Reconstruction, Agent Benchmark & Self-Play TD Learning

[中文版](README.zh-CN.md) · This repository is organized in two parts:
**Part 1 — the game** ([`game/`](game/README.md): rules, simulator, benchmark)
and **Part 2 — research experiments** ([`research/`](research/README.md):
evolution, reconnaissance funnel, C-depth confirmations, TD learned leaf).
Code stays at the top level for stable imports; the two parts are entry
documents + indexes, not moved code.

A reverse-engineered reconstruction of the mobile puzzle game **UNITE!**
(5×5 board, merge 1→6→★, 3×3 star explosions, 3 rerolls per game),
turned into (1) a deterministic simulator + anti-leak agent benchmark,
(2) a strategy-evolution lab, and (3) a pure-C self-play TD(λ) N-tuple
learning program whose learned leaf now beats the hand-written champion.

> **Verification status:** game rules come from binary reverse engineering
> and have **not** yet been validated against a real device trace
> (see `CORE_MECHANICS.md` header and `datasets/golden_traces/README.md`).
> Scores below are simulator results under those reconstructed rules.

## Headline result (learned leaf, `learned_leaf_exp/overnight_td/`)

Trained purely by C self-play (8M TD games, then 2-ply self-play specialization),
evaluated in the Python engine on untouched seeds 1001–1100 (3 rerolls):

| Player | Mean | P50 | ≥600-collapse | Paired vs S03 |
|---|---:|---:|---:|---|
| Hand-written champion S03 (C expectimax, 3-ply+4-ply endgame) | 2150.7 | 1847 | 16% | — |
| Learned leaf, same search depth (Mode 2) | **3309.6** | 2516 | 5% | 66W/33L/1D (+1159) |
| Learned leaf + 4-ply deep search (Mode 3) | **4194.4** | 3596 | 4% | 70W/30L (+2044) |
| Learned leaf Mode 3, graduation seeds 2001–2100 | 3438.7 | 2329 | 11% | vs S03 there: 2034.2 |

Full protocol and raw per-game files: `learned_leaf_exp/overnight_td/MORNING_REPORT.md`,
`learned_leaf_exp/overnight_td/evals/blind_*.jsonl`. A v3 campaign
(16M-game pretraining + ensemble + 5-ply endgame) lives in
`learned_leaf_exp/v3_multistage/` — **its weights were still training at
archive time and are not in this snapshot** (code and runner are).

## Repository map (two parts)

| Path | What it is |
|---|---|
| `game/README*`, `game/MECHANICS*` | **Part 1:** standalone game introduction + full rules (bilingual); root `CORE_MECHANICS.md` is a redirect stub to `game/MECHANICS.zh-CN.md` |
| `research/README*` | **Part 2:** research index (bilingual) — funnel, confirmations, TD headline pointers |
| `AI_ROADMAP.md`, `GEMINI.md` | Benchmark design / tier roadmap, evidence rules |
| `engine/` | Deterministic simulator (`core.py`), fast flat simulator (`fast_sim.py`), C expectimax (`_fast_sim_c.c`, `c_search.py`), policies/search baselines, env/MCP server for agents, anti-cheat foresight audit |
| `benchmark.py`, `play_cli.py`, `endgame_extractor.py` | Held-out benchmark runner (95% CI + paired diffs), human CLI, endgame puzzle extractor |
| `evolution/` | Policy-genome evolution lab (26 hand/evolved scorers, archive, fork-point attribution) |
| `muse_ember_test/` | Reconnaissance funnel experiments: parameter sweeps (R1–R2), C hybrid deep-search R3 + V1-port R4 (`r3_experiment.py`, `r4_experiment.py`), multi-route dose sweeps (`routes/`), 102-direction screen + error atlas (`explore/`) |
| `learned_leaf_exp/` | **TD learned leaf**: `overnight_td/` (finished champion + trainer + evals), `v3_multistage/` (in-progress upgrade), `run_mvp.py` (earlier supervised attempt that failed — kept as a negative result) |
| `tradeoff_exp/` | Connectivity ("breathing space") ablation on the C champion (negative result, kept) |
| `datasets/`, `tests/`, `tools/` | Held-out seeds & puzzles, unit tests, audit/golden-trace tools |

## Build & quickstart

Requirements: Python 3.10+ (engine and runners use only the standard library),
a C compiler (`clang` recommended). Primary platform macOS/Apple Silicon;
on Linux the same sources build with `-O3` (the loaders reference `.dylib`
file names — keep them, `ctypes` loads by path).

```sh
sh scripts/build.sh          # builds all native libraries from source
python3 -m unittest discover -s tests   # 36 tests (needs engine/libfast_sim.dylib)
```

Reproduce the headline TD result (5 games, ~2 min; expected scores
4085 / 1105 / 5573 / 6229 / 7045 for seeds 1001–1005):

```sh
python3 learned_leaf_exp/overnight_td/run_overnight.py --eval-worker \
  --engine-kind TD \
  --model-path learned_leaf_exp/overnight_td/models/M3_C7_lam07_g99_notc_2plySP.bin \
  --gamma 0.99 --search-mode 2 --rerolls 3 --r1 60 --r2 90 --r3 130 \
  --seeds-json "[1001,1002,1003,1004,1005]" --out /tmp/td_check.jsonl
cat /tmp/td_check.jsonl
```

Baselines and other experiments:

```sh
python3 benchmark.py --suite basic --seeds 50 --seed-start 1001   # Tier-0 ladder with CIs
python3 -m muse_ember_test.explore.run_explore --smoke            # reconnaissance funnel smoke test
python3 -m muse_ember_test.r4_experiment --stage stage1           # R4 C-port experiment (equivalence gate runs first)
```

## Notes for reproducers

- Binaries (`*.dylib`, trainer executables) are **not** committed; build them
  with `scripts/build.sh`. TD model weights (`*.bin`) for the finished
  overnight champion **are** committed so the headline result can be checked
  without retraining (retraining takes ~3 hours on 8 cores).
  Intermediate per-shard raw files from screening rounds were pruned in the
  cleanup commit; aggregate tables + paired statistics remain in the
  summary CSV/JSON files, and every runner can regenerate its raw files.
- Some historical result files contain absolute paths from the original
  machine (`/Users/...`); they are cosmetic. Code derives paths from `__file__`.
- Seed protocol (see `GEMINI.md`): 1–99 tuning, 1001+ held-out reporting,
  2001+ graduation, fresh ranges (e.g. 21001+, 22001+) for new experiments.
  The 1001–1100 set has now been used by several experiments — prefer a fresh
  range for any new "untouched" claim.
- The MCP agent benchmark (`MCP.md`, Tier 2/3) needs a referee secret salt
  via `UNITE_SECRET_SALT` env var or `--salt-file`; never commit a real salt.

## License

MIT — see `LICENSE`.
