"""Extract high-density decision endgame puzzles from Expectimax-played games."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import statistics

from engine import Action, ExpectimaxPolicy, STAR_NUM, UniteEngine, render_board_ascii
from engine.policies import GreedyScorePolicy
from engine.search import FastHeuristicPolicy

ROLLOUTS = 60          # Monte Carlo continuations per candidate move
MAX_MOVES = 4          # distinct placements checked (Expectimax top moves) + reroll option
ROLLOUT_SEED_BASE = 7_000_000


def _rollout_values(snapshot: dict[str, Any], action: Action, n: int) -> list[int]:
    """Future points gained after `action`, continuing with FastHeuristic(3-Rerolls).

    Rollout k uses seed ROLLOUT_SEED_BASE + k for every candidate move (common random
    numbers), so move-vs-move differences are paired.
    """
    out: list[int] = []
    pol = FastHeuristicPolicy(use_reroll=True)
    for k in range(n):
        snap = dict(snapshot)
        snap["seed"] = ROLLOUT_SEED_BASE + k
        eng = UniteEngine.from_snapshot(snap, record_history=False)
        base = eng.score
        res = eng.step(action)
        if not res.ok:
            raise RuntimeError(f"rollout illegal {action.format()}: {res.error_message}")
        guard = 0
        while not eng.game_over and guard < 3000:
            eng.step(pol.select_action(eng))
            guard += 1
        out.append(eng.score - base)
    return out


def _verify_answer(eng: UniteEngine, analysis: dict[str, Any]) -> dict[str, Any]:
    """Monte Carlo answer key: is there a move that is clearly (paired 95% CI) best?"""
    snap = eng.to_state_dict()
    moves: list[Action] = []
    for m in analysis["top_moves"]:
        if m["action"] not in moves:
            moves.append(m["action"])
        if len(moves) >= MAX_MOVES:
            break
    if eng.rerolls_left > 0:
        moves.append(Action.reroll())

    vals = {mv.format(): _rollout_values(snap, mv, ROLLOUTS) for mv in moves}
    ranked = sorted(vals.items(), key=lambda kv: statistics.mean(kv[1]), reverse=True)
    best_name, best_v = ranked[0]
    second_name, second_v = ranked[1] if len(ranked) > 1 else (None, None)
    margin = ci = 0.0
    verified = False
    if second_v is not None:
        diffs = [a - b for a, b in zip(best_v, second_v)]
        margin = statistics.mean(diffs)
        ci = 1.96 * statistics.stdev(diffs) / len(diffs) ** 0.5
        verified = margin - ci > 0
    greedy = GreedyScorePolicy().select_action(eng).format()
    return {
        "answer": best_name,
        "verified": verified,
        "margin_vs_second": round(margin, 1),
        "margin_ci95": round(ci, 1),
        "second_best": second_name,
        "expectimax_agrees": analysis["recommended_action"].format() == best_name,
        "greedy_solves": greedy == best_name,
        "move_means": {k: round(statistics.mean(v), 1) for k, v in ranked},
        "rollouts_per_move": ROLLOUTS,
        "rollout_policy": "FastHeuristic(3-Rerolls)",
    }


def _score_candidate_puzzle(engine: UniteEngine, analysis: dict[str, Any]) -> tuple[float, str, str] | None:
    """Evaluate whether a game state makes a compelling planning/execution endgame puzzle.

    Returns (puzzle_score, category, rationale) or None if not interesting.
    """
    empty = engine.empty_count()
    if empty < 3 or empty > 12:
        return None

    top_moves = analysis["top_moves"]
    if len(top_moves) < 2:
        return None

    best_move = top_moves[0]
    q_gap = float(analysis["q_gap"])
    blasts = int(best_move["star_blasts"])
    cleared = int(best_move["blast_cleared"])
    delta = int(best_move["score_delta"])
    should_reroll = bool(analysis["should_reroll"])
    reroll_gain = analysis["reroll_gain"]
    six_or_star = sum(
        1 for row in engine.grid for v in row if v in (6, STAR_NUM)
    )

    # Category 1: Star 3x3 blast setup or chain-into-star explosion
    if blasts >= 1 and cleared >= 4:
        p_score = 320.0 + cleared * 22.0 + min(q_gap, 300.0) * 0.45 + six_or_star * 12.0
        reason = f"存在关键星星引爆解（一举清除 {cleared} 格，得分 +{delta}，策略分差 {q_gap:.1f}）"
        return p_score, "star_blast_setup", reason

    # Category 2: Critical reroll chip decision (either reroll is optimal or borderline)
    if engine.rerolls_left > 0 and reroll_gain is not None and (should_reroll or abs(reroll_gain - 55.0) < 35.0):
        p_score = 260.0 + (12 - empty) * 14.0 + abs(reroll_gain) * 0.35 + six_or_star * 15.0
        rec_str = "建议重抽止损" if should_reroll else "临界可扛，保留筹码更优"
        reason = f"重抽博弈拐点（空位 {empty}，剩余重抽 {engine.rerolls_left}，{rec_str}，EV差 {reroll_gain:+.1f}）"
        return p_score, "critical_reroll", reason

    # Category 3: Multi-merge / high-score rescue under tight space
    if delta >= 15 and empty <= 9 and q_gap >= 70.0:
        p_score = 210.0 + delta * 2.8 + min(q_gap, 250.0) * 0.5 + (10 - empty) * 12.0
        reason = f"紧凑盘面高收益连锁/升级（空位 {empty}，单步 +{delta} 分，策略分差 {q_gap:.1f}）"
        return p_score, "chain_rescue", reason

    # Category 4: Tight survival where wrong placement collapses space
    if empty <= 7 and q_gap >= 85.0:
        p_score = 160.0 + min(q_gap, 300.0) * 0.6 + (8 - empty) * 18.0 + six_or_star * 10.0
        reason = f"残局生存抉择（仅剩 {empty} 空位，最优与中位动作 Q 值差距 {q_gap:.1f}）"
        return p_score, "tight_survival", reason

    return None


def _extract_from_seed(seed: int) -> list[dict[str, Any]]:
    """Run Expectimax on one seed and collect candidate endgame snapshots."""
    eng = UniteEngine(seed=seed, record_history=False)
    policy = ExpectimaxPolicy(beam_width=8, use_reroll=True)

    candidates: list[dict[str, Any]] = []
    reroll_guard = 0
    while not eng.game_over and eng.turn < 3000:
        analysis = policy.analyze_position(eng)
        scored = _score_candidate_puzzle(eng, analysis)
        if scored is not None:
            p_score, category, rationale = scored
            snap = eng.to_state_dict()
            snap["seed"] = None  # public puzzles must not reveal future pieces
            candidates.append(
                {
                    "puzzle_score": round(p_score, 2),
                    "category": category,
                    "rationale": rationale,
                    "seed": seed,
                    "turn": eng.turn,
                    "empty_count": eng.empty_count(),
                    "rerolls_left": eng.rerolls_left,
                    "score": eng.score,
                    "ascii_preview": render_board_ascii(eng),
                    "recommended_action": analysis["recommended_action"].format(),
                    "analysis": {
                        "best_placement": analysis["best_placement"].format(),
                        "best_q": round(float(analysis["best_q"]), 2),
                        "q_gap": round(float(analysis["q_gap"]), 2),
                        "reroll_ev": round(float(analysis["reroll_ev"]), 2)
                        if analysis["reroll_ev"] is not None
                        else None,
                        "reroll_gain": round(float(analysis["reroll_gain"]), 2)
                        if analysis["reroll_gain"] is not None
                        else None,
                        "should_reroll": bool(analysis["should_reroll"]),
                        "top_moves": [
                            {
                                "action": m["action"].format(),
                                "q": round(float(m["q"]), 2),
                                "after_empty": m["after_empty"],
                                "score_delta": m["score_delta"],
                                "star_blasts": m["star_blasts"],
                                "blast_cleared": m["blast_cleared"],
                            }
                            for m in analysis["top_moves"]
                        ],
                    },
                    "snapshot": snap,
                    "_analysis": analysis,
                }
            )

        act = analysis["recommended_action"]
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"Illegal Expectimax action on seed {seed}: {res.error_message}")
        if act.kind == "reroll":
            reroll_guard += 1
            if reroll_guard > 10:
                break

    # Pick at most 2 well-spaced puzzles per seed, then verify their answer key by Monte Carlo.
    candidates.sort(key=lambda c: c["puzzle_score"], reverse=True)
    picked: list[dict[str, Any]] = []
    for cand in candidates:
        if all(abs(cand["turn"] - p["turn"]) >= 5 for p in picked):
            picked.append(cand)
            if len(picked) >= 2:
                break
    for cand in picked:
        eng_v = UniteEngine.from_snapshot(cand["snapshot"], record_history=False)
        cand["mc_check"] = _verify_answer(eng_v, cand.pop("_analysis"))
        cand["answer"] = cand["mc_check"]["answer"]
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract curated UNITE! endgame puzzles.")
    parser.add_argument("--seeds", type=int, default=30, help="Number of seeds to scan.")
    parser.add_argument("--seed-start", type=int, default=2001, help="Starting seed (2001+ keeps puzzles off dev/benchmark seeds).")
    parser.add_argument("--top", type=int, default=20, help="Number of puzzles to keep.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).resolve().parent / "datasets" / "endgame_puzzles.json"),
        help="Output JSON file path.",
    )
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            nested = list(pool.map(_extract_from_seed, seeds))
    else:
        nested = [_extract_from_seed(s) for s in seeds]

    raw_cands = [item for sub in nested for item in sub]
    n_raw = len(raw_cands)
    # Keep only puzzles whose answer is clearly best under Monte Carlo; rank puzzles
    # that one-step greedy cannot solve first (they actually test planning).
    all_cands = [c for c in raw_cands if c["mc_check"]["verified"]]
    all_cands.sort(key=lambda c: (not c["mc_check"]["greedy_solves"], c["puzzle_score"]), reverse=True)

    # Ensure category diversity while keeping highest-quality puzzles
    selected: list[dict[str, Any]] = []
    cat_counts: dict[str, int] = {}
    for cand in all_cands:
        cat = cand["category"]
        if cat_counts.get(cat, 0) < max(3, args.top // 3):
            selected.append(cand)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
        if len(selected) >= args.top:
            break

    if len(selected) < args.top:
        used_keys = {(p["seed"], p["turn"], p["rerolls_left"]) for p in selected}
        for cand in all_cands:
            key = (cand["seed"], cand["turn"], cand["rerolls_left"])
            if key not in used_keys:
                selected.append(cand)
                used_keys.add(key)
            if len(selected) >= args.top:
                break

    cat_counts = {}
    for idx, p in enumerate(selected):
        p["id"] = f"puzzle_{idx:02d}"
        cat_counts[p["category"]] = cat_counts.get(p["category"], 0) + 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed_start": args.seed_start,
        "seeds_scanned": args.seeds,
        "candidates_checked": n_raw,
        "candidates_verified": len(all_cands),
        "note": "answer = Monte Carlo best move (paired 95% CI vs runner-up > 0) under FastHeuristic continuation; NOT a proven optimum. Snapshots carry no seed.",
        "count": len(selected),
        "category_counts": cat_counts,
        "puzzles": selected,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(
        f"已扫描 {args.seeds} 个 Seed，候选 {n_raw} 个，蒙特卡洛验证通过 {len(all_cands)} 个，"
        f"筛选导出 {len(selected)} 道残局题至 {out_path}"
    )
    print("分类分布:", cat_counts)


if __name__ == "__main__":
    main()
