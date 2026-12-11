"""Gen 0 Baseline Genome: Phase 2 FastHeuristic(3-Rerolls)."""

from __future__ import annotations

from engine.fast_sim import ALL_ADJ_EDGES, FastState, evaluate_afterstate
from engine.models import Piece

GENOME_META = {
    "id": "gen0_baseline",
    "generation": 0,
    "parents": [],
    "role": "Baseline",
    "hypothesis": "Phase 2 人工校准的 1-ply FastHeuristic(3-Rerolls) 初始基线",
}


def score_afterstate(
    state: FastState,
    score_delta: int,
    star_blasts: int,
    blast_cleared: int,
    turn: int,
    rerolls_left: int,
) -> float:
    return evaluate_afterstate(state, score_delta, star_blasts, blast_cleared)


def should_reroll(
    state: FastState,
    piece: Piece,
    best_val: float,
    cur_val: float,
    best_after_empty: int,
    best_delta: int,
    rerolls_left: int,
    has_adj: bool,
    turn: int,
) -> bool:
    if best_after_empty == 0:
        return True
    empty_now = state.empty_count
    if empty_now >= 12:
        return False
    if best_delta > 0 and best_after_empty >= 5:
        return False
    if best_after_empty <= 2 and best_delta == 0:
        return True
    if empty_now <= 6 and best_delta == 0 and has_adj:
        return True
    if piece.kind == "double" and empty_now <= 9 and best_delta == 0 and (cur_val - best_val) > 65.0:
        return True
    return False
