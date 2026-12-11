"""Gen 1 Explorer 2 (Reroll Strategist): Exact 21/6-Outcome EV Reroll Policy."""

from __future__ import annotations

from engine.fast_sim import (
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    NEIGHBORS4,
    STAR_NUM,
    FastState,
    apply_placement,
    evaluate_afterstate,
)
from engine.models import Piece

GENOME_META = {
    "id": "gen1_reroll",
    "generation": 1,
    "parents": ["gen0_baseline"],
    "role": "RerollStrategist",
    "hypothesis": (
        "Replacing blind heuristic reroll rules with exact 21/6-outcome expected 1-ply afterstate "
        "value (E[V_reroll] - best_val) gated on empty_count <= 13 and a dynamic option cost "
        "calibrated to reroll scarcity, board openness, island state, and 2-Star/Star-adjacent-6 "
        "conversion windows will eliminate wasted rerolls and convert stranded Star boards into blasts."
    ),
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


def _exact_reroll_ev(
    state: FastState,
    piece: Piece,
    best_val: float,
    has_adj: bool,
    turn: int,
    rerolls_left: int,
) -> float:
    """Compute exact 1-ply expected afterstate value over the 21 open or 6 island outcomes."""
    grid = state.grid
    empty_indices = [i for i in range(25) if grid[i] == 0]
    if has_adj:
        adj_edges = [(a, b) for a, b in ALL_ADJ_EDGES if grid[a] == 0 and grid[b] == 0]
        outcomes = OPEN_CHANCE_OUTCOMES
    else:
        adj_edges = []
        outcomes = ISLAND_CHANCE_OUTCOMES

    cur_kind = piece.kind
    if cur_kind == "single":
        cur_n1 = piece.num1
        cur_n2 = 0
    else:
        p2 = piece.num2 or 0
        if piece.num1 <= p2:
            cur_n1, cur_n2 = piece.num1, p2
        else:
            cur_n1, cur_n2 = p2, piece.num1

    ev = 0.0
    for kind, n1, n2, prob in outcomes:
        # Reuse already-computed exact best_val for the outcome matching current piece
        if kind == cur_kind and n1 == cur_n1 and n2 == cur_n2:
            ev += prob * best_val
            continue

        best_v = -1e18
        if kind == "single":
            for idx in empty_indices:
                ns, delta, blasts, cleared = apply_placement(state, idx, n1)
                v = score_afterstate(ns, delta, blasts, cleared, turn, rerolls_left)
                if v > best_v:
                    best_v = v
        else:
            for a, b in adj_edges:
                ns1, d1, b1, c1 = apply_placement(state, a, n1, b, n2)
                v1 = score_afterstate(ns1, d1, b1, c1, turn, rerolls_left)
                if v1 > best_v:
                    best_v = v1
                ns2, d2, b2, c2 = apply_placement(state, b, n1, a, n2)
                v2 = score_afterstate(ns2, d2, b2, c2, turn, rerolls_left)
                if v2 > best_v:
                    best_v = v2

        ev += prob * best_v
    return ev


def _star_conversion_signals(grid: list[int]) -> tuple[int, int, int, int]:
    """Return (star_count, adj_star_pairs, star_adj_sixes, six_count)."""
    star_count = 0
    six_count = 0
    star_adj_sixes = 0

    for idx in range(25):
        v = grid[idx]
        if v == STAR_NUM:
            star_count += 1
        elif v == 6:
            six_count += 1
            for nb in NEIGHBORS4[idx]:
                if grid[nb] == STAR_NUM:
                    star_adj_sixes += 1
                    break

    adj_star_pairs = 0
    if star_count >= 2:
        for a, b in ALL_ADJ_EDGES:
            if grid[a] == STAR_NUM and grid[b] == STAR_NUM:
                adj_star_pairs += 1

    return star_count, adj_star_pairs, star_adj_sixes, six_count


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
    if rerolls_left <= 0:
        return False

    # Always escape guaranteed lethal immediately
    if best_after_empty == 0:
        return True

    empty_now = state.empty_count
    # Keep open-board turns ultra-fast and preserve rerolls for tight/high-leverage positions
    if empty_now > 13:
        return False

    ev_reroll = _exact_reroll_ev(state, piece, best_val, has_adj, turn, rerolls_left)
    reroll_gain = ev_reroll - best_val

    # Nonlinear scarcity cost: 1st reroll is affordable, last reroll is precious survival insurance
    if rerolls_left >= 3:
        scarcity_cost = 0.0
    elif rerolls_left == 2:
        scarcity_cost = 20.0
    else:
        scarcity_cost = 46.0

    # Board openness cost: higher empty_count means more free turns to draw naturally
    openness_cost = max(0, empty_now - 6) * 15.0

    # On an island board with >= 5 cells left, future draws are already 100% singles
    island_cost = 14.0 if (not has_adj and empty_now >= 5) else 0.0

    # Slight urgency discount when the best placement leaves <= 2 empty cells
    urgency_discount = 12.0 if best_after_empty <= 2 else 0.0

    # High-leverage Star / 6 conversion discount when current move isn't already a 6/Star merge
    star_discount = 0.0
    if best_delta < 18:
        star_count, adj_star_pairs, star_adj_sixes, six_count = _star_conversion_signals(
            state.grid
        )
        if adj_star_pairs >= 1:
            star_discount += 26.0
        elif star_count >= 2:
            star_discount += 18.0

        if star_adj_sixes >= 2 or (star_adj_sixes >= 1 and six_count >= 2):
            star_discount += 16.0
        elif star_adj_sixes >= 1:
            star_discount += 10.0

        if star_discount > 36.0:
            star_discount = 36.0

    option_cost = max(
        20.0,
        52.0 + scarcity_cost + openness_cost + island_cost - urgency_discount - star_discount,
    )

    return reroll_gain > option_cost
