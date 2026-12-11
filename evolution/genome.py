"""PolicyGenome plugin loader and 1-ply FastState execution adapter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, Callable

from engine.fast_sim import ALL_ADJ_EDGES, FastState, apply_placement
from engine.models import Action, Piece
from engine.policies import Policy
from engine.search import _legal_raw_placements


def load_genome_module(genome_path: str | Path) -> Any:
    """Dynamically load a genome Python module from disk."""
    path = Path(genome_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Genome file not found: {path}")

    mod_name = f"unite_genome_{path.stem}_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "score_afterstate") or not callable(module.score_afterstate):
        raise ValueError(f"Genome {path.name} missing callable score_afterstate(...)")
    if not hasattr(module, "should_reroll") or not callable(module.should_reroll):
        raise ValueError(f"Genome {path.name} missing callable should_reroll(...)")
    return module


class GenomePolicy(Policy):
    """Executes a loaded PolicyGenome plugin on UniteEngine via FastState."""

    def __init__(self, genome_path: str | Path) -> None:
        self.genome_path = str(Path(genome_path).resolve())
        self.module = load_genome_module(self.genome_path)
        self.meta: dict[str, Any] = dict(getattr(self.module, "GENOME_META", {}))
        self.name = str(self.meta.get("id", Path(self.genome_path).stem))
        self._score_fn: Callable[..., float] = self.module.score_afterstate
        self._reroll_fn: Callable[..., bool] = self.module.should_reroll

    def select_action(self, engine) -> Action:
        assert engine.current_piece is not None
        piece: Piece = engine.current_piece
        state = FastState.from_engine(engine)
        raw = _legal_raw_placements(state.grid, piece.kind, piece.num1, piece.num2 or 0)

        best_action = raw[0][0]
        best_val = -1e18
        best_ns: FastState | None = None
        best_delta = 0

        turn = engine.turn
        rerolls_left = engine.rerolls_left

        for act, i1, n1, i2, n2 in raw:
            ns, delta, blasts, cleared = apply_placement(state, i1, n1, i2, n2)
            val = float(self._score_fn(ns, delta, blasts, cleared, turn, rerolls_left))
            if val > best_val:
                best_val = val
                best_action = act
                best_ns = ns
                best_delta = delta

        if rerolls_left > 0 and best_ns is not None:
            cur_val = float(self._score_fn(state, 0, 0, 0, turn, rerolls_left))
            has_adj = any(state.grid[a] == 0 and state.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
            if bool(
                self._reroll_fn(
                    state,
                    piece,
                    best_val,
                    cur_val,
                    best_ns.empty_count,
                    best_delta,
                    rerolls_left,
                    has_adj,
                    turn,
                )
            ):
                return Action.reroll()

        return best_action
