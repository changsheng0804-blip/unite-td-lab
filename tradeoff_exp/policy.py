"""Isolated experimental C policy for testing dynamic trade-off mechanisms."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from engine.fast_sim import FastState
from engine.models import Action
from engine.policies import Policy

_LIB_PATH = Path(__file__).resolve().parent / "libtradeoff_sim.dylib"
_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        if not _LIB_PATH.exists():
            raise RuntimeError(f"Experimental C library not found at {_LIB_PATH}")
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.init_tables.argtypes = []
        lib.init_tables.restype = None

        lib.c_select_action.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.c_select_action.restype = ctypes.c_int

        lib.c_set_hybrid_params.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        lib.c_set_hybrid_params.restype = None

        lib.c_set_search_params.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.c_set_search_params.restype = None

        lib.c_set_tradeoff_params.argtypes = [
            ctypes.c_double,  # oxygen_strength
            ctypes.c_double,  # connectivity_w
            ctypes.c_double,  # risk_lambda
            ctypes.c_double,  # risk_alpha
            ctypes.c_int,     # risk_max_empty
        ]
        lib.c_set_tradeoff_params.restype = None

        lib.init_tables()
        _LIB = lib
    return _LIB


def configure_tradeoff_engine(
    *,
    pad_hygiene_w: float = 1.0,
    tile5_funnel_w: float = 1.0,
    star3_pen_scale: float = 1.0,
    rim_fuel_w: float = 1.0,
    endgame_4ply_empty: int = 7,
    k3_full: int = 6,
    k4_end: int = 3,
    oxygen_strength: float = 0.0,
    connectivity_w: float = 0.0,
    risk_lambda: float = 0.0,
    risk_alpha: float = 0.25,
    risk_max_empty: int = 25,
) -> None:
    """Default base = R3 champion S03; tradeoff params default to 0.0 (bit-identical to S03)."""
    lib = _get_lib()
    lib.c_set_hybrid_params(pad_hygiene_w, tile5_funnel_w, star3_pen_scale, rim_fuel_w)
    lib.c_set_search_params(endgame_4ply_empty, k3_full, k4_end)
    lib.c_set_tradeoff_params(
        oxygen_strength, connectivity_w, risk_lambda, risk_alpha, risk_max_empty
    )


class TradeoffPolicy(Policy):
    def __init__(self, search_mode: int = 2, discount: float = 0.90, name: str = "Tradeoff") -> None:
        self.eval_mode = 0
        self.search_mode = search_mode
        self.discount = discount
        self.name = name
        self._lib = _get_lib()

    def select_action(self, engine) -> Action:
        assert engine.current_piece is not None
        piece = engine.current_piece
        st = FastState.from_engine(engine)

        grid_arr = (ctypes.c_int8 * 25)(*st.grid)
        tags_arr = (ctypes.c_int32 * 25)(*st.tags)
        out_i1 = ctypes.c_int(-1)
        out_i2 = ctypes.c_int(-1)

        res = self._lib.c_select_action(
            grid_arr,
            tags_arr,
            ctypes.c_int32(st.tag_counter + 1),
            ctypes.c_int32(st.empty_count),
            ctypes.c_int(1 if piece.kind == "double" else 0),
            ctypes.c_int(piece.num1),
            ctypes.c_int(piece.num2 or 0),
            ctypes.c_int(engine.rerolls_left),
            ctypes.c_int(self.eval_mode),
            ctypes.c_int(self.search_mode),
            ctypes.c_double(self.discount),
            ctypes.byref(out_i1),
            ctypes.byref(out_i2),
        )
        if res == 2:
            return Action.reroll()
        i1 = out_i1.value
        p1 = (i1 % 5, i1 // 5)
        if res == 0:
            return Action(kind="place_single", first=p1)
        i2 = out_i2.value
        p2 = (i2 % 5, i2 // 5)
        return Action(kind="place_pair", first=p1, second=p2)
