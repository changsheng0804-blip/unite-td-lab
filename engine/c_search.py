"""C-Accelerated True Multi-Ply Expectimax Policy with Zobrist Transposition Table & 2-Ply DP Reroll."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

from .fast_sim import FastState
from .models import Action
from .policies import Policy

_LIB_PATH = Path(__file__).resolve().parent / "libfast_sim.dylib"
_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        if not _LIB_PATH.exists():
            raise RuntimeError(
                f"C library not found at {_LIB_PATH}. Compile with: "
                "clang -O3 -mcpu=native -shared -fPIC -o engine/libfast_sim.dylib engine/_fast_sim_c.c -lm"
            )
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.init_tables.argtypes = []
        lib.init_tables.restype = None

        lib.c_select_action.argtypes = [
            ctypes.POINTER(ctypes.c_int8),   # grid_in
            ctypes.POINTER(ctypes.c_int32),  # tags_in
            ctypes.c_int32,                  # next_tag
            ctypes.c_int32,                  # empty_count
            ctypes.c_int,                    # is_double
            ctypes.c_int,                    # num1
            ctypes.c_int,                    # num2
            ctypes.c_int,                    # rerolls_left
            ctypes.c_int,                    # eval_mode (0=continuity, 1=antistrand)
            ctypes.c_int,                    # search_mode (1=2ply+3ply_end, 2=3ply_full+4ply_end)
            ctypes.c_double,                 # discount
            ctypes.POINTER(ctypes.c_int),    # out_i1
            ctypes.POINTER(ctypes.c_int),    # out_i2
        ]
        lib.c_select_action.restype = ctypes.c_int

        lib.c_set_hybrid_params.argtypes = [
            ctypes.c_double,  # pad_hygiene_w
            ctypes.c_double,  # tile5_funnel_w
            ctypes.c_double,  # star3_pen_scale
            ctypes.c_double,  # rim_fuel_w
        ]
        lib.c_set_hybrid_params.restype = None

        lib.c_set_search_params.argtypes = [
            ctypes.c_int,     # endgame_4ply_empty
            ctypes.c_int,     # k3_full
            ctypes.c_int,     # k4_end
        ]
        lib.c_set_search_params.restype = None

        lib.c_set_v1_scales.argtypes = [
            ctypes.c_double,  # cov_scale
            ctypes.c_double,  # star_pad_scale
            ctypes.c_double,  # empty_scale
        ]
        lib.c_set_v1_scales.restype = None

        lib.c_set_reroll_params.argtypes = [
            ctypes.c_double,  # base3
            ctypes.c_double,  # base2
            ctypes.c_double,  # base1
            ctypes.c_double,  # space_slope
            ctypes.c_double,  # island_cost
            ctypes.c_int,     # max_empty
            ctypes.c_int,     # max_delta
        ]
        lib.c_set_reroll_params.restype = None

        lib.init_tables()
        _LIB = lib
    return _LIB


def configure_c_engine(
    *,
    pad_hygiene_w: float = 0.0,
    tile5_funnel_w: float = 0.0,
    star3_pen_scale: float = 1.0,
    rim_fuel_w: float = 1.0,
    endgame_4ply_empty: int = 5,
    k3_full: int = 6,
    k4_end: int = 4,
    cov_scale: float = 1.0,
    star_pad_scale: float = 1.0,
    empty_scale: float = 1.0,
    reroll_params: Optional[tuple[float, float, float, float, float, int, int]] = None,
) -> None:
    """Configure pluggable hybrid-feature, search-depth, and reroll parameters in libfast_sim.dylib."""
    lib = _get_lib()
    lib.c_set_hybrid_params(pad_hygiene_w, tile5_funnel_w, star3_pen_scale, rim_fuel_w)
    lib.c_set_search_params(endgame_4ply_empty, k3_full, k4_end)
    lib.c_set_v1_scales(cov_scale, star_pad_scale, empty_scale)
    if reroll_params is not None:
        lib.c_set_reroll_params(*reroll_params)


class CExpectimaxPolicy(Policy):
    """Apple-Silicon C-accelerated True 3-Ply Full-Board / 4-Ply Endgame Expectimax + 2-Ply DP Reroll."""

    def __init__(
        self,
        eval_mode: int = 0,       # 0 = continuity, 1 = antistrand
        search_mode: int = 2,     # 1 = fast 2-ply + 3-ply(<=7), 2 = TRUE 3-ply full + 4-ply(<=5)
        discount: float = 0.90,
        use_reroll: bool = True,
        name: Optional[str] = None,
    ) -> None:
        self.eval_mode = eval_mode
        self.search_mode = search_mode
        self.discount = discount
        self.use_reroll = use_reroll
        if name is not None:
            self.name = name
        else:
            ev_lbl = "continuity" if eval_mode == 0 else "antistrand"
            sm_lbl = "2ply+3end" if search_mode == 1 else "3plyFull+4end"
            self.name = f"C-Expectimax({sm_lbl},{ev_lbl})"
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
            ctypes.c_int(engine.rerolls_left if self.use_reroll else 0),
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
