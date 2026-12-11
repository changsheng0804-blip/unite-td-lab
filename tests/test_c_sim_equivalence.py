"""Bit-exact equivalence tests between C accelerator (libfast_sim.dylib) and Python FastState."""

from __future__ import annotations

import ctypes
from pathlib import Path

from engine import UniteEngine
from engine.fast_sim import FastState, apply_placement
from engine.search import _legal_raw_placements

_LIB_PATH = Path(__file__).resolve().parent.parent / "engine" / "libfast_sim.dylib"


class _CState(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_int8 * 25),
        ("tags", ctypes.c_int32 * 25),
        ("next_tag", ctypes.c_int32),
        ("empty_count", ctypes.c_int32),
    ]


def _load_c_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_LIB_PATH))
    lib.init_tables.argtypes = []
    lib.init_tables.restype = None
    lib.c_apply_placement.argtypes = [
        ctypes.POINTER(_CState),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_CState),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.c_apply_placement.restype = None
    lib.init_tables()
    return lib


def _run_c_apply(
    lib: ctypes.CDLL,
    st: FastState,
    i1: int,
    n1: int,
    i2: int,
    n2: int,
) -> tuple[list[int], list[int], int, int, int, int, int]:
    cst = _CState()
    for i in range(25):
        cst.grid[i] = st.grid[i]
        cst.tags[i] = st.tags[i]
    cst.next_tag = st.tag_counter + 1
    cst.empty_count = st.empty_count

    out = _CState()
    d = ctypes.c_int(0)
    b = ctypes.c_int(0)
    c = ctypes.c_int(0)
    lib.c_apply_placement(
        ctypes.byref(cst), i1, n1, i2, n2,
        ctypes.byref(out), ctypes.byref(d), ctypes.byref(b), ctypes.byref(c),
    )
    return (
        [int(out.grid[i]) for i in range(25)],
        [int(out.tags[i]) for i in range(25)],
        int(out.next_tag) - 1,
        int(out.empty_count),
        int(d.value),
        int(b.value),
        int(c.value),
    )


def test_c_apply_concurrent_cascade_column_restart() -> None:
    """Verify C restarts column-major scan from (0,0) after each merge (matching fast_sim.py)."""
    lib = _load_c_lib()
    # Craft a board where placing a double simultaneously creates:
    # - A merge of 1s at x=1 that upgrades to 2 at (x=1, y=0) and IMMEDIATELY chains with 2s at (x=0, y=0) & (x=0, y=1)
    # - Another independent merge of 3s at x=3, y=0..2
    # Column-major restart MUST resolve the (x=0) 2-chain BEFORE the (x=3) 3-group, affecting tag ordering.
    grid = [0] * 25
    tags = [0] * 25
    # Two 2s at (0,0) and (0,1)
    grid[0 * 5 + 0] = 2; tags[0 * 5 + 0] = 1
    grid[1 * 5 + 0] = 2; tags[1 * 5 + 0] = 2
    # Two 1s at (1,1) and (1,2)
    grid[1 * 5 + 1] = 1; tags[1 * 5 + 1] = 3
    grid[2 * 5 + 1] = 1; tags[2 * 5 + 1] = 4
    # Two 3s at (3,0) and (3,1)
    grid[0 * 5 + 3] = 3; tags[0 * 5 + 3] = 5
    grid[1 * 5 + 3] = 3; tags[1 * 5 + 3] = 6
    # Place 1 at (1,0) -> triggers 1s merge into 2 at (1,0), which chains with (0,0)&(0,1)!
    # Also pre-place a third 3 at (3,2) in the same move? Use a double (1 at (2,0)? no, adjacent):
    # Better: place 3 at (3,2) is non-adjacent; instead put 3s at (2,0)&(2,1), place double (1 at (1,0), 3 at (2,0)?)
    # Put 3s at (2,1) and (2,2), and place double: 1 at (1,0) and 3 at (2,0)!
    grid[0 * 5 + 3] = 0; tags[0 * 5 + 3] = 0
    grid[1 * 5 + 3] = 0; tags[1 * 5 + 3] = 0
    grid[1 * 5 + 2] = 3; tags[1 * 5 + 2] = 5
    grid[2 * 5 + 2] = 3; tags[2 * 5 + 2] = 6

    st = FastState(grid=grid, tags=tags, tag_counter=6, score=0, rerolls_left=3, empty_count=grid.count(0))
    i1 = 0 * 5 + 1  # (1,0) gets 1
    i2 = 0 * 5 + 2  # (2,0) gets 3

    py_ns, py_d, py_b, py_c = apply_placement(st, i1, 1, i2, 3)
    c_grid, c_tags, c_tc, c_emp, c_d, c_b, c_c = _run_c_apply(lib, st, i1, 1, i2, 3)

    assert c_grid == py_ns.grid
    assert c_tags == py_ns.tags
    assert c_tc == py_ns.tag_counter
    assert c_emp == py_ns.empty_count
    assert (c_d, c_b, c_c) == (py_d, py_b, py_c)


def test_c_apply_5000_steps_bit_exact() -> None:
    """Verify 5,000 real placement transitions match Python FastState bit-for-bit."""
    lib = _load_c_lib()
    checked = 0
    for seed in range(1, 200):
        eng = UniteEngine(seed=seed, record_history=False)
        while not eng.game_over and checked < 5000:
            p = eng.current_piece
            assert p is not None
            st = FastState.from_engine(eng)
            raw = _legal_raw_placements(st.grid, p.kind, p.num1, p.num2 or 0)
            for _, i1, n1, i2, n2 in raw[:6]:
                py_ns, py_d, py_b, py_c = apply_placement(st, i1, n1, i2, n2)
                c_grid, c_tags, c_tc, c_emp, c_d, c_b, c_c = _run_c_apply(lib, st, i1, n1, i2, n2)
                assert c_grid == py_ns.grid
                assert c_tags == py_ns.tags
                assert c_tc == py_ns.tag_counter
                assert c_emp == py_ns.empty_count
                assert (c_d, c_b, c_c) == (py_d, py_b, py_c)
                checked += 1
                if checked >= 5000:
                    break
            eng.step(raw[0][0])
        if checked >= 5000:
            break
    assert checked >= 5000
