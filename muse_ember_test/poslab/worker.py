"""推演子进程：从给定快照执行一个候选落子，然后用 TD 叶子（Mode0）反复打到死或上限。

用法：
  python3 -m muse_ember_test.poslab.worker --snapshot snap.json --action "C2" \
      --idx-start 0 --idx-end 9 --target-cells "E2,E3" --out out.jsonl
每局用独立配对种子（910000+idx），不同候选在相同回合拿到相同发牌流（计数器随机流保证）。
只记录有星爆的对局的后续落子序列（用于关键格统计），其余只记汇总字段。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

from engine import UniteEngine
from engine.env import parse_action
from engine.fast_sim import FastState
from engine.models import Action

ROOT = Path(__file__).resolve().parent.parent.parent
_lib = None


def _load_td():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL(str(ROOT / "learned_leaf_exp/overnight_td/libtd_ntuple.dylib"))
        lib.td_init_tables.argtypes = []
        lib.td_init_tables.restype = None
        lib.td_load_weights.argtypes = [ctypes.c_char_p]
        lib.td_load_weights.restype = ctypes.c_int
        lib.td_select_action.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.td_select_action.restype = ctypes.c_int
        lib.td_init_tables()
        rc = lib.td_load_weights(str(ROOT / "learned_leaf_exp/overnight_td/models/M3_C7_lam07_g99_notc_2plySP.bin").encode())
        if rc != 0:
            raise RuntimeError(f"TD 权重加载失败 rc={rc}")
        _lib = lib
    return _lib


def _td_action(eng):
    lib = _load_td()
    piece = eng.current_piece
    st = FastState.from_engine(eng)
    grid_arr = (ctypes.c_int8 * 25)(*st.grid)
    tags_arr = (ctypes.c_int32 * 25)(*st.tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    res = lib.td_select_action(
        grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
        ctypes.c_int(1 if piece.kind == "double" else 0), ctypes.c_int(piece.num1),
        ctypes.c_int(piece.num2 or 0), ctypes.c_int(eng.rerolls_left),
        ctypes.c_int(0), ctypes.c_double(0.99),
        ctypes.c_double(60.0), ctypes.c_double(90.0), ctypes.c_double(130.0),
        ctypes.byref(oi1), ctypes.byref(oi2))
    if res == 2:
        return Action.reroll()
    p1 = (oi1.value % 5, oi1.value // 5)
    if res == 0:
        return Action(kind="place_single", first=p1)
    return Action(kind="place_pair", first=p1, second=(oi2.value % 5, oi2.value // 5))


def _labels(act):
    out = []
    for p in (act.first, act.second):
        if p:
            out.append("ABCDE"[p[0]] + str(p[1] + 1))
    return out


def _cell_xy(lab):
    return "ABCDE".index(lab[0]), int(lab[1]) - 1


def _has_adj6_pair(grid, trigger_xys):
    """检查任一触发格是否已有至少2颗相邻6（或触发格本身为6且旁有6），即离成星只差临门一脚。"""
    for tx, ty in trigger_xys:
        if grid[ty][tx] == 6:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = tx + dx, ty + dy
                if 0 <= nx < 5 and 0 <= ny < 5 and grid[ny][nx] == 6:
                    return True
        elif grid[ty][tx] == 0:
            adj6 = 0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = tx + dx, ty + dy
                if 0 <= nx < 5 and 0 <= ny < 5 and grid[ny][nx] == 6:
                    adj6 += 1
            if adj6 >= 2:
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--action", required=True)
    ap.add_argument("--idx-start", type=int, required=True)
    ap.add_argument("--idx-end", type=int, required=True)
    ap.add_argument("--target-cells", default="")
    ap.add_argument("--trigger-cells", default="")
    ap.add_argument("--subgoal-cell", default="")
    ap.add_argument("--subgoal-min", type=int, default=6)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    snap0 = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    target = {c for c in args.target_cells.split(",") if c}
    trigger_xys = [_cell_xy(c) for c in args.trigger_cells.split(",") if c]
    subgoal_xy = _cell_xy(args.subgoal_cell) if args.subgoal_cell else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cand_act = parse_action(args.action)
    with out.open("w", encoding="utf-8") as f:
        for idx in range(args.idx_start, args.idx_end + 1):
            t0 = time.time()
            snap = dict(snap0)
            snap["seed"] = 910000 + idx
            eng = UniteEngine.from_snapshot(snap)
            res = eng.step(cand_act)
            if not res.ok:
                raise RuntimeError(f"candidate illegal idx={idx}: {res.error_message}")
            base_score = eng.score
            blasts = []
            placed = []
            placed_at_first_blast = None
            target_blast_turn = None
            subgoal_turn = None
            adj6_ready = bool(trigger_xys and _has_adj6_pair(eng.grid, trigger_xys))
            merges_total = sum(1 for ev in res.events if ev["type"] == "merge")
            merges_before_blast = None
            if subgoal_xy and eng.grid[subgoal_xy[1]][subgoal_xy[0]] >= args.subgoal_min:
                subgoal_turn = 0
            for ev in res.events:
                if ev["type"] == "explosion":
                    blasts.append({"turn_offset": 0, "center": ev["center"], "star_cells": ev["star_cells"]})
                    if target and (set(ev["star_cells"]) & target) and target_blast_turn is None:
                        target_blast_turn = 0
                        merges_before_blast = merges_total
            turns_used = 0
            while not eng.game_over and turns_used < 250:
                act = _td_action(eng)
                res = eng.step(act)
                if not res.ok:
                    raise RuntimeError(f"td illegal idx={idx}: {res.error_message} act={act}")
                turns_used += 1
                if act.kind != "reroll":
                    placed.extend(_labels(act))
                for ev in res.events:
                    if ev["type"] == "merge":
                        merges_total += 1
                    elif ev["type"] == "explosion":
                        blasts.append({"turn_offset": turns_used, "center": ev["center"],
                                       "star_cells": ev["star_cells"]})
                        if placed_at_first_blast is None:
                            placed_at_first_blast = list(placed[-6:])  # 只看爆前最后6手，关键格才有区分度
                        if target and (set(ev["star_cells"]) & target) and target_blast_turn is None:
                            target_blast_turn = turns_used
                            merges_before_blast = merges_total
                        if subgoal_xy and subgoal_turn is None:
                            sx, sy = subgoal_xy
                            if any(b == _labels(Action("place_single", first=(sx, sy)))[0] for b in ev["star_cells"]):
                                subgoal_turn = turns_used
                if subgoal_xy and subgoal_turn is None:
                    sx, sy = subgoal_xy
                    if eng.grid[sy][sx] >= args.subgoal_min:
                        subgoal_turn = turns_used
                if trigger_xys and not adj6_ready and _has_adj6_pair(eng.grid, trigger_xys):
                    adj6_ready = True
            target_blast = target_blast_turn is not None
            row = {"action": args.action, "idx": idx, "gain": eng.score - base_score,
                   "score": eng.score, "died": bool(eng.game_over), "turns": turns_used,
                   "blasts": blasts, "target_blast": target_blast,
                   "target_blast_turn": target_blast_turn,
                   "subgoal_hit": subgoal_turn is not None, "subgoal_turn": subgoal_turn,
                   "adj6_ready": adj6_ready or target_blast,
                   "merges_before_blast": merges_before_blast if merges_before_blast is not None else merges_total,
                   "placed": placed_at_first_blast if blasts else [],
                   "seconds": round(time.time() - t0, 2)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
