"""Replay a real-device trace through the engine and report the first divergence.

Usage: python3 tools/replay_golden.py datasets/golden_traces/trace_01.jsonl
The device's pieces are injected (we do not reproduce arc4random); only the
deterministic rules (placement, tags, merges, chains, blasts, scoring) are checked.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine import Action, Piece, UniteEngine  # noqa: E402

TOK = {".": 0, "*": 7}


def parse_board(rows: list[str]) -> list[list[int]]:
    return [[TOK.get(ch, None) if ch in TOK else int(ch) for ch in row] for row in rows]


def main(path: str) -> int:
    eng = UniteEngine(seed=0, record_history=False)
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        nums = rec["piece"]
        eng.current_piece = (
            Piece("single", nums[0]) if len(nums) == 1 else Piece("double", nums[0], nums[1], 0)
        )
        if rec.get("reroll"):
            eng.rerolls_left -= 1
            continue
        cells = rec["place"]
        act = Action.place(cells[0]) if len(cells) == 1 else Action.place_pair(cells[0], cells[1])
        res = eng.step(act, generate_next=False)
        if not res.ok:
            print(f"第 {n} 行：引擎拒绝该落子：{res.error_message}")
            return 1
        if "board_after" in rec and eng.grid != parse_board(rec["board_after"]):
            print(f"第 {n} 行：盘面不一致\n真机: {rec['board_after']}\n引擎: {eng.grid}\n事件: {res.events}")
            return 1
        if "score_after" in rec and eng.score != rec["score_after"]:
            print(f"第 {n} 行：分数不一致 真机 {rec['score_after']} / 引擎 {eng.score}")
            return 1
    print(f"全部一致：{n} 行，最终分数 {eng.score}，终局={eng.game_over}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
