"""Interactive terminal CLI for testing the LLM-facing A1-E5 UNITE! environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from engine import Action, StepResult, UniteEngine, render_observation


def parse_user_command(raw: str, engine: UniteEngine) -> tuple[Optional[Action], Optional[str]]:
    """Parse terminal input into an Action or a meta command ('help', 'quit')."""
    text = raw.strip()
    if not text:
        return None, "请输入格位坐标（如 C3 或 C3 D3）、reroll、help 或 quit。"

    low = text.lower()
    if low in ("q", "quit", "exit"):
        return None, "__QUIT__"
    if low in ("h", "help", "?"):
        return None, "__HELP__"
    if low in ("r", "reroll", "reroll()"):
        return Action.reroll(), None

    # Allow both "C3 D3", "C3,D3", "place(C3)", "place_pair(C3, D3)"
    cleaned = (
        text.replace("place_pair(", "")
        .replace("place(", "")
        .replace(")", "")
        .replace(",", " ")
    )
    tokens = [tok for tok in cleaned.split() if tok]

    try:
        if len(tokens) == 1:
            return Action.place(tokens[0]), None
        if len(tokens) == 2:
            return Action.place_pair(tokens[0], tokens[1]), None
    except ValueError as exc:
        return None, f"坐标解析失败: {exc}"

    return None, "无法识别指令，请输入 C3（单块）、C3 D3（双块）、reroll 或 quit。"


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI for UNITE! (A1-E5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible games.")
    parser.add_argument("--puzzle", type=str, default="", help="Optional path to endgame_puzzles.json.")
    parser.add_argument("--puzzle-index", type=int, default=0, help="Puzzle index to load from --puzzle.")
    args = parser.parse_args()

    if args.puzzle:
        with Path(args.puzzle).open("r", encoding="utf-8") as f:
            pdata = json.load(f)
        puzzles = pdata["puzzles"] if "puzzles" in pdata else pdata
        entry = puzzles[args.puzzle_index]
        eng = UniteEngine.from_snapshot(entry["snapshot"])
        print(
            f"已加载残局 [{entry.get('id', args.puzzle_index)}] "
            f"(类别: {entry.get('category')}, 难度/看点: {entry.get('rationale')})"
        )
    else:
        eng = UniteEngine(seed=args.seed)
    last_res: Optional[StepResult] = None

    print("欢迎来到 UNITE! 具象化测试终端（输入 help 查看指令，quit 退出）")
    while True:
        print()
        print(render_observation(eng, last_res))
        if eng.game_over:
            break

        try:
            raw = input("\n请输入动作 > ")
        except EOFError:
            print("\n检测到输入结束，退出终端。")
            break

        action, msg = parse_user_command(raw, eng)
        if msg == "__QUIT__":
            print("已退出游戏。")
            break
        if msg == "__HELP__":
            print(
                "指令说明：\n"
                "  - 单块放置：输入格位，如 C3 或 place(C3)\n"
                "  - 双块放置：依次输入 num1 与 num2 的格位，如 C3 D3 或 place_pair(C3, D3)\n"
                "  - 重抽手牌：输入 reroll（每局限 3 次）\n"
                "  - 退出：输入 quit"
            )
            continue
        if action is None:
            print(f"[输入提示] {msg}")
            continue

        last_res = eng.step(action)


if __name__ == "__main__":
    main()
