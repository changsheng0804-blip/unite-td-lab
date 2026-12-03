"""LLM-friendly concrete board rendering and closed-loop causal trace formatting."""

from __future__ import annotations

from typing import Optional

from .coords import BOARD_SIZE, COLS
from .core import STAR_NUM, UniteEngine
from .models import StepResult


def _cell_token(val: int) -> str:
    """Format a board cell value for aligned 5x5 ASCII display."""
    if val == 0:
        return "."
    if val == STAR_NUM:
        # ASCII '*' instead of '★': the full-width glyph breaks column alignment
        # in many terminals and tokenizers.
        return "*"
    return str(val)


def render_board_ascii(engine: UniteEngine) -> str:
    """Render the 5x5 board with A-E columns and 1-5 rows."""
    lines = ["     " + "   ".join(COLS)]
    for y in range(BOARD_SIZE):
        row_tokens = [_cell_token(engine.grid[y][x]) for x in range(BOARD_SIZE)]
        formatted = "   ".join(f"{tok:>1}" for tok in row_tokens)
        lines.append(f"  {y + 1}  {formatted}")
    return "\n".join(lines)


def format_step_trace(result: StepResult) -> str:
    """Format a StepResult into a clear Chinese causal feedback trace."""
    if not result.ok:
        return f"[非法动作拦截] ({result.error_code}) {result.error_message}"

    lines: list[str] = []
    for ev in result.events:
        etype = ev.get("type")
        if etype == "reroll":
            old_p = ev["old_piece"]
            new_p = ev.get("new_piece")
            old_desc = f"[{old_p['num1']}]" if old_p["kind"] == "single" else f"[{old_p['num1']}, {old_p['num2']}]"
            if new_p:
                new_desc = (
                    f"[{new_p['num1']}]"
                    if new_p["kind"] == "single"
                    else f"[{new_p['num1']}, {new_p['num2']}]"
                )
            else:
                new_desc = "无"
            forced_note = "（孤岛强制单块）" if ev.get("forced_single") else ""
            lines.append(
                f"• 重抽：丢弃 {old_desc} → 新手牌 {new_desc}{forced_note}（剩余重抽: {ev['rerolls_left']} 次）"
            )
        elif etype == "placed":
            parts = [
                f"{'★' if c['num'] == STAR_NUM else c['num']} -> {c['cell']} (tag={c['tag']})"
                for c in ev["cells"]
            ]
            lines.append(f"• 落子：{', '.join(parts)}")
        elif etype == "merge":
            chain_prefix = f"连锁#{ev['chain_step']}" if ev["chain_step"] > 1 else "合并"
            src = "★" if ev["source_num"] == STAR_NUM else str(ev["source_num"])
            dst = "★" if ev["new_num"] == STAR_NUM else str(ev["new_num"])
            cells_str = "+".join(ev["cells"])
            lines.append(
                f"• {chain_prefix}：[{cells_str}] ({len(ev['cells'])}个{src}) → 升级为 {dst} 落于 {ev['target']} "
                f"(tag={ev['target_tag']})，+{ev['score_delta']} 分"
            )
        elif etype == "explosion":
            chain_prefix = f"连锁#{ev['chain_step']} " if ev["chain_step"] > 1 else ""
            stars_str = "+".join(ev["star_cells"])
            cleared_str = ", ".join(
                f"{c['cell']}({'★' if c['num'] == STAR_NUM else c['num']})"
                for c in ev["blast_cleared"]
            )
            lines.append(
                f"• {chain_prefix}星星爆炸：[{stars_str}] 于 {ev['center']} 引爆！+{ev['score_delta']} 分；"
                f"3x3 清除 {ev['blast_cleared_count']} 格 [{cleared_str}]"
            )
        elif etype == "next_piece":
            if ev.get("forced_single"):
                lines.append("• 提示：棋盘剩余空位互不相邻，已触发【孤岛保底】强制生成单块。")
        elif etype == "game_over":
            lines.append(f"• 终局：棋盘已满，游戏结束！最终得分 {ev['final_score']}（共 {ev['turns']} 回合）。")

    if result.score_delta > 0:
        lines.append(f"• 本回合总得分：+{result.score_delta}（累计：{result.total_score}）")
    return "\n".join(lines)


def render_observation(
    engine: UniteEngine,
    last_result: Optional[StepResult] = None,
) -> str:
    """Render full closed-loop observation (feedback + ASCII board + status panel)."""
    sections: list[str] = []

    if last_result is not None:
        sections.append("=== 上一步结算反馈 ===")
        sections.append(format_step_trace(last_result))

    sections.append("=== 当前棋盘 (A-E 列, 1-5 行；. = 空位，* = 星星★) ===")
    sections.append(render_board_ascii(engine))

    empty_cnt = engine.empty_count()
    adj_pairs = len(engine.adjacent_empty_pairs())
    status_lines = [
        "=== 状态面板 ===",
        (
            f"回合: {engine.turn} | 得分: {engine.score} | "
            f"空位: {empty_cnt}/25 | 相邻空位对: {adj_pairs} | "
            f"剩余重抽: {engine.rerolls_left}/{engine.initial_rerolls}"
        ),
    ]

    if adj_pairs == 0 and empty_cnt > 0:
        status_lines.append("盘面状态: 全孤岛模式（下次必出单块）")

    if engine.game_over or engine.current_piece is None:
        status_lines.append("当前手牌: 无（游戏已结束）")
    else:
        status_lines.append(f"当前手牌: {engine.current_piece.describe()}")
        if engine.current_piece.kind == "single":
            status_lines.append("可用动作格式: place(<格位>)，如 C3；或 reroll")
        else:
            status_lines.append(
                f"可用动作格式: place_pair(<{engine.current_piece.num1}格位>, <{engine.current_piece.num2}格位>)，"
                "如 C3 D3；或 reroll"
            )

    sections.append("\n".join(status_lines))
    return "\n\n".join(sections)
