"""Failure diagnosis and same-seed fork-point attribution for evolutionary feedback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from engine import STAR_NUM, UniteEngine, render_board_ascii

from .genome import GenomePolicy


def diagnose_worst_seeds(
    genome_path: str | Path,
    train_per_seed: dict[str, dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Replay the worst-scoring training seeds and diagnose death patterns."""
    policy = GenomePolicy(genome_path)
    ordered = sorted(train_per_seed.items(), key=lambda kv: kv[1]["score"])[:top_k]

    reports: list[dict[str, Any]] = []
    for seed_str, _ in ordered:
        seed = int(seed_str)
        eng = UniteEngine(seed=seed, record_history=False)
        snapshots: list[dict[str, Any]] = []

        while not eng.game_over and eng.turn < 3000:
            act = policy.select_action(eng)
            if eng.empty_count() <= 8:
                snapshots.append(
                    {
                        "turn": eng.turn,
                        "empty": eng.empty_count(),
                        "rerolls_left": eng.rerolls_left,
                        "piece": eng.current_piece.describe() if eng.current_piece else "None",
                        "action": act.format(),
                        "board": render_board_ascii(eng),
                    }
                )
            eng.step(act)

        stars_on_board = sum(1 for row in eng.grid for v in row if v == STAR_NUM)
        sixes_on_board = sum(1 for row in eng.grid for v in row if v == 6)
        causes: list[str] = []
        if eng.stats.star_merges == 0 and stars_on_board >= 2:
            causes.append(f"死时盘面滞留 {stars_on_board} 颗未合并星星（未能牵引汇合）")
        elif eng.stats.star_merges == 0 and sixes_on_board >= 2:
            causes.append(f"死时盘面滞留 {sixes_on_board} 个 6（高数分散未成星）")
        early_used = getattr(
            eng.stats, "rerolls_used_open_board", getattr(eng.stats, "rerolls_used_early", 0)
        )
        if early_used >= 2:
            causes.append(f"空盘/前期过早消耗 {early_used} 次重抽")
        if eng.rerolls_left > 0:
            causes.append(f"死时仍剩余 {eng.rerolls_left} 次重抽未使用（仓鼠倾向）")
        if not causes:
            causes.append("中盘异色碎片化导致空间锁死")

        reports.append(
            {
                "seed": seed,
                "final_score": eng.score,
                "turns": eng.turn,
                "star_merges": eng.stats.star_merges,
                "stars_left_on_board": stars_on_board,
                "sixes_left_on_board": sixes_on_board,
                "rerolls_used_early": early_used,
                "rerolls_left": eng.rerolls_left,
                "causes": causes,
                "final_board": render_board_ascii(eng),
                "last_critical_step": snapshots[-1] if snapshots else None,
            }
        )
    return reports


def find_fork_point(
    winner_path: str | Path,
    loser_path: str | Path,
    winner_per_seed: dict[str, dict[str, Any]],
    loser_per_seed: dict[str, dict[str, Any]],
    seeds: Sequence[int] = tuple(range(1, 31)),
) -> dict[str, Any] | None:
    """Find the training seed with largest winner-vs-loser gap and locate exact first divergence."""
    best_seed: int | None = None
    best_gap = -1
    for s in seeds:
        sk = str(s)
        if sk in winner_per_seed and sk in loser_per_seed:
            gap = winner_per_seed[sk]["score"] - loser_per_seed[sk]["score"]
            if gap > best_gap:
                best_gap = gap
                best_seed = s

    if best_seed is None or best_gap <= 0:
        return None

    wp = GenomePolicy(winner_path)
    lp = GenomePolicy(loser_path)
    ew = UniteEngine(seed=best_seed, record_history=False)
    el = UniteEngine(seed=best_seed, record_history=False)

    while not ew.game_over and not el.game_over and ew.turn < 3000:
        aw = wp.select_action(ew)
        al = lp.select_action(el)
        if aw != al:
            board_before = render_board_ascii(ew)
            piece_desc = ew.current_piece.describe() if ew.current_piece else "None"
            rw = ew.step(aw)
            rl = el.step(al)
            return {
                "seed": best_seed,
                "winner_id": wp.name,
                "loser_id": lp.name,
                "winner_final_score": winner_per_seed[str(best_seed)]["score"],
                "loser_final_score": loser_per_seed[str(best_seed)]["score"],
                "score_gap": best_gap,
                "fork_turn": ew.turn - (0 if aw.kind == "reroll" else 1),
                "empty_before": ew.empty_count() if aw.kind == "reroll" else el.empty_count(),
                "piece": piece_desc,
                "board_before": board_before,
                "winner_action": aw.format(),
                "winner_step_delta": rw.score_delta,
                "winner_empty_after": ew.empty_count(),
                "loser_action": al.format(),
                "loser_step_delta": rl.score_delta,
                "loser_empty_after": el.empty_count(),
            }
        ew.step(aw)
        el.step(al)
    return None


def format_attribution_markdown(
    champion_eval: dict[str, Any],
    worst_reports: list[dict[str, Any]],
    fork: dict[str, Any] | None = None,
) -> str:
    """Render concise diagnostic & fork-point report for next-generation explorer agents."""
    tr = champion_eval["train"]
    lines = [
        f"# 归因诊断报告 — 当前冠军 `{champion_eval['id']}`",
        "",
        f"- 训练集 (Seeds 1..30): MeanScore=**{tr['mean_score']}**, Median={tr['median_score']}, "
        f"Max={tr['max_score']}, Turns={tr['mean_turns']}, Chain={tr['chain_rate']}%, "
        f"星爆局占比=**{tr['star_blast_game_pct']}%**, 平均星爆={tr['mean_stars']}, "
        f"早用重抽={tr['early_reroll_pct']}%, 死时剩重抽={tr['unused_rerolls_at_death']}",
        "",
        "## 一、最差训练局死因解剖",
    ]
    for rep in worst_reports:
        lines.append(
            f"- **Seed {rep['seed']}**: 得分 `{rep['final_score']}`（{rep['turns']} 回合，星爆 {rep['star_merges']} 次）"
            f"— 死因：{'；'.join(rep['causes'])}"
        )
        lines.append("```text")
        lines.append(rep["final_board"])
        lines.append("```")

    if fork is not None:
        lines.extend(
            [
                "",
                "## 二、同 Seed 命运分叉对比（Fork-Point Attribution）",
                f"- **Seed {fork['seed']}**: 胜者 `{fork['winner_id']}` ({fork['winner_final_score']}分) vs "
                f"败者 `{fork['loser_id']}` ({fork['loser_final_score']}分)，分差 **+{fork['score_gap']}**",
                f"- **首次分叉回合**: 第 `{fork['fork_turn']}` 回合 | 手牌 `{fork['piece']}`",
                f"- 胜者选择: `{fork['winner_action']}` (当步 +{fork['winner_step_delta']} 分，落子后空位 {fork['winner_empty_after']})",
                f"- 败者选择: `{fork['loser_action']}` (当步 +{fork['loser_step_delta']} 分，落子后空位 {fork['loser_empty_after']})",
                "```text",
                fork["board_before"],
                "```",
            ]
        )

    return "\n".join(lines)
