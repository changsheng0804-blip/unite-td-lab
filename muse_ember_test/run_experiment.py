"""Muse Ember 实验运行器：批量跑方案 → 初筛 → 前几名在新牌上复测 → 写报告。

用法：
  python3 -m muse_ember_test.run_experiment --smoke          # 快速冒烟（2方案×5局）
  python3 -m muse_ember_test.run_experiment                  # 正式：48方案×60局初筛 + 前5名×100局复测
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from engine import UniteEngine
from muse_ember_test.variants import VariantPolicy, build_variants

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SCREEN_SEEDS = list(range(5001, 5061))      # 初筛用的一批新牌（60局）
FINAL_SEEDS = list(range(1001, 1101))       # 复测用另一批牌（100局，主线留出集）


def _run_one_game(args):
    name, params, seed = args
    policy = VariantPolicy(params)
    eng = UniteEngine(seed=seed, record_history=False)
    guard = 0
    while not eng.game_over and eng.turn < 3000:
        act = policy.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"illegal action {act}: {res.error_message}")
        if act.kind == "reroll":
            guard += 1
            if guard > 10:
                raise RuntimeError("reroll guard")
    stranded_stars = sum(1 for row in eng.grid for v in row if v == 7)
    board = ["".join("." if v == 0 else ("*" if v == 7 else str(v)) for v in row) for row in eng.grid]
    return {
        "variant": name, "seed": seed, "score": eng.score,
        "turns": eng.stats.turns, "blasts": eng.stats.star_merges,
        "rerolls_used": eng.stats.rerolls_used,
        "stranded_stars": stranded_stars,
        "final_board": board,
    }


def _summarize(rows):
    scores = [r["score"] for r in rows]
    sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
    return {
        "games": len(scores),
        "mean": round(statistics.mean(scores), 1),
        "ci95": round(1.96 * sd / len(scores) ** 0.5, 1),
        "median": statistics.median(scores),
        "max": max(scores), "min": min(scores),
        "avg_turns": round(statistics.mean(r["turns"] for r in rows), 1),
        "blast_pct": round(100.0 * sum(1 for r in rows if r["blasts"] >= 1) / len(rows), 1),
        "avg_blasts": round(statistics.mean(r["blasts"] for r in rows), 2),
        "avg_stranded_stars": round(statistics.mean(r["stranded_stars"] for r in rows), 2),
        "avg_rerolls_used": round(statistics.mean(r["rerolls_used"] for r in rows), 2),
    }


def _evaluate(named_params, seeds, workers=8):
    tasks = [(name, params, s) for name, _, params in named_params for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_one_game, tasks))
    elapsed = time.time() - t0
    by_name = {}
    for r in rows:
        by_name.setdefault(r["variant"], []).append(r)
    summary = {name: _summarize(rs) for name, rs in by_name.items()}
    return summary, {n: [r["score"] for r in rs] for n, rs in by_name.items()}, elapsed, rows


def _write_csv(path, summary, desc_map):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["排名", "方案", "说明", "局数", "平均分", "波动±", "中位分", "最高", "最低",
                    "平均回合", "星爆局占比%", "平均星爆次数", "死时平均滞留星数", "平均用换牌次数"])
        ordered = sorted(summary.items(), key=lambda kv: kv[1]["mean"], reverse=True)
        for i, (name, s) in enumerate(ordered, 1):
            w.writerow([i, name, desc_map.get(name, ""), s["games"], s["mean"], s["ci95"], s["median"],
                        s["max"], s["min"], s["avg_turns"], s["blast_pct"], s["avg_blasts"],
                        s["avg_stranded_stars"], s["avg_rerolls_used"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    variants = build_variants()
    desc_map = {n: d for n, d, _ in variants}
    RESULTS.mkdir(exist_ok=True)

    if args.smoke:
        sel = variants[:2]
        summary, _, elapsed, _ = _evaluate(sel, list(range(5001, 5006)), workers=1)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        print(f"smoke done in {elapsed:.1f}s")
        return

    print(f"共 {len(variants)} 个方案，初筛 {len(SCREEN_SEEDS)} 局/方案……", flush=True)
    screen, screen_scores, t_screen, _screen_rows = _evaluate(variants, SCREEN_SEEDS, args.workers)
    _write_csv(RESULTS / "screening.csv", screen, desc_map)

    ranked = sorted(screen.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    print(f"初筛完成，用时 {t_screen:.1f}s。前 {args.topk} 名：", flush=True)
    for name, s in ranked[:args.topk]:
        print(f"  {name}: 平均 {s['mean']} 分（±{s['ci95']}），中位 {s['median']}", flush=True)

    top = [(n, desc_map[n], next(p for nn, _, p in variants if nn == n)) for n, _ in ranked[:args.topk]]
    print(f"前 {args.topk} 名在新牌上复测 {len(FINAL_SEEDS)} 局/方案……", flush=True)
    final, final_scores, t_final, final_rows = _evaluate(top, FINAL_SEEDS, args.workers)
    _write_csv(RESULTS / "finalists.csv", final, desc_map)
    print(f"复测完成，用时 {t_final:.1f}s。", flush=True)

    # 把复测冠军输得最惨的 3 盘棋面存下来，给高推理模型看死因用
    champion = max(final.items(), key=lambda kv: kv[1]["mean"])[0]
    champ_rows = sorted((r for r in final_rows if r["variant"] == champion), key=lambda r: r["score"])[:3]
    lines_b = [f"# 冠军方案 {champion} 在复测牌上最惨的 3 盘（死因分析用）\n"]
    for r in champ_rows:
        lines_b.append(f"## 牌号 {r['seed']}：得分 {r['score']}，回合 {r['turns']}，星爆 {r['blasts']} 次，死时滞留星 {r['stranded_stars']} 颗")
        lines_b.append("```")
        lines_b.append("    A B C D E")
        for i, row in enumerate(r["final_board"], 1):
            lines_b.append(f"  {i} " + " ".join(row))
        lines_b.append("```\n")
    (RESULTS / "champion_worst_boards.md").write_text("\n".join(lines_b), encoding="utf-8")

    report = {
        "variants": [{"name": n, "desc": d, "params": p} for n, d, p in variants],
        "screen_seeds": [SCREEN_SEEDS[0], SCREEN_SEEDS[-1]],
        "final_seeds": [FINAL_SEEDS[0], FINAL_SEEDS[-1]],
        "screen": screen, "final": final,
        "screen_time_sec": round(t_screen, 1), "final_time_sec": round(t_final, 1),
    }
    (RESULTS / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    # 自动生成事实性分析草稿（结论部分由人/模型复核后补充）
    lines = []
    lines.append("# Muse Ember 实验分析（自动草稿）\n")
    lines.append(f"- 初筛：{len(variants)} 个方案 × {len(SCREEN_SEEDS)} 局新牌（{SCREEN_SEEDS[0]}–{SCREEN_SEEDS[-1]}），用时 {t_screen:.0f} 秒。")
    lines.append(f"- 复测：前 {args.topk} 名 × {len(FINAL_SEEDS)} 局另一批牌（{FINAL_SEEDS[0]}–{FINAL_SEEDS[-1]}），用时 {t_final:.0f} 秒。\n")
    lines.append("## 初筛前五名\n")
    lines.append("| 名次 | 方案 | 平均分 | 中位分 | 星爆局占比 | 平均回合 | 死时滞留星 |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, (name, s) in enumerate(ranked[:5], 1):
        lines.append(f"| {i} | {name} | {s['mean']} | {s['median']} | {s['blast_pct']}% | {s['avg_turns']} | {s['avg_stranded_stars']} |")
    lines.append("\n## 前五名在新牌上的复测（看有没有过拟合）\n")
    lines.append("| 方案 | 初筛平均 | 复测平均 | 复测中位 | 复测星爆局占比 | 变化 |")
    lines.append("|---|---|---|---|---|---|")
    for name, _ in ranked[:args.topk]:
        s0, s1 = screen[name]["mean"], final[name]["mean"]
        lines.append(f"| {name} | {s0} | {s1} | {final[name]['median']} | {final[name]['blast_pct']}% | {s1 - s0:+.0f} |")
    base = screen.get("S00_基线", {})
    if base:
        lines.append(f"\n基线方案（S00）初筛平均 {base['mean']} 分，中位 {base['median']}。")
    best_final = max(final.items(), key=lambda kv: kv[1]["mean"])
    lines.append(f"复测第一名：{best_final[0]}，平均 {best_final[1]['mean']} 分（±{best_final[1]['ci95']}），中位 {best_final[1]['median']}，最高 {best_final[1]['max']}。")
    lines.append("\n## 说明\n")
    lines.append("- 本文件只陈述数字事实；\"哪个方向值得深挖、哪些是碰运气\"的判断见同目录 ANALYSIS.md。")
    (RESULTS / "auto_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("结果已写入", RESULTS)


if __name__ == "__main__":
    main()
