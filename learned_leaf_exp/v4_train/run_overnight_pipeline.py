"""Unattended Overnight Master Pipeline: Phase 3A Gate -> Phase 3B (6-Model Full Budget) -> Multi-Purpose tune Sampling -> Morning Digest.

Safely chains:
  1. Wait for Phase 3A feature ablation (`phase3a_abl_summary.json`) to finish and read gate decision
     (defaults to feat_v5=1 if new12 is not degraded relative to old9, i.e., delta >= -50 on tune).
  2. Run `run_phase3b_train.py --feat-v5 <gate>` (6 parallel models S1a->S1b->S2 + val Mode 3 screening + Mode 4 w/ trace).
  3. Run `run_overnight_sampling.py` (builds E-019 stop-drop library, E-018 distill pool, and two-stage tactical_bench_v2 on tune).
  4. Write a concise morning digest to `learned_leaf_exp/v4_plan/MORNING_SUMMARY_2026-12-12.md`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
V4_TRAIN_DIR = Path(__file__).resolve().parent
V4_PLAN_DIR = ROOT / "learned_leaf_exp" / "v4_plan"

P3A_SUMMARY = V4_TRAIN_DIR / "phase3a_abl_summary.json"
P3B_SUMMARY = V4_TRAIN_DIR / "phase3b_summary.json"
SAMP_SUMMARY = V4_TRAIN_DIR / "overnight_sampling_summary.json"
DIGEST_MD = V4_PLAN_DIR / "MORNING_SUMMARY_2026-12-12.md"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wait_for_phase3a(timeout_sec: int = 3600) -> int:
    t0 = time.perf_counter()
    if not P3A_SUMMARY.exists():
        log("Waiting for Phase 3A feature gate ablation (`phase3a_abl_summary.json`)...")
    while not P3A_SUMMARY.exists():
        if time.perf_counter() - t0 > timeout_sec:
            log("WARNING: Phase 3A wait timed out; defaulting to feat_v5=1 based on 300k +164 lead.")
            return 1
        time.sleep(20.0)

    p3a = json.loads(P3A_SUMMARY.read_text(encoding="utf-8"))
    ab = p3a.get("new12_vs_old9", {})
    diff = float(ab.get("mean_diff", 0.0))
    feat_v5 = 1 if diff >= -50.0 else 0
    log(f"Phase 3A COMPLETE: new12 vs old9 tune Mode 2 mean_diff={diff:+.1f} -> GATE DECISION: feat_v5={feat_v5}")
    return feat_v5


def write_morning_digest(feat_v5: int, total_min: float) -> None:
    lines: list[str] = [
        "# V4.1 夜跑自动汇总（Morning Summary）",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（总耗时 {total_min:.1f} 分钟）",
        f"- Phase 3A 新特征门禁决定：`feat_v5 = {feat_v5}`",
        "",
    ]

    if P3A_SUMMARY.exists():
        p3a = json.loads(P3A_SUMMARY.read_text(encoding="utf-8"))
        ab = p3a.get("new12_vs_old9", {})
        lines.extend([
            "## 1. Phase 3A 新特征消融（`tune` 200 局 Mode 2）",
            f"- `new12` vs `old9`：均差 `{ab.get('mean_diff', 0):+.1f}`，95% CI `[{ab.get('ci95_low', 0):+.1f}, {ab.get('ci95_high', 0):+.1f}]`，胜负 `{ab.get('wins', 0)}W/{ab.get('losses', 0)}L`",
            "",
        ])

    if P3B_SUMMARY.exists():
        p3b = json.loads(P3B_SUMMARY.read_text(encoding="utf-8"))
        lines.append("## 2. Phase 3B（6 模型满血训练）`val` 200 局战报")
        lines.append("| 候选集成 | Mode | 均分 (±CI95) | P10 / P50 | `<600` | 炸星 (清格) | 烂尾≥3★ | 对 V3.1 均差 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, rec in p3b.get("mode3_candidates", {}).items():
            s = rec["summary"]
            c = rec["vs_v31_m3"]
            lines.append(
                f"| `{lbl}` | M3 | {s['mean']} (±{s['ci95']}) | {s['p10']} / {s['p50']} | {s['lt600_rate']}% | "
                f"{s['blasts']} ({s['avg_blast_cleared']}) | {s['stranded_ge3']} | {c['mean_diff']:+.1f} |"
            )
        m4 = p3b.get("mode4_confirmation")
        if m4:
            s = m4["summary"]
            c = m4["vs_v31_m4"]
            lines.append(
                f"| **`{m4['label']}`** | **M4** | **{s['mean']} (±{s['ci95']})** | {s['p10']} / {s['p50']} | {s['lt600_rate']}% | "
                f"{s['blasts']} ({s['avg_blast_cleared']}) | {s['stranded_ge3']} | **{c['mean_diff']:+.1f}** ({c['wins']}W/{c['losses']}L) |"
            )
        lines.append("")

    if SAMP_SUMMARY.exists():
        sp = json.loads(SAMP_SUMMARY.read_text(encoding="utf-8"))
        e19 = sp.get("e019_stopdrop", {})
        e18 = sp.get("e018_distill_pool", {})
        tb2 = sp.get("tactical_bench_v2", {})
        lines.extend([
            "## 3. 一鱼四吃 `tune` 采样库产出（零接触 `val` / 封存集）",
            f"- **E-019 止跌点病例对照库**：`{e19.get('balanced_states', 0)}` 条（`{e19.get('balanced_pairs', 0)}` 组 1:1 危局/恢复配对，原始下潜 {e19.get('raw_excursions', 0)} 次）",
            f"- **E-018 Phase 4 蒸馏样本池**：`{e18.get('total_states', 0)}` 条（深搜 vs 叶子分歧 `{e18.get('disagree_states', 0)}` 条，双块顺序翻转 `{e18.get('pair_flip_states', 0)}` 条）",
            f"- **两阶段战术题库 v2**：`{tb2.get('n_puzzles', 0)}` 道高置信题，区分度检验：`{tb2.get('discrimination', [])}`",
            "",
        ])

    DIGEST_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"Wrote morning digest -> {DIGEST_MD}")


def main() -> None:
    t0 = time.perf_counter()
    log("=== OVERNIGHT MASTER PIPELINE STARTED ===")

    feat_v5 = wait_for_phase3a()

    log(f"=== LAUNCHING PHASE 3B (feat_v5={feat_v5}) ===")
    rc = subprocess.run(
        [sys.executable, "-u", str(V4_TRAIN_DIR / "run_phase3b_train.py"), "--feat-v5", str(feat_v5)],
        check=False,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Phase 3B failed (rc={rc})")

    log("=== LAUNCHING OVERNIGHT MULTI-PURPOSE SAMPLING (tune) ===")
    rc = subprocess.run(
        [sys.executable, "-u", str(V4_TRAIN_DIR / "run_overnight_sampling.py"), "--workers", "8"],
        check=False,
    ).returncode
    if rc != 0:
        raise RuntimeError(f"Overnight sampling failed (rc={rc})")

    total_min = (time.perf_counter() - t0) / 60.0
    write_morning_digest(feat_v5, total_min)
    log(f"=== OVERNIGHT MASTER PIPELINE COMPLETE in {total_min:.1f} min ===")


if __name__ == "__main__":
    main()
