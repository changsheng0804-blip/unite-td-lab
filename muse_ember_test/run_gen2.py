"""第二轮：12 个带'新星落点'特征的方案，同样先初筛、再到新牌复测前3名。"""

from __future__ import annotations

import json
import time

from muse_ember_test.run_experiment import FINAL_SEEDS, RESULTS, SCREEN_SEEDS, _evaluate, _write_csv
from muse_ember_test.variants import build_gen2


def main():
    variants = build_gen2()
    desc_map = {n: d for n, d, _ in variants}
    print(f"第二轮共 {len(variants)} 个方案，初筛 {len(SCREEN_SEEDS)} 局/方案……", flush=True)
    screen, _, t0, _ = _evaluate(variants, SCREEN_SEEDS, workers=8)
    RESULTS.mkdir(exist_ok=True)
    _write_csv(RESULTS / "gen2_screening.csv", screen, desc_map)

    ranked = sorted(screen.items(), key=lambda kv: kv[1]["mean"], reverse=True)
    print(f"第二轮初筛完成，用时 {t0:.1f}s。前3名：", flush=True)
    for name, s in ranked[:3]:
        print(f"  {name}: 平均 {s['mean']} 分，中位 {s['median']}，星爆局 {s['blast_pct']}%，死时滞留星 {s['avg_stranded_stars']}", flush=True)

    top = [(n, desc_map[n], next(p for nn, _, p in variants if nn == n)) for n, _ in ranked[:3]]
    final, _, t1, _ = _evaluate(top, FINAL_SEEDS, workers=8)
    _write_csv(RESULTS / "gen2_finalists.csv", final, desc_map)
    print(f"第二轮复测完成，用时 {t1:.1f}s。", flush=True)

    report = {
        "screen": screen, "final": final,
        "variants": [{"name": n, "desc": d, "params": p} for n, d, p in variants],
        "screen_time_sec": round(t0, 1), "final_time_sec": round(t1, 1),
    }
    (RESULTS / "gen2_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写入", RESULTS / "gen2_summary.json")


if __name__ == "__main__":
    main()
