"""侦察子进程：跑一个方向的一片牌。用法：
python3 -m muse_ember_test.explore.worker --direction A03_覆盖重 --seeds 13001-13010 --out xxx.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from engine import UniteEngine
from muse_ember_test.explore.directions import DIRECTIONS
from muse_ember_test.variants import VariantPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = DIRECTIONS[args.direction]
    policy = VariantPolicy(cfg["params"])
    a, b = args.seeds.split("-")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for seed in range(int(a), int(b) + 1):
            t0 = time.time()
            eng = UniteEngine(seed=seed, record_history=False)
            guard = 0
            while not eng.game_over and eng.turn < 3000:
                act = policy.select_action(eng)
                res = eng.step(act)
                if not res.ok:
                    raise RuntimeError(f"illegal dir={args.direction} seed={seed}: {res.error_message}")
                if act.kind == "reroll":
                    guard += 1
                    if guard > 10:
                        raise RuntimeError(f"reroll guard dir={args.direction} seed={seed}")
            board = ["".join("." if v == 0 else ("*" if v == 7 else str(v)) for v in row) for row in eng.grid]
            stranded = sum(1 for row in eng.grid for v in row if v == 7)
            f.write(json.dumps({
                "direction": args.direction, "seed": seed, "score": eng.score, "turns": eng.turn,
                "blasts": eng.stats.star_merges, "stranded_stars": stranded,
                "rerolls_used": eng.stats.rerolls_used, "final_board": board,
                "seconds": round(time.time() - t0, 3),
            }, ensure_ascii=False) + "\n")
            f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
