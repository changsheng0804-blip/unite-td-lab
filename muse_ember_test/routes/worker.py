"""子进程入口：跑一条路线的一片牌。用法：
python3 -m muse_ember_test.routes.worker --route R1a_连通弱 --seeds 11001-11010 --out xxx.jsonl
自学路线需要 --weights 指向训练好的权重文件。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from engine import UniteEngine
from muse_ember_test.routes.policy import ROUTES, LearnedPolicy, RoutePolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    cfg = ROUTES[args.route]
    if cfg["kind"] == "learned":
        weights = args.weights
        if cfg.get("weights"):
            weights = str(Path(__file__).resolve().parent / "results" / cfg["weights"])
        policy = LearnedPolicy(weights)
    else:
        policy = RoutePolicy(leaf=cfg["leaf"], risk_lambda=cfg["risk_lambda"],
                             beam=cfg["beam"], reroll=cfg["reroll"],
                             risk_mode=cfg.get("risk_mode", "tail"),
                             death_lambda=cfg.get("death_lambda", 0.0))
    a, b = args.seeds.split("-")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for seed in range(int(a), int(b) + 1):
            t0 = time.time()
            eng = UniteEngine(seed=seed, record_history=False)
            guard = 0
            while not eng.game_over and eng.turn < 5000:
                act = policy.select_action(eng)
                res = eng.step(act)
                if not res.ok:
                    raise RuntimeError(f"illegal action route={args.route} seed={seed}: {res.error_message}")
                if act.kind == "reroll":
                    guard += 1
                    if guard > 10:
                        raise RuntimeError(f"reroll guard route={args.route} seed={seed}")
            board = ["".join("." if v == 0 else ("*" if v == 7 else str(v)) for v in row) for row in eng.grid]
            stranded = sum(1 for row in eng.grid for v in row if v == 7)
            f.write(json.dumps({
                "route": args.route, "seed": seed, "score": eng.score, "turns": eng.turn,
                "blasts": eng.stats.star_merges, "stranded_stars": stranded,
                "rerolls_used": eng.stats.rerolls_used, "final_board": board,
                "seconds": round(time.time() - t0, 2),
            }, ensure_ascii=False) + "\n")
            f.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
