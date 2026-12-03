"""Process-isolated env for Tier 3 agents: JSON lines over stdin/stdout.

Run:  python3 -m engine.env_server --seed 1001
Each request is one JSON line: {"cmd": "observe" | "legal" | "step" | "preview" | "state" | "stats", "action": "C3 D3"}
Each response is one JSON line: {"ok": true, "result": ...}
The agent process never sees the seed or the engine object.
"""

from __future__ import annotations

import argparse
import json
import sys

from .env import UniteEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--rerolls", type=int, default=3)
    ap.add_argument("--preview-budget", type=int, default=None)
    a = ap.parse_args()
    env = UniteEnv(seed=a.seed, initial_rerolls=a.rerolls, preview_budget_per_turn=a.preview_budget)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "observe":
                out = env.observe()
            elif cmd == "legal":
                out = env.legal_actions()
            elif cmd == "step":
                out = {"trace": env.step(req["action"]), "done": env.done, "score": env.score}
            elif cmd == "preview":
                out = env.preview(req["action"])
            elif cmd == "state":
                out = env.state()
            elif cmd == "stats":
                out = env.stats()
            else:
                raise ValueError(f"unknown cmd {cmd!r}")
            resp = {"ok": True, "result": out}
        except Exception as exc:  # noqa: BLE001 - report every failure to the client
            resp = {"ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
