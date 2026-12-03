"""MCP server: real stdio handshake, tool flow, leak guards, tier rules."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine import UniteEngine, salted_seed  # noqa: E402


class McpClient:
    def __init__(self, *args: str, env: dict | None = None) -> None:
        import os
        e = dict(os.environ)
        e.pop("UNITE_SECRET_SALT", None)
        e.update(env or {})
        self.p = subprocess.Popen([sys.executable, "-m", "engine.mcp_server", *args], cwd=ROOT,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, env=e)
        self.n = 0

    def req(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def notify(self, method: str) -> None:
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.p.stdin.flush()

    def call(self, name: str, **arguments) -> tuple[str, bool]:
        r = self.req("tools/call", {"name": name, "arguments": arguments})["result"]
        return r["content"][0]["text"], r["isError"]

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait(timeout=10)
        self.p.stdout.close()
        self.p.stderr.close()


class TestMcpServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log = str(Path(self.tmp.name) / "log.jsonl")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_handshake_and_tool_list(self) -> None:
        c = McpClient("--seeds", "1001", "--log", self.log)
        init = c.req("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-03-26")
        self.assertIn("tools", init["result"]["capabilities"])
        c.notify("notifications/initialized")
        names = {t["name"] for t in c.req("tools/list")["result"]["tools"]}
        self.assertEqual(names, {"start_game", "observe", "legal_actions", "preview", "act", "memo_read", "memo_write", "status"})
        self.assertIn("error", c.req("no/such/method"))
        c.close()

    def test_full_game_and_referee_log(self) -> None:
        c = McpClient("--seeds", "1001-1002", "--log", self.log)
        c.req("initialize", {})
        txt, err = c.call("observe")
        self.assertTrue(err)  # must start first
        txt, err = c.call("start_game")
        self.assertFalse(err)
        self.assertIn("第 1/2 局", txt)
        txt, err = c.call("start_game")
        self.assertTrue(err)  # cannot skip an unfinished game
        # play game 1 to the end with the first legal placement each turn
        for _ in range(500):
            acts = c.call("legal_actions")[0].splitlines()[1:]
            placement = next(a for a in acts if "reroll" not in a)
            out, err = c.call("act", action=placement)
            self.assertFalse(err)
            if "游戏结束" in out:
                break
        else:
            self.fail("game did not end")
        c.close()

        recs = [json.loads(l) for l in Path(self.log).read_text(encoding="utf-8").splitlines()]
        ends = [r for r in recs if r["type"] == "game_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["seed_id"], 1001)
        # Replaying the logged actions on the engine reproduces the logged score.
        eng = UniteEngine(seed=1001)
        from engine import parse_action
        for r in recs:
            if r["type"] == "act":
                eng.step(parse_action(r["action"]))
        self.assertEqual(eng.score, ends[0]["score"])

    def test_preview_budget_tier2_and_no_seed_anywhere(self) -> None:
        c = McpClient("--tier", "2", "--seeds", "1001", "--log", self.log, env={"UNITE_SECRET_SALT": "s3cret"})
        c.req("initialize", {})
        c.call("start_game")
        act = c.call("legal_actions")[0].splitlines()[1]
        outs = [c.call("preview", action=act) for _ in range(4)]
        self.assertFalse(outs[2][1])
        self.assertIn("预算", outs[3][0])
        blob = json.dumps(c.req("tools/list")) + "".join(o[0] for o in outs) + c.call("observe")[0]
        self.assertNotIn("1001", blob.replace("第 1/1 局", ""))
        self.assertNotIn(str(salted_seed(1001, "s3cret")), blob)
        c.close()

    def test_salt_changes_the_deal(self) -> None:
        self.assertNotEqual(salted_seed(1001, "a"), salted_seed(1001, "b"))
        self.assertEqual(salted_seed(1001, None), 1001)
        e1, e2 = UniteEngine(seed=salted_seed(1001, "a")), UniteEngine(seed=salted_seed(1001, "a"))
        self.assertEqual(e1.current_piece, e2.current_piece)

    def test_tier_rules(self) -> None:
        r1 = subprocess.run([sys.executable, "-m", "engine.mcp_server", "--tier", "1"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r1.returncode, 2)
        import os
        env = {k: v for k, v in os.environ.items() if k != "UNITE_SECRET_SALT"}
        r3 = subprocess.run([sys.executable, "-m", "engine.mcp_server", "--tier", "3"], cwd=ROOT, capture_output=True, text=True, env=env, input="")
        self.assertEqual(r3.returncode, 2)
        self.assertIn("盐", r3.stderr)


if __name__ == "__main__":
    unittest.main()
