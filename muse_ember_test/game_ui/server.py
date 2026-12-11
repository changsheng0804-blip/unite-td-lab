"""UNITE! 可视化测试界面后端（零依赖，仅标准库）。

用法：python3 -m muse_ember_test.game_ui.server --port 8765
然后浏览器打开 http://127.0.0.1:8765

接口：
  GET  /api/state            当前状态
  POST /api/new              {seed?, rerolls?} 开新局
  POST /api/action           {action: "C3" | "C3 D3" | "reroll"} 手动落子
  POST /api/step             {policy} 策略走一步
  POST /api/autoplay         {policy, steps} 策略连走 N 步
  POST /api/undo             撤销上一步（带种子开局时精确还原）
  POST /api/batch            {policy, games, seed_start} 批量跑分（快速策略）
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import (
    FastHeuristicPolicy,
    GreedyScorePolicy,
    HeuristicAfterstatePolicy,
    RandomPolicy,
    UniteEngine,
    render_observation,
)
from engine.env import parse_action
from engine.fast_sim import FastState
from engine.models import Action
from evolution.genome import GenomePolicy

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 策略注册表
_td_lib = None


def _load_td_lib():
    global _td_lib
    if _td_lib is None:
        lib = ctypes.CDLL(str(ROOT / "learned_leaf_exp/overnight_td/libtd_ntuple.dylib"))
        lib.td_init_tables.argtypes = []
        lib.td_init_tables.restype = None
        lib.td_load_weights.argtypes = [ctypes.c_char_p]
        lib.td_load_weights.restype = ctypes.c_int
        lib.td_select_action.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.td_select_action.restype = ctypes.c_int
        lib.td_init_tables()
        rc = lib.td_load_weights(str(ROOT / "learned_leaf_exp/overnight_td/models/M3_C7_lam07_g99_notc_2plySP.bin").encode())
        if rc != 0:
            raise RuntimeError(f"TD 权重加载失败 rc={rc}")
        _td_lib = lib
    return _td_lib


class TDPolicy:
    """V2 TD 学习叶子（Mode2 同深，gamma=0.99，重抽阈值 60/90/130）。"""
    name = "TD学习叶子(V2冠军)"

    def reset(self):
        pass

    def select_action(self, engine):
        lib = _load_td_lib()
        piece = engine.current_piece
        st = FastState.from_engine(engine)
        grid_arr = (ctypes.c_int8 * 25)(*st.grid)
        tags_arr = (ctypes.c_int32 * 25)(*st.tags)
        oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
        res = lib.td_select_action(
            grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
            ctypes.c_int(1 if piece.kind == "double" else 0), ctypes.c_int(piece.num1),
            ctypes.c_int(piece.num2 or 0), ctypes.c_int(engine.rerolls_left),
            ctypes.c_int(2), ctypes.c_double(0.99),
            ctypes.c_double(60.0), ctypes.c_double(90.0), ctypes.c_double(130.0),
            ctypes.byref(oi1), ctypes.byref(oi2))
        if res == 2:
            return Action.reroll()
        p1 = (oi1.value % 5, oi1.value // 5)
        if res == 0:
            return Action(kind="place_single", first=p1)
        return Action(kind="place_pair", first=p1, second=(oi2.value % 5, oi2.value // 5))


def _s09_policy():
    from muse_ember_test.explore.directions import DIRECTIONS
    from muse_ember_test.variants import VariantPolicy
    return VariantPolicy(DIRECTIONS["BASE_S09"]["params"])


POLICIES = {
    "random": ("随机", lambda seed: RandomPolicy(seed=1)),
    "greedy": ("只看眼前分", lambda seed: GreedyScorePolicy()),
    "heuristic": ("手工规则", lambda seed: HeuristicAfterstatePolicy(use_reroll=True)),
    "fastheuristic": ("快速打分(项目基线)", lambda seed: FastHeuristicPolicy(use_reroll=True)),
    "s09": ("S09自研打法(1步)", lambda seed: _s09_policy()),
    "gen0": ("Gen0进化打法", lambda seed: GenomePolicy(ROOT / "evolution/genomes/gen0_baseline.py")),
    "continuity": ("连爆派进化打法", lambda seed: GenomePolicy(ROOT / "evolution/genomes/star_swarm_continuity.py")),
    "td": ("TD学习叶子(V2冠军)", lambda seed: TDPolicy()),
}
BATCH_OK = ["random", "greedy", "heuristic", "fastheuristic", "s09", "gen0", "continuity"]

# ---------------------------------------------------------------- 会话状态
_lock = threading.Lock()
_session = {"engine": None, "snapshots": [], "points": [], "last_trace": "", "last_events": []}


def _snapshot():
    return _session["engine"].to_state_dict()


def _push_snapshot():
    _session["snapshots"].append(_snapshot())
    pts = _session["points"]
    turn, score = _session["engine"].turn, _session["engine"].score
    if not pts or pts[-1][0] != turn:
        pts.append([turn, score])


def _public_state():
    eng = _session["engine"]
    if eng is None:
        return {"ok": False, "error": "尚未开局"}
    d = eng.to_state_dict()
    return {
        "ok": True,
        "state": d,
        "legal": [a.format() for a in eng.legal_actions(include_reroll=True)],
        "observation": render_observation(eng, None),
        "trace": _session["last_trace"],
        "events": _session.get("last_events", []),
        "points": _session["points"],
        "policies": {k: v[0] for k, v in POLICIES.items()},
        "batch_policies": BATCH_OK,
    }


def _do_action(act) -> str:
    from engine.renderer import format_step_trace
    eng = _session["engine"]
    before = _snapshot()
    res = eng.step(act)
    _session["last_trace"] = format_step_trace(res)
    _session["last_events"] = res.events if res.ok else []
    if res.ok:
        _session["snapshots"].append(before)
        pts = _session["points"]
        if not pts or pts[-1][0] != res.turn:
            pts.append([res.turn, res.total_score])
    return _session["last_trace"]


def _play_one(policy_key, seed):
    eng = UniteEngine(seed=seed, record_history=False)
    pol = POLICIES[policy_key][1](seed)
    pol.reset()
    guard = 0
    while not eng.game_over and eng.turn < 5000:
        act = pol.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"illegal action {act}: {res.error_message}")
        if act.kind == "reroll":
            guard += 1
            if guard > 10:
                raise RuntimeError("reroll guard")
    return eng.score, eng.turn, eng.stats.star_merges


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/state":
            with _lock:
                self._send(_public_state())
        else:
            self._send({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            with _lock:
                self._route_post()
        except Exception as e:
            self._send({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)

    def _route_post(self):
        body = self._body()
        if self.path == "/api/new":
            seed = body.get("seed")
            eng = UniteEngine(seed=int(seed) if seed not in (None, "") else None,
                              initial_rerolls=int(body.get("rerolls", 3)))
            _session.update(engine=eng, snapshots=[], points=[[0, 0]], last_trace="", last_events=[])
            _session["last_trace"] = "新局开始。"
            self._send(_public_state())
        elif self.path == "/api/preview":
            eng = _session["engine"]
            act = parse_action(str(body["action"]))
            if act.kind == "reroll":
                self._send({"ok": False, "error": "重抽不能预览"})
                return
            sim, res = eng.preview_action(act)
            self._send({"ok": True, "action_ok": res.ok, "error_message": res.error_message,
                        "score_delta": res.score_delta, "events": res.events if res.ok else [],
                        "grid": sim.grid})
        elif self.path == "/api/action":
            _do_action(parse_action(str(body["action"])))
            self._send(_public_state())
        elif self.path == "/api/step":
            eng = _session["engine"]
            pol = POLICIES[body["policy"]][1](eng.seed or 1)
            _do_action(pol.select_action(eng))
            self._send(_public_state())
        elif self.path == "/api/autoplay":
            eng = _session["engine"]
            pol = POLICIES[body["policy"]][1](eng.seed or 1)
            steps = int(body.get("steps", 20))
            for _ in range(steps):
                if eng.game_over:
                    break
                _do_action(pol.select_action(eng))
            self._send(_public_state())
        elif self.path == "/api/undo":
            eng = _session["engine"]
            if _session["snapshots"]:
                snap = _session["snapshots"].pop()
                _session["engine"] = UniteEngine.from_snapshot(snap)
                pts = _session["points"]
                while pts and pts[-1][0] >= _session["engine"].turn and len(pts) > 1:
                    pts.pop()
                _session["last_trace"] = "已撤销上一步。"
            self._send(_public_state())
        elif self.path == "/api/batch":
            key = body["policy"]
            if key not in BATCH_OK:
                self._send({"ok": False, "error": f"策略 {key} 太慢，不适合批量（请用快速策略）"}, 400)
                return
            games = min(int(body.get("games", 20)), 200)
            start = int(body.get("seed_start", 30001))
            scores, turns, blasts = [], [], []
            for i in range(games):
                s, t, b = _play_one(key, start + i)
                scores.append(s); turns.append(t); blasts.append(b)
            self._send({"ok": True, "policy": key, "games": games, "seed_start": start,
                        "scores": scores, "mean": round(statistics.mean(scores), 1),
                        "median": statistics.median(scores), "max": max(scores),
                        "avg_turns": round(statistics.mean(turns), 1),
                        "avg_blasts": round(statistics.mean(blasts), 2)})
        else:
            self._send({"ok": False, "error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"UNITE! 可视化界面: http://{args.host}:{args.port}/  (Ctrl+C 退出)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
