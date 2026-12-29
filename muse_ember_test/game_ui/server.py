"""可视化测试界面后端（零依赖，仅标准库）。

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
    GreedyScorePolicy,
    RandomPolicy,
    UniteEngine,
    render_observation,
)
from engine.env import parse_action
from engine.fast_sim import (
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
)
from engine.search import _legal_raw_placements
from muse_ember_test.variants import _score as _variant_score
from engine.models import Action
from evolution.genome import GenomePolicy

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- 策略注册表
_td_lib = None
_v31_lib = None
_v41_lib = None

V31_MODELS = [
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T1_V3_A2_g99_l70_2ply120k_final.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T2_V3_B2_g995_l70_2ply120k_best.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T3_V3_C1_g99_l75_2ply120k_final.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T4_V3_C2_g99_l75_2ply120k_best.bin",
]

# V4.1 冠军集成（Hybrid31_ens4_gnorm，val Mode4 5055.1±521.5，见 e029_full_summary）
V41_MODELS = [
    "learned_leaf_exp/v4_train/champion_weights/V41_Score_g990_l70_s2_swa.bin",
    "learned_leaf_exp/v4_train/champion_weights/V41_Score_g995_l70_s2_swa.bin",
    "learned_leaf_exp/v4_train/champion_weights/V41_Score_g992_l75_s2_swa.bin",
    "learned_leaf_exp/v4_train/champion_weights/V41_Surv_g992_l60_s2_swa.bin",
]
V41_SCALES = [1.25, 0.625, 1.0, 8.33]


def _load_v41_lib():
    global _v41_lib
    if _v41_lib is None:
        lib = ctypes.CDLL(str(ROOT / "learned_leaf_exp/v4_train/libtd_v4_1.dylib"))
        lib.td_init_tables.argtypes = []
        lib.td_init_tables.restype = None
        lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.td_load_weights_slot.restype = ctypes.c_int
        lib.td_set_slot_scale.argtypes = [ctypes.c_int, ctypes.c_double]
        lib.td_set_slot_scale.restype = None
        lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
        lib.td_set_blend_mode.argtypes = [ctypes.c_int]
        lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.td_select_action_v31.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.td_select_action_v31.restype = ctypes.c_int
        lib.td_init_tables()
        for slot, rel in enumerate(V41_MODELS):
            rc = lib.td_load_weights_slot(str(ROOT / rel).encode("utf-8"), ctypes.c_int(slot))
            if rc != 0:
                raise RuntimeError(f"V4.1 权重加载失败 slot={slot} rc={rc}")
        # 加载重置 scale=1.0，必须在加载之后再设；顺序与 v4_eval 一致（scales->count 触发最终重建）
        for slot, sc in enumerate(V41_SCALES):
            lib.td_set_slot_scale(ctypes.c_int(slot), ctypes.c_double(sc))
        lib.td_set_ensemble_count(ctypes.c_int(len(V41_MODELS)))
        lib.td_set_blend_mode(ctypes.c_int(0))
        lib.td_set_prune_margins(ctypes.c_double(45.0), ctypes.c_double(35.0))
        _v41_lib = lib
    return _v41_lib


def _load_v31_lib():
    global _v31_lib
    if _v31_lib is None:
        lib = ctypes.CDLL(str(ROOT / "learned_leaf_exp/v3_1_opt/libtd_v31.dylib"))
        lib.td_init_tables.argtypes = []
        lib.td_init_tables.restype = None
        lib.td_load_weights_slot.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.td_load_weights_slot.restype = ctypes.c_int
        lib.td_set_ensemble_count.argtypes = [ctypes.c_int]
        lib.td_set_blend_mode.argtypes = [ctypes.c_int]
        lib.td_set_prune_margins.argtypes = [ctypes.c_double, ctypes.c_double]
        lib.td_select_action_v31.argtypes = [
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.td_select_action_v31.restype = ctypes.c_int
        lib.td_init_tables()
        for slot, rel in enumerate(V31_MODELS):
            rc = lib.td_load_weights_slot(str(ROOT / rel).encode("utf-8"), ctypes.c_int(slot))
            if rc != 0:
                raise RuntimeError(f"V3.1 权重加载失败 slot={slot} rc={rc}")
        lib.td_set_ensemble_count(ctypes.c_int(len(V31_MODELS)))
        lib.td_set_blend_mode(ctypes.c_int(0))
        lib.td_set_prune_margins(ctypes.c_double(45.0), ctypes.c_double(35.0))
        _v31_lib = lib
    return _v31_lib


class V31Policy:
    """V3.1 冠军（4模型集成 + C0重抽(50/80/120, empty<=9) + 剪枝45/35）。"""

    def __init__(self, search_mode: int = 2):
        self.search_mode = search_mode

    def reset(self):
        pass

    def select_action(self, engine):
        lib = _load_v31_lib()
        piece = engine.current_piece
        st = FastState.from_engine(engine)
        grid_arr = (ctypes.c_int8 * 25)(*st.grid)
        tags_arr = (ctypes.c_int32 * 25)(*st.tags)
        oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
        res = lib.td_select_action_v31(
            grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
            ctypes.c_int(1 if piece.kind == "double" else 0), ctypes.c_int(piece.num1),
            ctypes.c_int(piece.num2 or 0), ctypes.c_int(engine.rerolls_left),
            ctypes.c_int(self.search_mode), ctypes.c_double(0.992),
            ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0),
            ctypes.c_int(9), ctypes.byref(oi1), ctypes.byref(oi2))
        if res == 2:
            return Action.reroll()
        p1 = (oi1.value % 5, oi1.value // 5)
        if res == 0:
            return Action(kind="place_single", first=p1)
        return Action(kind="place_pair", first=p1, second=(oi2.value % 5, oi2.value // 5))


class V41Policy:
    """V4.1 冠军集成 Hybrid31_ens4_gnorm（4模型：3 Score + 1 Surv，gamma=0.992 部署，剪枝45/35）。"""

    def __init__(self, search_mode: int = 4):
        self.search_mode = search_mode

    def reset(self):
        pass

    def select_action(self, engine):
        lib = _load_v41_lib()
        piece = engine.current_piece
        st = FastState.from_engine(engine)
        grid_arr = (ctypes.c_int8 * 25)(*st.grid)
        tags_arr = (ctypes.c_int32 * 25)(*st.tags)
        oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
        res = lib.td_select_action_v31(
            grid_arr, tags_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
            ctypes.c_int(1 if piece.kind == "double" else 0), ctypes.c_int(piece.num1),
            ctypes.c_int(piece.num2 or 0), ctypes.c_int(engine.rerolls_left),
            ctypes.c_int(self.search_mode), ctypes.c_double(0.992),
            ctypes.c_double(50.0), ctypes.c_double(80.0), ctypes.c_double(120.0),
            ctypes.c_int(9), ctypes.byref(oi1), ctypes.byref(oi2))
        if res == 2:
            return Action.reroll()
        p1 = (oi1.value % 5, oi1.value // 5)
        if res == 0:
            return Action(kind="place_single", first=p1)
        return Action(kind="place_pair", first=p1, second=(oi2.value % 5, oi2.value // 5))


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


POLICIES = {
    "v41_m4": ("冠军 AI（练出来 · V4.1 深算版）", lambda seed: V41Policy(search_mode=4)),
    "v31_m2": ("快手 AI（练出来 · V3.1 流畅版）", lambda seed: V31Policy(search_mode=2)),
    "v31_m4": ("深算 AI（练出来 · V3.1 深算版）", lambda seed: V31Policy(search_mode=4)),
    "td": ("旧版 AI（练出来 · V2 单模型）", lambda seed: TDPolicy()),
    "continuity": ("照规则下（人写的规则）", lambda seed: GenomePolicy(ROOT / "evolution/genomes/star_swarm_continuity.py")),
    "greedy": ("只看眼前（贪心规则）", lambda seed: GreedyScorePolicy()),
    "random": ("乱下（纯随机）", lambda seed: RandomPolicy(seed=1)),
}
BATCH_OK = ["continuity", "greedy", "random"]

# ---------------------------------------------------------------- 会话状态
_lock = threading.Lock()
_session = {"engine": None, "snapshots": [], "points": [], "last_trace": "", "last_events": [], "analysis": None}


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
        "analysis": _session.get("analysis"),
        "points": _session["points"],
        "policies": {k: v[0] for k, v in POLICIES.items()},
        "batch_policies": BATCH_OK,
    }


def _outlook_for_state(st2, params):
    """落子后局面的下一步展望：枚举下一张牌全部可能，取最佳应答的即时结果分布。"""
    if st2.empty_count == 0:
        return None
    has_adj = any(st2.grid[a] == 0 and st2.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
    outcomes = OPEN_CHANCE_OUTCOMES if has_adj else ISLAND_CHANCE_OUTCOMES
    mp = bp = dp = wavg = 0.0
    for kind, n1, n2, prob in outcomes:
        best = None
        if kind == "single":
            cand_idx = [(i, n1, -1, 0) for i in range(25) if st2.grid[i] == 0]
        else:
            cand_idx = []
            for a, b in ALL_ADJ_EDGES:
                if st2.grid[a] == 0 and st2.grid[b] == 0:
                    cand_idx += [(a, n1, b, n2), (b, n1, a, n2)]
        for i1, v1, i2, v2 in cand_idx:
            ns, d, b, c = apply_placement(st2, i1, v1, i2, v2)
            v = _variant_score(ns, d, b, c, params)
            if best is None or v > best[0]:
                best = (v, d, b, ns.empty_count)
        if best:
            if best[1] > 0:
                mp += prob
            if best[2] >= 1:
                bp += prob
            if best[3] == 0:
                dp += prob
            wavg += prob * best[1]
    return {"merge_pct": round(mp * 100, 1), "blast_pct": round(bp * 100, 1),
            "death_pct": round(dp * 100, 1), "avg_best_delta": round(wavg, 1)}


def _compute_analysis(before_snap, act, res):
    """事后通用分析（与策略内部无关）：参考打分候选排名 + 落子后局面的下一步概率。"""
    if act.kind == "reroll":
        return {"reroll": True}
    from muse_ember_test.explore.directions import DIRECTIONS
    params = DIRECTIONS["BASE_S09"]["params"]
    eng0 = UniteEngine.from_snapshot(before_snap)
    piece = eng0.current_piece
    if piece is None:
        return None
    st = FastState.from_engine(eng0)
    scored = []
    for a, i1, n1, i2, n2 in _legal_raw_placements(st.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, b, c = apply_placement(st, i1, n1, i2, n2)
        scored.append((_variant_score(ns, d, b, c, params), a.format()))
    scored.sort(key=lambda t: t[0], reverse=True)
    chosen = act.format()
    rank = next((i + 1 for i, (_v, f) in enumerate(scored) if f == chosen), None)
    # 落子后局面的下一步展望：枚举下一张牌全部可能，取最佳应答的即时结果分布
    eng = _session["engine"]
    outlook = None
    if not eng.game_over:
        st2 = FastState.from_engine(eng)
        if st2.empty_count > 0:
            has_adj = any(st2.grid[a] == 0 and st2.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
            outcomes = OPEN_CHANCE_OUTCOMES if has_adj else ISLAND_CHANCE_OUTCOMES
            mp = bp = dp = wavg = 0.0
            for kind, n1, n2, prob in outcomes:
                best = None  # (score, delta, blasts, empty_after)
                if kind == "single":
                    cand_idx = [(i, n1, -1, 0) for i in range(25) if st2.grid[i] == 0]
                else:
                    cand_idx = []
                    for a, b in ALL_ADJ_EDGES:
                        if st2.grid[a] == 0 and st2.grid[b] == 0:
                            cand_idx += [(a, n1, b, n2), (b, n1, a, n2)]
                for i1, v1, i2, v2 in cand_idx:
                    ns, d, b, c = apply_placement(st2, i1, v1, i2, v2)
                    v = _variant_score(ns, d, b, c, params)
                    if best is None or v > best[0]:
                        best = (v, d, b, ns.empty_count)
                if best:
                    if best[1] > 0:
                        mp += prob
                    if best[2] >= 1:
                        bp += prob
                    if best[3] == 0:
                        dp += prob
                    wavg += prob * best[1]
            outlook = {"merge_pct": round(mp * 100, 1), "blast_pct": round(bp * 100, 1),
                       "death_pct": round(dp * 100, 1), "avg_best_delta": round(wavg, 1)}
    return {"candidates": [{"action": f, "score": round(v, 1)} for v, f in scored[:3]],
            "chosen": chosen, "chosen_rank": rank, "outlook": outlook}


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
            kinds = "".join(dict.fromkeys(
                {"merge": "M", "explosion": "B", "reroll": "R"}[ev["type"]]
                for ev in res.events if ev["type"] in ("merge", "explosion", "reroll")))
            pts.append([res.turn, res.total_score, kinds])
        try:
            _session["analysis"] = _compute_analysis(before, act, res)
        except Exception:
            _session["analysis"] = None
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
            if self.path == "/api/batch":
                body = self._body()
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
                return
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
            _session.update(engine=eng, snapshots=[], points=[[0, 0, ""]], last_trace="", last_events=[], analysis=None)
            _session["last_trace"] = "新局开始。"
            self._send(_public_state())
        elif self.path == "/api/preview":
            eng = _session["engine"]
            act = parse_action(str(body["action"]))
            if act.kind == "reroll":
                self._send({"ok": False, "error": "重抽不能预览"})
                return
            sim, res = eng.preview_action(act)
            outlook = None
            if res.ok:
                from muse_ember_test.explore.directions import DIRECTIONS as _DIRS
                outlook = _outlook_for_state(FastState.from_engine(sim), _DIRS["BASE_S09"]["params"])
            self._send({"ok": True, "action_ok": res.ok, "error_message": res.error_message,
                        "score_delta": res.score_delta, "events": res.events if res.ok else [],
                        "grid": sim.grid, "outlook": outlook})
        elif self.path == "/api/deep-compare":
            eng = _session["engine"]
            piece = eng.current_piece
            if piece is None:
                self._send({"ok": True, "candidates": []})
                return
            from muse_ember_test.routes.policy import RoutePolicy
            pol = RoutePolicy(leaf="learned2", risk_lambda=0.0, beam="pure", reroll="standard")
            st = FastState.from_engine(eng)
            dedup = {}
            for a, i1, n1, i2, n2 in _legal_raw_placements(st.grid, piece.kind, piece.num1, piece.num2 or 0):
                ns, d, b, c = apply_placement(st, i1, n1, i2, n2)
                v1 = pol.leaf(ns, d, b, c)
                key = (tuple(ns.grid), d)
                if key not in dedup or v1 > dedup[key]["v1"]:
                    dedup[key] = dict(v1=v1, action=a, ns=ns, delta=d, blasts=b, cleared=c)
            beam = pol._select_beam(list(dedup.values()))
            rows = []
            for cand in beam:
                dist = pol._candidate_qdist(cand)
                q = sum(p * qv for p, qv, _, _ in dist)
                death = sum(p for p, _, dead, _ in dist if dead)
                blast = sum(p for p, _, _, bl in dist if bl)
                rows.append({"action": cand["action"].format(), "q": round(q, 1),
                             "delta": cand["delta"],
                             "death_pct": round(death * 100, 1), "blast_pct": round(blast * 100, 1)})
            rows.sort(key=lambda r: r["q"], reverse=True)
            self._send({"ok": True, "candidates": rows, "leaf": "learned2 (TD叶子·2步搜索)"})
        elif self.path == "/api/candidates":
            eng = _session["engine"]
            piece = eng.current_piece
            if piece is None:
                self._send({"ok": True, "candidates": []})
                return
            from muse_ember_test.explore.directions import DIRECTIONS as _DIRS
            params = _DIRS["BASE_S09"]["params"]
            st = FastState.from_engine(eng)
            scored = []
            for a, i1, n1, i2, n2 in _legal_raw_placements(st.grid, piece.kind, piece.num1, piece.num2 or 0):
                ns, d, b, c = apply_placement(st, i1, n1, i2, n2)
                scored.append((_variant_score(ns, d, b, c, params), a.format(), d, b, ns))
            scored.sort(key=lambda t: t[0], reverse=True)
            best_delta = max((d for _, _, d, _, _ in scored), default=0)
            dedup, seen = [], set()
            for v, fmt, d, b, ns in scored:
                key = (tuple(ns.grid), d)
                if key in seen:
                    continue
                seen.add(key)
                dedup.append((v, fmt, d, b, ns))
                if len(dedup) >= 6:
                    break
            # ★推荐 = V3.1 这一步的实际选择（与自动演示同一策略）；算不出则标记为空
            pick_fmt, pick_reroll = None, False
            try:
                pa = V31Policy(search_mode=2).select_action(eng)
                if pa.kind == "reroll":
                    pick_reroll = True
                else:
                    pick_fmt = pa.format()
            except Exception:
                pick_fmt = None
            cands = []
            for v, fmt, d, b, ns in dedup:
                cands.append({"action": fmt, "score": round(v, 1), "delta": d, "blasts": b,
                              "empty_after": ns.empty_count,
                              "stars_after": sum(1 for x in ns.grid if x == 7),
                              "v31_pick": fmt == pick_fmt,
                              "outlook": _outlook_for_state(ns, params)})
            if pick_fmt and not any(c["v31_pick"] for c in cands):
                for v, fmt, d, b, ns in scored:
                    if fmt == pick_fmt:
                        cands.append({"action": fmt, "score": round(v, 1), "delta": d, "blasts": b,
                                      "empty_after": ns.empty_count,
                                      "stars_after": sum(1 for x in ns.grid if x == 7),
                                      "v31_pick": True,
                                      "outlook": _outlook_for_state(ns, params)})
                        break
            if pick_fmt:  # V3.1 选择置顶（UI 只显示前 4 个，保证推荐在内）
                cands.sort(key=lambda c: 0 if c["v31_pick"] else 1)
            self._send({"ok": True, "candidates": cands, "v31_reroll": pick_reroll, "best_delta": best_delta})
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
                while pts and pts[-1][0] > _session["engine"].turn and len(pts) > 1:
                    pts.pop()
                _session["last_trace"] = "已撤销上一步。"
            self._send(_public_state())
        else:
            self._send({"ok": False, "error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"可视化界面: http://{args.host}:{args.port}/  (Ctrl+C 退出)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
