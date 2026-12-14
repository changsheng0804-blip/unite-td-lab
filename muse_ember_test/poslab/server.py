"""局面实验室后端（无状态快照接口 + 目标反推诊断 + 推演对比）。

用法：python3 -m muse_ember_test.poslab.server --port 8766
接口：
  POST /api/lab-step       {snapshot, action}   从快照走一步（返回新快照+事件）
  POST /api/lab-preview    {snapshot, action}   单步精确预演（不落子）
  POST /api/candidates     {snapshot}           全部合法落点按参考打分排名（带展望）
  POST /api/goal           {snapshot}           星团与每团的目标反推诊断
  POST /api/rollouts       {snapshot, actions, n_per, target_cluster}  配对推演对比
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine import UniteEngine
from engine.env import parse_action
from engine.fast_sim import (
    ALL_ADJ_EDGES,
    ISLAND_CHANCE_OUTCOMES,
    OPEN_CHANCE_OUTCOMES,
    FastState,
    apply_placement,
)
from engine.renderer import format_step_trace
from engine.search import _legal_raw_placements
from muse_ember_test.game_ui.server import _outlook_for_state
from muse_ember_test.poslab.planner import plan_routes
from muse_ember_test.variants import _score as _variant_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RESULTS = HERE / "results"
RAW = RESULTS / "raw_rollouts"


def _params():
    from muse_ember_test.explore.directions import DIRECTIONS
    return DIRECTIONS["BASE_S09"]["params"]


def _engine(snap):
    return UniteEngine.from_snapshot(snap)


def _neighbors(x, y):
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < 5 and 0 <= ny < 5:
            yield nx, ny


def _lab(x, y):
    return "ABCDE"[x] + str(y + 1)


def _components(grid, value):
    seen, comps = set(), []
    for y in range(5):
        for x in range(5):
            if grid[y][x] != value or (x, y) in seen:
                continue
            comp, stack = [], [(x, y)]
            seen.add((x, y))
            while stack:
                cx, cy = stack.pop()
                comp.append((cx, cy))
                for nx, ny in _neighbors(cx, cy):
                    if grid[ny][nx] == value and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
            comps.append(comp)
    return comps


def _goal_diagnosis(snap):
    eng = _engine(snap)
    st = FastState.from_engine(eng)
    grid = [st.grid[y * 5:(y + 1) * 5] for y in range(5)]  # FastState 是扁平数组，转二维供组件搜索用
    star_comps = _components(grid, 7)
    six_comps = _components(grid, 6)
    comp_id_of = {}
    for ci, comp in enumerate(six_comps):
        for cell in comp:
            comp_id_of[cell] = ci
    clusters = []
    for comp in star_comps:
        comp_set = set(comp)
        triggers = sorted({(nx, ny) for (x, y) in comp for nx, ny in _neighbors(x, y) if grid[ny][nx] == 0})
        trows = []
        for (tx, ty) in triggers:
            adj_comp_ids = []
            for nx, ny in _neighbors(tx, ty):
                if (nx, ny) in comp_id_of and comp_id_of[(nx, ny)] not in adj_comp_ids:
                    adj_comp_ids.append(comp_id_of[(nx, ny)])
            adj6_cells = [c for ci in adj_comp_ids for c in six_comps[ci]]
            group6 = 1 + sum(len(six_comps[ci]) for ci in adj_comp_ids)
            tidx = ty * 5 + tx
            _ns, _d, blasts_now, _c = apply_placement(st, tidx, 6)
            can_blast = blasts_now >= 1
            # 相关区：触发格/相邻6组件的空格邻居，再外扩一圈（造6的5对子可能在两格之外，如 B2→C2）
            zone = set()
            frontier = [(tx, ty)] + adj6_cells
            for _ring in range(2):
                nxt = []
                for (x, y) in frontier:
                    for nx, ny in _neighbors(x, y):
                        if grid[ny][nx] == 0 and (nx, ny) != (tx, ty) and (nx, ny) not in zone:
                            zone.add((nx, ny))
                            nxt.append((nx, ny))
                frontier = nxt
            # 相关性：造出的6必须与触发格同组（挨着触发格，或挨着已有的相邻6组件）
            def _relevant(cell):
                if cell == (tx, ty):
                    return False
                if any(abs(cell[0]-nx) + abs(cell[1]-ny) == 1 for nx, ny in [(tx, ty)] + adj6_cells):
                    return True
                return False
            one_step = []
            pair_setups = []
            for (ex, ey) in sorted(zone):
                eidx = ey * 5 + ex
                ns1, _d1, _b1, _c1 = apply_placement(st, eidx, 5)
                if ns1.grid[eidx] == 6:
                    if _relevant((ex, ey)):
                        one_step.append(_lab(ex, ey))
                else:
                    # 放5后与它连通的5组件大小（2 = 成对，可作下一步触发的前置）
                    comp5 = [c for c in _components([ns1.grid[y * 5:(y + 1) * 5] for y in range(5)], 5) if (ex, ey) in c]
                    if comp5 and len(comp5[0]) == 2:
                        pair_setups.append((ex, ey, ns1))
            two_step = []
            for (ex, ey, st1) in pair_setups:
                for (fx, fy) in sorted(zone):
                    if (fx, fy) == (ex, ey):
                        continue
                    ns2, _d2, _b2, _c2 = apply_placement(st1, fy * 5 + fx, 5)
                    if ns2.grid[fy * 5 + fx] == 6 and _relevant((fx, fy)):
                        two_step.append([_lab(ex, ey), _lab(fx, fy)])
                        if len(two_step) >= 3:
                            break
                if len(two_step) >= 3:
                    break
            if can_blast:
                status = "现在放6就能炸！"
            elif len(comp) == 1:
                if one_step and group6 + 1 >= 3:
                    status = f"成2星差1步（成爆需3星）：先在 {'/'.join(one_step)} 造6，再在 {_lab(tx, ty)} 放6"
                elif two_step and group6 + 1 >= 3:
                    status = f"成2星差2步（成爆需3星）：{' → '.join(two_step[0])} 造6，再在 {_lab(tx, ty)} 放6"
                else:
                    need6 = max(3 - group6, 0)
                    hint = f"（{'/'.join(one_step)} 可先造1颗6）" if one_step else ""
                    status = f"1星团（成爆需再造2星）：此处放6后还差 {need6} 颗6{hint}"
            elif one_step and group6 + 1 >= 3:
                status = f"差一步成爆：先在 {'/'.join(one_step)} 造6，再在 {_lab(tx, ty)} 放6"
            elif one_step:
                status = f"2星团·差 {3 - group6} 颗6（{'/'.join(one_step)} 可先造1颗6）"
            elif two_step and group6 + 1 >= 3:
                status = f"差两步成爆：{' → '.join(two_step[0])} 造出6，再在 {_lab(tx, ty)} 放6"
            elif two_step:
                status = f"2星团·差 {3 - group6} 颗6（{' → '.join(two_step[0])} 可造1颗6）"
            else:
                status = f"2星团·还差 {max(3 - group6, 0)} 颗6在旁"
            trows.append({"cell": _lab(tx, ty), "group6_if_place": group6,
                          "adj6_cells": [_lab(x, y) for x, y in adj6_cells],
                          "can_blast_now": can_blast, "one_step_6": one_step,
                          "two_step_paths": two_step, "status": status})
        clusters.append({"cells": [_lab(x, y) for x, y in comp], "size": len(comp),
                         "stars_needed": 1 if len(comp) >= 2 else 2, "triggers": trows})
    clusters.sort(key=lambda c: -c["size"])
    # 回合缓冲点：盘面上已成对（2颗相连）的 1..5 数字，放一颗即可合并腾格
    buffer_pairs = []
    for val in range(1, 6):
        for comp in _components(grid, val):
            if len(comp) == 2:
                empties = sorted({_lab(nx, ny) for (x, y) in comp for nx, ny in _neighbors(x, y) if grid[ny][nx] == 0})
                if empties:
                    buffer_pairs.append({"val": val, "cells": [_lab(x, y) for x, y in comp], "merge_spots": empties})
    return {"clusters": clusters, "buffer_pairs": buffer_pairs, "empty_count": st.empty_count}


def _trigger_cells_2star(grid):
    star_comps = _components(grid, 7)
    tset = set()
    for comp in star_comps:
        if len(comp) >= 2:
            for (x, y) in comp:
                for nx, ny in _neighbors(x, y):
                    if grid[ny][nx] == 0:
                        tset.add((nx, ny))
    return tset


def _buffer_k(grid):
    """返回盘面上可一步合并的听牌数字集合（如 [1, 3] -> k=2）。"""
    vals = []
    for val in range(1, 7):
        found = False
        for comp in _components(grid, val):
            if len(comp) >= 2:
                for (x, y) in comp:
                    if any(grid[ny][nx] == 0 for nx, ny in _neighbors(x, y)):
                        found = True
                        break
            if found:
                break
        if found:
            vals.append(val)
    return vals


def _exact_2ply_eval(ns, trig2, params):
    """精确 2 步 Expectimax：枚举下一手全部发牌概率，计算最佳应答的期望得分、合并/成爆/推进6概率。"""
    if ns.empty_count == 0:
        return {"ev": -9999.0, "merge_pct": 0.0, "blast_pct": 0.0, "advance6_pct": 0.0, "death_pct": 100.0}
    has_adj = any(ns.grid[a] == 0 and ns.grid[b] == 0 for a, b in ALL_ADJ_EDGES)
    outcomes = OPEN_CHANCE_OUTCOMES if has_adj else ISLAND_CHANCE_OUTCOMES
    trig_idxs = {ty * 5 + tx for (tx, ty) in trig2}
    # 关键区：2星触发格及其直接邻居（造6或保留6的位置）
    key_zone = set(trig_idxs)
    for (tx, ty) in trig2:
        for nx, ny in _neighbors(tx, ty):
            key_zone.add(ny * 5 + nx)
    base_key6 = sum(1 for i in key_zone if ns.grid[i] == 6)

    ev = mp = bp = ap = dp = 0.0
    single_hits = []
    double_hit_vals = {v: 0.0 for v in range(1, 7)}
    single_mp = double_mp = 0.0
    for kind, n1, n2, prob in outcomes:
        best = None
        can_merge = False
        if kind == "single":
            cand_idx = [(i, n1, -1, 0) for i in range(25) if ns.grid[i] == 0]
        else:
            cand_idx = []
            for a, b in ALL_ADJ_EDGES:
                if ns.grid[a] == 0 and ns.grid[b] == 0:
                    cand_idx += [(a, n1, b, n2), (b, n1, a, n2)]
        for i1, v1, i2, v2 in cand_idx:
            nns, d, b, c = apply_placement(ns, i1, v1, i2, v2)
            if d > 0:
                can_merge = True
            sc = _variant_score(nns, d, b, c, params)
            # 目标加权：若下回合能直接爆或造出靠近触发格的6，给予显式加分
            new_key6 = sum(1 for i in key_zone if nns.grid[i] == 6)
            if b > 0:
                sc += 120.0 * b
            elif new_key6 > base_key6:
                sc += 35.0
            if best is None or sc > best[0]:
                best = (sc, d, b, new_key6 > base_key6, nns.empty_count == 0)
        if can_merge:
            mp += prob
            if kind == "single":
                single_hits.append(n1)
                single_mp += prob
            else:
                double_mp += prob
                double_hit_vals[n1] += prob
                double_hit_vals[n2] += prob
        if best:
            ev += prob * best[0]
            if best[2] >= 1:
                bp += prob
            if best[3] or best[2] >= 1:
                ap += prob
            if best[4]:
                dp += prob
    return {
        "ev": round(ev, 1),
        "merge_pct": round(mp * 100, 1),
        "single_pct": round(single_mp * 100, 1),
        "double_pct": round(double_mp * 100, 1),
        "single_hits": single_hits,
        "double_by_val": {str(k): round(v * 100, 1) for k, v in double_hit_vals.items() if v > 0},
        "blast_pct": round(bp * 100, 1),
        "advance6_pct": round(ap * 100, 1),
        "death_pct": round(dp * 100, 1),
    }


def _candidates(snap):
    eng = _engine(snap)
    piece = eng.current_piece
    if piece is None:
        return []
    params = _params()
    st = FastState.from_engine(eng)
    grid0 = [st.grid[y * 5:(y + 1) * 5] for y in range(5)]
    trig2 = _trigger_cells_2star(grid0)
    scored = []
    for a, i1, n1, i2, n2 in _legal_raw_placements(st.grid, piece.kind, piece.num1, piece.num2 or 0):
        ns, d, b, c = apply_placement(st, i1, n1, i2, n2)
        scored.append((_variant_score(ns, d, b, c, params), a.format(), d, b, c, ns, i1, i2))
    scored.sort(key=lambda t: t[0], reverse=True)
    dedup, seen = [], set()
    for v, fmt, d, b, c, ns, i1, i2 in scored:
        key = (tuple(ns.grid), d)
        if key in seen:
            continue
        seen.add(key)
        dedup.append((v, fmt, d, b, c, ns, i1, i2))
        if len(dedup) >= 8:
            break
    out = []
    for v, fmt, d, b, c, ns, i1, i2 in dedup:
        placed_idxs = [idx for idx in (i1, i2) if idx is not None and idx >= 0]
        blocks_trigger = any((idx % 5, idx // 5) in trig2 and 0 < ns.grid[idx] < 6 for idx in placed_idxs)
        upgrades_high = any(ns.grid[idx] >= 5 for idx in placed_idxs) or d > 0
        ns_grid = [ns.grid[y * 5:(y + 1) * 5] for y in range(5)]
        bk = _buffer_k(ns_grid)
        ev2 = _exact_2ply_eval(ns, trig2, params)
        # 综合排序分：2步期望 + 直接爆奖 + 听牌缓冲奖 - 占2星触发格惩罚
        rank_score = ev2["ev"] + (200.0 * b) + (12.0 * len(bk)) - (65.0 if blocks_trigger and b == 0 else 0.0)
        tag = "⚠占触发格" if blocks_trigger else ("★直接成爆" if b > 0 else ("升级/合并" if upgrades_high else "护触发格·缓冲"))
        reason_parts = []
        if b > 0:
            reason_parts.append(f"立即星爆 +{d}分")
        elif d > 0:
            reason_parts.append(f"本手合并 +{d}分")
        if blocks_trigger and b == 0:
            reason_parts.append("会占住2星触发格")
        elif trig2:
            reason_parts.append("保住2星触发格")
        reason_parts.append(f"留{len(bk)}组听牌缓冲" + (f"({','.join(map(str, bk))})" if bk else ""))
        out.append({
            "action": fmt,
            "score": round(rank_score, 1),
            "delta": d,
            "blasts": b,
            "blocks_trigger": blocks_trigger,
            "tag": tag,
            "buffer_k": len(bk),
            "buffer_vals": bk,
            "empty_after": ns.empty_count,
            "stars_after": sum(1 for x in ns.grid if x == 7),
            "outlook": ev2,
            "reason": " · ".join(reason_parts),
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out[:6]


def _run_rollouts(snap, actions, n_per, target_cluster, trigger_cells=None, subgoal_cell="", subgoal_min=6):
    RAW.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:8]
    snap_path = RAW / f"snap_{token}.json"
    snap_path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    trig_arg = ",".join(trigger_cells or [])
    tasks = []
    for ai, action in enumerate(actions):
        s = 0
        while s < n_per:
            e = min(s + 9, n_per - 1)
            out = RAW / f"roll_{token}_a{ai}_s{s:03d}.jsonl"
            tasks.append((action, s, e, out))
            s = e + 1
    running, idx = {}, 0
    workers = min(8, len(tasks) or 1)
    while idx < len(tasks) or running:
        while idx < len(tasks) and len(running) < workers:
            action, s, e, out = tasks[idx]
            log_f = open(RAW / f"roll_{token}_a{idx}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-m", "muse_ember_test.poslab.worker",
                   "--snapshot", str(snap_path), "--action", action,
                   "--idx-start", str(s), "--idx-end", str(e),
                   "--target-cells", ",".join(target_cluster),
                   "--trigger-cells", trig_arg,
                   "--subgoal-min", str(subgoal_min),
                   "--out", str(out)]
            if subgoal_cell:
                cmd.extend(["--subgoal-cell", subgoal_cell])
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
            running[proc] = out
            idx += 1
        time.sleep(0.5)
        for proc in list(running):
            if proc.poll() is None:
                continue
            out = running.pop(proc)
            if proc.returncode != 0:
                raise RuntimeError(f"rollout worker 失败 rc={proc.returncode}，看 {RAW} 日志")
    results = []
    for ai, action in enumerate(actions):
        rows = []
        for p in sorted(RAW.glob(f"roll_{token}_a{ai}_s*.jsonl")):
            rows += [json.loads(l) for l in p.open(encoding="utf-8")]
        n = len(rows)
        tb = [r for r in rows if r.get("target_blast")]
        tb_turns = [r["target_blast_turn"] for r in tb if r.get("target_blast_turn") is not None]
        sg = [r for r in rows if r.get("subgoal_hit")]
        sg_turns = [r["subgoal_turn"] for r in sg if r.get("subgoal_turn") is not None]
        freq = {}
        for r in tb:
            for cell in set(r.get("placed", [])):
                freq[cell] = freq.get(cell, 0) + 1
        key_cells = [{"cell": c, "pct": round(100 * k / max(len(tb), 1), 1)}
                     for c, k in sorted(freq.items(), key=lambda kv: -kv[1])[:6]] if tb else []
        gains = sorted(r["gain"] for r in rows)
        results.append({
            "action": action, "n": n,
            "target_blast_pct": round(100 * len(tb) / n, 1) if n else 0,
            "adj6_ready_pct": round(100 * sum(1 for r in rows if r.get("adj6_ready")) / n, 1) if n else 0,
            "subgoal_pct": round(100 * len(sg) / n, 1) if (n and subgoal_cell) else None,
            "median_subgoal_turn": statistics.median(sg_turns) if sg_turns else None,
            "median_blast_turn": statistics.median(tb_turns) if tb_turns else None,
            "mean_buffer_merges": round(statistics.mean([r.get("merges_before_blast", 0) for r in rows]), 1) if rows else 0,
            "any_blast_pct": round(100 * sum(1 for r in rows if r["blasts"]) / n, 1) if n else 0,
            "death_pct": round(100 * sum(1 for r in rows if r["died"]) / n, 1) if n else 0,
            "mean_gain": round(statistics.mean(gains), 1) if gains else 0,
            "median_gain": statistics.median(gains) if gains else 0,
            "median_turns": statistics.median([r["turns"] for r in rows]) if rows else 0,
            "key_cells": key_cells,
        })
    return results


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
        elif self.path == "/api/health":
            self._send({"ok": True})
        else:
            self._send({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        try:
            body = self._body()
            if self.path == "/api/lab-step":
                eng = _engine(body["snapshot"])
                res = eng.step(parse_action(str(body["action"])))
                self._send({"ok": True, "action_ok": res.ok, "error_message": res.error_message,
                            "trace": format_step_trace(res), "events": res.events if res.ok else [],
                            "state": eng.to_state_dict()})
            elif self.path == "/api/lab-preview":
                eng = _engine(body["snapshot"])
                act = parse_action(str(body["action"]))
                if act.kind == "reroll":
                    self._send({"ok": False, "error": "重抽不能预览"})
                    return
                sim, res = eng.preview_action(act)
                outlook = None
                if res.ok:
                    outlook = _outlook_for_state(FastState.from_engine(sim), _params())
                self._send({"ok": True, "action_ok": res.ok, "error_message": res.error_message,
                            "score_delta": res.score_delta, "events": res.events if res.ok else [],
                            "grid": sim.grid, "outlook": outlook})
            elif self.path == "/api/candidates":
                self._send({"ok": True, "candidates": _candidates(body["snapshot"])})
            elif self.path == "/api/goal":
                self._send({"ok": True, **_goal_diagnosis(body["snapshot"])})
            elif self.path == "/api/routes":
                self._send({"ok": True, **plan_routes(body["snapshot"], max_routes=int(body.get("max_routes", 4)))})
            elif self.path == "/api/rollouts":
                actions = [str(a) for a in body["actions"]][:4]
                n_per = min(int(body.get("n_per", 30)), 200)
                target = [str(c) for c in body.get("target_cluster", [])]
                triggers = [str(c) for c in body.get("trigger_cells", [])]
                subgoal_cell = str(body.get("subgoal_cell") or "")
                subgoal_min = int(body.get("subgoal_min", 6))
                results = _run_rollouts(body["snapshot"], actions, n_per, target,
                                        trigger_cells=triggers, subgoal_cell=subgoal_cell,
                                        subgoal_min=subgoal_min)
                self._send({"ok": True, "results": results, "n_per": n_per})
            else:
                self._send({"ok": False, "error": "not found"}, 404)
        except Exception as e:
            self._send({"ok": False, "error": f"{type(e).__name__}: {e}"}, 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"局面实验室: http://{args.host}:{args.port}/  (Ctrl+C 退出)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
