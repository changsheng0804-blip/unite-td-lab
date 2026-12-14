"""Pilot 1: mistake-review screener + rollout verdicts + review page builder.

Stage screen: run the current champion (V3.1 Top4, gamma=0.992 per E-009 conclusion,
Mode 2, C0 reroll config) on tune seeds, capture a full snapshot at every
section-14 critical fork (a star-progress move and a normal-merge move both exist),
then select a diverse top-N queue for human review.
Stage rollout: for each queued case, paired-rollout the AI's actual move vs the best
opposite-class alternative (same deal seeds, champion continuation).
Stage build: emit a self-contained review page (based on sample/index.html) with
embedded cases + verdicts revealed only after the reviewer confirms a choice.

Artifacts under pilot1/ (local working material, not for the public archive yet).
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "pilot1"
SAMPLE_HTML = HERE / "sample" / "index.html"
sys.path.insert(0, str(ROOT / "learned_leaf_exp/v4_eval"))
sys.path.insert(0, str(ROOT))

GAMMA = 0.992  # E-009 conclusion: keep deployment gamma; 0.995 tied on validation
SEARCH_MODE = 2
RTH = (50.0, 80.0, 120.0)
RMAX_EMP = 9
ROLLOUT_SEED_BASE = 710000
N_PER = 20
QUEUE_N = 36


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def lab(i: int) -> str:
    return "ABCDE"[i % 5] + str(i // 5 + 1)


# ---------------------------------------------------------------- fork detection

def detect_fork(eng, chosen_action):
    """Return fork info with best star move and best normal-merge move, or None.

    Mirrors v4_eval._classify_fork categories; additionally keeps the actual
    best move of each class (for the rollout alternative).
    """
    from engine.fast_sim import FastState, apply_placement

    if chosen_action.kind == "reroll" or eng.current_piece is None:
        return None
    st = FastState.from_engine(eng)
    p = eng.current_piece
    n_stars_before = sum(1 for v in st.grid if v == 7)
    star_pairs_before = 0
    for y in range(5):
        for x in range(5):
            if st.grid[y * 5 + x] == 7:
                if x + 1 < 5 and st.grid[y * 5 + x + 1] == 7:
                    star_pairs_before += 1
                if y + 1 < 5 and st.grid[(y + 1) * 5 + x] == 7:
                    star_pairs_before += 1

    moves: list[tuple[int, int, int, int]] = []
    if p.kind == "single":
        for i in range(25):
            if st.grid[i] == 0:
                moves.append((i, p.num1, -1, 0))
        chosen_key = (chosen_action.first[1] * 5 + chosen_action.first[0], -1)
    else:
        for y in range(5):
            for x in range(5):
                idx = y * 5 + x
                if st.grid[idx] != 0:
                    continue
                if x + 1 < 5 and st.grid[idx + 1] == 0:
                    moves.append((idx, p.num1, idx + 1, p.num2))
                    moves.append((idx + 1, p.num1, idx, p.num2))
                if y + 1 < 5 and st.grid[idx + 5] == 0:
                    moves.append((idx, p.num1, idx + 5, p.num2))
                    moves.append((idx + 5, p.num1, idx, p.num2))
        chosen_key = (
            chosen_action.first[1] * 5 + chosen_action.first[0],
            chosen_action.second[1] * 5 + chosen_action.second[0],
        )

    best_star = None    # (rank_tuple, move, delta, blasts, cat)
    best_normal = None
    star_move_survives = False
    normal_move_survives = False
    chosen_cat = "other"

    for i1, n1, i2, n2 in moves:
        ns, delta, s_blasts, _ = apply_placement(st, i1, n1, i2, n2)
        if delta == 0:
            continue
        stars_after = sum(1 for v in ns.grid if v == 7)
        did_blast = s_blasts > 0
        made_star = stars_after > n_stars_before
        new_star_pair = False
        if made_star:
            sp_after = 0
            for y in range(5):
                for x in range(5):
                    j = y * 5 + x
                    if ns.grid[j] == 7:
                        if x + 1 < 5 and ns.grid[j + 1] == 7:
                            sp_after += 1
                        if y + 1 < 5 and ns.grid[j + 5] == 7:
                            sp_after += 1
            new_star_pair = sp_after > star_pairs_before
        is_star = did_blast or made_star or new_star_pair
        move = (i1, n1, i2, n2)
        if is_star:
            cat = "star_blast" if did_blast else "star_build"
            rank = (2 if did_blast else (1 if made_star else 0), delta)
            if best_star is None or rank > best_star[0]:
                best_star = (rank, move, delta, s_blasts, cat)
            if ns.empty_count > 0:
                star_move_survives = True
        else:
            cat = "normal_merge"
            rank = (delta,)
            if best_normal is None or rank > best_normal[0]:
                best_normal = (rank, move, delta, s_blasts, cat)
            if ns.empty_count > 0:
                normal_move_survives = True
        if (i1, i2) == chosen_key:
            chosen_cat = cat

    if best_star is None or best_normal is None:
        return None
    return {
        "chosen": chosen_cat,
        "stars_before": n_stars_before,
        "star_move_survives": star_move_survives,
        "normal_only_survival": normal_move_survives and not star_move_survives,
        "best_star_move": list(best_star[1]),
        "best_star_cat": best_star[4],
        "best_star_delta": best_star[2],
        "best_normal_move": list(best_normal[1]),
        "best_normal_delta": best_normal[2],
    }


def move_to_action(move, piece_kind):
    from engine.models import Action

    i1, _n1, i2, _n2 = move
    if piece_kind == "single" or i2 < 0:
        return Action(kind="place_single", first=(i1 % 5, i1 // 5))
    return Action(kind="place_pair", first=(i1 % 5, i1 // 5), second=(i2 % 5, i2 // 5))


def move_label(move, piece_kind):
    i1, _n1, i2, _n2 = move
    if piece_kind == "single" or i2 < 0:
        return lab(i1)
    return f"{lab(i1)}+{lab(i2)}"


# ---------------------------------------------------------------- screen worker

def load_champion():
    import v4_eval as V

    v3_final = json.loads(V.V3_FINAL_JSON.read_text(encoding="utf-8"))
    models = V._resolve_model_paths(v3_final["dev_champ"]["models"])
    return V.load_lib(V.DEFAULT_LIB_PATH, models, 0, 45.0, 35.0)


def select_action(lib, eng):
    from engine.fast_sim import FastState
    from engine.models import Action

    p = eng.current_piece
    st = FastState.from_engine(eng)
    g_arr = (ctypes.c_int8 * 25)(*st.grid)
    t_arr = (ctypes.c_int32 * 25)(*st.tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    res_k = lib.td_select_action_v31(
        g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
        ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
        ctypes.c_int(eng.rerolls_left), ctypes.c_int(SEARCH_MODE), ctypes.c_double(GAMMA),
        ctypes.c_double(RTH[0]), ctypes.c_double(RTH[1]), ctypes.c_double(RTH[2]),
        ctypes.c_int(RMAX_EMP), ctypes.byref(oi1), ctypes.byref(oi2),
    )
    if res_k == 2:
        return Action(kind="reroll")
    if res_k == 0:
        return Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
    return Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))


def screen_worker(seeds: list[int], out_file: Path) -> None:
    from engine import STAR_NUM, UniteEngine

    lib = load_champion()
    rows: list[dict[str, Any]] = []
    for s in seeds:
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        game_forks: list[dict[str, Any]] = []
        while not eng.game_over and eng.turn < 5000:
            act = select_action(lib, eng)
            fk = detect_fork(eng, act)
            if fk is not None:
                snap = eng.to_state_dict()
                piece = snap["current_piece"]
                game_forks.append({
                    "seed": s,
                    "turn": int(snap["turn"]),
                    "score_at": int(snap["score"]),
                    "empty": int(snap["empty_count"]),
                    "rerolls_left": int(snap["rerolls_left"]),
                    "stars_before": fk["stars_before"],
                    "fork": fk,
                    "chosen_action": act.format() if hasattr(act, "format") else act.kind,
                    "chosen_move": (
                        [act.first[1] * 5 + act.first[0], piece["num1"],
                         (act.second[1] * 5 + act.second[0]) if act.second else -1,
                         piece.get("num2") or 0]
                        if act.kind != "reroll" else None
                    ),
                    "piece": piece,
                    "snapshot": snap,
                })
            res = eng.step(act)
            if not res.ok:
                raise RuntimeError(f"illegal action seed={s}: {res.error_message}")
        final_turn = int(eng.turn)
        stranded = sum(1 for row in eng.grid for v in row if v == STAR_NUM)
        for gf in game_forks:
            gf["turns_after"] = final_turn - gf["turn"]
            gf["final_score"] = int(eng.score)
            gf["final_turns"] = final_turn
            gf["stranded_final"] = stranded
            rows.append(gf)
    out_file.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def screen_rank(r: dict[str, Any]) -> float:
    score = 0.0
    if r["turns_after"] <= 40:
        score += 3.0
    elif r["turns_after"] <= 100:
        score += 1.5
    if r.get("stranded_final", 0) >= 2:
        score += 2.0
    empty = r["empty"]
    if empty <= 6:
        score += 2.0
    elif empty <= 10:
        score += 1.0
    if r["fork"]["chosen"] == "star_build" and empty <= 10:
        score += 1.5
    if r["fork"].get("normal_only_survival"):
        score += 1.5
    return score


def empty_bucket(empty: int) -> str:
    return "endgame<=6" if empty <= 6 else ("tight7-10" if empty <= 10 else "open>=11")


def stage_screen(seeds: list[int], workers: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [seeds[i::workers] for i in range(workers)]
    procs, parts = [], []
    for idx, ch in enumerate(chunks):
        if not ch:
            continue
        pf = OUT_DIR / f"forks_part{idx}.jsonl"
        parts.append(pf)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", "screen", "--worker",
               "--seeds-json", json.dumps(ch), "--out", str(pf)]
        procs.append(subprocess.Popen(cmd))
    for p in procs:
        if p.wait() != 0:
            raise RuntimeError("screen worker failed")
    rows: list[dict[str, Any]] = []
    for pf in parts:
        for line in pf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        pf.unlink(missing_ok=True)
    raw = OUT_DIR / "forks_raw.jsonl"
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    log(f"screen: {len(rows)} forks captured from {len(seeds)} games -> {raw.name}")

    for r in rows:
        r["_rank"] = screen_rank(r)
        r["_bucket"] = (empty_bucket(r["empty"]), r["fork"]["chosen"])
    rows.sort(key=lambda r: -r["_rank"])
    selected: list[dict[str, Any]] = []
    used_buckets: dict[tuple[str, str], int] = {}
    # round-robin across buckets for diversity, best rank first inside each bucket
    by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_bucket.setdefault(r["_bucket"], []).append(r)
    bucket_keys = sorted(by_bucket, key=lambda k: -by_bucket[k][0]["_rank"])
    while len(selected) < QUEUE_N:
        progressed = False
        for k in bucket_keys:
            lst = by_bucket[k]
            i = used_buckets.get(k, 0)
            if i < len(lst):
                selected.append(lst[i])
                used_buckets[k] = i + 1
                progressed = True
                if len(selected) >= QUEUE_N:
                    break
        if not progressed:
            break
    for n, r in enumerate(selected, 1):
        r["case_id"] = f"pilot1_{n:03d}"
        r["_selected_rank"] = r.pop("_rank")
        r.pop("_bucket", None)
    qfile = OUT_DIR / "queue_full.jsonl"
    qfile.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    from collections import Counter
    dist = Counter((empty_bucket(r["empty"]), r["fork"]["chosen"]) for r in selected)
    log(f"selected {len(selected)} cases -> {qfile.name}")
    for k in sorted(dist):
        log(f"  {k}: {dist[k]}")


# ---------------------------------------------------------------- rollouts

_lib = None


def _rollout_one(args):
    case, which, idx = args
    global _lib
    from engine import UniteEngine

    if _lib is None:
        _lib = load_champion()
    snap = dict(case["snapshot"])
    snap["seed"] = ROLLOUT_SEED_BASE + idx
    eng = UniteEngine.from_snapshot(snap, record_history=False)
    fork = case["fork"]
    if which == "ai":
        move = case["chosen_move"]
    else:
        move = fork["best_star_move"] if fork["chosen"] == "normal_merge" else fork["best_normal_move"]
    piece_kind = case["piece"]["kind"]
    act0 = move_to_action(move, piece_kind)
    res0 = eng.step(act0)
    if not res0.ok:
        return {"case_id": case["case_id"], "which": which, "idx": idx, "ok": False, "error": res0.error_message}
    start_score = eng.score
    turns = 0
    blasts = 0
    while not eng.game_over and turns < 600:
        act = select_action(_lib, eng)
        res = eng.step(act)
        if not res.ok:
            break
        turns += 1
        blasts += sum(1 for ev in res.events if ev["type"] == "explosion")
    return {
        "case_id": case["case_id"], "which": which, "idx": idx, "ok": True,
        "turns_after": turns, "gain": int(eng.score - start_score),
        "died": bool(eng.game_over), "blasts": blasts,
    }


def stage_rollout(workers: int) -> None:
    import multiprocessing as mp
    import statistics

    qfile = OUT_DIR / "queue_full.jsonl"
    cases = [json.loads(l) for l in qfile.read_text(encoding="utf-8").splitlines() if l.strip()]
    jobs = [(c, w, i) for c in cases for w in ("ai", "alt") for i in range(N_PER)]
    log(f"rollouts: {len(jobs)} games ({len(cases)} cases x 2 moves x {N_PER})")
    t0 = time.perf_counter()
    with mp.Pool(workers) as pool:
        results = pool.map(_rollout_one, jobs)
    log(f"rollouts done in {time.perf_counter()-t0:.0f}s")
    by: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in results:
        by.setdefault((r["case_id"], r["which"]), []).append(r)
    verdicts: dict[str, Any] = {}
    for case in cases:
        cid = case["case_id"]
        summ = {}
        for w in ("ai", "alt"):
            rs = [r for r in by.get((cid, w), []) if r.get("ok")]
            if not rs:
                summ[w] = None
                continue
            summ[w] = {
                "n": len(rs),
                "median_turns": float(statistics.median([r["turns_after"] for r in rs])),
                "mean_gain": round(statistics.mean([r["gain"] for r in rs]), 1),
                "death_pct": round(100.0 * sum(r["died"] for r in rs) / len(rs), 1),
                "blast_pct": round(100.0 * sum(1 for r in rs if r["blasts"] > 0) / len(rs), 1),
            }
        verdict = "tie"
        a, b = summ.get("ai"), summ.get("alt")
        if a and b:
            if b["median_turns"] >= a["median_turns"] + 30 and b["death_pct"] <= a["death_pct"]:
                verdict = "alt_better"
            elif a["median_turns"] >= b["median_turns"] + 30 and a["death_pct"] <= b["death_pct"]:
                verdict = "ai_better"
        summ["verdict"] = verdict
        verdicts[cid] = summ
    (OUT_DIR / "verdicts.json").write_text(json.dumps(verdicts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    from collections import Counter
    log(f"verdicts: {Counter(v['verdict'] for v in verdicts.values())} -> verdicts.json")


# ---------------------------------------------------------------- page build

def _move_desc(move, delta, blasts, cat, piece_kind):
    where = move_label(move, piece_kind)
    if cat == "star_blast":
        eff = "直接炸星"
    elif cat == "star_build":
        eff = "合出星"
    elif cat == "normal_merge":
        eff = f"合并 +{delta} 分"
    else:
        eff = f"+{delta} 分"
    return f"{where}（{eff}）"


def _preview_of(st, move):
    from engine.fast_sim import apply_placement

    i1, n1, i2, n2 = move
    ns, _delta, blasts, _c = apply_placement(st, i1, n1, i2, n2)
    place = [[i1, n1]] + ([[i2, n2]] if i2 >= 0 else [])
    clear = [i for i in range(25) if st.grid[i] != 0 and ns.grid[i] == 0]
    up = [i for i in range(25) if st.grid[i] != 0 and ns.grid[i] > st.grid[i]]
    return {"place": place, "clear": clear, "up": up, "blast": clear if blasts > 0 else [], "after": list(ns.grid)}


def _all_previews(snap):
    from engine import UniteEngine
    from engine.fast_sim import FastState

    eng = UniteEngine.from_snapshot(snap, record_history=False)
    st = FastState.from_engine(eng)
    piece = eng.current_piece
    out: dict[str, Any] = {}
    empties = [i for i in range(25) if st.grid[i] == 0]
    if piece.kind == "single":
        for i in empties:
            out[str(i)] = _preview_of(st, (i, piece.num1, -1, 0))
    else:
        for i in empties:
            x, y = i % 5, i // 5
            for j in empties:
                if abs(i % 5 - j % 5) + abs(i // 5 - j // 5) == 1 and j > i:
                    out[f"{i},{j}"] = _preview_of(st, (i, piece.num1, j, piece.num2))
                    out[f"{j},{i}"] = _preview_of(st, (j, piece.num1, i, piece.num2))
    return st, out


def stage_build() -> None:
    cases_raw = [json.loads(l) for l in (OUT_DIR / "queue_full.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    verdicts = json.loads((OUT_DIR / "verdicts.json").read_text(encoding="utf-8"))
    cases = []
    verdict_texts = []
    for c in cases_raw:
        snap = c["snapshot"]
        grid_flat = [v for row in snap["grid"] for v in row]
        piece = snap["current_piece"]
        nums = [piece["num1"]] + ([piece["num2"]] if piece.get("num2") is not None else [])
        fork = c["fork"]
        chosen_cat = fork["chosen"]
        ai_label = _move_desc(c["chosen_move"], fork.get("best_star_delta") if chosen_cat.startswith("star") else fork.get("best_normal_delta"), 0, chosen_cat, piece["kind"])
        if chosen_cat == "normal_merge":
            alt_move, alt_cat = fork["best_star_move"], fork["best_star_cat"]
            alt_delta = fork["best_star_delta"]
        else:
            alt_move, alt_cat = fork["best_normal_move"], "normal_merge"
            alt_delta = fork["best_normal_delta"]
        alt_label = _move_desc(alt_move, alt_delta, 0, alt_cat, piece["kind"])
        why = (
            f"空格 {snap['empty_count']} 格，回合 {snap['turn']}。AI 选了{ai_label}；另一条路是{alt_label}。"
            f"这局最后 {c['turns_after']} 个回合后结束，死时剩 {c['stranded_final']} 颗星。"
        )
        cand_cells = []
        for mv in (c["chosen_move"], alt_move):
            if piece["kind"] == "single" or mv[2] < 0:
                cand_cells.append(mv[0])
            else:
                cand_cells.append(mv[0])
        _st, previews = _all_previews(snap)
        cases.append({
            "case_id": c["case_id"],
            "grid": grid_flat,
            "piece": nums,
            "score": snap["score"],
            "turn": snap["turn"],
            "rerolls": snap["rerolls_left"],
            "why": why,
            "aiPick": 0,
            "previews": previews,
            "cands": [
                {"label": f"① AI 的选择：{ai_label}", "cell": cand_cells[0], "preview": _preview_of(_st, tuple(c["chosen_move"]))},
                {"label": f"② 另一条路：{alt_label}", "cell": cand_cells[1], "preview": _preview_of(_st, tuple(alt_move))},
            ],
        })
        v = verdicts.get(c["case_id"], {})
        a, b = v.get("ai"), v.get("alt")
        if a and b:
            verdict_cn = {"ai_better": "推演结论：AI 这一步更好。", "alt_better": "推演结论：另一条路更好。", "tie": "推演结论：难分高下。"}[v["verdict"]]
            verdict_texts.append(
                f"复核（各 {a['n']} 局）：AI 成爆 {a['blast_pct']:.0f}% / 死亡 {a['death_pct']:.0f}% / 中位后续 {a['median_turns']:.0f} 回合；"
                f"另一条 成爆 {b['blast_pct']:.0f}% / 死亡 {b['death_pct']:.0f}% / 中位后续 {b['median_turns']:.0f} 回合。{verdict_cn}"
            )
        else:
            verdict_texts.append("推演复核未完成（见 verdicts.json）。")

    html = SAMPLE_HTML.read_text(encoding="utf-8")
    import re
    html2, n = re.subn(r"const CASES = \[.*?\n\];", "const CASES = " + json.dumps(cases, ensure_ascii=False) + ";", html, count=1, flags=re.S)
    assert n == 1, "CASES block not found in sample"
    html = html2
    # verdict reveal: insert container before confirm button
    old_btn = '<button class="confirm" id="confirmBtn" disabled>先选一个下法</button>'
    assert old_btn in html
    html = html.replace(old_btn, '<div class="why" id="verdict" style="display:none;margin-top:8px"></div>\n      ' + old_btn)
    _m = re.search(r"let idx = 0, picks = \[\][^\n]*", html)
    assert _m, "let idx line not found in sample"
    html = html[: _m.start()] + _m.group(0).rstrip().rstrip(";") + ", verdictShown = false;\nconst VERDICTS = " + json.dumps(verdict_texts, ensure_ascii=False) + ";" + html[_m.end():]
    # render() resets verdict box
    old_render_tail = 'document.getElementById("toast").textContent = "";\n  updateToggle();\n  updateConfirm();'
    assert old_render_tail in html
    html = html.replace(old_render_tail,
                        'document.getElementById("toast").textContent = "";\n  verdictShown = false;\n  document.getElementById("verdict").style.display = "none";\n  updateToggle();\n  updateConfirm();')
    # confirm(): first click reveals verdict, second click records + advances
    old_confirm_head = "function confirm(){\n  if (customCell>=0) {"
    assert old_confirm_head in html
    html = html.replace(old_confirm_head,
                        "function confirm(){\n"
                        "  if (!verdictShown) { verdictShown = true; const v=document.getElementById('verdict'); v.textContent = VERDICTS[idx] || ''; v.style.display='block'; if (typeof applyAfter==='function') applyAfter(); document.getElementById('confirmBtn').textContent = '下一题 →'; return; }\n"
                        "  if (customCell>=0) {")
    # export button in completion summary
    old_done = 'document.getElementById("doneSummary").textContent = `本批 ${picks.length} 题：同意 AI ${agree} 次，不同 ${picks.length-agree} 次。正式版会把每条分歧交给推演复核再定谁对。`;'
    assert old_done in html
    html = html.replace(old_done,
                        'document.getElementById("doneSummary").innerHTML = `本批 ${picks.length} 题：同意 AI ${agree} 次，不同 ${picks.length-agree} 次。` + \' <button id="exportBtn" style="background:#39415a;padding:5px 11px;font-size:12px">导出记录（给智能体）</button>\';\n'
                        '    document.getElementById("exportBtn").onclick = ()=>{ const lines = picks.map(p=>JSON.stringify({case_id: CASES[p.case-1].case_id, choice: p.choice, agreeAI: p.agreeAI, reason: p.reason})); const blob = new Blob([lines.join("\\n")+"\\n"], {type:"application/json"}); const a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="pilot1_records.jsonl"; a.click(); };')
    # picks carry case_id for export enrichment
    html = html.replace("picks.push({ case: idx+1, choice: \"custom:\"+labOf(customCell), agreeAI: false, reason });",
                        "picks.push({ case: idx+1, case_id: CASES[idx].case_id, choice: \"custom:\"+labOf(customCell), agreeAI: false, reason });")
    html = html.replace("picks.push({ case: idx+1, choice: selected+1, agreeAI: selected===CASES[idx].aiPick, reason });",
                        "picks.push({ case: idx+1, case_id: CASES[idx].case_id, choice: selected+1, agreeAI: selected===CASES[idx].aiPick, reason });")
    html = html.replace("const lines = picks.map(p=>JSON.stringify({case_id: CASES[p.case-1].case_id, choice: p.choice, agreeAI: p.agreeAI, reason: p.reason}));",
                        "const lines = picks.map(p=>JSON.stringify({case_id: p.case_id, choice: p.choice, agreeAI: p.agreeAI, reason: p.reason}));")
    out = OUT_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    log(f"built {out} with {len(cases)} cases")
    (OUT_DIR / "queue_summary.json").write_text(json.dumps({
        "n_cases": len(cases),
        "gamma": GAMMA,
        "search_mode": SEARCH_MODE,
        "verdict_counts": {k: list(verdicts.values()).count(v) for k in ()},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["screen", "rollout", "build"], required=True)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--seeds-json", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-seeds", type=int, default=100, help="screen stage: first N tune seeds")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.worker:
        screen_worker(json.loads(args.seeds_json), Path(args.out))
        return
    if args.stage == "screen":
        sys.path.insert(0, str(ROOT / "learned_leaf_exp/v4_eval"))
        from splits import get_seeds
        stage_screen(get_seeds("tune")[: args.n_seeds], args.workers)
    elif args.stage == "rollout":
        stage_rollout(args.workers)
    elif args.stage == "build":
        stage_build()


if __name__ == "__main__":
    main()
