from __future__ import annotations
import argparse, ctypes, json, struct, subprocess, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = Path(__file__).resolve().parent
LIB_PATH = EXP_DIR / "libtd_ntuple.dylib"
MODEL_PATH = EXP_DIR / "models/M3_C7_lam07_g99_notc_2plySP.bin"
OUT_DIR = EXP_DIR / "decode"

CORNERS = {0, 4, 20, 24}
INNER = {6, 7, 8, 11, 13, 16, 17, 18}
CENTER = {12}


def zone_of(idx: int) -> str:
    if idx in CENTER:
        return "center"
    if idx in INNER:
        return "inner"
    if idx in CORNERS:
        return "corner"
    return "edge"


def load_td_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.td_init_tables.argtypes = []
    lib.td_init_tables.restype = None
    lib.td_load_weights.argtypes = [ctypes.c_char_p]
    lib.td_load_weights.restype = ctypes.c_int
    lib.td_eval_grid.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_int]
    lib.td_eval_grid.restype = ctypes.c_float
    lib.td_select_action.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.td_select_action.restype = ctypes.c_int
    lib.td_init_tables()
    assert lib.td_load_weights(str(MODEL_PATH).encode("utf-8")) == 0
    return lib


def td_choose(lib, eng, search_mode=2, gamma=0.99, rth=(60.0, 90.0, 130.0)):
    from engine.fast_sim import FastState
    from engine.models import Action
    p = eng.current_piece
    st = FastState.from_engine(eng)
    g_arr = (ctypes.c_int8 * 25)(*st.grid)
    t_arr = (ctypes.c_int32 * 25)(*st.tags)
    oi1, oi2 = ctypes.c_int(-1), ctypes.c_int(-1)
    rc = lib.td_select_action(
        g_arr, t_arr, ctypes.c_int32(st.tag_counter + 1), ctypes.c_int32(st.empty_count),
        ctypes.c_int(1 if p.kind == "double" else 0), ctypes.c_int(p.num1), ctypes.c_int(p.num2 or 0),
        ctypes.c_int(eng.rerolls_left), ctypes.c_int(search_mode), ctypes.c_double(gamma),
        ctypes.c_double(rth[0]), ctypes.c_double(rth[1]), ctypes.c_double(rth[2]),
        ctypes.byref(oi1), ctypes.byref(oi2),
    )
    if rc == 2:
        return Action(kind="reroll")
    if rc == 0:
        return Action(kind="place_single", first=(oi1.value % 5, oi1.value // 5))
    return Action(kind="place_pair", first=(oi1.value % 5, oi1.value // 5), second=(oi2.value % 5, oi2.value // 5))


def td_eval_after(lib, eng, act, gamma=0.99) -> float:
    from engine.fast_sim import FastState
    sim, res = eng.preview_action(act)
    st = FastState.from_engine(sim)
    if st.empty_count <= 0:
        return float(res.score_delta)
    v = float(lib.td_eval_grid((ctypes.c_int8 * 25)(*st.grid), ctypes.c_int(st.empty_count)))
    return float(res.score_delta) + gamma * v


def fmt_act(act) -> str:
    lbl = lambda p: f"{'ABCDE'[p[0]]}{p[1]+1}"
    if act.kind == "reroll":
        return "REROLL"
    if act.kind == "place_single":
        return f"place({lbl(act.first)})"
    return f"pair({lbl(act.first)},{lbl(act.second)})"


def worker(kind: str, seeds: list[int], out_file: Path):
    sys.path.insert(0, str(ROOT))
    from engine import STAR_NUM, UniteEngine
    from engine.c_search import CExpectimaxPolicy, configure_c_engine
    lib = load_td_lib()
    pol_s03 = None
    if kind == "S03":
        configure_c_engine(
            pad_hygiene_w=1.0, tile5_funnel_w=1.0, star3_pen_scale=1.0, rim_fuel_w=1.0,
            endgame_4ply_empty=7, k3_full=6, k4_end=3,
        )
        pol_s03 = CExpectimaxPolicy(eval_mode=0, search_mode=2, discount=0.90, use_reroll=True)

    agg = {
        "games": 0, "total_score": 0, "total_turns": 0,
        "zone_star": Counter(), "zone_6": Counter(), "zone_5": Counter(), "zone_low": Counter(),
        "star_dist_sum": 0.0, "star_dist_cnt": 0, "star_adj_cnt": 0,
        "six_to_star_sum": 0.0, "six_to_star_cnt": 0,
        "empty_sum": 0, "tight_turns": 0, "island_turns": 0,
        "blasts": 0, "blast_cleared_sum": 0, "blast_empty_before_sum": 0,
        "blast_center_zone": Counter(), "merges_total": 0, "chain_merges": 0,
        "reroll_turns": [], "reroll_empties": [], "reroll_on_island": 0, "disagreements": [],
    }
    for s in seeds:
        eng = UniteEngine(seed=s, initial_rerolls=3, record_history=False)
        while not eng.game_over and eng.turn < 3000:
            emp = eng.empty_count()
            agg["empty_sum"] += emp
            if emp <= 6:
                agg["tight_turns"] += 1
            if not eng.has_adjacent_empty_pair():
                agg["island_turns"] += 1
            stars, sixes = [], []
            for y in range(5):
                for x in range(5):
                    v = eng.grid[y][x]
                    if v == 0:
                        continue
                    z = zone_of(y * 5 + x)
                    if v == STAR_NUM:
                        agg["zone_star"][z] += 1
                        stars.append((x, y))
                    elif v == 6:
                        agg["zone_6"][z] += 1
                        sixes.append((x, y))
                    elif v == 5:
                        agg["zone_5"][z] += 1
                    else:
                        agg["zone_low"][z] += 1
            if len(stars) >= 2:
                md = min(
                    abs(stars[i][0] - stars[j][0]) + abs(stars[i][1] - stars[j][1])
                    for i in range(len(stars)) for j in range(i + 1, len(stars))
                )
                agg["star_dist_sum"] += md
                agg["star_dist_cnt"] += 1
                if md == 1:
                    agg["star_adj_cnt"] += 1
            if stars and sixes:
                for sx, sy in sixes:
                    agg["six_to_star_sum"] += min(abs(sx - tx) + abs(sy - ty) for tx, ty in stars)
                    agg["six_to_star_cnt"] += 1

            if kind == "S03":
                act = pol_s03.select_action(eng)
                if act.kind != "reroll" and 4 <= emp <= 14 and eng.turn % 8 == 0 and eng.turn >= 20:
                    td_act = td_choose(lib, eng, search_mode=1)
                    if td_act.kind != "reroll" and td_act != act:
                        q_s03, q_td = td_eval_after(lib, eng, act), td_eval_after(lib, eng, td_act)
                        if q_td - q_s03 >= 80.0:
                            p = eng.current_piece
                            p_str = f"单[{p.num1}]" if p.kind == "single" else f"双[{p.num1},{p.num2}]"
                            agg["disagreements"].append({
                                "seed": s, "turn": eng.turn, "score": eng.score, "empty": emp,
                                "piece": p_str, "grid": [r[:] for r in eng.grid],
                                "s03_act": fmt_act(act), "td_act": fmt_act(td_act),
                                "q_s03": round(q_s03, 1), "q_td": round(q_td, 1), "gap": round(q_td - q_s03, 1),
                            })
            else:
                act = td_choose(lib, eng, search_mode=2)

            if act.kind == "reroll":
                agg["reroll_turns"].append(eng.turn)
                agg["reroll_empties"].append(emp)
                if not eng.has_adjacent_empty_pair():
                    agg["reroll_on_island"] += 1
            res = eng.step(act)
            assert res.ok
            for ev in res.events:
                if ev["type"] == "explosion":
                    agg["blasts"] += 1
                    agg["blast_cleared_sum"] += ev["total_removed_count"]
                    agg["blast_empty_before_sum"] += emp
                    c = ev["center"]
                    agg["blast_center_zone"][zone_of((int(c[1]) - 1) * 5 + (ord(c[0]) - ord("A")))] += 1
        agg["games"] += 1
        agg["total_score"] += eng.score
        agg["total_turns"] += eng.turn
        agg["merges_total"] += eng.stats.total_merges
        agg["chain_merges"] += eng.stats.chain_merges
    for k in ("zone_star", "zone_6", "zone_5", "zone_low", "blast_center_zone"):
        agg[k] = dict(agg[k])
    agg["disagreements"].sort(key=lambda x: x["gap"], reverse=True)
    agg["disagreements"] = agg["disagreements"][:10]
    out_file.write_text(json.dumps(agg))


def inspect_weights():
    raw = MODEL_PATH.read_bytes()
    _, _, nw, gamma = struct.unpack_from("<IIIf", raw, 0)
    w = struct.unpack_from(f"<{nw}f", raw, 16)
    off_g0 = 1 + 10 * 4096 + 3 * 512
    off_g3 = off_g0 + 26 * 6 * 2 + 26 * 13 + 16 * 6
    print(f"Bias={w[0]:.1f}, gamma={gamma:.4f}")
    print("空格 x 星数 (开放盘面 / 孤岛):")
    for emp in (4, 6, 8, 10, 14):
        cols = [f"{st}★:{w[off_g0+(emp*6+st)*2+1]:+5.1f}/{w[off_g0+(emp*6+st)*2]:+5.1f}" for st in range(5)]
        print(f"  emp={emp:2d} | " + " | ".join(cols))
    print("紧贴双星对数 (star_pairs=0/1/2) 随空格变化:")
    for emp in (5, 8, 12):
        cols = [f"sp={sp}:{w[off_g3+sp*26+emp]:+5.1f}" for sp in range(3)]
        print(f"  emp={emp:2d} | " + " | ".join(cols))


def pct_z(c):
    s = sum(c.values()) or 1
    return (
        f"中心(1格)={100*c['center']/s:4.1f}% | 内圈(8格)={100*c['inner']/s:4.1f}% | "
        f"边(12格)={100*c['edge']/s:4.1f}% | 角(4格)={100*c['corner']/s:4.1f}%"
    )


def fmt_grid(g):
    sym = {0: ".", 1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "★"}
    return "\n".join(["    A B C D E"] + [f"  {y+1} " + " ".join(sym[v] for v in row) for y, row in enumerate(g)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--kind")
    ap.add_argument("--seeds")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.worker:
        worker(args.kind, json.loads(args.seeds), Path(args.out))
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(range(1001, 1033))
    t0 = time.perf_counter()
    res = {}
    for kind in ("S03", "TD"):
        chunks = [seeds[i::8] for i in range(8)]
        procs, files = [], []
        for i, ch in enumerate(chunks):
            f = OUT_DIR / f"{kind}_w{i}.json"
            files.append(f)
            procs.append(subprocess.Popen([
                sys.executable, __file__, "--worker", "--kind", kind, "--seeds", json.dumps(ch), "--out", str(f),
            ]))
        for p in procs:
            assert p.wait() == 0
        tot = {
            "games": 0, "total_score": 0, "total_turns": 0,
            "zone_star": Counter(), "zone_6": Counter(), "zone_5": Counter(), "zone_low": Counter(),
            "star_dist_sum": 0.0, "star_dist_cnt": 0, "star_adj_cnt": 0,
            "six_to_star_sum": 0.0, "six_to_star_cnt": 0,
            "empty_sum": 0, "tight_turns": 0, "island_turns": 0,
            "blasts": 0, "blast_cleared_sum": 0, "blast_empty_before_sum": 0,
            "blast_center_zone": Counter(), "merges_total": 0, "chain_merges": 0,
            "reroll_turns": [], "reroll_empties": [], "reroll_on_island": 0, "disagreements": [],
        }
        for f in files:
            p = json.loads(f.read_text())
            for k in tot:
                if isinstance(tot[k], Counter):
                    tot[k].update(p[k])
                elif isinstance(tot[k], list):
                    tot[k].extend(p[k])
                else:
                    tot[k] += p[k]
        tot["disagreements"].sort(key=lambda x: x["gap"], reverse=True)
        res[kind] = tot

    print(f"32 局配对解码完成，耗时 {time.perf_counter()-t0:.1f}s\n")
    for kind in ("S03", "TD"):
        a = res[kind]
        g, t, b, rn = a["games"], a["total_turns"] or 1, a["blasts"] or 1, len(a["reroll_turns"]) or 1
        print(f"=== {kind} (32局 Seeds 1001..1032) ===")
        print(f"均分={a['total_score']/g:.1f} | 均回合={t/g:.1f} | 均炸星={b/g:.2f} | 连消率={100*a['chain_merges']/(a['merges_total'] or 1):.1f}%")
        print(f"均空格={a['empty_sum']/t:.2f} | 紧绷(<=6空)={100*a['tight_turns']/t:.1f}% | 孤岛={100*a['island_turns']/t:.2f}%")
        print(f"双星最小距={a['star_dist_sum']/(a['star_dist_cnt'] or 1):.2f} | 双星紧贴率={100*a['star_adj_cnt']/(a['star_dist_cnt'] or 1):.1f}% | 6到最近★距={a['six_to_star_sum']/(a['six_to_star_cnt'] or 1):.2f}")
        print(f"炸星均清格={a['blast_cleared_sum']/b:.2f} | 炸星前均空={a['blast_empty_before_sum']/b:.2f}")
        print(f"炸星中心: {pct_z(a['blast_center_zone'])}")
        print(f"★ 分布 : {pct_z(a['zone_star'])}")
        print(f"6 分布 : {pct_z(a['zone_6'])}")
        print(f"5 分布 : {pct_z(a['zone_5'])}")
        print(f"1-4分布: {pct_z(a['zone_low'])}")
        print(f"重抽: 均回合={sum(a['reroll_turns'])/rn:.1f} | 均空位={sum(a['reroll_empties'])/rn:.2f} | 孤岛触发={100*a['reroll_on_island']/rn:.1f}%\n")

    print("=== 同盘面分歧最大的 5 步棋 (TD 认为 S03 亏最多) ===")
    for i, d in enumerate(res["S03"]["disagreements"][:5], 1):
        print(f"\n#{i} Seed {d['seed']} T{d['turn']} (score={d['score']}, empty={d['empty']}) 手牌={d['piece']}")
        print(f"  S03选 {d['s03_act']} (TD估={d['q_s03']}) vs TD选 {d['td_act']} (TD估={d['q_td']}, 差=+{d['gap']})")
        print(fmt_grid(d["grid"]))

    print("\n=== M3 大脑权重表 ===")
    inspect_weights()


if __name__ == "__main__":
    main()
