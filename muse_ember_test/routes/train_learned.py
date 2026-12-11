"""路线 R6 训练：让现有快速打法（S09 参数）自己下 200 局，
每步记录盘面特征，标签 = 从该步起还能拿多少分、还能活几回合。
用带正则的线性回归（纯手写，无第三方库）学一个价值预测器，存成 weights.json。
用法：python3 -m muse_ember_test.routes.train_learned
"""

from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from engine import UniteEngine
from engine.fast_sim import FastState
from muse_ember_test.variants import DEFAULT, VariantPolicy
from muse_ember_test.routes.features import extract_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "learned_weights.json"
TRAIN_SEEDS = list(range(9001, 9201))


def _play_one(args):
    seed, teacher = args
    if teacher == "c0":
        from muse_ember_test.routes.policy import RoutePolicy
        policy = RoutePolicy()
    else:
        p = dict(DEFAULT)
        p.update(w_cluster=10.0, w_open=20.0)  # S09「聚集优先」参数
        policy = VariantPolicy(p)
    eng = UniteEngine(seed=seed, record_history=False)
    records = []  # (features, turn_at_record, score_at_record)
    while not eng.game_over and eng.turn < 3000:
        act = policy.select_action(eng)
        res = eng.step(act)
        if not res.ok:
            raise RuntimeError(f"illegal seed={seed}: {res.error_message}")
        if act.kind != "reroll" and not eng.game_over:
            records.append((extract_features(FastState.from_engine(eng)), eng.turn, eng.score))
    final_score, final_turn = eng.score, eng.turn
    return [(f, final_score - s, final_turn - t) for f, t, s in records]


def _expand(Z, squares):
    return [row + [v * v for v in row] for row in Z] if squares else Z


def _solve_ridge(X, y, lam=30.0, squares=False):
    n, d0 = len(X), len(X[0])
    means = [statistics.mean(col) for col in zip(*X)]
    stds = [statistics.pstdev(col) or 1.0 for col in zip(*X)]
    X = _expand([[(row[j] - means[j]) / stds[j] for j in range(d0)] for row in X], squares)
    d = len(X[0])
    y_mean = statistics.mean(y)
    # 法方程 A w = b（A = Z^T Z + λI），高斯消元
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, yi in zip(X, y):
        z = row
        yc = yi - y_mean
        for i in range(d):
            b[i] += z[i] * yc
            zi = z[i]
            Ai = A[i]
            for j in range(d):
                Ai[j] += zi * z[j]
    for i in range(d):
        A[i][i] += lam
    # 高斯消元求解
    M = [A[i] + [b[i]] for i in range(d)]
    for col in range(d):
        piv = max(range(col, d), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for j in range(col, d + 1):
            M[col][j] /= pv
        for r in range(d):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                for j in range(col, d + 1):
                    M[r][j] -= factor * M[col][j]
    coef = [M[i][d] for i in range(d)]
    return means, stds, coef, y_mean


def _predict(feats, means, stds, coef, intercept, squares=False):
    zs = [((x - m) / s if s else 0.0) for x, m, s in zip(feats, means, stds)]
    if squares:
        zs = zs + [v * v for v in zs]
    return intercept + sum(c * v for c, v in zip(coef, zs))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["s09", "c0"], default="s09")
    ap.add_argument("--squares", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        per_game = list(ex.map(_play_one, [(s, a.teacher) for s in TRAIN_SEEDS]))
    rows = [r for g in per_game for r in g]
    turns_rows = [(f, t) for g in per_game for f, _, t in g]
    print(f"采集 {len(TRAIN_SEEDS)} 局、{len(rows)} 条记录，用时 {time.time()-t0:.0f}s", flush=True)

    X = [r[0] for r in rows]
    y_score = [float(r[1]) for r in rows]
    means, stds, coef, intercept = _solve_ridge(X, y_score, lam=30.0, squares=a.squares)

    # 简单验证：用前2000条测相关性（相邻步相关，仅参考）
    preds = [_predict(x, means, stds, coef, intercept, squares=a.squares) for x in X[:2000]]
    ys = y_score[:2000]
    mp, my = statistics.mean(preds), statistics.mean(ys)
    cov = sum((p - mp) * (v - my) for p, v in zip(preds, ys))
    corr = cov / ((sum((p - mp) ** 2 for p in preds) ** 0.5) * (sum((v - my) ** 2 for v in ys) ** 0.5) or 1.0)
    print(f"训练内相关性（前2000条，仅参考）: {corr:.3f}", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "mean": means, "std": stds, "coef": coef, "intercept": intercept,
        "squares": a.squares, "teacher": a.teacher,
        "train_games": len(TRAIN_SEEDS), "records": len(rows), "train_corr_first2000": round(corr, 3),
        "note": "岭回归，特征见 routes/features.py extract_features；标签=该步之后还能拿到的分数；squares=带平方项",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("权重已存", out, flush=True)


if __name__ == "__main__":
    main()
