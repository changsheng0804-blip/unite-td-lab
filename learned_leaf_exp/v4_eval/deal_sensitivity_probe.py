"""第二探针（配合 node_uncertainty_probe.py 的缓存状态）：发牌波动能否预示后悔值？

对每状态前 3 落点 × 8 条 CRN 发牌续打（Mode0），记录每动作跨发牌存活步数的标准差/极差，
与「最优动作均值 − 第 1 名动作均值」的后悔值算 Spearman 相关。
运行：python3 learned_leaf_exp/v4_eval/deal_sensitivity_probe.py（需先跑 node_uncertainty_probe 生成缓存）
"""
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from node_uncertainty_probe import rollout, spearman  # noqa: E402
import pickle  # noqa: E402

states = pickle.load(open("/tmp/node_states.pkl", "rb"))
res = []
for si, (seed, turn, snap, best1, rows, grp) in enumerate(states):
    top = rows[:3]
    if len(top) < 2:
        continue
    per_action = []
    for a in top:
        outs = []
        for rep in range(8):
            rng = random.Random(55000 + si * 100 + rep)
            deal_us = [(rng.random(), rng.random(), rng.random()) for _ in range(200)]
            outs.append(rollout(snap, snap.piece, a, deal_us)[0])
        per_action.append(outs)
    means = [st.mean(o) for o in per_action]
    regret = max(means) - means[0]
    deal_std = st.pstdev(per_action[0]) if len(per_action[0]) > 1 else 0
    deal_range = st.mean(max(o) - min(o) for o in zip(*per_action))
    res.append((grp, best1, regret, deal_std, deal_range, top[0][0] - top[1][0]))
reg = [r[2] for r in res]
print(f"n={len(res)} spearman(deal_std,regret)={spearman([r[3] for r in res], reg):.2f} "
      f"spearman(deal_range,regret)={spearman([r[4] for r in res], reg):.2f} "
      f"spearman(gap12,regret)={spearman([r[5] for r in res], reg):.2f}")
for name, cond in [("noMerge", lambda r: r[0] == 0), ("hasMerge", lambda r: r[0] == 1)]:
    sub = [r for r in res if cond(r)]
    print(f"{name}: n={len(sub)} regret均值={st.mean([r[2] for r in sub]):.1f} deal_std均值={st.mean([r[3] for r in sub]):.1f}")
