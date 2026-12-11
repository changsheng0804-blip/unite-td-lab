# 侦察层（explore）：几十方向并发初筛

漏斗第一层：35 条路线（1 对照 + 34 方向：参数 8 / 结构 12 / 重抽 8 / 组合 6），
统一底座（1 步打法 S09）、统一新牌、配对对比，只求排除明显错误方向。
第二层复测把第一层前名换新牌再验，拦假冠军。结论见 `ANALYSIS_EXPLORE.md`，
逐条判定见 `ERROR_ATLAS.md`（错题集）。

## 文件

- `directions.py`：方向表（底座 + 每方向的单点改动）。
- `worker.py`：子进程入口（一个方向跑一片牌）。
- `run_explore.py`：Popen 分片编排，含种子完整性校验与配对标准误。
- `results/ex1_screening.csv` / `ex1_summary.json`：第一层（13001–13040，40 局/方向）。
- `results/ex2_screening.csv` / `ex2_summary.json`：第二层复测（14001–14100，100 局/方向）。
- `results/ex3_screening.csv` / `ex4_screening.csv` / `ex5_screening.csv`：大筛第二轮
  （102 方向×100 局 15001–15100、幸存者复测 16001–16100、X23 拆解 17001–17100）。
- `ANALYSIS_EXPLORE2.md`：第二轮结论（幸存者、学习叶子确认、死因修正）。
- `results/raw_explore/`：每局原始记录。
- 新结构特征实现在上层 `../variants.py` 的 `_score`（conn/fuel/clutter/star_cluster，默认关）。

## 复现

```sh
python3 -m muse_ember_test.explore.run_explore --smoke
python3 -m muse_ember_test.explore.run_explore
python3 -m muse_ember_test.explore.run_explore --prefix ex2 --seed-start 14001 --seed-count 100 \
  --directions "BASE_S09,D06_空格轻+燃料,B10_六贴星强,D03_星簇+六贴星,B05_燃料外圈,A06_孤高块重罚"
# 大筛第二轮（102 方向）:
python3 -m muse_ember_test.explore.run_explore --workers 8 --prefix ex3 --seed-start 15001 --seed-count 100
```
