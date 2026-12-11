# 多路探路实验（routes）

"快速模型多路探索"的一次实测：六个方向同时开跑，每路只改一个零件，
统一底座、统一新牌初筛、配对对比。结论见 `ANALYSIS_ROUTES.md`。

## 六路分别改什么

| 路线 | 改的零件 | 做法 |
|---|---|---|
| R1 连通性 | 打分表 | 加空格连通分量奖励（最大连通块、碎片数、单格孤岛罚） |
| R2 避险 | 搜索tree聚合 | 机会节点从纯平均改为平均 − λ×(平均−最差20%均值) |
| R3 海选保送 | 搜索海选 | beam 除打分前5外强制保送保命/通畅/星/退一步桶候选 |
| R4 重抽看生死 | 重抽决策 | 比较交卡前后的暴毙概率/引爆概率差，而非期望分差 |
| R5 打分去重 | 打分表 | 删桥/覆盖/阶梯/聚集/碎片等 1 步展望特征，只留结构量 |
| R6 自学价值 | 迭代方式 | S09 自下 200 局采数据，线性回归学"局面→后续得分"，1 步使用 |

对照组 C0 为不改任何零件的 2 步搜索底座。
**底座是弱浅层（约 345 分），不是 C 深算（约 1800 分）**，结论是原型级验证。

## 文件

- `features.py`：连通性统计、三种叶子打分、特征向量（训练/预测共用）。
- `policy.py`：统一搜索框架 + 路线配置表 `ROUTES` + 自学棋手。
- `worker.py`：子进程入口（一条路线跑一片牌）。
- `train_learned.py`：采数据 + 岭回归训练（`--teacher s09|c0 --squares`），权重存 `results/learned_weights*.json`。
- `run_routes.py`：`subprocess.Popen` 分片编排器，断点续跑，含种子完整性硬校验。
- `results/routes_screening.csv` / `routes_summary.json`：第一轮初筛成绩（含配对差）。
- `results/routes_deep3_screening.csv` / `deep4` / `deep5` / `deep6`：历轮深层验证
  （学习叶子确认、1 步幸存者移植，结论见 `ANALYSIS_DEEPER.md`）。
- `results/routes_deep_screening.csv` / `routes_deep_summary.json`：第二轮剂量扫描（12001–12100）。
- `results/raw_routes/`：每局原始记录（含终局棋面）。
- `ANALYSIS_ROUTES_DEEP.md`：第二轮结论（剂量曲线、空转验证、多智能体修正）。
- `death_mining/`：三个分身的并行报告（C 深算死因 / 浅层路线死因 / 代码审查）。

## 复现

```sh
python3 -m muse_ember_test.routes.train_learned
python3 -m muse_ember_test.routes.run_routes --smoke
python3 -m muse_ember_test.routes.run_routes
# 第二轮深化（剂量扫描，独立前缀隔离）:
python3 -m muse_ember_test.routes.train_learned --teacher c0 --squares --out muse_ember_test/routes/results/learned_weights_v2.json
python3 -m muse_ember_test.routes.run_routes --workers 8 --prefix deep2 --seed-start 12001 --seed-count 100 \
  --out-csv routes_deep_screening.csv --out-json routes_deep_summary.json \
  --routes "C0_对照组,R1c_连通0.5,R1d_连通1.0,R1e_连通1.5,R1f_连通3.2,D1_只罚死0.5,D2_只罚死1.0,D3_只罚死2.0,R3v2_保送出圈,R4_重抽看生死,R4b_生死0.10,R4c_生死0.25,R6v2_强老师平方"
```
