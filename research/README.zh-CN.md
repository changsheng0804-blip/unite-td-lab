# 第二部分 — 研究实验（建在第一部分之上）

[English](README.md) · 本部分以第一部分（`../game/` 的游戏）为前提。
这里的一切都不改变游戏规则，全部是在模拟器之上的策略研究。
先读 `../muse_ember_test/COLLABORATION.md`：它定死了分工
（架构师出方案 → 执行者跑批 → 成绩说了算）。

## 头号成果：自对弈 TD 学习叶子（`../learned_leaf_exp/`）

纯 C 自对弈 TD(λ) + 对称 N-tuple 特征，先下 800 万局自对弈，再用 2 步搜索自对弈特化。
学出的"打分表"（叶子）在**同一搜索骨架**里大幅胜过手工冠军
（1001–1100 盲测，带 3 次重抽）：

| 选手 | 均分 | 中位数 | <600 崩盘 |
|---|---:|---:|---:|
| 手工冠军 S03（C 搜索期望值） | 2150.7 | 1847 | 16% |
| 学习叶子，同深度（Mode 2） | **3309.6** | 2516 | 5% |
| 学习叶子 + 4 步深搜（Mode 3） | **4194.4** | 3596 | 4% |

细节、逐局原始数据和复现命令：`../learned_leaf_exp/overnight_td/MORNING_REPORT.md`。
`../learned_leaf_exp/v3_multistage/` 是续作战役（1600 万局预训 + 集成 + 5 步残局深搜）——
归档时它的权重还在训练中，故意没进快照（代码在，权重后补）。

## 漏斗：候选是怎么一层层往深走的

1. **侦察大筛**（便宜，几十路并行）：`../muse_ember_test/explore/`——
   102 个方向 ×100 局新牌，与对照配对；前名换新牌复测再拆解。
   结果：浅层只剩 4 个幸存者（X23 组合、对子权重 28、空格 48、中心 3.5）；
   第一轮 34 方向的前三名在复测里全部翻脸（赢家诅咒，被第二层拦下）。
   每条判定都记在 `../muse_ember_test/explore/ERROR_ATLAS.md`。
2. **剂量扫描 + 往深走**（`../muse_ember_test/routes/`）：
   在 2 步搜索骨架里一次只动一个零件、扫四档剂量，并派分身并行挖死因。
   结论：连通性加分在每个框架都失败（三重独立确认，包括 C 深度上的
   `../tradeoff_exp/`）；学习叶子确认有效（对弱叶子合并 +67±17，
   但对调好的手工叶子 −89，见 `../routes/ANALYSIS_DEEPER.md`）。
3. **真实深度确认**（`../muse_ember_test/r3_experiment.py`、`r4_experiment.py`）：
   把浅层幸存者移植到 C 引擎。R3 融合成立（上面的 S03 基线）；
   V1 移植（R4）**在 C 深度失败**——晋级变体 1816–1920 分，全部低于基线 2150.7。
   教训写在两份方案书第 7 节：平衡点随搜索深度搬家，
   浅层赢家必须在深层重新挣一遍。
4. **进化实验室**（`../evolution/`）：更早一代的手工/进化打分基因组（26 个文件）
   加分叉点归因，是漏斗后来解剖的那些打分表的来源层，属历史层。

## 阅读顺序

1. `../muse_ember_test/COLLABORATION.md`——分工、证据规则、侦察流程 v2
2. `../learned_leaf_exp/overnight_td/MORNING_REPORT.md`——TD 突破的完整报告
3. `../muse_ember_test/routes/ANALYSIS_DEEPER.md`——深一层的判决
4. `../muse_ember_test/explore/ANALYSIS_EXPLORE2.md` + `ERROR_ATLAS.md`——102 方向大筛
5. `../muse_ember_test/proposals/proposal_r3_hybrid_deep_search.md` 第 7 节与
   `proposal_r4_v1_port_to_c.md` 第 7 节——C 深度的确认（一次成功、一次失败）
