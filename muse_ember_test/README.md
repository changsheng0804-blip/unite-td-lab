# Muse Ember 测试文件夹

独立实验区：验证"高推理模型出方案 → 快速模型批量执行 → 再分析"的分工流程。
这里**不改动原项目任何文件**，只引用 `engine/` 做模拟，
所有产出都写在本文件夹内。

## 角色分工（这次实验的实际演绎）

- **代码（棋手）**：`variants.py` 里的打分程序，真正下棋的一方。60 个方案
  本质是 60 套不同权重的打分标准，代码自己互打几千局，没有大模型在场。
- **快速模型（我）**：生成方案 → 批量跑初筛 → 汇总成绩 → 挑出前五名和
  典型死因 → 写分析。
- **高推理模型（本次缺位，我自己兼任了复核）**：定方向、判断死因、
  决定下一轮往哪改。正式流程里这一步应由独立的强推理模型接管。

## 和高推理模型（Gemini）的合作

先读 **`COLLABORATION.md`**：分工、流程、方案怎么写、报告怎么看，
文末附可直接粘贴的启动提示词。架构师的方案文件按
`proposals/PROPOSAL_TEMPLATE.md` 填写，存进 `proposals/`。

## 文件

- `COLLABORATION.md`：合作总说明（给 Gemini 和人看）。
- `proposals/PROPOSAL_TEMPLATE.md`：方案文件模板。
- `variants.py`：方案库。第一轮 48 个（`build_variants`），
  第二轮 12 个带"新星落点"判罚的（`build_gen2`）。
- `run_experiment.py`：第一轮。48 方案 × 60 局初筛（牌号 5001–5060），
  前 5 名换 100 局新牌（1001–1100，项目主线留出集）复测；
  复测冠军最惨的 3 盘棋面自动存进 `results/champion_worst_boards.md`，
  并自动生成一份事实草稿 `results/auto_analysis.md`。
- `run_gen2.py`：第二轮，同样先初筛再复测前 3 名。
- `results/`：`screening.csv`、`finalists.csv`、`gen2_*.csv` 两轮成绩表，
  `summary.json`、`gen2_summary.json` 完整数据，`champion_worst_boards.md` 冠军死棋面。
- `ANALYSIS.md`：我的判断与结论（大白话版）。

## 复现命令

```sh
python3 -m muse_ember_test.run_experiment --smoke   # 2个方案×5局，1秒冒烟
python3 -m muse_ember_test.run_experiment           # 第一轮正式跑（约15秒）
python3 -m muse_ember_test.run_gen2                 # 第二轮（约5秒）
```

## 多路探路实验（routes/）

六个方向并行侦察（每路只改一个零件）+ 剂量扫描深化 + 三分身死因挖掘，
结论与新流程已固化：见 `routes/README.md`、`routes/ANALYSIS_ROUTES_DEEP.md`、
`COLLABORATION.md` 第八节（侦察阶段标准流程 v2）。

## 可视化测试台（game_ui/）

网页棋盘 + 手动落子 + 策略自动播放 + 批量跑分，启动见 `game_ui/README.md`。

## 侦察层大筛（explore/）

35 个方向并发初筛 + 前名换新牌复测，排除明显错误方向并建错题集：
见 `explore/README.md`、`explore/ANALYSIS_EXPLORE.md`、`explore/ERROR_ATLAS.md`。

## 一句话结果

调权重这条路在"只看一步"的打法上已到头（约 240–280 分，名次多在运气范围）；
所有方案的共同死因是星星散开滞留（死时约 3 颗），单步判罚治不了，
需要多步铺垫——详见 `ANALYSIS.md`。
