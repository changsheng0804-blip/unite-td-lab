# UNITE! — 游戏复刻、Agent 考场与自对弈 TD 学习

[English](README.md) · 一款手机拼图游戏 **UNITE!**（5×5 棋盘，数字 1→6 合并成星，
三星炸开 3×3，整局 3 次重抽）的逆向复刻。仓库分两部分：

- **第一部分：游戏本体**（`game/`）——规则、确定性模拟器、防泄漏考场。
  独立介绍见 [`game/README.zh-CN.md`](game/README.zh-CN.md)，
  完整规则见 [`game/MECHANICS.zh-CN.md`](game/MECHANICS.zh-CN.md)。
- **第二部分：研究实验**（`research/` 索引）——进化打法、侦察漏斗、
  C 深算确认与自对弈 TD 学习叶子的突破。见 [`research/README.zh-CN.md`](research/README.zh-CN.md)。

> **验证状态：** 游戏规则来自二进制逆向推测，**尚未**与真机对局逐手对照
> （见 MECHANICS 文首与 `datasets/golden_traces/README.md`）。
> 以下成绩都是这套复刻规则下的模拟器结果。

## 头号成果（学习叶子，`learned_leaf_exp/overnight_td/`）

纯 C 自对弈 TD(λ) + 对称 N-tuple 特征（800 万局自对弈 + 2 步搜索特化），
在 Python 引擎于完全没碰过的 1001–1100 盲测牌上（含 3 次重抽）：

| 选手 | 均分 | 中位数 | <600 崩盘 | 对 S03 配对 |
|---|---:|---:|---:|---|
| 手工冠军 S03（C 搜索期望值 3 步+4 步残局） | 2150.7 | 1847 | 16% | — |
| 学习叶子，同深度（Mode 2） | **3309.6** | 2516 | 5% | 66胜/33负/1平（+1159） |
| 学习叶子 + 4 步深搜（Mode 3） | **4194.4** | 3596 | 4% | 70胜/30负（+2044） |
| 学习叶子 Mode 3，毕业考 2001–2100 | 3438.7 | 2329 | 11% | 同牌 S03 为 2034.2 |

完整协议和逐局原始数据：`learned_leaf_exp/overnight_td/MORNING_REPORT.md`。
续作战役在 `learned_leaf_exp/v3_multistage/`（1600 万局预训 + 集成 + 5 步残局）——
**归档时它的权重还在训练，未进快照**（代码在，权重后补提交）。

## 仓库地图（两部分）

| 路径 | 内容 |
|---|---|
| `game/README*`、`game/MECHANICS*` | 第一部分：游戏独立介绍与完整规则（双语） |
| `CORE_MECHANICS.md`（根目录） | 旧路径跳转页，指向 `game/MECHANICS*` |
| `engine/` | 确定性模拟器（`core.py`）、极速模拟器、C 搜索期望值、基线策略、Agent 环境/MCP、审计 |
| `benchmark.py`、`play_cli.py`、`endgame_extractor.py` | 留出基准（95% 置信区间+配对差）、人机终端、残局题库提取 |
| `MCP.md`、`AI_ROADMAP.md`、`GEMINI.md` | 考场接入、分层评测路线图、证据规则 |
| `research/README*` | 第二部分索引（双语） |
| `evolution/` | 打分基因组进化实验室（26 个打分文件、存档、分叉点归因） |
| `muse_ember_test/` | 侦察漏斗全记录：参数扫描、102 方向大筛+复测+拆解、R3/R4 C 确认、错题集 |
| `learned_leaf_exp/` | **TD 学习叶子**：overnight_td（已完成冠军+训练器+评估数据）、v3_multistage（进行中）、run_mvp.py（早期监督学习失败版，保留作负结果） |
| `tradeoff_exp/` | 连通性消融（负结果，保留） |
| `datasets/`、`tests/`、`tools/` | 留出牌局与题库、单元测试、审计/真机回放工具 |

## 构建与快速开始

要求：Python 3.10+（引擎与运行脚本只用标准库）、C 编译器（推荐 clang）。
主要平台 macOS/Apple Silicon；Linux 用 `-O3` 同样能编
（加载器按文件名找 `.dylib`，保持文件名即可，ctypes 按路径加载）。

```sh
sh scripts/build.sh          # 从源码编译全部原生库
python3 -m unittest discover -s tests   # 36 个测试（需要 engine/libfast_sim.dylib）
```

复现头条结果（5 局，约 2 分钟；1001–1005 期望分数 4085 / 1105 / 5573 / 6229 / 7045）：

```sh
python3 learned_leaf_exp/overnight_td/run_overnight.py --eval-worker \
  --engine-kind TD \
  --model-path learned_leaf_exp/overnight_td/models/M3_C7_lam07_g99_notc_2plySP.bin \
  --gamma 0.99 --search-mode 2 --rerolls 3 --r1 60 --r2 90 --r3 130 \
  --seeds-json "[1001,1002,1003,1004,1005]" --out /tmp/td_check.jsonl
cat /tmp/td_check.jsonl
```

基线与其他实验：

```sh
python3 benchmark.py --suite basic --seeds 50 --seed-start 1001   # Tier-0 阶梯（带置信区间）
python3 -m muse_ember_test.explore.run_explore --smoke            # 侦察漏斗冒烟
python3 -m muse_ember_test.r4_experiment --stage stage1           # R4（先跑等价校验门）
```

## 给复现者的说明

- 二进制（`*.dylib`、训练器可执行文件）**不进仓库**，用 `scripts/build.sh` 编译；
  已完成 overnight 冠军的权重（`*.bin`）已提交，不用重训（约 8 核 3 小时）即可核对头条数字。
  中间过程的原始分片在 2026-12 清理中移除，汇总表（含配对统计）保留，原样可由各运行脚本重生成。
- 部分历史结果文件里有原机器的绝对路径（纯文本残留，不影响运行；代码按 `__file__` 定位）。
- 牌段规矩（见 `GEMINI.md`）：1–99 调参、1001+ 只许报告成绩、2001+ 毕业考、
  新实验用全新牌段（如 21001+）。1001–1100 已被多个实验用过，新的"未触碰"宣称请换新牌段。
- MCP 考场（`MCP.md`，Tier 2/3）需要裁判秘密盐（环境变量 `UNITE_SECRET_SALT`
  或 `--salt-file`）；**绝不要提交真实盐**。

## 许可证

MIT——见 `LICENSE`。
