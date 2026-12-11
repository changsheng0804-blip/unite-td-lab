# UNITE! — 一个能直接玩的小游戏，和一个留给 AI 的难题

[English](README.md)

这个仓库分两部分。**第一部分是一个能直接玩的游戏。**
**第二部分是一个用这个游戏研究 AI 的课题。**
只用第一部分完全不需要看第二部分。

---

## 第一部分 — 玩游戏

一款 5×5 拼图游戏：每回合把发的方块（一个或两个）放进棋盘。
三个及以上相连的相同数字会自动合并升级（1→2→…→6→★）；
三个相连的星星会炸开 3×3 一片。每局有 3 次换牌机会，棋盘填满就结束。
完整规则：[`game/MECHANICS.zh-CN.md`](game/MECHANICS.zh-CN.md) ·
[English](game/MECHANICS.md) ·
游戏的独立介绍：[`game/README.zh-CN.md`](game/README.zh-CN.md)

**自己在终端里玩**（不用编译任何东西）：

```sh
python3 play_cli.py
# 输入格位即可：C3（放一个）、C3 D3（放两个）、reroll（换牌）
```

**在代码里玩**（游戏就是一个普通的 Python 库，拿来就能用）：

```python
from engine import RandomPolicy, UniteEngine

eng = UniteEngine(seed=42)          # 同一个编号，每次发牌都一样
pol = RandomPolicy(seed=0)          # 把这里换成你自己的玩家
while not eng.game_over:
    eng.step(pol.select_action(eng))
print(eng.score, eng.turn)          # 最终得分、存活回合
```

**让 AI 来玩**（纯文本进、纯文本出，不会泄漏引擎内部）：

```python
from engine import UniteEnv

env = UniteEnv(seed=42)
print(env.observe())                 # 棋盘 + 手牌 + 分数（文字版）
print(env.step(env.legal_actions()[0]))  # 返回一步一步的结算解说
```

给带工具的 Agent 还有 MCP 服务器
（`python3 -m engine.mcp_server --tier 2 --seeds 1001-1020`），见 `MCP.md`。
仓库里还内置了统计审计，能抓出"偷看下一张牌"的作弊行为。

## 第二部分 — 这个游戏对 AI 意味着什么

[`research/README.zh-CN.md`](research/README.zh-CN.md) · [English](research/README.md)

这个游戏不难，但它专门考一种 AI 很容易翻车的能力：
**往前规划，又不能把自己堵死。** 棋盘太小，每个计划都会占掉以后可能需要的空间。
我们用三种方式研究这个矛盾——让 AI 裸考（纯推理）、带草稿工具考（推理+验算）、
让 AI 赛前先写程序（策略设计）。主要发现：

- 一个**打了几百万局自对弈、自己学出眼光**的程序，在搜索深度相同的情况下
  大幅胜过手工规则的最好成绩（未见过的牌上 3309.6 对 2150.7，
  再加深搜索可达 4194.4）。从真实结局里学，比手工编打分公式强得多。
- 浅层看起来好的招数，到了深层经常**反转**——"合适的平衡点"
  会随能花多少算力而搬家。几个流传甚广的信念（比如"空地连成片更好"）
  被三个独立框架测下来证伪了。
- 公平地评测 AI，考场本身必须防作弊：隐藏的牌、密封的预演、按结果审计，
  这些都是仓库的一部分。

为什么这件事超出游戏本身：核心难点——**做决定时在"按计划走"和"留有回旋余地"之间取舍**——
和软件架构、日常规划里最难的判断是同一件事。
这个仓库是这个取舍问题的一个小而可复现的实验室。

## 编译与测试

```sh
sh scripts/build.sh                      # 编译 C 加速库（基础游玩可不编）
python3 -m unittest discover -s tests    # 36 个测试
```

需要 Python 3.10+，只用标准库。主要平台 macOS/Apple Silicon；
Linux 用 `-O3` 也能编（见 `scripts/build.sh`）。

## 仓库地图

| 路径 | 内容 |
|---|---|
| `game/` | **第一部分：** 游戏独立介绍 + 完整规则（双语） |
| `engine/`、`benchmark.py`、`play_cli.py`、`endgame_extractor.py`、`datasets/`、`tests/`、`tools/` | 模拟器、基线、基准、题库、测试 |
| `research/` | **第二部分：** 研究索引（双语） |
| `learned_leaf_exp/` | 自对弈 TD 学习叶子（头条成果）+ 续作 v3（归档时尚在训练） |
| `muse_ember_test/` | 侦察漏斗：大筛、剂量扫描、R3/R4 确认、错题集 |
| `evolution/` | 早期进化打分基因组 |
| `tradeoff_exp/` | 连通性消融（负结果，故意保留） |

## 说明

- 规则来自对原应用的逆向推测，尚未与真机对局逐手对照（见 `game/MECHANICS.zh-CN.md` 文首）。
- 牌局编号规矩：1–99 调参、1001+ 报成绩、2001+ 毕业考；新的"未触碰"宣称请换新牌段（如 31001+）。
- MIT 许可证，见 `LICENSE`。
