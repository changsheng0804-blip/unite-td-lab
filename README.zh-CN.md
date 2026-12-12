# UNITE! — 一个能直接玩的小游戏，和一个留给 AI 的难题

[English](README.md)

这个仓库讲的是一方小棋盘、一步步把 AI 练会的四个阶段：

1. **先从规则开始。** 只看眼前分的贪心下法，几十回合就死。
2. **手写规则，再进化。** 慢慢学会把相同数字聚成团、把星星留到对的时机（约 2150 分）。
3. **自对弈学习。** 不再照抄人写好的分数，让 AI 自己打几百万局、从真实结局里学判断力（同等搜索深度约 3309 分）。
4. **零重训微调。** 同一套学到的权重不重训，只调搜索深度、剪枝和换牌时机，冲到 **5052.9**（深算版、盲测牌）。

第四个阶段的 AI 现在就在浏览器里能看它下、也能自己跟它下同一方棋盘（链接见第一部分）。
**第一部分是一个能直接玩的游戏；第二部分是这个游戏撑起的研究课题。**
只用第一部分完全不需要看第二部分。

---

## 第一部分 — 玩游戏

一款 5×5 拼图游戏：每回合把发的方块（一个或两个）放进棋盘。
三个及以上相连的相同数字会自动合并升级（1→2→…→6→★）；
三个相连的星星会炸开 3×3 一片。每局有 3 次换牌机会，棋盘填满就结束。
完整规则：[`game/MECHANICS.zh-CN.md`](game/MECHANICS.zh-CN.md) ·
[English](game/MECHANICS.md) ·
游戏的独立介绍：[`game/README.zh-CN.md`](game/README.zh-CN.md)

**直接在浏览器里玩**（不用安装）：可视化测试台的静态版已经发布在
<https://changsheng0804-blip.github.io/unite-td-lab/> —— 手动下棋、候选比较，
还有 V3.1 冠军 AI 的自动演示（同一个 C 内核编译成 WebAssembly 在浏览器里跑；
批量评测仍在本地 Python 版里，见 [`muse_ember_test/game_ui/`](muse_ember_test/game_ui/README.md)）。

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

## 第二部分 — 执行与判断：这个游戏能教会 AI 什么、不能教会什么

[`research/README.zh-CN.md`](research/README.zh-CN.md) · [English](research/README.md)

先说边界：使用 AI 会失败在三个层面——不知道要什么、知道目标但长程执行做不到位、
做完了不知道好不好。第二部分只研究**中间那一层**（外加验证），不研究意图理解。

这个游戏练的正是这一层：它必须靠**全局规划**才能玩好——不能局部贪心，
不同阶段有不同方针（开局保灵活、中局往星收敛、残局先活命），
时时刻刻要在"按计划走"和"放弃计划保命"之间做取舍判断。
而今天的 AI 自己上场时恰恰相反——每步贪心、没有全局视野、长局执行漂移——死得很快。

第二部分测试五种从外部补上这份能力的办法：状态外包给程序、阶段方针写进打分、
往后多看几步交给搜索、架构师与执行者分工并记错题集，
以及最有效的那条：**让它从几百万局真实结局里学判断力**，而不是靠人写规则
（同等深度 Mode 2、盲测牌 1001–1100 下 3309.6 对手工冠军的 2150.7）。
后续世代沿同一评测协议：V3 深算版（Mode 4）4444.2，V3.1（对 V3 权重零重训的搜索优化）
深算版在同一盲测牌上 **5052.9**、毕业牌（2001–2100）上 **5023.8**。
可迁移的是方法，不是调好的数值——
而边界同样重要：意图、价值、规则变化，都不在这个实验室能教的范围里。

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
| `learned_leaf_exp/` | 自对弈 TD 学习叶子 + 续作 V3.1 冠军（浏览器演示的自动 AI） |
| `muse_ember_test/` | 侦察漏斗：大筛、剂量扫描、R3/R4 确认、错题集 |
| `evolution/` | 早期进化打分基因组 |
| `tradeoff_exp/` | 连通性消融（负结果，故意保留） |

## 说明

- 规则来自对原应用的逆向推测，尚未与真机对局逐手对照（见 `game/MECHANICS.zh-CN.md` 文首）。
- 牌局编号规矩：1–99 调参、1001+ 报成绩、2001+ 毕业考；新的"未触碰"宣称请换新牌段（如 31001+）。
- MIT 许可证，见 `LICENSE`。
