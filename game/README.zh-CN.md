# 游戏本体 — 可以单独拿出来玩

[English](README.md) · 完整规则：[MECHANICS.zh-CN.md](MECHANICS.zh-CN.md)
（[English](MECHANICS.md)）。这一部分是自包含的：
不用看第二部分的研究实验（在 `../research/`），也能玩、用代码接、做基准测试。

## 一段话讲清这个游戏

5×5 棋盘上放开发下来的方块——有时一个，更多时候是两个不同的数字。
三个及以上上下左右相连的相同数字会自动合并升级（1→2→3→4→5→6→★），
腾出空间并按"数字×个数"得分；三个相连的星星会炸开周围 3×3 一片
（被炸的杂块不计分，也不会连环引爆）。发牌是随机的：1/3 单块、
2/3 双块（两数不同）；如果所有空格互不相邻，则强制发单块，
所以永远不会出现"有空格却没地方放牌"的僵局。每局 3 次换牌机会；
结算后棋盘填满即结束。坐标是 `A1`–`E5`（列 A–E、行 1–5，中心 `C3`）。

## 三种用法

### 1. 自己玩（终端，不用编译）

```sh
python3 play_cli.py --seed 42
# C3        把单块放到 C3
# C3 D3     放两个块（第一个数字 → 第一个格子）
# reroll    换掉当前手牌（每局 3 次）
# help/quit
```

### 2. 在代码里用（普通 Python 库）

```python
from engine import RandomPolicy, UniteEngine

eng = UniteEngine(seed=42)       # 同一个编号，每次发牌都一样，可复现
policy = RandomPolicy(seed=0)    # 换成你自己的玩家即可
while not eng.game_over:
    result = eng.step(policy.select_action(eng))
    # result.events 会逐步解说这次的合并/连锁/爆炸
print(eng.score, eng.turn, eng.stats.to_dict())
```

常用部件：`eng.legal_actions()`（所有合法走法）、
`eng.preview_action(a)`（在密封副本上试放一步，不泄漏未来牌）、
`eng.clone()`、`render_observation(eng, last_result)`（文字棋盘），
以及现成的玩家梯子（`engine.policies` / `engine.search`：
随机 → 贪心 → 启发式 → 搜索期望值）。

### 3. 交给 AI 玩

纯文本接口（AI 看不到引擎对象、种子和未来牌）：

```python
from engine import UniteEnv

env = UniteEnv(seed=42, preview_budget_per_turn=3)
print(env.observe())                      # 棋盘 + 手牌 + 分数 + 剩余重抽（文字）
print(env.preview("C3"))                  # 在密封副本上试放一步
print(env.step("C3 D3"))                  # 正式落子，回复里有逐步解说
print(env.step("reroll"))                 # 或换牌
```

给带工具的 Agent（Claude Code、Cursor、Gemini CLI 等）还有 MCP 服务器
（`python3 -m engine.mcp_server --tier 2 --seeds 1001-1020`，配置示例见 `../MCP.md`），
以及给会写代码的 Agent 用的独立进程管道（`engine/env_server.py`）。
走错的招式会被明确拒绝并说明原因，不会直接判负。

## 给玩家打分（基准测试）

```sh
python3 benchmark.py --suite basic --seeds 50 --seed-start 1001
# 留出牌段，每位选手的均分 ±95% 置信区间、中位数，以及相邻选手的配对差
```

更高层级和防作弊审计见 `../MCP.md` 和 `../AI_ROADMAP.md`。
残局题库（无种子、答案经验证）在 `../datasets/endgame_puzzles.json`，
用 `play_cli.py --puzzle` 可以直接加载来玩。
