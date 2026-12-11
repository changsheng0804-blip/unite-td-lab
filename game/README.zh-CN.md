# 第一部分 — 游戏本体（UNITE! 复刻与考场）

[English](README.md) · **游戏本身的独立介绍。** 这一部分自包含，不依赖第二部分的研究实验
（`../research/`，它们是建在这个游戏之上的）。

## 游戏是什么

一款 5×5 拼图游戏（由 iOS 应用 `com.sning.unite` v1.3 逆向复刻，已去商业化）。
每回合把发的单块或双块放到空格上；三个及以上上下左右相连的同数字会自动合并升级，
沿 1→…→6→★ 链式反应；三个相连的星星会炸开 3×3 一片。每局 3 次重抽机会，
棋盘填满即结束。完整规则——发牌概率、`max(tag)` 落点规则、列优先结算顺序、
计分、星爆——见 [**MECHANICS.zh-CN.md**](MECHANICS.zh-CN.md)（英文：[MECHANICS.md](MECHANICS.md)）。

> 规则来自二进制逆向推测，尚未与真机对局逐手对照（见 MECHANICS 文首验证状态）。

## 怎么跑（在仓库根目录执行）

```sh
sh scripts/build.sh   # 编译搜索基线用的 C 加速库（基础游玩可不编）
python3 play_cli.py   # 终端人机对局（A1–E5 坐标）
python3 -m unittest discover -s tests   # 引擎测试套件
```

## 代码地图（游戏部分）

| 路径 | 内容 |
|---|---|
| `../engine/core.py` | 确定性模拟器：落子、合并、连锁、爆炸、计分 |
| `../engine/rng.py` | 计数器随机流——同一 seed 下所有选手拿到相同的牌 |
| `../engine/fast_sim.py`、`../engine/_fast_sim_c.c`、`../engine/c_search.py` | 极速扁平模拟器与 C 搜索期望值引擎（与 core.py 逐位等价，测试守着） |
| `../engine/policies.py`、`../engine/search.py` | Tier 0 基线阶梯：随机 → 贪心 → 启发式 → 搜索期望值 |
| `../engine/env.py`、`../engine/env_server.py`、`../engine/mcp_server.py` | 面向 Agent 的环境（Tier 1–3），见 `../MCP.md` |
| `../engine/audit.py` | 前瞻审计：用统计手段抓出偷看未来牌的 Agent |
| `../benchmark.py` | 留出集基准（1001 起，带 95% 置信区间与配对差） |
| `../datasets/` | 留出数据（1001–1200）、蒙特卡洛验证过的无种残局题库 |
| `../tools/replay_golden.py` | 真机 trace 回放（第一处不一致就是要修的规则） |
| `../tests/` | 引擎、二期、MCP、审计与 C 等价性测试 |

给人/Agent 看的坐标是 `A1`–`E5`（列 A–E、行 1–5，中心 `C3`）；双块用显式格位绑定
（`place_pair(first, second)`），每一步都返回因果流水（标签、落点、爆炸清格）。
