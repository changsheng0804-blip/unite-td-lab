# 用 MCP 给 Agent 考试（Tier 2 / Tier 3）

Tier 1（裸模型）不接 MCP：只把盘面文字发给模型，让它回复一个动作。

## 为什么用 MCP
- 游戏在独立进程里运行，Agent 只能通过这条管道说话：碰不到引擎对象，看不到种子，也抽不到未来的牌。
- 裁判持有一把秘密盐。公开局号（1001…）经过盐转换才变成真正的种子，所以即使 Agent 读过本仓库的代码，也没法从前几张牌反推出整副牌。
- 每一步都写进裁判日志（JSONL），可以离线回放、复核分数。

## 工具
| 工具 | 作用 |
|---|---|
| start_game | 开始下一局（上一局没结束时不能跳过） |
| observe | 看盘面、手牌、分数、剩余重抽 |
| legal_actions | 列出合法动作 |
| preview | 试放一步：只看本手结算，看不到下一张牌；Tier 2 默认每回合限 3 次 |
| act | 正式落子或重抽：`C3`、`C3 D3`、`reroll` |
| memo_read / memo_write | 计划本（≤4000 字，跨局保留） |
| status | 进度和平均分 |

## 接入示例（Claude Code / Cursor / Gemini CLI 等 MCP 客户端）
```json
{
  "mcpServers": {
    "unite": {
      "command": "python3",
      "args": ["-m", "engine.mcp_server", "--tier", "2", "--seeds", "1001-1020", "--log", "runs/agentX.jsonl"],
      "cwd": "/Users/changsheng/AI工作区/反重力工作区/逆向测试区/unite_game",
      "env": {"UNITE_SECRET_SALT": "裁判自己保管的一串字符"}
    }
  }
}
```
- Tier 3（会写代码的 Agent）：把盐放进 Agent 读不到的文件，改用 `--salt-file`。不给盐时服务器拒绝以 Tier 3 启动。
- Tier 3 的 Agent 可以拿本仓库在开发局号（1–99）上自己练，但正式成绩只算 MCP 里打的局。

## 和基线比较
用同一把盐跑基线，发牌就完全一样：
```
UNITE_SECRET_SALT=同一把盐 python3 benchmark.py --suite full --seeds 20 --seed-start 1001
```

## 已知限制
- Tier 3 的 Agent 如果有整台机器的文件权限，就能改日志、读盐文件。正式考试应该让 MCP 服务器和日志运行在 Agent 碰不到的账户或机器上。
