# 真机对照 trace（待录制）

目的：验证 CORE_MECHANICS.md 是否符合真机。现有单测只能证明「代码符合文档」。

## 录制方法
1. 录屏真机玩 3–5 局，尽量覆盖：孤岛时重抽、6→星、三星爆炸、一次落子触发两组同时合并、填满最后一格的那一手。
2. 每一手记一行 JSON，写入 `trace_XX.jsonl`：
```json
{"piece": [3, 5], "place": ["C3", "D3"], "board_after": ["..3..", ".....", "..35.", ".....", "....."], "score_after": 0}
{"piece": [4], "reroll": true}
```
- `piece`：手牌（单块写 1 个数，双块按屏幕显示顺序写 2 个数）
- `place`：单块一个格位，双块按 `piece` 的顺序写两个格位；重抽写 `"reroll": true`
- `board_after`：结算动画结束后的盘面，五行从上到下，`.` 表示空位，`*` 表示星星
3. 运行 `python3 tools/replay_golden.py datasets/golden_traces/trace_01.jsonl`，逐手比对盘面和分数。第一处不一致就是需要修正的规则。
