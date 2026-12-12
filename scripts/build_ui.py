#!/usr/bin/env python3
"""从单源模板 muse_ember_test/game_ui/ui_template.html 生成两套界面：
  - muse_ember_test/game_ui/index.html（本地研究服务版）
  - docs/index.html（GitHub Pages 纯静态版）

用法：
  python3 scripts/build_ui.py          # 重新生成两份 HTML
  python3 scripts/build_ui.py --check  # 校验两份 HTML 是否与模板同步
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "muse_ember_test/game_ui/ui_template.html"
LOCAL_OUT = ROOT / "muse_ember_test/game_ui/index.html"
STATIC_OUT = ROOT / "docs/index.html"

BATCH_HTML = """\
    <details id="batchDetails" style="display:none">
      <summary class="sec-title" style="margin:0">批量跑分统计</summary>
      <div class="row" style="flex-wrap:nowrap;margin-top:8px">
        <select id="batchPolicy"></select>
        <label>局数</label><input id="batchGames" type="number" value="20" min="1" max="200" style="width:52px">
        <label>起始种子</label><input id="batchSeed" type="number" value="30001" style="width:68px">
        <button id="batchBtn" class="secondary">开始跑分</button>
      </div>
      <canvas id="batchChart" width="640" height="170" style="height:52px;margin-top:6px;display:none"></canvas>
      <div class="hint" id="batchStats"></div>
    </details>"""

BATCH_JS = """\
if ($("batchBtn")) $("batchBtn").onclick = async () => {
  $("batchBtn").disabled = true;
  $("batchStats").textContent = "批量运行中，请稍候…";
  try {
    const d = await api("/api/batch", {policy: $("batchPolicy").value,
      games: Number($("batchGames").value), seed_start: Number($("batchSeed").value)});
    $("batchStats").innerHTML =
      `${d.policy}：${d.games} 局（种子 ${d.seed_start} 起）｜平均 <b>${d.mean}</b>｜中位 <b>${d.median}</b>｜最高 ${d.max}｜平均回合 ${d.avg_turns}｜平均星爆 ${d.avg_blasts}`;
    const cv = $("batchChart");
    cv.style.display = "block";
    const ctx = cv.getContext("2d");
    ctx.clearRect(0,0,cv.width,cv.height);
    const lo = Math.min(...d.scores), hi = Math.max(...d.scores, 1), BINS = 10;
    const bins = new Array(BINS).fill(0);
    d.scores.forEach(sc => { const idx = Math.min(BINS-1, Math.floor((sc-lo)/Math.max(hi-lo,1)*BINS)); bins[idx]++; });
    const bmax = Math.max(...bins, 1), bw = (cv.width-16) / BINS;
    bins.forEach((c,i) => {
      const h = (cv.height-30) * c / bmax;
      ctx.fillStyle = "#4da3ff";
      ctx.fillRect(8 + i*bw, cv.height-14-h, Math.max(1,bw-2), h);
    });
    const xMean = 8 + (cv.width-16) * (d.mean-lo)/Math.max(hi-lo,1);
    const xMed = 8 + (cv.width-16) * (d.median-lo)/Math.max(hi-lo,1);
    ctx.strokeStyle = "#ffd34d"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(xMean, 12); ctx.lineTo(xMean, cv.height-14); ctx.stroke();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(xMed, 12); ctx.lineTo(xMed, cv.height-14); ctx.stroke();
    ctx.fillStyle = "#9aa3b5"; ctx.font = "18px sans-serif";
    ctx.fillText("每根柱子是一个分数区间 · 金线=平均 白线=中位", 8, 20);
  } catch(e) { $("batchStats").textContent = "批量失败: " + e.message; }
  $("batchBtn").disabled = false;
};"""

STATIC_STATUS_HOOK = """\
window.onV31Status = (state, msg) => {
  const el = $("v31Status"); if (!el) return;
  el.textContent = state === "loading" ? (msg || "正在加载 AI 权重…")
    : state === "error" ? `AI 加载失败：${msg || "请重试"}` : "";
  el.style.color = state === "error" ? "#d70015" : "#0071e3";
};"""

VARIANTS = {
    LOCAL_OUT: {
        "HEADER_EXTRA": "",
        "BATCH_EXTRA": BATCH_HTML,
        "SCRIPTS_EXTRA": "",
        "STATUS_HOOK": "",
        "API_IMPL": (
            '  const r = await fetch(path, {method: body ? "POST" : "GET",\n'
            '    headers: {"Content-Type": "application/json"},\n'
            '    body: body ? JSON.stringify(body) : undefined});\n'
            '  const d = await r.json();'
        ),
        "BATCH_JS": BATCH_JS,
    },
    STATIC_OUT: {
        "HEADER_EXTRA": (
            '<span class="hint" title="纯浏览器静态版：数据只在本机浏览器，不上传服务器">静态版</span>\n'
            '  <span class="hint" id="v31Status" aria-live="polite" style="color:#0071e3"></span>'
        ),
        "BATCH_EXTRA": "<!-- 批量跑分只在本地研究版提供，静态展示版不含 -->",
        "SCRIPTS_EXTRA": '<script src="engine.js"></script>',
        "STATUS_HOOK": STATIC_STATUS_HOOK,
        "API_IMPL": '  const d = await window.localApi(path, body);  // 静态版：本地引擎（engine.js + Web Worker）代替服务端',
        "BATCH_JS": "",
    },
}


def render_variant(tpl: str, subs: dict[str, str]) -> str:
    out = tpl
    for key, val in subs.items():
        marker = f"<!--@@{key}@@-->"
        if marker not in out:
            raise RuntimeError(f"missing marker {marker} in {TEMPLATE}")
        out = out.replace(marker, val)
    return out


def main() -> int:
    check = "--check" in sys.argv[1:]
    tpl = TEMPLATE.read_text(encoding="utf-8")
    stale: list[Path] = []
    for path, subs in VARIANTS.items():
        rendered = render_variant(tpl, subs)
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != rendered:
                stale.append(path)
        else:
            path.write_text(rendered, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)} ({len(rendered)} bytes)")
    if check:
        if stale:
            print("OUT OF SYNC:", ", ".join(str(p.relative_to(ROOT)) for p in stale), file=sys.stderr)
            return 1
        print("UI outputs are in sync with template.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
