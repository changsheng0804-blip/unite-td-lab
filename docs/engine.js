/* 静态版本地引擎：规则与本地 Python 版一致（合并/星爆/发牌概率），接口形状与服务端对齐，
   界面代码不用改即可在浏览器里直接运行。策略含手工规则(局势健康)/贪心/随机；
   V3.1 神经策略将以 WASM 形式接入（见 README）。 */
(function () {
  "use strict";
  const COLS = "ABCDE";
  const idx2lab = i => COLS[i % 5] + (Math.floor(i / 5) + 1);
  const lab2idx = lab => COLS.indexOf(lab[0]) + (Number(lab[1]) - 1) * 5;
  const NB = [];
  for (let y = 0; y < 5; y++) for (let x = 0; x < 5; x++) {
    const a = [];
    [[x - 1, y], [x + 1, y], [x, y - 1], [x, y + 1]].forEach(([nx, ny]) => { if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) a.push(ny * 5 + nx); });
    NB.push(a);
  }
  const AREA = [];
  for (let y = 0; y < 5; y++) for (let x = 0; x < 5; x++) {
    const a = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) a.push(ny * 5 + nx);
    }
    AREA.push(a);
  }
  const COLMAJOR = [];
  for (let x = 0; x < 5; x++) for (let y = 0; y < 5; y++) COLMAJOR.push(y * 5 + x);

  let G = null;            // 当前对局状态
  let snapshots = [];      // 撤销栈
  let points = [[0, 0, ""]];
  let lastEvents = [], lastAnalysis = null;

  function hashTurnSeed(seed, turn, attempt) {
    // 计数器随机流：每手牌仅由 (seed, turn, attempt) 决定，重抽/孤岛不改变后续回合牌序
    let h = (seed | 0) ^ 0x9e3779b9;
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = (h ^ ((turn | 0) + 0x7f4a7c15)) | 0;
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    h = (h ^ Math.imul(attempt | 0, 0x27d4eb2d)) | 0;
    return (h ^ (h >>> 16)) >>> 0;
  }
  function mulberry32(state) {
    let s = state | 0;
    return function () {
      s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function hasAdjPair(g) {
    for (let i = 0; i < 25; i++) if (g[i] === 0) for (const n of NB[i]) if (n > i && g[n] === 0) return true;
    return false;
  }
  function adjPairCount(g) {
    let c = 0;
    for (let i = 0; i < 25; i++) if (g[i] === 0) for (const n of NB[i]) if (n > i && g[n] === 0) c++;
    return c;
  }
  function spawnPiece(st) {
    st.turnRerolls = st.turnRerolls || 0;
    const next = mulberry32(hashTurnSeed(st.seed, st.turn, st.turnRerolls));
    const r = Math.floor(next() * 3);
    const n1 = 1 + Math.floor(next() * 6);
    const rest = [1, 2, 3, 4, 5, 6].filter(v => v !== n1);
    const n2 = rest[Math.floor(next() * 5)];
    const direction = next() < 0.5 ? 0 : 1;
    if (!hasAdjPair(st.grid) || r === 0) return { kind: "single", num1: n1, num2: null, direction: 0 };
    return { kind: "double", num1: n1, num2: n2, direction };
  }
  function cloneState(st) {
    return {
      grid: st.grid.slice(), tags: st.tags.slice(), tagCounter: st.tagCounter,
      score: st.score, turn: st.turn, turnRerolls: st.turnRerolls,
      initialRerolls: st.initialRerolls, rerollsLeft: st.rerollsLeft, seed: st.seed,
      piece: st.piece ? { ...st.piece } : null, gameOver: st.gameOver,
      stats: { ...st.stats },
    };
  }
  function newGame(seed, rerolls) {
    const sd = (seed === null || seed === undefined || seed === "") ? (10000 + Math.floor(Math.random() * 90000)) : Number(seed);
    const initR = (rerolls === undefined || rerolls === null) ? 3 : Number(rerolls);
    G = {
      grid: new Array(25).fill(0), tags: new Array(25).fill(0), tagCounter: 100,
      score: 0, turn: 0, turnRerolls: 0, initialRerolls: initR, rerollsLeft: initR,
      seed: sd, piece: null, gameOver: false,
      stats: { totalMerges: 0, starMerges: 0, maxTile: 0, totalCellsPlaced: 0 },
    };
    G.piece = spawnPiece(G);
    snapshots = []; points = [[0, 0, ""]]; lastEvents = []; lastAnalysis = null;
  }
  function grid2d(g) { const out = []; for (let y = 0; y < 5; y++) out.push(g.slice(y * 5, y * 5 + 5)); return out; }

  // 在克隆状态上落子并结算，返回 {st, events, scoreDelta, blasts, cleared}；不生成下一手牌
  function applyPlacement(st, placements) {
    let grid = st.grid.slice(), tags = st.tags.slice(), tagCounter = st.tagCounter;
    let score = st.score, events = [];
    const placed = [];
    for (const p of placements) {
      tagCounter += 1;
      grid[p.idx] = p.num; tags[p.idx] = tagCounter;
      placed.push({ cell: idx2lab(p.idx), num: p.num, tag: tagCounter });
    }
    events.push({ type: "placed", cells: placed });
    let scoreDelta = 0, blasts = 0, cleared = 0;
    const totalMerges0 = st.stats.totalMerges, starMerges0 = st.stats.starMerges;
    let merges = 0, starMerges = 0, maxTile = st.stats.maxTile;
    for (const p of placements) maxTile = Math.max(maxTile, p.num);
    while (true) {
      let mergedAny = false;
      for (const start of COLMAJOR) {
        const src = grid[start];
        if (!src) continue;
        const group = [start], seen = new Set([start]);
        for (let h = 0; h < group.length; h++) for (const nb of NB[group[h]]) {
          if (!seen.has(nb) && grid[nb] === src) { seen.add(nb); group.push(nb); }
        }
        if (group.length < 3) continue;
        const count = group.length, delta = src * count;
        scoreDelta += delta;
        let target = group[0];
        for (const gi of group) if (tags[gi] > tags[target]) target = gi;
        merges += 1;
        for (const gi of group) if (gi !== target) { grid[gi] = 0; tags[gi] = 0; }
        if (src < 7) {
          tagCounter += 1;
          grid[target] = src + 1; tags[target] = tagCounter;
          maxTile = Math.max(maxTile, src + 1);
          events.push({ type: "merge", chain_step: merges, source_num: src, new_num: src + 1, cells: group.map(idx2lab), target: idx2lab(target), target_tag: tagCounter, score_delta: delta });
        } else {
          starMerges += 1; blasts += 1;
          const blastList = [];
          for (const b of AREA[target]) if (grid[b] !== 0) { blastList.push({ cell: idx2lab(b), num: grid[b] }); grid[b] = 0; tags[b] = 0; cleared += 1; }
          events.push({ type: "explosion", chain_step: merges, star_cells: group.map(idx2lab), center: idx2lab(target), blast_cleared: blastList, blast_cleared_count: blastList.length, total_removed_count: (count - 1) + blastList.length, score_delta: delta });
        }
        mergedAny = true;
        break;
      }
      if (!mergedAny) break;
    }
    const nst = cloneState(st);
    nst.grid = grid; nst.tags = tags; nst.tagCounter = tagCounter; nst.score = score + scoreDelta;
    nst.stats = { ...st.stats, totalMerges: totalMerges0 + merges, starMerges: starMerges0 + starMerges, maxTile, totalCellsPlaced: st.stats.totalCellsPlaced + placements.length };
    return { st: nst, events, scoreDelta, blasts, cleared };
  }

  function placementsOf(st) {
    const pc = st.piece, out = [];
    if (!pc) return out;
    const empties = [];
    for (let i = 0; i < 25; i++) if (st.grid[i] === 0) empties.push(i);
    if (pc.kind === "single") {
      for (const i of empties) out.push({ kind: "single", first: i, second: -1, nums: [pc.num1] });
    } else {
      for (const i of empties) for (const n of NB[i]) if (n > i && st.grid[n] === 0) {
        out.push({ kind: "pair", first: i, second: n, nums: [pc.num1, pc.num2] });
        out.push({ kind: "pair", first: n, second: i, nums: [pc.num2, pc.num1] });
      }
    }
    return out;
  }
  function orderedPlacements(act) {
    // act: {kind:"single",first} | {kind:"pair",first,second}，nums 按 first/second 对应当前手牌
    const pc = G.piece;
    if (act.kind === "single") return [{ idx: act.first, num: pc.num1 }];
    const raw = [{ idx: act.first, num: pc.num1 }, { idx: act.second, num: pc.num2 }];
    const fx = act.first % 5, fy = Math.floor(act.first / 5), sx = act.second % 5, sy = Math.floor(act.second / 5);
    if (fy === sy) raw.sort((a, b) => (a.idx % 5) - (b.idx % 5)); else raw.sort((a, b) => Math.floor(a.idx / 5) - Math.floor(b.idx / 5));
    return raw;
  }
  function validate(act) {
    if (!G || G.gameOver || !G.piece) return "游戏已结束或尚未开局";
    if (act.kind === "reroll") return G.rerollsLeft > 0 ? null : "重抽次数已用完";
    const cells = act.kind === "single" ? [act.first] : [act.first, act.second];
    for (const c of cells) if (G.grid[c] !== 0) return "格子已有数字";
    if (act.kind === "pair") {
      const ax = act.first % 5, ay = Math.floor(act.first / 5), bx = act.second % 5, by = Math.floor(act.second / 5);
      if (Math.abs(ax - bx) + Math.abs(ay - by) !== 1) return "双块必须放在上下或左右相邻的两个空格";
    }
    return null;
  }
  function parseAction(s) {
    s = String(s).trim();
    if (s === "reroll" || s === "reroll()") return { kind: "reroll" };
    const m2 = s.match(/place_pair\(([A-E][1-5]),\s*([A-E][1-5])\)/);
    if (m2) return { kind: "pair", first: lab2idx(m2[1]), second: lab2idx(m2[2]) };
    const m1 = s.match(/place\(([A-E][1-5])\)/);
    if (m1) return { kind: "single", first: lab2idx(m1[1]) };
    const labs = s.match(/[A-E][1-5]/g) || [];
    if (labs.length === 2) return { kind: "pair", first: lab2idx(labs[0]), second: lab2idx(labs[1]) };
    if (labs.length === 1) return { kind: "single", first: lab2idx(labs[0]) };
    throw new Error("无法识别的动作: " + s);
  }
  function fmtAction(act) {
    return act.kind === "reroll" ? "reroll()" : act.kind === "single" ? `place(${idx2lab(act.first)})` : `place_pair(${idx2lab(act.first)}, ${idx2lab(act.second)})`;
  }
  function doAction(act) {
    const err = validate(act);
    if (err) return { ok: false, error: err };
    snapshots.push(cloneState(G));
    lastEvents = [];
    if (act.kind === "reroll") {
      G.rerollsLeft -= 1; G.turnRerolls += 1; G.stats.rerollsUsed = (G.stats.rerollsUsed || 0) + 1;
      const old = { ...G.piece };
      G.piece = spawnPiece(G);
      lastEvents = [{ type: "reroll", old_piece: old, new_piece: { ...G.piece }, rerolls_left: G.rerollsLeft }];
      lastAnalysis = { reroll: true };
      return { ok: true };
    }
    const res = applyPlacement(G, orderedPlacements(act));
    // 保留 rngState（apply 不消耗随机数，clone 已带入）；stats 合并
    G.grid = res.st.grid; G.tags = res.st.tags; G.tagCounter = res.st.tagCounter;
    G.score = res.st.score; G.stats = res.st.stats;
    lastEvents = res.events.slice();
    G.turn += 1; G.turnRerolls = 0;
    if (!G.grid.includes(0)) { G.gameOver = true; G.piece = null; lastEvents.push({ type: "game_over", final_score: G.score, turns: G.turn }); }
    else {
      G.piece = spawnPiece(G);
      lastEvents.push({ type: "next_piece", piece: { ...G.piece } });
    }
    const kinds = [...new Set(lastEvents.filter(e => ["merge", "explosion", "reroll"].includes(e.type)).map(e => ({ merge: "M", explosion: "B", reroll: "R" }[e.type])))].join("");
    if (!points.length || points[points.length - 1][0] !== G.turn) points.push([G.turn, G.score, kinds]);
    lastAnalysis = null;
    return { ok: true };
  }

  // ---- 局势健康打分（移植自 engine/policies.py HeuristicAfterstatePolicy 的 _evaluate_board_health）----
  function healthOf(grid) {
    let empty = 0; const cells = [];
    for (let i = 0; i < 25; i++) if (grid[i] === 0) { empty++; cells.push(i); }
    if (empty === 0) return -100000;
    const adjEmpty = adjPairCount(grid);
    let score = empty * 38 + adjEmpty * 3.5;
    if (empty <= 6) score -= (7 - empty) * (7 - empty) * 22;
    let openSame = 0, deadSame = 0, bridges = 0, ladder = 0, frag = 0, tileVal = 0, centerG = 0, cluster = 0;
    const byVal = Array.from({ length: 8 }, () => []);
    for (let i = 0; i < 25; i++) {
      const v = grid[i], x = i % 5, y = Math.floor(i / 5);
      if (v === 0) {
        const cnt = {};
        for (const nb of NB[i]) if (grid[nb]) cnt[grid[nb]] = (cnt[grid[nb]] || 0) + 1;
        for (const nv in cnt) if (cnt[nv] >= 2) bridges += 1 + Number(nv) * 0.4;
        continue;
      }
      byVal[v].push([x, y]);
      tileVal += v * v * 2.5;
      const dc = Math.abs(x - 2) + Math.abs(y - 2);
      if (v >= 5) centerG += (4 - dc) * (v - 4) * 2;
      const nbs = NB[i];
      const emptyNb = nbs.filter(nb => grid[nb] === 0).length;
      let hasSame = false, hasLadder = false;
      for (const nb of nbs) {
        const nv = grid[nb];
        if (nv === 0) continue;
        if (nv === v) {
          hasSame = true;
          const forward = (nb % 5 > x) || (Math.floor(nb / 5) > y);
          if (forward) {
            const nbEmpty = emptyNb + NB[nb].filter(q => grid[q] === 0).length;
            if (nbEmpty > 0) openSame++; else deadSame++;
          }
        } else if (Math.abs(nv - v) === 1 && v < 7 && nv < 7) {
          hasLadder = true;
          const forward = (nb % 5 > x) || (Math.floor(nb / 5) > y);
          if (forward) ladder += 1 + Math.max(v, nv) * 0.7;
        }
      }
      if (!hasSame && !hasLadder) frag += 3 + (emptyNb === 0 ? 6 : 0);
      if (v === 7) {
        let occ = 0;
        for (const b of AREA[i]) if (grid[b] !== 0) occ++;
        score += (occ - 1) * 4.5;
      }
    }
    for (let v = 1; v <= 7; v++) {
      const pts = byVal[v];
      for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
        const d = Math.abs(pts[i][0] - pts[j][0]) + Math.abs(pts[i][1] - pts[j][1]);
        if (d <= 2) cluster += (3 - d) * (1.2 + v * 0.3);
      }
    }
    return score + openSame * 12 - deadSame * 6 + bridges * 9 + ladder * 5 + tileVal + centerG + cluster - frag;
  }
  function emptyOf(g) { let c = 0; for (const v of g) if (!v) c++; return c; }

  const POLICIES = {
    v41: "冠军 AI（练出来 · V4.1 深算版）",
    v31: "快手 AI（练出来 · V3.1 流畅版）",
    v31deep: "深算 AI（练出来 · V3.1 深算版）",
    heuristic: "照规则下（人写的规则）",
    greedy: "只看眼前（贪心规则）",
    random: "乱下（纯随机）",
  };
  // ---- V3.1 WASM 接入（优先走 Web Worker 不阻塞主线程；不可用时回退主线程）----
  const V31_FILES = [
    "S2_T1_V3_A2_g99_l70_2ply120k_final.bin",
    "S2_T2_V3_B2_g995_l70_2ply120k_best.bin",
    "S2_T3_V3_C1_g99_l75_2ply120k_final.bin",
    "S2_T4_V3_C2_g99_l75_2ply120k_best.bin",
  ];
  // ---- V4.1 冠军集成 Hybrid31_ens4_gnorm（val Mode4 5055.1）----
  const V41_FILES = [
    "V41_Score_g990_l70_s2_swa.bin",
    "V41_Score_g995_l70_s2_swa.bin",
    "V41_Score_g992_l75_s2_swa.bin",
    "V41_Surv_g992_l60_s2_swa.bin",
  ];
  const V41_SCALES = [1.25, 0.625, 1.0, 8.33];
  let v41Module = null, v41Ready = null;
  let v41Worker = null, v41WorkerFailed = false;
  let v31Module = null, v31Ready = null;
  let v31Worker = null, v31WorkerFailed = false, workerReqId = 0;
  const workerPending = new Map();
  function notifyV31(state, msg) {
    if (typeof window.onV31Status === "function") {
      try { window.onV31Status(state, msg || ""); } catch (e) {}
    }
  }
  function getV31Worker() {
    if (v31Worker) return v31Worker;
    if (v31WorkerFailed || typeof Worker !== "function") return null;
    if (typeof location !== "undefined" && location.protocol === "file:") { v31WorkerFailed = true; return null; }
    try {
      const w = new Worker("v31-worker.js");
      w.onmessage = ev => {
        const d = ev.data || {};
        if (d.type === "status") { notifyV31(d.state, d.msg); return; }
        if (d.type === "result") {
          const p = workerPending.get(d.id);
          if (!p) return;
          workerPending.delete(d.id);
          if (d.ok) p.resolve(d.action); else p.reject(new Error(d.error || "V3.1 推理失败"));
        }
      };
      w.onerror = () => {
        v31WorkerFailed = true;
        v31Worker = null;
        for (const p of workerPending.values()) p.reject(new Error("WORKER_FALLBACK"));
        workerPending.clear();
      };
      v31Worker = w;
      return w;
    } catch (e) {
      v31WorkerFailed = true;
      return null;
    }
  }
  function loadMainWasmScript() {
    if (typeof createModule === "function") return Promise.resolve();
    if (typeof document === "undefined") return Promise.reject(new Error("WASM 模块未加载"));
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "wasm/tdv31.js";
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("WASM 脚本加载失败"));
      document.head.appendChild(s);
    });
  }
  async function ensureV31() {
    if (v31Module) return v31Module;
    if (!v31Ready) {
      notifyV31("loading", "正在加载 V3.1 权重…");
      v31Ready = (async () => {
        await loadMainWasmScript();
        if (typeof createModule !== "function") throw new Error("WASM 模块未加载");
        const [mod, ...bufs] = await Promise.all([
          createModule({ locateFile: f => "wasm/" + f }),
          ...V31_FILES.map(async name => {
            const resp = await fetch("weights/" + name);
            if (!resp.ok) throw new Error(`权重下载失败(HTTP ${resp.status}): ${name}`);
            return new Uint8Array(await resp.arrayBuffer());
          }),
        ]);
        mod._td_init_tables();
        for (let i = 0; i < bufs.length; i++) {
          const buf = bufs[i];
          const ptr = mod._malloc(buf.byteLength);
          try {
            mod.HEAPU8.set(buf, ptr);
            const rc = mod._td_load_weights_from_memory(ptr, buf.byteLength, i);
            if (rc !== 0) throw new Error("权重加载失败(rc=" + rc + "): " + V31_FILES[i]);
          } finally {
            mod._free(ptr);
          }
        }
        mod._td_set_ensemble_count(V31_FILES.length);
        mod._td_set_blend_mode(0);
        mod._td_set_prune_margins(45.0, 35.0);
        v31Module = mod;
        notifyV31("ready", "");
        return mod;
      })().catch(err => {
        v31Ready = null;  // 失败后允许下次重试，不永久锁死
        notifyV31("error", err && err.message ? err.message : "加载失败");
        throw err;
      });
    }
    return v31Ready;
  }
  async function selectV31Main(snap, searchMode) {
    const mod = await ensureV31();
    const gp = mod._malloc(25), tp = mod._malloc(100), o1 = mod._malloc(4), o2 = mod._malloc(4);
    try {
      mod.HEAP8.set(snap.grid, gp);
      mod.HEAP32.set(snap.tags, tp >> 2);  // TypedArray.set 偏移按元素计，字节指针要右移两位
      const res = mod._td_select_action_v31(gp, tp, snap.nextTag, snap.emptyCount,
        snap.isDouble ? 1 : 0, snap.num1, snap.num2 || 0, snap.rerollsLeft,
        searchMode, 0.992, 50.0, 80.0, 120.0, 9, o1, o2);
      if (res === 2) return { kind: "reroll" };
      const i1 = mod.HEAP32[o1 >> 2], i2 = mod.HEAP32[o2 >> 2];
      if (res === 0 || !snap.isDouble) return { kind: "single", first: i1 };
      return { kind: "pair", first: i1, second: i2 };
    } finally { mod._free(gp); mod._free(tp); mod._free(o1); mod._free(o2); }
  }
  async function selectV31(searchMode) {
    const pc = G.piece;
    const snap = {
      grid: G.grid.slice(),
      tags: G.tags.slice(),
      nextTag: G.tagCounter + 1,
      emptyCount: emptyOf(G.grid),
      isDouble: pc.kind === "double",
      num1: pc.num1,
      num2: pc.num2 || 0,
      rerollsLeft: G.rerollsLeft,
    };
    const w = getV31Worker();
    if (w) {
      try {
        return await new Promise((resolve, reject) => {
          const id = ++workerReqId;
          workerPending.set(id, { resolve, reject });
          w.postMessage({ cmd: "select", id, ...snap, searchMode });
        });
      } catch (err) {
        if (err && err.message !== "WORKER_FALLBACK") throw err;
      }
    }
    return selectV31Main(snap, searchMode);
  }
  // ---- V4.1 冠军（独立 Worker/主线程回退；与 V3.1 共用 workerPending 与状态通知）----
  function getV41Worker() {
    if (v41Worker) return v41Worker;
    if (v41WorkerFailed || typeof Worker !== "function") return null;
    if (typeof location !== "undefined" && location.protocol === "file:") { v41WorkerFailed = true; return null; }
    try {
      const w = new Worker("v41-worker.js");
      w.onmessage = ev => {
        const d = ev.data || {};
        if (d.type === "status") { notifyV31(d.state, d.msg); return; }
        if (d.type === "result") {
          const p = workerPending.get(d.id);
          if (!p) return;
          workerPending.delete(d.id);
          if (d.ok) p.resolve(d.action); else p.reject(new Error(d.error || "V4.1 推理失败"));
        }
      };
      w.onerror = () => {
        v41WorkerFailed = true;
        v41Worker = null;
        for (const p of workerPending.values()) p.reject(new Error("WORKER_FALLBACK"));
        workerPending.clear();
      };
      v41Worker = w;
      return w;
    } catch (e) {
      v41WorkerFailed = true;
      return null;
    }
  }
  function loadMainWasmScript41() {
    // 两个 WASM 模块都导出全局 createModule：主线程回退时必须重新加载 v41 脚本并捕获工厂，不能复用已加载的 v31 工厂
    if (typeof document === "undefined") return Promise.reject(new Error("WASM 模块未加载"));
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "wasm/tdv41.js";
      s.onload = () => resolve(window.createModule);
      s.onerror = () => reject(new Error("WASM 脚本加载失败"));
      document.head.appendChild(s);
    });
  }
  async function ensureV41() {
    if (v41Module) return v41Module;
    if (!v41Ready) {
      notifyV31("loading", "正在加载 V4.1 冠军权重…");
      v41Ready = (async () => {
        const factory = await loadMainWasmScript41();
        if (typeof factory !== "function") throw new Error("WASM 模块未加载");
        const [mod, ...bufs] = await Promise.all([
          factory({ locateFile: f => "wasm/" + f }),
          ...V41_FILES.map(async name => {
            const resp = await fetch("weights/" + name);
            if (!resp.ok) throw new Error(`权重下载失败(HTTP ${resp.status}): ${name}`);
            return new Uint8Array(await resp.arrayBuffer());
          }),
        ]);
        mod._td_init_tables();
        for (let i = 0; i < bufs.length; i++) {
          const buf = bufs[i];
          const ptr = mod._malloc(buf.byteLength);
          try {
            mod.HEAPU8.set(buf, ptr);
            const rc = mod._td_load_weights_from_memory(ptr, buf.byteLength, i);
            if (rc !== 0) throw new Error("权重加载失败(rc=" + rc + "): " + V41_FILES[i]);
          } finally {
            mod._free(ptr);
          }
        }
        V41_SCALES.forEach((sc, i) => mod._td_set_slot_scale(i, sc));
        mod._td_set_ensemble_count(V41_FILES.length);
        mod._td_set_blend_mode(0);
        mod._td_set_prune_margins(45.0, 35.0);
        v41Module = mod;
        notifyV31("ready", "");
        return mod;
      })().catch(err => {
        v41Ready = null;
        notifyV31("error", err && err.message ? err.message : "加载失败");
        throw err;
      });
    }
    return v41Ready;
  }
  async function selectV41Main(snap, searchMode) {
    const mod = await ensureV41();
    const gp = mod._malloc(25), tp = mod._malloc(100), o1 = mod._malloc(4), o2 = mod._malloc(4);
    try {
      mod.HEAP8.set(snap.grid, gp);
      mod.HEAP32.set(snap.tags, tp >> 2);
      const res = mod._td_select_action_v31(gp, tp, snap.nextTag, snap.emptyCount,
        snap.isDouble ? 1 : 0, snap.num1, snap.num2 || 0, snap.rerollsLeft,
        searchMode, 0.992, 50.0, 80.0, 120.0, 9, o1, o2);
      if (res === 2) return { kind: "reroll" };
      const i1 = mod.HEAP32[o1 >> 2], i2 = mod.HEAP32[o2 >> 2];
      if (res === 0 || !snap.isDouble) return { kind: "single", first: i1 };
      return { kind: "pair", first: i1, second: i2 };
    } finally { mod._free(gp); mod._free(tp); mod._free(o1); mod._free(o2); }
  }
  async function selectV41(searchMode) {
    const pc = G.piece;
    const snap = {
      grid: G.grid.slice(),
      tags: G.tags.slice(),
      nextTag: G.tagCounter + 1,
      emptyCount: emptyOf(G.grid),
      isDouble: pc.kind === "double",
      num1: pc.num1,
      num2: pc.num2 || 0,
      rerollsLeft: G.rerollsLeft,
    };
    const w = getV41Worker();
    if (w) {
      try {
        return await new Promise((resolve, reject) => {
          const id = ++workerReqId;
          workerPending.set(id, { resolve, reject });
          w.postMessage({ cmd: "select", id, ...snap, searchMode });
        });
      } catch (err) {
        if (err && err.message !== "WORKER_FALLBACK") throw err;
      }
    }
    return selectV41Main(snap, searchMode);
  }
  function simOf(act) {
    const pls = orderedPlacements(act);
    return applyPlacement(G, pls);
  }
  function selectPolicy(key) {
    const acts = placementsOf(G);
    if (!acts.length) return null;
    if (key === "random") return acts[Math.floor(Math.random() * acts.length)];
    if (key === "greedy") {
      let best = acts[0], bk = null;
      for (const a of acts) {
        const r = simOf(a), ea = emptyOf(r.st.grid);
        const dc = Math.abs((a.first % 5) - 2) + Math.abs(Math.floor(a.first / 5) - 2);
        const k = [r.scoreDelta, ea, -dc];
        if (!bk || k[0] > bk[0] || (k[0] === bk[0] && (k[1] > bk[1] || (k[1] === bk[1] && k[2] > bk[2])))) { bk = k; best = a; }
      }
      return best;
    }
    // heuristic（含策略性重抽，移植自 HeuristicAfterstatePolicy）
    let best = acts[0], bestVal = -Infinity, bestSim = null, bestDelta = 0;
    for (const a of acts) {
      const r = simOf(a);
      const val = healthOf(r.st.grid) + r.scoreDelta * 6;
      if (val > bestVal) { bestVal = val; best = a; bestSim = r; bestDelta = r.scoreDelta; }
    }
    if (G.rerollsLeft > 0 && bestSim) {
      const emptyNow = emptyOf(G.grid), emptyAfter = emptyOf(bestSim.st.grid);
      const doReroll =
        (emptyAfter <= 2 && bestDelta === 0) ||
        (emptyNow <= 6 && bestDelta === 0 && hasAdjPair(G.grid)) ||
        (G.piece.kind === "double" && emptyNow <= 8 && bestDelta === 0 && (healthOf(G.grid) - bestVal) > 65);
      if (emptyNow < 11 && !(bestDelta > 0 && emptyAfter >= 5) && doReroll) return { kind: "reroll" };
    }
    return best;
  }

  function publicState() {
    if (!G) return { ok: false, error: "尚未开局" };
    const legal = placementsOf(G).map(fmtAction);
    if (G.piece && G.rerollsLeft > 0) legal.push("reroll()");
    return {
      ok: true,
      state: {
        seed: G.seed, initial_rerolls: G.initialRerolls ?? 3, turn: G.turn, turn_rerolls: G.turnRerolls,
        score: G.score, rerolls_left: G.rerollsLeft, game_over: G.gameOver,
        grid: grid2d(G.grid), current_piece: G.piece ? { kind: G.piece.kind, num1: G.piece.num1, num2: G.piece.num2, direction: G.piece.direction || 0 } : null,
        empty_count: emptyOf(G.grid), adjacent_empty_pairs: adjPairCount(G.grid),
        stats: {
          turns: G.turn, rerolls_used: G.stats.rerollsUsed || 0, rerolls_left: G.rerollsLeft,
          total_cells_placed: G.stats.totalCellsPlaced || 0, total_merges: G.stats.totalMerges || 0,
          star_merges: G.stats.starMerges || 0, max_tile_reached: G.stats.maxTile || 0,
        },
      },
      legal, trace: "", events: lastEvents, analysis: lastAnalysis,
      points, policies: POLICIES, batch_policies: [],
    };
  }
  function candidates() {
    const acts = placementsOf(G);
    const rows = [];
    for (const a of acts) {
      const r = simOf(a);
      const key = r.st.grid.join(",") + "|" + r.scoreDelta;
      rows.push({
        action: fmtAction(a), delta: r.scoreDelta, blasts: r.blasts,
        empty_after: emptyOf(r.st.grid), stars_after: r.st.grid.filter(v => v === 7).length,
        outlook: null, score: healthOf(r.st.grid) + r.scoreDelta * 6, _key: key,
      });
    }
    rows.sort((x, y) => y.score - x.score);
    const bestDelta = rows.reduce((m, r) => Math.max(m, r.delta || 0), 0);
    const seen = new Set(), out = [];
    for (const r of rows) { if (!seen.has(r._key)) { seen.add(r._key); out.push(r); } if (out.length >= 6) break; }
    return { list: out.map(({ _key, ...rest }) => rest), bestDelta };
  }

  async function candidatesWithPick() {
    if (!G || !G.piece) return { list: [], reroll: false, bestDelta: null };
    const snapTurn = G.turn, snapRerolls = G.turnRerolls, snapSeed = G.seed;
    const { list, bestDelta } = candidates();
    let pick = null, reroll = false;
    try {
      const sel = await selectV31(2);
      // 若 Worker 推理期间盘面已变（玩家抢先落子或重抽），忽略过时推荐
      if (!G || G.turn !== snapTurn || G.turnRerolls !== snapRerolls || G.seed !== snapSeed) {
        return { list: [], reroll: false, bestDelta: null };
      }
      if (sel.kind === "reroll") reroll = true; else pick = fmtAction(sel);
    } catch (e) { /* WASM 不可用时无标记，界面回退到第一名 */ }
    let found = false;
    for (const c of list) { c.v31_pick = c.action === pick; if (c.v31_pick) found = true; }
    if (pick && !found) {
      const acts = placementsOf(G).filter(a => fmtAction(a) === pick);
      if (acts.length) {
        const r = simOf(acts[0]);
        list.push({ action: pick, delta: r.scoreDelta, blasts: r.blasts, empty_after: emptyOf(r.st.grid), stars_after: r.st.grid.filter(v => v === 7).length, outlook: null, score: 0, v31_pick: true });
        found = true;
      }
    }
    if (found) list.sort((a, b) => (b.v31_pick ? 1 : 0) - (a.v31_pick ? 1 : 0));
    return { list, reroll, bestDelta };
  }

  window.localApi = async function (path, body) {
    body = body || {};
    if (path === "/api/state") { if (!G) newGame(1001, 3); return publicState(); }
    if (path === "/api/new") {
      newGame(body.seed === undefined ? null : body.seed, body.rerolls);
      return publicState();
    }
    if (!G) return { ok: false, error: "尚未开局" };
    if (path === "/api/action") {
      const act = parseAction(body.action);
      const r = doAction(act);
      return r.ok ? publicState() : { ok: false, error: r.error };
    }
    async function pick(key) {
      let sel = null;
      try {
        if (key === "v41") sel = await selectV41(4);
        else if (key === "v31") sel = await selectV31(2);
        else if (key === "v31deep") sel = await selectV31(4);
        else sel = selectPolicy(key in POLICIES ? key : "heuristic");
      } catch (e) { return { error: "AI 加载失败: " + e.message }; }
      if (sel && validate(sel)) sel = selectPolicy("heuristic");  // 兜底：非法动作换手工规则
      return sel;
    }
    if (path === "/api/step") {
      const snapTurn = G.turn, snapRerolls = G.turnRerolls, snapSeed = G.seed;
      const sel = await pick(body.policy);
      if (!G || G.turn !== snapTurn || G.turnRerolls !== snapRerolls || G.seed !== snapSeed) {
        return { ok: false, error: "盘面已变化，跳过过时步" };
      }
      if (sel && sel.error) return { ok: false, error: sel.error };
      if (!sel) return { ok: false, error: "无合法动作" };
      const r = doAction(sel);
      return r.ok ? publicState() : { ok: false, error: r.error };
    }
    if (path === "/api/autoplay") {
      const n = Math.min(Number(body.steps || 20), 500);
      for (let i = 0; i < n && !G.gameOver; i++) { const sel = await pick(body.policy); if (!sel || sel.error || !doAction(sel).ok) break; }
      return publicState();
    }
    if (path === "/api/undo") {
      if (snapshots.length) {
        G = snapshots.pop();
        while (points.length > 1 && points[points.length - 1][0] > G.turn) points.pop();
        lastEvents = []; lastAnalysis = null;
      }
      return publicState();
    }
    if (path === "/api/preview") {
      const act = parseAction(body.action);
      if (act.kind === "reroll") return { ok: false, error: "重抽不能预览" };
      const err = validate(act);
      if (err) return { ok: true, action_ok: false, error_message: err, score_delta: 0, events: [], grid: grid2d(G.grid), outlook: null };
      const r = simOf(act);
      return { ok: true, action_ok: true, error_message: "", score_delta: r.scoreDelta, events: r.events, grid: grid2d(r.st.grid), outlook: null };
    }
    if (path === "/api/candidates") { const r = await candidatesWithPick(); return { ok: true, candidates: r.list, v31_reroll: r.reroll, best_delta: r.bestDelta }; }
    if (path === "/api/deep-compare") return { ok: true, candidates: [] };
    return { ok: false, error: "not found: " + path };
  };
})();
