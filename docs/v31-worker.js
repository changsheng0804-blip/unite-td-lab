/* V3.1 Web Worker：把 WASM 加载与 3~5-ply 搜索完全迁出主线程，避免深算版卡顿界面 */
"use strict";

const V31_FILES = [
  "S2_T1_V3_A2_g99_l70_2ply120k_final.bin",
  "S2_T2_V3_B2_g995_l70_2ply120k_best.bin",
  "S2_T3_V3_C1_g99_l75_2ply120k_final.bin",
  "S2_T4_V3_C2_g99_l75_2ply120k_best.bin",
];

let modInst = null;
let readyPromise = null;
let gp = 0, tp = 0, o1 = 0, o2 = 0;

function postStatus(state, msg) {
  self.postMessage({ type: "status", state, msg: msg || "" });
}

async function ensureReady() {
  if (modInst) return modInst;
  if (!readyPromise) {
    postStatus("loading", "正在加载 V3.1 权重…");
    readyPromise = (async () => {
      if (typeof createModule !== "function") {
        importScripts("wasm/tdv31.js");
      }
      if (typeof createModule !== "function") {
        throw new Error("WASM 模块未加载");
      }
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
      gp = mod._malloc(25);
      tp = mod._malloc(100);
      o1 = mod._malloc(4);
      o2 = mod._malloc(4);
      modInst = mod;
      postStatus("ready", "");
      return mod;
    })().catch(err => {
      readyPromise = null;
      postStatus("error", err && err.message ? err.message : "加载失败");
      throw err;
    });
  }
  return readyPromise;
}

self.onmessage = async ev => {
  const m = ev.data || {};
  if (m.cmd !== "select") return;
  try {
    const mod = await ensureReady();
    mod.HEAP8.set(m.grid, gp);
    mod.HEAP32.set(m.tags, tp >> 2);
    const res = mod._td_select_action_v31(
      gp, tp, m.nextTag, m.emptyCount,
      m.isDouble ? 1 : 0, m.num1, m.num2 || 0, m.rerollsLeft,
      m.searchMode, 0.992, 50.0, 80.0, 120.0, 9, o1, o2
    );
    let action;
    if (res === 2) {
      action = { kind: "reroll" };
    } else {
      const i1 = mod.HEAP32[o1 >> 2], i2 = mod.HEAP32[o2 >> 2];
      action = (res === 0 || !m.isDouble)
        ? { kind: "single", first: i1 }
        : { kind: "pair", first: i1, second: i2 };
    }
    self.postMessage({ type: "result", id: m.id, ok: true, action });
  } catch (err) {
    self.postMessage({ type: "result", id: m.id, ok: false, error: err && err.message ? err.message : String(err) });
  }
};
