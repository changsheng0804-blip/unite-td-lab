/* V4.1 冠军 Web Worker：4 权重集成（Hybrid31_ens4_gnorm），WASM 加载与搜索迁出主线程 */
"use strict";

const V41_FILES = [
  "V41_Score_g990_l70_s2_swa.bin",
  "V41_Score_g995_l70_s2_swa.bin",
  "V41_Score_g992_l75_s2_swa.bin",
  "V41_Surv_g992_l60_s2_swa.bin",
];
const V41_SCALES = [1.25, 0.625, 1.0, 8.33];

let modInst = null;
let readyPromise = null;
let gp = 0, tp = 0, o1 = 0, o2 = 0;

function postStatus(state, msg) {
  self.postMessage({ type: "status", state, msg: msg || "" });
}

async function ensureReady() {
  if (modInst) return modInst;
  if (!readyPromise) {
    postStatus("loading", "正在加载 V4.1 冠军权重…");
    readyPromise = (async () => {
      if (typeof createModule !== "function") {
        importScripts("wasm/tdv41.js");
      }
      if (typeof createModule !== "function") {
        throw new Error("WASM 模块未加载");
      }
      const [mod, ...bufs] = await Promise.all([
        createModule({ locateFile: f => "wasm/" + f }),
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
