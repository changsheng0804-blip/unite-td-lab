#!/bin/sh
# 编译 V3.1 C 内核为浏览器 WASM（在仓库根目录执行，需要 emcc 在 $PATH 或 $HOME/emsdk）
# 产物：docs/wasm/tdv31.js + tdv31.wasm（提交进仓库，Pages 直接发布）
set -e
cd "$(dirname "$0")/../.."
EMCC="${EMCC:-$(command -v emcc || echo "$HOME/emsdk/upstream/emscripten/emcc")}"
if [ ! -x "$EMCC" ]; then
  echo "error: emcc not found (set EMCC or install emsdk)" >&2
  exit 1
fi
mkdir -p docs/wasm
"$EMCC" -O3 -std=c11 -DTT_BITS=18 docs/wasm/tdv31_wrap.c -o docs/wasm/tdv31.js -lm \
  -sMODULARIZE=1 -sEXPORT_NAME=createModule -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=0 \
  -sEXPORTED_RUNTIME_METHODS='["HEAP8","HEAP32","HEAPU8"]' \
  -sEXPORTED_FUNCTIONS='["_td_init_tables","_td_load_weights_from_memory","_td_set_ensemble_count","_td_set_blend_mode","_td_set_prune_margins","_td_select_action_v31","_malloc","_free"]'
# V4.1 冠军引擎（td_v4_1.c 内部固定 TT_BITS=20，不传 -DTT_BITS；多一个 td_set_slot_scale 导出）
"$EMCC" -O3 -std=c11 docs/wasm/tdv41_wrap.c -o docs/wasm/tdv41.js -lm \
  -sMODULARIZE=1 -sEXPORT_NAME=createModule -sALLOW_MEMORY_GROWTH=1 -sFILESYSTEM=0 \
  -sEXPORTED_RUNTIME_METHODS='["HEAP8","HEAP32","HEAPU8"]' \
  -sEXPORTED_FUNCTIONS='["_td_init_tables","_td_load_weights_from_memory","_td_set_slot_scale","_td_set_ensemble_count","_td_set_blend_mode","_td_set_prune_margins","_td_select_action_v31","_malloc","_free"]'
echo "built docs/wasm/tdv31.js + tdv31.wasm and tdv41.js + tdv41.wasm"
