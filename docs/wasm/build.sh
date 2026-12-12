#!/bin/sh
# 编译 V3.1 C 内核为浏览器 WASM（在仓库根目录执行，需要 emcc 在 $PATH）
# 产物：docs/wasm/tdv31.js + tdv31.wasm（提交进仓库，Pages 直接发布）
set -e
cd "$(dirname "$0")/../.."
mkdir -p docs/wasm
emcc -O2 -std=c11 docs/wasm/tdv31_wrap.c -o docs/wasm/tdv31.js -lm \
  -sMODULARIZE=1 -sEXPORT_NAME=createModule -sALLOW_MEMORY_GROWTH=1 \
  -sEXPORTED_RUNTIME_METHODS='["HEAP8","HEAP32","HEAPU8"]' -sEXPORTED_FUNCTIONS='["_td_init_tables","_td_load_weights_slot","_td_load_weights_from_memory","_td_set_ensemble_count","_td_set_blend_mode","_td_set_prune_margins","_td_select_action_v31","_malloc","_free"]'
echo "built docs/wasm/tdv31.js + tdv31.wasm"
