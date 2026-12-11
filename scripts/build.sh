#!/bin/sh
# Build all native libraries from source. Primary platform: macOS (Apple Silicon).
# On Linux, the same commands produce ELF shared objects; keep the .dylib file
# names (ctypes loads by path regardless of extension) or adjust the loaders.
set -e
cd "$(dirname "$0")/.."

if [ "$(uname -m)" = "arm64" ]; then
  OPT="-O3 -mcpu=native"
else
  OPT="-O3"
fi
CC=${CC:-clang}
echo "Compiler: $CC $OPT"

echo "== engine/libfast_sim.dylib (C expectimax + R4 v1 scales) =="
$CC $OPT -shared -fPIC -o engine/libfast_sim.dylib engine/_fast_sim_c.c -lm

echo "== learned_leaf_exp/overnight_td (TD N-tuple v2) =="
$CC $OPT -shared -fPIC -Wall -Wextra -o learned_leaf_exp/overnight_td/libtd_ntuple.dylib learned_leaf_exp/overnight_td/td_ntuple.c -lm
$CC $OPT -Wall -Wextra -DTD_STANDALONE -o learned_leaf_exp/overnight_td/td_train learned_leaf_exp/overnight_td/td_ntuple.c -lm

echo "== learned_leaf_exp/v3_multistage (TD N-tuple v3) =="
$CC $OPT -shared -fPIC -Wall -Wextra -Wno-unused-function -o learned_leaf_exp/v3_multistage/libtd_v3.dylib learned_leaf_exp/v3_multistage/td_ntuple_v3.c -lm
$CC $OPT -Wall -Wextra -DTD_STANDALONE -o learned_leaf_exp/v3_multistage/td_train_v3 learned_leaf_exp/v3_multistage/td_ntuple_v3.c -lm

echo "== learned_leaf_exp/v3_1_opt (TD N-tuple v3.1, used by the V4 eval harness) =="
$CC $OPT -shared -fPIC -Wall -Wextra -Wno-unused-function -o learned_leaf_exp/v3_1_opt/libtd_v31.dylib learned_leaf_exp/v3_1_opt/td_v31.c -lm

echo "== tradeoff_exp (connectivity ablation sim) =="
$CC $OPT -shared -fPIC -o tradeoff_exp/libtradeoff_sim.dylib tradeoff_exp/_tradeoff_sim_c.c -lm

echo "All libraries built."
