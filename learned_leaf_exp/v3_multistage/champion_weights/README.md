# V3.1 / V4 baseline champion weights

These four files are the `Ensemble_Top4` weights used by the V3.1 champion
configuration (C0 reroll margins 50/80/120, blend=0, prune 45/35) and by the
V4 evaluation harness (`learned_leaf_exp/v4_eval/`) as its default baseline.
They are copies of the stage-2 checkpoints listed in
`learned_leaf_exp/v3_multistage/v3_final.json` (`dev_champ.models`); the full
`models/` working directory is not published.

| File | Source checkpoint | SHA-256 |
|---|---|---|
| `S2_T1_V3_A2_g99_l70_2ply120k_final.bin` | T1 branch final | `213a7319a5a1d0414a3c2fc1c841e67fd2241cca3ad49cafb2c47529bbc4bc6a` |
| `S2_T2_V3_B2_g995_l70_2ply120k_best.bin` | T2 branch best | `7519f1e408c2d567537cd82de068cd698ea79565ae4aa551cbe1f60055ee4ff8` |
| `S2_T3_V3_C1_g99_l75_2ply120k_final.bin` | T3 branch final | `0d4483984d646e9516f72607845ac99d19655292e96855f6f3033847081916ae` |
| `S2_T4_V3_C2_g99_l75_2ply120k_best.bin` | T4 branch best | `da80005f8dbfe3e393162c23837014f8f07fc894ad8a5c78cc49e4d305b24f88` |

To run the baseline on a fresh clone: build the native library with
`scripts/build.sh` (produces `learned_leaf_exp/v3_1_opt/libtd_v31.dylib`),
then run `learned_leaf_exp/v4_eval/v4_eval.py`; it resolves the model paths
in `v3_final.json` to this directory automatically when the original
`models/` directory is absent.
