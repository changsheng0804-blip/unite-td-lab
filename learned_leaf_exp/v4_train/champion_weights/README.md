# V4.1 Locked Champion Weights

- **Model**: `V41_Hybrid31_ens4_gnorm` (3 Score + 1 Surv N-Tuple SWA ensemble)
- **Locked Benchmark (`val`, seeds `31201..31400`, 200 games, Mode 4)**:
  - Mean: **5055.1 (±521.5)**
  - P10 / P50 / Max: `1161 / 4448 / 23766`
  - `<600`: `9 (4.5%)` | `>=5k / >=10k`: `85 / 20`
  - Avg turns: `605.6` | Avg blasts: `23.49` | 1-core speed: `187.68 ms/turn`

## Weights & Slot Scales

| Slot | File | Scale |
|---|---|---|
| 0 | `V41_Score_g990_l70_s2_swa.bin` | `1.25` |
| 1 | `V41_Score_g995_l70_s2_swa.bin` | `0.625` |
| 2 | `V41_Score_g992_l75_s2_swa.bin` | `1.0` |
| 3 | `V41_Surv_g992_l60_s2_swa.bin` | `8.33` |

## Search Settings (Mode 4)

- `gamma = 0.992`, `C0 = (50, 80, 120)`, `rmax_emp = 9`, `blend = 0`, `prune = (45, 35)`
- Library source: `learned_leaf_exp/v4_train/td_v4_1.c` (or `td_v4_2.c`, Mode 4 identical)
- Note: `report_sealed` (`41001..41300`, 300 games) remains sealed and untouched.
