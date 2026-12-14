/*
 * E-010a Read-Only Reroll Estimator Calibration Probe
 * Derived from: learned_leaf_exp/v3_1_opt/td_v31.c (V3.1 champion baseline, 2026-12-11)
 * Keeps all V3.1 search logic bit-identical and appends td_probe_reroll_e010().
 *
 * Compile:
 *   clang -O3 -mcpu=native -shared -fPIC -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_eval/libtd_probe_e010.dylib \
 *     learned_leaf_exp/v4_eval/td_probe_e010.c -lm
 *
 * V3.1 Zero-Retraining Search & Survival Optimizer (loads V3 champion .bin models)
 * Isolated in learned_leaf_exp/v3_1_opt/ — zero modifications to engine/ or v3_multistage/.
 *
 * Exact Speedups:
 *   1. Pre-averaged linear ensemble weights (AVG_W) -> 4x fewer table lookups + L2-cache resident!
 *   2. Fast-path no-merge check in c_apply_placement() -> skips 25-cell BFS in ~70% of placements!
 *   3. Fast-path leaf evaluation in td_chance_node(depth<=1) -> zero-copy in-place probe when no merge!
 *   4. Cross-turn persistent TT (invalidated only when weights/blend/gamma change)!
 *
 * Smart Pruning & Algorithmic V3.1 Upgrades (all configurable for clean A/B on Dev):
 *   5. Margin-based root pruning for 4-ply (PRUNE_M4) & 5-ply (PRUNE_M5):
 *      only deepens moves within margin of the #1 move; skips deepening if #1 is a clear winner!
 *   6. Smooth phase blending across empty=8..9 (BLEND_MODE=1) to eliminate empty=8<->9 step jump
 *   7. Fixed reroll monotonicity (r3 <= r2 <= r1) + configurable reroll_max_empty
 *   8. Refined search modes:
 *      - Mode 2: 3-ply full + 4-ply(<=7)
 *      - Mode 3: 3-ply full + 4-ply(<=12) + 5-ply(<=5)
 *      - Mode 4: 3-ply full + 4-ply(<=13) + 5-ply(<=6)
 *
 * Compile:
 *   clang -O3 -mcpu=native -shared -fPIC -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v3_1_opt/libtd_v31.dylib \
 *     learned_leaf_exp/v3_1_opt/td_v31.c -lm
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define STAR_NUM 7
#define TT_BITS 20
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)
#define MAX_ENSEMBLE 4

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* =========================================================================
 * Board Topology, Symmetries & Exact Chance Outcomes
 * ========================================================================= */
static int NB4[25][4];
static int NB4_LEN[25];
static int AREA3[25][9];
static int AREA3_LEN[25];
static int ADJ_EDGES[40][2];
static int NUM_ADJ_EDGES = 40;
static int SYM8[8][25];
static int MANHATTAN[25][25];

static uint64_t ZOBRIST_A[25][8];
static uint64_t ZOBRIST_B[25][8];
static bool TABLES_INIT = false;

typedef struct {
    int is_double;
    int n1;
    int n2;
    double prob;
} ChanceOutcome;

static ChanceOutcome OPEN_OUTCOMES[21];
static ChanceOutcome ISLAND_OUTCOMES[6];

static const int BASE_T4[10][4] = {
    {0, 1, 5, 6},     /* 0: corner 2x2 */
    {1, 2, 6, 7},     /* 1: edge 2x2 */
    {6, 7, 11, 12},   /* 2: inner 2x2 */
    {0, 1, 2, 3},     /* 3: outer 1x4 */
    {5, 6, 7, 8},     /* 4: mid 1x4 */
    {10, 11, 12, 13}, /* 5: axis 1x4 */
    {0, 1, 2, 5},     /* 6: corner L-4 */
    {5, 6, 7, 11},    /* 7: inner L-4 */
    {12, 7, 11, 13},  /* 8: center T-4 */
    {7, 2, 6, 8}      /* 9: edge T-4 */
};

static const int BASE_T3[3][3] = {
    {0, 1, 2},        /* 0: outer 1x3 */
    {5, 6, 7},        /* 1: mid 1x3 */
    {6, 7, 11}        /* 2: inner L-3 */
};

static int POS_T4[10][8][4];
static int POS_T3[3][8][3];

#define N_PHASES 2
#define N_T4 10
#define N_T3 3
#define SZ_T4 4096
#define SZ_T3 512
#define PHASE_STRIDE (1 + N_T4 * SZ_T4 + N_T3 * SZ_T3)

#define SZ_G0 (26 * 6 * 2)
#define SZ_G1 (26 * 13)
#define SZ_G2 (16 * 6)
#define SZ_G3 (6 * 26)
#define SZ_G4 (8 * 6)
#define SZ_G5 (10 * 26)
#define SZ_G6 (6 * 26)
#define SZ_G7 (6 * 6 * 2)
#define SZ_G8 (8 * 6)

#define OFF_GLOBALS (N_PHASES * PHASE_STRIDE)
#define OFF_G0 (OFF_GLOBALS)
#define OFF_G1 (OFF_G0 + SZ_G0)
#define OFF_G2 (OFF_G1 + SZ_G1)
#define OFF_G3 (OFF_G2 + SZ_G2)
#define OFF_G4 (OFF_G3 + SZ_G3)
#define OFF_G5 (OFF_G4 + SZ_G4)
#define OFF_G6 (OFF_G5 + SZ_G5)
#define OFF_G7 (OFF_G6 + SZ_G6)
#define OFF_G8 (OFF_G7 + SZ_G7)

#define TOTAL_WEIGHTS (OFF_G8 + SZ_G8)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_weights;
    float gamma;
    float w[TOTAL_WEIGHTS];
} ModelFileV3;

static float MODELS[MAX_ENSEMBLE][TOTAL_WEIGHTS];
static float AVG_W[TOTAL_WEIGHTS];
static int N_MODELS = 1;
static int BLEND_MODE = 0;
static double PRUNE_M4 = 45.0;  /* <=0 disables 4-ply margin pruning */
static double PRUNE_M5 = 35.0;  /* <=0 disables 5-ply margin pruning */

typedef struct {
    uint64_t key_a;
    uint64_t key_b;
    double value;
    int8_t depth;
    int8_t beam;
    uint16_t gen;
} TTEntry;

static TTEntry TT[TT_SIZE];
static uint16_t TT_GEN = 1;
static double TT_LAST_GAMMA = -1.0;

static void invalidate_tt(void) {
    TT_GEN++;
    if (TT_GEN == 0) {
        memset(TT, 0, sizeof(TT));
        TT_GEN = 1;
    }
    TT_LAST_GAMMA = -1.0;
}

void td_init_tables(void) {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    int edge_idx = 0;
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            int k = 0;
            if (x > 0) NB4[idx][k++] = y * 5 + (x - 1);
            if (x < 4) NB4[idx][k++] = y * 5 + (x + 1);
            if (y > 0) NB4[idx][k++] = (y - 1) * 5 + x;
            if (y < 4) NB4[idx][k++] = (y + 1) * 5 + x;
            NB4_LEN[idx] = k;

            int a = 0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = x + dx, ny = y + dy;
                    if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) {
                        AREA3[idx][a++] = ny * 5 + nx;
                    }
                }
            }
            AREA3_LEN[idx] = a;

            if (x < 4) {
                ADJ_EDGES[edge_idx][0] = idx;
                ADJ_EDGES[edge_idx][1] = idx + 1;
                edge_idx++;
            }
            if (y < 4) {
                ADJ_EDGES[edge_idx][0] = idx;
                ADJ_EDGES[edge_idx][1] = idx + 5;
                edge_idx++;
            }

            SYM8[0][idx] = y * 5 + x;
            SYM8[1][idx] = x * 5 + (4 - y);
            SYM8[2][idx] = (4 - y) * 5 + (4 - x);
            SYM8[3][idx] = (4 - x) * 5 + y;
            SYM8[4][idx] = y * 5 + (4 - x);
            SYM8[5][idx] = (4 - x) * 5 + (4 - y);
            SYM8[6][idx] = (4 - y) * 5 + x;
            SYM8[7][idx] = x * 5 + y;

            for (int y2 = 0; y2 < 5; y2++) {
                for (int x2 = 0; x2 < 5; x2++) {
                    MANHATTAN[idx][y2 * 5 + x2] = abs(x - x2) + abs(y - y2);
                }
            }
        }
    }
    NUM_ADJ_EDGES = edge_idx;

    for (int t = 0; t < N_T4; t++) {
        for (int s = 0; s < 8; s++) {
            for (int k = 0; k < 4; k++) POS_T4[t][s][k] = SYM8[s][BASE_T4[t][k]];
        }
    }
    for (int t = 0; t < N_T3; t++) {
        for (int s = 0; s < 8; s++) {
            for (int k = 0; k < 3; k++) POS_T3[t][s][k] = SYM8[s][BASE_T3[t][k]];
        }
    }

    int o = 0;
    for (int n = 1; n <= 6; n++) {
        OPEN_OUTCOMES[o].is_double = 0;
        OPEN_OUTCOMES[o].n1 = n;
        OPEN_OUTCOMES[o].n2 = 0;
        OPEN_OUTCOMES[o].prob = 1.0 / 18.0;
        o++;

        ISLAND_OUTCOMES[n - 1].is_double = 0;
        ISLAND_OUTCOMES[n - 1].n1 = n;
        ISLAND_OUTCOMES[n - 1].n2 = 0;
        ISLAND_OUTCOMES[n - 1].prob = 1.0 / 6.0;
    }
    for (int a = 1; a <= 6; a++) {
        for (int b = a + 1; b <= 6; b++) {
            OPEN_OUTCOMES[o].is_double = 1;
            OPEN_OUTCOMES[o].n1 = a;
            OPEN_OUTCOMES[o].n2 = b;
            OPEN_OUTCOMES[o].prob = 2.0 / 45.0;
            o++;
        }
    }

    uint64_t seed = 0x554e495445323033ULL;
    for (int i = 0; i < 25; i++) {
        for (int v = 0; v < 8; v++) {
            ZOBRIST_A[i][v] = splitmix64(&seed);
            ZOBRIST_B[i][v] = splitmix64(&seed);
        }
    }
}

static void rebuild_avg_weights(void) {
    float inv = 1.0f / (float)N_MODELS;
    for (int i = 0; i < TOTAL_WEIGHTS; i++) {
        float s = 0.0f;
        for (int m = 0; m < N_MODELS; m++) s += MODELS[m][i];
        AVG_W[i] = s * inv;
    }
    invalidate_tt();
}

int td_load_weights_slot(const char *path, int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return -3;
    ModelFileV3 mf;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t rd = fread(&mf, sizeof(mf), 1, fp);
    fclose(fp);
    if (rd != 1 || mf.magic != 0x554E5433U || mf.n_weights != TOTAL_WEIGHTS) return -2;
    memcpy(MODELS[slot], mf.w, sizeof(MODELS[slot]));
    rebuild_avg_weights();
    return 0;
}

void td_set_ensemble_count(int count) {
    if (count < 1) count = 1;
    if (count > MAX_ENSEMBLE) count = MAX_ENSEMBLE;
    N_MODELS = count;
    rebuild_avg_weights();
}

void td_set_blend_mode(int mode) {
    if (BLEND_MODE != mode) {
        BLEND_MODE = mode;
        invalidate_tt();
    }
}

void td_set_prune_margins(double m4, double m5) {
    PRUNE_M4 = m4;
    PRUNE_M5 = m5;
}

/* =========================================================================
 * Fast Pre-Averaged N-Tuple + Global Evaluation (with optional smooth blend)
 * ========================================================================= */
static inline int idx4(const int8_t *g, const int p[4]) {
    return ((int)g[p[0]] << 9) | ((int)g[p[1]] << 6) | ((int)g[p[2]] << 3) | (int)g[p[3]];
}

static inline int idx3(const int8_t *g, const int p[3]) {
    return ((int)g[p[0]] << 6) | ((int)g[p[1]] << 3) | (int)g[p[2]];
}

static inline float eval_phase_part(const float *W, const int8_t *g, int phase) {
    int p_off = phase * PHASE_STRIDE;
    float v = W[p_off];

    const float *base4 = W + p_off + 1;
    for (int t = 0; t < N_T4; t++) {
        const float *tbl = base4 + t * SZ_T4;
        v += tbl[idx4(g, POS_T4[t][0])] + tbl[idx4(g, POS_T4[t][1])]
           + tbl[idx4(g, POS_T4[t][2])] + tbl[idx4(g, POS_T4[t][3])]
           + tbl[idx4(g, POS_T4[t][4])] + tbl[idx4(g, POS_T4[t][5])]
           + tbl[idx4(g, POS_T4[t][6])] + tbl[idx4(g, POS_T4[t][7])];
    }
    const float *base3 = base4 + N_T4 * SZ_T4;
    for (int t = 0; t < N_T3; t++) {
        const float *tbl = base3 + t * SZ_T3;
        v += tbl[idx3(g, POS_T3[t][0])] + tbl[idx3(g, POS_T3[t][1])]
           + tbl[idx3(g, POS_T3[t][2])] + tbl[idx3(g, POS_T3[t][3])]
           + tbl[idx3(g, POS_T3[t][4])] + tbl[idx3(g, POS_T3[t][5])]
           + tbl[idx3(g, POS_T3[t][6])] + tbl[idx3(g, POS_T3[t][7])];
    }
    return v;
}

static inline float eval_globals(const float *W, const int8_t *g, int empty_count, float w_open) {
    int n_stars = 0, n_high = 0;
    int star_pos[25];
    for (int i = 0; i < 25; i++) {
        int val = g[i];
        if (val == STAR_NUM) star_pos[n_stars++] = i;
        else if (val >= 5) n_high++;
    }

    int min_sdist = 0;
    if (n_stars >= 2) {
        min_sdist = 99;
        for (int i = 0; i < n_stars; i++) {
            for (int j = i + 1; j < n_stars; j++) {
                int d = MANHATTAN[star_pos[i]][star_pos[j]];
                if (d < min_sdist) min_sdist = d;
            }
        }
        if (min_sdist > 5) min_sdist = 5;
    }

    int adj_empty = 0, star_pairs = 0, six_pairs = 0, high_pairs = 0, six_adj_star = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int va = g[ADJ_EDGES[e][0]];
        int vb = g[ADJ_EDGES[e][1]];
        if (va == 0 && vb == 0) {
            adj_empty++;
        } else if (va == vb && va >= 4) {
            high_pairs++;
            if (va == STAR_NUM) star_pairs++;
            else if (va == 6) six_pairs++;
        } else if ((va == 6 && vb == STAR_NUM) || (va == STAR_NUM && vb == 6)) {
            six_adj_star++;
        }
    }

    int s_bin = (n_stars > 5) ? 5 : n_stars;
    int h_bin = (n_high > 12) ? 12 : n_high;
    int a_bin = (adj_empty > 15) ? 15 : adj_empty;
    int is_open = (adj_empty > 0) ? 1 : 0;
    int sp_bin = (star_pairs > 5) ? 5 : star_pairs;
    int xp_bin = (six_pairs > 7) ? 7 : six_pairs;
    int hp_bin = (high_pairs > 9) ? 9 : high_pairs;
    int sas_bin = (six_adj_star > 5) ? 5 : six_adj_star;
    int c3_val = (int)g[12];

    float v = W[OFF_G0 + (empty_count * 6 + s_bin) * 2 + is_open]
            + W[OFF_G1 + empty_count * 13 + h_bin]
            + W[OFF_G2 + a_bin * 6 + s_bin]
            + W[OFF_G3 + sp_bin * 26 + empty_count]
            + W[OFF_G4 + xp_bin * 6 + s_bin]
            + W[OFF_G5 + hp_bin * 26 + empty_count]
            + W[OFF_G6 + min_sdist * 26 + empty_count]
            + W[OFF_G8 + c3_val * 6 + s_bin];

    int g7_base = OFF_G7 + (sas_bin * 6 + s_bin) * 2;
    if (w_open <= 0.0f) v += W[g7_base];
    else if (w_open >= 1.0f) v += W[g7_base + 1];
    else v += (1.0f - w_open) * W[g7_base] + w_open * W[g7_base + 1];

    return v;
}

float td_eval_grid(const int8_t *g, int empty_count) {
    if (empty_count <= 0) return 0.0f;
    float w_open;
    if (BLEND_MODE == 0) {
        w_open = (empty_count >= 9) ? 1.0f : 0.0f;
    } else {
        if (empty_count <= 7) w_open = 0.0f;
        else if (empty_count == 8) w_open = 0.25f;
        else if (empty_count == 9) w_open = 0.75f;
        else w_open = 1.0f;
    }

    float v = eval_globals(AVG_W, g, empty_count, w_open);
    if (w_open <= 0.0f) {
        v += eval_phase_part(AVG_W, g, 0);
    } else if (w_open >= 1.0f) {
        v += eval_phase_part(AVG_W, g, 1);
    } else {
        v += (1.0f - w_open) * eval_phase_part(AVG_W, g, 0)
           + w_open * eval_phase_part(AVG_W, g, 1);
    }
    return v;
}

/* =========================================================================
 * Bit-Exact Physics Engine with Fast No-Merge Path
 * ========================================================================= */
typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
} CState;

static inline bool has_same_neighbor(const int8_t *grid, int idx, int val) {
    int nlen = NB4_LEN[idx];
    for (int k = 0; k < nlen; k++) {
        if (grid[NB4[idx][k]] == val) return true;
    }
    return false;
}

static void c_apply_placement(
    const CState *st,
    int idx1, int num1,
    int idx2, int num2,
    CState *out,
    int *out_score_delta
) {
    *out = *st;
    int nt = out->next_tag;
    bool maybe_merge;

    if (idx2 < 0) {
        out->grid[idx1] = (int8_t)num1;
        out->tags[idx1] = nt++;
        out->empty_count -= 1;
        maybe_merge = has_same_neighbor(out->grid, idx1, num1);
    } else {
        int x1 = idx1 % 5, y1 = idx1 / 5;
        int x2 = idx2 % 5, y2 = idx2 / 5;
        if ((y1 == y2 && x1 <= x2) || (x1 == x2 && y1 <= y2)) {
            out->grid[idx1] = (int8_t)num1;
            out->tags[idx1] = nt++;
            out->grid[idx2] = (int8_t)num2;
            out->tags[idx2] = nt++;
        } else {
            out->grid[idx2] = (int8_t)num2;
            out->tags[idx2] = nt++;
            out->grid[idx1] = (int8_t)num1;
            out->tags[idx1] = nt++;
        }
        out->empty_count -= 2;
        maybe_merge = has_same_neighbor(out->grid, idx1, num1) ||
                      has_same_neighbor(out->grid, idx2, num2);
    }

    if (!maybe_merge) {
        out->next_tag = nt;
        *out_score_delta = 0;
        return;
    }

    int score_delta = 0;
    while (true) {
        bool merged_any = false;
        for (int x = 0; x < 5; x++) {
            for (int y = 0; y < 5; y++) {
                int start = y * 5 + x;
                int val = out->grid[start];
                if (val == 0) continue;

                bool seen[25];
                memset(seen, 0, sizeof(seen));
                int comp[25];
                int q_head = 0, q_tail = 0;
                comp[q_tail++] = start;
                seen[start] = true;

                while (q_head < q_tail) {
                    int cur = comp[q_head++];
                    int nlen = NB4_LEN[cur];
                    for (int k = 0; k < nlen; k++) {
                        int nb = NB4[cur][k];
                        if (!seen[nb] && out->grid[nb] == val) {
                            seen[nb] = true;
                            comp[q_tail++] = nb;
                        }
                    }
                }

                if (q_tail >= 3) {
                    merged_any = true;
                    int target = comp[0];
                    int best_tag = out->tags[target];
                    for (int k = 1; k < q_tail; k++) {
                        int cidx = comp[k];
                        if (out->tags[cidx] > best_tag) {
                            best_tag = out->tags[cidx];
                            target = cidx;
                        }
                    }

                    score_delta += val * q_tail;

                    if (val == STAR_NUM) {
                        for (int k = 0; k < q_tail; k++) {
                            int cidx = comp[k];
                            if (out->grid[cidx] != 0) {
                                out->grid[cidx] = 0;
                                out->tags[cidx] = 0;
                                out->empty_count += 1;
                            }
                        }
                        int alen = AREA3_LEN[target];
                        for (int k = 0; k < alen; k++) {
                            int aidx = AREA3[target][k];
                            if (out->grid[aidx] != 0) {
                                out->grid[aidx] = 0;
                                out->tags[aidx] = 0;
                                out->empty_count += 1;
                            }
                        }
                    } else {
                        for (int k = 0; k < q_tail; k++) {
                            int cidx = comp[k];
                            if (cidx != target) {
                                out->grid[cidx] = 0;
                                out->tags[cidx] = 0;
                                out->empty_count += 1;
                            }
                        }
                        out->grid[target] = (int8_t)(val + 1);
                        out->tags[target] = nt++;
                    }
                    goto next_merge_pass;
                }
            }
        }
    next_merge_pass:
        if (!merged_any) break;
    }

    out->next_tag = nt;
    *out_score_delta = score_delta;
}

static inline double eval_leaf_single(const CState *st, int idx1, int n1, double gamma) {
    if (!has_same_neighbor(st->grid, idx1, n1)) {
        int ec = st->empty_count - 1;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        return gamma * (double)td_eval_grid(tmp, ec);
    }
    CState ns;
    int d;
    c_apply_placement(st, idx1, n1, -1, 0, &ns, &d);
    return (double)d + (ns.empty_count > 0 ? gamma * (double)td_eval_grid(ns.grid, ns.empty_count) : 0.0);
}

static inline double eval_leaf_double(const CState *st, int idx1, int n1, int idx2, int n2, double gamma) {
    if (!has_same_neighbor(st->grid, idx1, n1) && !has_same_neighbor(st->grid, idx2, n2)) {
        int ec = st->empty_count - 2;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        tmp[idx2] = (int8_t)n2;
        return gamma * (double)td_eval_grid(tmp, ec);
    }
    CState ns;
    int d;
    c_apply_placement(st, idx1, n1, idx2, n2, &ns, &d);
    return (double)d + (ns.empty_count > 0 ? gamma * (double)td_eval_grid(ns.grid, ns.empty_count) : 0.0);
}

/* =========================================================================
 * Expectimax Search with Persistent Cross-Turn TT & Smart Margin Pruning
 * ========================================================================= */
static inline void compute_hash(const int8_t *grid, uint64_t *ha, uint64_t *hb) {
    uint64_t a = 0, b = 0;
    for (int i = 0; i < 25; i++) {
        int v = grid[i];
        a ^= ZOBRIST_A[i][v];
        b ^= ZOBRIST_B[i][v];
    }
    *ha = a;
    *hb = b;
}

typedef struct {
    double v;
    int i1, n1, i2, n2;
    CState ns;
    int delta;
} CandMove;

static void sort_top_k(CandMove *arr, int n, int k) {
    if (k > n) k = n;
    for (int i = 0; i < k; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) {
            if (arr[j].v > arr[best].v) best = j;
        }
        if (best != i) {
            CandMove tmp = arr[i];
            arr[i] = arr[best];
            arr[best] = tmp;
        }
    }
}

static double td_chance_node(const CState *st, int depth, int beam_inner, double gamma) {
    if (st->empty_count == 0) return 0.0;

    uint64_t ha, hb;
    compute_hash(st->grid, &ha, &hb);
    TTEntry *slot = &TT[ha & TT_MASK];
    int8_t bkey = (depth <= 1) ? 0 : (int8_t)beam_inner;
    if (slot->gen == TT_GEN && slot->key_a == ha && slot->key_b == hb &&
        slot->depth == depth && slot->beam == bkey) {
        return slot->value;
    }

    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (st->grid[i] == 0) empties[n_emp++] = i;

    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (st->grid[a] == 0 && st->grid[b] == 0) {
            adj_a[n_adj] = a;
            adj_b[n_adj] = b;
            n_adj++;
        }
    }

    const ChanceOutcome *outcomes = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;
    double ev = 0.0;

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1;
        int n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;

        if (depth <= 1) {
            double best_v = -1e18;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    double v = eval_leaf_single(st, empties[k], n1, gamma);
                    if (v > best_v) best_v = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    double v1 = eval_leaf_double(st, adj_a[k], n1, adj_b[k], n2, gamma);
                    if (v1 > best_v) best_v = v1;
                    double v2 = eval_leaf_double(st, adj_b[k], n1, adj_a[k], n2, gamma);
                    if (v2 > best_v) best_v = v2;
                }
            }
            ev += prob * best_v;
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta);
                    cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, depth - 1, 2, gamma) : 0.0);
                if (q > best_q) best_q = q;
            }
            ev += prob * best_q;
        }
    }

    slot->key_a = ha;
    slot->key_b = hb;
    slot->value = ev;
    slot->depth = (int8_t)depth;
    slot->beam = bkey;
    slot->gen = TT_GEN;
    return ev;
}

int td_select_action_v31(
    const int8_t *grid_in,
    const int32_t *tags_in,
    int32_t next_tag,
    int32_t empty_count,
    int is_double,
    int num1,
    int num2,
    int rerolls_left,
    int search_mode,
    double gamma,
    double reroll_thresh_1,
    double reroll_thresh_2,
    double reroll_thresh_3,
    int reroll_max_empty,
    int *out_i1,
    int *out_i2
) {
    td_init_tables();
    if (fabs(gamma - TT_LAST_GAMMA) > 1e-12) {
        invalidate_tt();
        TT_LAST_GAMMA = gamma;
    }

    CState root;
    memcpy(root.grid, grid_in, 25);
    memcpy(root.tags, tags_in, 25 * sizeof(int32_t));
    root.next_tag = next_tag;
    root.empty_count = empty_count;

    CandMove cands[80];
    int nc = 0;

    if (!is_double) {
        for (int i = 0; i < 25; i++) {
            if (root.grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(&root, i, num1, -1, 0, &cm->ns, &cm->delta);
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
            }
        }
    }

    if (search_mode <= 0) {
        sort_top_k(cands, nc, 1);
        CandMove *best_cm = &cands[0];
        if (rerolls_left > 0 && best_cm->ns.empty_count == 0) return 2;
        *out_i1 = best_cm->i1;
        *out_i2 = best_cm->i2;
        return is_double ? 1 : 0;
    }

    int beam_root = (empty_count <= 9) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    int uniq_idx[20];
    int n_uniq = 0;
    for (int i = 0; i < beam_root; i++) {
        bool dup = false;
        for (int j = 0; j < n_uniq; j++) {
            int u = uniq_idx[j];
            if (cands[i].delta == cands[u].delta && memcmp(cands[i].ns.grid, cands[u].ns.grid, 25) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) uniq_idx[n_uniq++] = i;
    }

    double q2_vals[20];
    int stage1_order[20];
    for (int ui = 0; ui < n_uniq; ui++) {
        CandMove *cm = &cands[uniq_idx[ui]];
        q2_vals[ui] = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, 1, 2, gamma) : 0.0);
        stage1_order[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) {
            if (q2_vals[stage1_order[j]] > q2_vals[stage1_order[best]]) best = j;
        }
        if (best != i) {
            int tmp = stage1_order[i]; stage1_order[i] = stage1_order[best]; stage1_order[best] = tmp;
        }
    }

    int best_ui = stage1_order[0];
    double best_q2 = q2_vals[best_ui];
    double best_q3 = best_q2;
    bool did_3ply = false;

    int alive_order[20];
    int n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        int ui = stage1_order[i];
        if (cands[uniq_idx[ui]].ns.empty_count > 0) alive_order[n_alive++] = ui;
    }

    bool do_3ply = (n_alive >= 2) && ((search_mode == 1 && empty_count <= 7) || (search_mode >= 2));
    if (do_3ply) {
        did_3ply = true;
        int k3 = (search_mode == 1) ? 5 : ((search_mode >= 3 && empty_count <= 10) ? 8 : 6);
        if (k3 > n_alive) k3 = n_alive;
        int b_in3 = (search_mode >= 2 && empty_count <= 9) ? 4 : 3;

        double q3_vals[20];
        int stage2_order[20];
        for (int i = 0; i < k3; i++) {
            int ui = alive_order[i];
            CandMove *cm = &cands[uniq_idx[ui]];
            q3_vals[i] = (double)cm->delta + gamma * td_chance_node(&cm->ns, 2, b_in3, gamma);
            stage2_order[i] = i;
        }
        for (int i = 0; i < k3; i++) {
            int best = i;
            for (int j = i + 1; j < k3; j++) {
                if (q3_vals[stage2_order[j]] > q3_vals[stage2_order[best]]) best = j;
            }
            if (best != i) {
                int tmp = stage2_order[i]; stage2_order[i] = stage2_order[best]; stage2_order[best] = tmp;
            }
        }
        best_ui = alive_order[stage2_order[0]];
        best_q3 = q3_vals[stage2_order[0]];

        bool do_4ply = (search_mode == 2 && empty_count <= 7) ||
                       (search_mode == 3 && empty_count <= 12) ||
                       (search_mode >= 4 && empty_count <= 13);
        if (do_4ply) {
            int k4_max = (search_mode >= 3) ? 4 : 3;
            if (k4_max > k3) k4_max = k3;

            /* Margin pruning: only deepen moves within PRUNE_M4 of the 3-ply leader */
            int k4 = 1;
            for (int i = 1; i < k4_max; i++) {
                if (PRUNE_M4 <= 0.0 || (best_q3 - q3_vals[stage2_order[i]] <= PRUNE_M4)) {
                    k4++;
                } else {
                    break;
                }
            }

            if (k4 >= 2) {
                double q4_vals[20];
                int stage3_order[20];
                for (int i = 0; i < k4; i++) {
                    int ui = alive_order[stage2_order[i]];
                    CandMove *cm = &cands[uniq_idx[ui]];
                    q4_vals[i] = (double)cm->delta + gamma * td_chance_node(&cm->ns, 3, 2, gamma);
                    stage3_order[i] = i;
                }
                for (int i = 0; i < k4; i++) {
                    int best = i;
                    for (int j = i + 1; j < k4; j++) {
                        if (q4_vals[stage3_order[j]] > q4_vals[stage3_order[best]]) best = j;
                    }
                    if (best != i) {
                        int tmp = stage3_order[i]; stage3_order[i] = stage3_order[best]; stage3_order[best] = tmp;
                    }
                }
                best_ui = alive_order[stage2_order[stage3_order[0]]];
                double best_q4 = q4_vals[stage3_order[0]];

                bool do_5ply = (search_mode == 3 && empty_count <= 5 && k4 >= 2) ||
                               (search_mode >= 4 && empty_count <= 6 && k4 >= 2);
                if (do_5ply) {
                    int k5_max = (k4 < 3) ? k4 : 3;
                    int k5 = 1;
                    for (int i = 1; i < k5_max; i++) {
                        if (PRUNE_M5 <= 0.0 || (best_q4 - q4_vals[stage3_order[i]] <= PRUNE_M5)) {
                            k5++;
                        } else {
                            break;
                        }
                    }
                    if (k5 >= 2) {
                        double best_q5 = -1e18;
                        for (int i = 0; i < k5; i++) {
                            int ui = alive_order[stage2_order[stage3_order[i]]];
                            CandMove *cm = &cands[uniq_idx[ui]];
                            double q5 = (double)cm->delta + gamma * td_chance_node(&cm->ns, 4, 2, gamma);
                            if (q5 > best_q5) {
                                best_q5 = q5;
                                best_ui = ui;
                            }
                        }
                    }
                }
            }
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) return 2;
        double thresh = (rerolls_left >= 3) ? reroll_thresh_3
                      : ((rerolls_left == 2) ? reroll_thresh_2 : reroll_thresh_1);
        if (thresh > 0.0 && empty_count <= reroll_max_empty) {
            double ev_reroll, cur_q;
            if (did_3ply && empty_count <= 6) {
                ev_reroll = td_chance_node(&root, 3, 2, gamma);
                cur_q = best_q3;
            } else {
                ev_reroll = td_chance_node(&root, 2, 2, gamma);
                cur_q = best_q2;
            }
            if (ev_reroll - cur_q > thresh) {
                return 2;
            }
        }
    }

    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}

/* =========================================================================
 * E-010a Read-Only Reroll Estimator Calibration Probe
 * Compares the asymmetric production (EV_reroll - Q_cur) against symmetric
 * exact-2ply (beam=80) and symmetric-3ply (beam=6) baselines on the same board.
 * ========================================================================= */
void td_probe_reroll_e010(
    const int8_t *grid_in,
    const int32_t *tags_in,
    int32_t next_tag,
    int32_t empty_count,
    int is_double,
    int num1,
    int num2,
    int search_mode,
    double gamma,
    double *out_cur_orig,
    double *out_ev_orig,
    double *out_cur_sym2,
    double *out_ev_sym2,
    double *out_cur_sym3,
    double *out_ev_sym3
) {
    td_init_tables();
    if (fabs(gamma - TT_LAST_GAMMA) > 1e-12) {
        invalidate_tt();
        TT_LAST_GAMMA = gamma;
    }

    CState root;
    memcpy(root.grid, grid_in, 25);
    memcpy(root.tags, tags_in, 25 * sizeof(int32_t));
    root.next_tag = next_tag;
    root.empty_count = empty_count;

    CandMove cands[80];
    int nc = 0;
    if (!is_double) {
        for (int i = 0; i < 25; i++) {
            if (root.grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(&root, i, num1, -1, 0, &cm->ns, &cm->delta);
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
            }
        }
    }

    /* 1. Exact symmetric 2-ply Q_cur (all legal placements -> depth-1 chance) */
    double best_q2_exact = -1e18;
    for (int i = 0; i < nc; i++) {
        CandMove *cm = &cands[i];
        double q2 = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, 1, 2, gamma) : 0.0);
        if (q2 > best_q2_exact) best_q2_exact = q2;
    }
    /* Exact symmetric 2-ply EV_reroll (beam=80 -> no truncation over placements) */
    double ev_sym2 = td_chance_node(&root, 2, 80, gamma);

    /* 2. Production asymmetric Q_cur & EV_reroll (exact mirror of td_select_action_v31) */
    int beam_root = (empty_count <= 9) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    int uniq_idx[20], n_uniq = 0;
    for (int i = 0; i < beam_root; i++) {
        bool dup = false;
        for (int j = 0; j < n_uniq; j++) {
            int u = uniq_idx[j];
            if (cands[i].delta == cands[u].delta && memcmp(cands[i].ns.grid, cands[u].ns.grid, 25) == 0) {
                dup = true;
                break;
            }
        }
        if (!dup) uniq_idx[n_uniq++] = i;
    }

    double q2_vals[20];
    int s1[20];
    for (int ui = 0; ui < n_uniq; ui++) {
        CandMove *cm = &cands[uniq_idx[ui]];
        q2_vals[ui] = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, 1, 2, gamma) : 0.0);
        s1[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) if (q2_vals[s1[j]] > q2_vals[s1[best]]) best = j;
        if (best != i) { int tmp = s1[i]; s1[i] = s1[best]; s1[best] = tmp; }
    }
    double best_q2_orig = q2_vals[s1[0]];
    double best_q3_orig = best_q2_orig;
    bool did_3ply = false;

    int alive[20], n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        if (cands[uniq_idx[s1[i]]].ns.empty_count > 0) alive[n_alive++] = s1[i];
    }
    bool do_3ply = (n_alive >= 2) && ((search_mode == 1 && empty_count <= 7) || (search_mode >= 2));
    if (do_3ply) {
        did_3ply = true;
        int k3 = (search_mode == 1) ? 5 : ((search_mode >= 3 && empty_count <= 10) ? 8 : 6);
        if (k3 > n_alive) k3 = n_alive;
        int b_in3 = (search_mode >= 2 && empty_count <= 9) ? 4 : 3;
        best_q3_orig = -1e18;
        for (int i = 0; i < k3; i++) {
            CandMove *cm = &cands[uniq_idx[alive[i]]];
            double q3 = (double)cm->delta + gamma * td_chance_node(&cm->ns, 2, b_in3, gamma);
            if (q3 > best_q3_orig) best_q3_orig = q3;
        }
    }

    double cur_orig, ev_orig;
    if (did_3ply && empty_count <= 6) {
        ev_orig = td_chance_node(&root, 3, 2, gamma);
        cur_orig = best_q3_orig;
    } else {
        ev_orig = td_chance_node(&root, 2, 2, gamma);
        cur_orig = best_q2_orig;
    }

    /* 3. Symmetric 3-ply reference (top-6 moves -> depth-2 chance(beam=2) vs root depth-3(beam=6)) */
    int k_sym3 = (nc < 6) ? nc : 6;
    double best_q3_sym = -1e18;
    for (int i = 0; i < k_sym3; i++) {
        CandMove *cm = &cands[i];
        double q3 = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, 2, 2, gamma) : 0.0);
        if (q3 > best_q3_sym) best_q3_sym = q3;
    }
    double ev_sym3 = td_chance_node(&root, 3, 6, gamma);

    *out_cur_orig = cur_orig;
    *out_ev_orig = ev_orig;
    *out_cur_sym2 = best_q2_exact;
    *out_ev_sym2 = ev_sym2;
    *out_cur_sym3 = best_q3_sym;
    *out_ev_sym3 = ev_sym3;
}

