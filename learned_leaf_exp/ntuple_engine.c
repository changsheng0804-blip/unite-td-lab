/*
 * Pure C N-Tuple Value Network + Expectimax Engine for UNITE! (5x5).
 * Isolated prototype in learned_leaf_exp/ — zero modifications to engine/.
 *
 * Compile:
 *   clang -O3 -mcpu=native -shared -fPIC -Wall -Wextra \
 *     -o learned_leaf_exp/libntuple.dylib learned_leaf_exp/ntuple_engine.c -lm
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define STAR_NUM 7
#define TT_BITS 19
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)

/* Precomputed topology & symmetry tables */
static int NB4[25][4];
static int NB4_LEN[25];
static int AREA3[25][9];
static int AREA3_LEN[25];
static int ADJ_EDGES[40][2];
static int NUM_ADJ_EDGES = 40;
static int SYM8[8][25]; /* 8 dihedral symmetries of 5x5 board */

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

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* N-tuple pattern definitions */
static const int POS_2X2_CORNER[4][4] = {
    {0, 1, 5, 6}, {4, 3, 9, 8}, {20, 21, 15, 16}, {24, 23, 19, 18}
};
static const int POS_2X2_EDGE[8][4] = {
    {1, 2, 6, 7}, {3, 2, 8, 7},
    {5, 10, 6, 11}, {15, 10, 16, 11},
    {9, 14, 8, 13}, {19, 14, 18, 13},
    {21, 22, 16, 17}, {23, 22, 18, 17}
};
static const int POS_2X2_INNER[4][4] = {
    {6, 7, 11, 12}, {8, 7, 13, 12}, {16, 17, 11, 12}, {18, 17, 13, 12}
};

/* 5-cell '+' crosses: center first, then 4 orthogonal neighbors */
static const int POS_PLUS_CENTER[1][5] = {
    {12, 7, 17, 11, 13}
};
static const int POS_PLUS_EDGE[4][5] = {
    {7, 2, 12, 6, 8},
    {17, 22, 12, 16, 18},
    {11, 10, 12, 6, 16},
    {13, 14, 12, 8, 18}
};
static const int POS_PLUS_CORNER[4][5] = {
    {6, 1, 5, 7, 11},
    {8, 3, 9, 7, 13},
    {16, 21, 15, 17, 11},
    {18, 23, 19, 17, 13}
};

/* 1x5 full lines */
static const int POS_LINE_OUTER[4][5] = {
    {0, 1, 2, 3, 4},
    {20, 21, 22, 23, 24},
    {0, 5, 10, 15, 20},
    {4, 9, 14, 19, 24}
};
static const int POS_LINE_MID[4][5] = {
    {5, 6, 7, 8, 9},
    {15, 16, 17, 18, 19},
    {1, 6, 11, 16, 21},
    {3, 8, 13, 18, 23}
};
static const int POS_LINE_AXIS[2][5] = {
    {10, 11, 12, 13, 14},
    {2, 7, 12, 17, 22}
};

/* N-tuple weight tables (~209K floats, < 1MB, fits in L2 cache!) */
typedef struct {
    float bias;
    float t2_corner[4096];
    float t2_edge[4096];
    float t2_inner[4096];
    float tp_center[32768];
    float tp_edge[32768];
    float tp_corner[32768];
    float tl_outer[32768];
    float tl_mid[32768];
    float tl_axis[32768];
    float g_emp_star_open[26 * 6 * 2];
    float g_emp_high[26 * 13];
    float g_adj_star[16 * 6];
} NTupleWeights;

static NTupleWeights W;
static const float N_ACTIVE_FEATURES = 39.0f;

void nt_init_tables(void) {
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

            /* 8 dihedral symmetries */
            SYM8[0][idx] = y * 5 + x;
            SYM8[1][idx] = x * 5 + (4 - y);
            SYM8[2][idx] = (4 - y) * 5 + (4 - x);
            SYM8[3][idx] = (4 - x) * 5 + y;
            SYM8[4][idx] = y * 5 + (4 - x);
            SYM8[5][idx] = (4 - x) * 5 + (4 - y);
            SYM8[6][idx] = (4 - y) * 5 + x;
            SYM8[7][idx] = x * 5 + y;
        }
    }
    NUM_ADJ_EDGES = edge_idx;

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

    uint64_t seed = 0x554e495445323032ULL;
    for (int i = 0; i < 25; i++) {
        for (int v = 0; v < 8; v++) {
            ZOBRIST_A[i][v] = splitmix64(&seed);
            ZOBRIST_B[i][v] = splitmix64(&seed);
        }
    }
}

void nt_reset_weights(float init_bias) {
    memset(&W, 0, sizeof(W));
    W.bias = init_bias;
}

int nt_save_weights(const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t written = fwrite(&W, sizeof(W), 1, fp);
    fclose(fp);
    return (written == 1) ? 0 : -2;
}

int nt_load_weights(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    size_t rd = fread(&W, sizeof(W), 1, fp);
    fclose(fp);
    return (rd == 1) ? 0 : -2;
}

static inline int idx4(const int8_t *g, const int p[4]) {
    return ((int)g[p[0]] << 9) | ((int)g[p[1]] << 6) | ((int)g[p[2]] << 3) | (int)g[p[3]];
}

static inline int idx5(const int8_t *g, const int p[5]) {
    return ((int)g[p[0]] << 12) | ((int)g[p[1]] << 9) | ((int)g[p[2]] << 6) | ((int)g[p[3]] << 3) | (int)g[p[4]];
}

/* Ultra-fast N-tuple evaluation (~60 nanoseconds per 5x5 board) */
float nt_eval_grid(const int8_t *g, int empty_count) {
    if (empty_count <= 0) return 0.0f;

    float v = W.bias;

    for (int i = 0; i < 4; i++) v += W.t2_corner[idx4(g, POS_2X2_CORNER[i])];
    for (int i = 0; i < 8; i++) v += W.t2_edge[idx4(g, POS_2X2_EDGE[i])];
    for (int i = 0; i < 4; i++) v += W.t2_inner[idx4(g, POS_2X2_INNER[i])];

    v += W.tp_center[idx5(g, POS_PLUS_CENTER[0])];
    for (int i = 0; i < 4; i++) v += W.tp_edge[idx5(g, POS_PLUS_EDGE[i])];
    for (int i = 0; i < 4; i++) v += W.tp_corner[idx5(g, POS_PLUS_CORNER[i])];

    for (int i = 0; i < 4; i++) v += W.tl_outer[idx5(g, POS_LINE_OUTER[i])];
    for (int i = 0; i < 4; i++) v += W.tl_mid[idx5(g, POS_LINE_MID[i])];
    for (int i = 0; i < 2; i++) v += W.tl_axis[idx5(g, POS_LINE_AXIS[i])];

    int n_stars = 0, n_high = 0;
    for (int i = 0; i < 25; i++) {
        int val = g[i];
        if (val == STAR_NUM) n_stars++;
        else if (val >= 5) n_high++;
    }
    int adj_empty = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (g[ADJ_EDGES[e][0]] == 0 && g[ADJ_EDGES[e][1]] == 0) adj_empty++;
    }
    int s_bin = (n_stars > 5) ? 5 : n_stars;
    int h_bin = (n_high > 12) ? 12 : n_high;
    int a_bin = (adj_empty > 15) ? 15 : adj_empty;
    int is_open = (adj_empty > 0) ? 1 : 0;

    v += W.g_emp_star_open[(empty_count * 6 + s_bin) * 2 + is_open];
    v += W.g_emp_high[empty_count * 13 + h_bin];
    v += W.g_adj_star[a_bin * 6 + s_bin];
    return v;
}

static void nt_update_one(const int8_t *g, int empty_count, float target, float lr, float l2) {
    if (empty_count <= 0) return;
    float pred = nt_eval_grid(g, empty_count);
    float err = target - pred;
    float step = (lr / N_ACTIVE_FEATURES) * err;
    float decay = 1.0f - lr * l2;

    W.bias += step;

    for (int i = 0; i < 4; i++) {
        int k = idx4(g, POS_2X2_CORNER[i]);
        W.t2_corner[k] = W.t2_corner[k] * decay + step;
    }
    for (int i = 0; i < 8; i++) {
        int k = idx4(g, POS_2X2_EDGE[i]);
        W.t2_edge[k] = W.t2_edge[k] * decay + step;
    }
    for (int i = 0; i < 4; i++) {
        int k = idx4(g, POS_2X2_INNER[i]);
        W.t2_inner[k] = W.t2_inner[k] * decay + step;
    }

    {
        int k = idx5(g, POS_PLUS_CENTER[0]);
        W.tp_center[k] = W.tp_center[k] * decay + step;
    }
    for (int i = 0; i < 4; i++) {
        int k = idx5(g, POS_PLUS_EDGE[i]);
        W.tp_edge[k] = W.tp_edge[k] * decay + step;
    }
    for (int i = 0; i < 4; i++) {
        int k = idx5(g, POS_PLUS_CORNER[i]);
        W.tp_corner[k] = W.tp_corner[k] * decay + step;
    }

    for (int i = 0; i < 4; i++) {
        int k = idx5(g, POS_LINE_OUTER[i]);
        W.tl_outer[k] = W.tl_outer[k] * decay + step;
    }
    for (int i = 0; i < 4; i++) {
        int k = idx5(g, POS_LINE_MID[i]);
        W.tl_mid[k] = W.tl_mid[k] * decay + step;
    }
    for (int i = 0; i < 2; i++) {
        int k = idx5(g, POS_LINE_AXIS[i]);
        W.tl_axis[k] = W.tl_axis[k] * decay + step;
    }

    int n_stars = 0, n_high = 0;
    for (int i = 0; i < 25; i++) {
        int val = g[i];
        if (val == STAR_NUM) n_stars++;
        else if (val >= 5) n_high++;
    }
    int adj_empty = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (g[ADJ_EDGES[e][0]] == 0 && g[ADJ_EDGES[e][1]] == 0) adj_empty++;
    }
    int s_bin = (n_stars > 5) ? 5 : n_stars;
    int h_bin = (n_high > 12) ? 12 : n_high;
    int a_bin = (adj_empty > 15) ? 15 : adj_empty;
    int is_open = (adj_empty > 0) ? 1 : 0;

    int k1 = (empty_count * 6 + s_bin) * 2 + is_open;
    int k2 = empty_count * 13 + h_bin;
    int k3 = a_bin * 6 + s_bin;
    W.g_emp_star_open[k1] = W.g_emp_star_open[k1] * decay + step;
    W.g_emp_high[k2] = W.g_emp_high[k2] * decay + step;
    W.g_adj_star[k3] = W.g_adj_star[k3] * decay + step;
}

/* Batch SGD training in pure C with 8-fold dihedral symmetry augmentation */
double nt_train_epoch(
    const int8_t *grids,      /* shape [n_samples * 25] */
    const int32_t *empties,   /* shape [n_samples] */
    const float *targets,     /* shape [n_samples] */
    const int32_t *order,     /* shuffled indices [n_samples] */
    int n_samples,
    float lr,
    float l2,
    int use_sym8
) {
    nt_init_tables();
    double sum_sq = 0.0;
    int8_t sg[25];

    for (int n = 0; n < n_samples; n++) {
        int idx = order[n];
        const int8_t *g = grids + (size_t)idx * 25;
        int emp = empties[idx];
        float tgt = targets[idx];

        float pred = nt_eval_grid(g, emp);
        double d = (double)(tgt - pred);
        sum_sq += d * d;

        if (!use_sym8) {
            nt_update_one(g, emp, tgt, lr, l2);
        } else {
            for (int sym = 0; sym < 8; sym++) {
                for (int i = 0; i < 25; i++) sg[i] = g[SYM8[sym][i]];
                nt_update_one(sg, emp, tgt, lr * 0.25f, l2);
            }
        }
    }
    return sqrt(sum_sq / (double)(n_samples > 0 ? n_samples : 1));
}

double nt_eval_rmse(
    const int8_t *grids,
    const int32_t *empties,
    const float *targets,
    int n_samples
) {
    nt_init_tables();
    double sum_sq = 0.0;
    for (int i = 0; i < n_samples; i++) {
        float pred = nt_eval_grid(grids + (size_t)i * 25, empties[i]);
        double d = (double)(targets[i] - pred);
        sum_sq += d * d;
    }
    return sqrt(sum_sq / (double)(n_samples > 0 ? n_samples : 1));
}

/* Exact physics engine matching engine/fast_sim.py bit-for-bit */
typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
} CState;

static void c_apply_placement(
    const CState *st,
    int idx1, int num1,
    int idx2, int num2,
    CState *out,
    int *out_score_delta
) {
    *out = *st;
    int nt = out->next_tag;

    if (idx2 < 0) {
        out->grid[idx1] = (int8_t)num1;
        out->tags[idx1] = nt++;
        out->empty_count -= 1;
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

/* Transposition table for pure N-tuple Expectimax */
typedef struct {
    uint64_t key_a;
    uint64_t key_b;
    double value;
    int8_t depth;
    uint16_t gen;
} TTEntry;

static TTEntry TT[TT_SIZE];
static uint16_t TT_GEN = 1;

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

/* Pure real-score Expectimax: Q(s, a) = score_delta + gamma * E[V_ntuple(s')] */
static double nt_chance_node(const CState *st, int depth, int beam_inner, double gamma) {
    if (st->empty_count == 0) return 0.0;

    uint64_t ha, hb;
    compute_hash(st->grid, &ha, &hb);
    TTEntry *slot = &TT[ha & TT_MASK];
    if (slot->gen == TT_GEN && slot->key_a == ha && slot->key_b == hb && slot->depth == depth) {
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
            CState ns;
            int d;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    c_apply_placement(st, empties[k], n1, -1, 0, &ns, &d);
                    double v = (double)d + (ns.empty_count > 0 ? gamma * (double)nt_eval_grid(ns.grid, ns.empty_count) : 0.0);
                    if (v > best_v) best_v = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &ns, &d);
                    double v1 = (double)d + (ns.empty_count > 0 ? gamma * (double)nt_eval_grid(ns.grid, ns.empty_count) : 0.0);
                    if (v1 > best_v) best_v = v1;
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &ns, &d);
                    double v2 = (double)d + (ns.empty_count > 0 ? gamma * (double)nt_eval_grid(ns.grid, ns.empty_count) : 0.0);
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
                    cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * nt_chance_node(&cm->ns, depth - 1, 2, gamma) : 0.0);
                if (q > best_q) best_q = q;
            }
            ev += prob * best_q;
        }
    }

    slot->key_a = ha;
    slot->key_b = hb;
    slot->value = ev;
    slot->depth = (int8_t)depth;
    slot->gen = TT_GEN;
    return ev;
}

/*
 * Main N-Tuple Expectimax action selector:
 *   search_mode: 0 = 1-ply, 1 = 2-ply + 3-ply(<=7), 2 = 3-ply full + 4-ply(<=7)
 */
int nt_select_action(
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
    int *out_i1,
    int *out_i2
) {
    nt_init_tables();
    TT_GEN++;
    if (TT_GEN == 0) {
        memset(TT, 0, sizeof(TT));
        TT_GEN = 1;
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
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)nt_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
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
        double q2 = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * nt_chance_node(&cm->ns, 1, 2, gamma) : 0.0);
        q2_vals[ui] = q2;
        stage1_order[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) {
            if (q2_vals[stage1_order[j]] > q2_vals[stage1_order[best]]) best = j;
        }
        if (best != i) {
            int tmp = stage1_order[i];
            stage1_order[i] = stage1_order[best];
            stage1_order[best] = tmp;
        }
    }

    int best_ui = stage1_order[0];
    int alive_order[20];
    int n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        int ui = stage1_order[i];
        if (cands[uniq_idx[ui]].ns.empty_count > 0) alive_order[n_alive++] = ui;
    }

    bool do_3ply = (n_alive >= 2) && ((search_mode == 1 && empty_count <= 7) || (search_mode >= 2));
    if (do_3ply) {
        int k3 = (search_mode == 1) ? 5 : 6;
        if (k3 > n_alive) k3 = n_alive;
        int b_in3 = (search_mode >= 2 && empty_count <= 9) ? 4 : 3;

        double q3_vals[20];
        int stage2_order[20];
        for (int i = 0; i < k3; i++) {
            int ui = alive_order[i];
            CandMove *cm = &cands[uniq_idx[ui]];
            q3_vals[i] = (double)cm->delta + gamma * nt_chance_node(&cm->ns, 2, b_in3, gamma);
            stage2_order[i] = i;
        }
        for (int i = 0; i < k3; i++) {
            int best = i;
            for (int j = i + 1; j < k3; j++) {
                if (q3_vals[stage2_order[j]] > q3_vals[stage2_order[best]]) best = j;
            }
            if (best != i) {
                int tmp = stage2_order[i];
                stage2_order[i] = stage2_order[best];
                stage2_order[best] = tmp;
            }
        }
        best_ui = alive_order[stage2_order[0]];

        if (search_mode >= 2 && empty_count <= 7) {
            int k4 = k3 < 3 ? k3 : 3;
            double best_q4 = -1e18;
            for (int i = 0; i < k4; i++) {
                int ui = alive_order[stage2_order[i]];
                CandMove *cm = &cands[uniq_idx[ui]];
                double q4 = (double)cm->delta + gamma * nt_chance_node(&cm->ns, 3, 2, gamma);
                if (q4 > best_q4) {
                    best_q4 = q4;
                    best_ui = ui;
                }
            }
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0 && best_cm->ns.empty_count == 0) {
        return 2;
    }
    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}
