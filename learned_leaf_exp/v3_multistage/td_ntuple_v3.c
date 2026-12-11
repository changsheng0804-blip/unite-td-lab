/*
 * V3 Multi-Stage Pure-C Self-Play TD(lambda) N-Tuple + Ensemble + Adaptive Deep Expectimax
 * Isolated in learned_leaf_exp/v3_multistage/ — zero modifications to engine/ or overnight_td/.
 *
 * Key upgrades from V2 Strategy Decoding (B -> A):
 *   1. 2-Phase Multi-Stage N-Tuple tables (Open: empty>=9 vs Tight/Endgame: empty<=8), ~346 KB
 *   2. 3 new global tactical tables: min_star_dist x empty, six_adj_to_star x stars, center_C3 x stars
 *   3. Multi-model ensemble evaluation (up to 4 models averaged in C with near-zero overhead)
 *   4. Same-depth reroll EV comparison (eliminates depth-mismatch early reroll burn)
 *   5. Adaptive endgame deep search (fast open board, 4-ply <=10 empty, 5-ply <=5 empty)
 *   6. 200-game low-noise checkpointing + always saves both *_best.bin and *_final.bin
 *
 * Compile shared lib:
 *   clang -O3 -mcpu=native -shared -fPIC -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v3_multistage/libtd_v3.dylib \
 *     learned_leaf_exp/v3_multistage/td_ntuple_v3.c -lm
 *
 * Compile standalone trainer:
 *   clang -O3 -mcpu=native -Wall -Wextra -DTD_STANDALONE \
 *     -o learned_leaf_exp/v3_multistage/td_train_v3 \
 *     learned_leaf_exp/v3_multistage/td_ntuple_v3.c -lm
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define STAR_NUM 7
#define TT_BITS 20
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)
#define MAX_ENSEMBLE 4

/* =========================================================================
 * Fast xoshiro256** PRNG
 * ========================================================================= */
typedef struct {
    uint64_t s[4];
} RngState;

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#ifdef TD_STANDALONE
static void rng_seed(RngState *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rng_next(RngState *r) {
    const uint64_t result = rotl64(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double rng_uniform(RngState *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int rng_int(RngState *r, int bound) {
    return (int)(rng_next(r) % (uint64_t)bound);
}
#endif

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

/*
 * 2-Phase Multi-Stage N-Tuple Layout:
 *   Phase 0: tight/endgame (empty_count <= 8)
 *   Phase 1: open/midgame  (empty_count >= 9)
 * Plus 9 shared global tactical tables (including star distance, 6-adj-star, C3 throne).
 */
#define N_PHASES 2
#define N_T4 10
#define N_T3 3
#define SZ_T4 4096
#define SZ_T3 512
#define PHASE_STRIDE (1 + N_T4 * SZ_T4 + N_T3 * SZ_T3) /* 42,497 floats per phase */

#define SZ_G0 (26 * 6 * 2)  /* empty x stars x is_open      = 312 */
#define SZ_G1 (26 * 13)     /* empty x high(5+6)            = 338 */
#define SZ_G2 (16 * 6)      /* adj_empty x stars            = 96  */
#define SZ_G3 (6 * 26)      /* star_adj_pairs x empty       = 156 */
#define SZ_G4 (8 * 6)       /* six_adj_pairs x stars        = 48  */
#define SZ_G5 (10 * 26)     /* high_adj_pairs x empty       = 260 */
#define SZ_G6 (6 * 26)      /* min_star_dist(0..5) x empty  = 156 */
#define SZ_G7 (6 * 6 * 2)   /* six_adj_star x stars x phase = 72  */
#define SZ_G8 (8 * 6)       /* center_C3_val x stars        = 48  */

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

#define TOTAL_WEIGHTS (OFF_G8 + SZ_G8) /* ~86,480 floats (~346 KB) */

/* Active features per board: 1 bias + 10*8 T4 + 3*8 T3 + 9 globals = 114 */
#define N_ACTIVE_FEAT 114.0f

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_weights;
    float gamma;
    float w[TOTAL_WEIGHTS];
} ModelFileV3;

static float MODELS[MAX_ENSEMBLE][TOTAL_WEIGHTS];
static int N_MODELS = 1;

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

void td_reset_weights(float init_bias) {
    memset(MODELS[0], 0, sizeof(MODELS[0]));
    MODELS[0][0] = init_bias;
    MODELS[0][PHASE_STRIDE] = init_bias;
    N_MODELS = 1;
}

int td_save_weights(const char *path, float gamma) {
    ModelFileV3 mf;
    mf.magic = 0x554E5433U; /* "UNT3" */
    mf.version = 3;
    mf.n_weights = TOTAL_WEIGHTS;
    mf.gamma = gamma;
    memcpy(mf.w, MODELS[0], sizeof(MODELS[0]));
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t wr = fwrite(&mf, sizeof(mf), 1, fp);
    fclose(fp);
    return (wr == 1) ? 0 : -2;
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
    return 0;
}

int td_load_weights(const char *path) {
    int rc = td_load_weights_slot(path, 0);
    if (rc == 0) N_MODELS = 1;
    return rc;
}

void td_set_ensemble_count(int count) {
    if (count < 1) count = 1;
    if (count > MAX_ENSEMBLE) count = MAX_ENSEMBLE;
    N_MODELS = count;
}

/* =========================================================================
 * Multi-Stage N-Tuple + Global Star/Feeder Evaluation (Single or Ensemble)
 * ========================================================================= */
static inline int idx4(const int8_t *g, const int p[4]) {
    return ((int)g[p[0]] << 9) | ((int)g[p[1]] << 6) | ((int)g[p[2]] << 3) | (int)g[p[3]];
}

static inline int idx3(const int8_t *g, const int p[3]) {
    return ((int)g[p[0]] << 6) | ((int)g[p[1]] << 3) | (int)g[p[2]];
}

static inline void compute_global_indices(
    const int8_t *g, int empty_count, int phase,
    int out_k[9]
) {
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

    out_k[0] = OFF_G0 + (empty_count * 6 + s_bin) * 2 + is_open;
    out_k[1] = OFF_G1 + empty_count * 13 + h_bin;
    out_k[2] = OFF_G2 + a_bin * 6 + s_bin;
    out_k[3] = OFF_G3 + sp_bin * 26 + empty_count;
    out_k[4] = OFF_G4 + xp_bin * 6 + s_bin;
    out_k[5] = OFF_G5 + hp_bin * 26 + empty_count;
    out_k[6] = OFF_G6 + min_sdist * 26 + empty_count;
    out_k[7] = OFF_G7 + (sas_bin * 6 + s_bin) * 2 + phase;
    out_k[8] = OFF_G8 + c3_val * 6 + s_bin;
}

static inline float eval_single_model(const float *W, const int8_t *g, int empty_count, int phase, const int gk[9]) {
    int p_off = phase * PHASE_STRIDE;
    float v = W[p_off];

    int off_t4 = p_off + 1;
    for (int t = 0; t < N_T4; t++) {
        const float *tbl = W + off_t4 + t * SZ_T4;
        for (int s = 0; s < 8; s++) v += tbl[idx4(g, POS_T4[t][s])];
    }
    int off_t3 = off_t4 + N_T4 * SZ_T4;
    for (int t = 0; t < N_T3; t++) {
        const float *tbl = W + off_t3 + t * SZ_T3;
        for (int s = 0; s < 8; s++) v += tbl[idx3(g, POS_T3[t][s])];
    }
    for (int i = 0; i < 9; i++) v += W[gk[i]];
    return v;
}

float td_eval_grid(const int8_t *g, int empty_count) {
    if (empty_count <= 0) return 0.0f;
    int phase = (empty_count >= 9) ? 1 : 0;
    int gk[9];
    compute_global_indices(g, empty_count, phase, gk);

    if (N_MODELS == 1) {
        return eval_single_model(MODELS[0], g, empty_count, phase, gk);
    }
    float sum = 0.0f;
    for (int m = 0; m < N_MODELS; m++) {
        sum += eval_single_model(MODELS[m], g, empty_count, phase, gk);
    }
    return sum / (float)N_MODELS;
}

static void td_update_grid(const int8_t *g, int empty_count, float target, float lr) {
    if (empty_count <= 0) return;
    int phase = (empty_count >= 9) ? 1 : 0;
    int gk[9];
    compute_global_indices(g, empty_count, phase, gk);

    float *W = MODELS[0];
    float pred = eval_single_model(W, g, empty_count, phase, gk);
    float err = target - pred;
    if (err > 400.0f) err = 400.0f;
    else if (err < -400.0f) err = -400.0f;

    float step = (lr / N_ACTIVE_FEAT) * err;
    int p_off = phase * PHASE_STRIDE;
    W[p_off] += step;

    int off_t4 = p_off + 1;
    for (int t = 0; t < N_T4; t++) {
        float *tbl = W + off_t4 + t * SZ_T4;
        for (int s = 0; s < 8; s++) tbl[idx4(g, POS_T4[t][s])] += step;
    }
    int off_t3 = off_t4 + N_T4 * SZ_T4;
    for (int t = 0; t < N_T3; t++) {
        float *tbl = W + off_t3 + t * SZ_T3;
        for (int s = 0; s < 8; s++) tbl[idx3(g, POS_T3[t][s])] += step;
    }
    for (int i = 0; i < 9; i++) W[gk[i]] += step;
}

/* =========================================================================
 * Exact Physics Engine (Bit-Exact with engine/core.py)
 * ========================================================================= */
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
    int *out_score_delta,
    int *out_blasts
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
    int blasts = 0;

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
                        blasts++;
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
    if (out_blasts) *out_blasts = blasts;
}

#ifdef TD_STANDALONE
static inline bool has_adj_empty(const int8_t *grid) {
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (grid[ADJ_EDGES[e][0]] == 0 && grid[ADJ_EDGES[e][1]] == 0) return true;
    }
    return false;
}

static inline void draw_piece(RngState *rng, bool open_board, int *is_double, int *n1, int *n2) {
    if (!open_board || rng_int(rng, 3) == 0) {
        *is_double = 0;
        *n1 = rng_int(rng, 6) + 1;
        *n2 = 0;
    } else {
        *is_double = 1;
        int a = rng_int(rng, 6) + 1;
        int b = rng_int(rng, 5) + 1;
        if (b >= a) b++;
        if (a > b) { int t = a; a = b; b = t; }
        *n1 = a;
        *n2 = b;
    }
}
#endif

/* =========================================================================
 * Adaptive Expectimax Search (Mode 0..4) + Same-Depth Exact Reroll EV
 * ========================================================================= */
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

static double td_chance_node(const CState *st, int depth, int beam_inner, double gamma) {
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
                    c_apply_placement(st, empties[k], n1, -1, 0, &ns, &d, NULL);
                    double v = (double)d + (ns.empty_count > 0 ? gamma * (double)td_eval_grid(ns.grid, ns.empty_count) : 0.0);
                    if (v > best_v) best_v = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &ns, &d, NULL);
                    double v1 = (double)d + (ns.empty_count > 0 ? gamma * (double)td_eval_grid(ns.grid, ns.empty_count) : 0.0);
                    if (v1 > best_v) best_v = v1;
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &ns, &d, NULL);
                    double v2 = (double)d + (ns.empty_count > 0 ? gamma * (double)td_eval_grid(ns.grid, ns.empty_count) : 0.0);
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
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            int next_beam = (depth >= 3) ? 2 : 2;
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * td_chance_node(&cm->ns, depth - 1, next_beam, gamma) : 0.0);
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
 * search_mode:
 *   0 = 1-ply
 *   1 = 2-ply + 3-ply(<=7)
 *   2 = 3-ply full + 4-ply(<=7)
 *   3 = Adaptive Deep: 3-ply open, 4-ply(<=10), 5-ply(<=5)  <-- fast & deadly!
 *   4 = Ultra Deep: 4-ply(<=13), 5-ply(<=6)
 */
int td_select_action(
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
    int *out_i1,
    int *out_i2
) {
    td_init_tables();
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
            c_apply_placement(&root, i, num1, -1, 0, &cm->ns, &cm->delta, NULL);
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta, NULL);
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

    /* Stage 1: 2-ply for all unique root candidates */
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
    double best_q2 = q2_vals[best_ui]; /* Always keep apples-to-apples 2-ply Q for reroll comparison! */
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
                       (search_mode == 3 && empty_count <= 10) ||
                       (search_mode >= 4 && empty_count <= 13);
        if (do_4ply) {
            int k4 = (search_mode >= 3) ? 4 : 3;
            if (k4 > k3) k4 = k3;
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

            /* Critical Endgame 5-ply (depth=4) when empty <= 5 (Mode 3) or <= 6 (Mode 4) */
            bool do_5ply = (search_mode == 3 && empty_count <= 5 && k4 >= 2) ||
                           (search_mode >= 4 && empty_count <= 6 && k4 >= 2);
            if (do_5ply) {
                int k5 = (k4 < 3) ? k4 : 3;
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

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) return 2;
        double thresh = (rerolls_left >= 3) ? reroll_thresh_3 : ((rerolls_left == 2) ? reroll_thresh_2 : reroll_thresh_1);
        /*
         * FIX #2: Same-Depth Exact Reroll Comparison (only when board is tight <= 9 empty!)
         * Compare 2-ply EV of a fresh piece draw against 2-ply Q of current best move (or 3-ply vs 3-ply),
         * eliminating the V2 depth mismatch that burned rerolls early!
         */
        if (thresh > 0.0 && empty_count <= 9) {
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
 * Standalone Pure-C Self-Play TD(lambda) Trainer (200-game low-noise eval!)
 * ========================================================================= */
#ifdef TD_STANDALONE

static void run_c_eval(int n_games, uint64_t seed_base, double gamma, int search_mode,
                       double *out_mean, double *out_p50, double *out_blasts) {
    int *scores = (int *)malloc((size_t)n_games * sizeof(int));
    double sum_s = 0.0, sum_b = 0.0;

    for (int g = 0; g < n_games; g++) {
        RngState rng;
        rng_seed(&rng, seed_base + (uint64_t)g * 1000003ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int score = 0, blasts = 0, turns = 0;
        while (st.empty_count > 0 && turns < 3500) {
            int is_d, n1, n2;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            int i1 = -1, i2 = -1;
            td_select_action(st.grid, st.tags, st.next_tag, st.empty_count,
                             is_d, n1, n2, 0, search_mode, gamma, 0, 0, 0, &i1, &i2);
            CState ns;
            int delta = 0, bl = 0;
            c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
            st = ns;
            score += delta;
            blasts += bl;
            turns++;
        }
        scores[g] = score;
        sum_s += score;
        sum_b += blasts;
    }

    for (int i = 0; i < n_games; i++) {
        for (int j = i + 1; j < n_games; j++) {
            if (scores[j] < scores[i]) {
                int t = scores[i]; scores[i] = scores[j]; scores[j] = t;
            }
        }
    }
    *out_mean = sum_s / n_games;
    *out_p50 = scores[n_games / 2];
    *out_blasts = sum_b / n_games;
    free(scores);
}

#define MAX_TRAJ 3200
typedef struct {
    int8_t grid[25];
    int empty;
    float reward;
    float greedy_q;
    int was_greedy;
} TrajStep;

static TrajStep TRAJ[MAX_TRAJ];

static void play_and_train_episode(
    RngState *rng,
    float lr,
    float gamma,
    float lambda,
    float eps,
    int train_ply,
    int *out_score,
    int *out_blasts
) {
    CState st;
    memset(&st, 0, sizeof(st));
    st.next_tag = 101;
    st.empty_count = 25;

    int n_traj = 0;
    int score = 0, blasts = 0, turns = 0;

    while (st.empty_count > 0 && turns < MAX_TRAJ) {
        bool open_b = has_adj_empty(st.grid);
        int is_d, n1, n2;
        draw_piece(rng, open_b, &is_d, &n1, &n2);

        CandMove cands[80];
        int nc = 0;
        if (!is_d) {
            for (int i = 0; i < 25; i++) {
                if (st.grid[i] != 0) continue;
                CandMove *cm = &cands[nc++];
                cm->i1 = i; cm->i2 = -1;
                c_apply_placement(&st, i, n1, -1, 0, &cm->ns, &cm->delta, NULL);
                cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? (double)gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
            }
        } else {
            for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                if (st.grid[a] == 0 && st.grid[b] == 0) {
                    CandMove *cm1 = &cands[nc++];
                    cm1->i1 = a; cm1->i2 = b;
                    c_apply_placement(&st, a, n1, b, n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? (double)gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    cm2->i1 = b; cm2->i2 = a;
                    c_apply_placement(&st, b, n1, a, n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? (double)gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
                }
            }
        }

        int best_idx = 0;
        double best_v = cands[0].v;
        for (int i = 1; i < nc; i++) {
            if (cands[i].v > best_v) {
                best_v = cands[i].v;
                best_idx = i;
            }
        }

        if (train_ply >= 2 && nc > 1) {
            TT_GEN++;
            if (TT_GEN == 0) { memset(TT, 0, sizeof(TT)); TT_GEN = 1; }
            int topk = (nc < 6) ? nc : 6;
            sort_top_k(cands, nc, topk);
            best_idx = 0;
            best_v = -1e18;
            for (int i = 0; i < topk; i++) {
                double q2 = (double)cands[i].delta +
                    (cands[i].ns.empty_count > 0 ? (double)gamma * td_chance_node(&cands[i].ns, 1, 2, (double)gamma) : 0.0);
                if (q2 > best_v) {
                    best_v = q2;
                    best_idx = i;
                }
            }
        }

        int chosen = best_idx;
        int is_greedy = 1;
        if (eps > 0.0f && rng_uniform(rng) < (double)eps) {
            chosen = rng_int(rng, nc);
            is_greedy = (chosen == best_idx) ? 1 : 0;
        }

        CState ns;
        int delta = 0, bl = 0;
        c_apply_placement(&st, cands[chosen].i1, n1, is_d ? cands[chosen].i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
        st = ns;
        score += delta;
        blasts += bl;
        turns++;

        TrajStep *ts = &TRAJ[n_traj++];
        memcpy(ts->grid, st.grid, 25);
        ts->empty = st.empty_count;
        ts->reward = (float)delta;
        ts->greedy_q = (float)best_v;
        ts->was_greedy = is_greedy;
    }

    float g_next = 0.0f;
    for (int t = n_traj - 2; t >= 0; t--) {
        TrajStep *next_s = &TRAJ[t + 1];
        float target;
        if (lambda <= 1e-6f || !next_s->was_greedy) {
            target = next_s->greedy_q;
        } else {
            float v_next = (next_s->empty > 0) ? td_eval_grid(next_s->grid, next_s->empty) : 0.0f;
            float boot = (next_s->empty > 0) ? ((1.0f - lambda) * v_next + lambda * g_next) : 0.0f;
            target = next_s->reward + gamma * boot;
        }
        td_update_grid(TRAJ[t].grid, TRAJ[t].empty, target, lr);
        g_next = target;
    }

    *out_score = score;
    *out_blasts = blasts;
}

int main(int argc, char **argv) {
    int total_games = 100000;
    float lr_start = 0.10f;
    float lr_end = 0.005f;
    float gamma = 0.99f;
    float lambda = 0.70f;
    float eps_start = 0.05f;
    float eps_end = 0.005f;
    int train_ply = 1;
    int eval_every = 200000;
    int eval_games = 200;
    uint64_t seed = 42;
    const char *out_path = "model_v3.bin";
    const char *final_path = NULL;
    const char *init_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) total_games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr_start = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lr-end") == 0 && i + 1 < argc) lr_end = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lambda") == 0 && i + 1 < argc) lambda = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eps") == 0 && i + 1 < argc) eps_start = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eps-end") == 0 && i + 1 < argc) eps_end = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ply") == 0 && i + 1 < argc) train_ply = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) eval_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-games") == 0 && i + 1 < argc) eval_games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--final-out") == 0 && i + 1 < argc) final_path = argv[++i];
        else if (strcmp(argv[i], "--init") == 0 && i + 1 < argc) init_path = argv[++i];
    }

    td_init_tables();
    if (init_path) {
        if (td_load_weights(init_path) != 0) {
            fprintf(stderr, "Failed to load init weights: %s\n", init_path);
            return 1;
        }
        printf("Loaded V3 init weights from %s\n", init_path);
    } else {
        td_reset_weights(0.0f);
    }

    RngState rng;
    rng_seed(&rng, seed);

    printf("START_V3 games=%d lr=%.4f->%.4f gamma=%.4f lambda=%.2f eps=%.4f->%.4f ply=%d eval_g=%d weights=%d out=%s\n",
           total_games, lr_start, lr_end, gamma, lambda, eps_start, eps_end, train_ply, eval_games, TOTAL_WEIGHTS, out_path);
    fflush(stdout);

    clock_t t0 = clock();
    double win_score = 0.0, win_blasts = 0.0;
    int win_cnt = 0;
    double best_eval = -1.0;

    for (int g = 1; g <= total_games; g++) {
        float frac = (float)(g - 1) / (float)(total_games > 1 ? total_games - 1 : 1);
        float lr = lr_start * powf(lr_end / lr_start, frac);
        float eps = eps_start + (eps_end - eps_start) * frac;

        int sc = 0, bl = 0;
        play_and_train_episode(&rng, lr, gamma, lambda, eps, train_ply, &sc, &bl);
        win_score += sc;
        win_blasts += bl;
        win_cnt++;

        if (g % eval_every == 0 || g == total_games) {
            double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
            double e1_mean = 0, e1_p50 = 0, e1_bl = 0;
            run_c_eval(eval_games, 900001ULL, (double)gamma, 0, &e1_mean, &e1_p50, &e1_bl);
            double e2_mean = 0, e2_p50 = 0, e2_bl = 0;
            run_c_eval(eval_games, 910001ULL, (double)gamma, 1, &e2_mean, &e2_p50, &e2_bl);

            const char *mark = "";
            if (e2_mean > best_eval) {
                best_eval = e2_mean;
                td_save_weights(out_path, gamma);
                mark = " *BEST*";
            }
            printf("G=%7d | t=%6.1fs (%5.0f g/s) | lr=%.4f | train=%.1f(b=%.2f) | eval1=%.1f(p50=%.0f,b=%.2f) | eval2=%.1f(p50=%.0f,b=%.2f)%s\n",
                   g, elapsed, (double)g / (elapsed > 0.01 ? elapsed : 0.01),
                   lr, win_score / win_cnt, win_blasts / win_cnt,
                   e1_mean, e1_p50, e1_bl,
                   e2_mean, e2_p50, e2_bl, mark);
            fflush(stdout);
            win_score = 0.0;
            win_blasts = 0.0;
            win_cnt = 0;
        }
    }

    if (final_path) {
        td_save_weights(final_path, gamma);
        printf("Saved final V3 weights to %s\n", final_path);
    }

    return 0;
}
#endif
