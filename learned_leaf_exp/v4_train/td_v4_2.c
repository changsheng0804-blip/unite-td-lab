/*
 * V4.2 Pure-C Self-Play TD(lambda) Trainer & Adaptive Expectimax Library
 * Isolated in learned_leaf_exp/v4_train/ — zero modifications to engine/, v3_multistage/, or v3_1_opt/.
 *
 * V4.2 Upgrades over td_v4_1.c (all configurable via CLI for clean controlled A/B):
 *   1. --feat-mode {0|1|2} (alias --feat-v5 {0|1|2}):
 *        - 0 (v4): 9 global tables (86,480 weights, N_ACTIVE=114)
 *        - 1 (v5): 12 global tables (86,740 weights, N_ACTIVE=117): +G9/G10(high_jam)/G11
 *        - 2 (v6): 14 global tables (86,836 weights, N_ACTIVE=119), grounded in E-021B 35-feature audit:
 *            * G10_v6 (96): replaces dead high_jam (AUC 0.494) with
 *                           open_same_pairs(0..11) x empty_bkt(0..3) x is_open(0..1)
 *            * G12    (32): cov_chain_num_bkt(0..3) x star_blast_ready(0..1) x empty_bkt(0..3)
 *            * G13    (64): open_pairs_bkt4(0..3) x cov_chain_all_bkt4(0..3) x empty_bkt(0..3)
 *   2. Exports td_extract_v6_debug(const int8_t *g, int out4[4]) for bit-exact Python unit verification.
 *   3. Full backward compatibility: loads UNT3 (V3, 86480), UNT4 v4 (86480), v5 (86740), and v6 (86836),
 *      and exports exact td_select_action_v31 ABI for drop-in use with v4_eval/v4_eval.py.
 *
 * Compile shared library:
 *   clang -O3 -mcpu=native -shared -fPIC -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/libtd_v4_2.dylib \
 *     learned_leaf_exp/v4_train/td_v4_2.c -lm
 *
 * Compile standalone trainer:
 *   clang -O3 -mcpu=native -Wall -Wextra -DTD_STANDALONE \
 *     -o learned_leaf_exp/v4_train/td_train_v4_2 \
 *     learned_leaf_exp/v4_train/td_v4_2.c -lm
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

/* =========================================================================
 * Board Topology, Symmetries & Exact Chance Outcomes
 * ========================================================================= */
static int NB4[25][4];
static int NB4_LEN[25];
static uint32_t NB4_MASK[25];
static int AREA3[25][9];
static int AREA3_LEN[25];
static int ADJ_EDGES[40][2];
static int NUM_ADJ_EDGES = 40;
static int SYM8[8][25];
static int MANHATTAN[25][25];

static uint64_t ZOBRIST_A[25][8];
static uint64_t ZOBRIST_B[25][8];
static uint64_t ZOBRIST_RA[4];
static uint64_t ZOBRIST_RB[4];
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

#define TOTAL_V4_WEIGHTS (OFF_G8 + SZ_G8) /* 86,480 floats, identical to V3 & V4 */

/* V4.1 Surgical Global Tables (+260 weights total) */
#define SZ_G9  (5 * 5 * 4)   /* 100: isolated_stars(0..4) x star_comps(0..4) x empty_bkt(0..3) */
#define SZ_G10 (12 * 4 * 2)  /*  96: v5=high_jam(0..11) / v6=open_same_pairs(0..11) x empty_bkt(0..3) x is_open(0..1) */
#define SZ_G11 (4 * 4 * 4)   /*  64: max_blast_cover_bkt(0..3) x n_stars_bkt(0..3) x empty_bkt(0..3) */
#define OFF_G9  (TOTAL_V4_WEIGHTS)
#define OFF_G10 (OFF_G9 + SZ_G9)
#define OFF_G11 (OFF_G10 + SZ_G10)
#define TOTAL_V5_WEIGHTS (OFF_G11 + SZ_G11) /* 86,740 floats */

/* V4.2 Cascade & Live-Pair Interaction Tables (+96 weights over V5) */
#define SZ_G12 (4 * 2 * 4)   /*  32: cov_chain_num_bkt(0..3) x star_blast_ready(0..1) x empty_bkt(0..3) */
#define SZ_G13 (4 * 4 * 4)   /*  64: open_pairs_bkt4(0..3) x cov_chain_all_bkt4(0..3) x empty_bkt(0..3) */
#define OFF_G12 (TOTAL_V5_WEIGHTS)
#define OFF_G13 (OFF_G12 + SZ_G12)
#define TOTAL_V6_WEIGHTS (OFF_G13 + SZ_G13) /* 86,836 floats */

#define N_ACTIVE_FEAT_V4 114.0f
#define N_ACTIVE_FEAT_V5 117.0f
#define N_ACTIVE_FEAT_V6 119.0f

/* Residual Reroll Value Table R(empty_bkt[4], star_bkt[3], star_conn[2], is_open[2], r[1..3]) */
#define R_CTX_COUNT (4 * 3 * 2 * 2) /* 48 contexts */
#define R_LEVELS 3
#define R_TOTAL_WEIGHTS (R_CTX_COUNT * R_LEVELS) /* 144 floats */

#define MAGIC_UNT3 0x554E5433U /* "UNT3" */
#define MAGIC_UNT4 0x554E5434U /* "UNT4" */
#define SCORE_PER_TURN_SCALE 8.33

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_weights;
    float gamma;
    float w[TOTAL_V4_WEIGHTS];
} ModelFileV3;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_base_weights;
    uint32_t n_r_weights;
    float gamma;
    int32_t reward_mode;   /* 0 = score_delta, 1 = survival (+1/turn) */
    int32_t use_r_table;   /* 0 = board-only, 1 = board + monotonic R(s, r) */
    int32_t feat_v5;       /* 0 = v4 (86480), 1 = v5 (86740), 2 = v6 (86836) */
    int32_t reserved;
} ModelHeaderV4;

static float MODELS[MAX_ENSEMBLE][TOTAL_V6_WEIGHTS];
static float R_MODELS[MAX_ENSEMBLE][R_CTX_COUNT][R_LEVELS];
static float AVG_W[TOTAL_V6_WEIGHTS];
static float AVG_G10_V5[SZ_G10];
static float AVG_DR[R_CTX_COUNT][R_LEVELS];
static float MODEL_SCALE[MAX_ENSEMBLE] = {1.0f, 1.0f, 1.0f, 1.0f};
static int SLOT_REWARD_MODE[MAX_ENSEMBLE] = {0, 0, 0, 0};
static int SLOT_FEAT_MODE[MAX_ENSEMBLE] = {0, 0, 0, 0};
static float SLOT_GAMMA[MAX_ENSEMBLE] = {0.992f, 0.992f, 0.992f, 0.992f};

#ifdef TD_STANDALONE
static double SWA_SUM_W[TOTAL_V6_WEIGHTS];
static double SWA_SUM_DR[R_CTX_COUNT][R_LEVELS];
static int SWA_COUNT = 0;
#endif

static int N_MODELS = 1;
static int BLEND_MODE = 0;
static int MODEL_REWARD_MODE = 0;
static int MODEL_USE_R_TABLE = 0;
static int MODEL_FEAT_MODE = 0; /* 0 = v4, 1 = v5, 2 = v6 */
static int HAS_MIXED_G10 = 0;   /* 1 when ensemble mixes feat_v5 (G10=high_jam) & feat_v6 (G10=open_pairs) */
static double PRUNE_M4 = 45.0;
static double PRUNE_M5 = 35.0;

typedef struct {
    uint64_t key_a;
    uint64_t key_b;
    double value;
    int8_t depth;
    int8_t beam;
    int8_t r_key;
    uint16_t gen;
} TTEntry;

static TTEntry TT[TT_SIZE];
static uint16_t TT_GEN = 1;
static double TT_LAST_GAMMA = -1.0;
static int SHIELD_KEEP = 0;
static int TT_LAST_SHIELD_KEEP = 0;
static int STRUCT_DRIFT_MODE = 0;
static int TT_LAST_STRUCT_MODE = 0;
static double STRUCT_ALPHA_MU = 0.0;
static double STRUCT_ALPHA_DEAD = 0.0;
static uint32_t TD_AREA3_MASK[25];
#define TD_INNER9_MASK ((1U<<6)|(1U<<7)|(1U<<8)|(1U<<11)|(1U<<12)|(1U<<13)|(1U<<16)|(1U<<17)|(1U<<18))

static void invalidate_tt(void) {
    TT_GEN++;
    if (TT_GEN == 0) {
        memset(TT, 0, sizeof(TT));
        TT_GEN = 1;
    }
    TT_LAST_GAMMA = -1.0;
}

static inline void count_stars_and_sockets(const int8_t *g, int *out_stars, int *out_sockets) {
    int ns = 0, sock = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == STAR_NUM) ns++;
        else if (g[i] == 0) {
            int nlen = NB4_LEN[i];
            for (int k = 0; k < nlen; k++) {
                if (g[NB4[i][k]] == STAR_NUM) { sock++; break; }
            }
        }
    }
    *out_stars = ns;
    *out_sockets = sock;
}

void td_init_tables(void) {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    int edge_idx = 0;
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            int k = 0;
            uint32_t mask = 0;
            if (x > 0) { NB4[idx][k++] = y * 5 + (x - 1); mask |= (1U << (y * 5 + (x - 1))); }
            if (x < 4) { NB4[idx][k++] = y * 5 + (x + 1); mask |= (1U << (y * 5 + (x + 1))); }
            if (y > 0) { NB4[idx][k++] = (y - 1) * 5 + x; mask |= (1U << ((y - 1) * 5 + x)); }
            if (y < 4) { NB4[idx][k++] = (y + 1) * 5 + x; mask |= (1U << ((y + 1) * 5 + x)); }
            NB4_LEN[idx] = k;
            NB4_MASK[idx] = mask;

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
    for (int r = 0; r < 4; r++) {
        ZOBRIST_RA[r] = splitmix64(&seed);
        ZOBRIST_RB[r] = splitmix64(&seed);
    }
    for (int i = 0; i < 25; i++) {
        uint32_t m = 0;
        for (int k = 0; k < AREA3_LEN[i]; k++) m |= (1U << AREA3[i][k]);
        TD_AREA3_MASK[i] = m;
    }
}

/* E-034/E-035: Spatial Sink-Coupled Calcification Potential Phi_dead(s) */
static inline double td_compute_phi_dead(const int8_t *g) {
    static const double P3[8] = {0.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0};
    uint32_t empty_mask = 0;
    int star_pos[25], n_stars = 0;
    for (int i = 0; i < 25; i++) {
        int v = g[i];
        if (v == 0) empty_mask |= (1U << i);
        else if (v == STAR_NUM) star_pos[n_stars++] = i;
    }

    uint32_t reactor_star_mask = 0, blast_mask = 0;
    if (n_stars >= 2) {
        for (int i = 0; i < n_stars; i++) {
            for (int j = i + 1; j < n_stars; j++) {
                int a = star_pos[i], b = star_pos[j];
                if (MANHATTAN[a][b] == 1) {
                    reactor_star_mask |= (1U << a) | (1U << b);
                    uint32_t socks = (NB4_MASK[a] | NB4_MASK[b]) & empty_mask;
                    uint32_t tmp = socks;
                    while (tmp) { int e = __builtin_ctz(tmp); tmp &= (tmp - 1); blast_mask |= TD_AREA3_MASK[e]; }
                    if (!socks) blast_mask |= TD_AREA3_MASK[a] | TD_AREA3_MASK[b];
                }
            }
        }
        if (reactor_star_mask == 0) {
            for (int i = 0; i < n_stars; i++) {
                for (int j = i + 1; j < n_stars; j++) {
                    int a = star_pos[i], b = star_pos[j];
                    if (MANHATTAN[a][b] == 2) {
                        uint32_t bridge = NB4_MASK[a] & NB4_MASK[b] & empty_mask;
                        if (bridge) {
                            reactor_star_mask |= (1U << a) | (1U << b);
                            uint32_t tmp = bridge;
                            while (tmp) { int e = __builtin_ctz(tmp); tmp &= (tmp - 1); blast_mask |= TD_AREA3_MASK[e]; }
                        }
                    }
                }
            }
        }
        if (blast_mask == 0) {
            int best_s = star_pos[0], best_d = MANHATTAN[star_pos[0]][12];
            for (int i = 1; i < n_stars; i++) {
                int d = MANHATTAN[star_pos[i]][12];
                if (d < best_d) { best_d = d; best_s = star_pos[i]; }
            }
            reactor_star_mask = (1U << best_s);
            blast_mask = TD_AREA3_MASK[best_s];
        }
    } else if (n_stars == 1) {
        reactor_star_mask = (1U << star_pos[0]);
        blast_mask = TD_AREA3_MASK[star_pos[0]] | TD_INNER9_MASK;
    } else {
        blast_mask = TD_INNER9_MASK;
    }

    uint32_t visited = empty_mask;
    double phi_dead = 0.0;
    for (int i = 0; i < 25; i++) {
        if (visited & (1U << i)) continue;
        int val = g[i];
        uint32_t frontier = (1U << i);
        visited |= (1U << i);
        uint32_t comp_mask = 0, adj_all = 0;
        int sz = 0;
        while (frontier) {
            int cur = __builtin_ctz(frontier);
            frontier &= (frontier - 1);
            comp_mask |= (1U << cur);
            sz++;
            uint32_t nbm = NB4_MASK[cur];
            adj_all |= nbm;
            uint32_t cand = nbm & ~visited;
            while (cand) {
                int nb = __builtin_ctz(cand);
                cand &= (cand - 1);
                if (g[nb] == val) { visited |= (1U << nb); frontier |= (1U << nb); }
            }
        }
        if (val < 4) continue;
        uint32_t emp_nb = adj_all & empty_mask;
        if (val == STAR_NUM) {
            uint32_t stray = comp_mask & ~reactor_star_mask;
            if (stray) {
                phi_dead += P3[STAR_NUM] * (1.25 * __builtin_popcount(stray & ~blast_mask)
                                          + 0.35 * __builtin_popcount(stray & blast_mask));
            }
            continue;
        }
        int c_out = __builtin_popcount(comp_mask & ~blast_mask);
        int c_in  = sz - c_out;
        double omega_out = (emp_nb == 0) ? 1.50 : (((emp_nb & TD_INNER9_MASK) == 0) ? ((sz == 1) ? 1.00 : 0.55) : ((sz == 1) ? 0.30 : 0.05));
        double omega_in  = (emp_nb == 0) ? 0.25 : 0.0;
        phi_dead += P3[val] * (omega_out * c_out + omega_in * c_in);
    }
    return phi_dead;
}

static inline uint32_t feat_mode_n_weights(int feat_mode) {
    if (feat_mode >= 2) return TOTAL_V6_WEIGHTS;
    if (feat_mode == 1) return TOTAL_V5_WEIGHTS;
    return TOTAL_V4_WEIGHTS;
}

static inline int feat_mode_n_globals(int feat_mode) {
    if (feat_mode >= 2) return 14;
    if (feat_mode == 1) return 12;
    return 9;
}

static inline float feat_mode_n_active(int feat_mode) {
    if (feat_mode >= 2) return N_ACTIVE_FEAT_V6;
    if (feat_mode == 1) return N_ACTIVE_FEAT_V5;
    return N_ACTIVE_FEAT_V4;
}

static void rebuild_avg_weights(void) {
    int has_v5 = 0, has_v6 = 0;
    int max_fm = 0;
    for (int m = 0; m < N_MODELS; m++) {
        if (SLOT_FEAT_MODE[m] == 1) has_v5 = 1;
        if (SLOT_FEAT_MODE[m] >= 2) has_v6 = 1;
        if (SLOT_FEAT_MODE[m] > max_fm) max_fm = SLOT_FEAT_MODE[m];
    }
    MODEL_FEAT_MODE = max_fm;
    HAS_MIXED_G10 = (has_v5 && has_v6) ? 1 : 0;

    float inv = 1.0f / (float)N_MODELS;
    for (int i = 0; i < TOTAL_V6_WEIGHTS; i++) {
        float s = 0.0f;
        for (int m = 0; m < N_MODELS; m++) s += MODELS[m][i] * MODEL_SCALE[m];
        AVG_W[i] = s * inv;
    }
    memset(AVG_G10_V5, 0, sizeof(AVG_G10_V5));
    if (HAS_MIXED_G10) {
        for (int i = 0; i < SZ_G10; i++) {
            float s5 = 0.0f, s6 = 0.0f;
            for (int m = 0; m < N_MODELS; m++) {
                if (SLOT_FEAT_MODE[m] == 1) s5 += MODELS[m][OFF_G10 + i] * MODEL_SCALE[m];
                else if (SLOT_FEAT_MODE[m] >= 2) s6 += MODELS[m][OFF_G10 + i] * MODEL_SCALE[m];
            }
            AVG_G10_V5[i] = s5 * inv;
            AVG_W[OFF_G10 + i] = s6 * inv;
        }
    }
    for (int c = 0; c < R_CTX_COUNT; c++) {
        for (int l = 0; l < R_LEVELS; l++) {
            float s = 0.0f;
            for (int m = 0; m < N_MODELS; m++) s += R_MODELS[m][c][l] * MODEL_SCALE[m];
            AVG_DR[c][l] = s * inv;
        }
    }
    invalidate_tt();
}

void td_reset_weights(float init_bias) {
    memset(MODELS[0], 0, sizeof(MODELS[0]));
    memset(R_MODELS[0], 0, sizeof(R_MODELS[0]));
    MODELS[0][0] = init_bias;
    MODELS[0][PHASE_STRIDE] = init_bias;
    MODEL_SCALE[0] = 1.0f;
    SLOT_REWARD_MODE[0] = 0;
    SLOT_FEAT_MODE[0] = 0;
    SLOT_GAMMA[0] = 0.992f;
    N_MODELS = 1;
    rebuild_avg_weights();
}

static int save_weights_buf(
    const char *path, const float *w_buf, const float dr_buf[R_CTX_COUNT][R_LEVELS],
    float gamma, int reward_mode, int use_r_table, int feat_mode
) {
    ModelHeaderV4 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MAGIC_UNT4;
    hdr.version = (feat_mode >= 2) ? 6U : ((feat_mode == 1) ? 5U : 4U);
    hdr.n_base_weights = feat_mode_n_weights(feat_mode);
    hdr.n_r_weights = R_TOTAL_WEIGHTS;
    hdr.gamma = gamma;
    hdr.reward_mode = reward_mode;
    hdr.use_r_table = use_r_table;
    hdr.feat_v5 = feat_mode;

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -2; }
    if (fwrite(w_buf, sizeof(float), hdr.n_base_weights, fp) != hdr.n_base_weights) { fclose(fp); return -2; }
    if (fwrite(dr_buf, sizeof(float), R_TOTAL_WEIGHTS, fp) != R_TOTAL_WEIGHTS) { fclose(fp); return -2; }
    fclose(fp);
    return 0;
}

int td_save_weights_v4(const char *path, float gamma, int reward_mode, int use_r_table) {
    return save_weights_buf(path, MODELS[0], R_MODELS[0], gamma, reward_mode, use_r_table, MODEL_FEAT_MODE);
}

int td_load_weights_slot(const char *path, int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return -3;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint32_t magic = 0;
    if (fread(&magic, sizeof(magic), 1, fp) != 1) {
        fclose(fp);
        return -2;
    }
    rewind(fp);

    memset(MODELS[slot], 0, sizeof(MODELS[slot]));
    memset(R_MODELS[slot], 0, sizeof(R_MODELS[slot]));
    MODEL_SCALE[slot] = 1.0f;
    SLOT_REWARD_MODE[slot] = 0;
    SLOT_GAMMA[slot] = 0.992f;

    if (magic == MAGIC_UNT4) {
        ModelHeaderV4 hdr;
        if (fread(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -2; }
        if ((hdr.n_base_weights != TOTAL_V4_WEIGHTS &&
             hdr.n_base_weights != TOTAL_V5_WEIGHTS &&
             hdr.n_base_weights != TOTAL_V6_WEIGHTS) ||
            hdr.n_r_weights != R_TOTAL_WEIGHTS) {
            fclose(fp);
            return -2;
        }
        if (fread(MODELS[slot], sizeof(float), hdr.n_base_weights, fp) != hdr.n_base_weights) {
            fclose(fp);
            return -2;
        }
        if (fread(R_MODELS[slot], sizeof(float), R_TOTAL_WEIGHTS, fp) != R_TOTAL_WEIGHTS) {
            fclose(fp);
            return -2;
        }
        fclose(fp);
        int fm = 0;
        if (hdr.n_base_weights == TOTAL_V6_WEIGHTS || hdr.feat_v5 >= 2) fm = 2;
        else if (hdr.n_base_weights == TOTAL_V5_WEIGHTS || hdr.feat_v5 == 1) fm = 1;
        SLOT_REWARD_MODE[slot] = hdr.reward_mode;
        SLOT_FEAT_MODE[slot] = fm;
        SLOT_GAMMA[slot] = hdr.gamma;
        if (slot == 0) {
            MODEL_REWARD_MODE = hdr.reward_mode;
            MODEL_USE_R_TABLE = hdr.use_r_table;
            MODEL_FEAT_MODE = fm;
        } else {
            if (MODEL_REWARD_MODE == 0 && hdr.reward_mode == 1) {
                MODEL_SCALE[slot] = (float)SCORE_PER_TURN_SCALE;
            } else if (MODEL_REWARD_MODE == 1 && hdr.reward_mode == 0) {
                MODEL_SCALE[slot] = (float)(1.0 / SCORE_PER_TURN_SCALE);
            }
        }
        rebuild_avg_weights();
        return 0;
    } else if (magic == MAGIC_UNT3) {
        ModelFileV3 mf;
        size_t rd = fread(&mf, sizeof(mf), 1, fp);
        fclose(fp);
        if (rd != 1 || mf.n_weights != TOTAL_V4_WEIGHTS) return -2;
        memcpy(MODELS[slot], mf.w, TOTAL_V4_WEIGHTS * sizeof(float));
        SLOT_REWARD_MODE[slot] = 0;
        SLOT_FEAT_MODE[slot] = 0;
        SLOT_GAMMA[slot] = mf.gamma;
        if (slot == 0) {
            MODEL_REWARD_MODE = 0;
            MODEL_USE_R_TABLE = 0;
            MODEL_FEAT_MODE = 0;
        } else if (MODEL_REWARD_MODE == 1) {
            MODEL_SCALE[slot] = (float)(1.0 / SCORE_PER_TURN_SCALE);
        }
        rebuild_avg_weights();
        return 0;
    }

    fclose(fp);
    return -4;
}

int td_load_weights(const char *path) {
    int rc = td_load_weights_slot(path, 0);
    if (rc == 0) {
        N_MODELS = 1;
        rebuild_avg_weights();
    }
    return rc;
}

void td_set_ensemble_count(int count) {
    if (count < 1) count = 1;
    if (count > MAX_ENSEMBLE) count = MAX_ENSEMBLE;
    N_MODELS = count;
    rebuild_avg_weights();
}

void td_set_slot_scale(int slot, double scale) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return;
    MODEL_SCALE[slot] = (float)scale;
    rebuild_avg_weights();
}

double td_get_slot_scale(int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return 1.0;
    return (double)MODEL_SCALE[slot];
}

double td_get_slot_gamma(int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return 0.992;
    return (double)SLOT_GAMMA[slot];
}

int td_get_slot_reward_mode(int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return 0;
    return SLOT_REWARD_MODE[slot];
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

void td_set_use_r_table(int enabled) {
    int v = enabled ? 1 : 0;
    if (MODEL_USE_R_TABLE != v) {
        MODEL_USE_R_TABLE = v;
        invalidate_tt();
    }
}

int td_get_reward_mode(void) { return MODEL_REWARD_MODE; }
int td_get_use_r_table(void) { return MODEL_USE_R_TABLE; }
int td_get_feat_v5(void) { return MODEL_FEAT_MODE; }
int td_get_feat_mode(void) { return MODEL_FEAT_MODE; }

/* =========================================================================
 * N-Tuple + Global Evaluation (9 base + 3 optional V5) + R(s, r)
 * ========================================================================= */
static inline int idx4(const int8_t *g, const int p[4]) {
    return ((int)g[p[0]] << 9) | ((int)g[p[1]] << 6) | ((int)g[p[2]] << 3) | (int)g[p[3]];
}

static inline int idx3(const int8_t *g, const int p[3]) {
    return ((int)g[p[0]] << 6) | ((int)g[p[1]] << 3) | (int)g[p[2]];
}

static inline int empty_bucket4(int empty_count) {
    return (empty_count <= 4) ? 0 : ((empty_count <= 7) ? 1 : ((empty_count <= 10) ? 2 : 3));
}

static inline int r_context_index(int empty_count, int n_stars, int star_pairs, int is_open) {
    int eb = empty_bucket4(empty_count);
    int sb = (n_stars == 0) ? 0 : ((n_stars == 1) ? 1 : 2);
    int sc = (star_pairs > 0) ? 1 : 0;
    return (((eb * 3 + sb) * 2 + sc) * 2) + (is_open ? 1 : 0);
}

static inline float eval_r_table(const float dr[R_CTX_COUNT][R_LEVELS], int ctx, int r_rem) {
    if (r_rem <= 0) return 0.0f;
    if (r_rem > 3) r_rem = 3;
    float v = dr[ctx][0];
    if (r_rem >= 2) v += dr[ctx][1];
    if (r_rem >= 3) v += dr[ctx][2];
    return v;
}

static inline void extract_v6_signals(
    const int8_t *g,
    int *out_open_pairs,
    int *out_cov_chain_num,
    int *out_cov_chain_all,
    int *out_star_blast_ready
) {
    uint32_t empty_mask = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == 0) empty_mask |= (1U << i);
    }

    int8_t cell_comp[25];
    uint8_t comp_val[25];
    uint8_t comp_sz[25];
    int n_comps = 0;
    int open_pairs = 0;
    uint32_t visited = empty_mask;

    for (int i = 0; i < 25; i++) {
        if (visited & (1U << i)) continue;
        int val = g[i];
        int cid = n_comps++;
        uint32_t frontier = (1U << i);
        visited |= (1U << i);
        int sz = 0;
        uint32_t adj_all = 0;

        while (frontier) {
            int cur = __builtin_ctz(frontier);
            frontier &= (frontier - 1);
            cell_comp[cur] = (int8_t)cid;
            sz++;
            uint32_t nbm = NB4_MASK[cur];
            adj_all |= nbm;
            uint32_t cand = nbm & ~visited;
            while (cand) {
                int nb = __builtin_ctz(cand);
                cand &= (cand - 1);
                if (g[nb] == val) {
                    visited |= (1U << nb);
                    frontier |= (1U << nb);
                }
            }
        }
        comp_val[cid] = (uint8_t)val;
        comp_sz[cid] = (uint8_t)sz;
        if (val >= 1 && val <= 6 && sz >= 2 && (adj_all & empty_mask)) {
            open_pairs++;
        }
    }

    unsigned int chain_mask = 0;
    uint32_t em = empty_mask;
    while (em) {
        int e = __builtin_ctz(em);
        em &= (em - 1);

        int adj_sz[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int8_t seen_c[4];
        int n_seen = 0;
        int nlen = NB4_LEN[e];
        for (int k = 0; k < nlen; k++) {
            int nb = NB4[e][k];
            int v = g[nb];
            if (v == 0) continue;
            int8_t cid = cell_comp[nb];
            bool dup = false;
            for (int j = 0; j < n_seen; j++) {
                if (seen_c[j] == cid) { dup = true; break; }
            }
            if (!dup) {
                seen_c[n_seen++] = cid;
                adj_sz[v] += comp_sz[cid];
            }
        }
        for (int v = 1; v <= 6; v++) {
            if (adj_sz[v] >= 2 && adj_sz[v + 1] >= 2) {
                chain_mask |= (1U << v);
            }
        }
    }

    int cov_num = __builtin_popcount(chain_mask & 0x3EU); /* bits 1..5 */
    int star_ready = (int)((chain_mask >> 6) & 1U);      /* bit 6 */
    *out_open_pairs = open_pairs;
    *out_cov_chain_num = cov_num;
    *out_cov_chain_all = cov_num + star_ready;
    *out_star_blast_ready = star_ready;
}

void td_extract_v6_debug(const int8_t *g, int out4[4]) {
    td_init_tables();
    extract_v6_signals(g, &out4[0], &out4[1], &out4[2], &out4[3]);
}

static inline void compute_global_indices_and_rctx(
    const int8_t *g, int empty_count, int phase, int feat_mode,
    int out_k[14], int *out_rctx, int *out_g10_v5_idx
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

    if (feat_mode >= 1) {
        int eb = empty_bucket4(empty_count);
        int isolated_stars = 0;
        int star_comps = 0;
        int max_cover = 0;

        if (n_stars == 1) {
            isolated_stars = 1;
            star_comps = 1;
        } else if (n_stars >= 2) {
            uint8_t parent[25];
            uint8_t sz[25];
            for (int i = 0; i < n_stars; i++) {
                parent[i] = (uint8_t)i;
                sz[i] = 1;
            }
            for (int i = 0; i < n_stars; i++) {
                int pi = star_pos[i];
                for (int j = i + 1; j < n_stars; j++) {
                    if (MANHATTAN[pi][star_pos[j]] == 1) {
                        uint8_t ri = (uint8_t)i;
                        while (parent[ri] != ri) ri = parent[ri];
                        uint8_t rj = (uint8_t)j;
                        while (parent[rj] != rj) rj = parent[rj];
                        if (ri != rj) {
                            parent[rj] = ri;
                            sz[ri] = (uint8_t)(sz[ri] + sz[rj]);
                        }
                    }
                }
                int cov = 0;
                int alen = AREA3_LEN[pi];
                for (int a = 0; a < alen; a++) {
                    if (g[AREA3[pi][a]] != 0) cov++;
                }
                if (cov > max_cover) max_cover = cov;
            }
            for (int i = 0; i < n_stars; i++) {
                if (parent[i] == (uint8_t)i) {
                    star_comps++;
                    if (sz[i] == 1) isolated_stars++;
                }
            }
        }

        int iso_b = (isolated_stars > 4) ? 4 : isolated_stars;
        int cmp_b = (star_comps > 4) ? 4 : star_comps;
        int cov_b = (max_cover == 0) ? 0 : ((max_cover <= 4) ? 1 : ((max_cover <= 7) ? 2 : 3));
        int ns_b  = (n_stars > 3) ? 3 : n_stars;

        out_k[9]  = OFF_G9  + (iso_b * 5 + cmp_b) * 4 + eb;
        out_k[11] = OFF_G11 + (cov_b * 4 + ns_b) * 4 + eb;

        int jam_b = n_stars + n_high;
        if (jam_b > 11) jam_b = 11;
        int g10_v5_local = (jam_b * 4 + eb) * 2 + is_open;
        if (out_g10_v5_idx) *out_g10_v5_idx = g10_v5_local;

        if (feat_mode == 1) {
            out_k[10] = OFF_G10 + g10_v5_local;
        } else {
            int open_pairs = 0, cov_num = 0, cov_all = 0, star_ready = 0;
            extract_v6_signals(g, &open_pairs, &cov_num, &cov_all, &star_ready);

            int op_b12 = (open_pairs > 11) ? 11 : open_pairs;
            int op_b4  = (open_pairs <= 1) ? 0 : ((open_pairs <= 3) ? 1 : ((open_pairs <= 5) ? 2 : 3));
            int cn_b4  = (cov_num > 3) ? 3 : cov_num;
            int ca_b4  = (cov_all > 3) ? 3 : cov_all;

            out_k[10] = OFF_G10 + (op_b12 * 4 + eb) * 2 + is_open;
            out_k[12] = OFF_G12 + (cn_b4 * 2 + star_ready) * 4 + eb;
            out_k[13] = OFF_G13 + (op_b4 * 4 + ca_b4) * 4 + eb;
        }
    }

    if (out_rctx) *out_rctx = r_context_index(empty_count, n_stars, star_pairs, is_open);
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

static inline float eval_board_and_r_from_buf(
    const float *W, const float dr[R_CTX_COUNT][R_LEVELS],
    const int8_t *g, int empty_count, int r_rem, int use_r
) {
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
    int phase = (empty_count >= 9) ? 1 : 0;
    int feat_mode = MODEL_FEAT_MODE;
    int gk[14];
    int rctx = 0;
    int g10_v5_idx = 0;
    compute_global_indices_and_rctx(g, empty_count, phase, feat_mode, gk, &rctx, &g10_v5_idx);

    float v = 0.0f;
    int n_glob = feat_mode_n_globals(feat_mode);
    for (int i = 0; i < n_glob; i++) {
        if (i == 7 && BLEND_MODE != 0 && w_open > 0.0f && w_open < 1.0f) {
            int g7_base = gk[7] - phase;
            v += (1.0f - w_open) * W[g7_base] + w_open * W[g7_base + 1];
        } else {
            v += W[gk[i]];
        }
    }
    if (HAS_MIXED_G10 && W == AVG_W) {
        v += AVG_G10_V5[g10_v5_idx];
    }
    if (w_open <= 0.0f) v += eval_phase_part(W, g, 0);
    else if (w_open >= 1.0f) v += eval_phase_part(W, g, 1);
    else v += (1.0f - w_open) * eval_phase_part(W, g, 0) + w_open * eval_phase_part(W, g, 1);

    if (use_r && r_rem > 0) {
        v += eval_r_table(dr, rctx, r_rem);
    }
    return v;
}

float td_eval_grid(const int8_t *g, int empty_count) {
    return eval_board_and_r_from_buf(AVG_W, AVG_DR, g, empty_count, 0, 0);
}

float td_eval_grid_r(const int8_t *g, int empty_count, int r_rem) {
    return eval_board_and_r_from_buf(AVG_W, AVG_DR, g, empty_count, r_rem, MODEL_USE_R_TABLE);
}

#ifdef TD_STANDALONE
static void td_update_grid_v4(
    const int8_t *g, int empty_count, int r_rem,
    float target, float lr, float err_clip, int use_r
) {
    if (empty_count <= 0) return;
    int phase = (empty_count >= 9) ? 1 : 0;
    int feat_mode = MODEL_FEAT_MODE;
    int gk[14];
    int rctx = 0;
    compute_global_indices_and_rctx(g, empty_count, phase, feat_mode, gk, &rctx, NULL);

    float *W = MODELS[0];
    float pred = eval_phase_part(W, g, phase);
    int n_glob = feat_mode_n_globals(feat_mode);
    for (int i = 0; i < n_glob; i++) pred += W[gk[i]];
    if (use_r && r_rem > 0) pred += eval_r_table(R_MODELS[0], rctx, r_rem);

    float err = target - pred;
    if (err > err_clip) err = err_clip;
    else if (err < -err_clip) err = -err_clip;

    float n_act = feat_mode_n_active(feat_mode);
    float step = (lr / n_act) * err;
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
    for (int i = 0; i < n_glob; i++) W[gk[i]] += step;

    if (use_r && r_rem > 0) {
        int rr = (r_rem > 3) ? 3 : r_rem;
        float r_step = (lr * 0.25f / (float)rr) * err;
        float max_dr = (MODEL_REWARD_MODE == 1) ? 80.0f : 500.0f;
        for (int j = 0; j < rr; j++) {
            float nv = R_MODELS[0][rctx][j] + r_step;
            if (nv < 0.0f) nv = 0.0f;
            else if (nv > max_dr) nv = max_dr;
            R_MODELS[0][rctx][j] = nv;
        }
    }
}
#endif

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

#include "v5_tiny_net.h"

static V5TinyNet V5_NET;
static int V5_NET_LOADED = 0;
static int V5_NET_KIND = 0;
static float V5_NET_SCALE = 1.0f;

int td_load_v5_net(const char *path) {
    int kind = 0; float sc = 1.0f;
    int rc = v5_load_net(path, &V5_NET, &kind, &sc);
    if (rc == 0) { V5_NET_LOADED = 1; V5_NET_KIND = kind; V5_NET_SCALE = sc; }
    return rc;
}

static void ensure_v5_net_loaded_from_env(void) {
    if (V5_NET_LOADED) return;
    const char *p = getenv("UNITE_V5_NET_PATH");
    if (p && p[0]) td_load_v5_net(p);
}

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
        if (out_blasts) *out_blasts = 0;
        return;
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

static inline double step_reward_val(int score_delta, int next_empty) {
    if (MODEL_REWARD_MODE == 1) {
        return (next_empty > 0) ? 1.0 : 0.0;
    }
    return (double)score_delta;
}

static inline double eval_leaf_single(
    const float *W, const float dr[R_CTX_COUNT][R_LEVELS],
    const CState *st, int idx1, int n1, int r_rem, int use_r, double gamma
) {
    if (!has_same_neighbor(st->grid, idx1, n1)) {
        int ec = st->empty_count - 1;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        return step_reward_val(0, ec) + gamma * (double)eval_board_and_r_from_buf(W, dr, tmp, ec, r_rem, use_r);
    }
    CState ns;
    int d;
    c_apply_placement(st, idx1, n1, -1, 0, &ns, &d, NULL);
    return step_reward_val(d, ns.empty_count) +
           (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, ns.grid, ns.empty_count, r_rem, use_r) : 0.0);
}

static inline double eval_leaf_double(
    const float *W, const float dr[R_CTX_COUNT][R_LEVELS],
    const CState *st, int idx1, int n1, int idx2, int n2, int r_rem, int use_r, double gamma
) {
    if (!has_same_neighbor(st->grid, idx1, n1) && !has_same_neighbor(st->grid, idx2, n2)) {
        int ec = st->empty_count - 2;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        tmp[idx2] = (int8_t)n2;
        return step_reward_val(0, ec) + gamma * (double)eval_board_and_r_from_buf(W, dr, tmp, ec, r_rem, use_r);
    }
    CState ns;
    int d;
    c_apply_placement(st, idx1, n1, idx2, n2, &ns, &d, NULL);
    return step_reward_val(d, ns.empty_count) +
           (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, ns.grid, ns.empty_count, r_rem, use_r) : 0.0);
}

/* =========================================================================
 * Expectimax Search with Persistent r-Aware TT & Smart Margin Pruning
 * ========================================================================= */
static inline void compute_hash_r(const int8_t *grid, int r_key, uint64_t *ha, uint64_t *hb) {
    uint64_t a = ZOBRIST_RA[r_key & 3];
    uint64_t b = ZOBRIST_RB[r_key & 3];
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

static double td_chance_node_buf(
    const float *W, const float dr[R_CTX_COUNT][R_LEVELS],
    const CState *st, int r_rem, int use_r, int depth, int beam_inner, double gamma
) {
    if (st->empty_count == 0) return 0.0;

    int r_key = use_r ? (r_rem < 0 ? 0 : (r_rem > 3 ? 3 : r_rem)) : 0;
    uint64_t ha, hb;
    compute_hash_r(st->grid, r_key, &ha, &hb);
    TTEntry *slot = &TT[ha & TT_MASK];
    int8_t bkey = (depth <= 1) ? 0 : (int8_t)beam_inner;
    if (slot->gen == TT_GEN && slot->key_a == ha && slot->key_b == hb &&
        slot->depth == depth && slot->beam == bkey && slot->r_key == r_key) {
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
    double mu1 = 0.0;

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1;
        int n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;

        if (depth <= 1) {
            double best_v = -1e18;
            if (STRUCT_DRIFT_MODE != 2) {
                if (!is_d) {
                    for (int k = 0; k < n_emp; k++) {
                        double v = eval_leaf_single(W, dr, st, empties[k], n1, r_key, use_r, gamma);
                        if (v > best_v) best_v = v;
                    }
                } else {
                    for (int k = 0; k < n_adj; k++) {
                        double v1 = eval_leaf_double(W, dr, st, adj_a[k], n1, adj_b[k], n2, r_key, use_r, gamma);
                        if (v1 > best_v) best_v = v1;
                        double v2 = eval_leaf_double(W, dr, st, adj_b[k], n1, adj_a[k], n2, r_key, use_r, gamma);
                        if (v2 > best_v) best_v = v2;
                    }
                }
            } else {
                int max_rec = 0;
                if (!is_d) {
                    for (int k = 0; k < n_emp; k++) {
                        int idx1 = empties[k];
                        if (!has_same_neighbor(st->grid, idx1, n1)) {
                            int ec = st->empty_count - 1;
                            if (ec <= 0) {
                                if (0.0 > best_v) best_v = 0.0;
                            } else {
                                int8_t tmp[25];
                                memcpy(tmp, st->grid, 25);
                                tmp[idx1] = (int8_t)n1;
                                double v = step_reward_val(0, ec) + gamma * (double)eval_board_and_r_from_buf(W, dr, tmp, ec, r_key, use_r);
                                if (v > best_v) best_v = v;
                            }
                        } else {
                            CState ns; int d = 0;
                            c_apply_placement(st, idx1, n1, -1, 0, &ns, &d, NULL);
                            int rec = ns.empty_count - st->empty_count + 1;
                            if (rec > max_rec) max_rec = rec;
                            double v = step_reward_val(d, ns.empty_count) + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, ns.grid, ns.empty_count, r_key, use_r) : 0.0);
                            if (v > best_v) best_v = v;
                        }
                    }
                } else {
                    for (int k = 0; k < n_adj; k++) {
                        int pairs[2][2] = {{adj_a[k], adj_b[k]}, {adj_b[k], adj_a[k]}};
                        for (int dir = 0; dir < 2; dir++) {
                            int i1 = pairs[dir][0], i2 = pairs[dir][1];
                            if (!has_same_neighbor(st->grid, i1, n1) && !has_same_neighbor(st->grid, i2, n2)) {
                                int ec = st->empty_count - 2;
                                if (ec <= 0) {
                                    if (0.0 > best_v) best_v = 0.0;
                                } else {
                                    int8_t tmp[25]; memcpy(tmp, st->grid, 25); tmp[i1] = (int8_t)n1; tmp[i2] = (int8_t)n2;
                                    double v = step_reward_val(0, ec) + gamma * (double)eval_board_and_r_from_buf(W, dr, tmp, ec, r_key, use_r);
                                    if (v > best_v) best_v = v;
                                }
                            } else {
                                CState ns; int d = 0;
                                c_apply_placement(st, i1, n1, i2, n2, &ns, &d, NULL);
                                int rec = ns.empty_count - st->empty_count + 2;
                                if (rec > max_rec) max_rec = rec;
                                double v = step_reward_val(d, ns.empty_count) + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, ns.grid, ns.empty_count, r_key, use_r) : 0.0);
                                if (v > best_v) best_v = v;
                            }
                        }
                    }
                }
                mu1 += prob * (double)max_rec;
            }
            ev += prob * best_v;
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = step_reward_val(cm->delta, cm->ns.empty_count) +
                            (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, cm->ns.grid, cm->ns.empty_count, r_key, use_r) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = step_reward_val(cm1->delta, cm1->ns.empty_count) +
                             (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, cm1->ns.grid, cm1->ns.empty_count, r_key, use_r) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = step_reward_val(cm2->delta, cm2->ns.empty_count) +
                             (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(W, dr, cm2->ns.grid, cm2->ns.empty_count, r_key, use_r) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            if (SHIELD_KEEP && st->empty_count <= 9 && nc > topk) {
                bool has_sh = false;
                for (int k = 0; k < topk; k++) {
                    if (cands[k].ns.empty_count >= 2 && !has_adj_empty(cands[k].ns.grid)) { has_sh = true; break; }
                }
                if (!has_sh) {
                    int best_sh = -1;
                    double best_sh_v = -1e18;
                    for (int k = topk; k < nc; k++) {
                        if (cands[k].ns.empty_count >= 2 && !has_adj_empty(cands[k].ns.grid)) {
                            if (cands[k].v > best_sh_v) { best_sh_v = cands[k].v; best_sh = k; }
                        }
                    }
                    if (best_sh >= 0) {
                        CandMove tmp = cands[topk]; cands[topk] = cands[best_sh]; cands[best_sh] = tmp;
                        topk++;
                    }
                }
            }
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = step_reward_val(cm->delta, cm->ns.empty_count) +
                           (cm->ns.empty_count > 0 ? gamma * td_chance_node_buf(W, dr, &cm->ns, r_key, use_r, depth - 1, 2, gamma) : 0.0);
                if (q > best_q) best_q = q;
            }
            ev += prob * best_q;
        }
    }

    if (depth <= 1 && STRUCT_DRIFT_MODE > 0) {
        if (STRUCT_DRIFT_MODE == 2) ev += STRUCT_ALPHA_MU * mu1;
        ev -= STRUCT_ALPHA_DEAD * td_compute_phi_dead(st->grid);
    }

    slot->key_a = ha;
    slot->key_b = hb;
    slot->value = ev;
    slot->depth = (int8_t)depth;
    slot->beam = bkey;
    slot->r_key = (int8_t)r_key;
    slot->gen = TT_GEN;
    return ev;
}

/* E-025: Fast turn-aligned CRN 1-ply rollout value for rot-zone tiebreaking */
static double crn_rollout_value(
    const CState *start_st, int init_rr, int use_r, double gamma,
    uint64_t root_seed, int n_rollouts, int horizon
) {
    double sum_ret = 0.0;
    for (int r = 0; r < n_rollouts; r++) {
        CState st = *start_st;
        int rr = init_rr;
        double disc = 1.0;
        double ret = 0.0;
        uint64_t r_salt = root_seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

        for (int step = 0; step < horizon; step++) {
            if (st.empty_count <= 0) break;
            RngState rng;
            rng_seed(&rng, r_salt ^ ((uint64_t)(step + 1) * 0xbf58476d1ce4e5b9ULL));
            bool open_b = has_adj_empty(st.grid);
            int is_d, n1, n2;
            draw_piece(&rng, open_b, &is_d, &n1, &n2);

            int rr_used_turn = 0;
            while (true) {
                int best_i1 = -1, best_i2 = -1;
                double best_v = -1e18;
                int r_key = use_r ? (rr < 0 ? 0 : (rr > 3 ? 3 : rr)) : 0;

                if (!is_d) {
                    for (int i = 0; i < 25; i++) {
                        if (st.grid[i] != 0) continue;
                        double v = eval_leaf_single(AVG_W, AVG_DR, &st, i, n1, r_key, use_r, gamma);
                        if (v > best_v) { best_v = v; best_i1 = i; best_i2 = -1; }
                    }
                } else {
                    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                        if (st.grid[a] == 0 && st.grid[b] == 0) {
                            double v1 = eval_leaf_double(AVG_W, AVG_DR, &st, a, n1, b, n2, r_key, use_r, gamma);
                            if (v1 > best_v) { best_v = v1; best_i1 = a; best_i2 = b; }
                            double v2 = eval_leaf_double(AVG_W, AVG_DR, &st, b, n1, a, n2, r_key, use_r, gamma);
                            if (v2 > best_v) { best_v = v2; best_i1 = b; best_i2 = a; }
                        }
                    }
                }
                if (best_i1 < 0) { st.empty_count = 0; break; }
                CState ns;
                int delta = 0;
                c_apply_placement(&st, best_i1, n1, is_d ? best_i2 : -1, is_d ? n2 : 0, &ns, &delta, NULL);
                if (ns.empty_count == 0 && rr > 0 && rr_used_turn < 3) {
                    rr--;
                    rr_used_turn++;
                    draw_piece(&rng, open_b, &is_d, &n1, &n2);
                    continue;
                }
                st = ns;
                ret += disc * step_reward_val(delta, st.empty_count);
                disc *= gamma;
                break;
            }
        }
        if (st.empty_count > 0) {
            int r_key = use_r ? (rr < 0 ? 0 : (rr > 3 ? 3 : rr)) : 0;
            ret += disc * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, st.grid, st.empty_count, r_key, use_r);
        }
        sum_ret += ret;
    }
    return sum_ret / (double)n_rollouts;
}

/* Drop-in ABI compatible with v4_eval/v4_eval.py */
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
    int want_shield = (search_mode == 13) ? 1 : 0;
    int want_struct = (search_mode == 17) ? 1
                    : ((search_mode == 18) ? 2
                    : ((search_mode == 19 && empty_count >= 8) ? 1 : 0));
    if (fabs(gamma - TT_LAST_GAMMA) > 1e-12 || want_shield != TT_LAST_SHIELD_KEEP || want_struct != TT_LAST_STRUCT_MODE) {
        invalidate_tt();
        TT_LAST_GAMMA = gamma;
        TT_LAST_SHIELD_KEEP = want_shield;
        TT_LAST_STRUCT_MODE = want_struct;
    }
    SHIELD_KEEP = want_shield;
    STRUCT_DRIFT_MODE = want_struct;

    int use_rot_ro = (search_mode == 10) ? 1 : 0;
    int use_rot_4ply = (search_mode == 12 || search_mode == 17 || search_mode == 18 || search_mode == 19) ? 1 : 0;
    int use_fever_compute = (search_mode == 20) ? 1 : 0;
    int use_voi_opt = (search_mode == 21) ? 1 : 0;
    int use_dual_rr_gate = (search_mode == 14) ? 1 : 0;
    int use_v5_cycle = (search_mode == 15) ? 1 : 0;
    int use_v5_resid = (search_mode == 16) ? 1 : 0;
    int eff_mode = (use_rot_ro || use_rot_4ply || use_fever_compute || use_voi_opt || want_shield || use_dual_rr_gate || use_v5_cycle || use_v5_resid) ? 2 : search_mode;
    if (use_v5_cycle || use_v5_resid) ensure_v5_net_loaded_from_env();

    int use_r = MODEL_USE_R_TABLE;
    int r_cur = use_r ? (rerolls_left < 0 ? 0 : (rerolls_left > 3 ? 3 : rerolls_left)) : 0;
    double unit_scale = (MODEL_REWARD_MODE == 1) ? (1.0 / SCORE_PER_TURN_SCALE) : 1.0;
    STRUCT_ALPHA_DEAD = (want_struct > 0) ? (0.010 * unit_scale) : 0.0;
    STRUCT_ALPHA_MU   = (want_struct == 2) ? (12.0 * unit_scale) : 0.0;
    double pm4 = PRUNE_M4 * unit_scale;
    double pm5 = PRUNE_M5 * unit_scale;

    CState root;
    memcpy(root.grid, grid_in, 25);
    memcpy(root.tags, tags_in, 25 * sizeof(int32_t));
    root.next_tag = next_tag;
    root.empty_count = empty_count;

    /* E-042: Danger Thermometer (V_leaf + exact single-step mu1_net) */
    bool fever_safe = false;
    bool fever_pit = false;
    if (use_fever_compute && empty_count > 0) {
        double v_root = (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, root.grid, empty_count, r_cur, use_r);
        if (empty_count >= 12 && v_root >= 680.0 * unit_scale) {
            fever_safe = true;
        } else if (empty_count <= 7) {
            fever_pit = true;
        } else if (empty_count <= 10) {
            if (v_root < 610.0 * unit_scale) {
                fever_pit = true;
            } else {
                int emp_i[25], ne = 0;
                for (int i = 0; i < 25; i++) if (root.grid[i] == 0) emp_i[ne++] = i;
                int aa[40], ab[40], na = 0;
                for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                    int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                    if (root.grid[a] == 0 && root.grid[b] == 0) { aa[na] = a; ab[na] = b; na++; }
                }
                const ChanceOutcome *outs = (na > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
                int no = (na > 0) ? 21 : 6;
                double mu1_net = 0.0;
                for (int o = 0; o < no; o++) {
                    int id = outs[o].is_double, o1 = outs[o].n1, o2 = outs[o].n2;
                    int best_de = id ? -2 : -1;
                    if (!id) {
                        for (int k = 0; k < ne; k++) {
                            if (!has_same_neighbor(root.grid, emp_i[k], o1)) continue;
                            CState tmp_s; int td = 0;
                            c_apply_placement(&root, emp_i[k], o1, -1, 0, &tmp_s, &td, NULL);
                            int de = tmp_s.empty_count - root.empty_count;
                            if (de > best_de) best_de = de;
                        }
                    } else {
                        for (int k = 0; k < na; k++) {
                            int a = aa[k], b = ab[k];
                            if (has_same_neighbor(root.grid, a, o1) || has_same_neighbor(root.grid, b, o2)) {
                                CState tmp_s; int td = 0;
                                c_apply_placement(&root, a, o1, b, o2, &tmp_s, &td, NULL);
                                int de = tmp_s.empty_count - root.empty_count;
                                if (de > best_de) best_de = de;
                            }
                            if (has_same_neighbor(root.grid, b, o1) || has_same_neighbor(root.grid, a, o2)) {
                                CState tmp_s; int td = 0;
                                c_apply_placement(&root, b, o1, a, o2, &tmp_s, &td, NULL);
                                int de = tmp_s.empty_count - root.empty_count;
                                if (de > best_de) best_de = de;
                            }
                        }
                    }
                    mu1_net += outs[o].prob * (double)best_de;
                }
                if (mu1_net < 0.0) fever_pit = true;
            }
        }
    }

    CandMove cands[80];
    int nc = 0;

    if (!is_double) {
        for (int i = 0; i < 25; i++) {
            if (root.grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(&root, i, num1, -1, 0, &cm->ns, &cm->delta, NULL);
            cm->v = step_reward_val(cm->delta, cm->ns.empty_count) +
                    (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm->ns.grid, cm->ns.empty_count, r_cur, use_r) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = step_reward_val(cm1->delta, cm1->ns.empty_count) +
                         (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm1->ns.grid, cm1->ns.empty_count, r_cur, use_r) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta, NULL);
                cm2->v = step_reward_val(cm2->delta, cm2->ns.empty_count) +
                         (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm2->ns.grid, cm2->ns.empty_count, r_cur, use_r) : 0.0);
            }
        }
    }

    if (eff_mode <= 0) {
        sort_top_k(cands, nc, 1);
        CandMove *best_cm = &cands[0];
        if (rerolls_left > 0 && best_cm->ns.empty_count == 0) return 2;
        *out_i1 = best_cm->i1;
        *out_i2 = best_cm->i2;
        return is_double ? 1 : 0;
    }

    int beam_root = (empty_count <= 9) ? 16 : 12;
    if (use_voi_opt && empty_count <= 13) {
        int best1_i = 0;
        for (int i = 1; i < nc; i++) if (cands[i].v > cands[best1_i].v) best1_i = i;
        if (cands[best1_i].delta == 0) beam_root = (empty_count <= 10) ? 18 : 16;
    }
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);
    if (SHIELD_KEEP && empty_count <= 9 && nc > beam_root && beam_root < 19) {
        bool has_sh = false;
        for (int i = 0; i < beam_root; i++) {
            if (cands[i].ns.empty_count >= 2 && !has_adj_empty(cands[i].ns.grid)) { has_sh = true; break; }
        }
        if (!has_sh) {
            int best_sh = -1;
            double best_sh_v = -1e18;
            for (int i = beam_root; i < nc; i++) {
                if (cands[i].ns.empty_count >= 2 && !has_adj_empty(cands[i].ns.grid)) {
                    if (cands[i].v > best_sh_v) { best_sh_v = cands[i].v; best_sh = i; }
                }
            }
            if (best_sh >= 0) {
                CandMove tmp = cands[beam_root]; cands[beam_root] = cands[best_sh]; cands[best_sh] = tmp;
                beam_root++;
            }
        }
    }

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
        q2_vals[ui] = step_reward_val(cm->delta, cm->ns.empty_count) +
                      (cm->ns.empty_count > 0 ? gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, r_cur, use_r, 1, 2, gamma) : 0.0);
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

    int final_ui[20];
    double final_q[20];
    int n_final = 0;

    /* E-046: VOI Optimal Stopping & Quiet-Fork Wide-Beam Signals (mode=21) */
    bool voi_early_stop = false;
    bool voi_high = false;
    bool voi_quiet = false;
    bool voi_mdis = false;
    if (use_voi_opt && n_alive >= 2) {
        double voi_gap2 = (n_uniq >= 2) ? (q2_vals[stage1_order[0]] - q2_vals[stage1_order[1]]) : 999.0;
        voi_quiet = (cands[uniq_idx[best_ui]].delta == 0);
        bool voi_flip21 = (best_ui != 0);
        int voi_near15 = 0;
        for (int i = 0; i < n_uniq; i++) {
            if (q2_vals[stage1_order[0]] - q2_vals[stage1_order[i]] <= 15.0 * unit_scale) voi_near15++;
        }
        if (N_MODELS >= 2) {
            int k_m = (n_uniq < 8) ? n_uniq : 8;
            int top1_m[MAX_ENSEMBLE];
            double best_m[MAX_ENSEMBLE];
            for (int m = 0; m < N_MODELS; m++) { top1_m[m] = -1; best_m[m] = -1e18; }
            for (int i = 0; i < k_m; i++) {
                int ui = stage1_order[i];
                CandMove *cm = &cands[uniq_idx[ui]];
                for (int m = 0; m < N_MODELS; m++) {
                    double vm = step_reward_val(cm->delta, cm->ns.empty_count);
                    if (cm->ns.empty_count > 0) {
                        vm += gamma * (double)eval_board_and_r_from_buf(MODELS[m], R_MODELS[m], cm->ns.grid, cm->ns.empty_count, r_cur, use_r) * (double)MODEL_SCALE[m];
                    }
                    if (vm > best_m[m]) { best_m[m] = vm; top1_m[m] = ui; }
                }
            }
            for (int m = 1; m < N_MODELS; m++) if (top1_m[m] != top1_m[0]) { voi_mdis = true; break; }
        }
        voi_early_stop = (voi_gap2 > 25.0 * unit_scale && !voi_mdis && !voi_flip21) || (voi_gap2 > 45.0 * unit_scale);
        voi_high = (voi_gap2 <= 15.0 * unit_scale) && (voi_quiet || voi_mdis || voi_flip21 || voi_near15 >= 3);
    }

    bool do_3ply = (n_alive >= 2) && (use_voi_opt ? (!voi_early_stop) : ((eff_mode == 1 && empty_count <= 7) || (eff_mode >= 2)));
    if (do_3ply) {
        did_3ply = true;
        int k3 = (eff_mode == 1) ? 5 : ((eff_mode >= 3 && empty_count <= 10) ? 8 : 6);
        int b_in3 = (eff_mode >= 2 && empty_count <= 9) ? 4 : 3;
        if (use_fever_compute) {
            if (fever_safe) { k3 = 4; b_in3 = 2; }
            else if (fever_pit) { k3 = 8; b_in3 = 4; }
            else { k3 = 6; b_in3 = 3; }
        } else if (use_voi_opt) {
            if (voi_high && empty_count <= 12) { k3 = 8; b_in3 = 4; }
            else if (empty_count <= 9) { k3 = 6; b_in3 = 4; }
            else { k3 = 6; b_in3 = 3; }
        }
        if (k3 > n_alive) k3 = n_alive;

        double q3_vals[20];
        int stage2_order[20];
        for (int i = 0; i < k3; i++) {
            int ui = alive_order[i];
            CandMove *cm = &cands[uniq_idx[ui]];
            q3_vals[i] = step_reward_val(cm->delta, cm->ns.empty_count) +
                         gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, r_cur, use_r, 2, b_in3, gamma);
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
        n_final = k3;
        for (int i = 0; i < k3; i++) {
            final_ui[i] = alive_order[stage2_order[i]];
            final_q[i] = q3_vals[stage2_order[i]];
        }

        double voi_gap3 = (k3 >= 2) ? (best_q3 - q3_vals[stage2_order[1]]) : 999.0;
        bool voi_flip32 = (best_ui != stage1_order[0]);
        bool voi_4ply_trigger = use_voi_opt && empty_count <= 13 && k3 >= 2 &&
                                (voi_gap3 <= 22.0 * unit_scale) &&
                                (voi_high || voi_flip32 || (voi_quiet && empty_count <= 12) || (empty_count <= 7 && voi_gap3 <= 20.0 * unit_scale));
        bool rot_4ply_trigger = use_rot_4ply && empty_count >= 8 && empty_count <= 12 &&
                                k3 >= 2 && (best_q3 - q3_vals[stage2_order[1]] <= 20.0 * unit_scale);
        bool do_4ply = (use_voi_opt ? voi_4ply_trigger :
                       (use_fever_compute ? fever_pit :
                       ((eff_mode == 2 && empty_count <= 7) ||
                        rot_4ply_trigger ||
                        (eff_mode == 3 && empty_count <= 12) ||
                        (eff_mode >= 4 && empty_count <= 13))));
        if (do_4ply) {
            int k4_max = (use_fever_compute || eff_mode >= 3) ? 4 : 3;
            if (use_voi_opt) k4_max = (voi_quiet && empty_count <= 12) ? 4 : 3;
            if (k4_max > k3) k4_max = k3;
            double eff_pm4 = use_voi_opt ? ((voi_quiet && empty_count <= 12) ? (22.0 * unit_scale) : (18.0 * unit_scale))
                           : (use_fever_compute ? (55.0 * unit_scale) : (rot_4ply_trigger ? (20.0 * unit_scale) : pm4));
            int b_in4 = use_voi_opt ? (((voi_quiet && empty_count <= 12 && voi_gap3 <= 15.0 * unit_scale) || (voi_quiet && empty_count <= 7)) ? 3 : 2)
                      : (use_fever_compute ? 3 : 2);

            int k4 = 1;
            for (int i = 1; i < k4_max; i++) {
                if (eff_pm4 <= 0.0 || (best_q3 - q3_vals[stage2_order[i]] <= eff_pm4)) k4++;
                else break;
            }

            if (k4 >= 2) {
                double q4_vals[20];
                int stage3_order[20];
                for (int i = 0; i < k4; i++) {
                    int ui = alive_order[stage2_order[i]];
                    CandMove *cm = &cands[uniq_idx[ui]];
                    q4_vals[i] = step_reward_val(cm->delta, cm->ns.empty_count) +
                                 gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, r_cur, use_r, 3, b_in4, gamma);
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
                n_final = k4;
                for (int i = 0; i < k4; i++) {
                    final_ui[i] = alive_order[stage2_order[stage3_order[i]]];
                    final_q[i] = q4_vals[stage3_order[i]];
                }

                double voi_gap4 = (k4 >= 2) ? (best_q4 - q4_vals[stage3_order[1]]) : 999.0;
                bool voi_flip43 = (best_ui != alive_order[stage2_order[0]]);
                bool do_5ply = (use_voi_opt && empty_count <= 7 && k4 >= 2 && voi_gap4 <= 20.0 * unit_scale && (voi_quiet || voi_mdis || voi_flip43)) ||
                               (use_fever_compute && empty_count <= 7 && k4 >= 2) ||
                               (eff_mode == 3 && empty_count <= 5 && k4 >= 2) ||
                               (eff_mode >= 4 && empty_count <= 6 && k4 >= 2);
                if (do_5ply) {
                    int k5_max = (k4 < 3) ? k4 : 3;
                    double eff_pm5 = use_voi_opt ? (20.0 * unit_scale) : (use_fever_compute ? (45.0 * unit_scale) : pm5);
                    int k5 = 1;
                    for (int i = 1; i < k5_max; i++) {
                        if (eff_pm5 <= 0.0 || (best_q4 - q4_vals[stage3_order[i]] <= eff_pm5)) k5++;
                        else break;
                    }
                    if (k5 >= 2) {
                        double best_q5 = -1e18;
                        for (int i = 0; i < k5; i++) {
                            int ui = alive_order[stage2_order[stage3_order[i]]];
                            CandMove *cm = &cands[uniq_idx[ui]];
                            double q5 = step_reward_val(cm->delta, cm->ns.empty_count) +
                                        gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, r_cur, use_r, 4, 2, gamma);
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

    /* E-025 (Direction B): Rot-Zone CRN Rollout Tiebreaker on close forks (empty 5..12) */
    if (use_rot_ro && empty_count >= 5 && empty_count <= 12 && n_final >= 2) {
        double ro_margin = 30.0 * unit_scale;
        if (final_q[0] - final_q[1] <= ro_margin) {
            int k_ro = 2;
            if (n_final >= 3 && (final_q[0] - final_q[2] <= ro_margin)) k_ro = 3;
            uint64_t ha = 0, hb = 0;
            compute_hash_r(root.grid, r_cur, &ha, &hb);
            uint64_t root_seed = ha ^ (hb * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)num1 << 40) ^ ((uint64_t)num2 << 48);
            double best_blend = -1e18;
            int best_ro_ui = best_ui;
            for (int i = 0; i < k_ro; i++) {
                int ui = final_ui[i];
                CandMove *cm = &cands[uniq_idx[ui]];
                double ro_val = step_reward_val(cm->delta, cm->ns.empty_count) +
                                (cm->ns.empty_count > 0 ? gamma * crn_rollout_value(&cm->ns, rerolls_left, use_r, gamma, root_seed, 16, 24) : 0.0);
                double blend = 0.5 * final_q[i] + 0.5 * ro_val;
                if (blend > best_blend) {
                    best_blend = blend;
                    best_ro_ui = ui;
                }
            }
            best_ui = best_ro_ui;
        }
    }

    /* E-031: V5 Tiny 5x5 D4 Spatial ConvNet Top-K Reranker (Fast+Slow Dual-Brain) */
    if (V5_NET_LOADED && n_final >= 2) {
        if (use_v5_cycle && empty_count <= 12) {
            int k_nn = (n_final < 6) ? n_final : 6;
            double best_s = -1e18;
            int best_nn_ui = best_ui;
            for (int i = 0; i < k_nn; i++) {
                int ui = final_ui[i];
                CandMove *cm = &cands[uniq_idx[ui]];
                double bonus = 0.0;
                if (cm->ns.empty_count > 0) {
                    float lg = v5_net_eval_d4_avg(&V5_NET, cm->ns.grid, -1);
                    double p = 1.0 / (1.0 + exp(-(double)lg));
                    bonus = 120.0 * log(p + 1e-4) * unit_scale;
                }
                double sc = final_q[i] + bonus;
                if (sc > best_s) { best_s = sc; best_nn_ui = ui; }
            }
            best_ui = best_nn_ui;
        } else if (use_v5_resid) {
            int k_nn = (n_final < 6) ? n_final : 6;
            double best_s = -1e18;
            int best_nn_ui = best_ui;
            for (int i = 0; i < k_nn; i++) {
                int ui = final_ui[i];
                CandMove *cm = &cands[uniq_idx[ui]];
                double bonus = 0.0;
                if (cm->ns.empty_count > 0) {
                    double d = (double)v5_net_eval_d4_avg(&V5_NET, cm->ns.grid, -1) * (double)V5_NET_SCALE;
                    if (d > 60.0) d = 60.0; else if (d < -60.0) d = -60.0;
                    bonus = 0.5 * d * unit_scale;
                }
                double sc = final_q[i] + bonus;
                if (sc > best_s) { best_s = sc; best_nn_ui = ui; }
            }
            best_ui = best_nn_ui;
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) return 2;
        if (empty_count <= reroll_max_empty) {
            if (use_r && reroll_thresh_1 <= 0.0 && reroll_thresh_2 <= 0.0 && reroll_thresh_3 <= 0.0) {
                double ev_reroll, cur_q;
                int r_after = r_cur - 1;
                if (did_3ply && empty_count <= 6) {
                    ev_reroll = td_chance_node_buf(AVG_W, AVG_DR, &root, r_after, 1, 3, 2, gamma);
                    cur_q = best_q3;
                } else {
                    ev_reroll = td_chance_node_buf(AVG_W, AVG_DR, &root, r_after, 1, 2, 2, gamma);
                    cur_q = best_q2;
                }
                if (ev_reroll > cur_q) return 2;
            } else {
                bool allow_rr = true;
                if (use_dual_rr_gate && empty_count > 5) {
                    allow_rr = false;
                    int r_stars = 0, r_sock = 0, n_stars = 0, n_sock = 0;
                    count_stars_and_sockets(root.grid, &r_stars, &r_sock);
                    if (r_stars >= 2) {
                        count_stars_and_sockets(best_cm->ns.grid, &n_stars, &n_sock);
                        bool forced_3rd_star = (n_stars > r_stars && n_stars >= 3);
                        bool plugged_sockets = (r_sock > 0 && n_sock == 0 && n_stars >= 2);
                        if (forced_3rd_star || plugged_sockets) allow_rr = true;
                    }
                }
                double thresh = (rerolls_left >= 3) ? reroll_thresh_3
                              : ((rerolls_left == 2) ? reroll_thresh_2 : reroll_thresh_1);
                thresh *= unit_scale;
                if (allow_rr && thresh > 0.0) {
                    double ev_reroll, cur_q;
                    if (did_3ply && empty_count <= 6) {
                        ev_reroll = td_chance_node_buf(AVG_W, AVG_DR, &root, r_cur, use_r, 3, 2, gamma);
                        cur_q = best_q3;
                    } else {
                        ev_reroll = td_chance_node_buf(AVG_W, AVG_DR, &root, r_cur, use_r, 2, 2, gamma);
                        cur_q = best_q2;
                    }
                    if (ev_reroll - cur_q > thresh) return 2;
                }
            }
        }
    }

    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}

/* =========================================================================
 * Standalone Pure-C Self-Play TD(lambda) Trainer (Phase 3A/3B)
 * ========================================================================= */
#ifdef TD_STANDALONE

static void run_c_eval_v4(
    int n_games, uint64_t seed_base, double eval_gamma, int search_mode,
    int eval_rerolls, double r1, double r2, double r3, int rmax_emp,
    double *out_mean, double *out_p10, double *out_p50, double *out_lt600,
    double *out_turns, double *out_blasts
) {
    rebuild_avg_weights();
    int *scores = (int *)malloc((size_t)n_games * sizeof(int));
    double sum_s = 0.0, sum_b = 0.0, sum_t = 0.0;
    int lt600 = 0;

    for (int g = 0; g < n_games; g++) {
        RngState rng;
        rng_seed(&rng, seed_base + (uint64_t)g * 1000003ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int score = 0, blasts = 0, turns = 0;
        int rr_left = eval_rerolls;
        while (st.empty_count > 0 && turns < 3500) {
            int is_d, n1, n2;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr_left, search_mode, eval_gamma,
                    r1, r2, r3, rmax_emp, &i1, &i2
                );
                if (act == 2 && rr_left > 0) {
                    rr_left--;
                    draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
                    continue;
                }
                CState ns;
                int delta = 0, bl = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
                st = ns;
                score += delta;
                blasts += bl;
                turns++;
                break;
            }
        }
        scores[g] = score;
        sum_s += score;
        sum_b += blasts;
        sum_t += turns;
        if (score < 600) lt600++;
    }

    for (int i = 0; i < n_games; i++) {
        for (int j = i + 1; j < n_games; j++) {
            if (scores[j] < scores[i]) {
                int t = scores[i]; scores[i] = scores[j]; scores[j] = t;
            }
        }
    }
    *out_mean = sum_s / n_games;
    *out_p10 = scores[(int)(0.10 * n_games)];
    *out_p50 = scores[n_games / 2];
    *out_lt600 = 100.0 * (double)lt600 / (double)n_games;
    *out_turns = sum_t / n_games;
    *out_blasts = sum_b / n_games;
    free(scores);
}

#define MAX_TRAJ 3600
typedef struct {
    int8_t grid[25];
    int empty;
    int r_rem;
    float reward;
    float greedy_q;
    int was_greedy;
} TrajStep;

typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
    int32_t rerolls_left;
} ReplayStart;

static TrajStep TRAJ[MAX_TRAJ];
static ReplayStart *REPLAY_BANK = NULL;
static int N_REPLAY_BANK = 0;

static int load_replay_bank(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    rewind(fp);
    if (sz <= 0 || (sz % (long)sizeof(ReplayStart)) != 0) { fclose(fp); return -2; }
    int n = (int)(sz / (long)sizeof(ReplayStart));
    REPLAY_BANK = (ReplayStart *)malloc((size_t)sz);
    if (!REPLAY_BANK) { fclose(fp); return -3; }
    if ((int)fread(REPLAY_BANK, sizeof(ReplayStart), (size_t)n, fp) != n) {
        free(REPLAY_BANK); REPLAY_BANK = NULL; fclose(fp); return -4;
    }
    fclose(fp);
    N_REPLAY_BANK = n;
    return n;
}

static void play_and_train_episode_v4(
    RngState *rng,
    float lr,
    float gamma,
    float lambda,
    float eps,
    float err_clip,
    int train_ply,
    int init_rerolls,
    int r_mode,          /* 0=none, 1=fixed C0(50,80,120), 2=learned R table */
    bool fast_rr_only,   /* true = lethal-only reroll (no expensive chance node in 1-ply) */
    int rmax_emp,
    float replay_prob,
    int *out_score,
    int *out_turns,
    int *out_blasts,
    int *out_rerolls_used,
    long long empty_hist[4]
) {
    CState st;
    int rr_left = (r_mode > 0) ? init_rerolls : 0;
    if (N_REPLAY_BANK > 0 && replay_prob > 0.0f && rng_uniform(rng) < (double)replay_prob) {
        int ridx = rng_int(rng, N_REPLAY_BANK);
        memcpy(st.grid, REPLAY_BANK[ridx].grid, 25);
        memcpy(st.tags, REPLAY_BANK[ridx].tags, 25 * sizeof(int32_t));
        st.next_tag = REPLAY_BANK[ridx].next_tag;
        st.empty_count = REPLAY_BANK[ridx].empty_count;
        rr_left = (r_mode > 0) ? REPLAY_BANK[ridx].rerolls_left : 0;
    } else {
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;
    }

    int use_r = (r_mode == 2) ? 1 : 0;
    double unit_scale = (MODEL_REWARD_MODE == 1) ? (1.0 / SCORE_PER_TURN_SCALE) : 1.0;

    int n_traj = 0;
    int score = 0, blasts = 0, turns = 0;
    int rr_used = 0;

    while (st.empty_count > 0 && turns < MAX_TRAJ) {
        if (st.empty_count <= 4) empty_hist[0]++;
        else if (st.empty_count <= 8) empty_hist[1]++;
        else if (st.empty_count <= 12) empty_hist[2]++;
        else empty_hist[3]++;

        bool open_b = has_adj_empty(st.grid);
        int is_d, n1, n2;
        draw_piece(rng, open_b, &is_d, &n1, &n2);

        int turn_rerolls = 0;
        while (true) {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int i = 0; i < 25; i++) {
                    if (st.grid[i] != 0) continue;
                    CandMove *cm = &cands[nc++];
                    cm->i1 = i; cm->i2 = -1;
                    c_apply_placement(&st, i, n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = step_reward_val(cm->delta, cm->ns.empty_count) +
                            (cm->ns.empty_count > 0 ? (double)gamma * (double)eval_board_and_r_from_buf(MODELS[0], R_MODELS[0], cm->ns.grid, cm->ns.empty_count, rr_left, use_r) : 0.0);
                }
            } else {
                for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                    int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                    if (st.grid[a] == 0 && st.grid[b] == 0) {
                        CandMove *cm1 = &cands[nc++];
                        cm1->i1 = a; cm1->i2 = b;
                        c_apply_placement(&st, a, n1, b, n2, &cm1->ns, &cm1->delta, NULL);
                        cm1->v = step_reward_val(cm1->delta, cm1->ns.empty_count) +
                                 (cm1->ns.empty_count > 0 ? (double)gamma * (double)eval_board_and_r_from_buf(MODELS[0], R_MODELS[0], cm1->ns.grid, cm1->ns.empty_count, rr_left, use_r) : 0.0);

                        CandMove *cm2 = &cands[nc++];
                        cm2->i1 = b; cm2->i2 = a;
                        c_apply_placement(&st, b, n1, a, n2, &cm2->ns, &cm2->delta, NULL);
                        cm2->v = step_reward_val(cm2->delta, cm2->ns.empty_count) +
                                 (cm2->ns.empty_count > 0 ? (double)gamma * (double)eval_board_and_r_from_buf(MODELS[0], R_MODELS[0], cm2->ns.grid, cm2->ns.empty_count, rr_left, use_r) : 0.0);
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
                    double q2 = step_reward_val(cands[i].delta, cands[i].ns.empty_count) +
                                (cands[i].ns.empty_count > 0 ? (double)gamma * td_chance_node_buf(MODELS[0], R_MODELS[0], &cands[i].ns, rr_left, use_r, 1, 2, (double)gamma) : 0.0);
                    if (q2 > best_v) {
                        best_v = q2;
                        best_idx = i;
                    }
                }
            }

            if (r_mode > 0 && rr_left > 0 && turn_rerolls < 3) {
                bool want_reroll = false;
                if (cands[best_idx].ns.empty_count == 0) {
                    want_reroll = true;
                } else if (!fast_rr_only && st.empty_count <= rmax_emp) {
                    TT_GEN++;
                    if (TT_GEN == 0) { memset(TT, 0, sizeof(TT)); TT_GEN = 1; }
                    if (r_mode == 2) {
                        double ev_rr = td_chance_node_buf(MODELS[0], R_MODELS[0], &st, rr_left - 1, 1, 1, 2, (double)gamma);
                        double q_cur = cands[best_idx].v;
                        if (ev_rr > q_cur) want_reroll = true;
                        else if (eps > 0.0f && rng_uniform(rng) < (double)eps * 0.25) want_reroll = true;
                    } else {
                        double thresh = ((rr_left >= 3) ? 120.0 : ((rr_left == 2) ? 80.0 : 50.0)) * unit_scale;
                        double ev_rr = td_chance_node_buf(MODELS[0], R_MODELS[0], &st, 0, 0, 1, 2, (double)gamma);
                        if (ev_rr - cands[best_idx].v > thresh) want_reroll = true;
                    }
                }
                if (want_reroll) {
                    rr_left--;
                    rr_used++;
                    turn_rerolls++;
                    draw_piece(rng, open_b, &is_d, &n1, &n2);
                    continue;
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
            ts->r_rem = rr_left;
            ts->reward = (float)step_reward_val(delta, st.empty_count);
            ts->greedy_q = (float)best_v;
            ts->was_greedy = is_greedy;
            break;
        }
    }

    float g_next = 0.0f;
    for (int t = n_traj - 2; t >= 0; t--) {
        TrajStep *next_s = &TRAJ[t + 1];
        float target;
        if (lambda <= 1e-6f || !next_s->was_greedy) {
            target = next_s->greedy_q;
        } else {
            float v_next = (next_s->empty > 0)
                ? eval_board_and_r_from_buf(MODELS[0], R_MODELS[0], next_s->grid, next_s->empty, next_s->r_rem, use_r)
                : 0.0f;
            float boot = (next_s->empty > 0) ? ((1.0f - lambda) * v_next + lambda * g_next) : 0.0f;
            target = next_s->reward + gamma * boot;
        }
        td_update_grid_v4(TRAJ[t].grid, TRAJ[t].empty, TRAJ[t].r_rem, target, lr, err_clip, use_r);
        g_next = target;
    }

    *out_score = score;
    *out_turns = turns;
    *out_blasts = blasts;
    *out_rerolls_used = rr_used;
}

int main(int argc, char **argv) {
    int total_games = 100000;
    float lr_start = 0.10f;
    float lr_end = 0.005f;
    float gamma = 0.99f;
    float eval_gamma = 0.992f;
    float lambda = 0.70f;
    float eps_start = 0.05f;
    float eps_end = 0.005f;
    float err_clip = -1.0f;
    int train_ply = 1;
    int reward_mode = 0;
    int r_mode = 1;
    int feat_mode = 2;
    int fast_rr_until = 0;
    int init_rerolls = 3;
    int rmax_emp = 9;
    int eval_every = 100000;
    int eval_games = 100;
    int eval_mode = 2;
    float swa_start = 0.80f;
    int swa_every = 2000;
    uint64_t seed = 42;
    const char *out_path = "model_v42_best.bin";
    const char *final_path = NULL;
    const char *swa_path = NULL;
    const char *init_path = NULL;
    const char *replay_bank_path = NULL;
    float replay_prob = 0.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) total_games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr_start = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lr-end") == 0 && i + 1 < argc) lr_end = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eval-gamma") == 0 && i + 1 < argc) eval_gamma = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--lambda") == 0 && i + 1 < argc) lambda = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eps") == 0 && i + 1 < argc) eps_start = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--eps-end") == 0 && i + 1 < argc) eps_end = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--err-clip") == 0 && i + 1 < argc) err_clip = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--ply") == 0 && i + 1 < argc) train_ply = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reward-mode") == 0 && i + 1 < argc) reward_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--r-mode") == 0 && i + 1 < argc) r_mode = atoi(argv[++i]);
        else if ((strcmp(argv[i], "--feat-mode") == 0 || strcmp(argv[i], "--feat-v5") == 0) && i + 1 < argc) feat_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fast-rr-until") == 0 && i + 1 < argc) fast_rr_until = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rerolls") == 0 && i + 1 < argc) init_rerolls = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rmax-emp") == 0 && i + 1 < argc) rmax_emp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-every") == 0 && i + 1 < argc) eval_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-games") == 0 && i + 1 < argc) eval_games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--eval-mode") == 0 && i + 1 < argc) eval_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--swa-start") == 0 && i + 1 < argc) swa_start = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--swa-every") == 0 && i + 1 < argc) swa_every = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--final-out") == 0 && i + 1 < argc) final_path = argv[++i];
        else if (strcmp(argv[i], "--swa-out") == 0 && i + 1 < argc) swa_path = argv[++i];
        else if (strcmp(argv[i], "--init") == 0 && i + 1 < argc) init_path = argv[++i];
        else if (strcmp(argv[i], "--replay-bank") == 0 && i + 1 < argc) replay_bank_path = argv[++i];
        else if (strcmp(argv[i], "--replay-prob") == 0 && i + 1 < argc) replay_prob = (float)atof(argv[++i]);
    }

    if (err_clip <= 0.0f) err_clip = (reward_mode == 1) ? 50.0f : 400.0f;
    if (feat_mode < 0) feat_mode = 0;
    if (feat_mode > 2) feat_mode = 2;

    td_init_tables();
    if (init_path) {
        if (td_load_weights(init_path) != 0) {
            fprintf(stderr, "Failed to load init weights: %s\n", init_path);
            return 1;
        }
        printf("Loaded init weights from %s (file_feat_mode=%d)\n", init_path, MODEL_FEAT_MODE);
    } else {
        td_reset_weights(0.0f);
    }
    if (replay_bank_path) {
        int nr = load_replay_bank(replay_bank_path);
        if (nr <= 0) {
            fprintf(stderr, "Failed to load replay bank %s (rc=%d)\n", replay_bank_path, nr);
            return 1;
        }
        printf("Loaded %d rot-zone replay starts from %s (replay_prob=%.2f)\n", nr, replay_bank_path, replay_prob);
    }

    MODEL_REWARD_MODE = reward_mode;
    MODEL_USE_R_TABLE = (r_mode == 2) ? 1 : 0;
    MODEL_FEAT_MODE = feat_mode;

    memset(SWA_SUM_W, 0, sizeof(SWA_SUM_W));
    memset(SWA_SUM_DR, 0, sizeof(SWA_SUM_DR));
    SWA_COUNT = 0;
    int swa_start_g = (int)(swa_start * (float)total_games);
    if (swa_start_g < 1) swa_start_g = 1;
    if (swa_every < 1) swa_every = 1;

    RngState rng;
    rng_seed(&rng, seed);

    printf("START_V42 games=%d lr=%.4f->%.4f gamma=%.4f eval_gamma=%.4f lambda=%.2f eps=%.4f->%.4f "
           "clip=%.1f ply=%d reward_mode=%d r_mode=%d feat_mode=%d fast_rr_until=%d swa_start=%d swa_every=%d "
           "replay=%d(p=%.2f) eval_m=%d eval_g=%d seed=%llu out=%s\n",
           total_games, lr_start, lr_end, gamma, eval_gamma, lambda, eps_start, eps_end,
           err_clip, train_ply, reward_mode, r_mode, MODEL_FEAT_MODE, fast_rr_until, swa_start_g, swa_every,
           N_REPLAY_BANK, replay_prob, eval_mode, eval_games, (unsigned long long)seed, out_path);
    fflush(stdout);

    clock_t t0 = clock();
    double win_score = 0.0, win_turns = 0.0, win_blasts = 0.0, win_rr = 0.0;
    int win_cnt = 0;
    long long empty_hist[4] = {0, 0, 0, 0};
    double best_eval = -1.0;

    for (int g = 1; g <= total_games; g++) {
        float frac = (float)(g - 1) / (float)(total_games > 1 ? total_games - 1 : 1);
        float lr = lr_start * powf(lr_end / lr_start, frac);
        float eps = eps_start + (eps_end - eps_start) * frac;
        bool fast_rr = (g <= fast_rr_until);

        int sc = 0, tu = 0, bl = 0, rru = 0;
        play_and_train_episode_v4(
            &rng, lr, gamma, lambda, eps, err_clip, train_ply,
            init_rerolls, r_mode, fast_rr, rmax_emp, replay_prob,
            &sc, &tu, &bl, &rru, empty_hist
        );
        win_score += sc;
        win_turns += tu;
        win_blasts += bl;
        win_rr += rru;
        win_cnt++;

        if (swa_path && g >= swa_start_g && ((g - swa_start_g) % swa_every == 0 || g == total_games)) {
            uint32_t nw = feat_mode_n_weights(MODEL_FEAT_MODE);
            for (uint32_t i = 0; i < nw; i++) SWA_SUM_W[i] += (double)MODELS[0][i];
            for (int c = 0; c < R_CTX_COUNT; c++) {
                for (int l = 0; l < R_LEVELS; l++) SWA_SUM_DR[c][l] += (double)R_MODELS[0][c][l];
            }
            SWA_COUNT++;
        }

        if (g % eval_every == 0 || g == total_games) {
            double elapsed = (double)(clock() - t0) / CLOCKS_PER_SEC;
            double e_mean = 0, e_p10 = 0, e_p50 = 0, e_lt600 = 0, e_turns = 0, e_bl = 0;
            double er1 = (r_mode == 2) ? 0.0 : 50.0;
            double er2 = (r_mode == 2) ? 0.0 : 80.0;
            double er3 = (r_mode == 2) ? 0.0 : 120.0;
            run_c_eval_v4(
                eval_games, 920001ULL, (double)eval_gamma, eval_mode,
                3, er1, er2, er3, rmax_emp,
                &e_mean, &e_p10, &e_p50, &e_lt600, &e_turns, &e_bl
            );

            const char *mark = "";
            if (e_mean > best_eval) {
                best_eval = e_mean;
                td_save_weights_v4(out_path, gamma, reward_mode, MODEL_USE_R_TABLE);
                mark = " *BEST*";
            }
            long long tot_emp = empty_hist[0] + empty_hist[1] + empty_hist[2] + empty_hist[3];
            double tight_pct = (tot_emp > 0) ? 100.0 * (double)(empty_hist[0] + empty_hist[1]) / (double)tot_emp : 0.0;

            printf("G=%7d | t=%6.1fs (%5.0f g/s) | lr=%.4f | tr=%.0f(t=%.0f,b=%.1f,rr=%.2f,tight=%.1f%%) "
                   "| evM%d=%.1f(p10=%.0f,p50=%.0f,<600=%.1f%%,b=%.1f)%s\n",
                   g, elapsed, (double)g / (elapsed > 0.01 ? elapsed : 0.01), lr,
                   win_score / win_cnt, win_turns / win_cnt, win_blasts / win_cnt, win_rr / win_cnt, tight_pct,
                   eval_mode, e_mean, e_p10, e_p50, e_lt600, e_bl, mark);
            fflush(stdout);
            win_score = win_turns = win_blasts = win_rr = 0.0;
            win_cnt = 0;
            memset(empty_hist, 0, sizeof(empty_hist));
        }
    }

    if (final_path) {
        td_save_weights_v4(final_path, gamma, reward_mode, MODEL_USE_R_TABLE);
        printf("Saved final V4.2 weights to %s\n", final_path);
    }

    if (swa_path && SWA_COUNT > 0) {
        float *swa_w = (float *)calloc(TOTAL_V6_WEIGHTS, sizeof(float));
        float swa_dr[R_CTX_COUNT][R_LEVELS];
        double inv = 1.0 / (double)SWA_COUNT;
        uint32_t nw = feat_mode_n_weights(MODEL_FEAT_MODE);
        for (uint32_t i = 0; i < nw; i++) swa_w[i] = (float)(SWA_SUM_W[i] * inv);
        for (int c = 0; c < R_CTX_COUNT; c++) {
            for (int l = 0; l < R_LEVELS; l++) swa_dr[c][l] = (float)(SWA_SUM_DR[c][l] * inv);
        }
        save_weights_buf(swa_path, swa_w, swa_dr, gamma, reward_mode, MODEL_USE_R_TABLE, MODEL_FEAT_MODE);
        free(swa_w);
        printf("Saved SWA V4.2 weights (%d snapshots) to %s\n", SWA_COUNT, swa_path);
    }

    return 0;
}
#endif
