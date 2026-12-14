/*
 * E-030 Part 2: V5 Offline Representation Ceiling & Cycle-Blast Oracle Showdown (Pure C)
 *
 * Benchmark 1 (e024_teacher_80g.bin, exact holdout n_tr=8238, n_va=2344, pairs=884):
 *   - Baseline       : V4.1 Champion Linear 2-Phase N-Tuple
 *   - Arm 3A         : 4-Star-Phase N-Tuple + Ignition Socket & empty x adj_empty tables
 *   - Arm 3B-Stand   : 5x5 D4-Symmetric Tiny Spatial ConvNet (Standalone)
 *   - Arm 3B-Resid   : V4.1 N-Tuple + 5x5 D4-Symmetric Tiny Spatial ConvNet (Residual Reranker)
 *
 * Benchmark 2 (e030_cycle_train.bin vs e030_cycle_probe.bin, strict seed split):
 *   - Single-Cycle Star-Blast Oracle: P(Blast before Death | s)
 *   - Compares V4.1 static leaf V(s), E-021 unified scalar F(s), E-021/socket features,
 *     and Tiny 5x5 D4-Symmetric Spatial ConvNet trained with BCE loss (stratified by empty & >=2★).
 */

#include "td_v4_2.c"

typedef struct {
    int32_t seed;
    int32_t pair_id;
    int32_t empty;
    int32_t depth;
    float v_init;
    float v_teacher;
    int8_t grid[25];
    int8_t pad[3];
} TeacherRec;

typedef struct {
    int32_t seed;
    int32_t turn;
    int32_t empty;
    int32_t adj_empty;
    int32_t n_stars;
    int32_t rerolls_left;
    int32_t blast_before_death;
    int32_t turns_to_event;
    int32_t post_blast_empty;
    int32_t socket_n;
    int32_t socket_feed;
    int32_t open_same_pairs;
    int32_t cov_chain_num;
    int32_t star_blast_ready;
    float v_leaf;
    float f_q2;
    int8_t grid[25];
    int8_t pad[3];
} CycleRec;

/* =========================================================================
 * Helper: Exact ROC-AUC (higher score => higher prob of label==1)
 * ========================================================================= */
typedef struct {
    float score;
    int label;
} ScorePair;

static int cmp_sp(const void *a, const void *b) {
    float sa = ((const ScorePair *)a)->score;
    float sb = ((const ScorePair *)b)->score;
    if (sa < sb) return -1;
    if (sa > sb) return 1;
    return 0;
}

static double compute_roc_auc(const float *scores, const int *labels, int n) {
    ScorePair *arr = (ScorePair *)malloc((size_t)n * sizeof(ScorePair));
    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < n; i++) {
        arr[i].score = scores[i];
        arr[i].label = labels[i];
        if (labels[i]) n_pos++;
        else n_neg++;
    }
    if (n_pos == 0 || n_neg == 0) { free(arr); return 0.5; }
    qsort(arr, (size_t)n, sizeof(ScorePair), cmp_sp);

    double rank_sum = 0.0;
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && arr[j].score == arr[i].score) j++;
        double avg_rank = 0.5 * (double)(i + 1 + j);
        for (int k = i; k < j; k++) {
            if (arr[k].label) rank_sum += avg_rank;
        }
        i = j;
    }
    free(arr);
    double u = rank_sum - (double)n_pos * (double)(n_pos + 1) * 0.5;
    return u / ((double)n_pos * (double)n_neg);
}

/* =========================================================================
 * Helper: Star geometry & socket feature extraction
 * ========================================================================= */
static int count_adj_empty_pairs(const int8_t *g) {
    int c = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (g[ADJ_EDGES[e][0]] == 0 && g[ADJ_EDGES[e][1]] == 0) c++;
    }
    return c;
}

static void extract_socket_and_star_info(
    const int8_t *g,
    int *out_n_stars, int *out_star_comps, int *out_iso_stars,
    int *out_sock_n, int *out_sock_feed, int *out_star_phase
) {
    int star_pos[25], n_stars = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == STAR_NUM) star_pos[n_stars++] = i;
    }
    int star_comps = 0, iso_stars = 0;
    bool has_bridge_or_adj = false;
    if (n_stars == 1) {
        star_comps = 1;
        iso_stars = 1;
    } else if (n_stars >= 2) {
        uint8_t parent[25], sz[25];
        for (int i = 0; i < n_stars; i++) { parent[i] = (uint8_t)i; sz[i] = 1; }
        for (int i = 0; i < n_stars; i++) {
            for (int j = i + 1; j < n_stars; j++) {
                int d = MANHATTAN[star_pos[i]][star_pos[j]];
                if (d == 1) {
                    has_bridge_or_adj = true;
                    uint8_t ri = (uint8_t)i; while (parent[ri] != ri) ri = parent[ri];
                    uint8_t rj = (uint8_t)j; while (parent[rj] != rj) rj = parent[rj];
                    if (ri != rj) { parent[rj] = ri; sz[ri] = (uint8_t)(sz[ri] + sz[rj]); }
                } else if (d == 2) {
                    /* Check shared empty bridge cell */
                    int pi = star_pos[i], pj = star_pos[j];
                    uint32_t common = NB4_MASK[pi] & NB4_MASK[pj];
                    while (common) {
                        int c = __builtin_ctz(common);
                        common &= (common - 1);
                        if (g[c] == 0) has_bridge_or_adj = true;
                    }
                }
            }
        }
        for (int i = 0; i < n_stars; i++) {
            if (parent[i] == (uint8_t)i) {
                star_comps++;
                if (sz[i] == 1) iso_stars++;
            }
        }
    }

    int sock_n = 0, sock_feed = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] != 0) continue;
        bool adj_star = false;
        int n6 = 0;
        int nlen = NB4_LEN[i];
        for (int k = 0; k < nlen; k++) {
            int nb = NB4[i][k];
            if (g[nb] == STAR_NUM) adj_star = true;
            else if (g[nb] == 6) n6++;
        }
        if (adj_star) {
            sock_n++;
            if (n6 >= 2) sock_feed++;
            else if (n6 == 1) {
                for (int k = 0; k < nlen; k++) {
                    int nb = NB4[i][k];
                    if (g[nb] == 6 && has_same_neighbor(g, nb, 6)) { sock_feed++; break; }
                }
            }
        }
    }

    int sp = 0;
    if (n_stars == 0) sp = 0;
    else if (n_stars == 1) sp = 1;
    else if (n_stars == 2 && has_bridge_or_adj) sp = 2;
    else sp = 3;

    *out_n_stars = n_stars;
    *out_star_comps = star_comps;
    *out_iso_stars = iso_stars;
    *out_sock_n = sock_n;
    *out_sock_feed = sock_feed;
    *out_star_phase = sp;
}

/* =========================================================================
 * Arm 3A: 4-Star-Phase N-Tuple + Ignition Socket & empty x adj_empty Geometry
 * ========================================================================= */
#define S4_N_PHASES 4
#define S4_SZ_SOCK  (8 * 4 * 4)     /* socket_n(0..7) x n_stars(0..3) x eb(0..3) = 128 */
#define S4_SZ_FEED  (5 * 4 * 4)     /* socket_feed(0..4) x n_stars(0..3) x eb(0..3) = 80 */
#define S4_SZ_EA    (16 * 6)        /* empty(0..15) x adj_bkt(0,1,2,3..4,5..7,8+) = 96 */
#define S4_OFF_G    (S4_N_PHASES * PHASE_STRIDE)
#define S4_OFF_EXTRA (S4_OFF_G + (TOTAL_V5_WEIGHTS - OFF_GLOBALS))
#define S4_OFF_SOCK  (S4_OFF_EXTRA)
#define S4_OFF_FEED  (S4_OFF_SOCK + S4_SZ_SOCK)
#define S4_OFF_EA    (S4_OFF_FEED + S4_SZ_FEED)
#define S4_TOTAL_W   (S4_OFF_EA + S4_SZ_EA)

static float W_S4[S4_TOTAL_W];
static float W_S4_INIT[S4_TOTAL_W];

static void init_star4_from_v41(const float *W_v41) {
    memset(W_S4, 0, sizeof(W_S4));
    /* Warm-start phases 0,1 from open phase (1), phases 2,3 from tight/open avg */
    for (int p = 0; p < S4_N_PHASES; p++) {
        float *dst = W_S4 + p * PHASE_STRIDE;
        if (p == 0 || p == 1) {
            memcpy(dst, W_v41 + PHASE_STRIDE, PHASE_STRIDE * sizeof(float));
        } else {
            for (int i = 0; i < PHASE_STRIDE; i++) {
                dst[i] = 0.5f * (W_v41[i] + W_v41[PHASE_STRIDE + i]);
            }
        }
    }
    int n_glob_w = TOTAL_V5_WEIGHTS - OFF_GLOBALS;
    memcpy(W_S4 + S4_OFF_G, W_v41 + OFF_GLOBALS, (size_t)n_glob_w * sizeof(float));
    memcpy(W_S4_INIT, W_S4, sizeof(W_S4));
}

static float eval_star4(const float *W, const int8_t *g, int ec) {
    if (ec <= 0) return 0.0f;
    int ns, sc, iso, sn, sf, sp;
    extract_socket_and_star_info(g, &ns, &sc, &iso, &sn, &sf, &sp);
    int phase2 = (ec >= 9) ? 1 : 0;
    int gk[14];
    compute_global_indices_and_rctx(g, ec, phase2, 1, gk, NULL, NULL);

    float v = eval_phase_part(W, g, sp);
    for (int i = 0; i < 12; i++) v += W[S4_OFF_G + (gk[i] - OFF_GLOBALS)];

    int eb = empty_bucket4(ec);
    int sn_b = sn > 7 ? 7 : sn;
    int sf_b = sf > 4 ? 4 : sf;
    int ns_b = ns > 3 ? 3 : ns;
    int adj = count_adj_empty_pairs(g);
    int adj_b = (adj == 0) ? 0 : ((adj == 1) ? 1 : ((adj == 2) ? 2 : ((adj <= 4) ? 3 : ((adj <= 7) ? 4 : 5))));
    int ec_b = ec > 15 ? 15 : ec;

    v += W[S4_OFF_SOCK + (sn_b * 4 + ns_b) * 4 + eb];
    v += W[S4_OFF_FEED + (sf_b * 4 + ns_b) * 4 + eb];
    v += W[S4_OFF_EA + ec_b * 6 + adj_b];
    return v;
}

static void update_star4(float *W, const float *W0, const TeacherRec *rec, float lr, float reg) {
    int ec = rec->empty;
    if (ec <= 0) return;
    int ns, sc, iso, sn, sf, sp;
    extract_socket_and_star_info(rec->grid, &ns, &sc, &iso, &sn, &sf, &sp);
    int phase2 = (ec >= 9) ? 1 : 0;
    int gk[14];
    compute_global_indices_and_rctx(rec->grid, ec, phase2, 1, gk, NULL, NULL);

    float pred = eval_star4(W, rec->grid, ec);
    float err = rec->v_teacher - pred;
    if (err > 120.0f) err = 120.0f;
    else if (err < -120.0f) err = -120.0f;

    float w_mult = (ec >= 6 && ec <= 12) ? 2.0f : 1.0f;
    float step = (lr * w_mult / 120.0f) * err;

    int p_off = sp * PHASE_STRIDE;
    W[p_off] += step - reg * (W[p_off] - W0[p_off]);
    int off_t4 = p_off + 1;
    for (int t = 0; t < N_T4; t++) {
        float *tbl = W + off_t4 + t * SZ_T4;
        const float *tbl0 = W0 + off_t4 + t * SZ_T4;
        for (int s = 0; s < 8; s++) {
            int k = idx4(rec->grid, POS_T4[t][s]);
            tbl[k] += step - reg * (tbl[k] - tbl0[k]);
        }
    }
    int off_t3 = off_t4 + N_T4 * SZ_T4;
    for (int t = 0; t < N_T3; t++) {
        float *tbl = W + off_t3 + t * SZ_T3;
        const float *tbl0 = W0 + off_t3 + t * SZ_T3;
        for (int s = 0; s < 8; s++) {
            int k = idx3(rec->grid, POS_T3[t][s]);
            tbl[k] += step - reg * (tbl[k] - tbl0[k]);
        }
    }
    for (int i = 0; i < 12; i++) {
        int k = S4_OFF_G + (gk[i] - OFF_GLOBALS);
        W[k] += step - reg * (W[k] - W0[k]);
    }
    int eb = empty_bucket4(ec);
    int sn_b = sn > 7 ? 7 : sn;
    int sf_b = sf > 4 ? 4 : sf;
    int ns_b = ns > 3 ? 3 : ns;
    int adj = count_adj_empty_pairs(rec->grid);
    int adj_b = (adj == 0) ? 0 : ((adj == 1) ? 1 : ((adj == 2) ? 2 : ((adj <= 4) ? 3 : ((adj <= 7) ? 4 : 5))));
    int ec_b = ec > 15 ? 15 : ec;

    int ks = S4_OFF_SOCK + (sn_b * 4 + ns_b) * 4 + eb;
    int kf = S4_OFF_FEED + (sf_b * 4 + ns_b) * 4 + eb;
    int ke = S4_OFF_EA + ec_b * 6 + adj_b;
    W[ks] += step - reg * W[ks];
    W[kf] += step - reg * W[kf];
    W[ke] += step - reg * W[ke];
}

/* =========================================================================
 * Arm 3B: 5x5 D4-Symmetric Tiny Spatial ConvNet (Pure C + Adam)
 *   Input: 5x5 x C_IN (11 channels) + G_IN (13 global scalars)
 *   Conv1: 3x3 (11 -> 24, pad=1, ReLU)
 *   Conv2: 3x3 (24 -> 24, pad=1, ReLU + skip)
 *   Conv3: 1x1 (24 -> 4, ReLU) -> flatten 100
 *   Pool : AvgPool(24) + MaxPool(24) = 48
 *   Head : Concat(100 + 48 + 13 = 161) -> FC1(64, ReLU) -> FC2(1)
 * ========================================================================= */
#define C_IN  11
#define C_H1  24
#define C_H2  24
#define C_P   4
#define G_IN  13
#define F_DIM (25 * C_P + C_H2 + C_H2 + G_IN) /* 100 + 24 + 24 + 13 = 161 */
#define H_FC  64

typedef struct {
    float w1[C_H1][C_IN][9];   float b1[C_H1];
    float w2[C_H2][C_H1][9];   float b2[C_H2];
    float w3[C_P][C_H2];       float b3[C_P];
    float wf1[H_FC][F_DIM];    float bf1[H_FC];
    float wf2[H_FC];           float bf2;
} TinyNet;

#define NET_N_PARAMS ((int)(sizeof(TinyNet) / sizeof(float)))

typedef struct {
    TinyNet w;
    TinyNet g;
    TinyNet m;
    TinyNet v;
    int step;
} AdamNet;

typedef struct {
    float x[25][C_IN];
    float glob[G_IN];
    float h1[25][C_H1];
    float h2[25][C_H2];
    float p3[25][C_P];
    int max_idx[C_H2];
    float feat[F_DIM];
    float fc1[H_FC];
    float out;
} NetCache;

static void net_init(AdamNet *an, uint64_t seed) {
    memset(an, 0, sizeof(*an));
    RngState rng;
    rng_seed(&rng, seed);
    float s1 = sqrtf(2.0f / (float)(C_IN * 9));
    float s2 = sqrtf(2.0f / (float)(C_H1 * 9));
    float s3 = sqrtf(2.0f / (float)C_H2);
    float sf1 = sqrtf(2.0f / (float)F_DIM);
    float sf2 = sqrtf(1.0f / (float)H_FC);

    for (int o = 0; o < C_H1; o++)
        for (int i = 0; i < C_IN; i++)
            for (int k = 0; k < 9; k++)
                an->w.w1[o][i][k] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s1);
    for (int o = 0; o < C_H2; o++)
        for (int i = 0; i < C_H1; i++)
            for (int k = 0; k < 9; k++)
                an->w.w2[o][i][k] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s2);
    for (int o = 0; o < C_P; o++)
        for (int i = 0; i < C_H2; i++)
            an->w.w3[o][i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s3);
    for (int o = 0; o < H_FC; o++)
        for (int i = 0; i < F_DIM; i++)
            an->w.wf1[o][i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * sf1);
    for (int i = 0; i < H_FC; i++)
        an->w.wf2[i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * sf2);
}

static void encode_board_sym(const int8_t *g_raw, int rr_left, int sym, float x[25][C_IN], float glob[G_IN]) {
    int8_t g[25];
    for (int i = 0; i < 25; i++) g[i] = g_raw[SYM8[sym][i]];

    int empty_cnt = 0;
    for (int i = 0; i < 25; i++) {
        memset(x[i], 0, C_IN * sizeof(float));
        int v = g[i];
        if (v < 0) v = 0; else if (v > 7) v = 7;
        x[i][v] = 1.0f;
        if (v == 0) {
            empty_cnt++;
            bool adj_star = false;
            int nlen = NB4_LEN[i];
            for (int k = 0; k < nlen; k++) {
                if (g[NB4[i][k]] == STAR_NUM) { adj_star = true; break; }
            }
            if (adj_star) {
                x[i][8] = 1.0f;
                int clr = 0;
                int alen = AREA3_LEN[i];
                for (int a = 0; a < alen; a++) if (g[AREA3[i][a]] != 0) clr++;
                x[i][9] = (float)clr / 9.0f;
            }
        } else {
            int same_nb = 0;
            int nlen = NB4_LEN[i];
            for (int k = 0; k < nlen; k++) if (g[NB4[i][k]] == v) same_nb++;
            x[i][10] = (float)same_nb / 4.0f;
        }
    }

    int ns, sc, iso, sn, sf, sp;
    extract_socket_and_star_info(g, &ns, &sc, &iso, &sn, &sf, &sp);
    int adj = count_adj_empty_pairs(g);
    int op = 0, cn = 0, ca = 0, sr = 0;
    extract_v6_signals(g, &op, &cn, &ca, &sr);

    glob[0]  = (float)empty_cnt / 25.0f;
    glob[1]  = (float)adj / 40.0f;
    glob[2]  = (adj > 0) ? 1.0f : 0.0f;
    glob[3]  = (adj == 1) ? 1.0f : 0.0f;
    glob[4]  = (float)ns / 5.0f;
    glob[5]  = (float)sc / 5.0f;
    glob[6]  = (float)iso / 5.0f;
    glob[7]  = (float)sn / 10.0f;
    glob[8]  = (float)sf / 6.0f;
    glob[9]  = (float)op / 12.0f;
    glob[10] = (float)cn / 5.0f;
    glob[11] = (float)sr;
    glob[12] = (rr_left >= 0) ? ((float)rr_left / 3.0f) : 0.0f;
}

static float net_forward(const TinyNet *net, NetCache *c) {
    /* Conv1 3x3 pad=1 */
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < C_H1; o++) {
                float sum = net->b1[o];
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        const float *in_p = c->x[ny * 5 + nx];
                        for (int ci = 0; ci < C_IN; ci++) {
                            sum += net->w1[o][ci][k] * in_p[ci];
                        }
                    }
                }
                c->h1[idx][o] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    /* Conv2 3x3 pad=1 + residual from h1 */
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < C_H2; o++) {
                float sum = net->b2[o] + c->h1[idx][o];
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        const float *in_p = c->h1[ny * 5 + nx];
                        for (int ci = 0; ci < C_H1; ci++) {
                            sum += net->w2[o][ci][k] * in_p[ci];
                        }
                    }
                }
                c->h2[idx][o] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    /* Conv3 1x1 -> 4 channels */
    int fi = 0;
    for (int idx = 0; idx < 25; idx++) {
        for (int o = 0; o < C_P; o++) {
            float sum = net->b3[o];
            for (int ci = 0; ci < C_H2; ci++) sum += net->w3[o][ci] * c->h2[idx][ci];
            float v = (sum > 0.0f) ? sum : 0.0f;
            c->p3[idx][o] = v;
            c->feat[fi++] = v;
        }
    }
    /* AvgPool + MaxPool */
    for (int ch = 0; ch < C_H2; ch++) {
        float s = 0.0f, mx = -1e30f;
        int mi = 0;
        for (int idx = 0; idx < 25; idx++) {
            float v = c->h2[idx][ch];
            s += v;
            if (v > mx) { mx = v; mi = idx; }
        }
        c->feat[fi++] = s * (1.0f / 25.0f);
        c->feat[fi++] = mx;
        c->max_idx[ch] = mi;
    }
    for (int g = 0; g < G_IN; g++) c->feat[fi++] = c->glob[g];

    /* FC1 + FC2 */
    float out = net->bf2;
    for (int o = 0; o < H_FC; o++) {
        float sum = net->bf1[o];
        for (int i = 0; i < F_DIM; i++) sum += net->wf1[o][i] * c->feat[i];
        float a = (sum > 0.0f) ? sum : 0.0f;
        c->fc1[o] = a;
        out += net->wf2[o] * a;
    }
    c->out = out;
    return out;
}

static void net_backward_accum(const TinyNet *net, TinyNet *grad, const NetCache *c, float d_out) {
    grad->bf2 += d_out;
    float d_feat[F_DIM];
    memset(d_feat, 0, sizeof(d_feat));

    for (int o = 0; o < H_FC; o++) {
        grad->wf2[o] += d_out * c->fc1[o];
        if (c->fc1[o] > 0.0f) {
            float d_pre = d_out * net->wf2[o];
            grad->bf1[o] += d_pre;
            for (int i = 0; i < F_DIM; i++) {
                grad->wf1[o][i] += d_pre * c->feat[i];
                d_feat[i] += d_pre * net->wf1[o][i];
            }
        }
    }

    float d_h2[25][C_H2];
    memset(d_h2, 0, sizeof(d_h2));

    int fi = 0;
    for (int idx = 0; idx < 25; idx++) {
        for (int o = 0; o < C_P; o++) {
            float df = d_feat[fi++];
            if (c->p3[idx][o] > 0.0f) {
                grad->b3[o] += df;
                for (int ci = 0; ci < C_H2; ci++) {
                    grad->w3[o][ci] += df * c->h2[idx][ci];
                    d_h2[idx][ci] += df * net->w3[o][ci];
                }
            }
        }
    }
    for (int ch = 0; ch < C_H2; ch++) {
        float da = d_feat[fi++] * (1.0f / 25.0f);
        float dm = d_feat[fi++];
        for (int idx = 0; idx < 25; idx++) d_h2[idx][ch] += da;
        d_h2[c->max_idx[ch]][ch] += dm;
    }

    float d_h1[25][C_H1];
    memset(d_h1, 0, sizeof(d_h1));

    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < C_H2; o++) {
                if (c->h2[idx][o] <= 0.0f) continue;
                float d = d_h2[idx][o];
                grad->b2[o] += d;
                d_h1[idx][o] += d; /* residual skip */
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        int nidx = ny * 5 + nx;
                        for (int ci = 0; ci < C_H1; ci++) {
                            grad->w2[o][ci][k] += d * c->h1[nidx][ci];
                            d_h1[nidx][ci] += d * net->w2[o][ci][k];
                        }
                    }
                }
            }
        }
    }

    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < C_H1; o++) {
                if (c->h1[idx][o] <= 0.0f) continue;
                float d = d_h1[idx][o];
                grad->b1[o] += d;
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        int nidx = ny * 5 + nx;
                        for (int ci = 0; ci < C_IN; ci++) {
                            grad->w1[o][ci][k] += d * c->x[nidx][ci];
                        }
                    }
                }
            }
        }
    }
}

static void adam_step(AdamNet *an, float lr, float wd, int batch_sz) {
    an->step++;
    float inv_b = 1.0f / (float)batch_sz;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float c1 = 1.0f - powf(b1, (float)an->step);
    float c2 = 1.0f - powf(b2, (float)an->step);

    float *pw = (float *)&an->w;
    float *pg = (float *)&an->g;
    float *pm = (float *)&an->m;
    float *pv = (float *)&an->v;

    for (int i = 0; i < NET_N_PARAMS; i++) {
        float g = pg[i] * inv_b;
        if (g > 5.0f) g = 5.0f; else if (g < -5.0f) g = -5.0f;
        pm[i] = b1 * pm[i] + (1.0f - b1) * g;
        pv[i] = b2 * pv[i] + (1.0f - b2) * g * g;
        float mh = pm[i] / c1;
        float vh = pv[i] / c2;
        pw[i] = pw[i] * (1.0f - lr * wd) - lr * mh / (sqrtf(vh) + eps);
        pg[i] = 0.0f;
    }
}

static float net_eval_d4_avg(const TinyNet *net, const int8_t *g, int rr_left) {
    NetCache c;
    float sum = 0.0f;
    for (int s = 0; s < 8; s++) {
        encode_board_sym(g, rr_left, s, c.x, c.glob);
        sum += net_forward(net, &c);
    }
    return sum * 0.125f;
}

static void eval_teacher_preds(
    const TeacherRec *recs, int n, const float *preds,
    double *out_rmse_all, double *out_rmse_rot, double *out_pair_acc, int *out_n_pairs
) {
    double se_all = 0.0, se_rot = 0.0;
    int n_rot = 0, n_pairs = 0, n_correct = 0;
    for (int i = 0; i < n; i++) {
        double err = (double)preds[i] - (double)recs[i].v_teacher;
        se_all += err * err;
        if (recs[i].empty >= 6 && recs[i].empty <= 12) { se_rot += err * err; n_rot++; }
        if (i + 1 < n && recs[i].pair_id == recs[i + 1].pair_id) {
            double td = (double)recs[i].v_teacher - (double)recs[i + 1].v_teacher;
            if (fabs(td) >= 5.0) {
                double pd = (double)preds[i] - (double)preds[i + 1];
                n_pairs++;
                if ((td > 0.0 && pd > 0.0) || (td < 0.0 && pd < 0.0)) n_correct++;
            }
        }
    }
    *out_rmse_all = sqrt(se_all / (n > 0 ? n : 1));
    *out_rmse_rot = sqrt(se_rot / (n_rot > 0 ? n_rot : 1));
    *out_pair_acc = (n_pairs > 0) ? 100.0 * (double)n_correct / (double)n_pairs : 0.0;
    *out_n_pairs = n_pairs;
}

static void run_benchmark1(const char *teacher_bin, const char *init_model_path) {
    printf("\n====================================================================\n");
    printf("BENCHMARK 1: Deep-Search Value & Pairwise Ranking (e024_teacher_80g)\n");
    printf("====================================================================\n");

    FILE *fp = fopen(teacher_bin, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", teacher_bin); return; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp); rewind(fp);
    int n_all = (int)(sz / (long)sizeof(TeacherRec));
    TeacherRec *all = (TeacherRec *)malloc((size_t)sz);
    fread(all, sizeof(TeacherRec), (size_t)n_all, fp);
    fclose(fp);

    TeacherRec *tr = (TeacherRec *)malloc((size_t)n_all * sizeof(TeacherRec));
    TeacherRec *va = (TeacherRec *)malloc((size_t)n_all * sizeof(TeacherRec));
    int n_tr = 0, n_va = 0;
    for (int i = 0; i < n_all; i++) {
        if (all[i].seed <= 600064) tr[n_tr++] = all[i];
        else va[n_va++] = all[i];
    }
    printf("Loaded n_all=%d -> n_tr=%d (seeds <=600064), n_va=%d (seeds >=600065)\n", n_all, n_tr, n_va);

    td_load_weights(init_model_path);
    float *preds = (float *)malloc((size_t)n_va * sizeof(float));

    /* 0. Baseline */
    for (int i = 0; i < n_va; i++) {
        preds[i] = eval_board_and_r_from_buf(AVG_W, AVG_DR, va[i].grid, va[i].empty, 0, 0);
    }
    double r_all, r_rot, pacc; int np;
    eval_teacher_preds(va, n_va, preds, &r_all, &r_rot, &pacc, &np);
    printf("[Baseline V4.1 2-Phase N-Tuple] VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%% (pairs=%d)\n",
           r_all, r_rot, pacc, np);

    /* 1. Arm 3A: 4-Star-Phase N-Tuple + Socket/Shield Geometry */
    init_star4_from_v41(MODELS[0]);
    double best_s4_rot = 1e9, best_s4_all = 1e9, best_s4_pacc = 0.0;
    RngState rng; rng_seed(&rng, 20261213ULL);
    int *perm = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) perm[i] = i;

    for (int ep = 1; ep <= 10; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float lr = 0.030f * (1.0f - 0.08f * (float)(ep - 1));
        for (int i = 0; i < n_tr; i++) {
            update_star4(W_S4, W_S4_INIT, &tr[perm[i]], lr, 0.0002f);
        }
        for (int i = 0; i < n_va; i++) preds[i] = eval_star4(W_S4, va[i].grid, va[i].empty);
        eval_teacher_preds(va, n_va, preds, &r_all, &r_rot, &pacc, &np);
        if (r_rot < best_s4_rot) { best_s4_rot = r_rot; best_s4_all = r_all; best_s4_pacc = pacc; }
    }
    printf("[Arm 3A: 4-Star-Phase N-Tuple ] VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%% (best)\n",
           best_s4_all, best_s4_rot, best_s4_pacc);

    /* 2. Arm 3B-Standalone: Tiny 5x5 D4-Symmetric Spatial ConvNet */
    AdamNet an_stand;
    net_init(&an_stand, 101ULL);
    double v_mean = 0.0, v_std = 0.0;
    for (int i = 0; i < n_tr; i++) v_mean += tr[i].v_teacher;
    v_mean /= n_tr;
    for (int i = 0; i < n_tr; i++) { double d = tr[i].v_teacher - v_mean; v_std += d * d; }
    v_std = sqrt(v_std / n_tr);

    double best_st_rot = 1e9, best_st_all = 1e9, best_st_pacc = 0.0;
    int batch_sz = 32;
    for (int ep = 1; ep <= 35; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float lr = 0.0020f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / 35.0f));
        if (lr < 0.0001f) lr = 0.0001f;
        int bcnt = 0;
        for (int i = 0; i < n_tr; i++) {
            const TeacherRec *r = &tr[perm[i]];
            NetCache c;
            int sym = rng_int(&rng, 8);
            encode_board_sym(r->grid, -1, sym, c.x, c.glob);
            float out = net_forward(&an_stand.w, &c);
            float tgt = (float)((r->v_teacher - v_mean) / v_std);
            float w_m = (r->empty >= 6 && r->empty <= 12) ? 1.5f : 1.0f;
            float d_out = 2.0f * w_m * (out - tgt);
            net_backward_accum(&an_stand.w, &an_stand.g, &c, d_out);
            bcnt++;
            if (bcnt == batch_sz || i == n_tr - 1) {
                adam_step(&an_stand, lr, 1e-4f, bcnt);
                bcnt = 0;
            }
        }
        if (ep % 5 == 0 || ep == 35) {
            for (int i = 0; i < n_va; i++) {
                preds[i] = (float)(net_eval_d4_avg(&an_stand.w, va[i].grid, -1) * v_std + v_mean);
            }
            eval_teacher_preds(va, n_va, preds, &r_all, &r_rot, &pacc, &np);
            printf("  3B-Stand EP=%2d | VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%%\n", ep, r_all, r_rot, pacc);
            fflush(stdout);
            if (r_rot < best_st_rot) { best_st_rot = r_rot; best_st_all = r_all; best_st_pacc = pacc; }
        }
    }
    printf("[Arm 3B-Stand: 5x5 D4 ConvNet ] VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%% (best)\n",
           best_st_all, best_st_rot, best_st_pacc);

    /* 3. Arm 3B-Residual: V4.1 N-Tuple + Tiny 5x5 D4 Spatial ConvNet (Residual Reranker) */
    AdamNet an_res;
    net_init(&an_res, 202ULL);
    double res_scale = 25.0;
    double best_rs_rot = 1e9, best_rs_all = 1e9, best_rs_pacc = 0.0;

    for (int ep = 1; ep <= 30; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float lr = 0.0015f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / 30.0f));
        if (lr < 0.0001f) lr = 0.0001f;
        int bcnt = 0;
        for (int i = 0; i < n_tr; i++) {
            const TeacherRec *r = &tr[perm[i]];
            NetCache c;
            int sym = rng_int(&rng, 8);
            encode_board_sym(r->grid, -1, sym, c.x, c.glob);
            float out = net_forward(&an_res.w, &c);
            float tgt = (float)((r->v_teacher - r->v_init) / res_scale);
            float w_m = (r->empty >= 6 && r->empty <= 12) ? 1.5f : 1.0f;
            float d_out = 2.0f * w_m * (out - tgt);
            net_backward_accum(&an_res.w, &an_res.g, &c, d_out);
            bcnt++;
            if (bcnt == batch_sz || i == n_tr - 1) {
                adam_step(&an_res, lr, 2e-4f, bcnt);
                bcnt = 0;
            }
        }
        if (ep % 5 == 0 || ep == 30) {
            for (int i = 0; i < n_va; i++) {
                float delta = (float)(net_eval_d4_avg(&an_res.w, va[i].grid, -1) * res_scale);
                preds[i] = va[i].v_init + delta;
            }
            eval_teacher_preds(va, n_va, preds, &r_all, &r_rot, &pacc, &np);
            printf("  3B-Resid EP=%2d | VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%%\n", ep, r_all, r_rot, pacc);
            fflush(stdout);
            if (r_rot < best_rs_rot) { best_rs_rot = r_rot; best_rs_all = r_all; best_rs_pacc = pacc; }
        }
    }
    printf("[Arm 3B-Resid: NTuple+ConvNet ] VA RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%% (best)\n",
           best_rs_all, best_rs_rot, best_rs_pacc);

    /* Benchmark inference speed */
    clock_t t0 = clock();
    volatile float sink = 0.0f;
    for (int i = 0; i < 1000; i++) sink += net_eval_d4_avg(&an_res.w, va[i % n_va].grid, -1);
    double us_d4 = 1e6 * (double)(clock() - t0) / CLOCKS_PER_SEC / 1000.0;
    printf("[Speed] Tiny 5x5 ConvNet (params=%d): 8-way D4 avg = %.1f us/board (1-way = %.1f us/board)\n",
           NET_N_PARAMS, us_d4, us_d4 / 8.0);

    free(all); free(tr); free(va); free(preds); free(perm);
}

static void print_cycle_auc_row(const char *tag, const CycleRec *va, const float *nn_prob, int n,
                                int emp_lo, int emp_hi, int min_stars) {
    float *s_v = (float *)malloc((size_t)n * sizeof(float));
    float *s_f = (float *)malloc((size_t)n * sizeof(float));
    float *s_sn = (float *)malloc((size_t)n * sizeof(float));
    float *s_sf = (float *)malloc((size_t)n * sizeof(float));
    float *s_op = (float *)malloc((size_t)n * sizeof(float));
    float *s_cn = (float *)malloc((size_t)n * sizeof(float));
    float *s_rr = (float *)malloc((size_t)n * sizeof(float));
    float *s_nn = (float *)malloc((size_t)n * sizeof(float));
    int *lbl = (int *)malloc((size_t)n * sizeof(int));
    int k = 0, pos = 0;
    for (int i = 0; i < n; i++) {
        if (va[i].empty < emp_lo || va[i].empty > emp_hi) continue;
        if (va[i].n_stars < min_stars) continue;
        s_v[k]  = va[i].v_leaf;
        s_f[k]  = va[i].f_q2;
        s_sn[k] = (float)va[i].socket_n;
        s_sf[k] = (float)va[i].socket_feed;
        s_op[k] = (float)va[i].open_same_pairs;
        s_cn[k] = (float)(va[i].cov_chain_num + va[i].star_blast_ready);
        s_rr[k] = (float)va[i].rerolls_left;
        s_nn[k] = nn_prob[i];
        lbl[k]  = va[i].blast_before_death;
        if (lbl[k]) pos++;
        k++;
    }
    printf("%-16s | n=%5d (die=%4d) | V_leaf=%.3f | F_q2=%.3f | sockN=%.3f | sockF=%.3f | openP=%.3f | chain=%.3f | rr=%.3f | 5x5NN=%.3f\n",
           tag, k, k - pos,
           compute_roc_auc(s_v, lbl, k),
           compute_roc_auc(s_f, lbl, k),
           compute_roc_auc(s_sn, lbl, k),
           compute_roc_auc(s_sf, lbl, k),
           compute_roc_auc(s_op, lbl, k),
           compute_roc_auc(s_cn, lbl, k),
           compute_roc_auc(s_rr, lbl, k),
           compute_roc_auc(s_nn, lbl, k));
    free(s_v); free(s_f); free(s_sn); free(s_sf); free(s_op); free(s_cn); free(s_rr); free(s_nn); free(lbl);
}

static void run_benchmark2(const char *train_bin, const char *probe_bin) {
    printf("\n====================================================================\n");
    printf("BENCHMARK 2: Single-Cycle Star-Blast Oracle + E-021 Stratified Audit\n");
    printf("====================================================================\n");

    FILE *fp1 = fopen(train_bin, "rb");
    FILE *fp2 = fopen(probe_bin, "rb");
    if (!fp1 || !fp2) { fprintf(stderr, "Cannot open cycle bins\n"); return; }

    fseek(fp1, 0, SEEK_END); long sz1 = ftell(fp1); rewind(fp1);
    fseek(fp2, 0, SEEK_END); long sz2 = ftell(fp2); rewind(fp2);
    int n_tr = (int)(sz1 / (long)sizeof(CycleRec));
    int n_va = (int)(sz2 / (long)sizeof(CycleRec));
    CycleRec *tr = (CycleRec *)malloc((size_t)sz1);
    CycleRec *va = (CycleRec *)malloc((size_t)sz2);
    fread(tr, sizeof(CycleRec), (size_t)n_tr, fp1); fclose(fp1);
    fread(va, sizeof(CycleRec), (size_t)n_va, fp2); fclose(fp2);

    int tr_die = 0, va_die = 0;
    for (int i = 0; i < n_tr; i++) if (!tr[i].blast_before_death) tr_die++;
    for (int i = 0; i < n_va; i++) if (!va[i].blast_before_death) va_die++;
    printf("Cycle data: n_tr=%d (die=%d, %.1f%%) | n_va=%d (die=%d, %.1f%%)\n",
           n_tr, tr_die, 100.0 * tr_die / n_tr, n_va, va_die, 100.0 * va_die / n_va);

    /* Train Tiny 5x5 D4 Spatial ConvNet with BCE loss on P(Blast before Death | s) */
    AdamNet an_cyc;
    net_init(&an_cyc, 303ULL);
    RngState rng; rng_seed(&rng, 404ULL);
    int *perm = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) perm[i] = i;

    float pos_w = 1.0f;
    float neg_w = (float)(n_tr - tr_die) / (float)(tr_die > 0 ? tr_die : 1);
    if (neg_w > 6.0f) neg_w = 6.0f;

    float *va_prob = (float *)malloc((size_t)n_va * sizeof(float));
    float *best_prob = (float *)malloc((size_t)n_va * sizeof(float));
    double best_auc = 0.0;
    int batch_sz = 32;

    for (int ep = 1; ep <= 20; ep++) {
        for (int i = n_tr - 1; i > 0; i--) {
            int j = rng_int(&rng, i + 1);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float lr = 0.0015f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / 20.0f));
        if (lr < 0.0001f) lr = 0.0001f;
        int bcnt = 0;
        for (int i = 0; i < n_tr; i++) {
            const CycleRec *r = &tr[perm[i]];
            NetCache c;
            int sym = rng_int(&rng, 8);
            encode_board_sym(r->grid, r->rerolls_left, sym, c.x, c.glob);
            float logit = net_forward(&an_cyc.w, &c);
            float p = 1.0f / (1.0f + expf(-logit));
            float y = (float)r->blast_before_death;
            float w = (r->blast_before_death == 1) ? pos_w : neg_w;
            float d_out = w * (p - y);
            net_backward_accum(&an_cyc.w, &an_cyc.g, &c, d_out);
            bcnt++;
            if (bcnt == batch_sz || i == n_tr - 1) {
                adam_step(&an_cyc, lr, 1e-4f, bcnt);
                bcnt = 0;
            }
        }
        if (ep % 4 == 0 || ep == 20) {
            int *lbl = (int *)malloc((size_t)n_va * sizeof(int));
            for (int i = 0; i < n_va; i++) {
                float logit = net_eval_d4_avg(&an_cyc.w, va[i].grid, va[i].rerolls_left);
                va_prob[i] = 1.0f / (1.0f + expf(-logit));
                lbl[i] = va[i].blast_before_death;
            }
            double auc = compute_roc_auc(va_prob, lbl, n_va);
            free(lbl);
            printf("  Cycle-NN EP=%2d | Held-out Probe ROC-AUC (all empty<=14) = %.4f\n", ep, auc);
            fflush(stdout);
            if (auc > best_auc) {
                best_auc = auc;
                memcpy(best_prob, va_prob, (size_t)n_va * sizeof(float));
            }
        }
    }

    printf("\n--- Held-out Probe Stratified ROC-AUC (Higher = Better predicts Blast-before-Death) ---\n");
    print_cycle_auc_row("ALL empty<=12",   va, best_prob, n_va, 1, 12, 0);
    print_cycle_auc_row("empty 1..6",      va, best_prob, n_va, 1, 6,  0);
    print_cycle_auc_row("empty 7..8",      va, best_prob, n_va, 7, 8,  0);
    print_cycle_auc_row("empty 9..10",     va, best_prob, n_va, 9, 10, 0);
    print_cycle_auc_row("empty 11..12",    va, best_prob, n_va, 11, 12, 0);
    print_cycle_auc_row(">=2* empty<=12",  va, best_prob, n_va, 1, 12, 2);
    print_cycle_auc_row(">=2* empty 1..6", va, best_prob, n_va, 1, 6,  2);
    print_cycle_auc_row(">=2* empty 7..10",va, best_prob, n_va, 7, 10, 2);

    free(tr); free(va); free(perm); free(va_prob); free(best_prob);
}

int main(int argc, char **argv) {
    const char *teacher_bin = NULL;
    const char *init_model = NULL;
    const char *cyc_train = NULL;
    const char *cyc_probe = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--teacher") == 0 && i + 1 < argc) teacher_bin = argv[++i];
        else if (strcmp(argv[i], "--init") == 0 && i + 1 < argc) init_model = argv[++i];
        else if (strcmp(argv[i], "--cyc-train") == 0 && i + 1 < argc) cyc_train = argv[++i];
        else if (strcmp(argv[i], "--cyc-probe") == 0 && i + 1 < argc) cyc_probe = argv[++i];
    }
    td_init_tables();
    if (teacher_bin && init_model) run_benchmark1(teacher_bin, init_model);
    if (cyc_train && cyc_probe) run_benchmark2(cyc_train, cyc_probe);
    return 0;
}
