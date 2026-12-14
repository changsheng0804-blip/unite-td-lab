/*
 * E-031 Phase 1: Train & Save V5 Tiny 5x5 D4-Symmetric Spatial ConvNets (Pure C)
 *   1. v5_cycle_oracle.bin : Single-Cycle P(Blast before Death | s, rr) (best held-out AUC)
 *   2. v5_resid_value.bin  : Residual Deep-Search Value (v_teacher - v_init, best held-out RMSE_rot)
 */

#include "td_v4_2.c"
#include "v5_tiny_net.h"

typedef struct {
    int32_t seed, pair_id, empty, depth;
    float v_init, v_teacher;
    int8_t grid[25], pad[3];
} TeacherRec;

typedef struct {
    int32_t seed, turn, empty, adj_empty, n_stars, rerolls_left;
    int32_t blast_before_death, turns_to_event, post_blast_empty;
    int32_t socket_n, socket_feed, open_same_pairs, cov_chain_num, star_blast_ready;
    float v_leaf, f_q2;
    int8_t grid[25], pad[3];
} CycleRec;

typedef struct {
    V5TinyNet w, g, m, v;
    int step;
} V5AdamNet;

static void v5_net_init(V5AdamNet *an, uint64_t seed) {
    memset(an, 0, sizeof(*an));
    RngState rng; rng_seed(&rng, seed);
    float s1 = sqrtf(2.0f / (float)(V5_C_IN * 9));
    float s2 = sqrtf(2.0f / (float)(V5_C_H1 * 9));
    float s3 = sqrtf(2.0f / (float)V5_C_H2);
    float sf1 = sqrtf(2.0f / (float)V5_F_DIM);
    float sf2 = sqrtf(1.0f / (float)V5_H_FC);
    for (int o = 0; o < V5_C_H1; o++)
        for (int i = 0; i < V5_C_IN; i++)
            for (int k = 0; k < 9; k++)
                an->w.w1[o][i][k] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s1);
    for (int o = 0; o < V5_C_H2; o++)
        for (int i = 0; i < V5_C_H1; i++)
            for (int k = 0; k < 9; k++)
                an->w.w2[o][i][k] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s2);
    for (int o = 0; o < V5_C_P; o++)
        for (int i = 0; i < V5_C_H2; i++)
            an->w.w3[o][i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * s3);
    for (int o = 0; o < V5_H_FC; o++)
        for (int i = 0; i < V5_F_DIM; i++)
            an->w.wf1[o][i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * sf1);
    for (int i = 0; i < V5_H_FC; i++)
        an->w.wf2[i] = (float)((rng_uniform(&rng) * 2.0 - 1.0) * sf2);
}

static void v5_backward_accum(const V5TinyNet *net, V5TinyNet *grad, const V5NetCache *c, float d_out) {
    grad->bf2 += d_out;
    float d_feat[V5_F_DIM];
    memset(d_feat, 0, sizeof(d_feat));
    for (int o = 0; o < V5_H_FC; o++) {
        grad->wf2[o] += d_out * c->fc1[o];
        if (c->fc1[o] > 0.0f) {
            float d_pre = d_out * net->wf2[o];
            grad->bf1[o] += d_pre;
            for (int i = 0; i < V5_F_DIM; i++) {
                grad->wf1[o][i] += d_pre * c->feat[i];
                d_feat[i] += d_pre * net->wf1[o][i];
            }
        }
    }
    float d_h2[25][V5_C_H2];
    memset(d_h2, 0, sizeof(d_h2));
    int fi = 0;
    for (int idx = 0; idx < 25; idx++) {
        for (int o = 0; o < V5_C_P; o++) {
            float df = d_feat[fi++];
            if (c->p3[idx][o] > 0.0f) {
                grad->b3[o] += df;
                for (int ci = 0; ci < V5_C_H2; ci++) {
                    grad->w3[o][ci] += df * c->h2[idx][ci];
                    d_h2[idx][ci] += df * net->w3[o][ci];
                }
            }
        }
    }
    for (int ch = 0; ch < V5_C_H2; ch++) {
        float da = d_feat[fi++] * (1.0f / 25.0f);
        float dm = d_feat[fi++];
        for (int idx = 0; idx < 25; idx++) d_h2[idx][ch] += da;
        d_h2[c->max_idx[ch]][ch] += dm;
    }
    float d_h1[25][V5_C_H1];
    memset(d_h1, 0, sizeof(d_h1));
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < V5_C_H2; o++) {
                if (c->h2[idx][o] <= 0.0f) continue;
                float d = d_h2[idx][o];
                grad->b2[o] += d;
                d_h1[idx][o] += d;
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy; if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx; if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        int nidx = ny * 5 + nx;
                        for (int ci = 0; ci < V5_C_H1; ci++) {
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
            for (int o = 0; o < V5_C_H1; o++) {
                if (c->h1[idx][o] <= 0.0f) continue;
                float d = d_h1[idx][o];
                grad->b1[o] += d;
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy; if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx; if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        int nidx = ny * 5 + nx;
                        for (int ci = 0; ci < V5_C_IN; ci++) {
                            grad->w1[o][ci][k] += d * c->x[nidx][ci];
                        }
                    }
                }
            }
        }
    }
}

static void v5_adam_step(V5AdamNet *an, float lr, float wd, int batch_sz) {
    an->step++;
    float inv_b = 1.0f / (float)batch_sz;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float c1 = 1.0f - powf(b1, (float)an->step);
    float c2 = 1.0f - powf(b2, (float)an->step);
    float *pw = (float *)&an->w, *pg = (float *)&an->g, *pm = (float *)&an->m, *pv = (float *)&an->v;
    for (int i = 0; i < V5_NET_N_PARAMS; i++) {
        float g = pg[i] * inv_b;
        if (g > 5.0f) g = 5.0f; else if (g < -5.0f) g = -5.0f;
        pm[i] = b1 * pm[i] + (1.0f - b1) * g;
        pv[i] = b2 * pv[i] + (1.0f - b2) * g * g;
        pw[i] = pw[i] * (1.0f - lr * wd) - lr * (pm[i] / c1) / (sqrtf(pv[i] / c2) + eps);
        pg[i] = 0.0f;
    }
}

typedef struct { float score; int label; } SP;
static int cmp_sp(const void *a, const void *b) {
    float sa = ((const SP *)a)->score, sb = ((const SP *)b)->score;
    return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
}
static double roc_auc(const float *scores, const int *labels, int n) {
    SP *arr = (SP *)malloc((size_t)n * sizeof(SP));
    int np = 0, nn = 0;
    for (int i = 0; i < n; i++) { arr[i].score = scores[i]; arr[i].label = labels[i]; if (labels[i]) np++; else nn++; }
    if (!np || !nn) { free(arr); return 0.5; }
    qsort(arr, (size_t)n, sizeof(SP), cmp_sp);
    double rs = 0.0; int i = 0;
    while (i < n) {
        int j = i + 1; while (j < n && arr[j].score == arr[i].score) j++;
        double ar = 0.5 * (double)(i + 1 + j);
        for (int k = i; k < j; k++) if (arr[k].label) rs += ar;
        i = j;
    }
    free(arr);
    return (rs - (double)np * (double)(np + 1) * 0.5) / ((double)np * (double)nn);
}

static void train_cycle_oracle(const char *tr_bin, const char *va_bin, const char *out_path, int use_rr) {
    FILE *f1 = fopen(tr_bin, "rb"), *f2 = fopen(va_bin, "rb");
    fseek(f1, 0, SEEK_END); long s1 = ftell(f1); rewind(f1);
    fseek(f2, 0, SEEK_END); long s2 = ftell(f2); rewind(f2);
    int n_tr = (int)(s1 / (long)sizeof(CycleRec)), n_va = (int)(s2 / (long)sizeof(CycleRec));
    CycleRec *tr = (CycleRec *)malloc((size_t)s1), *va = (CycleRec *)malloc((size_t)s2);
    fread(tr, sizeof(CycleRec), (size_t)n_tr, f1); fclose(f1);
    fread(va, sizeof(CycleRec), (size_t)n_va, f2); fclose(f2);

    int tr_die = 0; for (int i = 0; i < n_tr; i++) if (!tr[i].blast_before_death) tr_die++;
    float neg_w = (float)(n_tr - tr_die) / (float)(tr_die > 0 ? tr_die : 1);
    if (neg_w > 6.0f) neg_w = 6.0f;

    V5AdamNet an; v5_net_init(&an, use_rr ? 303ULL : 304ULL);
    V5TinyNet best_w; memset(&best_w, 0, sizeof(best_w));
    RngState rng; rng_seed(&rng, 404ULL);
    int *perm = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) perm[i] = i;

    float *probs = (float *)malloc((size_t)n_va * sizeof(float));
    int *lbls = (int *)malloc((size_t)n_va * sizeof(int));
    for (int i = 0; i < n_va; i++) lbls[i] = va[i].blast_before_death;

    double best_auc = 0.0;
    for (int ep = 1; ep <= 8; ep++) {
        for (int i = n_tr - 1; i > 0; i--) { int j = rng_int(&rng, i + 1); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        float lr = 0.0015f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / 8.0f));
        if (lr < 0.0002f) lr = 0.0002f;
        int bcnt = 0;
        for (int i = 0; i < n_tr; i++) {
            const CycleRec *r = &tr[perm[i]];
            V5NetCache c;
            v5_encode_board_sym(r->grid, use_rr ? r->rerolls_left : -1, rng_int(&rng, 8), c.x, c.glob);
            float logit = v5_net_forward(&an.w, &c);
            float p = 1.0f / (1.0f + expf(-logit));
            float w = r->blast_before_death ? 1.0f : neg_w;
            v5_backward_accum(&an.w, &an.g, &c, w * (p - (float)r->blast_before_death));
            if (++bcnt == 32 || i == n_tr - 1) { v5_adam_step(&an, lr, 1e-4f, bcnt); bcnt = 0; }
        }
        for (int i = 0; i < n_va; i++) {
            float lg = v5_net_eval_d4_avg(&an.w, va[i].grid, use_rr ? va[i].rerolls_left : -1);
            probs[i] = 1.0f / (1.0f + expf(-lg));
        }
        double auc = roc_auc(probs, lbls, n_va);
        if (auc > best_auc) { best_auc = auc; best_w = an.w; }
        printf("[CycleOracle use_rr=%d] EP=%d | Probe AUC=%.4f (best=%.4f)\n", use_rr, ep, auc, best_auc);
        fflush(stdout);
    }
    v5_save_net(out_path, &best_w, 1, 1.0f);
    printf("Saved %s (best AUC=%.4f)\n", out_path, best_auc);
    free(tr); free(va); free(perm); free(probs); free(lbls);
}

static void train_resid_value(const char *teacher_bin, const char *out_path) {
    FILE *fp = fopen(teacher_bin, "rb");
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); rewind(fp);
    int n_all = (int)(sz / (long)sizeof(TeacherRec));
    TeacherRec *all = (TeacherRec *)malloc((size_t)sz);
    fread(all, sizeof(TeacherRec), (size_t)n_all, fp); fclose(fp);

    TeacherRec *tr = (TeacherRec *)malloc((size_t)sz), *va = (TeacherRec *)malloc((size_t)sz);
    int n_tr = 0, n_va = 0;
    for (int i = 0; i < n_all; i++) { if (all[i].seed <= 600064) tr[n_tr++] = all[i]; else va[n_va++] = all[i]; }

    V5AdamNet an; v5_net_init(&an, 202ULL);
    V5TinyNet best_w; memset(&best_w, 0, sizeof(best_w));
    RngState rng; rng_seed(&rng, 505ULL);
    int *perm = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) perm[i] = i;

    float scale = 25.0f;
    double best_rot = 1e9;
    for (int ep = 1; ep <= 30; ep++) {
        for (int i = n_tr - 1; i > 0; i--) { int j = rng_int(&rng, i + 1); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        float lr = 0.0015f * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / 30.0f));
        if (lr < 0.0001f) lr = 0.0001f;
        int bcnt = 0;
        for (int i = 0; i < n_tr; i++) {
            const TeacherRec *r = &tr[perm[i]];
            V5NetCache c;
            v5_encode_board_sym(r->grid, -1, rng_int(&rng, 8), c.x, c.glob);
            float out = v5_net_forward(&an.w, &c);
            float tgt = (r->v_teacher - r->v_init) / scale;
            float wm = (r->empty >= 6 && r->empty <= 12) ? 1.5f : 1.0f;
            v5_backward_accum(&an.w, &an.g, &c, 2.0f * wm * (out - tgt));
            if (++bcnt == 32 || i == n_tr - 1) { v5_adam_step(&an, lr, 2e-4f, bcnt); bcnt = 0; }
        }
        if (ep % 5 == 0 || ep == 30) {
            double se_rot = 0.0; int nr = 0;
            for (int i = 0; i < n_va; i++) {
                float pred = va[i].v_init + v5_net_eval_d4_avg(&an.w, va[i].grid, -1) * scale;
                double e = (double)pred - (double)va[i].v_teacher;
                if (va[i].empty >= 6 && va[i].empty <= 12) { se_rot += e * e; nr++; }
            }
            double rmse_rot = sqrt(se_rot / (nr > 0 ? nr : 1));
            if (rmse_rot < best_rot) { best_rot = rmse_rot; best_w = an.w; }
            printf("[ResidValue] EP=%2d | VA RMSE_rot=%.2f (best=%.2f)\n", ep, rmse_rot, best_rot);
            fflush(stdout);
        }
    }
    v5_save_net(out_path, &best_w, 2, scale);
    printf("Saved %s (best RMSE_rot=%.2f)\n", out_path, best_rot);
    free(all); free(tr); free(va); free(perm);
}

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "Usage: %s <cyc_tr> <cyc_va> <teacher_bin> <out_cyc_board> <out_resid>\n", argv[0]);
        return 1;
    }
    td_init_tables();
    /* Pure-board cycle oracle (use_rr=0) so reranking candidate moves on the same turn is 100% spatial! */
    train_cycle_oracle(argv[1], argv[2], argv[4], 0);
    train_resid_value(argv[3], argv[5]);
    return 0;
}
