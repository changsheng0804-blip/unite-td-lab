/*
 * E-043 Offline Probe: Does a 5x5 Global Spatial ConvNet (v5_tiny_net)
 * capture genuine escape-failure signal beyond V4.1 (empty + V_leaf + rr)
 * and E-037 dynamic signals (mu1_net + p_stall)?
 *
 * Strictly zero-leakage splits:
 *   - Train (781 entries, seeds 700001..700080 train split): fit OLS & ConvNet
 *   - Val   (224 entries, seeds 700001..700080 val split)  : early stopping & alpha tuning
 *   - Test  (325 entries, seeds 710001..710025 independent): final out-of-sample evaluation
 *
 * Compile & Run:
 *   clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/e043_conv5x5_probe \
 *     learned_leaf_exp/v4_train/e043_conv5x5_probe.c -lm && \
 *   ./learned_leaf_exp/v4_train/e043_conv5x5_probe
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#include "td_v4_2.c"
#include "v5_tiny_net.h"

typedef struct {
    int entry_id, seed, turn;
    int empty0, stars0, adj0, rr0, n_reps;
    double v_leaf, mu1_net, p_stall;
    double fail_hat, died_rate;
    int8_t grid[25];
} ProbeRec;

static bool p_int(const char *line, const char *key, int *out) {
    char pat[64]; snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat); if (!p) return false;
    p = strchr(p + strlen(pat), ':'); if (!p) return false;
    *out = (int)strtol(p + 1, NULL, 10); return true;
}

static bool p_dbl(const char *line, const char *key, double *out) {
    char pat[64]; snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat); if (!p) return false;
    p = strchr(p + strlen(pat), ':'); if (!p) return false;
    *out = strtod(p + 1, NULL); return true;
}

static bool p_grid(const char *line, int8_t grid[25]) {
    const char *p = strstr(line, "\"grid\""); if (!p) return false;
    p = strchr(p, '['); if (!p) return false;
    p++;
    for (int i = 0; i < 25; i++) {
        char *ep = NULL;
        grid[i] = (int8_t)strtol(p, &ep, 10);
        if (ep == p) return false;
        p = ep;
        while (*p == ' ' || *p == ',' || *p == '\t') p++;
    }
    return true;
}

static int load_probe_jsonl(const char *path, ProbeRec **arr, int cur_n, int *cap) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return cur_n; }
    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] != '{') continue;
        if (cur_n >= *cap) {
            *cap = (*cap == 0) ? 512 : (*cap * 2);
            *arr = (ProbeRec *)realloc(*arr, (size_t)(*cap) * sizeof(ProbeRec));
        }
        ProbeRec *r = &(*arr)[cur_n];
        memset(r, 0, sizeof(*r));
        if (!p_grid(line, r->grid)) continue;
        p_int(line, "entry_id", &r->entry_id);
        p_int(line, "seed", &r->seed);
        p_int(line, "turn", &r->turn);
        p_int(line, "empty0", &r->empty0);
        p_int(line, "stars0", &r->stars0);
        p_int(line, "adj0", &r->adj0);
        p_int(line, "rr0", &r->rr0);
        p_int(line, "n", &r->n_reps);
        p_dbl(line, "v_leaf", &r->v_leaf);
        p_dbl(line, "mu1_net", &r->mu1_net);
        p_dbl(line, "p_stall", &r->p_stall);
        p_dbl(line, "fail_hat", &r->fail_hat);
        p_dbl(line, "died_rate", &r->died_rate);
        cur_n++;
    }
    fclose(fp);
    return cur_n;
}

/* Ridge OLS via Gaussian elimination (dim <= 8) */
static void fit_ols(const double *X, const double *y, int n, int d, double ridge, double *beta) {
    double A[8][9];
    memset(A, 0, sizeof(A));
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < d; j++) {
            double s = (i == j && i > 0) ? ridge : 0.0;
            for (int r = 0; r < n; r++) s += X[r * d + i] * X[r * d + j];
            A[i][j] = s;
        }
        double sy = 0.0;
        for (int r = 0; r < n; r++) sy += X[r * d + i] * y[r];
        A[i][d] = sy;
    }
    for (int col = 0; col < d; col++) {
        int piv = col;
        for (int r = col + 1; r < d; r++) if (fabs(A[r][col]) > fabs(A[piv][col])) piv = r;
        for (int c = col; c <= d; c++) { double t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t; }
        double div = A[col][col];
        for (int c = col; c <= d; c++) A[col][c] /= div;
        for (int r = 0; r < d; r++) {
            if (r == col) continue;
            double f = A[r][col];
            for (int c = col; c <= d; c++) A[r][c] -= f * A[col][c];
        }
    }
    for (int i = 0; i < d; i++) beta[i] = A[i][d];
}

static void make_feat_A(const ProbeRec *r, double out[5]) {
    double v = r->v_leaf / 1000.0;
    out[0] = 1.0;
    out[1] = (double)r->empty0 / 10.0;
    out[2] = v;
    out[3] = v * v;
    out[4] = (double)r->rr0 / 3.0;
}

static void make_feat_B(const ProbeRec *r, double out[7]) {
    make_feat_A(r, out);
    out[5] = r->mu1_net;
    out[6] = r->p_stall;
}

/* Metrics */
typedef struct { double s; int y; } AUCItem;
static int cmp_auc(const void *a, const void *b) {
    double sa = ((const AUCItem *)a)->s, sb = ((const AUCItem *)b)->s;
    return (sa < sb) ? -1 : ((sa > sb) ? 1 : 0);
}
static double calc_auc(const double *pred, const double *y_cont, int n, double thresh) {
    AUCItem *arr = (AUCItem *)malloc((size_t)n * sizeof(AUCItem));
    int np = 0, nn = 0;
    for (int i = 0; i < n; i++) {
        arr[i].s = pred[i];
        arr[i].y = (y_cont[i] >= thresh) ? 1 : 0;
        if (arr[i].y) np++; else nn++;
    }
    if (!np || !nn) { free(arr); return 0.5; }
    qsort(arr, (size_t)n, sizeof(AUCItem), cmp_auc);
    double rs = 0.0; int i = 0;
    while (i < n) {
        int j = i + 1; while (j < n && arr[j].s == arr[i].s) j++;
        double ar = 0.5 * (double)(i + 1 + j);
        for (int k = i; k < j; k++) if (arr[k].y) rs += ar;
        i = j;
    }
    free(arr);
    return (rs - (double)np * (double)(np + 1) * 0.5) / ((double)np * (double)nn);
}

static double calc_pearson(const double *a, const double *b, int n) {
    double ma = 0, mb = 0;
    for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double num = 0, da = 0, db = 0;
    for (int i = 0; i < n; i++) {
        double xa = a[i] - ma, xb = b[i] - mb;
        num += xa * xb; da += xa * xa; db += xb * xb;
    }
    return (da > 1e-12 && db > 1e-12) ? (num / sqrt(da * db)) : 0.0;
}

static void print_eval_row(const char *name, const double *pred, const double *y, int n, double r2_max) {
    double my = 0; for (int i = 0; i < n; i++) my += y[i]; my /= n;
    double sse = 0, sst = 0;
    for (int i = 0; i < n; i++) {
        double e = pred[i] - y[i]; sse += e * e;
        double d = y[i] - my; sst += d * d;
    }
    double rmse = sqrt(sse / n);
    double r2 = 1.0 - sse / sst;
    double r2_adj = r2 / r2_max;
    double pr = calc_pearson(pred, y, n);
    double auc25 = calc_auc(pred, y, n, 0.25);
    printf("  %-34s | RMSE=%.4f | R2=%+.4f (%.1f%% of ceil) | r=%+.4f | AUC(>=.25)=%.4f\n",
           name, rmse, r2, 100.0 * r2_adj, pr, auc25);
}

/* Adam + Backprop from e031_train_v5_nets.c */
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

static void train_conv_ens(
    const ProbeRec *tr, const double *y_tr, int n_tr,
    const ProbeRec *va, const double *y_va, int n_va,
    const ProbeRec *te, int n_te,
    int n_seeds, int epochs, float lr0, float wd,
    double *out_va_pred, double *out_te_pred
) {
    memset(out_va_pred, 0, (size_t)n_va * sizeof(double));
    memset(out_te_pred, 0, (size_t)n_te * sizeof(double));
    int *perm = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) perm[i] = i;

    for (int s = 0; s < n_seeds; s++) {
        V5AdamNet an; v5_net_init(&an, 1001ULL + (uint64_t)s * 97ULL);
        V5TinyNet best_w = an.w;
        RngState rng; rng_seed(&rng, 5001ULL + (uint64_t)s * 131ULL);
        double best_mse = 1e18;
        int best_ep = 0;

        for (int ep = 1; ep <= epochs; ep++) {
            for (int i = n_tr - 1; i > 0; i--) {
                int j = rng_int(&rng, i + 1);
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            float lr = lr0 * 0.5f * (1.0f + cosf(3.14159265f * (float)(ep - 1) / (float)epochs));
            if (lr < lr0 * 0.05f) lr = lr0 * 0.05f;
            int bcnt = 0;
            for (int i = 0; i < n_tr; i++) {
                const ProbeRec *r = &tr[perm[i]];
                V5NetCache c;
                v5_encode_board_sym(r->grid, r->rr0, rng_int(&rng, 8), c.x, c.glob);
                float out = v5_net_forward(&an.w, &c);
                float tgt = (float)y_tr[perm[i]];
                v5_backward_accum(&an.w, &an.g, &c, 2.0f * (out - tgt));
                if (++bcnt == 32 || i == n_tr - 1) { v5_adam_step(&an, lr, wd, bcnt); bcnt = 0; }
            }
            if (ep % 2 == 0 || ep == epochs) {
                double mse = 0.0;
                for (int i = 0; i < n_va; i++) {
                    double p = (double)v5_net_eval_d4_avg(&an.w, va[i].grid, va[i].rr0);
                    double e = p - y_va[i];
                    mse += e * e;
                }
                mse /= n_va;
                if (mse < best_mse) { best_mse = mse; best_w = an.w; best_ep = ep; }
            }
        }
        printf("    seed %d: best_ep=%2d val_RMSE=%.4f\n", s, best_ep, sqrt(best_mse));
        fflush(stdout);
        for (int i = 0; i < n_va; i++) out_va_pred[i] += (double)v5_net_eval_d4_avg(&best_w, va[i].grid, va[i].rr0) / n_seeds;
        for (int i = 0; i < n_te; i++) out_te_pred[i] += (double)v5_net_eval_d4_avg(&best_w, te[i].grid, te[i].rr0) / n_seeds;
    }
    free(perm);
}

int main(void) {
    td_init_tables();

    ProbeRec *tr = NULL, *va = NULL, *te = NULL;
    int cap_tr = 0, cap_va = 0, cap_te = 0;
    int n_tr = load_probe_jsonl("learned_leaf_exp/v4_train/datasets/e043/train_agg/descent_train.jsonl", &tr, 0, &cap_tr);
    int n_va = load_probe_jsonl("learned_leaf_exp/v4_train/datasets/e043/train_agg/descent_val.jsonl", &va, 0, &cap_va);
    int n_te = load_probe_jsonl("learned_leaf_exp/v4_train/datasets/e043/eval_agg/descent_train.jsonl", &te, 0, &cap_te);
    n_te = load_probe_jsonl("learned_leaf_exp/v4_train/datasets/e043/eval_agg/descent_val.jsonl", &te, n_te, &cap_te);

    printf("Loaded E-043 Probe Splits: train=%d | val=%d | held-out test=%d\n", n_tr, n_va, n_te);

    double *y_tr = (double *)malloc((size_t)n_tr * sizeof(double));
    double *y_va = (double *)malloc((size_t)n_va * sizeof(double));
    double *y_te = (double *)malloc((size_t)n_te * sizeof(double));
    for (int i = 0; i < n_tr; i++) y_tr[i] = tr[i].fail_hat;
    for (int i = 0; i < n_va; i++) y_va[i] = va[i].fail_hat;
    for (int i = 0; i < n_te; i++) y_te[i] = te[i].fail_hat;

    /* Compute exact theoretical noise ceiling on held-out test set */
    double mean_te = 0.0; for (int i = 0; i < n_te; i++) mean_te += y_te[i]; mean_te /= n_te;
    double var_tot = 0.0, var_noise = 0.0;
    for (int i = 0; i < n_te; i++) {
        double d = y_te[i] - mean_te; var_tot += d * d;
        int nr = te[i].n_reps > 1 ? te[i].n_reps : 16;
        var_noise += y_te[i] * (1.0 - y_te[i]) / (double)(nr - 1);
    }
    var_tot /= n_te;
    var_noise /= n_te;
    double var_true = var_tot - var_noise;
    double r2_max = (var_true > 1e-9) ? (var_true / var_tot) : 1.0;
    printf("Held-out Test (n=%d, 16 reps/entry): mean=%.4f | SD_total=%.4f | SD_noise=%.4f | SD_true_signal=%.4f | R2_ceiling=%.4f\n\n",
           n_te, mean_te, sqrt(var_tot), sqrt(var_noise), sqrt(var_true > 0 ? var_true : 0), r2_max);

    /* Fit Model A (empty + V_leaf + V_leaf^2 + rr) and Model B (+ mu1_net + p_stall) */
    double *XA_tr = (double *)malloc((size_t)(n_tr * 5) * sizeof(double));
    double *XB_tr = (double *)malloc((size_t)(n_tr * 7) * sizeof(double));
    for (int i = 0; i < n_tr; i++) {
        make_feat_A(&tr[i], &XA_tr[i * 5]);
        make_feat_B(&tr[i], &XB_tr[i * 7]);
    }
    double betaA[5], betaB[7];
    fit_ols(XA_tr, y_tr, n_tr, 5, 1e-4, betaA);
    fit_ols(XB_tr, y_tr, n_tr, 7, 1e-4, betaB);

    double *pA_te = (double *)malloc((size_t)n_te * sizeof(double));
    double *pB_tr = (double *)malloc((size_t)n_tr * sizeof(double));
    double *pB_va = (double *)malloc((size_t)n_va * sizeof(double));
    double *pB_te = (double *)malloc((size_t)n_te * sizeof(double));
    double *res_tr = (double *)malloc((size_t)n_tr * sizeof(double));
    double *res_va = (double *)malloc((size_t)n_va * sizeof(double));
    double *res_te = (double *)malloc((size_t)n_te * sizeof(double));

    for (int i = 0; i < n_tr; i++) {
        double f[7]; make_feat_B(&tr[i], f);
        double s = 0; for (int j = 0; j < 7; j++) s += betaB[j] * f[j];
        pB_tr[i] = s; res_tr[i] = y_tr[i] - s;
    }
    for (int i = 0; i < n_va; i++) {
        double f[7]; make_feat_B(&va[i], f);
        double s = 0; for (int j = 0; j < 7; j++) s += betaB[j] * f[j];
        pB_va[i] = s; res_va[i] = y_va[i] - s;
    }
    for (int i = 0; i < n_te; i++) {
        double fA[5], fB[7]; make_feat_A(&te[i], fA); make_feat_B(&te[i], fB);
        double sA = 0, sB = 0;
        for (int j = 0; j < 5; j++) sA += betaA[j] * fA[j];
        for (int j = 0; j < 7; j++) sB += betaB[j] * fB[j];
        pA_te[i] = sA; pB_te[i] = sB; res_te[i] = y_te[i] - sB;
    }

    printf("Training 5x5 Spatial ConvNet (Direct fail_hat, 3-seed ensemble, D4 aug)...\n");
    double *c_dir_va = (double *)malloc((size_t)n_va * sizeof(double));
    double *c_dir_te = (double *)malloc((size_t)n_te * sizeof(double));
    train_conv_ens(tr, y_tr, n_tr, va, y_va, n_va, te, n_te, 3, 40, 0.0012f, 1e-3f, c_dir_va, c_dir_te);

    printf("Training 5x5 Spatial ConvNet (Residual over Model B, 3-seed ensemble, D4 aug)...\n");
    double *c_res_va = (double *)malloc((size_t)n_va * sizeof(double));
    double *c_res_te = (double *)malloc((size_t)n_te * sizeof(double));
    train_conv_ens(tr, res_tr, n_tr, va, res_va, n_va, te, n_te, 3, 40, 0.0010f, 2e-3f, c_res_va, c_res_te);

    /* Fit blend alpha on val split only */
    double num_a = 0, den_a = 0;
    for (int i = 0; i < n_va; i++) { num_a += c_res_va[i] * res_va[i]; den_a += c_res_va[i] * c_res_va[i]; }
    double alpha_res = (den_a > 1e-9) ? (num_a / den_a) : 0.0;
    if (alpha_res < 0.0) alpha_res = 0.0;
    if (alpha_res > 1.5) alpha_res = 1.5;

    /* Also fit optimal blend of pB + c_dir on val split */
    double Xbl_va[224 * 3];
    for (int i = 0; i < n_va; i++) { Xbl_va[i * 3 + 0] = 1.0; Xbl_va[i * 3 + 1] = pB_va[i]; Xbl_va[i * 3 + 2] = c_dir_va[i]; }
    double beta_bl[3];
    fit_ols(Xbl_va, y_va, n_va, 3, 1e-4, beta_bl);

    double *pE_res_te = (double *)malloc((size_t)n_te * sizeof(double));
    double *pE_dir_te = (double *)malloc((size_t)n_te * sizeof(double));
    for (int i = 0; i < n_te; i++) {
        pE_res_te[i] = pB_te[i] + alpha_res * c_res_te[i];
        pE_dir_te[i] = beta_bl[0] + beta_bl[1] * pB_te[i] + beta_bl[2] * c_dir_te[i];
    }

    printf("\n=== Held-Out Test Results (325 independent entries, seeds 710001..710025) ===\n");
    print_eval_row("A: empty + V_leaf + V^2 + rr", pA_te, y_te, n_te, r2_max);
    print_eval_row("B: A + mu1_net + p_stall", pB_te, y_te, n_te, r2_max);
    print_eval_row("C: 5x5 ConvNet (Direct)", c_dir_te, y_te, n_te, r2_max);
    print_eval_row("D: B + 5x5 ConvNet Residual", pE_res_te, y_te, n_te, r2_max);
    print_eval_row("E: Blend(B, 5x5 ConvNet Direct)", pE_dir_te, y_te, n_te, r2_max);

    /* Partial correlation of ConvNet predictions with test residual (y - pB) */
    double pr_res = calc_pearson(c_res_te, res_te, n_te);
    double t_res = pr_res * sqrt((double)(n_te - 2) / (1.0 - pr_res * pr_res + 1e-12));
    double pr_dir = calc_pearson(c_dir_te, res_te, n_te);
    double t_dir = pr_dir * sqrt((double)(n_te - 2) / (1.0 - pr_dir * pr_dir + 1e-12));
    printf("\nResidual Signal Check (controlling empty, V_leaf, V^2, rr, mu1_net, p_stall):\n");
    printf("  val blend alpha_res=%.3f | beta_bl=(%.3f, B=%.3f, Conv=%.3f)\n", alpha_res, beta_bl[0], beta_bl[1], beta_bl[2]);
    printf("  corr(Conv_Resid,  y - pred_B) = %+.4f  (t = %+.2f)\n", pr_res, t_res);
    printf("  corr(Conv_Direct, y - pred_B) = %+.4f  (t = %+.2f)\n", pr_dir, t_dir);

    free(tr); free(va); free(te); free(y_tr); free(y_va); free(y_te);
    free(XA_tr); free(XB_tr); free(pA_te); free(pB_tr); free(pB_va); free(pB_te);
    free(res_tr); free(res_va); free(res_te);
    free(c_dir_va); free(c_dir_te); free(c_res_va); free(c_res_te);
    free(pE_res_te); free(pE_dir_te);
    return 0;
}
