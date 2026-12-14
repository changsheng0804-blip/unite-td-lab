/*
 * E-024 Phase 2: L2-Anchored Proximal Value Distillation Trainer (Pure C)
 * Starts directly from V4.1 Champion merged weights (w_init), trains on
 * deep-search teacher targets (empty=6..12 rot-zone + tight/open anchors)
 * with L2 proximal anchor toward w_init to prevent catastrophic forgetting.
 *
 * Also measures exact held-out RMSE (by empty zone) and pairwise ranking
 * accuracy (does the distilled 1-ply leaf agree with the deep teacher on
 * contrastive pairs from the same board?).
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

static float W_INIT[TOTAL_V6_WEIGHTS];

static void eval_split(
    const TeacherRec *recs, int n, const float *W,
    double *out_rmse_all, double *out_rmse_rot, double *out_pair_acc, int *out_n_pairs
) {
    double se_all = 0.0, se_rot = 0.0;
    int n_rot = 0;
    int n_pairs = 0, n_correct = 0;

    for (int i = 0; i < n; i++) {
        float pred = eval_board_and_r_from_buf(W, R_MODELS[0], recs[i].grid, recs[i].empty, 0, 0);
        double err = (double)pred - (double)recs[i].v_teacher;
        se_all += err * err;
        if (recs[i].empty >= 6 && recs[i].empty <= 12) {
            se_rot += err * err;
            n_rot++;
        }
        /* Pairwise check with next record if same pair_id and meaningful teacher gap (> 5 pts) */
        if (i + 1 < n && recs[i].pair_id == recs[i + 1].pair_id) {
            double td = (double)recs[i].v_teacher - (double)recs[i + 1].v_teacher;
            if (fabs(td) >= 5.0) {
                float pred2 = eval_board_and_r_from_buf(W, R_MODELS[0], recs[i + 1].grid, recs[i + 1].empty, 0, 0);
                double pd = (double)pred - (double)pred2;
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

static void update_sample_anchored(
    float *W, const float *W0, const TeacherRec *rec,
    float lr, float reg, float err_clip, float rot_weight
) {
    int ec = rec->empty;
    if (ec <= 0) return;
    int phase = (ec >= 9) ? 1 : 0;
    int feat_mode = MODEL_FEAT_MODE;
    int gk[14];
    compute_global_indices_and_rctx(rec->grid, ec, phase, feat_mode, gk, NULL, NULL);

    float pred = eval_phase_part(W, rec->grid, phase);
    int n_glob = feat_mode_n_globals(feat_mode);
    for (int i = 0; i < n_glob; i++) pred += W[gk[i]];

    float err = rec->v_teacher - pred;
    if (err > err_clip) err = err_clip;
    else if (err < -err_clip) err = -err_clip;

    float w_mult = (ec >= 6 && ec <= 12) ? rot_weight : 1.0f;
    float n_act = feat_mode_n_active(feat_mode);
    float step = (lr * w_mult / n_act) * err;
    float prox = reg; /* pull active weights gently toward W0 */

    int p_off = phase * PHASE_STRIDE;
    W[p_off] += step - prox * (W[p_off] - W0[p_off]);

    int off_t4 = p_off + 1;
    for (int t = 0; t < N_T4; t++) {
        float *tbl = W + off_t4 + t * SZ_T4;
        const float *tbl0 = W0 + off_t4 + t * SZ_T4;
        for (int s = 0; s < 8; s++) {
            int k = idx4(rec->grid, POS_T4[t][s]);
            tbl[k] += step - prox * (tbl[k] - tbl0[k]);
        }
    }
    int off_t3 = off_t4 + N_T4 * SZ_T4;
    for (int t = 0; t < N_T3; t++) {
        float *tbl = W + off_t3 + t * SZ_T3;
        const float *tbl0 = W0 + off_t3 + t * SZ_T3;
        for (int s = 0; s < 8; s++) {
            int k = idx3(rec->grid, POS_T3[t][s]);
            tbl[k] += step - prox * (tbl[k] - tbl0[k]);
        }
    }
    for (int i = 0; i < n_glob; i++) {
        int k = gk[i];
        W[k] += step - prox * (W[k] - W0[k]);
    }
}

int main(int argc, char **argv) {
    const char *init_path = NULL;
    const char *data_path = NULL;
    const char *out_path = NULL;
    float lr = 0.03f;
    float reg = 0.002f;
    float err_clip = 250.0f;
    float rot_weight = 1.5f;
    int epochs = 6;
    int val_seed_from = 600097;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--init") == 0 && i + 1 < argc) init_path = argv[++i];
        else if (strcmp(argv[i], "--data") == 0 && i + 1 < argc) data_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) lr = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--reg") == 0 && i + 1 < argc) reg = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--clip") == 0 && i + 1 < argc) err_clip = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rot-w") == 0 && i + 1 < argc) rot_weight = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) epochs = atoi(argv[++i]);
        else if (strcmp(argv[i], "--val-seed-from") == 0 && i + 1 < argc) val_seed_from = atoi(argv[++i]);
    }

    if (!init_path || !data_path || !out_path) {
        fprintf(stderr, "Usage: distill_train --init <w.bin> --data <recs.bin> --out <out.bin>\n");
        return 1;
    }

    td_init_tables();
    if (td_load_weights(init_path) != 0) {
        fprintf(stderr, "Failed to load init %s\n", init_path);
        return 1;
    }
    memcpy(W_INIT, MODELS[0], sizeof(W_INIT));

    FILE *fp = fopen(data_path, "rb");
    if (!fp) {
        fprintf(stderr, "Failed to open data %s\n", data_path);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    int n_all = (int)(fsz / (long)sizeof(TeacherRec));
    TeacherRec *all = (TeacherRec *)malloc((size_t)n_all * sizeof(TeacherRec));
    if ((int)fread(all, sizeof(TeacherRec), (size_t)n_all, fp) != n_all) {
        fprintf(stderr, "Read error on %s\n", data_path);
        fclose(fp);
        free(all);
        return 1;
    }
    fclose(fp);

    TeacherRec *tr = (TeacherRec *)malloc((size_t)n_all * sizeof(TeacherRec));
    TeacherRec *va = (TeacherRec *)malloc((size_t)n_all * sizeof(TeacherRec));
    int n_tr = 0, n_va = 0;
    for (int i = 0; i < n_all; i++) {
        if (all[i].seed >= val_seed_from) va[n_va++] = all[i];
        else tr[n_tr++] = all[i];
    }

    double r_all, r_rot, p_acc;
    int n_p;
    eval_split(va, n_va, W_INIT, &r_all, &r_rot, &p_acc, &n_p);
    printf("INIT_HOLDOUT (n_tr=%d, n_va=%d, pairs=%d) | RMSE_all=%.2f | RMSE_rot=%.2f | PairAcc=%.2f%%\n",
           n_tr, n_va, n_p, r_all, r_rot, p_acc);

    int *order = (int *)malloc((size_t)n_tr * sizeof(int));
    for (int i = 0; i < n_tr; i++) order[i] = i;
    uint64_t shuf_state = 0x20261212ULL;

    double best_val_rot = 1e18;
    float *W_BEST = (float *)malloc(sizeof(W_INIT));
    memcpy(W_BEST, W_INIT, sizeof(W_INIT));

    for (int ep = 1; ep <= epochs; ep++) {
        /* Fisher-Yates shuffle */
        for (int i = n_tr - 1; i > 0; i--) {
            int j = (int)(splitmix64(&shuf_state) % (uint64_t)(i + 1));
            int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        float cur_lr = lr * (1.0f - 0.5f * (float)(ep - 1) / (float)(epochs > 1 ? epochs - 1 : 1));
        for (int i = 0; i < n_tr; i++) {
            update_sample_anchored(MODELS[0], W_INIT, &tr[order[i]], cur_lr, reg, err_clip, rot_weight);
        }

        double tr_all, tr_rot, tr_pa;
        int tr_np;
        eval_split(tr, n_tr, MODELS[0], &tr_all, &tr_rot, &tr_pa, &tr_np);
        eval_split(va, n_va, MODELS[0], &r_all, &r_rot, &p_acc, &n_p);
        const char *mark = "";
        if (r_rot < best_val_rot) {
            best_val_rot = r_rot;
            memcpy(W_BEST, MODELS[0], sizeof(W_INIT));
            mark = " *BEST*";
        }
        printf("EP %2d (lr=%.4f) | TR rmse=%.2f(rot=%.2f) pair=%.2f%% | VA rmse=%.2f(rot=%.2f) pair=%.2f%%%s\n",
               ep, cur_lr, tr_all, tr_rot, tr_pa, r_all, r_rot, p_acc, mark);
    }

    /* Check weight drift L2 / max */
    double sum_sq = 0.0, max_d = 0.0;
    uint32_t nw = feat_mode_n_weights(MODEL_FEAT_MODE);
    for (uint32_t i = 0; i < nw; i++) {
        double d = fabs((double)W_BEST[i] - (double)W_INIT[i]);
        sum_sq += d * d;
        if (d > max_d) max_d = d;
    }
    printf("Weight drift vs Champion: rms=%.4f, max=%.2f\n", sqrt(sum_sq / nw), max_d);

    save_weights_buf(out_path, W_BEST, R_MODELS[0], 0.992f, 0, 0, MODEL_FEAT_MODE);
    printf("Saved distilled model to %s\n", out_path);

    free(W_BEST);
    free(order);
    free(tr);
    free(va);
    free(all);
    return 0;
}
