/*
 * E-046 Pure-C VOI (Value of Information) & Quiet-Move Diagnostic Probe
 *
 * Tests whether deep-search decision flips (3-ply vs 2-ply, 4-ply vs 3-ply)
 * and saved regret (q4_gain) concentrate in:
 *   1. Quiet (non-merging) moves vs Merge moves
 *   2. Flat candidate distributions (small gap12_q2, many near-ties)
 *   3. 4-Model epistemic disagreement (Score vs Surv / internal 4-slot disagreement)
 *   4. 1-ply -> 2-ply rank flips (high sensitivity to next-card deals)
 *   vs. simple empty_count buckets (<=7 vs 8..12 vs 13).
 *
 * Uses ONLY tune seeds (31001..31040). Zero touch to val or report_sealed.
 *
 * Compile:
 *   clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/e046_voi_probe \
 *     learned_leaf_exp/v4_train/e046_voi_probe.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/wait.h>
#include <time.h>

#include "td_v4_2.c"

static const char *V41_MODEL_PATHS[4] = {
    "learned_leaf_exp/v4_train/models/phase3b/V41_Score_g990_l70_s2_swa.bin",
    "learned_leaf_exp/v4_train/models/phase3b/V41_Score_g995_l70_s2_swa.bin",
    "learned_leaf_exp/v4_train/models/phase3b/V41_Score_g992_l75_s2_swa.bin",
    "learned_leaf_exp/v4_train/models/phase3b/V41_Surv_g992_l60_s2_swa.bin"
};
static const double V41_MODEL_SCALES[4] = {1.25, 0.625, 1.0, 8.33};

typedef struct {
    int seed;
    int turn;
    int empty;
    int is_double;
    int nc;
    int n_uniq;
    int rr;
    int best1_delta;
    int best2_delta;
    int any_merge;
    int is_quiet;        /* best2_delta == 0 */
    int all_quiet;       /* any_merge == 0 */
    int flip_2v1;
    int flip_3v2;
    int flip_4v3;
    int flip_4v2;
    int did_4ply;
    int model_disagree;  /* 4 models don't all agree on top-1 among top-8 q2 */
    int surv_disagree;   /* Surv slot 3 disagrees with Score ensemble (0..2) */
    int n_near15_q2;     /* unique moves within 15 pts of best q2 */
    double gap12_q1;
    double gap12_q2;
    double gap12_q3;
    double gain_3v2;     /* q3(best3) - q3(best2) */
    double gain_4v3;     /* q4(best4) - q4(best3) */
    double gain_4v2;     /* q4(best4) - q4(best2) */
    double surv_swing;   /* how much Surv prefers its top-1 over AVG's best2 */
} ProbeRow;

static int load_v41_champ(void) {
    td_init_tables();
    for (int i = 0; i < 4; i++) {
        int rc = td_load_weights_slot(V41_MODEL_PATHS[i], i);
        if (rc != 0) {
            fprintf(stderr, "Failed to load V4.1 slot %d: %s\n", i, V41_MODEL_PATHS[i]);
            return rc;
        }
    }
    for (int i = 0; i < 4; i++) td_set_slot_scale(i, V41_MODEL_SCALES[i]);
    td_set_ensemble_count(4);
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);
    return 0;
}

static bool probe_position(
    const CState *root, int is_double, int num1, int num2,
    int rr, int seed, int turn, double gamma, ProbeRow *out
) {
    memset(out, 0, sizeof(*out));
    out->seed = seed;
    out->turn = turn;
    out->empty = root->empty_count;
    out->is_double = is_double;
    out->rr = rr;

    CandMove cands[80];
    int nc = 0;
    int any_merge = 0;

    if (!is_double) {
        for (int i = 0; i < 25; i++) {
            if (root->grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(root, i, num1, -1, 0, &cm->ns, &cm->delta, NULL);
            if (cm->delta > 0) any_merge = 1;
            cm->v = (double)cm->delta +
                    (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm->ns.grid, cm->ns.empty_count, 0, 0) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root->grid[a] == 0 && root->grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(root, a, num1, b, num2, &cm1->ns, &cm1->delta, NULL);
                if (cm1->delta > 0) any_merge = 1;
                cm1->v = (double)cm1->delta +
                         (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm1->ns.grid, cm1->ns.empty_count, 0, 0) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(root, b, num1, a, num2, &cm2->ns, &cm2->delta, NULL);
                if (cm2->delta > 0) any_merge = 1;
                cm2->v = (double)cm2->delta +
                         (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm2->ns.grid, cm2->ns.empty_count, 0, 0) : 0.0);
            }
        }
    }
    if (nc < 2) return false;

    int beam_root = (root->empty_count <= 9) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    int uniq_idx[20];
    int n_uniq = 0;
    for (int i = 0; i < beam_root; i++) {
        bool dup = false;
        for (int j = 0; j < n_uniq; j++) {
            int u = uniq_idx[j];
            if (cands[i].delta == cands[u].delta && memcmp(cands[i].ns.grid, cands[u].ns.grid, 25) == 0) {
                dup = true; break;
            }
        }
        if (!dup) uniq_idx[n_uniq++] = i;
    }
    if (n_uniq < 2) return false;

    out->nc = nc;
    out->n_uniq = n_uniq;
    out->any_merge = any_merge;
    out->all_quiet = (any_merge == 0) ? 1 : 0;
    out->best1_delta = cands[uniq_idx[0]].delta;
    out->gap12_q1 = cands[uniq_idx[0]].v - cands[uniq_idx[1]].v;

    /* Stage 1: 2-ply (exact 1 future card) */
    double q2_vals[20];
    int ord2[20];
    for (int ui = 0; ui < n_uniq; ui++) {
        CandMove *cm = &cands[uniq_idx[ui]];
        q2_vals[ui] = (double)cm->delta +
                      (cm->ns.empty_count > 0 ? gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, 0, 0, 1, 2, gamma) : 0.0);
        ord2[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) {
            if (q2_vals[ord2[j]] > q2_vals[ord2[best]]) best = j;
        }
        if (best != i) { int t = ord2[i]; ord2[i] = ord2[best]; ord2[best] = t; }
    }

    int best2_ui = ord2[0];
    out->best2_delta = cands[uniq_idx[best2_ui]].delta;
    out->is_quiet = (out->best2_delta == 0) ? 1 : 0;
    out->flip_2v1 = (best2_ui != 0) ? 1 : 0;
    out->gap12_q2 = q2_vals[ord2[0]] - q2_vals[ord2[1]];
    int near15 = 0;
    for (int i = 0; i < n_uniq; i++) {
        if (q2_vals[ord2[0]] - q2_vals[ord2[i]] <= 15.0) near15++;
    }
    out->n_near15_q2 = near15;

    /* Cheap 4-model disagreement on top-8 q2 candidates (1-ply per-slot eval) */
    int k_m = (n_uniq < 8) ? n_uniq : 8;
    int top1_m[4] = {0, 0, 0, 0};
    double best_m[4] = {-1e18, -1e18, -1e18, -1e18};
    double score_ens_best = -1e18;
    int score_ens_top1 = 0;
    double surv_val_at_best2 = 0.0;

    for (int i = 0; i < k_m; i++) {
        int ui = ord2[i];
        CandMove *cm = &cands[uniq_idx[ui]];
        double sc_sum = 0.0;
        for (int m = 0; m < 4; m++) {
            double vm = (double)cm->delta;
            if (cm->ns.empty_count > 0) {
                double raw = (double)eval_board_and_r_from_buf(MODELS[m], R_MODELS[m], cm->ns.grid, cm->ns.empty_count, 0, 0);
                vm += gamma * raw * (double)MODEL_SCALE[m];
            }
            if (vm > best_m[m]) { best_m[m] = vm; top1_m[m] = ui; }
            if (m < 3) sc_sum += vm;
            if (m == 3 && ui == best2_ui) surv_val_at_best2 = vm;
        }
        if (sc_sum > score_ens_best) { score_ens_best = sc_sum; score_ens_top1 = ui; }
    }
    int disagree = 0;
    for (int m = 1; m < 4; m++) if (top1_m[m] != top1_m[0]) disagree = 1;
    out->model_disagree = disagree;
    out->surv_disagree = (top1_m[3] != score_ens_top1) ? 1 : 0;
    out->surv_swing = best_m[3] - surv_val_at_best2;

    /* Alive moves in q2 order */
    int alive[20], n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        int ui = ord2[i];
        if (cands[uniq_idx[ui]].ns.empty_count > 0) alive[n_alive++] = ui;
    }
    if (n_alive < 2) return false;

    /* Stage 2: 3-ply (exact Mode 4 Stage 2) */
    int k3 = (root->empty_count <= 10) ? 8 : 6;
    if (k3 > n_alive) k3 = n_alive;
    int b_in3 = (root->empty_count <= 9) ? 4 : 3;

    double q3_vals[20];
    int ord3[20];
    int pos_best2_in_k3 = -1;
    for (int i = 0; i < k3; i++) {
        int ui = alive[i];
        if (ui == best2_ui) pos_best2_in_k3 = i;
        CandMove *cm = &cands[uniq_idx[ui]];
        q3_vals[i] = (double)cm->delta +
                     gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, 0, 0, 2, b_in3, gamma);
        ord3[i] = i;
    }
    for (int i = 0; i < k3; i++) {
        int best = i;
        for (int j = i + 1; j < k3; j++) {
            if (q3_vals[ord3[j]] > q3_vals[ord3[best]]) best = j;
        }
        if (best != i) { int t = ord3[i]; ord3[i] = ord3[best]; ord3[best] = t; }
    }
    int best3_ui = alive[ord3[0]];
    out->flip_3v2 = (best3_ui != best2_ui) ? 1 : 0;
    out->gap12_q3 = q3_vals[ord3[0]] - q3_vals[ord3[1]];
    out->gain_3v2 = (pos_best2_in_k3 >= 0) ? (q3_vals[ord3[0]] - q3_vals[pos_best2_in_k3]) : 0.0;

    /* Stage 3: 4-ply (for empty <= 13, always evaluate at least top 2 so we can test early-stop cutoffs) */
    if (root->empty_count <= 13) {
        out->did_4ply = 1;
        int k4_max = (k3 < 4) ? k3 : 4;
        int k4 = 2; /* always evaluate top 2 to measure flip rate even when gap > 45 */
        for (int i = 2; i < k4_max; i++) {
            if (q3_vals[ord3[0]] - q3_vals[ord3[i]] <= 45.0) k4++;
            else break;
        }
        double q4_vals[20];
        int ord4[20];
        int pos_best2_in_k4 = -1;
        for (int i = 0; i < k4; i++) {
            int ui = alive[ord3[i]];
            if (ui == best2_ui) pos_best2_in_k4 = i;
            CandMove *cm = &cands[uniq_idx[ui]];
            q4_vals[i] = (double)cm->delta +
                         gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm->ns, 0, 0, 3, 2, gamma);
            ord4[i] = i;
        }
        for (int i = 0; i < k4; i++) {
            int best = i;
            for (int j = i + 1; j < k4; j++) {
                if (q4_vals[ord4[j]] > q4_vals[ord4[best]]) best = j;
            }
            if (best != i) { int t = ord4[i]; ord4[i] = ord4[best]; ord4[best] = t; }
        }
        int best4_ui = alive[ord3[ord4[0]]];
        out->flip_4v3 = (best4_ui != best3_ui) ? 1 : 0;
        out->flip_4v2 = (best4_ui != best2_ui) ? 1 : 0;
        out->gain_4v3 = q4_vals[ord4[0]] - q4_vals[0]; /* index 0 in q4_vals is best3_ui */
        if (pos_best2_in_k4 >= 0) {
            out->gain_4v2 = q4_vals[ord4[0]] - q4_vals[pos_best2_in_k4];
        } else {
            /* compute q4 for best2_ui explicitly so gain_4v2 is exact */
            CandMove *cm2 = &cands[uniq_idx[best2_ui]];
            double q4_b2 = (double)cm2->delta +
                           gamma * td_chance_node_buf(AVG_W, AVG_DR, &cm2->ns, 0, 0, 3, 2, gamma);
            out->gain_4v2 = q4_vals[ord4[0]] - q4_b2;
            if (out->gain_4v2 < 0.0) out->gain_4v2 = 0.0;
        }
    }
    return true;
}

static void run_worker(int wid, int nw, int games, int seed0, int stride, const char *tmp_path) {
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) _exit(1);

    for (int gi = wid; gi < games; gi += nw) {
        int seed = seed0 + gi;
        RngState rng;
        rng_seed(&rng, (uint64_t)seed * 1000003ULL + 17ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 1;
        st.empty_count = 25;
        int rr = 3, turn = 0;

        while (st.empty_count > 0 && turn < 3500) {
            int is_d = 0, n1 = 0, n2 = 0;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);

            if (st.empty_count <= 16 && (turn % stride == 0)) {
                ProbeRow row;
                if (probe_position(&st, is_d, n1, n2, rr, seed, turn, 0.992, &row)) {
                    fwrite(&row, sizeof(row), 1, fp);
                }
            }

            int turn_rr = 0;
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr, 2, 0.992,
                    50.0, 80.0, 120.0, 9, &i1, &i2
                );
                if (act == 2 && rr > 0 && turn_rr < 3) {
                    rr--;
                    turn_rr++;
                    draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
                    continue;
                }
                if (i1 < 0) { st.empty_count = 0; break; }
                CState ns; int d = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, NULL);
                st = ns;
                turn++;
                break;
            }
        }
    }
    fclose(fp);
}

static void print_bucket(const char *label, const ProbeRow *rows, int n, bool (*pred)(const ProbeRow *), bool only_4ply) {
    int cnt = 0, f32 = 0, f43 = 0, f42 = 0;
    double s_g32 = 0.0, s_g43 = 0.0, s_g42 = 0.0, s_gap2 = 0.0;
    for (int i = 0; i < n; i++) {
        if (only_4ply && !rows[i].did_4ply) continue;
        if (pred && !pred(&rows[i])) continue;
        cnt++;
        f32 += rows[i].flip_3v2;
        f43 += rows[i].flip_4v3;
        f42 += rows[i].flip_4v2;
        s_g32 += rows[i].gain_3v2;
        s_g43 += rows[i].gain_4v3;
        s_g42 += rows[i].gain_4v2;
        s_gap2 += rows[i].gap12_q2;
    }
    if (cnt == 0) { printf("  %-34s n=    0\n", label); return; }
    printf("  %-34s n=%5d | flip3v2=%5.1f%% flip4v3=%5.1f%% flip4v2=%5.1f%% | mean_g4v3=%5.2f mean_g4v2=%5.2f | avg_gap2=%5.1f\n",
           label, cnt,
           100.0 * f32 / cnt, 100.0 * f43 / cnt, 100.0 * f42 / cnt,
           s_g43 / cnt, s_g42 / cnt, s_gap2 / cnt);
}

static bool p_all(const ProbeRow *r) { (void)r; return true; }
static bool p_quiet(const ProbeRow *r) { return r->is_quiet == 1; }
static bool p_merge(const ProbeRow *r) { return r->is_quiet == 0; }
static bool p_allquiet(const ProbeRow *r) { return r->all_quiet == 1; }
static bool p_emp_le7(const ProbeRow *r) { return r->empty <= 7; }
static bool p_emp_8_12(const ProbeRow *r) { return r->empty >= 8 && r->empty <= 12; }
static bool p_emp_13(const ProbeRow *r) { return r->empty == 13; }
static bool p_q_le7(const ProbeRow *r) { return r->is_quiet && r->empty <= 7; }
static bool p_m_le7(const ProbeRow *r) { return !r->is_quiet && r->empty <= 7; }
static bool p_q_8_12(const ProbeRow *r) { return r->is_quiet && r->empty >= 8 && r->empty <= 12; }
static bool p_m_8_12(const ProbeRow *r) { return !r->is_quiet && r->empty >= 8 && r->empty <= 12; }
static bool p_gap_le10(const ProbeRow *r) { return r->gap12_q2 <= 10.0; }
static bool p_gap_10_25(const ProbeRow *r) { return r->gap12_q2 > 10.0 && r->gap12_q2 <= 25.0; }
static bool p_gap_25_45(const ProbeRow *r) { return r->gap12_q2 > 25.0 && r->gap12_q2 <= 45.0; }
static bool p_gap_gt45(const ProbeRow *r) { return r->gap12_q2 > 45.0; }
static bool p_mdis(const ProbeRow *r) { return r->model_disagree == 1; }
static bool p_magree(const ProbeRow *r) { return r->model_disagree == 0; }
static bool p_sdis(const ProbeRow *r) { return r->surv_disagree == 1; }
static bool p_sagree(const ProbeRow *r) { return r->surv_disagree == 0; }
static bool p_f21(const ProbeRow *r) { return r->flip_2v1 == 1; }
static bool p_nf21(const ProbeRow *r) { return r->flip_2v1 == 0; }
static bool p_flat4(const ProbeRow *r) { return r->n_near15_q2 >= 4; }
static bool p_flat1(const ProbeRow *r) { return r->n_near15_q2 == 1; }
static bool p_earlystop(const ProbeRow *r) { return r->gap12_q2 > 25.0 && r->model_disagree == 0 && r->flip_2v1 == 0; }
static bool p_highvoi(const ProbeRow *r) { return r->gap12_q2 <= 15.0 && (r->model_disagree || r->flip_2v1 || r->n_near15_q2 >= 3); }
static bool p_highvoi_q(const ProbeRow *r) { return r->is_quiet && r->gap12_q2 <= 15.0 && (r->model_disagree || r->flip_2v1 || r->n_near15_q2 >= 3); }

typedef struct {
    double score;
    int idx;
} ScoreIdx;

static int cmp_score_desc(const void *a, const void *b) {
    double da = ((const ScoreIdx *)a)->score;
    double db = ((const ScoreIdx *)b)->score;
    return (db > da) - (db < da);
}

int main(int argc, char **argv) {
    int games = 40;
    int seed0 = 31001;
    int stride = 3;
    int workers = 8;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed0") == 0 && i + 1 < argc) seed0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--stride") == 0 && i + 1 < argc) stride = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) workers = atoi(argv[++i]);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    if (load_v41_champ() != 0) return 1;

    pid_t mypid = getpid();
    pid_t pids[16];
    char tmps[16][128];
    int nw = (workers < games) ? workers : games;
    for (int w = 0; w < nw; w++) {
        snprintf(tmps[w], sizeof(tmps[w]), "/tmp/e046_voi_%d_%d.bin", (int)mypid, w);
        pid_t p = fork();
        if (p == 0) {
            run_worker(w, nw, games, seed0, stride, tmps[w]);
            _exit(0);
        }
        pids[w] = p;
    }
    for (int w = 0; w < nw; w++) waitpid(pids[w], NULL, 0);

    int cap = 8192, n = 0;
    ProbeRow *rows = (ProbeRow *)malloc((size_t)cap * sizeof(ProbeRow));
    for (int w = 0; w < nw; w++) {
        FILE *fp = fopen(tmps[w], "rb");
        if (fp) {
            ProbeRow r;
            while (fread(&r, sizeof(r), 1, fp) == 1) {
                if (n >= cap) {
                    cap *= 2;
                    rows = (ProbeRow *)realloc(rows, (size_t)cap * sizeof(ProbeRow));
                }
                rows[n++] = r;
            }
            fclose(fp);
        }
        unlink(tmps[w]);
    }

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double wall = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;

    int n4 = 0;
    double tot_g43 = 0.0, tot_g42 = 0.0;
    int tot_f43 = 0, tot_f42 = 0;
    for (int i = 0; i < n; i++) {
        if (rows[i].did_4ply) {
            n4++;
            tot_g43 += rows[i].gain_4v3;
            tot_g42 += rows[i].gain_4v2;
            tot_f43 += rows[i].flip_4v3;
            tot_f42 += rows[i].flip_4v2;
        }
    }

    printf("=== E-046 VOI & Quiet-Move Probe (tune %d..%d, %d games, stride=%d, wall=%.1fs) ===\n",
           seed0, seed0 + games - 1, games, stride, wall);
    printf("Total probed turns (empty<=16): %d | 4-ply probed (empty<=13): %d\n\n", n, n4);

    printf("[1] Overall & Empty Buckets (empty <= 13):\n");
    print_bucket("ALL (empty<=13)", rows, n, p_all, true);
    print_bucket("empty <= 7 (pit)", rows, n, p_emp_le7, true);
    print_bucket("empty 8..12 (rot/mid)", rows, n, p_emp_8_12, true);
    print_bucket("empty == 13", rows, n, p_emp_13, true);

    printf("\n[2] Quiet (No-Merge) vs Merge Turns (empty <= 13):\n");
    print_bucket("QUIET (best2 delta==0)", rows, n, p_quiet, true);
    print_bucket("MERGE (best2 delta>0)", rows, n, p_merge, true);
    print_bucket("ALL-QUIET (no legal merge at all)", rows, n, p_allquiet, true);
    print_bucket("QUIET x empty 8..12", rows, n, p_q_8_12, true);
    print_bucket("MERGE x empty 8..12", rows, n, p_m_8_12, true);
    print_bucket("QUIET x empty <=7", rows, n, p_q_le7, true);
    print_bucket("MERGE x empty <=7", rows, n, p_m_le7, true);

    printf("\n[3] Single VOI Signals (all computed BEFORE 3-ply/4-ply, empty <= 13):\n");
    print_bucket("gap12_q2 <= 10 (tight fork)", rows, n, p_gap_le10, true);
    print_bucket("gap12_q2 (10, 25]", rows, n, p_gap_10_25, true);
    print_bucket("gap12_q2 (25, 45]", rows, n, p_gap_25_45, true);
    print_bucket("gap12_q2 > 45 (clear leader)", rows, n, p_gap_gt45, true);
    print_bucket("n_near15_q2 >= 4 (very flat)", rows, n, p_flat4, true);
    print_bucket("n_near15_q2 == 1 (sharp peak)", rows, n, p_flat1, true);
    print_bucket("4-Model DISAGREE (top-1 split)", rows, n, p_mdis, true);
    print_bucket("4-Model UNANIMOUS", rows, n, p_magree, true);
    print_bucket("Surv vs Score DISAGREE", rows, n, p_sdis, true);
    print_bucket("Surv vs Score AGREE", rows, n, p_sagree, true);
    print_bucket("1ply->2ply FLIPPED", rows, n, p_f21, true);
    print_bucket("1ply->2ply SAME", rows, n, p_nf21, true);

    printf("\n[4] Combined VOI Regimes (empty <= 13):\n");
    print_bucket("EARLY-STOP (gap>25 & unan & !f21)", rows, n, p_earlystop, true);
    print_bucket("HIGH-VOI (gap<=15 & any_sig)", rows, n, p_highvoi, true);
    print_bucket("HIGH-VOI x QUIET", rows, n, p_highvoi_q, true);

    /* [5] Concentration curve: rank empty<=13 turns by cheap VOI score vs empty_count */
    ScoreIdx *voi_arr = (ScoreIdx *)malloc((size_t)n4 * sizeof(ScoreIdx));
    ScoreIdx *emp_arr = (ScoreIdx *)malloc((size_t)n4 * sizeof(ScoreIdx));
    int k = 0;
    for (int i = 0; i < n; i++) {
        if (!rows[i].did_4ply) continue;
        /* Cheap VOI score: inverse gap + flatness + model disagreement + 2v1 flip + quiet bonus */
        double s = (1.0 / (1.0 + rows[i].gap12_q2 / 8.0))
                 + 0.15 * (rows[i].model_disagree ? 1.0 : 0.0)
                 + 0.15 * (rows[i].flip_2v1 ? 1.0 : 0.0)
                 + 0.10 * (rows[i].is_quiet ? 1.0 : 0.0)
                 + 0.05 * (double)(rows[i].n_near15_q2 > 6 ? 6 : rows[i].n_near15_q2);
        voi_arr[k].score = s;
        voi_arr[k].idx = i;
        emp_arr[k].score = -(double)rows[i].empty; /* smaller empty first (E-042 style) */
        emp_arr[k].idx = i;
        k++;
    }
    qsort(voi_arr, (size_t)n4, sizeof(ScoreIdx), cmp_score_desc);
    qsort(emp_arr, (size_t)n4, sizeof(ScoreIdx), cmp_score_desc);

    printf("\n[5] Compute Concentration Curve (empty<=13, total flips4v3=%d, total gain4v3=%.1f, total gain4v2=%.1f):\n",
           tot_f43, tot_g43, tot_g42);
    int pcts[5] = {10, 20, 30, 50, 70};
    for (int p = 0; p < 5; p++) {
        int lim = (int)((double)n4 * pcts[p] / 100.0);
        int vf43 = 0, ef43 = 0;
        double vg43 = 0.0, eg43 = 0.0, vg42 = 0.0, eg42 = 0.0;
        for (int j = 0; j < lim; j++) {
            const ProbeRow *vr = &rows[voi_arr[j].idx];
            const ProbeRow *er = &rows[emp_arr[j].idx];
            vf43 += vr->flip_4v3; vg43 += vr->gain_4v3; vg42 += vr->gain_4v2;
            ef43 += er->flip_4v3; eg43 += er->gain_4v3; eg42 += er->gain_4v2;
        }
        printf("  Top %2d%% budget (%4d turns): VOI captures %5.1f%% flips / %5.1f%% g4v3 / %5.1f%% g4v2  |  Low-Empty captures %5.1f%% flips / %5.1f%% g4v3 / %5.1f%% g4v2\n",
               pcts[p], lim,
               tot_f43 ? 100.0 * vf43 / tot_f43 : 0.0,
               tot_g43 > 1e-9 ? 100.0 * vg43 / tot_g43 : 0.0,
               tot_g42 > 1e-9 ? 100.0 * vg42 / tot_g42 : 0.0,
               tot_f43 ? 100.0 * ef43 / tot_f43 : 0.0,
               tot_g43 > 1e-9 ? 100.0 * eg43 / tot_g43 : 0.0,
               tot_g42 > 1e-9 ? 100.0 * eg42 / tot_g42 : 0.0);
    }

    free(voi_arr);
    free(emp_arr);
    free(rows);
    return 0;
}
