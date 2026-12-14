/*
 * E-034: Two-Stage Fast Mathematical Structure Screen
 *   Stage 1 (0.5s): Partial correlation of 5 structural operators with future
 *                   Δempty_5t and P(die<=25t), strictly controlling for (empty, V_leaf).
 *   Stage 2 (~20s): 500-start Paired CRN 15-step drift test on critical starts (empty 9..12):
 *                   - Entropic Risk Bellman B_beta (beta = 0.01, 0.02, 0.05)
 *                   - Leaf Dead-Potential Penalty (-lambda * Phi_dead / 1000)
 *                   - Critical-Zone 3-ply Search (M9)
 *
 * Strictly uses tune train-half seeds (31001..31120). Zero val/report_sealed leakage.
 *
 * Compile:
 *   clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/e034_fast_screen \
 *     learned_leaf_exp/v4_train/e034_fast_screen.c -lm
 */

#include "td_v4_2.c"

static const double POW3[8] = {0.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0};

static inline bool is_inner3x3(int idx) {
    int x = idx % 5, y = idx / 5;
    return (x >= 1 && x <= 3 && y >= 1 && y <= 3);
}

static inline void draw_stream_piece(uint64_t game_seed, int turn, int attempt, bool open_b, int *is_d, int *n1, int *n2) {
    uint64_t s = game_seed ^ ((uint64_t)(turn + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(attempt + 1) * 0xbf58476d1ce4e5b9ULL);
    RngState rng;
    rng_seed(&rng, s);
    int r = rng_int(&rng, 3);
    int a = rng_int(&rng, 6) + 1;
    int b = rng_int(&rng, 5) + 1;
    if (b >= a) b++;
    if (!open_b || r == 0) {
        *is_d = 0; *n1 = a; *n2 = 0;
    } else {
        *is_d = 1; *n1 = a; *n2 = b;
    }
}

/* =========================================================================
 * Mathematical Structural Operators
 * ========================================================================= */
typedef struct {
    double outer_hi_phi;
    double phi_dead;
    double mu1_net;
    double p_stall;
    double six_socket_dist;
} StructOps;

static inline double compute_phi_dead_fast(const int8_t *g) {
    /* Blast coverage mask B(s): union of 3x3 around existing inner stars, or inner 3x3 if no stars */
    uint32_t blast_mask = 0;
    int n_stars = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == STAR_NUM) {
            n_stars++;
            int alen = AREA3_LEN[i];
            for (int a = 0; a < alen; a++) blast_mask |= (1U << AREA3[i][a]);
        }
    }
    if (n_stars == 0) {
        for (int i = 0; i < 25; i++) if (is_inner3x3(i)) blast_mask |= (1U << i);
    }

    uint32_t visited = 0;
    double phi_dead = 0.0;
    for (int i = 0; i < 25; i++) {
        if ((visited & (1U << i)) || g[i] < 4) continue;
        int val = g[i];
        int q[25], qh = 0, qt = 0;
        q[qt++] = i;
        visited |= (1U << i);
        int sz = 0, exposed = 0, adj_emp = 0, inward_emp = 0;
        uint32_t seen_emp = 0;
        while (qh < qt) {
            int cur = q[qh++];
            sz++;
            if (blast_mask & (1U << cur)) exposed++;
            int nlen = NB4_LEN[cur];
            for (int k = 0; k < nlen; k++) {
                int nb = NB4[cur][k];
                if (g[nb] == val && !(visited & (1U << nb))) {
                    visited |= (1U << nb);
                    q[qt++] = nb;
                } else if (g[nb] == 0 && !(seen_emp & (1U << nb))) {
                    seen_emp |= (1U << nb);
                    adj_emp++;
                    if (is_inner3x3(nb)) inward_emp++;
                }
            }
        }
        double unexposed_frac = 1.0 - (double)exposed / (double)sz;
        if (unexposed_frac > 0.0) {
            double omega = (adj_emp == 0) ? 1.0 : ((inward_emp == 0) ? 0.70 : 0.30);
            phi_dead += POW3[val] * (double)sz * unexposed_frac * omega;
        }
    }
    return phi_dead;
}

static void compute_all_ops(const CState *st, StructOps *out) {
    const int8_t *g = st->grid;
    double ohi = 0.0;
    for (int i = 0; i < 25; i++) {
        if (g[i] >= 5 && !is_inner3x3(i)) ohi += POW3[g[i]];
    }
    out->outer_hi_phi = ohi;
    out->phi_dead = compute_phi_dead_fast(g);

    /* Exact 1-step Markov throughput mu1(s) & stall rate p_stall(s) */
    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (g[i] == 0) empties[n_emp++] = i;
    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (g[a] == 0 && g[b] == 0) { adj_a[n_adj] = a; adj_b[n_adj] = b; n_adj++; }
    }
    const ChanceOutcome *outcomes = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;
    double inflow = (n_adj > 0) ? (5.0 / 3.0) : 1.0;

    double mu1 = 0.0, p_stall = 0.0;
    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double, n1 = outcomes[o].n1, n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;
        int best_rec = 0;
        if (!is_d) {
            for (int k = 0; k < n_emp; k++) {
                int idx = empties[k];
                if (!has_same_neighbor(g, idx, n1)) continue;
                CState ns; int d = 0;
                c_apply_placement(st, idx, n1, -1, 0, &ns, &d, NULL);
                int rec = ns.empty_count - (st->empty_count - 1);
                if (rec > best_rec) best_rec = rec;
            }
        } else {
            for (int k = 0; k < n_adj; k++) {
                int a = adj_a[k], b = adj_b[k];
                if (has_same_neighbor(g, a, n1) || has_same_neighbor(g, b, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, a, n1, b, n2, &ns, &d, NULL);
                    int rec = ns.empty_count - (st->empty_count - 2);
                    if (rec > best_rec) best_rec = rec;
                }
                if (has_same_neighbor(g, b, n1) || has_same_neighbor(g, a, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, b, n1, a, n2, &ns, &d, NULL);
                    int rec = ns.empty_count - (st->empty_count - 2);
                    if (rec > best_rec) best_rec = rec;
                }
            }
        }
        mu1 += prob * (double)best_rec;
        if (best_rec == 0) p_stall += prob;
    }
    out->mu1_net = mu1 - inflow;
    out->p_stall = p_stall;

    /* 6 -> nearest star-adjacent empty socket Manhattan distance */
    int sockets[25], n_sock = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == 0) {
            for (int k = 0; k < NB4_LEN[i]; k++) {
                if (g[NB4[i][k]] == STAR_NUM) { sockets[n_sock++] = i; break; }
            }
        }
    }
    double sum_d = 0.0;
    int n6 = 0;
    if (n_sock > 0) {
        for (int i = 0; i < 25; i++) {
            if (g[i] == 6) {
                int md = 99;
                for (int s = 0; s < n_sock; s++) {
                    int d = MANHATTAN[i][sockets[s]];
                    if (d < md) md = d;
                }
                sum_d += (double)md;
                n6++;
            }
        }
    }
    out->six_socket_dist = (n6 > 0) ? (sum_d / (double)n6) : 0.0;
}

/* =========================================================================
 * Stage 1: Harvest ~20k snapshots & Partial Correlation Controlling (empty, V_leaf)
 * ========================================================================= */
typedef struct {
    CState st;
    double v_leaf;
    double d_emp_5;
    double d_emp_10;
    double die_25;
    StructOps ops;
} SnapRec;

#define MAX_SNAPS 30000
static SnapRec SNAPS[MAX_SNAPS];
static int N_SNAPS = 0;

static CState GAME_HIST[4000];

static void harvest_snapshots(int n_games) {
    N_SNAPS = 0;
    for (int g = 0; g < n_games; g++) {
        uint64_t gseed = 31001ULL + (uint64_t)g;
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;
        int rr = 3, turns = 0;
        while (st.empty_count > 0 && turns < 3500) {
            GAME_HIST[turns] = st;
            int attempt = 0;
            while (true) {
                int is_d, n1, n2;
                draw_stream_piece(gseed, turns, attempt, has_adj_empty(st.grid), &is_d, &n1, &n2);
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(st.grid, st.tags, st.next_tag, st.empty_count,
                                               is_d, n1, n2, rr, 1, 0.992, 50.0, 80.0, 120.0, 9, &i1, &i2);
                if (act == 2 && rr > 0) { rr--; attempt++; continue; }
                CState ns; int d = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, NULL);
                st = ns;
                turns++;
                break;
            }
        }
        if (st.empty_count != 0) continue;
        for (int t = 20; t < turns - 10 && N_SNAPS < MAX_SNAPS; t++) {
            int ec = GAME_HIST[t].empty_count;
            if (ec >= 8 && ec <= 13) {
                SnapRec *sr = &SNAPS[N_SNAPS++];
                sr->st = GAME_HIST[t];
                sr->v_leaf = (double)td_eval_grid(sr->st.grid, ec);
                sr->d_emp_5 = (double)(GAME_HIST[t + 5].empty_count - ec);
                sr->d_emp_10 = (double)(GAME_HIST[t + 10].empty_count - ec);
                sr->die_25 = ((turns - t) <= 25) ? 1.0 : 0.0;
                compute_all_ops(&sr->st, &sr->ops);
            }
        }
    }
}

/* Partial correlation of X with Y controlling for (empty bucket + linear V_leaf within each empty bucket) */
static void print_partial_corr(const char *name, int op_idx) {
    /* First compute within-empty-bucket linear regression of X on V_leaf and Y on V_leaf */
    double sx[14] = {0}, sy1[14] = {0}, sy2[14] = {0}, sv[14] = {0};
    int cnt[14] = {0};
    for (int i = 0; i < N_SNAPS; i++) {
        int e = SNAPS[i].st.empty_count;
        double x = (op_idx == 0) ? SNAPS[i].ops.outer_hi_phi :
                   (op_idx == 1) ? SNAPS[i].ops.phi_dead :
                   (op_idx == 2) ? SNAPS[i].ops.mu1_net :
                   (op_idx == 3) ? SNAPS[i].ops.p_stall : SNAPS[i].ops.six_socket_dist;
        sx[e] += x; sy1[e] += SNAPS[i].d_emp_5; sy2[e] += SNAPS[i].die_25; sv[e] += SNAPS[i].v_leaf;
        cnt[e]++;
    }
    double mx[14], my1[14], my2[14], mv[14];
    for (int e = 8; e <= 13; e++) {
        if (cnt[e] > 0) {
            mx[e] = sx[e] / cnt[e]; my1[e] = sy1[e] / cnt[e]; my2[e] = sy2[e] / cnt[e]; mv[e] = sv[e] / cnt[e];
        }
    }
    double cov_xv[14] = {0}, cov_y1v[14] = {0}, cov_y2v[14] = {0}, var_v[14] = {0};
    for (int i = 0; i < N_SNAPS; i++) {
        int e = SNAPS[i].st.empty_count;
        double x = (op_idx == 0) ? SNAPS[i].ops.outer_hi_phi :
                   (op_idx == 1) ? SNAPS[i].ops.phi_dead :
                   (op_idx == 2) ? SNAPS[i].ops.mu1_net :
                   (op_idx == 3) ? SNAPS[i].ops.p_stall : SNAPS[i].ops.six_socket_dist;
        double dv = SNAPS[i].v_leaf - mv[e];
        var_v[e] += dv * dv;
        cov_xv[e] += (x - mx[e]) * dv;
        cov_y1v[e] += (SNAPS[i].d_emp_5 - my1[e]) * dv;
        cov_y2v[e] += (SNAPS[i].die_25 - my2[e]) * dv;
    }
    double bx[14] = {0}, by1[14] = {0}, by2[14] = {0};
    for (int e = 8; e <= 13; e++) {
        if (var_v[e] > 1e-9) {
            bx[e] = cov_xv[e] / var_v[e];
            by1[e] = cov_y1v[e] / var_v[e];
            by2[e] = cov_y2v[e] / var_v[e];
        }
    }
    double sxx = 0, syy1 = 0, syy2 = 0, sxy1 = 0, sxy2 = 0;
    for (int i = 0; i < N_SNAPS; i++) {
        int e = SNAPS[i].st.empty_count;
        double x = (op_idx == 0) ? SNAPS[i].ops.outer_hi_phi :
                   (op_idx == 1) ? SNAPS[i].ops.phi_dead :
                   (op_idx == 2) ? SNAPS[i].ops.mu1_net :
                   (op_idx == 3) ? SNAPS[i].ops.p_stall : SNAPS[i].ops.six_socket_dist;
        double dv = SNAPS[i].v_leaf - mv[e];
        double rx = (x - mx[e]) - bx[e] * dv;
        double ry1 = (SNAPS[i].d_emp_5 - my1[e]) - by1[e] * dv;
        double ry2 = (SNAPS[i].die_25 - my2[e]) - by2[e] * dv;
        sxx += rx * rx;
        syy1 += ry1 * ry1;
        syy2 += ry2 * ry2;
        sxy1 += rx * ry1;
        sxy2 += rx * ry2;
    }
    double r1 = (sxx > 0 && syy1 > 0) ? sxy1 / sqrt(sxx * syy1) : 0.0;
    double r2 = (sxx > 0 && syy2 > 0) ? sxy2 / sqrt(sxx * syy2) : 0.0;
    double t1 = r1 * sqrt((double)(N_SNAPS - 14) / (1.0 - r1 * r1 + 1e-12));
    double t2 = r2 * sqrt((double)(N_SNAPS - 14) / (1.0 - r2 * r2 + 1e-12));
    printf("  %-18s | partial_r(Δemp_5t | emp,V) = %+7.4f (t=%+6.2f) | partial_r(die_25 | emp,V) = %+7.4f (t=%+6.2f)\n",
           name, r1, t1, r2, t2);
}

/* =========================================================================
 * Stage 2: 500-Start Paired CRN 15-Step Drift Test
 * ========================================================================= */
static inline double eval_mod_leaf(const CState *st, double lam_dead) {
    if (st->empty_count <= 0) return 0.0;
    double v = (double)td_eval_grid(st->grid, st->empty_count);
    if (lam_dead > 0.0) {
        v -= lam_dead * (compute_phi_dead_fast(st->grid) / 1000.0);
    }
    return v;
}

static double mod_chance_node(const CState *st, int depth, int beam_inner, double gamma, double beta_risk, double lam_dead) {
    if (st->empty_count <= 0) return 0.0;
    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (st->grid[i] == 0) empties[n_emp++] = i;
    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (st->grid[a] == 0 && st->grid[b] == 0) { adj_a[n_adj] = a; adj_b[n_adj] = b; n_adj++; }
    }
    const ChanceOutcome *outcomes = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;

    double q_out[21];
    double min_q = 1e18;
    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double, n1 = outcomes[o].n1, n2 = outcomes[o].n2;
        if (depth <= 1) {
            double best_v = -1e18;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CState ns; int d = 0;
                    c_apply_placement(st, empties[k], n1, -1, 0, &ns, &d, NULL);
                    double v = (double)d + gamma * eval_mod_leaf(&ns, lam_dead);
                    if (v > best_v) best_v = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CState ns; int d = 0;
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &ns, &d, NULL);
                    double v1 = (double)d + gamma * eval_mod_leaf(&ns, lam_dead);
                    if (v1 > best_v) best_v = v1;
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &ns, &d, NULL);
                    double v2 = (double)d + gamma * eval_mod_leaf(&ns, lam_dead);
                    if (v2 > best_v) best_v = v2;
                }
            }
            q_out[o] = best_v;
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = (double)cm->delta + gamma * eval_mod_leaf(&cm->ns, lam_dead);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = (double)cm1->delta + gamma * eval_mod_leaf(&cm1->ns, lam_dead);
                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = (double)cm2->delta + gamma * eval_mod_leaf(&cm2->ns, lam_dead);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                double q = (double)cands[k].delta +
                           (cands[k].ns.empty_count > 0 ? gamma * mod_chance_node(&cands[k].ns, depth - 1, 2, gamma, beta_risk, lam_dead) : 0.0);
                if (q > best_q) best_q = q;
            }
            q_out[o] = best_q;
        }
        if (q_out[o] < min_q) min_q = q_out[o];
    }

    if (beta_risk <= 1e-9) {
        double ev = 0.0;
        for (int o = 0; o < n_out; o++) ev += outcomes[o].prob * q_out[o];
        return ev;
    } else {
        /* Numerically stable Entropic Risk Bellman: min_q - (1/beta) * ln( sum P(p) * exp(-beta*(q - min_q)) ) */
        double s = 0.0;
        for (int o = 0; o < n_out; o++) {
            s += outcomes[o].prob * exp(-beta_risk * (q_out[o] - min_q));
        }
        return min_q - log(s) / beta_risk;
    }
}

static void select_mod_action(
    const CState *root, int is_d, int n1, int n2,
    int depth, /* 1 = 2-ply, 2 = 3-ply */
    int beam_root, int beam_inner,
    double gamma, double beta_risk, double lam_dead,
    int *out_i1, int *out_i2
) {
    CandMove cands[80];
    int nc = 0;
    if (!is_d) {
        for (int i = 0; i < 25; i++) {
            if (root->grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->i2 = -1;
            c_apply_placement(root, i, n1, -1, 0, &cm->ns, &cm->delta, NULL);
            cm->v = (double)cm->delta + gamma * eval_mod_leaf(&cm->ns, lam_dead);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root->grid[a] == 0 && root->grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->i2 = b;
                c_apply_placement(root, a, n1, b, n2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = (double)cm1->delta + gamma * eval_mod_leaf(&cm1->ns, lam_dead);
                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->i2 = a;
                c_apply_placement(root, b, n1, a, n2, &cm2->ns, &cm2->delta, NULL);
                cm2->v = (double)cm2->delta + gamma * eval_mod_leaf(&cm2->ns, lam_dead);
            }
        }
    }
    int br = beam_root < nc ? beam_root : nc;
    sort_top_k(cands, nc, br);
    int best_k = 0;
    double best_q = -1e18;
    for (int k = 0; k < br; k++) {
        double q = (double)cands[k].delta +
                   (cands[k].ns.empty_count > 0 ? gamma * mod_chance_node(&cands[k].ns, depth, beam_inner, gamma, beta_risk, lam_dead) : 0.0);
        if (q > best_q) { best_q = q; best_k = k; }
    }
    *out_i1 = cands[best_k].i1;
    *out_i2 = cands[best_k].i2;
}

typedef struct {
    double end_emp;
    double end_phi_dead;
    int collapsed; /* min_emp <= 3 or died */
    int blasts;
} RollRes;

static void run_15step_arm(
    const char *label, const int *start_idx, int n_starts,
    int depth, int beam_root, int beam_inner, double beta_risk, double lam_dead,
    RollRes *out_res, const RollRes *base_res
) {
    clock_t t0 = clock();
    double sum_emp = 0, sum_pd = 0, sum_bl = 0;
    int col = 0;
    for (int i = 0; i < n_starts; i++) {
        CState st = SNAPS[start_idx[i]].st;
        uint64_t rseed = 900001ULL + (uint64_t)i * 7919ULL;
        int min_e = st.empty_count;
        int bl_tot = 0;
        for (int step = 0; step < 15 && st.empty_count > 0; step++) {
            int is_d, n1, n2;
            draw_stream_piece(rseed, step, 0, has_adj_empty(st.grid), &is_d, &n1, &n2);
            int i1 = -1, i2 = -1;
            select_mod_action(&st, is_d, n1, n2, depth, beam_root, beam_inner, 0.992, beta_risk, lam_dead, &i1, &i2);
            CState ns; int d = 0, bl = 0;
            c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, &bl);
            st = ns;
            bl_tot += bl;
            if (st.empty_count < min_e) min_e = st.empty_count;
        }
        out_res[i].end_emp = (double)st.empty_count;
        out_res[i].end_phi_dead = (st.empty_count > 0) ? compute_phi_dead_fast(st.grid) : 4000.0;
        out_res[i].collapsed = (min_e <= 3 || st.empty_count == 0) ? 1 : 0;
        out_res[i].blasts = bl_tot;
        sum_emp += out_res[i].end_emp;
        sum_pd += out_res[i].end_phi_dead;
        sum_bl += (double)bl_tot;
        col += out_res[i].collapsed;
    }
    double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
    if (!base_res) {
        printf("  %-26s | end_emp=%5.2f | collapse=%5.1f%% | phi_dead=%6.1f | blasts/15t=%.2f | %.1fs\n",
               label, sum_emp / n_starts, 100.0 * col / n_starts, sum_pd / n_starts, sum_bl / n_starts, sec);
    } else {
        double sum_de = 0, sum_de2 = 0, sum_dpd = 0;
        int base_col = 0;
        for (int i = 0; i < n_starts; i++) {
            double de = out_res[i].end_emp - base_res[i].end_emp;
            sum_de += de;
            sum_de2 += de * de;
            sum_dpd += (out_res[i].end_phi_dead - base_res[i].end_phi_dead);
            base_col += base_res[i].collapsed;
        }
        double mean_de = sum_de / n_starts;
        double var_de = (sum_de2 / n_starts) - mean_de * mean_de;
        double se_de = sqrt((var_de > 1e-12 ? var_de : 1e-12) / n_starts);
        double z = mean_de / se_de;
        printf("  %-26s | ΔDrift15=%+6.3f (±%.3f, z=%+5.2f) | Δcol=%+5.1f%% | ΔPhiD=%+6.1f | bl=%.2f | %.1fs\n",
               label, mean_de, 1.96 * se_de, z, 100.0 * (col - base_col) / n_starts, sum_dpd / n_starts, sum_bl / n_starts, sec);
    }
    fflush(stdout);
}

int main(void) {
    td_init_tables();
    const char *mpath = "learned_leaf_exp/v4_train/models/e024_distill/V41_Champ_merged_init.bin";
    if (td_load_weights(mpath) != 0) { fprintf(stderr, "Failed to load %s\n", mpath); return 1; }
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);

    clock_t t0 = clock();
    printf("Harvesting mid-game snapshots (empty 8..13) from 120 tune-train games (31001..31120)...\n");
    harvest_snapshots(120);
    printf("Harvested %d snapshots in %.1fs.\n\n", N_SNAPS, (double)(clock() - t0) / CLOCKS_PER_SEC);

    printf("=== STAGE 1: RESIDUAL DRIFT & DEATH PARTIAL CORRELATION (controlling empty & V_leaf) ===\n");
    print_partial_corr("OuterHiPhi",      0);
    print_partial_corr("Phi_dead",        1);
    print_partial_corr("mu1_net (thrpt)", 2);
    print_partial_corr("p_stall",         3);
    print_partial_corr("six_socket_dist", 4);

    /* Select 500 evenly spaced starts with empty in {9, 10, 11, 12} */
    int cand_idx[MAX_SNAPS], n_cand = 0;
    for (int i = 0; i < N_SNAPS; i++) {
        int e = SNAPS[i].st.empty_count;
        if (e >= 9 && e <= 12) cand_idx[n_cand++] = i;
    }
    int n_starts = (n_cand < 500) ? n_cand : 500;
    int start_idx[500];
    for (int i = 0; i < n_starts; i++) start_idx[i] = cand_idx[(long long)i * n_cand / n_starts];

    printf("\n=== STAGE 2: %d-START PAIRED CRN 15-STEP DRIFT SCREEN (empty 9..12, 0 rerolls) ===\n", n_starts);
    RollRes base_res[500], tmp_res[500];
    run_15step_arm("Base_2ply (beta=0,lam=0)", start_idx, n_starts, 1, 12, 2, 0.0,  0.0, base_res, NULL);
    run_15step_arm("Risk_B_beta=0.005",        start_idx, n_starts, 1, 12, 2, 0.005,0.0, tmp_res, base_res);
    run_15step_arm("Risk_B_beta=0.015",        start_idx, n_starts, 1, 12, 2, 0.015,0.0, tmp_res, base_res);
    run_15step_arm("Risk_B_beta=0.040",        start_idx, n_starts, 1, 12, 2, 0.040,0.0, tmp_res, base_res);
    run_15step_arm("Leaf_PhiDead_lam=5",       start_idx, n_starts, 1, 12, 2, 0.0,  5.0, tmp_res, base_res);
    run_15step_arm("Leaf_PhiDead_lam=15",      start_idx, n_starts, 1, 12, 2, 0.0, 15.0, tmp_res, base_res);
    run_15step_arm("Leaf_PhiDead_lam=30",      start_idx, n_starts, 1, 12, 2, 0.0, 30.0, tmp_res, base_res);
    run_15step_arm("Search_3ply_b3 (M9)",      start_idx, n_starts, 2,  6, 3, 0.0,  0.0, tmp_res, base_res);
    return 0;
}
