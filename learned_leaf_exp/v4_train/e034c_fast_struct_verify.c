/*
 * E-034C: Fast Zero-Overhead Structural Drift Correction (Mu1 + Phi_dead + Fast Early 4-Ply)
 * Follow-up on E-034A/B findings:
 *   - Falsified in E-034B: Entropic risk-aversion (-0.586 cells, -6.5 sigma: suppresses blasts).
 *   - Confirmed in E-034A: +Mu1 (res AUC 0.564-0.574) + -Phi_dead (res AUC 0.536-0.560) -> 0.584-0.609.
 *   - Confirmed in E-034B: Early 4-ply on empty 8..13 (+0.160 cells, +3.1 sigma) & gentle Phi_dead (-0.5% crisis, +0.8% blast).
 *
 * Tests 3 fast arms (< 2.5 min each on 480 starts x 4 CRN 15-turn streams):
 *   - Arm 0: Baseline V4.1 Champ Mode 2 (cached reference formula check)
 *   - Arm 5: Zero-overhead Chance-Node Structural Drift Bonus (+12.0 * Mu1 - 0.010 * Phi_dead)
 *   - Arm 6: Fast Early 4-Ply (b_in4=2, empty 8..13 forks <=20pt) + (+12.0 * Mu1 - 0.010 * Phi_dead)
 *   - Arm 7: Fast Early 4-Ply ONLY (b_in4=2, empty 8..13 forks <=20pt) to isolate fast 4-ply vs struct bonus
 */

#include <sys/wait.h>
#include <unistd.h>
#include "td_v4_2.c"

typedef struct {
    int32_t seed, turn, empty, adj_empty, n_stars, rerolls_left;
    int32_t blast_before_death, turns_to_event, post_blast_empty;
    int32_t socket_n, socket_feed, open_same_pairs, cov_chain_num, star_blast_ready;
    float v_leaf, f_q2;
    int8_t grid[25];
    int8_t pad[3];
} CycleRec;

static const double POW3_TBL[8] = {0.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0};
#define INNER9_MASK ((1U<<6)|(1U<<7)|(1U<<8)|(1U<<11)|(1U<<12)|(1U<<13)|(1U<<16)|(1U<<17)|(1U<<18))
static uint32_t AREA3_MASK[25];

static void init_masks(void) {
    td_init_tables();
    for (int i = 0; i < 25; i++) {
        uint32_t m = 0;
        for (int k = 0; k < AREA3_LEN[i]; k++) m |= (1U << AREA3[i][k]);
        AREA3_MASK[i] = m;
    }
}

static inline double compute_phi_dead_only(const int8_t *g) {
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
                    while (tmp) { int e = __builtin_ctz(tmp); tmp &= (tmp - 1); blast_mask |= AREA3_MASK[e]; }
                    if (!socks) blast_mask |= AREA3_MASK[a] | AREA3_MASK[b];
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
                            while (tmp) { int e = __builtin_ctz(tmp); tmp &= (tmp - 1); blast_mask |= AREA3_MASK[e]; }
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
            blast_mask = AREA3_MASK[best_s];
        }
    } else if (n_stars == 1) {
        reactor_star_mask = (1U << star_pos[0]);
        blast_mask = AREA3_MASK[star_pos[0]] | INNER9_MASK;
    } else {
        blast_mask = INNER9_MASK;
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
                phi_dead += POW3_TBL[STAR_NUM] * (1.25 * __builtin_popcount(stray & ~blast_mask)
                                                + 0.35 * __builtin_popcount(stray & blast_mask));
            }
            continue;
        }
        int c_out = __builtin_popcount(comp_mask & ~blast_mask);
        int c_in  = sz - c_out;
        double omega_out = (emp_nb == 0) ? 1.50 : (((emp_nb & INNER9_MASK) == 0) ? ((sz == 1) ? 1.00 : 0.55) : ((sz == 1) ? 0.30 : 0.05));
        double omega_in  = (emp_nb == 0) ? 0.25 : 0.0;
        phi_dead += POW3_TBL[val] * (omega_out * c_out + omega_in * c_in);
    }
    return phi_dead;
}

typedef struct {
    const char *name;
    double alpha_mu;     /* bonus on free Mu1 computed inside depth=1 chance node */
    double alpha_dead;   /* penalty on Phi_dead(st) at depth=1 chance node */
    int fast_early_4ply; /* 1 enables b_in4=2 4-ply on empty 8..13 close forks <=20pt */
} FastArm;

static TTEntry FTT[TT_SIZE];
static uint16_t FTT_GEN = 1;

static void invalidate_ftt(void) {
    FTT_GEN++;
    if (FTT_GEN == 0) { memset(FTT, 0, sizeof(FTT)); FTT_GEN = 1; }
}

/* Zero-extra-simulation Mu1 + Phi_dead inside depth=1 chance node! */
static inline double eval_leaf_single_with_rec(const CState *st, int idx1, int n1, double gamma, int *out_rec) {
    if (!has_same_neighbor(st->grid, idx1, n1)) {
        *out_rec = 0;
        int ec = st->empty_count - 1;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        return gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, tmp, ec, 0, 0);
    }
    CState ns;
    int d = 0;
    c_apply_placement(st, idx1, n1, -1, 0, &ns, &d, NULL);
    *out_rec = ns.empty_count - st->empty_count + 1;
    return (double)d + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, 0, 0) : 0.0);
}

static inline double eval_leaf_double_with_rec(const CState *st, int idx1, int n1, int idx2, int n2, double gamma, int *out_rec) {
    if (!has_same_neighbor(st->grid, idx1, n1) && !has_same_neighbor(st->grid, idx2, n2)) {
        *out_rec = 0;
        int ec = st->empty_count - 2;
        if (ec <= 0) return 0.0;
        int8_t tmp[25];
        memcpy(tmp, st->grid, 25);
        tmp[idx1] = (int8_t)n1;
        tmp[idx2] = (int8_t)n2;
        return gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, tmp, ec, 0, 0);
    }
    CState ns;
    int d = 0;
    c_apply_placement(st, idx1, n1, idx2, n2, &ns, &d, NULL);
    *out_rec = ns.empty_count - st->empty_count + 2;
    return (double)d + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, 0, 0) : 0.0);
}

static double chance_fast(const CState *st, int depth, int beam_inner, double gamma, const FastArm *cfg) {
    if (st->empty_count == 0) return 0.0;

    uint64_t ha, hb;
    compute_hash_r(st->grid, 0, &ha, &hb);
    TTEntry *slot = &FTT[ha & TT_MASK];
    int8_t bkey = (depth <= 1) ? 0 : (int8_t)beam_inner;
    if (slot->gen == FTT_GEN && slot->key_a == ha && slot->key_b == hb &&
        slot->depth == depth && slot->beam == bkey) {
        return slot->value;
    }

    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (st->grid[i] == 0) empties[n_emp++] = i;

    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (st->grid[a] == 0 && st->grid[b] == 0) { adj_a[n_adj] = a; adj_b[n_adj] = b; n_adj++; }
    }

    const ChanceOutcome *outcomes = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;
    double ev = 0.0;
    double mu1 = 0.0;

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1, n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;

        if (depth <= 1) {
            double best_v = -1e18;
            int max_rec = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    int rec = 0;
                    double v = eval_leaf_single_with_rec(st, empties[k], n1, gamma, &rec);
                    if (v > best_v) best_v = v;
                    if (rec > max_rec) max_rec = rec;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    int r1 = 0, r2 = 0;
                    double v1 = eval_leaf_double_with_rec(st, adj_a[k], n1, adj_b[k], n2, gamma, &r1);
                    if (v1 > best_v) best_v = v1;
                    if (r1 > max_rec) max_rec = r1;
                    double v2 = eval_leaf_double_with_rec(st, adj_b[k], n1, adj_a[k], n2, gamma, &r2);
                    if (v2 > best_v) best_v = v2;
                    if (r2 > max_rec) max_rec = r2;
                }
            }
            ev += prob * best_v;
            mu1 += prob * (double)max_rec;
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm->ns.grid, cm->ns.empty_count, 0, 0) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm1->ns.grid, cm1->ns.empty_count, 0, 0) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm2->ns.grid, cm2->ns.empty_count, 0, 0) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * chance_fast(&cm->ns, depth - 1, 2, gamma, cfg) : 0.0);
                if (q > best_q) best_q = q;
            }
            ev += prob * best_q;
        }
    }

    if (depth <= 1 && (cfg->alpha_mu != 0.0 || cfg->alpha_dead != 0.0)) {
        ev += cfg->alpha_mu * mu1;
        if (cfg->alpha_dead != 0.0) {
            ev -= cfg->alpha_dead * compute_phi_dead_only(st->grid);
        }
    }

    slot->key_a = ha; slot->key_b = hb; slot->value = ev;
    slot->depth = (int8_t)depth; slot->beam = bkey; slot->r_key = 0; slot->gen = FTT_GEN;
    return ev;
}

static int select_fast(
    const CState *root, int is_double, int num1, int num2, int rerolls_left,
    double gamma, const FastArm *cfg, int *out_i1, int *out_i2
) {
    int empty_count = root->empty_count;
    CandMove cands[80];
    int nc = 0;
    if (!is_double) {
        for (int i = 0; i < 25; i++) {
            if (root->grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(root, i, num1, -1, 0, &cm->ns, &cm->delta, NULL);
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm->ns.grid, cm->ns.empty_count, 0, 0) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root->grid[a] == 0 && root->grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(root, a, num1, b, num2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm1->ns.grid, cm1->ns.empty_count, 0, 0) : 0.0);
                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(root, b, num1, a, num2, &cm2->ns, &cm2->delta, NULL);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm2->ns.grid, cm2->ns.empty_count, 0, 0) : 0.0);
            }
        }
    }

    int beam_root = (empty_count <= 9) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    int uniq_idx[20], n_uniq = 0;
    for (int i = 0; i < beam_root; i++) {
        bool dup = false;
        for (int j = 0; j < n_uniq; j++) {
            int u = uniq_idx[j];
            if (cands[i].delta == cands[u].delta && memcmp(cands[i].ns.grid, cands[u].ns.grid, 25) == 0) { dup = true; break; }
        }
        if (!dup) uniq_idx[n_uniq++] = i;
    }

    double q2_vals[20];
    int s1_ord[20];
    for (int ui = 0; ui < n_uniq; ui++) {
        CandMove *cm = &cands[uniq_idx[ui]];
        q2_vals[ui] = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * chance_fast(&cm->ns, 1, 2, gamma, cfg) : 0.0);
        s1_ord[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) if (q2_vals[s1_ord[j]] > q2_vals[s1_ord[best]]) best = j;
        if (best != i) { int t = s1_ord[i]; s1_ord[i] = s1_ord[best]; s1_ord[best] = t; }
    }

    int best_ui = s1_ord[0];
    double best_q2 = q2_vals[best_ui], best_q3 = best_q2;
    bool did_3ply = false;

    int alive[20], n_alive = 0;
    for (int i = 0; i < n_uniq; i++) if (cands[uniq_idx[s1_ord[i]]].ns.empty_count > 0) alive[n_alive++] = s1_ord[i];

    if (n_alive >= 2) {
        did_3ply = true;
        int k3 = (6 < n_alive) ? 6 : n_alive;
        int b_in3 = (empty_count <= 9) ? 4 : 3;
        double q3_vals[20];
        int s2_ord[20];
        for (int i = 0; i < k3; i++) {
            CandMove *cm = &cands[uniq_idx[alive[i]]];
            q3_vals[i] = (double)cm->delta + gamma * chance_fast(&cm->ns, 2, b_in3, gamma, cfg);
            s2_ord[i] = i;
        }
        for (int i = 0; i < k3; i++) {
            int best = i;
            for (int j = i + 1; j < k3; j++) if (q3_vals[s2_ord[j]] > q3_vals[s2_ord[best]]) best = j;
            if (best != i) { int t = s2_ord[i]; s2_ord[i] = s2_ord[best]; s2_ord[best] = t; }
        }
        best_ui = alive[s2_ord[0]];
        best_q3 = q3_vals[s2_ord[0]];

        bool e4 = cfg->fast_early_4ply && empty_count >= 8 && empty_count <= 13 &&
                  k3 >= 2 && (best_q3 - q3_vals[s2_ord[1]] <= 20.0);
        if ((empty_count <= 7) || e4) {
            int k4_max = (3 < k3) ? 3 : k3;
            double pm = e4 ? 20.0 : 45.0;
            int k4 = 1;
            for (int i = 1; i < k4_max; i++) {
                if (best_q3 - q3_vals[s2_ord[i]] <= pm) k4++;
                else break;
            }
            if (k4 >= 2) {
                double best_q4 = -1e18;
                for (int i = 0; i < k4; i++) {
                    int ui = alive[s2_ord[i]];
                    CandMove *cm = &cands[uniq_idx[ui]];
                    double q4 = (double)cm->delta + gamma * chance_fast(&cm->ns, 3, 2, gamma, cfg);
                    if (q4 > best_q4) { best_q4 = q4; best_ui = ui; }
                }
            }
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) return 2;
        if (empty_count <= 9) {
            double thresh = (rerolls_left >= 3) ? 120.0 : ((rerolls_left == 2) ? 80.0 : 50.0);
            double ev_rr = (did_3ply && empty_count <= 6) ? chance_fast(root, 3, 2, gamma, cfg) : chance_fast(root, 2, 2, gamma, cfg);
            double cq = (did_3ply && empty_count <= 6) ? best_q3 : best_q2;
            if (ev_rr - cq > thresh) return 2;
        }
    }
    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}

static inline void draw_crn_piece(uint64_t stream_seed, int step, int attempt, bool open_b, int *is_d, int *n1, int *n2) {
    uint64_t s = stream_seed ^ ((uint64_t)(step + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(attempt + 1) * 0xbf58476d1ce4e5b9ULL);
    RngState rng;
    rng_seed(&rng, s);
    int r = rng_int(&rng, 3);
    int a = rng_int(&rng, 6) + 1;
    int b = rng_int(&rng, 5) + 1;
    if (b >= a) b++;
    if (!open_b || r == 0) { *is_d = 0; *n1 = a; *n2 = 0; }
    else { *is_d = 1; *n1 = a; *n2 = b; }
}

#define N_STARTS 480
#define N_REPS 4
#define HORIZON_STEPS 15
#define N_FAST_ARMS 4

typedef struct {
    double end_emp[N_STARTS];
    double end_pdead[N_STARTS];
    double crisis[N_STARTS];
    double blast[N_STARTS];
} FastRes;

int main(void) {
    init_masks();
    if (td_load_weights("learned_leaf_exp/v4_train/models/e024_distill/V41_Champ_merged_init.bin") != 0) return 1;
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);

    FILE *fp = fopen("learned_leaf_exp/v4_train/datasets/e030_cycle_train_120g.bin", "rb");
    if (!fp) return 1;
    fseek(fp, 0, SEEK_END);
    int n_train = (int)(ftell(fp) / (long)sizeof(CycleRec));
    fseek(fp, 0, SEEK_SET);
    CycleRec *train_recs = (CycleRec *)malloc((size_t)n_train * sizeof(CycleRec));
    if ((int)fread(train_recs, sizeof(CycleRec), (size_t)n_train, fp) != n_train) return 1;
    fclose(fp);

    CycleRec starts[N_STARTS];
    int target = N_STARTS / 4, got = 0;
    for (int emp = 9; emp <= 12; emp++) {
        int pool = 0;
        for (int i = 0; i < n_train; i++) if (train_recs[i].empty == emp) pool++;
        int picked = 0, seen = 0;
        for (int i = 0; i < n_train && picked < target; i++) {
            if (train_recs[i].empty != emp) continue;
            if ((long long)seen * target >= (long long)picked * pool) { starts[got++] = train_recs[i]; picked++; }
            seen++;
        }
    }

    FastArm arms[N_FAST_ARMS] = {
        {"Arm0_Base_M2",             0.0, 0.000, 0},
        {"Arm5_FreeMu1_PhiDead",    12.0, 0.010, 0},
        {"Arm6_FastEarly4Ply_Only",  0.0, 0.000, 1},
        {"Arm7_FastEarly4Ply_MuPD", 12.0, 0.010, 1}
    };

    FastRes *res = (FastRes *)calloc(N_FAST_ARMS, sizeof(FastRes));
    int n_workers = 8;

    for (int a = 0; a < N_FAST_ARMS; a++) {
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        int pipes[8][2];
        pid_t pids[8];
        for (int w = 0; w < n_workers; w++) {
            if (pipe(pipes[w]) != 0) exit(1);
            pid_t pid = fork();
            if (pid == 0) {
                close(pipes[w][0]);
                invalidate_ftt();
                for (int s = w; s < got; s += n_workers) {
                    double se = 0, sp = 0, sc = 0, sb = 0;
                    for (int r = 0; r < N_REPS; r++) {
                        CState st;
                        memcpy(st.grid, starts[s].grid, 25);
                        for (int k = 0; k < 25; k++) st.tags[k] = (st.grid[k] > 0) ? (101 + k) : 0;
                        st.next_tag = 200;
                        st.empty_count = starts[s].empty;
                        int rr = starts[s].rerolls_left;
                        uint64_t sseed = 0x73640000ULL ^ ((uint64_t)(s + 1) * 10007ULL) ^ ((uint64_t)(r + 1) * 7919ULL);
                        bool cr = false;
                        int tbl = 0;
                        for (int step = 0; step < HORIZON_STEPS; step++) {
                            if (st.empty_count <= 0) { cr = true; break; }
                            int att = 0;
                            while (true) {
                                int is_d, n1, n2, i1 = -1, i2 = -1;
                                draw_crn_piece(sseed, step, att, has_adj_empty(st.grid), &is_d, &n1, &n2);
                                int act = select_fast(&st, is_d, n1, n2, rr, 0.992, &arms[a], &i1, &i2);
                                if (act == 2 && rr > 0 && att < 3) { rr--; att++; continue; }
                                CState ns; int d = 0, bl = 0;
                                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, &bl);
                                st = ns; tbl += bl;
                                if (st.empty_count <= 3) cr = true;
                                break;
                            }
                        }
                        se += st.empty_count;
                        sp += (st.empty_count > 0) ? compute_phi_dead_only(st.grid) : 6000.0;
                        sc += cr ? 1.0 : 0.0;
                        sb += (tbl > 0) ? 1.0 : 0.0;
                    }
                    double pkt[5] = {(double)s, se / N_REPS, sp / N_REPS, sc / N_REPS, sb / N_REPS};
                    if (write(pipes[w][1], pkt, sizeof(pkt)) != sizeof(pkt)) _exit(2);
                }
                close(pipes[w][1]);
                _exit(0);
            }
            pids[w] = pid;
            close(pipes[w][1]);
        }
        for (int w = 0; w < n_workers; w++) {
            double pkt[5];
            while (read(pipes[w][0], pkt, sizeof(pkt)) == sizeof(pkt)) {
                int s = (int)pkt[0];
                res[a].end_emp[s] = pkt[1]; res[a].end_pdead[s] = pkt[2];
                res[a].crisis[s]  = pkt[3]; res[a].blast[s]     = pkt[4];
            }
            close(pipes[w][0]);
            int st = 0; waitpid(pids[w], &st, 0);
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double sec = (double)(ts1.tv_sec - ts0.tv_sec) + 1e-9 * (double)(ts1.tv_nsec - ts0.tv_nsec);
        double me = 0, mp = 0, mc = 0, mb = 0, de = 0, desq = 0, dp = 0;
        for (int s = 0; s < got; s++) {
            me += res[a].end_emp[s]; mp += res[a].end_pdead[s];
            mc += res[a].crisis[s];  mb += res[a].blast[s];
            double d = res[a].end_emp[s] - res[0].end_emp[s];
            de += d; desq += d * d;
            dp += res[a].end_pdead[s] - res[0].end_pdead[s];
        }
        me /= got; mp /= got; mc /= got; mb /= got; de /= got; dp /= got;
        double vde = (desq / got) - de * de;
        if (vde < 0) vde = 0;
        double ci = 1.96 * sqrt(vde / got);
        printf("%-25s | Emp15=%5.2f (drift=%+6.3f/t) | ΔEmp15=%+6.3f (±%.3f) | PhiDead15=%5.0f (Δ=%+5.0f) | Crisis<=3=%5.1f%% | Blast15=%5.1f%% | %.1fs\n",
               arms[a].name, me, (me - 10.50) / HORIZON_STEPS, de, ci, mp, dp, 100.0 * mc, 100.0 * mb, sec);
        fflush(stdout);
    }
    free(res);
    free(train_recs);
    return 0;
}
