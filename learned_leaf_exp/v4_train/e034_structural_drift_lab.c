/*
 * E-034A & E-034B: Fast Mathematical Structural Residual & Paired 15-Turn CRN Drift Testbed
 *
 * Strictly zero-leakage:
 *   - Uses ONLY tune datasets:
 *       * e030_cycle_train_120g.bin (seeds 31001..31120, n=25,028 Mode-2 states)
 *       * e030_cycle_probe_60g.bin  (seeds 31141..31200, n=14,056 Mode-2 states)
 *   - Never touches val (31201..31400) or report_sealed (41001..41300).
 *   - Never modifies engine/, v3_multistage/, or v3_1_opt/.
 *
 * E-034A (< 2s):
 *   Evaluates mathematical structural operators on all empty in {8..13} states:
 *     1. OuterHiPhi : outer-16 high-tile (5/6/★) potential sum 3^v
 *     2. Phi_dead   : sink-uncoupled & entombed/outward-trapped potential (>=4)
 *     3. EntombedN  : total occupied cells in components with ZERO adjacent empty sockets
 *     4. Mu1        : exact 1-step Markov space recovery E_p[max_a recovered_cells(s,p,a)]
 *     5. P_stall    : exact 1-step Markov zero-merge stall probability P_p(max_a rec == 0)
 *     6. Fragility  : 1-step Entropic left-tail information fragility EV_1(s) - B_beta(s)
 *   Computes:
 *     - Exact-empty ROC-AUC for Cycle Survival (blast_before_death) & Pearson r with Δempty_5t
 *     - RESIDUAL ROC-AUC strictly stratified within (exact empty x V_leaf quartile)
 *       to prove orthogonal signal invisible to V4.1 leaf!
 *
 * E-034B (~20s on 8 forked workers):
 *   Samples 480 matched midgame entry states (empty in {9,10,11,12}) from train120 (31001..31120),
 *   runs 4 CRN 15-turn piece streams per state (1,920 paired 15-turn episodes per arm),
 *   and measures paired Δempty_15 (precision ~ ±0.008 cell/turn), ΔPhi_dead_15, and crisis rate:
 *     - Arm 0: Baseline V4.1 Champ Mode 2
 *     - Arm 1a: S1a Leaf Calcification Brake (-0.012 * Phi_dead)
 *     - Arm 1b: S1b Leaf Calcification Brake (-0.025 * Phi_dead)
 *     - Arm 2 : S2  Entropic Risk Bellman Chance Operator (beta = 0.025)
 *     - Arm 3 : S3  Early Rot-Guard Search (empty 8..13 wide inner beam + 4-ply on <=25pt forks)
 *     - Arm 4 : S4  Combined (Phi_dead brake + Entropic Risk + Early Rot-Guard Search)
 */

#include <sys/wait.h>
#include <unistd.h>
#include "td_v4_2.c"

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

static const double POW3_TBL[8] = {0.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0};

/* Inner 3x3 mask: indices {6,7,8, 11,12,13, 16,17,18} */
#define INNER9_MASK ((1U<<6)|(1U<<7)|(1U<<8)|(1U<<11)|(1U<<12)|(1U<<13)|(1U<<16)|(1U<<17)|(1U<<18))

static uint32_t AREA3_MASK[25];
static bool E034_MASKS_INIT = false;

static void init_e034_masks(void) {
    if (E034_MASKS_INIT) return;
    td_init_tables();
    for (int i = 0; i < 25; i++) {
        uint32_t m = 0;
        for (int k = 0; k < AREA3_LEN[i]; k++) {
            m |= (1U << AREA3[i][k]);
        }
        AREA3_MASK[i] = m;
    }
    E034_MASKS_INIT = true;
}

typedef struct {
    double outer_hi_phi;
    double phi_dead;
    double entombed_cells;
    double mu1;
    double p_stall;
    double fragility;
} StructMetrics;

/* Fast O(25) Spatial Sink-Coupled Impedance Phi_dead(s) + OuterHiPhi + EntombedCells */
static inline void compute_phi_dead_fast(
    const int8_t *g,
    double *out_outer_hi_phi,
    double *out_phi_dead,
    double *out_entombed
) {
    uint32_t empty_mask = 0;
    int star_pos[25], n_stars = 0;
    double outer_hi = 0.0;

    for (int i = 0; i < 25; i++) {
        int v = g[i];
        if (v == 0) {
            empty_mask |= (1U << i);
        } else {
            if (v == STAR_NUM) star_pos[n_stars++] = i;
            if (v >= 5 && !(INNER9_MASK & (1U << i))) {
                outer_hi += POW3_TBL[v];
            }
        }
    }

    /* Determine active Star Reactor core & its 3x3 blast incineration envelope B(s) */
    uint32_t reactor_star_mask = 0;
    uint32_t blast_mask = 0;

    if (n_stars >= 2) {
        /* Prefer adjacent star pair (dist=1), else bridged pair (dist=2 sharing empty bridge) */
        for (int i = 0; i < n_stars; i++) {
            for (int j = i + 1; j < n_stars; j++) {
                int a = star_pos[i], b = star_pos[j];
                if (MANHATTAN[a][b] == 1) {
                    reactor_star_mask |= (1U << a) | (1U << b);
                    uint32_t socks = (NB4_MASK[a] | NB4_MASK[b]) & empty_mask;
                    uint32_t tmp = socks;
                    while (tmp) {
                        int e = __builtin_ctz(tmp);
                        tmp &= (tmp - 1);
                        blast_mask |= AREA3_MASK[e];
                    }
                    if (!socks) {
                        blast_mask |= AREA3_MASK[a] | AREA3_MASK[b];
                    }
                }
            }
        }
        if (reactor_star_mask == 0) {
            /* Check Manhattan-2 bridged star pairs */
            for (int i = 0; i < n_stars; i++) {
                for (int j = i + 1; j < n_stars; j++) {
                    int a = star_pos[i], b = star_pos[j];
                    if (MANHATTAN[a][b] == 2) {
                        uint32_t bridge = NB4_MASK[a] & NB4_MASK[b] & empty_mask;
                        if (bridge) {
                            reactor_star_mask |= (1U << a) | (1U << b);
                            uint32_t tmp = bridge;
                            while (tmp) {
                                int e = __builtin_ctz(tmp);
                                tmp &= (tmp - 1);
                                blast_mask |= AREA3_MASK[e];
                            }
                        }
                    }
                }
            }
        }
        if (blast_mask == 0) {
            /* All >=2 stars are far apart: pick inner-most star as primary anchor */
            int best_s = star_pos[0], best_d = MANHATTAN[star_pos[0]][12];
            for (int i = 1; i < n_stars; i++) {
                int d = MANHATTAN[star_pos[i]][12];
                if (d < best_d) { best_d = d; best_s = star_pos[i]; }
            }
            reactor_star_mask = (1U << best_s);
            blast_mask = AREA3_MASK[best_s];
        }
    } else if (n_stars == 1) {
        int s0 = star_pos[0];
        reactor_star_mask = (1U << s0);
        blast_mask = AREA3_MASK[s0] | INNER9_MASK;
    } else {
        blast_mask = INNER9_MASK;
    }

    /* Decompose occupied cells into 4-connected same-value components */
    uint32_t visited = empty_mask;
    double phi_dead = 0.0;
    int entombed = 0;

    for (int i = 0; i < 25; i++) {
        if (visited & (1U << i)) continue;
        int val = g[i];
        uint32_t frontier = (1U << i);
        visited |= (1U << i);
        uint32_t comp_mask = 0;
        uint32_t adj_all = 0;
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
                if (g[nb] == val) {
                    visited |= (1U << nb);
                    frontier |= (1U << nb);
                }
            }
        }

        uint32_t emp_nb = adj_all & empty_mask;
        if (emp_nb == 0 && val < STAR_NUM) {
            entombed += sz;
        }

        if (val < 4) continue;

        if (val == STAR_NUM) {
            /* Extra uncoupled stars outside the active reactor pair are severe dead mass */
            uint32_t stray_mask = comp_mask & ~reactor_star_mask;
            if (stray_mask) {
                int stray_out = __builtin_popcount(stray_mask & ~blast_mask);
                int stray_in  = __builtin_popcount(stray_mask & blast_mask);
                phi_dead += POW3_TBL[STAR_NUM] * (1.25 * stray_out + 0.35 * stray_in);
            }
            continue;
        }

        /* val in {4, 5, 6} */
        int c_out = __builtin_popcount(comp_mask & ~blast_mask);
        int c_in  = sz - c_out;

        double omega_out = 0.0;
        if (emp_nb == 0) {
            /* Entombed boulder with zero growth interfaces */
            omega_out = 1.50;
        } else if ((emp_nb & INNER9_MASK) == 0) {
            /* Outward-pinned: any completion drops onto outer 16-cell ring */
            omega_out = (sz == 1) ? 1.00 : 0.55;
        } else {
            /* Has an empty socket pulling inward into inner 3x3 */
            omega_out = (sz == 1) ? 0.30 : 0.05;
        }

        double omega_in = (emp_nb == 0) ? 0.25 : 0.0;
        phi_dead += POW3_TBL[val] * (omega_out * c_out + omega_in * c_in);
    }

    *out_outer_hi_phi = outer_hi;
    *out_phi_dead = phi_dead;
    *out_entombed = (double)entombed;
}

/* Full structural metrics including exact 21-piece Markov Throughput Mu1, P_stall, and Fragility */
static void compute_all_struct_metrics(const int8_t *g, int empty_count, StructMetrics *out) {
    compute_phi_dead_fast(g, &out->outer_hi_phi, &out->phi_dead, &out->entombed_cells);

    CState st;
    memcpy(st.grid, g, 25);
    for (int i = 0; i < 25; i++) st.tags[i] = (g[i] > 0) ? (101 + i) : 0;
    st.next_tag = 200;
    st.empty_count = empty_count;

    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (g[i] == 0) empties[n_emp++] = i;

    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (g[a] == 0 && g[b] == 0) {
            adj_a[n_adj] = a;
            adj_b[n_adj] = b;
            n_adj++;
        }
    }

    const ChanceOutcome *outcomes = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;

    double mu1 = 0.0, p_stall = 0.0;
    double q_vals[21], probs[21];
    double ev1 = 0.0, q_max = -1e18;

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1;
        int n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;
        probs[o] = prob;

        int max_rec = 0;
        double best_q = -1e18;

        if (!is_d) {
            for (int k = 0; k < n_emp; k++) {
                int idx1 = empties[k];
                int rec = 0;
                double q;
                if (!has_same_neighbor(st.grid, idx1, n1)) {
                    int ec = st.empty_count - 1;
                    if (ec <= 0) {
                        q = 0.0;
                    } else {
                        int8_t tmp[25];
                        memcpy(tmp, st.grid, 25);
                        tmp[idx1] = (int8_t)n1;
                        q = 0.992 * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, tmp, ec, 0, 0);
                    }
                } else {
                    CState ns;
                    int d = 0;
                    c_apply_placement(&st, idx1, n1, -1, 0, &ns, &d, NULL);
                    rec = ns.empty_count - st.empty_count + 1;
                    q = (double)d + (ns.empty_count > 0 ? 0.992 * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, 0, 0) : 0.0);
                }
                if (rec > max_rec) max_rec = rec;
                if (q > best_q) best_q = q;
            }
        } else {
            for (int k = 0; k < n_adj; k++) {
                int pairs[2][2] = {{adj_a[k], adj_b[k]}, {adj_b[k], adj_a[k]}};
                for (int dir = 0; dir < 2; dir++) {
                    int i1 = pairs[dir][0], i2 = pairs[dir][1];
                    int rec = 0;
                    double q;
                    if (!has_same_neighbor(st.grid, i1, n1) && !has_same_neighbor(st.grid, i2, n2)) {
                        int ec = st.empty_count - 2;
                        if (ec <= 0) {
                            q = 0.0;
                        } else {
                            int8_t tmp[25];
                            memcpy(tmp, st.grid, 25);
                            tmp[i1] = (int8_t)n1;
                            tmp[i2] = (int8_t)n2;
                            q = 0.992 * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, tmp, ec, 0, 0);
                        }
                    } else {
                        CState ns;
                        int d = 0;
                        c_apply_placement(&st, i1, n1, i2, n2, &ns, &d, NULL);
                        rec = ns.empty_count - st.empty_count + 2;
                        q = (double)d + (ns.empty_count > 0 ? 0.992 * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, 0, 0) : 0.0);
                    }
                    if (rec > max_rec) max_rec = rec;
                    if (q > best_q) best_q = q;
                }
            }
        }

        mu1 += prob * (double)max_rec;
        if (max_rec == 0) p_stall += prob;
        q_vals[o] = best_q;
        ev1 += prob * best_q;
        if (best_q > q_max) q_max = best_q;
    }

    const double beta = 0.03;
    double sum_exp = 0.0;
    for (int o = 0; o < n_out; o++) {
        double diff = q_max - q_vals[o];
        if (diff > 500.0) diff = 500.0;
        sum_exp += probs[o] * exp(beta * diff);
    }
    double entropic_v = q_max - (log(sum_exp) / beta);
    out->mu1 = mu1;
    out->p_stall = p_stall;
    out->fragility = ev1 - entropic_v;
}

/* =========================================================================
 * ROC-AUC & Correlation Utilities for E-034A
 * ========================================================================= */
typedef struct {
    double score;
    int label; /* 1 = survived cycle (blast_before_death==1), 0 = died in cycle */
} ScorePair;

static int cmp_score_pair(const void *a, const void *b) {
    double da = ((const ScorePair *)a)->score;
    double db = ((const ScorePair *)b)->score;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

/* Returns ROC-AUC for predicting label==1 (higher score -> higher survival) */
static double compute_roc_auc(ScorePair *arr, int n) {
    if (n < 4) return 0.5;
    qsort(arr, (size_t)n, sizeof(ScorePair), cmp_score_pair);
    long long n_pos = 0, n_neg = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i].label == 1) n_pos++;
        else n_neg++;
    }
    if (n_pos == 0 || n_neg == 0) return 0.5;

    double rank_sum_pos = 0.0;
    int i = 0;
    while (i < n) {
        int j = i + 1;
        while (j < n && fabs(arr[j].score - arr[i].score) <= 1e-12) j++;
        double avg_rank = 0.5 * ((double)(i + 1) + (double)j);
        for (int k = i; k < j; k++) {
            if (arr[k].label == 1) rank_sum_pos += avg_rank;
        }
        i = j;
    }
    double u = rank_sum_pos - 0.5 * (double)n_pos * (double)(n_pos + 1);
    return u / ((double)n_pos * (double)n_neg);
}

static CycleRec *load_cycle_bin(const char *path, int *out_n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    int n = (int)(sz / (long)sizeof(CycleRec));
    CycleRec *buf = (CycleRec *)malloc((size_t)n * sizeof(CycleRec));
    if (!buf) { fclose(fp); return NULL; }
    if ((int)fread(buf, sizeof(CycleRec), (size_t)n, fp) != n) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_n = n;
    return buf;
}

static void run_e034a_audit(const char *split_name, const CycleRec *recs, int n_recs) {
    StructMetrics *sm = (StructMetrics *)malloc((size_t)n_recs * sizeof(StructMetrics));
    int *has_d5 = (int *)calloc((size_t)n_recs, sizeof(int));
    double *d5_val = (double *)calloc((size_t)n_recs, sizeof(double));

    clock_t t0 = clock();
    for (int i = 0; i < n_recs; i++) {
        compute_all_struct_metrics(recs[i].grid, recs[i].empty, &sm[i]);
    }

    /* Note: records in CycleRec file were written backward (t descending) within each seed! */
    /* Build quick lookup for (seed, turn + 5) within same game block */
    int idx = 0;
    while (idx < n_recs) {
        int s = recs[idx].seed;
        int end = idx + 1;
        while (end < n_recs && recs[end].seed == s) end++;
        /* Within [idx, end), find turn + 5 */
        for (int a = idx; a < end; a++) {
            int target_t = recs[a].turn + 5;
            /* Since turns are descending in [idx, end), search backward toward idx */
            for (int b = a - 1; b >= idx; b--) {
                if (recs[b].turn == target_t) {
                    has_d5[a] = 1;
                    d5_val[a] = (double)(recs[b].empty - recs[a].empty);
                    break;
                }
                if (recs[b].turn > target_t) break;
            }
        }
        idx = end;
    }
    double dt_ms = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;

    printf("\n================================================================================\n");
    printf("E-034A STRUCTURAL AUDIT [%s] (n_total=%d, computed in %.1f ms)\n", split_name, n_recs, dt_ms);
    printf("Predicting Cycle Survival (1=Blast-before-Death, 0=Die) | Higher AUC > 0.5 = Better\n");
    printf("================================================================================\n");
    printf("Emp |    n ( die) | V_leaf |  F_q2  | -OutHiP | -PhiDead | -Entomb |  +Mu1  | -Pstall | -Fragil\n");
    printf("----+-------------+--------+--------+---------+----------+---------+--------+---------+--------\n");

    ScorePair *sp = (ScorePair *)malloc((size_t)n_recs * sizeof(ScorePair));

    for (int emp = 8; emp <= 13; emp++) {
        int cnt = 0, dies = 0;
        for (int i = 0; i < n_recs; i++) {
            if (recs[i].empty == emp) {
                cnt++;
                if (recs[i].blast_before_death == 0) dies++;
            }
        }
        if (cnt < 30 || dies < 5) continue;

        double aucs[8];
        for (int m = 0; m < 8; m++) {
            int k = 0;
            for (int i = 0; i < n_recs; i++) {
                if (recs[i].empty != emp) continue;
                double val = 0.0;
                switch (m) {
                    case 0: val = recs[i].v_leaf; break;
                    case 1: val = recs[i].f_q2; break;
                    case 2: val = -sm[i].outer_hi_phi; break;
                    case 3: val = -sm[i].phi_dead; break;
                    case 4: val = -sm[i].entombed_cells; break;
                    case 5: val = sm[i].mu1; break;
                    case 6: val = -sm[i].p_stall; break;
                    case 7: val = -sm[i].fragility; break;
                }
                sp[k].score = val;
                sp[k].label = recs[i].blast_before_death;
                k++;
            }
            aucs[m] = compute_roc_auc(sp, k);
        }
        printf(" %2d | %4d (%4d) |  %.3f |  %.3f |   %.3f |    %.3f |   %.3f |  %.3f |   %.3f |   %.3f\n",
               emp, cnt, dies, aucs[0], aucs[1], aucs[2], aucs[3], aucs[4], aucs[5], aucs[6], aucs[7]);
    }

    /* ACID TEST: Stratified Residual AUC within (exact empty x V_leaf quartile) for empty 8..12 */
    printf("\n--- ACID TEST: Residual AUC strictly inside SAME (empty in 8..12 x V_leaf Quartile) ---\n");
    printf("(Tests what V4.1 leaf CANNOT see when empty is identical AND V_leaf is matched!)\n");

    int *emp_idx = (int *)malloc((size_t)n_recs * sizeof(int));
    double w_sum = 0.0;
    double strat_auc[7] = {0}; /* -OutHiP, -PhiDead, -Entomb, +Mu1, -Pstall, -Fragil, Combined_V_plus_Struct */

    for (int emp = 8; emp <= 12; emp++) {
        /* Sort indices of this exact empty by v_leaf */
        int m_cnt = 0;
        for (int i = 0; i < n_recs; i++) {
            if (recs[i].empty == emp) emp_idx[m_cnt++] = i;
        }
        if (m_cnt < 40) continue;
        /* Simple insertion/selection sort on v_leaf via ScorePair */
        for (int a = 0; a < m_cnt; a++) {
            sp[a].score = recs[emp_idx[a]].v_leaf;
            sp[a].label = emp_idx[a]; /* store original index temporarily */
        }
        qsort(sp, (size_t)m_cnt, sizeof(ScorePair), cmp_score_pair);
        for (int a = 0; a < m_cnt; a++) emp_idx[a] = sp[a].label;

        /* Split into 4 V_leaf quartiles */
        for (int q = 0; q < 4; q++) {
            int lo = (m_cnt * q) / 4;
            int hi = (m_cnt * (q + 1)) / 4;
            int qn = hi - lo;
            int n_pos = 0, n_neg = 0;
            for (int a = lo; a < hi; a++) {
                if (recs[emp_idx[a]].blast_before_death == 1) n_pos++;
                else n_neg++;
            }
            if (n_pos < 3 || n_neg < 3) continue;
            double pair_weight = (double)n_pos * (double)n_neg;
            w_sum += pair_weight;

            for (int f = 0; f < 7; f++) {
                for (int a = lo; a < hi; a++) {
                    int ri = emp_idx[a];
                    double val = 0.0;
                    switch (f) {
                        case 0: val = -sm[ri].outer_hi_phi; break;
                        case 1: val = -sm[ri].phi_dead; break;
                        case 2: val = -sm[ri].entombed_cells; break;
                        case 3: val = sm[ri].mu1; break;
                        case 4: val = -sm[ri].p_stall; break;
                        case 5: val = -sm[ri].fragility; break;
                        case 6: val = recs[ri].v_leaf - 0.018 * sm[ri].phi_dead + 18.0 * sm[ri].mu1; break;
                    }
                    sp[a - lo].score = val;
                    sp[a - lo].label = recs[ri].blast_before_death;
                }
                strat_auc[f] += pair_weight * compute_roc_auc(sp, qn);
            }
        }
    }

    if (w_sum > 0.0) {
        printf("  Within-(empty, V_leaf_Q) Residual AUC (0.500 = zero new info beyond V_leaf):\n");
        printf("    -OuterHiPhi : %.4f\n", strat_auc[0] / w_sum);
        printf("    -Phi_dead   : %.4f\n", strat_auc[1] / w_sum);
        printf("    -EntombedN  : %.4f\n", strat_auc[2] / w_sum);
        printf("    +Mu1 (吞吐) : %.4f\n", strat_auc[3] / w_sum);
        printf("    -P_stall    : %.4f\n", strat_auc[4] / w_sum);
        printf("    -Fragility  : %.4f\n", strat_auc[5] / w_sum);
        printf("    V_leaf - 0.018*Phi_dead + 18*Mu1 : %.4f\n", strat_auc[6] / w_sum);
    }

    /* Check 5-step empty drift separation at empty in {9,10,11} inside SAME V_leaf median split */
    printf("\n--- 5-TURN DRIFT E[Δempty_5t] AT FIXED EMPTY (9..11): Low vs High Phi_dead ---\n");
    for (int emp = 9; emp <= 11; emp++) {
        /* Compute median Phi_dead at this empty */
        int m = 0;
        for (int i = 0; i < n_recs; i++) {
            if (recs[i].empty == emp && has_d5[i]) {
                sp[m].score = sm[i].phi_dead;
                sp[m].label = i;
                m++;
            }
        }
        if (m < 30) continue;
        qsort(sp, (size_t)m, sizeof(ScorePair), cmp_score_pair);
        double d_clean = 0.0, d_calc = 0.0;
        double v_clean = 0.0, v_calc = 0.0;
        int n_clean = m / 2, n_calc = m - n_clean;
        for (int a = 0; a < m; a++) {
            int ri = sp[a].label;
            if (a < n_clean) { d_clean += d5_val[ri]; v_clean += recs[ri].v_leaf; }
            else             { d_calc  += d5_val[ri]; v_calc  += recs[ri].v_leaf; }
        }
        printf("  empty=%2d (n=%4d) | Clean Half (low Phi_dead): E[Δemp_5t]=%+6.2f (V_leaf=%.1f) | Calcified Half (high Phi_dead): E[Δemp_5t]=%+6.2f (V_leaf=%.1f) | Diff=%+5.2f cells/5t\n",
               emp, m, d_clean / n_clean, v_clean / n_clean, d_calc / n_calc, v_calc / n_calc,
               (d_clean / n_clean) - (d_calc / n_calc));
    }

    free(emp_idx);
    free(sp);
    free(d5_val);
    free(has_d5);
    free(sm);
}

/* =========================================================================
 * E-034B: Parametric Structural Search Engine (for clean A/B drift testing)
 * ========================================================================= */
typedef struct {
    const char *name;
    double lambda_dead;   /* >0 subtracts lambda_dead * Phi_dead from leaf board eval */
    double risk_beta;     /* >0 uses Entropic Risk Bellman operator at chance nodes */
    int early_wide_4ply;  /* 1 enables wide inner beam (4) & 4-ply on empty 8..13 forks */
} ArmConfig;

/* Separate structural TT so E-034B arms never collide with base TT */
static TTEntry STT[TT_SIZE];
static uint16_t STT_GEN = 1;

static void invalidate_stt(void) {
    STT_GEN++;
    if (STT_GEN == 0) {
        memset(STT, 0, sizeof(STT));
        STT_GEN = 1;
    }
}

static inline double eval_board_struct(const int8_t *g, int empty_count, const ArmConfig *cfg) {
    if (empty_count <= 0) return 0.0;
    double v = (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, g, empty_count, 0, 0);
    if (cfg->lambda_dead > 0.0) {
        double ohi = 0.0, pdead = 0.0, ent = 0.0;
        compute_phi_dead_fast(g, &ohi, &pdead, &ent);
        v -= cfg->lambda_dead * pdead;
    }
    return v;
}

static inline double eval_step_struct(
    const CState *st, int i1, int n1, int i2, int n2, double gamma, const ArmConfig *cfg
) {
    if (i2 < 0) {
        if (!has_same_neighbor(st->grid, i1, n1)) {
            int ec = st->empty_count - 1;
            if (ec <= 0) return 0.0;
            int8_t tmp[25];
            memcpy(tmp, st->grid, 25);
            tmp[i1] = (int8_t)n1;
            return gamma * eval_board_struct(tmp, ec, cfg);
        }
        CState ns;
        int d = 0;
        c_apply_placement(st, i1, n1, -1, 0, &ns, &d, NULL);
        return (double)d + (ns.empty_count > 0 ? gamma * eval_board_struct(ns.grid, ns.empty_count, cfg) : 0.0);
    } else {
        if (!has_same_neighbor(st->grid, i1, n1) && !has_same_neighbor(st->grid, i2, n2)) {
            int ec = st->empty_count - 2;
            if (ec <= 0) return 0.0;
            int8_t tmp[25];
            memcpy(tmp, st->grid, 25);
            tmp[i1] = (int8_t)n1;
            tmp[i2] = (int8_t)n2;
            return gamma * eval_board_struct(tmp, ec, cfg);
        }
        CState ns;
        int d = 0;
        c_apply_placement(st, i1, n1, i2, n2, &ns, &d, NULL);
        return (double)d + (ns.empty_count > 0 ? gamma * eval_board_struct(ns.grid, ns.empty_count, cfg) : 0.0);
    }
}

static double chance_node_struct(const CState *st, int depth, int beam_inner, double gamma, const ArmConfig *cfg) {
    if (st->empty_count == 0) return 0.0;

    uint64_t ha, hb;
    compute_hash_r(st->grid, 0, &ha, &hb);
    TTEntry *slot = &STT[ha & TT_MASK];
    int8_t bkey = (depth <= 1) ? 0 : (int8_t)beam_inner;
    if (slot->gen == STT_GEN && slot->key_a == ha && slot->key_b == hb &&
        slot->depth == depth && slot->beam == bkey) {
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
    double out_q[21];
    double q_max = -1e18;
    double ev = 0.0;

    int next_beam = (cfg->early_wide_4ply && st->empty_count >= 8 && st->empty_count <= 13) ? 3 : 2;

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1;
        int n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;
        double best_q = -1e18;

        if (depth <= 1) {
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    double v = eval_step_struct(st, empties[k], n1, -1, 0, gamma, cfg);
                    if (v > best_q) best_q = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    double v1 = eval_step_struct(st, adj_a[k], n1, adj_b[k], n2, gamma, cfg);
                    if (v1 > best_q) best_q = v1;
                    double v2 = eval_step_struct(st, adj_b[k], n1, adj_a[k], n2, gamma, cfg);
                    if (v2 > best_q) best_q = v2;
                }
            }
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, NULL);
                    cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * eval_board_struct(cm->ns.grid, cm->ns.empty_count, cfg) : 0.0);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, NULL);
                    cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * eval_board_struct(cm1->ns.grid, cm1->ns.empty_count, cfg) : 0.0);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, NULL);
                    cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * eval_board_struct(cm2->ns.grid, cm2->ns.empty_count, cfg) : 0.0);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q = (double)cm->delta +
                           (cm->ns.empty_count > 0 ? gamma * chance_node_struct(&cm->ns, depth - 1, next_beam, gamma, cfg) : 0.0);
                if (q > best_q) best_q = q;
            }
        }
        out_q[o] = best_q;
        if (best_q > q_max) q_max = best_q;
        ev += prob * best_q;
    }

    double res = ev;
    if (cfg->risk_beta > 0.0) {
        double sum_exp = 0.0;
        for (int o = 0; o < n_out; o++) {
            double diff = q_max - out_q[o];
            if (diff > 500.0) diff = 500.0;
            sum_exp += outcomes[o].prob * exp(cfg->risk_beta * diff);
        }
        res = q_max - (log(sum_exp) / cfg->risk_beta);
    }

    slot->key_a = ha;
    slot->key_b = hb;
    slot->value = res;
    slot->depth = (int8_t)depth;
    slot->beam = bkey;
    slot->r_key = 0;
    slot->gen = STT_GEN;
    return res;
}

static int select_action_struct(
    const CState *root, int is_double, int num1, int num2, int rerolls_left,
    double gamma, const ArmConfig *cfg, int *out_i1, int *out_i2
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
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * eval_board_struct(cm->ns.grid, cm->ns.empty_count, cfg) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root->grid[a] == 0 && root->grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(root, a, num1, b, num2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * eval_board_struct(cm1->ns.grid, cm1->ns.empty_count, cfg) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(root, b, num1, a, num2, &cm2->ns, &cm2->delta, NULL);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * eval_board_struct(cm2->ns.grid, cm2->ns.empty_count, cfg) : 0.0);
            }
        }
    }

    int beam_root = (empty_count <= 9 || (cfg->early_wide_4ply && empty_count <= 13)) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    int uniq_idx[20], n_uniq = 0;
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
        q2_vals[ui] = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * chance_node_struct(&cm->ns, 1, 2, gamma, cfg) : 0.0);
        stage1_order[ui] = ui;
    }
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) {
            if (q2_vals[stage1_order[j]] > q2_vals[stage1_order[best]]) best = j;
        }
        if (best != i) { int t = stage1_order[i]; stage1_order[i] = stage1_order[best]; stage1_order[best] = t; }
    }

    int best_ui = stage1_order[0];
    double best_q2 = q2_vals[best_ui];
    double best_q3 = best_q2;
    bool did_3ply = false;

    int alive_order[20], n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        int ui = stage1_order[i];
        if (cands[uniq_idx[ui]].ns.empty_count > 0) alive_order[n_alive++] = ui;
    }

    if (n_alive >= 2) {
        did_3ply = true;
        int k3 = (cfg->early_wide_4ply && empty_count >= 8 && empty_count <= 13) ? 8 : 6;
        if (k3 > n_alive) k3 = n_alive;
        int b_in3 = (empty_count <= 9 || (cfg->early_wide_4ply && empty_count <= 13)) ? 4 : 3;

        double q3_vals[20];
        int stage2_order[20];
        for (int i = 0; i < k3; i++) {
            int ui = alive_order[i];
            CandMove *cm = &cands[uniq_idx[ui]];
            q3_vals[i] = (double)cm->delta + gamma * chance_node_struct(&cm->ns, 2, b_in3, gamma, cfg);
            stage2_order[i] = i;
        }
        for (int i = 0; i < k3; i++) {
            int best = i;
            for (int j = i + 1; j < k3; j++) {
                if (q3_vals[stage2_order[j]] > q3_vals[stage2_order[best]]) best = j;
            }
            if (best != i) { int t = stage2_order[i]; stage2_order[i] = stage2_order[best]; stage2_order[best] = t; }
        }
        best_ui = alive_order[stage2_order[0]];
        best_q3 = q3_vals[stage2_order[0]];

        bool early_4ply = cfg->early_wide_4ply && empty_count >= 8 && empty_count <= 13 &&
                          k3 >= 2 && (best_q3 - q3_vals[stage2_order[1]] <= 25.0);
        bool do_4ply = (empty_count <= 7) || early_4ply;
        if (do_4ply) {
            int k4_max = early_4ply ? 4 : 3;
            if (k4_max > k3) k4_max = k3;
            double pm = early_4ply ? 25.0 : 45.0;
            int k4 = 1;
            for (int i = 1; i < k4_max; i++) {
                if (best_q3 - q3_vals[stage2_order[i]] <= pm) k4++;
                else break;
            }
            if (k4 >= 2) {
                int b_in4 = cfg->early_wide_4ply ? 3 : 2;
                double best_q4 = -1e18;
                for (int i = 0; i < k4; i++) {
                    int ui = alive_order[stage2_order[i]];
                    CandMove *cm = &cands[uniq_idx[ui]];
                    double q4 = (double)cm->delta + gamma * chance_node_struct(&cm->ns, 3, b_in4, gamma, cfg);
                    if (q4 > best_q4) {
                        best_q4 = q4;
                        best_ui = ui;
                    }
                }
            }
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) return 2;
        if (empty_count <= 9) {
            double thresh = (rerolls_left >= 3) ? 120.0 : ((rerolls_left == 2) ? 80.0 : 50.0);
            double ev_reroll, cur_q;
            if (did_3ply && empty_count <= 6) {
                ev_reroll = chance_node_struct(root, 3, 2, gamma, cfg);
                cur_q = best_q3;
            } else {
                ev_reroll = chance_node_struct(root, 2, 2, gamma, cfg);
                cur_q = best_q2;
            }
            if (ev_reroll - cur_q > thresh) return 2;
        }
    }

    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}

/* Counter-based CRN piece draw identical to engine/rng.py & e033 */
static inline void draw_crn_piece(uint64_t stream_seed, int step, int attempt, bool open_b, int *is_d, int *n1, int *n2) {
    uint64_t s = stream_seed ^ ((uint64_t)(step + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(attempt + 1) * 0xbf58476d1ce4e5b9ULL);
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

#define N_STARTS 480
#define N_REPS 4
#define HORIZON_STEPS 15
#define N_ARMS 6

typedef struct {
    double end_emp[N_STARTS];    /* mean final empty over N_REPS for each start state */
    double end_pdead[N_STARTS];  /* mean final Phi_dead over N_REPS */
    double crisis_rate[N_STARTS];/* fraction of reps hitting empty <= 3 or death within 15 steps */
    double blast_rate[N_STARTS]; /* fraction of reps achieving >=1 blast within 15 steps */
} ArmResult;

static void run_e034b_drift_bench(const CycleRec *train_recs, int n_train) {
    /* Deterministically sample 480 balanced critical-entry boards (empty in {9,10,11,12}) */
    CycleRec starts[N_STARTS];
    int target_per_emp = N_STARTS / 4; /* 120 each for empty 9, 10, 11, 12 */
    int got_total = 0;

    for (int emp = 9; emp <= 12; emp++) {
        int pool_cnt = 0;
        for (int i = 0; i < n_train; i++) if (train_recs[i].empty == emp) pool_cnt++;
        int picked = 0, seen = 0;
        for (int i = 0; i < n_train && picked < target_per_emp; i++) {
            if (train_recs[i].empty != emp) continue;
            /* Uniform stride across all 120 games */
            if ((long long)seen * target_per_emp >= (long long)picked * pool_cnt) {
                starts[got_total++] = train_recs[i];
                picked++;
            }
            seen++;
        }
    }

    ArmConfig arms[N_ARMS] = {
        {"Arm0_Base_M2",             0.000, 0.000, 0},
        {"Arm1a_PhiDead_012",        0.012, 0.000, 0},
        {"Arm1b_PhiDead_025",        0.025, 0.000, 0},
        {"Arm2_Entropic_b025",       0.000, 0.025, 0},
        {"Arm3_EarlyWide4Ply",       0.000, 0.000, 1},
        {"Arm4_Combo_Dead015_Ent_W", 0.015, 0.020, 1}
    };

    printf("\n================================================================================\n");
    printf("E-034B PAIRED CRN 15-TURN NET DRIFT BENCHMARK (%d starts x %d CRN streams = %d rollouts/arm)\n",
           got_total, N_REPS, got_total * N_REPS);
    printf("Start states: balanced empty in {9,10,11,12} (mean start empty = 10.50) from tune 31001..31120\n");
    printf("================================================================================\n");
    fflush(stdout);

    ArmResult *res = (ArmResult *)calloc(N_ARMS, sizeof(ArmResult));
    int n_workers = 8;

    for (int a = 0; a < N_ARMS; a++) {
        struct timespec ts0, ts1;
        clock_gettime(CLOCK_MONOTONIC, &ts0);

        int pipes[8][2];
        pid_t pids[8];

        for (int w = 0; w < n_workers; w++) {
            if (pipe(pipes[w]) != 0) { perror("pipe"); exit(1); }
            pid_t pid = fork();
            if (pid == 0) {
                close(pipes[w][0]);
                invalidate_stt();
                for (int s = w; s < got_total; s += n_workers) {
                    double sum_emp = 0.0, sum_pd = 0.0, sum_cr = 0.0, sum_bl = 0.0;
                    for (int r = 0; r < N_REPS; r++) {
                        CState st;
                        memcpy(st.grid, starts[s].grid, 25);
                        for (int k = 0; k < 25; k++) st.tags[k] = (st.grid[k] > 0) ? (101 + k) : 0;
                        st.next_tag = 200;
                        st.empty_count = starts[s].empty;
                        int rr = starts[s].rerolls_left;
                        uint64_t sseed = 0x73640000ULL ^ ((uint64_t)(s + 1) * 10007ULL) ^ ((uint64_t)(r + 1) * 7919ULL);

                        bool hit_crisis = false;
                        int tot_bl = 0;
                        for (int step = 0; step < HORIZON_STEPS; step++) {
                            if (st.empty_count <= 0) { hit_crisis = true; break; }
                            int attempt = 0;
                            while (true) {
                                int is_d, n1, n2;
                                draw_crn_piece(sseed, step, attempt, has_adj_empty(st.grid), &is_d, &n1, &n2);
                                int i1 = -1, i2 = -1;
                                int act = select_action_struct(&st, is_d, n1, n2, rr, 0.992, &arms[a], &i1, &i2);
                                if (act == 2 && rr > 0 && attempt < 3) {
                                    rr--;
                                    attempt++;
                                    continue;
                                }
                                CState ns;
                                int delta = 0, bl = 0;
                                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
                                st = ns;
                                tot_bl += bl;
                                if (st.empty_count <= 3) hit_crisis = true;
                                break;
                            }
                        }
                        double ohi = 0.0, pd = 0.0, ent = 0.0;
                        if (st.empty_count > 0) compute_phi_dead_fast(st.grid, &ohi, &pd, &ent);
                        else pd = 6000.0;
                        sum_emp += (double)st.empty_count;
                        sum_pd  += pd;
                        sum_cr  += hit_crisis ? 1.0 : 0.0;
                        sum_bl  += (tot_bl > 0) ? 1.0 : 0.0;
                    }
                    double pkt[5] = {(double)s, sum_emp / N_REPS, sum_pd / N_REPS, sum_cr / N_REPS, sum_bl / N_REPS};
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
                res[a].end_emp[s]     = pkt[1];
                res[a].end_pdead[s]   = pkt[2];
                res[a].crisis_rate[s] = pkt[3];
                res[a].blast_rate[s]  = pkt[4];
            }
            close(pipes[w][0]);
            int status = 0;
            waitpid(pids[w], &status, 0);
        }

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double sec = (double)(ts1.tv_sec - ts0.tv_sec) + 1e-9 * (double)(ts1.tv_nsec - ts0.tv_nsec);

        /* Compute paired stats vs Arm 0 clustered by start state s */
        double mean_emp = 0.0, mean_pd = 0.0, mean_cr = 0.0, mean_bl = 0.0;
        double diff_emp = 0.0, diff_emp_sq = 0.0, diff_pd = 0.0;
        for (int s = 0; s < got_total; s++) {
            mean_emp += res[a].end_emp[s];
            mean_pd  += res[a].end_pdead[s];
            mean_cr  += res[a].crisis_rate[s];
            mean_bl  += res[a].blast_rate[s];

            double de = res[a].end_emp[s] - res[0].end_emp[s];
            diff_emp += de;
            diff_emp_sq += de * de;
            diff_pd += (res[a].end_pdead[s] - res[0].end_pdead[s]);
        }
        mean_emp /= got_total;
        mean_pd  /= got_total;
        mean_cr  /= got_total;
        mean_bl  /= got_total;
        diff_emp /= got_total;
        diff_pd  /= got_total;

        double var_de = (diff_emp_sq / got_total) - (diff_emp * diff_emp);
        if (var_de < 0.0) var_de = 0.0;
        double ci95_de = 1.96 * sqrt(var_de / got_total);

        double init_emp_mean = 0.0;
        for (int s = 0; s < got_total; s++) init_emp_mean += starts[s].empty;
        init_emp_mean /= got_total;
        double net_drift_per_turn = (mean_emp - init_emp_mean) / HORIZON_STEPS;

        printf("%-25s | Emp15=%5.2f (drift=%+6.3f/t) | ΔEmp15=%+6.3f (±%.3f) | PhiDead15=%5.0f (Δ=%+5.0f) | Crisis<=3=%5.1f%% | Blast15=%5.1f%% | %.1fs\n",
               arms[a].name, mean_emp, net_drift_per_turn, diff_emp, ci95_de,
               mean_pd, diff_pd, 100.0 * mean_cr, 100.0 * mean_bl, sec);
        fflush(stdout);
    }

    free(res);
}

int main(void) {
    init_e034_masks();
    const char *mpath = "learned_leaf_exp/v4_train/models/e024_distill/V41_Champ_merged_init.bin";
    if (td_load_weights(mpath) != 0) {
        fprintf(stderr, "Failed to load %s\n", mpath);
        return 1;
    }
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);

    int n_tr = 0, n_pr = 0;
    CycleRec *tr = load_cycle_bin("learned_leaf_exp/v4_train/datasets/e030_cycle_train_120g.bin", &n_tr);
    CycleRec *pr = load_cycle_bin("learned_leaf_exp/v4_train/datasets/e030_cycle_probe_60g.bin", &n_pr);
    if (!tr || !pr) {
        fprintf(stderr, "Missing e030_cycle datasets!\n");
        return 1;
    }

    /* Level 1: Fast Structural Residual Audit (<2s) */
    run_e034a_audit("TUNE_TRAIN_120G (31001..31120)", tr, n_tr);
    run_e034a_audit("TUNE_PROBE_60G  (31141..31200)", pr, n_pr);

    /* Level 2: 480-Start x 4-CRN 15-Turn Paired Net Drift Benchmark */
    run_e034b_drift_bench(tr, n_tr);

    free(pr);
    free(tr);
    return 0;
}
