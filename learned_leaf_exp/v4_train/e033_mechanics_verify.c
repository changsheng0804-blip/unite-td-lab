/*
 * E-033: Fast Mechanics Verification for MECHANICS_ESSENCE.md
 *   1. Physical Ceiling / Foresight Upper Bound (CRN 100 games, 0-reroll & 3-reroll):
 *        - Baseline (0-step foresight, 2-ply Expectimax, V4.1 Champ leaf)
 *        - Oracle-1 (1-step exact piece foresight, 2-ply, same V4.1 Champ leaf)
 *        - Oracle-2 (2-step exact piece foresight, 3-ply beam=8, same V4.1 Champ leaf)
 *      Measures: mean score, mean turns, survival cap hit rate (T>=3500),
 *                per-blast-cycle failure rate, and net empty drift.
 *   2. Structural Rot & Potential Ledger (Phi = sum 3^v) Verification (M6 / M7):
 *      On 200 Baseline games (0-reroll, pure steady-state queue):
 *        - Controlling for exact empty in {8, 9, 10, 11}:
 *          compares Phi, outer-ring high-tile Phi, and largest empty component
 *          between "already rotting" (dies within 25 turns) vs "healthy" (survives >100 turns),
 *          and checks whether local empty drift E[empty(t+5)-empty(t)] flips sign by structure!
 *
 * Compile:
 *   clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/e033_mechanics_verify \
 *     learned_leaf_exp/v4_train/e033_mechanics_verify.c -lm
 */

#include "td_v4_2.c"

#define MAX_TURNS_CAP 3500

typedef struct {
    int is_double;
    int n1;
    int n2;
} PieceRec;

/* Counter-based piece stream (CRN-safe across policies, matches engine/rng.py distribution) */
static inline void draw_stream_piece(uint64_t game_seed, int turn, int attempt, bool open_b, int *is_d, int *n1, int *n2) {
    uint64_t s = game_seed ^ ((uint64_t)(turn + 1) * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)(attempt + 1) * 0xbf58476d1ce4e5b9ULL);
    RngState rng;
    rng_seed(&rng, s);
    int r = rng_int(&rng, 3);
    int a = rng_int(&rng, 6) + 1;
    int b = rng_int(&rng, 5) + 1;
    if (b >= a) b++;
    if (!open_b || r == 0) {
        *is_d = 0;
        *n1 = a;
        *n2 = 0;
    } else {
        *is_d = 1;
        *n1 = a;
        *n2 = b;
    }
}

static const double POW3[8] = {0.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0};

static inline bool is_outer_ring(int idx) {
    int x = idx % 5, y = idx / 5;
    return (x == 0 || x == 4 || y == 0 || y == 4);
}

static inline void compute_structure_metrics(
    const int8_t *g, double *out_phi, double *out_outer_hi_phi,
    int *out_largest_emp, int *out_n_stars, int *out_n_hi
) {
    double phi = 0.0, ohi = 0.0;
    int ns = 0, nhi = 0;
    for (int i = 0; i < 25; i++) {
        int v = g[i];
        if (v > 0) {
            phi += POW3[v];
            if (v == STAR_NUM) ns++;
            if (v >= 5) {
                nhi++;
                if (is_outer_ring(i)) ohi += POW3[v];
            }
        }
    }
    /* Largest connected empty component */
    bool seen[25];
    memset(seen, 0, sizeof(seen));
    int max_ec = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] != 0 || seen[i]) continue;
        int q[25], qh = 0, qt = 0;
        q[qt++] = i;
        seen[i] = true;
        while (qh < qt) {
            int cur = q[qh++];
            int nlen = NB4_LEN[cur];
            for (int k = 0; k < nlen; k++) {
                int nb = NB4[cur][k];
                if (g[nb] == 0 && !seen[nb]) {
                    seen[nb] = true;
                    q[qt++] = nb;
                }
            }
        }
        if (qt > max_ec) max_ec = qt;
    }
    *out_phi = phi;
    *out_outer_hi_phi = ohi;
    *out_largest_emp = max_ec;
    *out_n_stars = ns;
    *out_n_hi = nhi;
}

/* Evaluate best 1-ply value for a known piece */
static double best_1ply_known(const CState *st, int is_d, int n1, int n2, double gamma) {
    if (st->empty_count <= 0) return 0.0;
    double best_v = -1e18;
    if (!is_d) {
        for (int i = 0; i < 25; i++) {
            if (st->grid[i] != 0) continue;
            double v = eval_leaf_single(AVG_W, AVG_DR, st, i, n1, 0, 0, gamma);
            if (v > best_v) best_v = v;
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (st->grid[a] == 0 && st->grid[b] == 0) {
                double v1 = eval_leaf_double(AVG_W, AVG_DR, st, a, n1, b, n2, 0, 0, gamma);
                if (v1 > best_v) best_v = v1;
                double v2 = eval_leaf_double(AVG_W, AVG_DR, st, b, n1, a, n2, 0, 0, gamma);
                if (v2 > best_v) best_v = v2;
            }
        }
    }
    return best_v;
}

/* Oracle-1 / Oracle-2 action selector (same V4.1 leaf, exact future pieces known) */
static int select_action_oracle(
    const CState *root, uint64_t game_seed, int turn,
    int is_d, int n1, int n2, int rr_left,
    int foresight_steps, /* 1 or 2 */
    double gamma, int *out_i1, int *out_i2
) {
    CandMove cands[80];
    int nc = 0;
    if (!is_d) {
        for (int i = 0; i < 25; i++) {
            if (root->grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = n1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(root, i, n1, -1, 0, &cm->ns, &cm->delta, NULL);
            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm->ns.grid, cm->ns.empty_count) : 0.0);
        }
    } else {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root->grid[a] == 0 && root->grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = n1; cm1->i2 = b; cm1->n2 = n2;
                c_apply_placement(root, a, n1, b, n2, &cm1->ns, &cm1->delta, NULL);
                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm1->ns.grid, cm1->ns.empty_count) : 0.0);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = n1; cm2->i2 = a; cm2->n2 = n2;
                c_apply_placement(root, b, n1, a, n2, &cm2->ns, &cm2->delta, NULL);
                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(cm2->ns.grid, cm2->ns.empty_count) : 0.0);
            }
        }
    }

    int beam1 = (foresight_steps == 1) ? nc : (nc < 12 ? nc : 12);
    if (beam1 < nc) sort_top_k(cands, nc, beam1);

    int best_k = 0;
    double best_q = -1e18;
    for (int k = 0; k < beam1; k++) {
        CandMove *cm = &cands[k];
        double q;
        if (cm->ns.empty_count <= 0) {
            q = (double)cm->delta;
        } else {
            int d1, p1a, p1b;
            draw_stream_piece(game_seed, turn + 1, 0, has_adj_empty(cm->ns.grid), &d1, &p1a, &p1b);
            if (foresight_steps == 1) {
                q = (double)cm->delta + gamma * best_1ply_known(&cm->ns, d1, p1a, p1b, gamma);
            } else {
                /* 2-step foresight: enumerate top-8 moves at t+1, then exact best 1-ply at t+2 */
                CandMove c2[80];
                int nc2 = 0;
                if (!d1) {
                    for (int i = 0; i < 25; i++) {
                        if (cm->ns.grid[i] != 0) continue;
                        CandMove *m = &c2[nc2++];
                        c_apply_placement(&cm->ns, i, p1a, -1, 0, &m->ns, &m->delta, NULL);
                        m->v = (double)m->delta + (m->ns.empty_count > 0 ? gamma * (double)td_eval_grid(m->ns.grid, m->ns.empty_count) : 0.0);
                    }
                } else {
                    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                        if (cm->ns.grid[a] == 0 && cm->ns.grid[b] == 0) {
                            CandMove *m1 = &c2[nc2++];
                            c_apply_placement(&cm->ns, a, p1a, b, p1b, &m1->ns, &m1->delta, NULL);
                            m1->v = (double)m1->delta + (m1->ns.empty_count > 0 ? gamma * (double)td_eval_grid(m1->ns.grid, m1->ns.empty_count) : 0.0);
                            CandMove *m2 = &c2[nc2++];
                            c_apply_placement(&cm->ns, b, p1a, a, p1b, &m2->ns, &m2->delta, NULL);
                            m2->v = (double)m2->delta + (m2->ns.empty_count > 0 ? gamma * (double)td_eval_grid(m2->ns.grid, m2->ns.empty_count) : 0.0);
                        }
                    }
                }
                int b2 = nc2 < 8 ? nc2 : 8;
                sort_top_k(c2, nc2, b2);
                double best_q2 = -1e18;
                for (int j = 0; j < b2; j++) {
                    double q2;
                    if (c2[j].ns.empty_count <= 0) {
                        q2 = (double)c2[j].delta;
                    } else {
                        int d2, p2a, p2b;
                        draw_stream_piece(game_seed, turn + 2, 0, has_adj_empty(c2[j].ns.grid), &d2, &p2a, &p2b);
                        q2 = (double)c2[j].delta + gamma * best_1ply_known(&c2[j].ns, d2, p2a, p2b, gamma);
                    }
                    if (q2 > best_q2) best_q2 = q2;
                }
                q = (double)cm->delta + gamma * best_q2;
            }
        }
        if (q > best_q) { best_q = q; best_k = k; }
    }

    /* Simple lethal-only reroll for oracle */
    if (rr_left > 0 && cands[best_k].ns.empty_count == 0) return 2;
    *out_i1 = cands[best_k].i1;
    *out_i2 = cands[best_k].i2;
    return is_d ? 1 : 0;
}

typedef struct {
    int empty;
    double phi;
    double outer_hi_phi;
    int largest_emp;
    int n_stars;
    int n_hi;
} StepSnap;

static StepSnap SNAP_BUF[MAX_TURNS_CAP + 4];

static void run_suite(
    const char *label, int n_games, int init_rr,
    int mode, /* 0=baseline_1ply, 1=baseline_2ply(m1), 2=oracle_1step, 3=oracle_2step */
    bool collect_rot_stats
) {
    double sum_score = 0.0, sum_turns = 0.0, sum_blasts = 0.0;
    int cap_hits = 0, deaths = 0;
    long long tot_blasts = 0;
    int *scores = (int *)malloc((size_t)n_games * sizeof(int));

    /* Structural rot buckets for empty in 8..11 */
    /* bucket[emp][0=rotting(rem<=25), 1=healthy(rem>=100)] */
    long long rot_cnt[12][2] = {{0}};
    double rot_phi[12][2] = {{0}};
    double rot_ohi[12][2] = {{0}};
    double rot_lemp[12][2] = {{0}};
    double rot_nstar[12][2] = {{0}};
    double rot_nhi[12][2] = {{0}};
    double rot_drift5[12][2] = {{0}};

    /* Drift by Phi tertile at empty == 9..10 (low Phi < 1500 vs high Phi >= 3000) */
    long long phi_bkt_cnt[3] = {0};
    double phi_bkt_drift5[3] = {0};
    long long phi_bkt_die25[3] = {0};

    clock_t t0 = clock();
    for (int g = 0; g < n_games; g++) {
        uint64_t gseed = 31001ULL + (uint64_t)g;
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int score = 0, blasts = 0, turns = 0;
        int rr = init_rr;
        while (st.empty_count > 0 && turns < MAX_TURNS_CAP) {
            if (collect_rot_stats) {
                StepSnap *sn = &SNAP_BUF[turns];
                sn->empty = st.empty_count;
                compute_structure_metrics(st.grid, &sn->phi, &sn->outer_hi_phi, &sn->largest_emp, &sn->n_stars, &sn->n_hi);
            }
            int attempt = 0;
            while (true) {
                int is_d, n1, n2;
                draw_stream_piece(gseed, turns, attempt, has_adj_empty(st.grid), &is_d, &n1, &n2);
                int i1 = -1, i2 = -1, act = 0;
                if (mode == 0) {
                    act = td_select_action_v31(st.grid, st.tags, st.next_tag, st.empty_count,
                                               is_d, n1, n2, rr, 0, 0.992, 50.0, 80.0, 120.0, 9, &i1, &i2);
                } else if (mode == 1) {
                    act = td_select_action_v31(st.grid, st.tags, st.next_tag, st.empty_count,
                                               is_d, n1, n2, rr, 1, 0.992, 50.0, 80.0, 120.0, 9, &i1, &i2);
                } else if (mode == 2) {
                    act = select_action_oracle(&st, gseed, turns, is_d, n1, n2, rr, 1, 0.992, &i1, &i2);
                } else {
                    act = select_action_oracle(&st, gseed, turns, is_d, n1, n2, rr, 2, 0.992, &i1, &i2);
                }
                if (act == 2 && rr > 0) {
                    rr--;
                    attempt++;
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
        sum_score += score;
        sum_turns += turns;
        sum_blasts += blasts;
        tot_blasts += blasts;
        if (st.empty_count > 0) cap_hits++;
        else deaths++;

        if (collect_rot_stats && st.empty_count == 0) {
            for (int t = 20; t < turns - 5; t++) {
                StepSnap *sn = &SNAP_BUF[t];
                int rem = turns - t;
                double d5 = (double)(SNAP_BUF[t + 5].empty - sn->empty);
                if (sn->empty >= 8 && sn->empty <= 11) {
                    int grp = (rem <= 25) ? 0 : ((rem >= 100) ? 1 : -1);
                    if (grp >= 0) {
                        rot_cnt[sn->empty][grp]++;
                        rot_phi[sn->empty][grp] += sn->phi;
                        rot_ohi[sn->empty][grp] += sn->outer_hi_phi;
                        rot_lemp[sn->empty][grp] += sn->largest_emp;
                        rot_nstar[sn->empty][grp] += sn->n_stars;
                        rot_nhi[sn->empty][grp] += sn->n_hi;
                        rot_drift5[sn->empty][grp] += d5;
                    }
                }
                if (sn->empty == 9 || sn->empty == 10) {
                    int pb = (sn->phi < 1800.0) ? 0 : ((sn->phi < 4000.0) ? 1 : 2);
                    phi_bkt_cnt[pb]++;
                    phi_bkt_drift5[pb] += d5;
                    if (rem <= 25) phi_bkt_die25[pb]++;
                }
            }
        }
    }
    double sec = (double)(clock() - t0) / CLOCKS_PER_SEC;
    for (int i = 0; i < n_games; i++) {
        for (int j = i + 1; j < n_games; j++) {
            if (scores[j] < scores[i]) { int tmp = scores[i]; scores[i] = scores[j]; scores[j] = tmp; }
        }
    }
    double fail_rate = (tot_blasts + deaths > 0) ? 100.0 * (double)deaths / (double)(tot_blasts + deaths) : 0.0;
    printf("%-28s | n=%3d rr=%d | mean=%7.1f | P50=%6d | Max=%6d | turns=%6.1f | cap3500=%2d/%d | cyc_fail=%5.2f%% | %.1fs\n",
           label, n_games, init_rr, sum_score / n_games, scores[n_games / 2], scores[n_games - 1],
           sum_turns / n_games, cap_hits, n_games, fail_rate, sec);
    fflush(stdout);

    if (collect_rot_stats) {
        printf("\n=== STRUCTURAL ROT TEST (Same empty 8..11: Rotting [die<=25t] vs Healthy [surv>=100t]) ===\n");
        printf("  Emp | Group   |     n |   Phi  | OuterHiPhi | LargEmp | Stars | Hi(5+6+★) | E[Δemp_5t]\n");
        for (int e = 8; e <= 11; e++) {
            for (int grp = 0; grp <= 1; grp++) {
                long long c = rot_cnt[e][grp];
                if (c == 0) continue;
                printf("   %2d | %-7s | %5lld | %6.0f | %10.0f | %7.2f | %5.2f | %9.2f | %+9.2f\n",
                       e, grp == 0 ? "ROTTING" : "HEALTHY", c,
                       rot_phi[e][grp] / c, rot_ohi[e][grp] / c,
                       rot_lemp[e][grp] / c, rot_nstar[e][grp] / c, rot_nhi[e][grp] / c,
                       rot_drift5[e][grp] / c);
            }
        }
        printf("\n=== POTENTIAL LEDGER M7 CHECK (Controlling empty in {9,10} ONLY!) ===\n");
        const char *pnames[3] = {"Low Phi  (<1800)", "Mid Phi  (1800..4000)", "High Phi (>=4000)"};
        for (int pb = 0; pb < 3; pb++) {
            long long c = phi_bkt_cnt[pb];
            if (c == 0) continue;
            printf("  %-22s | n=%5lld | E[Δemp_5t]=%+6.2f | P(die<=25t)=%5.2f%%\n",
                   pnames[pb], c, phi_bkt_drift5[pb] / c, 100.0 * (double)phi_bkt_die25[pb] / (double)c);
        }
        printf("\n");
    }
    free(scores);
}

int main(void) {
    td_init_tables();
    const char *mpath = "learned_leaf_exp/v4_train/models/e024_distill/V41_Champ_merged_init.bin";
    if (td_load_weights(mpath) != 0) {
        fprintf(stderr, "Failed to load %s\n", mpath);
        return 1;
    }
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);

    printf("=== PART A: ZERO-REROLL STEADY-STATE QUEUE & FORESIGHT CEILING (CRN seeds 31001+) ===\n");
    run_suite("Baseline_1ply_0rr",   100, 0, 0, false);
    run_suite("Baseline_2ply_0rr",   100, 0, 1, true);
    run_suite("Oracle_1step_0rr",    100, 0, 2, false);
    run_suite("Oracle_2step_0rr",     50, 0, 3, false);

    printf("\n=== PART B: STANDARD 3-REROLL FORESIGHT CEILING (CRN seeds 31001+) ===\n");
    run_suite("Baseline_2ply_3rr",   100, 3, 1, false);
    run_suite("Oracle_1step_3rr",    100, 3, 2, false);
    run_suite("Oracle_2step_3rr",     50, 3, 3, false);
    return 0;
}
