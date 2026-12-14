/*
 * E-023: Rollback Counterfactual Rot-Origin Scanner (Pure C)
 * Plays games on fresh seeds using V4.1 Champion (Mode 2), then rolls back
 * k in {3, 6, 10, 15, 20, 25, 30, 40, 50} turns before death and runs paired
 * Common-Random-Number (CRN) branch rollouts on every unique legal placement.
 *
 * Zero modifications to engine/, v3_multistage/, v3_1_opt/, or td_v4_2.c.
 */

#include "td_v4_2.c"

static void rng_seed_local(RngState *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rng_next_local(RngState *r) {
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

static inline int rng_int_local(RngState *r, int bound) {
    return (int)(rng_next_local(r) % (uint64_t)bound);
}

static inline bool has_adj_empty_local(const int8_t *grid) {
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (grid[ADJ_EDGES[e][0]] == 0 && grid[ADJ_EDGES[e][1]] == 0) return true;
    }
    return false;
}

static inline void draw_piece_local(RngState *rng, bool open_board, int *is_double, int *n1, int *n2) {
    if (!open_board || rng_int_local(rng, 3) == 0) {
        *is_double = 0;
        *n1 = rng_int_local(rng, 6) + 1;
        *n2 = 0;
    } else {
        *is_double = 1;
        int a = rng_int_local(rng, 6) + 1;
        int b = rng_int_local(rng, 5) + 1;
        if (b >= a) b++;
        if (a > b) { int t = a; a = b; b = t; }
        *n1 = a;
        *n2 = b;
    }
}

typedef struct {
    CState st;
    int rr_left;
    int is_double;
    int n1;
    int n2;
    int played_act; /* 0=single, 1=double, 2=reroll */
    int played_i1;
    int played_i2;
    int score_before;
    int blasts_before;
} TurnRec;

#define MAX_REC 4000
static TurnRec HIST[MAX_REC];

/* Fast 1-ply rollout from post-placement state `start` for up to `horizon` turns */
static void rollout_1ply(
    const CState *start, int rr_init, uint64_t crn_seed, int horizon, double gamma,
    int *out_turns, int *out_score
) {
    if (start->empty_count <= 0) {
        *out_turns = 0;
        *out_score = 0;
        return;
    }
    RngState rng;
    rng_seed_local(&rng, crn_seed);
    CState st = *start;
    int rr_left = rr_init;
    int turns = 0;
    int score = 0;

    while (st.empty_count > 0 && turns < horizon) {
        bool open_b = has_adj_empty_local(st.grid);
        int is_d, n1, n2;
        draw_piece_local(&rng, open_b, &is_d, &n1, &n2);

        int turn_rr = 0;
        while (true) {
            double best_v = -1e18;
            int best_i1 = -1, best_i2 = -1;
            int best_empty = 0;
            CState best_ns;
            int best_delta = 0;

            if (!is_d) {
                for (int i = 0; i < 25; i++) {
                    if (st.grid[i] != 0) continue;
                    double v = eval_leaf_single(AVG_W, AVG_DR, &st, i, n1, rr_left, 0, gamma);
                    if (v > best_v) {
                        best_v = v;
                        best_i1 = i;
                        best_i2 = -1;
                    }
                }
                c_apply_placement(&st, best_i1, n1, -1, 0, &best_ns, &best_delta, NULL);
                best_empty = best_ns.empty_count;
            } else {
                for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                    int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                    if (st.grid[a] == 0 && st.grid[b] == 0) {
                        double v1 = eval_leaf_double(AVG_W, AVG_DR, &st, a, n1, b, n2, rr_left, 0, gamma);
                        if (v1 > best_v) { best_v = v1; best_i1 = a; best_i2 = b; }
                        double v2 = eval_leaf_double(AVG_W, AVG_DR, &st, b, n1, a, n2, rr_left, 0, gamma);
                        if (v2 > best_v) { best_v = v2; best_i1 = b; best_i2 = a; }
                    }
                }
                c_apply_placement(&st, best_i1, n1, best_i2, n2, &best_ns, &best_delta, NULL);
                best_empty = best_ns.empty_count;
            }

            if (best_empty == 0 && rr_left > 0 && turn_rr < 3) {
                rr_left--;
                turn_rr++;
                draw_piece_local(&rng, open_b, &is_d, &n1, &n2);
                continue;
            }

            st = best_ns;
            score += best_delta;
            turns++;
            break;
        }
    }
    *out_turns = turns;
    *out_score = score;
}

typedef struct {
    CState ns;
    int delta;
    int i1, i2;
    double eval_1ply;
    double surv30;
    double surv60;
    double mean_turns;
    double mean_score;
} BranchStat;

static void print_grid_json(FILE *fp, const int8_t g[25]) {
    fputc('[', fp);
    for (int i = 0; i < 25; i++) {
        if (i) fputc(',', fp);
        fprintf(fp, "%d", (int)g[i]);
    }
    fputc(']', fp);
}

int main(int argc, char **argv) {
    int seed_start = 500001;
    int seed_end = 500010;
    int search_mode = 2;
    int n_rollouts = 24;
    int horizon = 60;
    double gamma = 0.992;
    const char *out_path = "rot_scan.jsonl";
    const char *models[MAX_ENSEMBLE];
    double scales[MAX_ENSEMBLE] = {1.0, 1.0, 1.0, 1.0};
    int n_models = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-end") == 0 && i + 1 < argc) seed_end = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) search_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rollouts") == 0 && i + 1 < argc) n_rollouts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--horizon") == 0 && i + 1 < argc) horizon = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = atof(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 2 < argc && n_models < MAX_ENSEMBLE) {
            models[n_models] = argv[++i];
            scales[n_models] = atof(argv[++i]);
            n_models++;
        }
    }

    if (n_models == 0) {
        fprintf(stderr, "Must pass at least one --model <path> <scale>\n");
        return 1;
    }

    td_init_tables();
    for (int m = 0; m < n_models; m++) {
        if (td_load_weights_slot(models[m], m) != 0) {
            fprintf(stderr, "Failed to load model %s\n", models[m]);
            return 1;
        }
    }
    td_set_ensemble_count(n_models);
    for (int m = 0; m < n_models; m++) td_set_slot_scale(m, scales[m]);

    FILE *fp = fopen(out_path, "w");
    if (!fp) {
        fprintf(stderr, "Failed to open output %s\n", out_path);
        return 1;
    }

    const int offsets[] = {3, 6, 10, 15, 20, 25, 30, 40, 50};
    const int n_offsets = (int)(sizeof(offsets) / sizeof(offsets[0]));

    for (int seed = seed_start; seed <= seed_end; seed++) {
        RngState rng;
        rng_seed_local(&rng, (uint64_t)seed * 1000003ULL + 7ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int score = 0, blasts = 0, turns = 0, rr_left = 3;
        int n_rec = 0;

        while (st.empty_count > 0 && turns < MAX_REC - 1) {
            int is_d, n1, n2;
            draw_piece_local(&rng, has_adj_empty_local(st.grid), &is_d, &n1, &n2);
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr_left, search_mode, gamma,
                    50.0, 80.0, 120.0, 9, &i1, &i2
                );
                if (act == 2 && rr_left > 0) {
                    rr_left--;
                    draw_piece_local(&rng, has_adj_empty_local(st.grid), &is_d, &n1, &n2);
                    continue;
                }
                if (n_rec < MAX_REC) {
                    TurnRec *rec = &HIST[n_rec++];
                    rec->st = st;
                    rec->rr_left = rr_left;
                    rec->is_double = is_d;
                    rec->n1 = n1;
                    rec->n2 = n2;
                    rec->played_act = act;
                    rec->played_i1 = i1;
                    rec->played_i2 = i2;
                    rec->score_before = score;
                    rec->blasts_before = blasts;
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

        if (turns < 35) continue;

        /* Rollback counterfactual scan at offsets before death */
        for (int oi = 0; oi < n_offsets; oi++) {
            int k = offsets[oi];
            int t_idx = turns - k;
            if (t_idx < 8 || t_idx >= n_rec) continue;
            const TurnRec *rec = &HIST[t_idx];

            BranchStat br[80];
            int nb = 0;
            int played_bi = -1;

            if (!rec->is_double) {
                for (int i = 0; i < 25; i++) {
                    if (rec->st.grid[i] != 0) continue;
                    CState ns;
                    int delta = 0;
                    c_apply_placement(&rec->st, i, rec->n1, -1, 0, &ns, &delta, NULL);
                    bool is_played = (i == rec->played_i1);
                    int dup_idx = -1;
                    for (int j = 0; j < nb; j++) {
                        if (br[j].delta == delta && memcmp(br[j].ns.grid, ns.grid, 25) == 0) {
                            dup_idx = j;
                            break;
                        }
                    }
                    if (dup_idx >= 0) {
                        if (is_played) played_bi = dup_idx;
                        continue;
                    }
                    BranchStat *b = &br[nb];
                    b->ns = ns;
                    b->delta = delta;
                    b->i1 = i; b->i2 = -1;
                    b->eval_1ply = (double)delta + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, rec->rr_left, 0) : 0.0);
                    if (is_played) played_bi = nb;
                    nb++;
                }
            } else {
                for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                    int a = ADJ_EDGES[e][0], b_cell = ADJ_EDGES[e][1];
                    if (rec->st.grid[a] == 0 && rec->st.grid[b_cell] == 0) {
                        int pairs[2][2] = {{a, b_cell}, {b_cell, a}};
                        for (int p = 0; p < 2; p++) {
                            int i1 = pairs[p][0], i2 = pairs[p][1];
                            CState ns;
                            int delta = 0;
                            c_apply_placement(&rec->st, i1, rec->n1, i2, rec->n2, &ns, &delta, NULL);
                            bool is_played = (i1 == rec->played_i1 && i2 == rec->played_i2);
                            int dup_idx = -1;
                            for (int j = 0; j < nb; j++) {
                                if (br[j].delta == delta && memcmp(br[j].ns.grid, ns.grid, 25) == 0) {
                                    dup_idx = j;
                                    break;
                                }
                            }
                            if (dup_idx >= 0) {
                                if (is_played) played_bi = dup_idx;
                                continue;
                            }
                            BranchStat *bs = &br[nb];
                            bs->ns = ns;
                            bs->delta = delta;
                            bs->i1 = i1; bs->i2 = i2;
                            bs->eval_1ply = (double)delta + (ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, ns.grid, ns.empty_count, rec->rr_left, 0) : 0.0);
                            if (is_played) played_bi = nb;
                            nb++;
                        }
                    }
                }
            }

            if (nb < 2 || played_bi < 0) continue;

            uint64_t crn_base = ((uint64_t)seed << 24) ^ ((uint64_t)t_idx << 8) ^ 0x9e3779b97f4a7c15ULL;
            for (int bi = 0; bi < nb; bi++) {
                int s30 = 0, s60 = 0;
                double sum_t = 0.0, sum_sc = 0.0;
                for (int r = 0; r < n_rollouts; r++) {
                    int rt = 0, rsc = 0;
                    rollout_1ply(&br[bi].ns, rec->rr_left, crn_base + (uint64_t)r * 1315423911ULL, horizon, gamma, &rt, &rsc);
                    if (rt >= 30) s30++;
                    if (rt >= horizon) s60++;
                    sum_t += (double)rt;
                    sum_sc += (double)(br[bi].delta + rsc);
                }
                br[bi].surv30 = (double)s30 / (double)n_rollouts;
                br[bi].surv60 = (double)s60 / (double)n_rollouts;
                br[bi].mean_turns = sum_t / (double)n_rollouts;
                br[bi].mean_score = sum_sc / (double)n_rollouts;
            }

            int best_bi = 0, worst_bi = 0;
            double turns_arr[80];
            for (int bi = 0; bi < nb; bi++) {
                turns_arr[bi] = br[bi].mean_turns;
                if (br[bi].mean_turns > br[best_bi].mean_turns ||
                    (br[bi].mean_turns == br[best_bi].mean_turns && br[bi].mean_score > br[best_bi].mean_score)) {
                    best_bi = bi;
                }
                if (br[bi].mean_turns < br[worst_bi].mean_turns) worst_bi = bi;
            }
            for (int i = 0; i < nb; i++) {
                for (int j = i + 1; j < nb; j++) {
                    if (turns_arr[j] < turns_arr[i]) {
                        double tmp = turns_arr[i]; turns_arr[i] = turns_arr[j]; turns_arr[j] = tmp;
                    }
                }
            }
            double med_turns = turns_arr[nb / 2];

            const BranchStat *bp = &br[played_bi];
            const BranchStat *bb = &br[best_bi];
            const BranchStat *bw = &br[worst_bi];

            fprintf(fp,
                "{\"seed\":%d,\"death_turn\":%d,\"final_score\":%d,\"k\":%d,\"turn\":%d,"
                "\"empty\":%d,\"rr_left\":%d,\"is_double\":%d,\"n1\":%d,\"n2\":%d,\"n_cands\":%d,"
                "\"played_surv30\":%.4f,\"played_surv60\":%.4f,\"played_turns\":%.2f,\"played_score\":%.1f,\"played_eval\":%.2f,"
                "\"best_surv30\":%.4f,\"best_surv60\":%.4f,\"best_turns\":%.2f,\"best_score\":%.1f,\"best_eval\":%.2f,"
                "\"worst_surv30\":%.4f,\"worst_turns\":%.2f,\"med_turns\":%.2f,"
                "\"spread_surv30\":%.4f,\"regret_surv30\":%.4f,\"regret_turns\":%.2f,\"regret_score\":%.1f,"
                "\"grid_before\":",
                seed, turns, score, k, t_idx,
                rec->st.empty_count, rec->rr_left, rec->is_double, rec->n1, rec->n2, nb,
                bp->surv30, bp->surv60, bp->mean_turns, bp->mean_score, bp->eval_1ply,
                bb->surv30, bb->surv60, bb->mean_turns, bb->mean_score, bb->eval_1ply,
                bw->surv30, bw->mean_turns, med_turns,
                bb->surv30 - bw->surv30, bb->surv30 - bp->surv30, bb->mean_turns - bp->mean_turns, bb->mean_score - bp->mean_score
            );
            print_grid_json(fp, rec->st.grid);
            fprintf(fp, ",\"grid_played\":");
            print_grid_json(fp, bp->ns.grid);
            fprintf(fp, ",\"grid_best\":");
            print_grid_json(fp, bb->ns.grid);
            fprintf(fp, "}\n");
        }
        fflush(fp);
    }

    fclose(fp);
    return 0;
}
