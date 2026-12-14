/*
 * E-030 Part 1: V4.1-Champion Cycle-Blast Renewal Dataset & Shared Pool Harvester (Pure C)
 *
 * Plays deterministic Mode 2 games with the locked V4.1 Champion (merged init),
 * records every state with exact Single-Cycle Renewal ground truth:
 *   - blast_before_death (1 if a star blast occurs before game over, 0 if died first)
 *   - turns_to_event (turns until that blast or death)
 *   - post_blast_empty (empty cells immediately after that blast, 0 if died)
 *   - v_leaf (champion static leaf value) and f_q2 (2-ply chance value F(s) for E-021)
 *   - E-021 / socket_probe features: socket_n, socket_feed, cov_chain_num, star_blast_ready, open_same_pairs
 *
 * Optionally writes a shared-pool JSONL (compatible with v4_eval/SHARED_SAMPLING_PLAN.md)
 * for the probe split (31141..31200).
 */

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

static int count_adj_empty_pairs(const int8_t *g) {
    int c = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (g[ADJ_EDGES[e][0]] == 0 && g[ADJ_EDGES[e][1]] == 0) c++;
    }
    return c;
}

static void extract_socket_features(const int8_t *g, int *out_sock_n, int *out_sock_feed) {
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
            /* socket_feed: empty socket adjacent to >=2 sixes or adjacent to a 6-pair */
            if (n6 >= 2) {
                sock_feed++;
            } else if (n6 == 1) {
                bool has_6pair = false;
                for (int k = 0; k < nlen; k++) {
                    int nb = NB4[i][k];
                    if (g[nb] == 6 && has_same_neighbor(g, nb, 6)) {
                        has_6pair = true;
                        break;
                    }
                }
                if (has_6pair) sock_feed++;
            }
        }
    }
    *out_sock_n = sock_n;
    *out_sock_feed = sock_feed;
}

typedef struct {
    CState st;
    int turn;
    int rr_left;
    int is_d, n1, n2;
    int blasted_on_step;
    int post_empty_after_step;
    int v_computed;
    float v_leaf;
    float f_q2;
} TurnSnap;

static TurnSnap SNAPS[3600];

static void write_pool_row(FILE *pfp, const char *flag, int seed, const TurnSnap *sn, int final_score, int final_turns, int blasts) {
    if (!pfp) return;
    int n_stars = 0;
    for (int i = 0; i < 25; i++) if (sn->st.grid[i] == STAR_NUM) n_stars++;
    int adj_e = count_adj_empty_pairs(sn->st.grid);
    fprintf(pfp, "{\"state_id\":\"tune-%d-%d\",\"flag\":\"%s\",\"source\":{\"split\":\"tune\",\"seed\":%d,\"turn\":%d,\"policy\":\"V41_Champ_Mode2\"},"
                 "\"board\":{\"grid\":[",
            seed, sn->turn, flag, seed, sn->turn);
    for (int i = 0; i < 25; i++) fprintf(pfp, "%s%d", i ? "," : "", (int)sn->st.grid[i]);
    fprintf(pfp, "],\"tags\":[");
    for (int i = 0; i < 25; i++) fprintf(pfp, "%s%d", i ? "," : "", (int)sn->st.tags[i]);
    fprintf(pfp, "],\"next_tag\":%d},\"piece\":{\"kind\":\"%s\",\"num1\":%d,\"num2\":%s",
            (int)sn->st.next_tag, sn->is_d ? "double" : "single", sn->n1, sn->is_d ? "" : "null");
    if (sn->is_d) fprintf(pfp, "%d", sn->n2);
    fprintf(pfp, "},\"visible\":{\"empty\":%d,\"stars\":%d,\"adj_empty\":%d,\"rerolls_left\":%d},"
                 "\"outcome\":{\"final_score\":%d,\"final_turns\":%d,\"blasts\":%d}}\n",
            sn->st.empty_count, n_stars, adj_e, sn->rr_left, final_score, final_turns, blasts);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *out_bin = NULL;
    const char *out_pool = NULL;
    int seed_start = 31001;
    int n_games = 20;
    int search_mode = 2;
    double gamma = 0.992;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--out-bin") == 0 && i + 1 < argc) out_bin = argv[++i];
        else if (strcmp(argv[i], "--out-pool") == 0 && i + 1 < argc) out_pool = argv[++i];
        else if (strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = atoi(argv[++i]);
        else if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) n_games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) search_mode = atoi(argv[++i]);
    }
    if (!model_path || !out_bin) {
        fprintf(stderr, "Usage: %s --model <bin> --out-bin <bin> [--out-pool <jsonl>] --seed-start <int> --games <int>\n", argv[0]);
        return 1;
    }

    td_init_tables();
    if (td_load_weights(model_path) != 0) {
        fprintf(stderr, "Failed to load model %s\n", model_path);
        return 1;
    }

    FILE *bfp = fopen(out_bin, "wb");
    if (!bfp) { fprintf(stderr, "Cannot open %s\n", out_bin); return 1; }
    FILE *pfp = out_pool ? fopen(out_pool, "w") : NULL;

    long long total_recs = 0;
    double sum_score = 0.0;

    for (int g = 0; g < n_games; g++) {
        int seed = seed_start + g;
        RngState rng;
        rng_seed(&rng, (uint64_t)seed * 1000003ULL + 17ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int rr_left = 3, score = 0, blasts = 0, turns = 0;
        int n_snaps = 0;

        while (st.empty_count > 0 && turns < 3500) {
            int is_d, n1, n2;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr_left, search_mode, gamma,
                    50.0, 80.0, 120.0, 9, &i1, &i2
                );
                if (act == 2 && rr_left > 0) {
                    rr_left--;
                    draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
                    continue;
                }
                TurnSnap *sn = &SNAPS[n_snaps++];
                sn->st = st;
                sn->turn = turns;
                sn->rr_left = rr_left;
                sn->is_d = is_d; sn->n1 = n1; sn->n2 = n2;
                sn->v_computed = 0;

                CState ns;
                int delta = 0, bl = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
                sn->blasted_on_step = (bl > 0) ? 1 : 0;
                sn->post_empty_after_step = ns.empty_count;
                st = ns;
                score += delta;
                blasts += bl;
                turns++;
                break;
            }
        }
        sum_score += score;

        /* Backward pass: exact Single-Cycle Renewal labels (next blast vs death) */
        int next_blast_t = -1;
        int next_blast_emp = 0;
        for (int t = n_snaps - 1; t >= 0; t--) {
            if (SNAPS[t].blasted_on_step) {
                next_blast_t = t;
                next_blast_emp = SNAPS[t].post_empty_after_step;
            }
            /* Save states with empty <= 14 (covers open-to-rot transition and all crises) */
            if (SNAPS[t].st.empty_count <= 14 && t >= 10) {
                /* Subsample very abundant safe states (empty >= 12 & alive) by 1/3 to keep dataset compact and balanced */
                bool is_death_cycle = (next_blast_t < 0);
                if (!is_death_cycle && SNAPS[t].st.empty_count >= 12 && ((t + seed) % 3 != 0)) continue;

                CycleRec rec;
                memset(&rec, 0, sizeof(rec));
                rec.seed = seed;
                rec.turn = SNAPS[t].turn;
                rec.empty = SNAPS[t].st.empty_count;
                rec.adj_empty = count_adj_empty_pairs(SNAPS[t].st.grid);
                int ns = 0;
                for (int i = 0; i < 25; i++) if (SNAPS[t].st.grid[i] == STAR_NUM) ns++;
                rec.n_stars = ns;
                rec.rerolls_left = SNAPS[t].rr_left;
                rec.blast_before_death = is_death_cycle ? 0 : 1;
                rec.turns_to_event = is_death_cycle ? (n_snaps - t) : (next_blast_t - t + 1);
                rec.post_blast_empty = is_death_cycle ? 0 : next_blast_emp;
                extract_socket_features(SNAPS[t].st.grid, &rec.socket_n, &rec.socket_feed);
                int op = 0, cn = 0, ca = 0, sr = 0;
                extract_v6_signals(SNAPS[t].st.grid, &op, &cn, &ca, &sr);
                rec.open_same_pairs = op;
                rec.cov_chain_num = cn;
                rec.star_blast_ready = sr;
                rec.v_leaf = eval_board_and_r_from_buf(AVG_W, AVG_DR, SNAPS[t].st.grid, rec.empty, 0, 0);
                /* Compute exact 1-ply expected value F(s) = E_piece[max_a Q(s,piece,a)] for E-021 */
                rec.f_q2 = (float)td_chance_node_buf(AVG_W, AVG_DR, &SNAPS[t].st, 0, 0, 1, 2, gamma);
                memcpy(rec.grid, SNAPS[t].st.grid, 25);

                fwrite(&rec, sizeof(CycleRec), 1, bfp);
                total_recs++;
            }
        }

        /* Export shared-pool triggers for probe split */
        if (pfp && n_snaps > 15) {
            bool got_crisis = false, got_stop = false, got_preblast = false, got_flip = false;
            int first_blast_t = -1;
            for (int t = 0; t < n_snaps; t++) {
                if (SNAPS[t].blasted_on_step) { first_blast_t = t; break; }
            }
            for (int t = 10; t < n_snaps; t++) {
                if (!got_crisis && SNAPS[t].st.empty_count <= 6 && SNAPS[t].rr_left > 0) {
                    write_pool_row(pfp, "crisis", seed, &SNAPS[t], score, turns, blasts);
                    got_crisis = true;
                }
                if (!got_stop && SNAPS[t].st.empty_count >= 4 && SNAPS[t].st.empty_count <= 6 && SNAPS[t - 1].st.empty_count > 6) {
                    write_pool_row(pfp, "stop", seed, &SNAPS[t], score, turns, blasts);
                    got_stop = true;
                }
                if (!got_flip && SNAPS[t].is_d && SNAPS[t].st.empty_count <= 9) {
                    write_pool_row(pfp, "flip", seed, &SNAPS[t], score, turns, blasts);
                    got_flip = true;
                }
            }
            if (!got_preblast && first_blast_t >= 8) {
                write_pool_row(pfp, "pre_blast", seed, &SNAPS[first_blast_t - 8], score, turns, blasts);
                got_preblast = true;
            }
            if (n_snaps >= 12) {
                int pd = n_snaps - 8;
                int ns = 0;
                for (int i = 0; i < 25; i++) if (SNAPS[pd].st.grid[i] == STAR_NUM) ns++;
                if (ns >= 2) write_pool_row(pfp, "pre_death", seed, &SNAPS[pd], score, turns, blasts);
            }
        }
    }

    fclose(bfp);
    if (pfp) fclose(pfp);
    printf("HARVEST_DONE seeds=%d..%d games=%d mean_score=%.1f recs=%lld out=%s\n",
           seed_start, seed_start + n_games - 1, n_games, sum_score / n_games, total_recs, out_bin);
    return 0;
}
