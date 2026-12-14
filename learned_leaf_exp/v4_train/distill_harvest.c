/*
 * E-024 Phase 1: Rot-Zone Deep-Search Teacher Harvester (Pure C)
 * Plays Mode 2 games with V4.1 Champion on fresh seeds (600001..600120),
 * harvests stratified contrastive afterstate pairs (heavily focused on the
 * empty=6..12 rot-inflection zone, plus tight & open anchors), and labels each
 * afterstate with deep expectimax teacher targets:
 *   - empty <= 7  : depth=3, beam=2 (4-ply lookahead from afterstate!)
 *   - empty 8..12 : depth=2, beam=4 (3-ply lookahead from afterstate!)
 *   - empty >= 13 : depth=1, beam=2 (2-ply lookahead anchor)
 */

#include "td_v4_2.c"

static void rng_seed_h(RngState *r, uint64_t seed) {
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&seed);
}

static inline uint64_t rng_next_h(RngState *r) {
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

static inline int rng_int_h(RngState *r, int bound) {
    return (int)(rng_next_h(r) % (uint64_t)bound);
}

static inline bool has_adj_empty_h(const int8_t *grid) {
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (grid[ADJ_EDGES[e][0]] == 0 && grid[ADJ_EDGES[e][1]] == 0) return true;
    }
    return false;
}

static inline void draw_piece_h(RngState *rng, bool open_board, int *is_double, int *n1, int *n2) {
    if (!open_board || rng_int_h(rng, 3) == 0) {
        *is_double = 0;
        *n1 = rng_int_h(rng, 6) + 1;
        *n2 = 0;
    } else {
        *is_double = 1;
        int a = rng_int_h(rng, 6) + 1;
        int b = rng_int_h(rng, 5) + 1;
        if (b >= a) b++;
        if (a > b) { int t = a; a = b; b = t; }
        *n1 = a;
        *n2 = b;
    }
}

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

static double eval_teacher_afterstate(const CState *ns, double gamma, int *out_depth) {
    if (ns->empty_count <= 0) {
        *out_depth = 0;
        return 0.0;
    }
    if (ns->empty_count <= 7) {
        *out_depth = 3;
        return td_chance_node_buf(AVG_W, AVG_DR, ns, 0, 0, 3, 2, gamma);
    } else if (ns->empty_count <= 12) {
        *out_depth = 2;
        return td_chance_node_buf(AVG_W, AVG_DR, ns, 0, 0, 2, 4, gamma);
    } else {
        *out_depth = 1;
        return td_chance_node_buf(AVG_W, AVG_DR, ns, 0, 0, 1, 2, gamma);
    }
}

int main(int argc, char **argv) {
    int seed_start = 600001;
    int seed_end = 600015;
    double gamma = 0.992;
    const char *out_path = "teacher_part.bin";
    const char *save_init_path = NULL;
    const char *models[MAX_ENSEMBLE];
    double scales[MAX_ENSEMBLE] = {1.0, 1.0, 1.0, 1.0};
    int n_models = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed-end") == 0 && i + 1 < argc) seed_end = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = atof(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--save-init") == 0 && i + 1 < argc) save_init_path = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 2 < argc && n_models < MAX_ENSEMBLE) {
            models[n_models] = argv[++i];
            scales[n_models] = atof(argv[++i]);
            n_models++;
        }
    }

    if (n_models == 0) {
        fprintf(stderr, "Must pass --model <path> <scale>\n");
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

    if (save_init_path) {
        int rc = save_weights_buf(save_init_path, AVG_W, AVG_DR, (float)gamma, 0, 0, MODEL_FEAT_MODE);
        if (rc != 0) {
            fprintf(stderr, "Failed to save merged init weights to %s\n", save_init_path);
            return 1;
        }
        printf("Saved merged Champion weights to %s (feat_mode=%d)\n", save_init_path, MODEL_FEAT_MODE);
        if (seed_start > seed_end) return 0;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", out_path);
        return 1;
    }

    int next_pair_id = (seed_start - 600000) * 10000;
    long n_written = 0;
    long n_rot = 0, n_tight = 0, n_open = 0;

    for (int seed = seed_start; seed <= seed_end; seed++) {
        RngState rng;
        rng_seed_h(&rng, (uint64_t)seed * 1000003ULL + 19ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;

        int turns = 0, rr_left = 3;
        while (st.empty_count > 0 && turns < 2000) {
            int is_d, n1, n2;
            draw_piece_h(&rng, has_adj_empty_h(st.grid), &is_d, &n1, &n2);
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr_left, 2, gamma,
                    50.0, 80.0, 120.0, 9, &i1, &i2
                );
                if (act == 2 && rr_left > 0) {
                    rr_left--;
                    draw_piece_h(&rng, has_adj_empty_h(st.grid), &is_d, &n1, &n2);
                    continue;
                }

                /* Stratified sampling: heavy on rot-inflection zone (6..12), anchored on tight & open */
                bool sample_turn = false;
                int ec = st.empty_count;
                if (ec >= 6 && ec <= 12) sample_turn = (turns % 4 == 0);
                else if (ec >= 2 && ec <= 5) sample_turn = (turns % 5 == 0);
                else if (ec >= 13 && ec <= 20) sample_turn = (turns % 14 == 0);

                if (sample_turn && turns >= 8) {
                    CandMove cands[80];
                    int nc = 0;
                    if (!is_d) {
                        for (int i = 0; i < 25; i++) {
                            if (st.grid[i] != 0) continue;
                            CandMove *cm = &cands[nc++];
                            c_apply_placement(&st, i, n1, -1, 0, &cm->ns, &cm->delta, NULL);
                            cm->v = (double)cm->delta + (cm->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm->ns.grid, cm->ns.empty_count, 0, 0) : 0.0);
                        }
                    } else {
                        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
                            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
                            if (st.grid[a] == 0 && st.grid[b] == 0) {
                                CandMove *cm1 = &cands[nc++];
                                c_apply_placement(&st, a, n1, b, n2, &cm1->ns, &cm1->delta, NULL);
                                cm1->v = (double)cm1->delta + (cm1->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm1->ns.grid, cm1->ns.empty_count, 0, 0) : 0.0);

                                CandMove *cm2 = &cands[nc++];
                                c_apply_placement(&st, b, n1, a, n2, &cm2->ns, &cm2->delta, NULL);
                                cm2->v = (double)cm2->delta + (cm2->ns.empty_count > 0 ? gamma * (double)eval_board_and_r_from_buf(AVG_W, AVG_DR, cm2->ns.grid, cm2->ns.empty_count, 0, 0) : 0.0);
                            }
                        }
                    }
                    int topk = (nc < 6) ? nc : 6;
                    sort_top_k(cands, nc, topk);

                    /* Pick up to 2 distinct non-terminal top candidates for contrastive pair */
                    int picked[2];
                    int n_pick = 0;
                    for (int k = 0; k < topk && n_pick < 2; k++) {
                        if (cands[k].ns.empty_count <= 0) continue;
                        bool dup = false;
                        for (int j = 0; j < n_pick; j++) {
                            if (memcmp(cands[k].ns.grid, cands[picked[j]].ns.grid, 25) == 0) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) picked[n_pick++] = k;
                    }

                    int pid = next_pair_id++;
                    for (int j = 0; j < n_pick; j++) {
                        const CState *ns = &cands[picked[j]].ns;
                        int d_used = 0;
                        double vt = eval_teacher_afterstate(ns, gamma, &d_used);
                        float vi = eval_board_and_r_from_buf(AVG_W, AVG_DR, ns->grid, ns->empty_count, 0, 0);
                        TeacherRec tr;
                        memset(&tr, 0, sizeof(tr));
                        tr.seed = seed;
                        tr.pair_id = pid;
                        tr.empty = ns->empty_count;
                        tr.depth = d_used;
                        tr.v_init = vi;
                        tr.v_teacher = (float)vt;
                        memcpy(tr.grid, ns->grid, 25);
                        fwrite(&tr, sizeof(tr), 1, fp);
                        n_written++;
                        if (ns->empty_count <= 5) n_tight++;
                        else if (ns->empty_count <= 12) n_rot++;
                        else n_open++;
                    }
                }

                CState ns;
                int delta = 0, bl = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, &bl);
                st = ns;
                turns++;
                break;
            }
        }
    }

    fclose(fp);
    printf("Harvested %ld states (tight=%ld, rot6..12=%ld, open=%ld) for seeds %d..%d -> %s\n",
           n_written, n_tight, n_rot, n_open, seed_start, seed_end, out_path);
    return 0;
}
