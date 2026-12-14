/*
 * E-043 Pure-C Multi-Process Descent Simulator & CRN Paired Evaluator
 *
 * Drop-in high-speed replacement for v4_eval/descent_sim.py (50-150x faster):
 *   - Uses td_v4_2.c bit-exact physics, chance outcomes, V4.1/V3.1/custom models
 *   - Fork-based multi-core parallelism (private TT per worker, zero lock contention)
 *   - 100% compatible JSONL schema with v4_eval/descent_dataset.py (entries & episodes)
 *   - Optional binary ReplayStart export (--replay-bank-out) directly readable by
 *     td_train_v4_2 --replay-bank for pure-C Escape-TD fine-tuning
 *
 * Compile:
 *   clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function \
 *     -o learned_leaf_exp/v4_train/e043_descent_sim \
 *     learned_leaf_exp/v4_train/e043_descent_sim.c -lm
 *
 * Usage:
 *   # Collect entries from fresh seeds + replay with V4.1 Mode 2 (8 workers):
 *   ./learned_leaf_exp/v4_train/e043_descent_sim \
 *     --policy v41 --games 40 --seed0 700001 --entry-mode 2 --cont-mode 2 \
 *     --reps 16 --workers 8 \
 *     --entries-out /tmp/e043_entries.jsonl --out /tmp/e043_v41_m2.jsonl
 *
 *   # Paired CRN replay of a custom candidate model on the exact same entries:
 *   ./learned_leaf_exp/v4_train/e043_descent_sim \
 *     --model path/to/cand.bin --entries-in /tmp/e043_entries.jsonl \
 *     --cont-mode 2 --reps 16 --workers 8 --out /tmp/e043_cand_m2.jsonl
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

static const char *V31_MODEL_PATHS[4] = {
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T1_V3_A2_g99_l70_2ply120k_final.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T2_V3_B2_g995_l70_2ply120k_best.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T3_V3_C1_g99_l75_2ply120k_final.bin",
    "learned_leaf_exp/v3_multistage/champion_weights/S2_T4_V3_C2_g99_l75_2ply120k_best.bin"
};

typedef struct {
    int entry_id;
    int seed;
    int turn;
    int8_t grid[25];
    int32_t tags[25];
    int32_t tc;       /* tag_counter (Python convention; next_tag = tc + 1) */
    int32_t rr;
    int empty;
    int stars;
    int adj;
    double v_leaf;
    double mu1_net;
    double p_stall;
    int is_double;
    int num1;
    int num2;
} DescentEntry;

typedef struct {
    int turns;
    int blasts;
    int score;
    int min_empty;
    int min_empty_pre;
    int recover12;
    int stable5;
    int stable;
    int died;
    int timeout;
} EpisodeRes;

/* Matches td_v4_2.c ReplayStart binary layout exactly */
typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
    int32_t rerolls_left;
} ReplayStartBin;

static int load_policy_weights(const char *policy_name, const char *custom_model, const char *custom_models_csv, const char *custom_scales_csv) {
    td_init_tables();
    if (custom_models_csv && custom_models_csv[0]) {
        char m_buf[2048];
        strncpy(m_buf, custom_models_csv, sizeof(m_buf) - 1);
        m_buf[sizeof(m_buf) - 1] = '\0';
        char *paths[MAX_ENSEMBLE];
        int n = 0;
        char *tok = strtok(m_buf, ",");
        while (tok && n < MAX_ENSEMBLE) {
            paths[n++] = tok;
            tok = strtok(NULL, ",");
        }
        if (n <= 0) return -1;
        for (int i = 0; i < n; i++) {
            int rc = td_load_weights_slot(paths[i], i);
            if (rc != 0) {
                fprintf(stderr, "Failed to load model slot %d: %s (rc=%d)\n", i, paths[i], rc);
                return rc;
            }
        }
        if (custom_scales_csv && custom_scales_csv[0]) {
            char s_buf[512];
            strncpy(s_buf, custom_scales_csv, sizeof(s_buf) - 1);
            s_buf[sizeof(s_buf) - 1] = '\0';
            int si = 0;
            char *st = strtok(s_buf, ",");
            while (st && si < n) {
                td_set_slot_scale(si, atof(st));
                si++;
                st = strtok(NULL, ",");
            }
        }
        td_set_ensemble_count(n);
    } else if (custom_model && custom_model[0]) {
        int rc = td_load_weights(custom_model);
        if (rc != 0) {
            fprintf(stderr, "Failed to load custom model: %s (rc=%d)\n", custom_model, rc);
            return rc;
        }
    } else if (strcmp(policy_name, "v41") == 0) {
        for (int i = 0; i < 4; i++) {
            int rc = td_load_weights_slot(V41_MODEL_PATHS[i], i);
            if (rc != 0) {
                fprintf(stderr, "Failed to load V4.1 slot %d: %s (rc=%d)\n", i, V41_MODEL_PATHS[i], rc);
                return rc;
            }
        }
        for (int i = 0; i < 4; i++) td_set_slot_scale(i, V41_MODEL_SCALES[i]);
        td_set_ensemble_count(4);
    } else if (strcmp(policy_name, "v31") == 0) {
        for (int i = 0; i < 4; i++) {
            int rc = td_load_weights_slot(V31_MODEL_PATHS[i], i);
            if (rc != 0) {
                fprintf(stderr, "Failed to load V3.1 slot %d: %s (rc=%d)\n", i, V31_MODEL_PATHS[i], rc);
                return rc;
            }
        }
        td_set_ensemble_count(4);
    } else {
        fprintf(stderr, "Unknown policy: %s\n", policy_name);
        return -1;
    }
    td_set_blend_mode(0);
    td_set_prune_margins(45.0, 35.0);
    return 0;
}

static void compute_dynamic_features_c(const CState *st, double *out_mu1_net, double *out_p_stall) {
    if (st->empty_count <= 0) {
        *out_mu1_net = 0.0;
        *out_p_stall = 1.0;
        return;
    }
    int emp_i[25], ne = 0;
    for (int i = 0; i < 25; i++) if (st->grid[i] == 0) emp_i[ne++] = i;
    int aa[40], ab[40], na = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (st->grid[a] == 0 && st->grid[b] == 0) { aa[na] = a; ab[na] = b; na++; }
    }
    const ChanceOutcome *outs = (na > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int no = (na > 0) ? 21 : 6;
    double mu1 = 0.0, ps = 0.0;

    for (int o = 0; o < no; o++) {
        int is_d = outs[o].is_double, n1 = outs[o].n1, n2 = outs[o].n2;
        int best_de = is_d ? -2 : -1;
        bool can_merge = false;
        if (!is_d) {
            for (int k = 0; k < ne; k++) {
                int idx = emp_i[k];
                if (!has_same_neighbor(st->grid, idx, n1)) continue;
                CState ns; int d = 0;
                c_apply_placement(st, idx, n1, -1, 0, &ns, &d, NULL);
                if (d > 0) can_merge = true;
                int de = ns.empty_count - st->empty_count;
                if (de > best_de) best_de = de;
            }
        } else {
            for (int k = 0; k < na; k++) {
                int a = aa[k], b = ab[k];
                if (has_same_neighbor(st->grid, a, n1) || has_same_neighbor(st->grid, b, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, a, n1, b, n2, &ns, &d, NULL);
                    if (d > 0) can_merge = true;
                    int de = ns.empty_count - st->empty_count;
                    if (de > best_de) best_de = de;
                }
                if (has_same_neighbor(st->grid, b, n1) || has_same_neighbor(st->grid, a, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, b, n1, a, n2, &ns, &d, NULL);
                    if (d > 0) can_merge = true;
                    int de = ns.empty_count - st->empty_count;
                    if (de > best_de) best_de = de;
                }
            }
        }
        mu1 += outs[o].prob * (double)best_de;
        if (!can_merge) ps += outs[o].prob;
    }
    *out_mu1_net = mu1;
    *out_p_stall = ps;
}

static void write_entry_json(FILE *fp, const DescentEntry *e) {
    fprintf(fp, "{\"entry_id\": %d, \"seed\": %d, \"turn\": %d, \"grid\": [", e->entry_id, e->seed, e->turn);
    for (int i = 0; i < 25; i++) fprintf(fp, "%s%d", i ? ", " : "", (int)e->grid[i]);
    fprintf(fp, "], \"tags\": [");
    for (int i = 0; i < 25; i++) fprintf(fp, "%s%d", i ? ", " : "", (int)e->tags[i]);
    fprintf(fp, "], \"tc\": %d, \"rr\": %d, \"empty\": %d, \"stars\": %d, \"adj\": %d, "
                "\"v_leaf\": %.3f, \"mu1_net\": %.5f, \"p_stall\": %.5f, "
                "\"piece\": {\"kind\": \"%s\", \"num1\": %d, \"num2\": ",
            e->tc, e->rr, e->empty, e->stars, e->adj, e->v_leaf, e->mu1_net, e->p_stall,
            e->is_double ? "double" : "single", e->num1);
    if (e->is_double) fprintf(fp, "%d}}\n", e->num2);
    else fprintf(fp, "null}}\n");
}

/* Minimal JSON field extractors for entries.jsonl compatibility */
static bool parse_json_int(const char *line, const char *key, int *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    *out = (int)strtol(p + 1, NULL, 10);
    return true;
}

static bool parse_json_double(const char *line, const char *key, double *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), ':');
    if (!p) return false;
    *out = strtod(p + 1, NULL);
    return true;
}

static bool parse_json_int_array25(const char *line, const char *key, int32_t out[25]) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(line, pat);
    if (!p) return false;
    p = strchr(p + strlen(pat), '[');
    if (!p) return false;
    p++;
    for (int i = 0; i < 25; i++) {
        char *endp = NULL;
        out[i] = (int32_t)strtol(p, &endp, 10);
        if (endp == p) return false;
        p = endp;
        while (*p == ' ' || *p == ',' || *p == '\t') p++;
    }
    return true;
}

static bool parse_entry_line(const char *line, DescentEntry *e) {
    memset(e, 0, sizeof(*e));
    if (!parse_json_int(line, "entry_id", &e->entry_id)) return false;
    parse_json_int(line, "seed", &e->seed);
    parse_json_int(line, "turn", &e->turn);
    parse_json_int(line, "tc", &e->tc);
    parse_json_int(line, "rr", &e->rr);
    parse_json_int(line, "empty", &e->empty);
    parse_json_int(line, "stars", &e->stars);
    parse_json_int(line, "adj", &e->adj);
    parse_json_double(line, "v_leaf", &e->v_leaf);
    parse_json_double(line, "mu1_net", &e->mu1_net);
    parse_json_double(line, "p_stall", &e->p_stall);

    int32_t gtmp[25];
    if (!parse_json_int_array25(line, "grid", gtmp)) return false;
    for (int i = 0; i < 25; i++) e->grid[i] = (int8_t)gtmp[i];
    if (!parse_json_int_array25(line, "tags", e->tags)) return false;

    const char *pp = strstr(line, "\"piece\"");
    if (!pp) return false;
    const char *kp = strstr(pp, "\"double\"");
    e->is_double = (kp != NULL) ? 1 : 0;
    parse_json_int(pp, "num1", &e->num1);
    if (e->is_double) parse_json_int(pp, "num2", &e->num2);
    else e->num2 = 0;
    return true;
}

static int load_entries_jsonl(const char *path, DescentEntry **out_arr) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    int cap = 1024, n = 0;
    DescentEntry *arr = (DescentEntry *)malloc((size_t)cap * sizeof(DescentEntry));
    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] != '{') continue;
        if (n >= cap) {
            cap *= 2;
            arr = (DescentEntry *)realloc(arr, (size_t)cap * sizeof(DescentEntry));
        }
        if (parse_entry_line(line, &arr[n])) n++;
    }
    fclose(fp);
    *out_arr = arr;
    return n;
}

static void collect_entries_worker(
    int worker_id, int n_workers, int games, int seed0, int entry_mode,
    int entry_max_empty, const char *tmp_path
) {
    FILE *fp = fopen(tmp_path, "w");
    if (!fp) _exit(1);

    for (int gi = worker_id; gi < games; gi += n_workers) {
        int seed = seed0 + gi;
        RngState rng;
        rng_seed(&rng, (uint64_t)seed * 1000003ULL + 17ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 1; /* matches Python tag_counter=0 -> first tag=1 */
        st.empty_count = 25;
        int rr = 3, turn = 0, prev_e = 25;

        while (st.empty_count > 0 && turn < 3500) {
            int is_d = 0, n1 = 0, n2 = 0;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            int ec = st.empty_count;

            if (prev_e >= 12 && ec <= entry_max_empty) {
                DescentEntry e;
                memset(&e, 0, sizeof(e));
                e.entry_id = 0; /* assigned sequentially by parent */
                e.seed = seed;
                e.turn = turn;
                memcpy(e.grid, st.grid, 25);
                memcpy(e.tags, st.tags, 25 * sizeof(int32_t));
                e.tc = st.next_tag - 1;
                e.rr = rr;
                e.empty = ec;
                int stars = 0, adj = 0;
                for (int i = 0; i < 25; i++) if (st.grid[i] == STAR_NUM) stars++;
                for (int k = 0; k < NUM_ADJ_EDGES; k++) {
                    if (st.grid[ADJ_EDGES[k][0]] == 0 && st.grid[ADJ_EDGES[k][1]] == 0) adj++;
                }
                e.stars = stars;
                e.adj = adj;
                e.v_leaf = (double)td_eval_grid(st.grid, ec);
                compute_dynamic_features_c(&st, &e.mu1_net, &e.p_stall);
                e.is_double = is_d;
                e.num1 = n1;
                e.num2 = n2;
                write_entry_json(fp, &e);
            }
            prev_e = ec;

            int turn_rr = 0;
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr, entry_mode, 0.992,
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

static EpisodeRes run_episode_c(
    const DescentEntry *entry, uint64_t deal_seed, int cont_mode,
    int stable_turns, int max_turns
) {
    CState st;
    memcpy(st.grid, entry->grid, 25);
    memcpy(st.tags, entry->tags, 25 * sizeof(int32_t));
    st.next_tag = entry->tc + 1;
    st.empty_count = entry->empty;

    int rr = entry->rr;
    int is_d = entry->is_double, n1 = entry->num1, n2 = entry->num2;
    RngState rng;
    rng_seed(&rng, deal_seed);

    int turns = 0, blasts = 0, score = 0;
    int min_empty_all = st.empty_count;
    int min_empty_pre = st.empty_count;
    bool recovered = false, stable5 = false, stable = false, died = false;
    int stable_count = 0;

    for (int step = 0; step < max_turns; step++) {
        if (st.empty_count == 0) {
            died = true;
            min_empty_all = 0;
            if (!recovered) min_empty_pre = 0;
            break;
        }
        if (st.empty_count >= 12) {
            recovered = true;
            stable_count++;
            if (stable_count >= 5) stable5 = true;
            if (stable_count >= stable_turns) {
                stable = true;
                break;
            }
        } else {
            stable_count = 0;
        }

        int i1 = -1, i2 = -1;
        int act = td_select_action_v31(
            st.grid, st.tags, st.next_tag, st.empty_count,
            is_d, n1, n2, rr, cont_mode, 0.992,
            50.0, 80.0, 120.0, 9, &i1, &i2
        );
        if (act == 2 && rr > 0) {
            rr--;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            continue;
        }
        if (i1 < 0) {
            died = true;
            min_empty_all = 0;
            if (!recovered) min_empty_pre = 0;
            break;
        }
        CState ns; int d = 0, bl = 0;
        c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, &bl);
        st = ns;
        score += d;
        blasts += bl;
        turns++;
        if (st.empty_count < min_empty_all) min_empty_all = st.empty_count;
        if (!recovered && st.empty_count < min_empty_pre) min_empty_pre = st.empty_count;
        if (st.empty_count == 0) {
            died = true;
            break;
        }
        draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
    }

    if (!died && !stable && st.empty_count >= 12) {
        recovered = true;
        stable_count++;
        if (stable_count >= 5) stable5 = true;
        if (stable_count >= stable_turns) stable = true;
    }

    EpisodeRes r;
    r.turns = turns;
    r.blasts = blasts;
    r.score = score;
    r.min_empty = min_empty_all;
    r.min_empty_pre = min_empty_pre;
    r.recover12 = recovered ? 1 : 0;
    r.stable5 = stable5 ? 1 : 0;
    r.stable = stable ? 1 : 0;
    r.died = died ? 1 : 0;
    r.timeout = (!died && !stable) ? 1 : 0;
    return r;
}

static int cmp_entry_seed_turn(const void *a, const void *b) {
    const DescentEntry *ea = (const DescentEntry *)a;
    const DescentEntry *eb = (const DescentEntry *)b;
    if (ea->seed != eb->seed) return ea->seed - eb->seed;
    return ea->turn - eb->turn;
}

static void check_seed_leakage_c(int seed0, int games) {
    int s_hi = seed0 + games - 1;
    struct { const char *name; int lo; int hi; } res[3] = {
        {"tune", 31001, 31200},
        {"val", 31201, 31400},
        {"report_sealed", 41001, 41300}
    };
    for (int i = 0; i < 3; i++) {
        if (!(s_hi < res[i].lo || seed0 > res[i].hi)) {
            fprintf(stderr, "[WARN] seed range %d..%d overlaps reserved split '%s' (%d..%d)! "
                            "Do NOT use these entries for training.\n",
                    seed0, s_hi, res[i].name, res[i].lo, res[i].hi);
        }
    }
}

static double calc_icc_binary(const double *means, const int *ns, int k, double grand, int total_n) {
    if (k < 2 || total_n <= k) return NAN;
    double ss_b = 0.0, ss_w = 0.0, sum_n2 = 0.0;
    for (int i = 0; i < k; i++) {
        double m = means[i];
        int ni = ns[i];
        ss_b += ni * (m - grand) * (m - grand);
        /* For binary x in {0,1}, sum (x - m)^2 = ni * m * (1 - m) */
        ss_w += ni * m * (1.0 - m);
        sum_n2 += (double)ni * (double)ni;
    }
    double msb = ss_b / (double)(k - 1);
    double msw = ss_w / (double)(total_n - k);
    double n0 = ((double)total_n - sum_n2 / (double)total_n) / (double)(k - 1);
    double den = msb + (n0 - 1.0) * msw;
    return (den > 1e-12) ? ((msb - msw) / den) : NAN;
}

int main(int argc, char **argv) {
    const char *policy_name = "v41";
    const char *custom_model = NULL;
    const char *custom_models_csv = NULL;
    const char *custom_scales_csv = NULL;
    const char *entries_in = NULL;
    const char *entries_out = NULL;
    const char *out_path = NULL;
    const char *replay_bank_out = NULL;
    double bank_min_fail = 0.0;
    int games = 40;
    int seed0 = 700001;
    int entry_mode = 2;
    int entry_max_empty = 11;
    int cont_mode = 2;
    int reps = 16;
    int stable_turns = 10;
    int max_turns = 400;
    int workers = 8;
    uint64_t deal_seed_base = 900000ULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--policy") == 0 && i + 1 < argc) policy_name = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) custom_model = argv[++i];
        else if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) custom_models_csv = argv[++i];
        else if (strcmp(argv[i], "--scales") == 0 && i + 1 < argc) custom_scales_csv = argv[++i];
        else if (strcmp(argv[i], "--games") == 0 && i + 1 < argc) games = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed0") == 0 && i + 1 < argc) seed0 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--entry-mode") == 0 && i + 1 < argc) entry_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--entry-max-empty") == 0 && i + 1 < argc) entry_max_empty = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cont-mode") == 0 && i + 1 < argc) cont_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--stable-turns") == 0 && i + 1 < argc) stable_turns = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-turns") == 0 && i + 1 < argc) max_turns = atoi(argv[++i]);
        else if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) workers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--deal-seed-base") == 0 && i + 1 < argc) deal_seed_base = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--entries-in") == 0 && i + 1 < argc) entries_in = argv[++i];
        else if (strcmp(argv[i], "--entries-out") == 0 && i + 1 < argc) entries_out = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--replay-bank-out") == 0 && i + 1 < argc) replay_bank_out = argv[++i];
        else if (strcmp(argv[i], "--bank-min-fail") == 0 && i + 1 < argc) bank_min_fail = atof(argv[++i]);
    }
    if (!out_path) {
        fprintf(stderr, "Error: --out <path> is required\n");
        return 1;
    }
    if (workers < 1) workers = 1;
    if (workers > 16) workers = 16;

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    if (load_policy_weights(policy_name, custom_model, custom_models_csv, custom_scales_csv) != 0) {
        return 1;
    }

    const char *policy_tag = custom_model ? "custom" : (custom_models_csv ? "custom_ens" : policy_name);
    pid_t mypid = getpid();

    DescentEntry *entries = NULL;
    int n_entries = 0;

    if (entries_in) {
        n_entries = load_entries_jsonl(entries_in, &entries);
        if (n_entries < 0) {
            fprintf(stderr, "Failed to read entries from %s\n", entries_in);
            return 1;
        }
        printf("loaded %d fixed entries from %s\n", n_entries, entries_in);
        fflush(stdout);
    } else {
        check_seed_leakage_c(seed0, games);
        int cw = (workers < games) ? workers : games;
        pid_t pids[16];
        char tmp_ce[16][128];
        for (int w = 0; w < cw; w++) {
            snprintf(tmp_ce[w], sizeof(tmp_ce[w]), "/tmp/e043_ce_%d_%d.jsonl", (int)mypid, w);
            pid_t p = fork();
            if (p == 0) {
                collect_entries_worker(w, cw, games, seed0, entry_mode, entry_max_empty, tmp_ce[w]);
                _exit(0);
            }
            pids[w] = p;
        }
        for (int w = 0; w < cw; w++) waitpid(pids[w], NULL, 0);

        int cap = 1024;
        entries = (DescentEntry *)malloc((size_t)cap * sizeof(DescentEntry));
        n_entries = 0;
        char line[4096];
        for (int w = 0; w < cw; w++) {
            FILE *fp = fopen(tmp_ce[w], "r");
            if (fp) {
                while (fgets(line, sizeof(line), fp)) {
                    if (line[0] != '{') continue;
                    if (n_entries >= cap) {
                        cap *= 2;
                        entries = (DescentEntry *)realloc(entries, (size_t)cap * sizeof(DescentEntry));
                    }
                    if (parse_entry_line(line, &entries[n_entries])) n_entries++;
                }
                fclose(fp);
            }
            unlink(tmp_ce[w]);
        }
        qsort(entries, (size_t)n_entries, sizeof(DescentEntry), cmp_entry_seed_turn);
        for (int i = 0; i < n_entries; i++) entries[i].entry_id = i;
        printf("collected %d descent entries from %d games (%s m%d, %d workers)\n",
               n_entries, games, policy_tag, entry_mode, cw);
        if (entries_out) {
            FILE *ef = fopen(entries_out, "w");
            if (!ef) { fprintf(stderr, "Failed to open %s\n", entries_out); return 1; }
            for (int i = 0; i < n_entries; i++) write_entry_json(ef, &entries[i]);
            fclose(ef);
            printf("saved entry bank to %s\n", entries_out);
        }
        fflush(stdout);
    }

    if (n_entries == 0) {
        printf("no entries\n");
        free(entries);
        return 0;
    }

    /* Fork workers to run paired CRN episodes */
    int rw = (workers < n_entries) ? workers : n_entries;
    pid_t pids[16];
    char tmp_ep[16][128];
    for (int w = 0; w < rw; w++) {
        snprintf(tmp_ep[w], sizeof(tmp_ep[w]), "/tmp/e043_ep_%d_%d.jsonl", (int)mypid, w);
        pid_t p = fork();
        if (p == 0) {
            FILE *fp = fopen(tmp_ep[w], "w");
            if (!fp) _exit(1);
            for (int i = w; i < n_entries; i += rw) {
                const DescentEntry *e = &entries[i];
                for (int rep = 0; rep < reps; rep++) {
                    uint64_t dseed = deal_seed_base + (uint64_t)e->entry_id * 1000003ULL + (uint64_t)rep * 997ULL + 13ULL;
                    EpisodeRes r = run_episode_c(e, dseed, cont_mode, stable_turns, max_turns);
                    fprintf(fp,
                        "{\"entry_id\": %d, \"seed\": %d, \"turn\": %d, \"policy\": \"%s\", \"cont_mode\": %d, "
                        "\"empty0\": %d, \"stars0\": %d, \"adj0\": %d, \"rr0\": %d, "
                        "\"v_leaf\": %.3f, \"mu1_net\": %.5f, \"p_stall\": %.5f, \"rep\": %d, "
                        "\"turns\": %d, \"blasts\": %d, \"score\": %d, \"min_empty\": %d, \"min_empty_pre\": %d, "
                        "\"recover12\": %d, \"stable5\": %d, \"stable\": %d, \"died\": %d, \"timeout\": %d}\n",
                        e->entry_id, e->seed, e->turn, policy_tag, cont_mode,
                        e->empty, e->stars, e->adj, e->rr,
                        e->v_leaf, e->mu1_net, e->p_stall, rep,
                        r.turns, r.blasts, r.score, r.min_empty, r.min_empty_pre,
                        r.recover12, r.stable5, r.stable, r.died, r.timeout
                    );
                }
            }
            fclose(fp);
            _exit(0);
        }
        pids[w] = p;
    }
    for (int w = 0; w < rw; w++) waitpid(pids[w], NULL, 0);

    /* Merge worker outputs & compute summary + optional filtered ReplayStart bank */
    int max_eid = 0;
    for (int i = 0; i < n_entries; i++) if (entries[i].entry_id > max_eid) max_eid = entries[i].entry_id;
    int *st_sum = (int *)calloc((size_t)(max_eid + 1), sizeof(int));
    int *di_sum = (int *)calloc((size_t)(max_eid + 1), sizeof(int));
    int *ep_cnt = (int *)calloc((size_t)(max_eid + 1), sizeof(int));
    int layers[13] = {0};

    FILE *out_fp = fopen(out_path, "w");
    if (!out_fp) { fprintf(stderr, "Failed to open %s\n", out_path); return 1; }
    char line[4096];
    long long tot_ep = 0, tot_st = 0, tot_di = 0;
    for (int w = 0; w < rw; w++) {
        FILE *fp = fopen(tmp_ep[w], "r");
        if (fp) {
            while (fgets(line, sizeof(line), fp)) {
                fputs(line, out_fp);
                int eid = 0, stv = 0, div = 0, mine = 12;
                if (parse_json_int(line, "entry_id", &eid) && eid >= 0 && eid <= max_eid) {
                    parse_json_int(line, "stable", &stv);
                    parse_json_int(line, "died", &div);
                    parse_json_int(line, "min_empty", &mine);
                    st_sum[eid] += stv;
                    di_sum[eid] += div;
                    ep_cnt[eid] += 1;
                    tot_ep++;
                    tot_st += stv;
                    tot_di += div;
                    int b = (mine / 2) * 2;
                    if (b < 0) b = 0;
                    if (b > 12) b = 12;
                    layers[b]++;
                }
            }
            fclose(fp);
        }
        unlink(tmp_ep[w]);
    }
    fclose(out_fp);

    double *st_means = (double *)malloc((size_t)n_entries * sizeof(double));
    double *di_means = (double *)malloc((size_t)n_entries * sizeof(double));
    int *ns = (int *)malloc((size_t)n_entries * sizeof(int));
    int k_valid = 0;
    double min_fail = 1.0, max_fail = 0.0;
    for (int i = 0; i < n_entries; i++) {
        int eid = entries[i].entry_id;
        if (ep_cnt[eid] >= 2) {
            double sm = (double)st_sum[eid] / (double)ep_cnt[eid];
            double dm = (double)di_sum[eid] / (double)ep_cnt[eid];
            st_means[k_valid] = sm;
            di_means[k_valid] = dm;
            ns[k_valid] = ep_cnt[eid];
            k_valid++;
            double fh = 1.0 - sm;
            if (fh < min_fail) min_fail = fh;
            if (fh > max_fail) max_fail = fh;
        }
    }

    if (replay_bank_out) {
        FILE *bf = fopen(replay_bank_out, "wb");
        if (!bf) { fprintf(stderr, "Failed to open %s\n", replay_bank_out); return 1; }
        int exported = 0;
        for (int i = 0; i < n_entries; i++) {
            int eid = entries[i].entry_id;
            if (ep_cnt[eid] <= 0) continue;
            double fh = 1.0 - (double)st_sum[eid] / (double)ep_cnt[eid];
            if (fh + 1e-12 >= bank_min_fail) {
                ReplayStartBin rb;
                memcpy(rb.grid, entries[i].grid, 25);
                memcpy(rb.tags, entries[i].tags, 25 * sizeof(int32_t));
                rb.next_tag = entries[i].tc + 1;
                rb.empty_count = entries[i].empty;
                rb.rerolls_left = entries[i].rr;
                fwrite(&rb, sizeof(rb), 1, bf);
                exported++;
            }
        }
        fclose(bf);
        printf("exported %d ReplayStart entries (fail_hat >= %.2f) to %s\n",
               exported, bank_min_fail, replay_bank_out);
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double wall = (double)(ts1.tv_sec - ts0.tv_sec) + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
    double st_rate = (tot_ep > 0) ? (double)tot_st / (double)tot_ep : 0.0;
    double di_rate = (tot_ep > 0) ? (double)tot_di / (double)tot_ep : 0.0;
    double icc_st = calc_icc_binary(st_means, ns, k_valid, st_rate, (int)tot_ep);
    double icc_di = calc_icc_binary(di_means, ns, k_valid, di_rate, (int)tot_ep);

    printf("\nentries=%d reps=%d episodes=%lld policy=%s m%d stable_turns=%d wall=%.2fs\n",
           k_valid, reps, tot_ep, policy_tag, cont_mode, stable_turns, wall);
    printf("stable_hat=%.4f  fail_hat(1-stable)=%.4f  died_rate=%.4f\n",
           st_rate, 1.0 - st_rate, di_rate);
    printf("ICC(stable)=%.3f  ICC(died)=%.3f\n", icc_st, icc_di);
    printf("min-empty distribution: {");
    bool first = true;
    for (int b = 0; b <= 12; b += 2) {
        if (layers[b] > 0) {
            printf("%s%d: %d", first ? "" : ", ", b, layers[b]);
            first = false;
        }
    }
    printf("}\nper-entry fail_hat range: %.2f .. %.2f\n", min_fail, max_fail);

    free(entries);
    free(st_sum);
    free(di_sum);
    free(ep_cnt);
    free(st_means);
    free(di_means);
    free(ns);
    return 0;
}
