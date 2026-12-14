/*
 * E-026 Rot-Zone Starting-State Miner (pure C, includes td_v4_2.c without TD_STANDALONE)
 * Plays Mode 2 games on fresh seeds and saves diverse rot-zone states (empty 6..12)
 * in the exact binary ReplayStart format expected by td_train_v4_2 --replay-bank.
 */
#include "td_v4_2.c"

typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
    int32_t rerolls_left;
} MineReplayStart;

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *out_path = NULL;
    uint64_t seed_start = 700001;
    uint64_t seed_end = 700020;
    double gamma = 0.992;
    int subsample = 3;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--seed-start") == 0 && i + 1 < argc) seed_start = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--seed-end") == 0 && i + 1 < argc) seed_end = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--gamma") == 0 && i + 1 < argc) gamma = atof(argv[++i]);
        else if (strcmp(argv[i], "--subsample") == 0 && i + 1 < argc) subsample = atoi(argv[++i]);
    }
    if (!model_path || !out_path) {
        fprintf(stderr, "Usage: %s --model <bin> --out <bin> --seed-start <S> --seed-end <E>\n", argv[0]);
        return 1;
    }

    td_init_tables();
    if (td_load_weights(model_path) != 0) {
        fprintf(stderr, "Failed to load model %s\n", model_path);
        return 1;
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        fprintf(stderr, "Failed to open output %s\n", out_path);
        return 1;
    }

    int total_saved = 0;
    int total_games = 0;
    for (uint64_t s = seed_start; s <= seed_end; s++) {
        RngState rng;
        rng_seed(&rng, s * 1000003ULL + 17ULL);
        CState st;
        memset(&st, 0, sizeof(st));
        st.next_tag = 101;
        st.empty_count = 25;
        int rr_left = 3;
        int turns = 0;
        int rot_hits = 0;

        while (st.empty_count > 0 && turns < 3500) {
            if (st.empty_count >= 6 && st.empty_count <= 12) {
                if ((rot_hits % subsample) == 0) {
                    MineReplayStart rec;
                    memcpy(rec.grid, st.grid, 25);
                    memcpy(rec.tags, st.tags, 25 * sizeof(int32_t));
                    rec.next_tag = st.next_tag;
                    rec.empty_count = st.empty_count;
                    rec.rerolls_left = rr_left;
                    fwrite(&rec, sizeof(rec), 1, fp);
                    total_saved++;
                }
                rot_hits++;
            }

            int is_d, n1, n2;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            while (true) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(
                    st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr_left, 2, gamma,
                    50.0, 80.0, 120.0, 9, &i1, &i2
                );
                if (act == 2 && rr_left > 0) {
                    rr_left--;
                    draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
                    continue;
                }
                CState ns;
                int delta = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &delta, NULL);
                st = ns;
                turns++;
                break;
            }
        }
        total_games++;
    }

    fclose(fp);
    printf("MINED games=%d seeds=%llu..%llu saved_rot_states=%d -> %s\n",
           total_games, (unsigned long long)seed_start, (unsigned long long)seed_end,
           total_saved, out_path);
    return 0;
}
