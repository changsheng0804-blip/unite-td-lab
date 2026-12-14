#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "td_v4_2.c"

/* Exact single-step stall probability: P(max_a recovered_cells(s, p, a) == 0) */
static double calc_p_stall(const CState *st) {
    int empties[25], n_emp = 0;
    for (int i = 0; i < 25; i++) if (st->grid[i] == 0) empties[n_emp++] = i;
    int adj_a[40], adj_b[40], n_adj = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
        if (st->grid[a] == 0 && st->grid[b] == 0) {
            adj_a[n_adj] = a; adj_b[n_adj] = b; n_adj++;
        }
    }
    const ChanceOutcome *outs = (n_adj > 0) ? OPEN_OUTCOMES : ISLAND_OUTCOMES;
    int n_out = (n_adj > 0) ? 21 : 6;
    double p_stall = 0.0;
    for (int o = 0; o < n_out; o++) {
        int is_d = outs[o].is_double, n1 = outs[o].n1, n2 = outs[o].n2;
        bool can_merge = false;
        if (!is_d) {
            for (int k = 0; k < n_emp; k++) {
                int idx = empties[k];
                if (!has_same_neighbor(st->grid, idx, n1)) continue;
                CState ns; int d = 0;
                c_apply_placement(st, idx, n1, -1, 0, &ns, &d, NULL);
                if (d > 0) { can_merge = true; break; }
            }
        } else {
            for (int k = 0; k < n_adj && !can_merge; k++) {
                int a = adj_a[k], b = adj_b[k];
                if (has_same_neighbor(st->grid, a, n1) || has_same_neighbor(st->grid, b, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, a, n1, b, n2, &ns, &d, NULL);
                    if (d > 0) { can_merge = true; break; }
                }
                if (has_same_neighbor(st->grid, b, n1) || has_same_neighbor(st->grid, a, n2)) {
                    CState ns; int d = 0;
                    c_apply_placement(st, b, n1, a, n2, &ns, &d, NULL);
                    if (d > 0) { can_merge = true; break; }
                }
            }
        }
        if (!can_merge) p_stall += outs[o].prob;
    }
    return p_stall;
}

int main(void) {
    td_init_tables();
    if (td_load_weights("learned_leaf_exp/v4_train/models/e024_distill/V41_Champ_merged_init.bin") != 0) {
        fprintf(stderr, "Failed to load model\n"); return 1;
    }
    int n_games = 30;
    long long tot = 0, safe_cnt = 0, emp_le7 = 0, fever_e8_10 = 0;
    double sum_v[26] = {0}, sum_ps[26] = {0};
    long long cnt_e[26] = {0};
    long long fever_by_e[26] = {0};

    for (int g = 0; g < n_games; g++) {
        RngState rng;
        rng_seed(&rng, 31001ULL + (uint64_t)g * 1000003ULL);
        CState st; memset(&st, 0, sizeof(st)); st.next_tag = 101; st.empty_count = 25;
        int rr = 3, turns = 0;
        while (st.empty_count > 0 && turns < 3500) {
            int ec = st.empty_count;
            double v = (double)td_eval_grid(st.grid, ec);
            double ps = calc_p_stall(&st);
            tot++;
            cnt_e[ec]++;
            sum_v[ec] += v;
            sum_ps[ec] += ps;
            if (ec >= 12 && v >= 680.0 && ps <= 0.25) safe_cnt++;
            if (ec <= 7) emp_le7++;
            if (ec >= 8 && ec <= 10 && (v < 610.0 || ps >= 0.45)) {
                fever_e8_10++;
                fever_by_e[ec]++;
            }

            int is_d, n1, n2;
            draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2);
            while (1) {
                int i1 = -1, i2 = -1;
                int act = td_select_action_v31(st.grid, st.tags, st.next_tag, st.empty_count,
                    is_d, n1, n2, rr, 1, 0.992, 50.0, 80.0, 120.0, 9, &i1, &i2);
                if (act == 2 && rr > 0) { rr--; draw_piece(&rng, has_adj_empty(st.grid), &is_d, &n1, &n2); continue; }
                CState ns; int d = 0;
                c_apply_placement(&st, i1, n1, is_d ? i2 : -1, is_d ? n2 : 0, &ns, &d, NULL);
                st = ns; turns++; break;
            }
        }
    }
    printf("Total turns=%lld | Safe(e>=12,v>=680,ps<=0.25)=%.1f%% | emp<=7=%.1f%% | fever(e8..10,v<610|ps>=0.45)=%.1f%%\n",
           tot, 100.0*safe_cnt/tot, 100.0*emp_le7/tot, 100.0*fever_e8_10/tot);
    for (int e = 3; e <= 16; e++) {
        if (cnt_e[e] > 0)
            printf("  e=%2d: n=%5lld (%4.1f%%) | mean_V=%6.1f | mean_p_stall=%.3f | fever_e8_10=%lld\n",
                   e, cnt_e[e], 100.0*cnt_e[e]/tot, sum_v[e]/cnt_e[e], sum_ps[e]/cnt_e[e], fever_by_e[e]);
    }
    return 0;
}
