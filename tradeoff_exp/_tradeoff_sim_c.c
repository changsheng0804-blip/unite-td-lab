/*
 * High-performance C implementation of UNITE! FastState, exact merge/explosion physics,
 * star_swarm_continuity / star_swarm_antistrand evaluators, Zobrist Transposition Table,
 * and True Multi-Ply Expectimax + 2-Ply Exact-EV Reroll.
 *
 * Compiled on macOS Apple Silicon:
 *   clang -O3 -mcpu=native -shared -fPIC -o engine/libfast_sim.dylib engine/_fast_sim_c.c
 */

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

#define STAR_NUM 7
#define TT_BITS 19
#define TT_SIZE (1 << TT_BITS)
#define TT_MASK (TT_SIZE - 1)

/* Precomputed topology tables */
static int NB4[25][4];
static int NB4_LEN[25];
static int AREA3[25][9];
static int AREA3_LEN[25];
static int DIST_CENTER[25];
static int ADJ_EDGES[40][2];
static int NUM_ADJ_EDGES = 40;
static int PATCHES_3X3[9][9];
static int POPCOUNT8[256];
static bool IS_INNER_3X3[25];
static bool IS_CENTRAL_CROSS[25];
static bool IS_CORNER[25];

static uint64_t ZOBRIST_A[25][8];
static uint64_t ZOBRIST_B[25][8];
static bool TABLES_INIT = false;

static const double DOUBLE_HIT_PROB[7] = {
    0.0, 5.0 / 15.0, 9.0 / 15.0, 12.0 / 15.0, 14.0 / 15.0, 1.0, 1.0
};
static const double ISLAND_MERGE_PROB[7] = {
    0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0, 1.0
};
static const double LOW_TILE_POT[5] = {0.0, 1.5, 4.0, 7.5, 12.0};
static const double CHAIN2_BONUS[6] = {0.0, 26.0, 28.0, 32.0, 38.0, 46.0};
static const double CHAIN1_BONUS[6] = {0.0, 11.0, 12.0, 14.0, 16.0, 20.0};

/* 21 open-board chance outcomes: 6 singles (1/18 each) + 15 unordered doubles (2/45 each) */
typedef struct {
    int is_double;
    int n1;
    int n2;
    double prob;
} ChanceOutcome;

static ChanceOutcome OPEN_OUTCOMES[21];
static ChanceOutcome ISLAND_OUTCOMES[6];

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void init_tables(void) {
    if (TABLES_INIT) return;
    TABLES_INIT = true;

    for (int i = 0; i < 256; i++) {
        int c = 0, x = i;
        while (x) { c += (x & 1); x >>= 1; }
        POPCOUNT8[i] = c;
    }

    int edge_idx = 0;
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            DIST_CENTER[idx] = (x > 2 ? x - 2 : 2 - x) + (y > 2 ? y - 2 : 2 - y);
            IS_INNER_3X3[idx] = (x >= 1 && x <= 3 && y >= 1 && y <= 3);
            IS_CORNER[idx] = ((x == 0 || x == 4) && (y == 0 || y == 4));
            IS_CENTRAL_CROSS[idx] = (idx == 7 || idx == 11 || idx == 12 || idx == 13 || idx == 17);

            int k = 0;
            if (x > 0) NB4[idx][k++] = y * 5 + (x - 1);
            if (x < 4) NB4[idx][k++] = y * 5 + (x + 1);
            if (y > 0) NB4[idx][k++] = (y - 1) * 5 + x;
            if (y < 4) NB4[idx][k++] = (y + 1) * 5 + x;
            NB4_LEN[idx] = k;

            int a = 0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    int nx = x + dx, ny = y + dy;
                    if (nx >= 0 && nx < 5 && ny >= 0 && ny < 5) {
                        AREA3[idx][a++] = ny * 5 + nx;
                    }
                }
            }
            AREA3_LEN[idx] = a;

            if (x < 4) {
                ADJ_EDGES[edge_idx][0] = idx;
                ADJ_EDGES[edge_idx][1] = idx + 1;
                edge_idx++;
            }
            if (y < 4) {
                ADJ_EDGES[edge_idx][0] = idx;
                ADJ_EDGES[edge_idx][1] = idx + 5;
                edge_idx++;
            }
        }
    }
    NUM_ADJ_EDGES = edge_idx;

    int p_idx = 0;
    for (int cy = 1; cy <= 3; cy++) {
        for (int cx = 1; cx <= 3; cx++) {
            int c = cy * 5 + cx;
            for (int j = 0; j < 9; j++) {
                PATCHES_3X3[p_idx][j] = AREA3[c][j];
            }
            p_idx++;
        }
    }

    int o = 0;
    for (int n = 1; n <= 6; n++) {
        OPEN_OUTCOMES[o].is_double = 0;
        OPEN_OUTCOMES[o].n1 = n;
        OPEN_OUTCOMES[o].n2 = 0;
        OPEN_OUTCOMES[o].prob = 1.0 / 18.0;
        o++;

        ISLAND_OUTCOMES[n - 1].is_double = 0;
        ISLAND_OUTCOMES[n - 1].n1 = n;
        ISLAND_OUTCOMES[n - 1].n2 = 0;
        ISLAND_OUTCOMES[n - 1].prob = 1.0 / 6.0;
    }
    for (int a = 1; a <= 6; a++) {
        for (int b = a + 1; b <= 6; b++) {
            OPEN_OUTCOMES[o].is_double = 1;
            OPEN_OUTCOMES[o].n1 = a;
            OPEN_OUTCOMES[o].n2 = b;
            OPEN_OUTCOMES[o].prob = 2.0 / 45.0;
            o++;
        }
    }

    uint64_t seed = 0x554e495445323032ULL;
    for (int i = 0; i < 25; i++) {
        for (int v = 0; v < 8; v++) {
            ZOBRIST_A[i][v] = splitmix64(&seed);
            ZOBRIST_B[i][v] = splitmix64(&seed);
        }
    }
}

typedef struct {
    int8_t grid[25];
    int32_t tags[25];
    int32_t next_tag;
    int32_t empty_count;
} CState;

/* Exact apply_placement matching engine/fast_sim.py bit-for-bit! */
void c_apply_placement(
    const CState *st,
    int idx1, int num1,
    int idx2, int num2,
    CState *out,
    int *out_score_delta,
    int *out_star_blasts,
    int *out_blast_cleared
) {
    *out = *st;
    int nt = out->next_tag;

    if (idx2 < 0) {
        out->grid[idx1] = (int8_t)num1;
        out->tags[idx1] = nt++;
        out->empty_count -= 1;
    } else {
        /* Exact pair write order: horizontal left->right, vertical top->bottom */
        int x1 = idx1 % 5, y1 = idx1 / 5;
        int x2 = idx2 % 5, y2 = idx2 / 5;
        if ((y1 == y2 && x1 <= x2) || (x1 == x2 && y1 <= y2)) {
            out->grid[idx1] = (int8_t)num1;
            out->tags[idx1] = nt++;
            out->grid[idx2] = (int8_t)num2;
            out->tags[idx2] = nt++;
        } else {
            out->grid[idx2] = (int8_t)num2;
            out->tags[idx2] = nt++;
            out->grid[idx1] = (int8_t)num1;
            out->tags[idx1] = nt++;
        }
        out->empty_count -= 2;
    }

    int score_delta = 0;
    int star_blasts = 0;
    int blast_cleared = 0;

    while (true) {
        bool merged_any = false;

        /* Exact column-major lexicographical scan: x=0..4, y=0..4 */
        for (int x = 0; x < 5; x++) {
            for (int y = 0; y < 5; y++) {
                int start = y * 5 + x;
                int val = out->grid[start];
                if (val == 0) continue;

                bool seen[25];
                memset(seen, 0, sizeof(seen));
                int comp[25];
                int q_head = 0, q_tail = 0;
                comp[q_tail++] = start;
                seen[start] = true;

                while (q_head < q_tail) {
                    int cur = comp[q_head++];
                    int nlen = NB4_LEN[cur];
                    for (int k = 0; k < nlen; k++) {
                        int nb = NB4[cur][k];
                        if (!seen[nb] && out->grid[nb] == val) {
                            seen[nb] = true;
                            comp[q_tail++] = nb;
                        }
                    }
                }

                if (q_tail >= 3) {
                    merged_any = true;
                    int target = comp[0];
                    int best_tag = out->tags[target];
                    for (int k = 1; k < q_tail; k++) {
                        int cidx = comp[k];
                        if (out->tags[cidx] > best_tag) {
                            best_tag = out->tags[cidx];
                            target = cidx;
                        }
                    }

                    score_delta += val * q_tail;

                    if (val == STAR_NUM) {
                        star_blasts += 1;
                        /* Remove all component stars */
                        for (int k = 0; k < q_tail; k++) {
                            int cidx = comp[k];
                            if (out->grid[cidx] != 0) {
                                out->grid[cidx] = 0;
                                out->tags[cidx] = 0;
                                out->empty_count += 1;
                            }
                        }
                        /* 3x3 blast around target */
                        int alen = AREA3_LEN[target];
                        int bc = 1; /* center star counted as 1 in blast_cleared_count matching fast_sim.py */
                        for (int k = 0; k < alen; k++) {
                            int aidx = AREA3[target][k];
                            if (out->grid[aidx] != 0) {
                                out->grid[aidx] = 0;
                                out->tags[aidx] = 0;
                                out->empty_count += 1;
                                bc += 1;
                            }
                        }
                        blast_cleared += bc;
                    } else {
                        for (int k = 0; k < q_tail; k++) {
                            int cidx = comp[k];
                            if (cidx != target) {
                                out->grid[cidx] = 0;
                                out->tags[cidx] = 0;
                                out->empty_count += 1;
                            }
                        }
                        out->grid[target] = (int8_t)(val + 1);
                        out->tags[target] = nt++;
                    }
                    goto next_merge_pass;
                }
            }
        }
    next_merge_pass:
        if (!merged_any) break;
    }

    out->next_tag = nt;
    *out_score_delta = score_delta;
    *out_star_blasts = star_blasts;
    *out_blast_cleared = blast_cleared;
}

/* Configurable hybrid evaluator & search-depth parameters (defaults = bit-identical to baseline) */
static double HYB_PAD_HYGIENE = 0.0;   /* 0.0=pure continuity, 1.0=full antistrand double-access star pad hygiene */
static double HYB_TILE5_FUNNEL = 0.0;  /* 0.0=off, 1.0=antistrand tile-5 gravity funnel toward priority-2 pads */
static double HYB_STAR3_SCALE = 1.0;   /* 1.0=default >=3-star stranded penalty, >1.0=stricter anti-stranding */
static double HYB_RIM_FUEL = 1.0;      /* 1.0=default continuity blast-aftermath & rim preservation fuel */

static int SRCH_4PLY_EMPTY = 5;        /* empty_count threshold to trigger Stage-3 4-ply endgame */
static int SRCH_K3_FULL = 6;           /* Stage-2 3-ply root beam width */
static int SRCH_K4_END = 4;            /* Stage-3 4-ply root beam width */

/* Tradeoff mechanisms (all 0.0 = bit-identical to baseline) */
static double TRD_OXYGEN_STRENGTH = 0.0;  /* 0.0=off, 0.5~1.0=gate long-term planning when low oxygen & no det pad */
static double TRD_CONNECTIVITY_W = 0.0;   /* 0.0=off, 1.0=reward contiguous empty space & penalize fragmentation */
static double TRD_RISK_LAMBDA = 0.0;      /* 0.0=pure mean EV, 0.15~0.35=blend worst-tail CVaR into chance nodes */
static double TRD_RISK_ALPHA = 0.25;      /* bottom probability mass for CVaR (e.g. worst 25% draws) */
static int TRD_RISK_MAX_EMPTY = 25;       /* apply risk aversion when empty_count <= this threshold */

void c_set_tradeoff_params(
    double oxygen_strength,
    double connectivity_w,
    double risk_lambda,
    double risk_alpha,
    int risk_max_empty
) {
    TRD_OXYGEN_STRENGTH = oxygen_strength;
    TRD_CONNECTIVITY_W = connectivity_w;
    TRD_RISK_LAMBDA = risk_lambda;
    TRD_RISK_ALPHA = risk_alpha;
    TRD_RISK_MAX_EMPTY = risk_max_empty;
}

void c_set_hybrid_params(
    double pad_hygiene_w,
    double tile5_funnel_w,
    double star3_pen_scale,
    double rim_fuel_w
) {
    HYB_PAD_HYGIENE = pad_hygiene_w;
    HYB_TILE5_FUNNEL = tile5_funnel_w;
    HYB_STAR3_SCALE = star3_pen_scale;
    HYB_RIM_FUEL = rim_fuel_w;
}

void c_set_search_params(
    int endgame_4ply_empty,
    int k3_full,
    int k4_end
) {
    SRCH_4PLY_EMPTY = endgame_4ply_empty;
    SRCH_K3_FULL = k3_full;
    SRCH_K4_END = k4_end;
}

/* Exact port of star_swarm_continuity (eval_mode=0) & star_swarm_antistrand (eval_mode=1) */
double c_eval_afterstate(
    const CState *st,
    int score_delta,
    int star_blasts,
    int blast_cleared,
    int eval_mode
) {
    int empty = st->empty_count;
    if (empty == 0) return -100000.0;

    const int8_t *grid = st->grid;
    int adj_empty = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (grid[ADJ_EDGES[e][0]] == 0 && grid[ADJ_EDGES[e][1]] == 0) {
            adj_empty++;
        }
    }
    bool is_open = (adj_empty > 0);
    double pressure = (empty >= 14) ? 0.0 : (14.0 - (double)empty) / 13.0;
    double star_disc = 1.0 - 0.55 * pressure;

    double val = empty * (40.0 + 25.0 * pressure) + adj_empty * (3.5 + 4.0 * pressure);
    if (empty <= 6) {
        double d = (double)(7 - empty);
        val -= d * d * 29.0;
    }

    /* Mechanism 1: Empty-space breathing room (largest connected empty region & fragmentation) */
    int max_cc_empty = 0;
    int n_empty_cc = 0;
    double breath = 1.0;
    if (TRD_CONNECTIVITY_W > 0.0 || TRD_OXYGEN_STRENGTH > 0.0) {
        bool evis[25] = {false};
        int eq[25];
        for (int i = 0; i < 25; i++) {
            if (grid[i] != 0 || evis[i]) continue;
            n_empty_cc++;
            int qh = 0, qt = 0;
            eq[qt++] = i;
            evis[i] = true;
            while (qh < qt) {
                int cur = eq[qh++];
                int nlen = NB4_LEN[cur];
                for (int k = 0; k < nlen; k++) {
                    int nb = NB4[cur][k];
                    if (grid[nb] == 0 && !evis[nb]) {
                        evis[nb] = true;
                        eq[qt++] = nb;
                    }
                }
            }
            if (qt > max_cc_empty) max_cc_empty = qt;
        }
        double b_emp = (empty >= 9) ? 1.0 : ((empty <= 3) ? 0.0 : (double)(empty - 3) / 6.0);
        double b_cc = (max_cc_empty >= 5) ? 1.0 : ((max_cc_empty <= 1) ? 0.0 : (double)(max_cc_empty - 1) / 4.0);
        breath = (b_emp < b_cc) ? b_emp : b_cc;

        if (TRD_CONNECTIVITY_W > 0.0 && empty <= 12) {
            double cohesion = (double)max_cc_empty / (double)empty;
            double conn_bonus = (cohesion - 0.5) * (28.0 + 22.0 * pressure);
            if (n_empty_cc >= 3) {
                conn_bonus -= (double)(n_empty_cc - 2) * (9.0 + 10.0 * pressure);
            }
            if (empty >= 4 && max_cc_empty <= 2) {
                conn_bonus -= (18.0 + 16.0 * pressure);
            }
            val += conn_bonus * TRD_CONNECTIVITY_W;
        }
    }

    val += score_delta * (10.2 + 3.5 * pressure);
    if (star_blasts > 0) {
        int bystanders = blast_cleared - star_blasts;
        if (bystanders < 0) bystanders = 0;
        val += star_blasts * (220.0 + 50.0 * pressure) + bystanders * (34.0 + 10.0 * pressure);
        if (eval_mode == 0) {
            /* Blast-Aftermath Rim Preservation fuel bonus */
            double surv_fuel = 0.0;
            for (int i = 0; i < 25; i++) {
                int gv = grid[i];
                if (gv == 6) surv_fuel += 14.0;
                else if (gv == 5) surv_fuel += 7.0;
                else if (gv == STAR_NUM) surv_fuel += 16.0;
            }
            if (surv_fuel > 55.0) surv_fuel = 55.0;
            val += surv_fuel * HYB_RIM_FUEL;
        }
    }

    bool in_pair[25] = {false};
    int empty_nb[25] = {0};
    bool has_feeder[25] = {false};
    bool has_ladder[25] = {false};
    bool bridged[25] = {false};
    int stars[25];
    int n_stars = 0;

    double open_same_pairs = 0.0;
    int dead_same_pairs = 0;
    double ladder_links = 0.0;
    double cascade_pair_bonus = 0.0;

    for (int i = 0; i < 25; i++) {
        int v = grid[i];
        if (v == 0) continue;
        if (v == STAR_NUM) stars[n_stars++] = i;
        int ec = 0;
        int nlen = NB4_LEN[i];
        for (int k = 0; k < nlen; k++) {
            int nv = grid[NB4[i][k]];
            if (nv == 0) ec++;
            else if (nv == v) in_pair[i] = true;
            else if (nv == v - 1) { has_feeder[i] = true; has_ladder[i] = true; }
            else if (nv == v + 1) has_ladder[i] = true;
        }
        empty_nb[i] = ec;
    }

    bool is_adj_star[25] = {false};
    bool is_d2_bridge[25] = {false};
    if (n_stars >= 2) {
        for (int i = 0; i < n_stars; i++) {
            int s1 = stars[i];
            int x1 = s1 % 5, y1 = s1 / 5;
            for (int j = i + 1; j < n_stars; j++) {
                int s2 = stars[j];
                int x2 = s2 % 5, y2 = s2 / 5;
                int d = (x1 > x2 ? x1 - x2 : x2 - x1) + (y1 > y2 ? y1 - y2 : y2 - y1);
                if (d == 1) {
                    is_adj_star[s1] = true;
                    is_adj_star[s2] = true;
                } else if (d == 2) {
                    for (int a = 0; a < NB4_LEN[s1]; a++) {
                        int n1 = NB4[s1][a];
                        for (int b = 0; b < NB4_LEN[s2]; b++) {
                            if (n1 == NB4[s2][b]) is_d2_bridge[n1] = true;
                        }
                    }
                }
            }
        }
    }

    int pad_prio[25] = {0};
    for (int i = 0; i < n_stars; i++) {
        int s = stars[i];
        for (int k = 0; k < NB4_LEN[s]; k++) {
            int nb = NB4[s][k];
            if (grid[nb] == 0) {
                int pr = (is_adj_star[s] || is_d2_bridge[nb]) ? 2 : 1;
                if (pr > pad_prio[nb]) pad_prio[nb] = pr;
            }
        }
    }

    for (int i = 0; i < 25; i++) {
        int v = grid[i];
        if (v == 0) continue;
        for (int k = 0; k < NB4_LEN[i]; k++) {
            int nb = NB4[i][k];
            if (nb <= i) continue;
            int nv = grid[nb];
            if (nv == 0) continue;
            if (nv == v) {
                if (v < STAR_NUM) {
                    if (empty_nb[i] + empty_nb[nb] > 0) open_same_pairs += 8.0 + v * 1.2;
                    else dead_same_pairs += 1;
                }
            } else if ((v == STAR_NUM && nv == 6) || (v == 6 && nv == STAR_NUM)) {
                ladder_links += 6.0;
                if (in_pair[i] && in_pair[nb] && (empty_nb[i] + empty_nb[nb] > 0)) {
                    cascade_pair_bonus += 24.0;
                }
            } else if ((v - nv == 1 || nv - v == 1) && v < STAR_NUM && nv < STAR_NUM) {
                int hi = v > nv ? v : nv;
                ladder_links += 3.0 + hi * 0.7;
                if (in_pair[i] && in_pair[nb] && (empty_nb[i] + empty_nb[nb] > 0)) {
                    cascade_pair_bonus += 10.0 + hi * 1.8;
                }
            }
        }
    }

    int single_cov_mask = 0, double_cov_mask = 0;
    int det_single_mask = 0, det_double_mask = 0;
    int star2_single_mask = 0, star2_double_mask = 0;
    int armed_det_pads[25];
    int n_armed = 0;

    int total_triggers = 0;
    double chain_trigger_bonus = 0.0;
    double star_trigger_bonus = 0.0;
    double dead_pocket_penalty = 0.0;

    int e_trig[25] = {0};
    int e_nb_num[25] = {0};
    int e_empty_deg[25] = {0};

    for (int i = 0; i < 25; i++) {
        if (grid[i] != 0) continue;
        int cnt[7] = {0};
        int pair_mask = 0, nb_mask = 0, star_nbs = 0, e_deg = 0;
        bool paired_star_nb = false;
        int nlen = NB4_LEN[i];
        for (int k = 0; k < nlen; k++) {
            int nb = NB4[i][k];
            int nv = grid[nb];
            if (nv == 0) { e_deg++; continue; }
            nb_mask |= (1 << nv);
            if (in_pair[nb]) pair_mask |= (1 << nv);
            if (nv < STAR_NUM) cnt[nv]++;
            else {
                star_nbs++;
                if (in_pair[nb]) paired_star_nb = true;
            }
        }
        e_empty_deg[i] = e_deg;
        e_nb_num[i] = nb_mask & 0x7E;

        if (cnt[1] >= 2 || cnt[2] >= 2 || cnt[3] >= 2 || cnt[4] >= 2 || cnt[5] >= 2 || cnt[6] >= 2) {
            for (int k = 0; k < nlen; k++) {
                int nb = NB4[i][k];
                int nv = grid[nb];
                if (nv >= 1 && nv <= 6 && cnt[nv] >= 2) bridged[nb] = true;
            }
        }

        double access_scale = (e_deg > 0 || !is_open) ? 1.0 : 0.45;
        double star_access = (eval_mode == 1)
            ? ((e_deg > 0 || !is_open) ? 1.0 : 0.35)
            : ((e_deg > 0 || !is_open) ? 1.0 : (0.45 - 0.10 * HYB_PAD_HYGIENE));

        bool can_trig[7] = {false};
        for (int v = 1; v <= 6; v++) {
            if (cnt[v] >= 2 || (pair_mask & (1 << v))) can_trig[v] = true;
        }

        int pp = pad_prio[i];
        if (pp > 0) {
            if (cnt[6] == 1 && !(pair_mask & (1 << 6))) {
                star_trigger_bonus += (pp == 2 ? 44.0 : 24.0) * star_access;
            } else if (cnt[5] >= 1 && cnt[6] == 0) {
                star_trigger_bonus += (pp == 2 ? 14.0 : 7.0) * star_access;
            }
        }

        bool is_det_pad = (star_nbs >= 2 || paired_star_nb);
        bool is_star2_pad = (!is_det_pad && star_nbs == 1);

        int trig_mask = 0;
        for (int v = 1; v <= 6; v++) {
            if (!can_trig[v]) continue;
            int v_bit = 1 << v;
            trig_mask |= v_bit;
            total_triggers++;

            if (v == 6) {
                if (is_det_pad) {
                    if (eval_mode == 0) {
                        det_single_mask |= v_bit;
                        if (e_deg > 0) det_double_mask |= v_bit;
                        armed_det_pads[n_armed++] = i;
                        double ib = IS_CENTRAL_CROSS[i] ? 24.0 : (IS_INNER_3X3[i] ? 16.0 : 0.0);
                        star_trigger_bonus += (120.0 + ib) * star_access;
                    } else {
                        double ib = IS_INNER_3X3[i] ? 20.0 : 0.0;
                        star_trigger_bonus += (195.0 + ib) * star_access;
                    }
                } else if (is_star2_pad) {
                    if (eval_mode == 0) {
                        star2_single_mask |= v_bit;
                        if (e_deg > 0) star2_double_mask |= v_bit;
                        star_trigger_bonus += 65.0 * star_access;
                    } else {
                        star_trigger_bonus += 86.0 * star_access;
                    }
                } else if (n_stars >= 1) {
                    star_trigger_bonus -= 42.0 * star_disc * access_scale;
                } else {
                    if (eval_mode == 0 && IS_CENTRAL_CROSS[i]) star_trigger_bonus += 28.0 * access_scale;
                    else if (IS_INNER_3X3[i]) star_trigger_bonus += 24.0 * access_scale;
                    else if (IS_CORNER[i]) star_trigger_bonus -= 16.0 * access_scale;
                }
            } else {
                int nxt = v + 1;
                int nxt_bit = 1 << nxt;
                if (nb_mask & nxt_bit) {
                    if (can_trig[nxt]) {
                        chain_trigger_bonus += CHAIN2_BONUS[v] * access_scale;
                        if (nxt == 6) {
                            if (is_det_pad) {
                                if (eval_mode == 0) {
                                    det_single_mask |= v_bit;
                                    if (e_deg > 0) det_double_mask |= v_bit;
                                    armed_det_pads[n_armed++] = i;
                                    star_trigger_bonus += 75.0 * star_access;
                                } else {
                                    star_trigger_bonus += 120.0 * star_access;
                                }
                            } else if (is_star2_pad) {
                                if (eval_mode == 0) {
                                    star2_single_mask |= v_bit;
                                    if (e_deg > 0) star2_double_mask |= v_bit;
                                    star_trigger_bonus += 48.0 * star_access;
                                } else {
                                    star_trigger_bonus += 54.0 * star_access;
                                }
                            } else if (n_stars >= 1) {
                                star_trigger_bonus -= 22.0 * star_disc * access_scale;
                            }
                        } else {
                            int nxt2 = nxt + 1;
                            int nxt2_bit = 1 << nxt2;
                            if (can_trig[nxt2]) {
                                chain_trigger_bonus += 22.0 * access_scale;
                                if (eval_mode == 0 && nxt2 == 6) {
                                    if (is_det_pad) {
                                        det_single_mask |= v_bit;
                                        if (e_deg > 0) det_double_mask |= v_bit;
                                        armed_det_pads[n_armed++] = i;
                                        star_trigger_bonus += 55.0 * star_access;
                                    } else if (is_star2_pad) {
                                        star2_single_mask |= v_bit;
                                        if (e_deg > 0) star2_double_mask |= v_bit;
                                        star_trigger_bonus += 30.0 * star_access;
                                    }
                                }
                            } else if (nb_mask & nxt2_bit) {
                                chain_trigger_bonus += 10.0 * access_scale;
                            }
                        }
                    } else {
                        chain_trigger_bonus += CHAIN1_BONUS[v] * access_scale;
                    }
                }
            }
        }

        e_trig[i] = trig_mask;
        if (trig_mask) {
            single_cov_mask |= trig_mask;
            if (e_deg > 0) double_cov_mask |= trig_mask;
        } else if (e_deg == 0) {
            int distinct_occ = POPCOUNT8[nb_mask & 0xFF];
            if (is_open) {
                if (distinct_occ == nlen && nlen == 4) dead_pocket_penalty += 17.0 + 15.0 * pressure;
                else if (distinct_occ == nlen && nlen == 3) dead_pocket_penalty += 11.0 + 10.0 * pressure;
                else dead_pocket_penalty += 7.0 + 7.0 * pressure;
            } else {
                if (distinct_occ >= 3 && distinct_occ == nlen) dead_pocket_penalty += 6.0 + 6.0 * pressure;
            }
        }
    }

    if (eval_mode == 0) {
        if (det_single_mask) {
            int kds = POPCOUNT8[det_single_mask];
            int kdd = POPCOUNT8[det_double_mask];
            double pb = is_open ? (kds / 18.0 + (2.0 / 3.0) * DOUBLE_HIT_PROB[kdd]) : ISLAND_MERGE_PROB[kds];
            star_trigger_bonus += pb * (260.0 + 70.0 * pressure);
        }
        if (star2_single_mask) {
            int ks2s = POPCOUNT8[star2_single_mask];
            int ks2d = POPCOUNT8[star2_double_mask];
            double ps2 = is_open ? (ks2s / 18.0 + (2.0 / 3.0) * DOUBLE_HIT_PROB[ks2d]) : ISLAND_MERGE_PROB[ks2s];
            star_trigger_bonus += ps2 * 60.0;
        }
        if (n_armed > 0) {
            int best_pad = armed_det_pads[0];
            for (int a = 1; a < n_armed; a++) {
                if (DIST_CENTER[armed_det_pads[a]] < DIST_CENTER[best_pad]) best_pad = armed_det_pads[a];
            }
            bool in_zone[25] = {false};
            for (int k = 0; k < AREA3_LEN[best_pad]; k++) in_zone[AREA3[best_pad][k]] = true;
            double rim_b = 0.0, fod_b = 0.0;
            for (int i = 0; i < 25; i++) {
                int v = grid[i];
                if (v == 0) continue;
                if (!in_zone[i]) {
                    if (v == 6) rim_b += 14.0;
                    else if (v == 5) rim_b += 7.5;
                } else {
                    if (v >= 1 && v <= 4) fod_b += 3.5;
                }
            }
            if (rim_b > 45.0) rim_b = 45.0;
            if (fod_b > 21.0) fod_b = 21.0;
            star_trigger_bonus += rim_b * HYB_RIM_FUEL + fod_b;
        }
    }

    /* Pass 2b: Double-piece ergonomics */
    double ergonomic_bonus = 0.0;
    if (is_open) {
        for (int i = 0; i < 25; i++) {
            int t1 = e_trig[i];
            if (t1 == 0 || e_empty_deg[i] == 0) continue;
            int comp_trig = 0, comp_match = 0, max_comp_deg = 0;
            for (int k = 0; k < NB4_LEN[i]; k++) {
                int nb = NB4[i][k];
                if (grid[nb] != 0) continue;
                comp_trig |= e_trig[nb];
                comp_match |= e_nb_num[nb];
                if (e_empty_deg[nb] > max_comp_deg) max_comp_deg = e_empty_deg[nb];
            }
            int t1_cnt = POPCOUNT8[t1];
            int dual_k = (t1_cnt >= 2) ? POPCOUNT8[comp_trig] : POPCOUNT8[comp_trig & ~t1];
            int match_k = (t1_cnt == 1) ? POPCOUNT8[comp_match & ~t1] : POPCOUNT8[comp_match];
            if (match_k > 3) match_k = 3;
            ergonomic_bonus += dual_k * 5.0 + match_k * 2.2 + (max_comp_deg >= 2 ? 3.0 : -2.5);
        }
        int clean_slots = 0;
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (grid[a] == 0 && grid[b] == 0 && e_trig[a] == 0 && e_trig[b] == 0) {
                int na = e_nb_num[a], nb_m = e_nb_num[b];
                if (na && nb_m && POPCOUNT8[na | nb_m] >= 2) clean_slots++;
            }
        }
        if (clean_slots > 6) clean_slots = 6;
        ergonomic_bonus += clean_slots * 2.0;
    }

    int k_single = POPCOUNT8[single_cov_mask];
    int k_double = POPCOUNT8[double_cov_mask];
    double p_merge = is_open ? (k_single / 18.0 + (2.0 / 3.0) * DOUBLE_HIT_PROB[k_double]) : ISLAND_MERGE_PROB[k_single];
    val += p_merge * (115.0 + 145.0 * pressure);

    int extra_trig = total_triggers - k_single;
    if (extra_trig > 0) val += (extra_trig > 6 ? 6 : extra_trig) * 4.0;

    int active_high = is_open ? double_cov_mask : single_cov_mask;
    if (active_high & (1 << 4)) val += 6.0;
    else if (single_cov_mask & (1 << 4)) val += 2.5;
    if (active_high & (1 << 5)) val += 12.0;
    else if (single_cov_mask & (1 << 5)) val += 5.0;
    if (n_stars == 0) {
        if (active_high & (1 << 6)) val += 18.0;
        else if (single_cov_mask & (1 << 6)) val += 7.5;
    } else if (pressure > 0.5 && (active_high & (1 << 6))) {
        val += 10.0 * pressure;
    }

    val += chain_trigger_bonus + star_trigger_bonus + ergonomic_bonus - dead_pocket_penalty;

    /* Pass 4: Tile potential & 5/6 gravity funnel */
    int pad_list[25];
    int n_pads = 0;
    if (eval_mode == 1 || HYB_TILE5_FUNNEL > 0.0) {
        for (int i = 0; i < 25; i++) if (pad_prio[i] == 2) pad_list[n_pads++] = i;
    }
    if (n_pads == 0) {
        for (int i = 0; i < 25; i++) if (pad_prio[i] > 0) pad_list[n_pads++] = i;
    }

    /* Mechanism 2: Oxygen gate (drop long-term hoarding when low oxygen & no armed det pad) */
    double oxy_gate = 1.0;
    if (TRD_OXYGEN_STRENGTH > 0.0 && det_single_mask == 0) {
        oxy_gate = 1.0 - TRD_OXYGEN_STRENGTH * (1.0 - breath);
    }
    double eff_pad_hygiene = HYB_PAD_HYGIENE * oxy_gate;

    double tile_value = 0.0, center_pull = 0.0;
    for (int i = 0; i < 25; i++) {
        int v = grid[i];
        if (v == 0 || v == STAR_NUM) continue;
        bool sup = in_pair[i] || has_feeder[i] || bridged[i];
        int e_nb = empty_nb[i];
        if (v <= 4) {
            if (sup || has_ladder[i]) tile_value += LOW_TILE_POT[v];
            else tile_value += LOW_TILE_POT[v] * 0.4 - (e_nb == 0 ? 6.0 : 2.0);
        } else if (v == 5) {
            if (sup) {
                tile_value += 15.0 * (1.0 - 0.25 * pressure) * oxy_gate;
                center_pull += (4 - DIST_CENTER[i]) * 1.8 * oxy_gate;
            } else {
                tile_value -= (6.0 + 14.0 * pressure) + (e_nb == 0 ? 8.0 : 0.0);
            }
            double f5_w = (eval_mode == 1) ? 1.0 : (HYB_TILE5_FUNNEL * oxy_gate);
            if (f5_w > 0.0 && n_pads > 0) {
                int ix = i % 5, iy = i / 5, best_d = 99;
                for (int p = 0; p < n_pads; p++) {
                    int px = pad_list[p] % 5, py = pad_list[p] / 5;
                    int d = (ix > px ? ix - px : px - ix) + (iy > py ? iy - py : py - iy);
                    if (d < best_d) best_d = d;
                }
                if (best_d == 1) tile_value += 6.0 * f5_w;
                else if (best_d == 2) tile_value += 2.0 * f5_w;
            }
        } else { /* v == 6 */
            if (sup || has_ladder[i]) {
                tile_value += 21.0 * (1.0 - 0.25 * pressure) * oxy_gate;
                center_pull += (4 - DIST_CENTER[i]) * 3.0 * oxy_gate;
            } else {
                tile_value -= (10.0 + 20.0 * pressure) + (e_nb == 0 ? 12.0 : 0.0);
            }
            if (n_pads > 0) {
                int ix = i % 5, iy = i / 5, best_d = 99;
                for (int p = 0; p < n_pads; p++) {
                    int px = pad_list[p] % 5, py = pad_list[p] / 5;
                    int d = (ix > px ? ix - px : px - ix) + (iy > py ? iy - py : py - iy);
                    if (d < best_d) best_d = d;
                }
                if (best_d == 1) tile_value += 15.0 * oxy_gate;
                else if (best_d >= 3) tile_value -= (best_d - 2) * 9.0 * star_disc;
            }
        }
    }

    /* Pass 5: Star convergence */
    double pad_pen_scale = 0.5 + 0.5 * star_disc;
    if (n_stars == 1) {
        int s0 = stars[0];
        val += 28.0 + (4 - DIST_CENTER[s0]) * 6.0;
        if (eval_mode == 0 && IS_CENTRAL_CROSS[s0]) val += 8.0;
        if (IS_CORNER[s0]) val -= 16.0;
        if (eval_mode == 1) {
            int dbl_p = 0;
            for (int k = 0; k < NB4_LEN[s0]; k++) {
                int nb = NB4[s0][k];
                if (grid[nb] == 0 && e_empty_deg[nb] >= 1) dbl_p++;
            }
            if (empty_nb[s0] == 0) val -= 52.0;
            else if (is_open && dbl_p == 0) val -= 14.0 * pad_pen_scale;
            else if (dbl_p >= 2) val += 20.0;
            else if (dbl_p == 1) val += 8.0;
        } else {
            double base_1s = (empty_nb[s0] == 0) ? -48.0 : ((empty_nb[s0] >= 2) ? 14.0 : 0.0);
            if (eff_pad_hygiene > 0.0) {
                int dbl_p = 0;
                for (int k = 0; k < NB4_LEN[s0]; k++) {
                    int nb = NB4[s0][k];
                    if (grid[nb] == 0 && e_empty_deg[nb] >= 1) dbl_p++;
                }
                double anti_1s = (empty_nb[s0] == 0) ? -52.0
                    : ((is_open && dbl_p == 0) ? (-14.0 * pad_pen_scale)
                    : ((dbl_p >= 2) ? 20.0 : ((dbl_p == 1) ? 8.0 : 0.0)));
                val += base_1s + eff_pad_hygiene * (anti_1s - base_1s);
            } else {
                val += base_1s;
            }
        }
    } else if (n_stars >= 2) {
        if (n_stars >= 3) val -= (n_stars - 2) * (125.0 * star_disc + 25.0) * HYB_STAR3_SCALE;
        if (eval_mode == 1) {
            int dbl_det = 0, sgl_det = 0;
            for (int i = 0; i < 25; i++) {
                if (pad_prio[i] == 2) {
                    if (e_empty_deg[i] >= 1) dbl_det++;
                    else sgl_det++;
                }
            }
            if (dbl_det > 0) val += (dbl_det > 3 ? 3 : dbl_det) * 18.0 + (sgl_det > 2 ? 2 : sgl_det) * 6.0;
            else if (sgl_det > 0) val += (sgl_det > 2 ? 2 : sgl_det) * 6.0 - (is_open ? 10.0 * pad_pen_scale : 0.0);
        } else {
            int det_p = 0;
            for (int i = 0; i < 25; i++) if (pad_prio[i] == 2) det_p++;
            if (det_p > 3) det_p = 3;
            double base_2s = det_p * 14.0;
            if (eff_pad_hygiene > 0.0) {
                int dbl_det = 0, sgl_det = 0;
                for (int i = 0; i < 25; i++) {
                    if (pad_prio[i] == 2) {
                        if (e_empty_deg[i] >= 1) dbl_det++;
                        else sgl_det++;
                    }
                }
                double anti_2s = 0.0;
                if (dbl_det > 0) anti_2s = (dbl_det > 3 ? 3 : dbl_det) * 18.0 + (sgl_det > 2 ? 2 : sgl_det) * 6.0;
                else if (sgl_det > 0) anti_2s = (sgl_det > 2 ? 2 : sgl_det) * 6.0 - (is_open ? 10.0 * pad_pen_scale : 0.0);
                val += base_2s + eff_pad_hygiene * (anti_2s - base_2s);
            } else {
                val += base_2s;
            }
        }

        for (int i = 0; i < n_stars; i++) {
            int s = stars[i];
            val += 15.0 + (4 - DIST_CENTER[s]) * 4.0;
            if (IS_CORNER[s]) val -= 12.0;
            if (empty_nb[s] == 0) val -= 28.0;
        }
        for (int i = 0; i < n_stars; i++) {
            int s1 = stars[i], x1 = s1 % 5, y1 = s1 / 5;
            for (int j = i + 1; j < n_stars; j++) {
                int s2 = stars[j], x2 = s2 % 5, y2 = s2 / 5;
                int d = (x1 > x2 ? x1 - x2 : x2 - x1) + (y1 > y2 ? y1 - y2 : y2 - y1);
                if (d == 1) {
                    val += (empty_nb[s1] + empty_nb[s2] > 0) ? 118.0 : -58.0;
                } else if (d == 2) {
                    int open_e = 0, has_6 = 0;
                    for (int a = 0; a < NB4_LEN[s1]; a++) {
                        int n1 = NB4[s1][a];
                        for (int b = 0; b < NB4_LEN[s2]; b++) {
                            if (n1 == NB4[s2][b]) {
                                if (grid[n1] == 0) open_e++;
                                else if (grid[n1] == 6) has_6++;
                            }
                        }
                    }
                    if (open_e > 0) val += 24.0;
                    else if (has_6 > 0) val -= 6.0;
                    else val -= 42.0 + 18.0 * pressure;
                } else {
                    val -= (46.0 * star_disc + 18.0) * (d - 1);
                }
            }
        }
        for (int i = 0; i < 25; i++) {
            if (is_d2_bridge[i] && grid[i] >= 1 && grid[i] <= 5) val -= 24.0;
        }
    }

    /* Pass 6: Local 3x3 entropy */
    double entropy_adj = 0.0;
    double clash_w = 1.2 + 0.8 * pressure;
    for (int p = 0; p < 9; p++) {
        int mask = 0, occ = 0;
        for (int j = 0; j < 9; j++) {
            int pv = grid[PATCHES_3X3[p][j]];
            if (pv != 0) { occ++; mask |= (1 << pv); }
        }
        if (occ >= 4) {
            int distinct = POPCOUNT8[mask & 0xFF];
            if (distinct >= 4) entropy_adj -= (distinct - 3) * (distinct - 2) * clash_w;
            else if (distinct <= 2) entropy_adj += 2.5;
        }
    }

    val += open_same_pairs - dead_same_pairs * (10.0 + 6.0 * pressure);
    val += ladder_links + cascade_pair_bonus + tile_value + center_pull + entropy_adj;
    return val;
}

/* Transposition Table Entry */
typedef struct {
    uint64_t key_a;
    uint64_t key_b;
    double value;
    int8_t depth;
    int8_t eval_mode;
    uint16_t gen;
} TTEntry;

static TTEntry TT[TT_SIZE];
static uint16_t TT_GEN = 1;

/* Configurable 2-ply DP reroll chip-cost parameters */
static double RR_BASE3 = 145.0;
static double RR_BASE2 = 185.0;
static double RR_BASE1 = 275.0;
static double RR_SPACE_SLOPE = 28.0;
static double RR_ISLAND_COST = 18.0;
static int RR_MAX_EMPTY = 11;
static int RR_MAX_DELTA = 21;

void c_set_reroll_params(
    double base3,
    double base2,
    double base1,
    double space_slope,
    double island_cost,
    int max_empty,
    int max_delta
) {
    RR_BASE3 = base3;
    RR_BASE2 = base2;
    RR_BASE1 = base1;
    RR_SPACE_SLOPE = space_slope;
    RR_ISLAND_COST = island_cost;
    RR_MAX_EMPTY = max_empty;
    RR_MAX_DELTA = max_delta;
}

static inline void compute_hash(const int8_t *grid, uint64_t *ha, uint64_t *hb) {
    uint64_t a = 0, b = 0;
    for (int i = 0; i < 25; i++) {
        int v = grid[i];
        a ^= ZOBRIST_A[i][v];
        b ^= ZOBRIST_B[i][v];
    }
    *ha = a;
    *hb = b;
}

typedef struct {
    double v;
    int i1, n1, i2, n2;
    CState ns;
    int delta, blasts, cleared;
} CandMove;

static void sort_top_k(CandMove *arr, int n, int k) {
    if (k > n) k = n;
    for (int i = 0; i < k; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) {
            if (arr[j].v > arr[best].v) best = j;
        }
        if (best != i) {
            CandMove tmp = arr[i];
            arr[i] = arr[best];
            arr[best] = tmp;
        }
    }
}

/* Recursive Expectimax Chance Node with Zobrist Transposition Table */
static double chance_node(
    const CState *st,
    int depth,        /* 1 = 1-ply leaf, 2 = 2-ply, 3 = 3-ply */
    int beam_inner,
    double discount,
    int eval_mode
) {
    if (st->empty_count == 0) return -100000.0;

    uint64_t ha, hb;
    compute_hash(st->grid, &ha, &hb);
    TTEntry *slot = &TT[ha & TT_MASK];
    if (slot->gen == TT_GEN && slot->key_a == ha && slot->key_b == hb &&
        slot->depth == depth && slot->eval_mode == eval_mode) {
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
    double ev = 0.0;
    double out_q[21];
    double out_p[21];
    bool use_cvar = (TRD_RISK_LAMBDA > 0.0 && st->empty_count <= TRD_RISK_MAX_EMPTY);

    for (int o = 0; o < n_out; o++) {
        int is_d = outcomes[o].is_double;
        int n1 = outcomes[o].n1;
        int n2 = outcomes[o].n2;
        double prob = outcomes[o].prob;
        double best_outcome_q;

        if (depth <= 1) {
            double best_v = -1e18;
            CState ns;
            int d, b, c;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    c_apply_placement(st, empties[k], n1, -1, 0, &ns, &d, &b, &c);
                    double v = c_eval_afterstate(&ns, d, b, c, eval_mode);
                    if (v > best_v) best_v = v;
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &ns, &d, &b, &c);
                    double v1 = c_eval_afterstate(&ns, d, b, c, eval_mode);
                    if (v1 > best_v) best_v = v1;
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &ns, &d, &b, &c);
                    double v2 = c_eval_afterstate(&ns, d, b, c, eval_mode);
                    if (v2 > best_v) best_v = v2;
                }
            }
            best_outcome_q = best_v;
        } else {
            CandMove cands[80];
            int nc = 0;
            if (!is_d) {
                for (int k = 0; k < n_emp; k++) {
                    CandMove *cm = &cands[nc++];
                    c_apply_placement(st, empties[k], n1, -1, 0, &cm->ns, &cm->delta, &cm->blasts, &cm->cleared);
                    cm->v = c_eval_afterstate(&cm->ns, cm->delta, cm->blasts, cm->cleared, eval_mode);
                }
            } else {
                for (int k = 0; k < n_adj; k++) {
                    CandMove *cm1 = &cands[nc++];
                    c_apply_placement(st, adj_a[k], n1, adj_b[k], n2, &cm1->ns, &cm1->delta, &cm1->blasts, &cm1->cleared);
                    cm1->v = c_eval_afterstate(&cm1->ns, cm1->delta, cm1->blasts, cm1->cleared, eval_mode);

                    CandMove *cm2 = &cands[nc++];
                    c_apply_placement(st, adj_b[k], n1, adj_a[k], n2, &cm2->ns, &cm2->delta, &cm2->blasts, &cm2->cleared);
                    cm2->v = c_eval_afterstate(&cm2->ns, cm2->delta, cm2->blasts, cm2->cleared, eval_mode);
                }
            }
            int topk = beam_inner < nc ? beam_inner : nc;
            sort_top_k(cands, nc, topk);
            double best_q = -1e18;
            for (int k = 0; k < topk; k++) {
                CandMove *cm = &cands[k];
                double q;
                if (cm->ns.empty_count == 0) {
                    q = -100000.0 + cm->delta * 10.5;
                } else {
                    int byst = cm->cleared - cm->blasts;
                    if (byst < 0) byst = 0;
                    double imm = cm->delta * 10.5 + cm->blasts * 240.0 + byst * 36.0;
                    q = imm + discount * chance_node(&cm->ns, depth - 1, 2, discount, eval_mode);
                }
                if (q > best_q) best_q = q;
            }
            best_outcome_q = best_q;
        }
        ev += prob * best_outcome_q;
        if (use_cvar) {
            out_q[o] = best_outcome_q;
            out_p[o] = prob;
        }
    }

    /* Mechanism 3: Risk-averse CVaR tail blending in chance nodes */
    if (use_cvar) {
        for (int i = 1; i < n_out; i++) {
            double kq = out_q[i], kp = out_p[i];
            int j = i - 1;
            while (j >= 0 && out_q[j] > kq) {
                out_q[j + 1] = out_q[j];
                out_p[j + 1] = out_p[j];
                j--;
            }
            out_q[j + 1] = kq;
            out_p[j + 1] = kp;
        }
        double rem = TRD_RISK_ALPHA;
        double cvar_sum = 0.0;
        for (int i = 0; i < n_out && rem > 1e-12; i++) {
            double take = (out_p[i] < rem) ? out_p[i] : rem;
            cvar_sum += take * out_q[i];
            rem -= take;
        }
        double cvar_q = cvar_sum / TRD_RISK_ALPHA;
        ev = (1.0 - TRD_RISK_LAMBDA) * ev + TRD_RISK_LAMBDA * cvar_q;
    }

    slot->key_a = ha;
    slot->key_b = hb;
    slot->value = ev;
    slot->depth = (int8_t)depth;
    slot->eval_mode = (int8_t)eval_mode;
    slot->gen = TT_GEN;
    return ev;
}

/*
 * Main entry point called from Python via ctypes:
 * Returns:
 *   0 = place_single (out_i1)
 *   1 = place_pair   (out_i1, out_i2)
 *   2 = reroll
 */
int c_select_action(
    const int8_t *grid_in,
    const int32_t *tags_in,
    int32_t next_tag,
    int32_t empty_count,
    int is_double,
    int num1,
    int num2,
    int rerolls_left,
    int eval_mode,       /* 0 = continuity, 1 = antistrand */
    int search_mode,     /* 1 = fast 2-ply, 2 = full 3-ply + endgame 4-ply */
    double discount,
    int *out_i1,
    int *out_i2
) {
    init_tables();
    TT_GEN++;
    if (TT_GEN == 0) {
        memset(TT, 0, sizeof(TT));
        TT_GEN = 1;
    }

    CState root;
    memcpy(root.grid, grid_in, 25);
    memcpy(root.tags, tags_in, 25 * sizeof(int32_t));
    root.next_tag = next_tag;
    root.empty_count = empty_count;

    CandMove cands[80];
    int nc = 0;
    bool has_adj = false;

    if (!is_double) {
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            if (root.grid[ADJ_EDGES[e][0]] == 0 && root.grid[ADJ_EDGES[e][1]] == 0) {
                has_adj = true;
                break;
            }
        }
        for (int i = 0; i < 25; i++) {
            if (root.grid[i] != 0) continue;
            CandMove *cm = &cands[nc++];
            cm->i1 = i; cm->n1 = num1; cm->i2 = -1; cm->n2 = 0;
            c_apply_placement(&root, i, num1, -1, 0, &cm->ns, &cm->delta, &cm->blasts, &cm->cleared);
            cm->v = c_eval_afterstate(&cm->ns, cm->delta, cm->blasts, cm->cleared, eval_mode);
        }
    } else {
        has_adj = true;
        for (int e = 0; e < NUM_ADJ_EDGES; e++) {
            int a = ADJ_EDGES[e][0], b = ADJ_EDGES[e][1];
            if (root.grid[a] == 0 && root.grid[b] == 0) {
                CandMove *cm1 = &cands[nc++];
                cm1->i1 = a; cm1->n1 = num1; cm1->i2 = b; cm1->n2 = num2;
                c_apply_placement(&root, a, num1, b, num2, &cm1->ns, &cm1->delta, &cm1->blasts, &cm1->cleared);
                cm1->v = c_eval_afterstate(&cm1->ns, cm1->delta, cm1->blasts, cm1->cleared, eval_mode);

                CandMove *cm2 = &cands[nc++];
                cm2->i1 = b; cm2->n1 = num1; cm2->i2 = a; cm2->n2 = num2;
                c_apply_placement(&root, b, num1, a, num2, &cm2->ns, &cm2->delta, &cm2->blasts, &cm2->cleared);
                cm2->v = c_eval_afterstate(&cm2->ns, cm2->delta, cm2->blasts, cm2->cleared, eval_mode);
            }
        }
    }

    int beam_root = (empty_count <= 9) ? 16 : 12;
    if (beam_root > nc) beam_root = nc;
    sort_top_k(cands, nc, beam_root);

    /* Deduplicate identical afterstate grids in top beam */
    int uniq_idx[20];
    int n_uniq = 0;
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

    /*
     * Uniform-Depth Multi-Stage Beam Search (Zero Cross-Depth Scale Distortion):
     *   Stage 1 (2-ply): Evaluate ALL n_uniq root candidates uniformly at d_next = 1.
     *   Stage 2 (3-ply): Re-evaluate top-K2 non-lethal candidates uniformly at d_next = 2.
     *   Stage 3 (4-ply): In tight endgames (empty <= 5, search_mode >= 2),
     *                    re-evaluate top-K3 non-lethal candidates uniformly at d_next = 3.
     */
    double q2_vals[20];
    int stage1_order[20];
    for (int ui = 0; ui < n_uniq; ui++) {
        CandMove *cm = &cands[uniq_idx[ui]];
        double q2;
        if (cm->ns.empty_count == 0) {
            q2 = -100000.0 + cm->delta * 10.5;
        } else {
            int byst = cm->cleared - cm->blasts;
            if (byst < 0) byst = 0;
            double imm = cm->delta * 10.5 + cm->blasts * 240.0 + byst * 36.0;
            q2 = imm + discount * chance_node(&cm->ns, 1, 2, discount, eval_mode);
        }
        q2_vals[ui] = q2;
        stage1_order[ui] = ui;
    }

    /* Sort stage1_order descending by exact 2-ply q2 */
    for (int i = 0; i < n_uniq; i++) {
        int best = i;
        for (int j = i + 1; j < n_uniq; j++) {
            if (q2_vals[stage1_order[j]] > q2_vals[stage1_order[best]]) best = j;
        }
        if (best != i) {
            int tmp = stage1_order[i];
            stage1_order[i] = stage1_order[best];
            stage1_order[best] = tmp;
        }
    }

    int best_ui = stage1_order[0];

    /* Collect non-lethal candidates ranked by exact 2-ply q2 */
    int alive_order[20];
    int n_alive = 0;
    for (int i = 0; i < n_uniq; i++) {
        int ui = stage1_order[i];
        if (cands[uniq_idx[ui]].ns.empty_count > 0) {
            alive_order[n_alive++] = ui;
        }
    }

    bool do_3ply = (n_alive >= 2) && (
        (search_mode == 1 && empty_count <= 7) ||
        (search_mode >= 2)
    );

    if (do_3ply) {
        int k3 = (search_mode == 1) ? 5 : SRCH_K3_FULL;
        if (k3 > n_alive) k3 = n_alive;
        int b_in3 = (search_mode >= 2 && empty_count <= 9) ? 4 : 3;

        double q3_vals[20];
        int stage2_order[20];
        for (int i = 0; i < k3; i++) {
            int ui = alive_order[i];
            CandMove *cm = &cands[uniq_idx[ui]];
            int byst = cm->cleared - cm->blasts;
            if (byst < 0) byst = 0;
            double imm = cm->delta * 10.5 + cm->blasts * 240.0 + byst * 36.0;
            q3_vals[i] = imm + discount * chance_node(&cm->ns, 2, b_in3, discount, eval_mode);
            stage2_order[i] = i;
        }

        /* Sort stage2_order descending by uniform 3-ply q3 */
        for (int i = 0; i < k3; i++) {
            int best = i;
            for (int j = i + 1; j < k3; j++) {
                if (q3_vals[stage2_order[j]] > q3_vals[stage2_order[best]]) best = j;
            }
            if (best != i) {
                int tmp = stage2_order[i];
                stage2_order[i] = stage2_order[best];
                stage2_order[best] = tmp;
            }
        }

        best_ui = alive_order[stage2_order[0]];

        /* Stage 3 (TRUE 4-ply endgame): uniform d_next = 3 over top-k4 from 3-ply */
        if (search_mode >= 2 && empty_count <= SRCH_4PLY_EMPTY) {
            int k4 = k3 < SRCH_K4_END ? k3 : SRCH_K4_END;
            double best_q4 = -1e18;
            for (int i = 0; i < k4; i++) {
                int ui = alive_order[stage2_order[i]];
                CandMove *cm = &cands[uniq_idx[ui]];
                int byst = cm->cleared - cm->blasts;
                if (byst < 0) byst = 0;
                double imm = cm->delta * 10.5 + cm->blasts * 240.0 + byst * 36.0;
                double q4 = imm + discount * chance_node(&cm->ns, 3, 2, discount, eval_mode);
                if (q4 > best_q4) {
                    best_q4 = q4;
                    best_ui = ui;
                }
            }
        }
    }

    CandMove *best_cm = &cands[uniq_idx[best_ui]];

    /* True 2-Ply Exact-EV Reroll Decision (strictly apples-to-apples 2-ply vs 2-ply!) */
    if (rerolls_left > 0) {
        if (best_cm->ns.empty_count == 0) {
            return 2; /* Always escape guaranteed lethal */
        }
        if (empty_count <= RR_MAX_EMPTY && best_cm->delta < RR_MAX_DELTA) {
            double reroll_q2 = chance_node(&root, 2, 3, discount, eval_mode);
            double cur_q2 = q2_vals[best_ui];
            double gain = reroll_q2 - cur_q2;

            /* Dynamic-programming option-value chip cost:
             * scaled to 2-ply Q magnitude (1.0 + discount ~ 1.9x of 1-ply) */
            double base_c = (rerolls_left >= 3) ? RR_BASE3 : ((rerolls_left == 2) ? RR_BASE2 : RR_BASE1);
            double space_c = (empty_count > 5 ? (double)(empty_count - 5) * RR_SPACE_SLOPE : 0.0);
            double island_c = has_adj ? 0.0 : RR_ISLAND_COST;
            double chip_cost = base_c + space_c + island_c;

            if (gain > chip_cost) {
                return 2;
            }
        }
    }

    *out_i1 = best_cm->i1;
    *out_i2 = best_cm->i2;
    return is_double ? 1 : 0;
}
