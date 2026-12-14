/*
 * v5_tiny_net.h: Self-contained 5x5 D4-Symmetric Tiny Spatial ConvNet (18,141 params, ~72 KB)
 * Shared bit-exact between e031_train_v5_nets.c and td_v4_2.c.
 *
 * Requires td_v4_2.c topology/helpers (NB4, NB4_LEN, NB4_MASK, AREA3, AREA3_LEN,
 * ADJ_EDGES, NUM_ADJ_EDGES, SYM8, MANHATTAN, STAR_NUM, has_same_neighbor, extract_v6_signals).
 */

#ifndef V5_TINY_NET_H
#define V5_TINY_NET_H

#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define V5_MAGIC 0x554E5435U /* "UNT5" */

#define V5_C_IN  11
#define V5_C_H1  24
#define V5_C_H2  24
#define V5_C_P   4
#define V5_G_IN  13
#define V5_F_DIM (25 * V5_C_P + V5_C_H2 + V5_C_H2 + V5_G_IN) /* 161 */
#define V5_H_FC  64

typedef struct {
    float w1[V5_C_H1][V5_C_IN][9];   float b1[V5_C_H1];
    float w2[V5_C_H2][V5_C_H1][9];   float b2[V5_C_H2];
    float w3[V5_C_P][V5_C_H2];       float b3[V5_C_P];
    float wf1[V5_H_FC][V5_F_DIM];    float bf1[V5_H_FC];
    float wf2[V5_H_FC];              float bf2;
} V5TinyNet;

#define V5_NET_N_PARAMS ((int)(sizeof(V5TinyNet) / sizeof(float)))

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t net_kind; /* 1 = cycle_oracle (logit), 2 = resid_value (delta) */
    float out_scale;
} V5NetHeader;

typedef struct {
    float x[25][V5_C_IN];
    float glob[V5_G_IN];
    float h1[25][V5_C_H1];
    float h2[25][V5_C_H2];
    float p3[25][V5_C_P];
    int max_idx[V5_C_H2];
    float feat[V5_F_DIM];
    float fc1[V5_H_FC];
    float out;
} V5NetCache;

static inline int v5_count_adj_empty(const int8_t *g) {
    int c = 0;
    for (int e = 0; e < NUM_ADJ_EDGES; e++) {
        if (g[ADJ_EDGES[e][0]] == 0 && g[ADJ_EDGES[e][1]] == 0) c++;
    }
    return c;
}

static inline void v5_extract_star_socket(
    const int8_t *g,
    int *out_n_stars, int *out_star_comps, int *out_iso_stars,
    int *out_sock_n, int *out_sock_feed
) {
    int star_pos[25], n_stars = 0;
    for (int i = 0; i < 25; i++) {
        if (g[i] == STAR_NUM) star_pos[n_stars++] = i;
    }
    int star_comps = 0, iso_stars = 0;
    if (n_stars == 1) {
        star_comps = 1; iso_stars = 1;
    } else if (n_stars >= 2) {
        uint8_t parent[25], sz[25];
        for (int i = 0; i < n_stars; i++) { parent[i] = (uint8_t)i; sz[i] = 1; }
        for (int i = 0; i < n_stars; i++) {
            for (int j = i + 1; j < n_stars; j++) {
                if (MANHATTAN[star_pos[i]][star_pos[j]] == 1) {
                    uint8_t ri = (uint8_t)i; while (parent[ri] != ri) ri = parent[ri];
                    uint8_t rj = (uint8_t)j; while (parent[rj] != rj) rj = parent[rj];
                    if (ri != rj) { parent[rj] = ri; sz[ri] = (uint8_t)(sz[ri] + sz[rj]); }
                }
            }
        }
        for (int i = 0; i < n_stars; i++) {
            if (parent[i] == (uint8_t)i) {
                star_comps++;
                if (sz[i] == 1) iso_stars++;
            }
        }
    }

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
            if (n6 >= 2) sock_feed++;
            else if (n6 == 1) {
                for (int k = 0; k < nlen; k++) {
                    int nb = NB4[i][k];
                    if (g[nb] == 6 && has_same_neighbor(g, nb, 6)) { sock_feed++; break; }
                }
            }
        }
    }
    *out_n_stars = n_stars;
    *out_star_comps = star_comps;
    *out_iso_stars = iso_stars;
    *out_sock_n = sock_n;
    *out_sock_feed = sock_feed;
}

static inline void v5_encode_board_sym(
    const int8_t *g_raw, int rr_left, int sym,
    float x[25][V5_C_IN], float glob[V5_G_IN]
) {
    int8_t g[25];
    for (int i = 0; i < 25; i++) g[i] = g_raw[SYM8[sym][i]];

    int empty_cnt = 0;
    for (int i = 0; i < 25; i++) {
        memset(x[i], 0, V5_C_IN * sizeof(float));
        int v = g[i];
        if (v < 0) v = 0; else if (v > 7) v = 7;
        x[i][v] = 1.0f;
        if (v == 0) {
            empty_cnt++;
            bool adj_star = false;
            int nlen = NB4_LEN[i];
            for (int k = 0; k < nlen; k++) {
                if (g[NB4[i][k]] == STAR_NUM) { adj_star = true; break; }
            }
            if (adj_star) {
                x[i][8] = 1.0f;
                int clr = 0;
                int alen = AREA3_LEN[i];
                for (int a = 0; a < alen; a++) if (g[AREA3[i][a]] != 0) clr++;
                x[i][9] = (float)clr / 9.0f;
            }
        } else {
            int same_nb = 0;
            int nlen = NB4_LEN[i];
            for (int k = 0; k < nlen; k++) if (g[NB4[i][k]] == v) same_nb++;
            x[i][10] = (float)same_nb / 4.0f;
        }
    }

    int ns, sc, iso, sn, sf;
    v5_extract_star_socket(g, &ns, &sc, &iso, &sn, &sf);
    int adj = v5_count_adj_empty(g);
    int op = 0, cn = 0, ca = 0, sr = 0;
    extract_v6_signals(g, &op, &cn, &ca, &sr);

    glob[0]  = (float)empty_cnt / 25.0f;
    glob[1]  = (float)adj / 40.0f;
    glob[2]  = (adj > 0) ? 1.0f : 0.0f;
    glob[3]  = (adj == 1) ? 1.0f : 0.0f;
    glob[4]  = (float)ns / 5.0f;
    glob[5]  = (float)sc / 5.0f;
    glob[6]  = (float)iso / 5.0f;
    glob[7]  = (float)sn / 10.0f;
    glob[8]  = (float)sf / 6.0f;
    glob[9]  = (float)op / 12.0f;
    glob[10] = (float)cn / 5.0f;
    glob[11] = (float)sr;
    glob[12] = (rr_left >= 0) ? ((float)rr_left / 3.0f) : 0.0f;
}

static inline float v5_net_forward(const V5TinyNet *net, V5NetCache *c) {
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < V5_C_H1; o++) {
                float sum = net->b1[o];
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        const float *in_p = c->x[ny * 5 + nx];
                        for (int ci = 0; ci < V5_C_IN; ci++) sum += net->w1[o][ci][k] * in_p[ci];
                    }
                }
                c->h1[idx][o] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = y * 5 + x;
            for (int o = 0; o < V5_C_H2; o++) {
                float sum = net->b2[o] + c->h1[idx][o];
                for (int dy = -1; dy <= 1; dy++) {
                    int ny = y + dy;
                    if (ny < 0 || ny >= 5) continue;
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = x + dx;
                        if (nx < 0 || nx >= 5) continue;
                        int k = (dy + 1) * 3 + (dx + 1);
                        const float *in_p = c->h1[ny * 5 + nx];
                        for (int ci = 0; ci < V5_C_H1; ci++) sum += net->w2[o][ci][k] * in_p[ci];
                    }
                }
                c->h2[idx][o] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }

    int fi = 0;
    for (int idx = 0; idx < 25; idx++) {
        for (int o = 0; o < V5_C_P; o++) {
            float sum = net->b3[o];
            for (int ci = 0; ci < V5_C_H2; ci++) sum += net->w3[o][ci] * c->h2[idx][ci];
            float v = (sum > 0.0f) ? sum : 0.0f;
            c->p3[idx][o] = v;
            c->feat[fi++] = v;
        }
    }
    for (int ch = 0; ch < V5_C_H2; ch++) {
        float s = 0.0f, mx = -1e30f;
        int mi = 0;
        for (int idx = 0; idx < 25; idx++) {
            float v = c->h2[idx][ch];
            s += v;
            if (v > mx) { mx = v; mi = idx; }
        }
        c->feat[fi++] = s * (1.0f / 25.0f);
        c->feat[fi++] = mx;
        c->max_idx[ch] = mi;
    }
    for (int g = 0; g < V5_G_IN; g++) c->feat[fi++] = c->glob[g];

    float out = net->bf2;
    for (int o = 0; o < V5_H_FC; o++) {
        float sum = net->bf1[o];
        for (int i = 0; i < V5_F_DIM; i++) sum += net->wf1[o][i] * c->feat[i];
        float a = (sum > 0.0f) ? sum : 0.0f;
        c->fc1[o] = a;
        out += net->wf2[o] * a;
    }
    c->out = out;
    return out;
}

static inline float v5_net_eval_d4_avg(const V5TinyNet *net, const int8_t *g, int rr_left) {
    V5NetCache c;
    float sum = 0.0f;
    for (int s = 0; s < 8; s++) {
        v5_encode_board_sym(g, rr_left, s, c.x, c.glob);
        sum += v5_net_forward(net, &c);
    }
    return sum * 0.125f;
}

static inline int v5_save_net(const char *path, const V5TinyNet *net, int net_kind, float out_scale) {
    V5NetHeader hdr;
    hdr.magic = V5_MAGIC;
    hdr.version = 1U;
    hdr.net_kind = net_kind;
    hdr.out_scale = out_scale;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (fwrite(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -2; }
    if (fwrite(net, sizeof(V5TinyNet), 1, fp) != 1) { fclose(fp); return -2; }
    fclose(fp);
    return 0;
}

static inline int v5_load_net(const char *path, V5TinyNet *net, int *out_kind, float *out_scale) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    V5NetHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != V5_MAGIC) { fclose(fp); return -2; }
    if (fread(net, sizeof(V5TinyNet), 1, fp) != 1) { fclose(fp); return -3; }
    fclose(fp);
    if (out_kind) *out_kind = hdr.net_kind;
    if (out_scale) *out_scale = hdr.out_scale;
    return 0;
}

#endif /* V5_TINY_NET_H */
