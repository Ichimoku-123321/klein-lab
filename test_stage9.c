#include "s4_exotic.h"
#include "k83_data.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_fail = 0;

static void check(int cond, const char *name, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL %-16s %s\n", name, msg);
        g_fail++;
    }
}

static void test_combinatorics(const S4Ctx *ctx)
{
    uint32_t f[5] = {0};
    int32_t chi = 0;
    uint32_t bnd = 0, non_m = 0;
    s4_ctx_combinatorics(ctx, 0u, f, &chi, &bnd, &non_m);

    int ok_f = (f[0] == 83u && f[1] == 1929u && f[2] == 6906u &&
                f[3] == 8430u && f[4] == 3372u && chi == 2 &&
                bnd == 0u && non_m == 0u);
    check(ok_f, "k83_combinatorics", "f-vector, chi, or manifold 3-face check failed");

    const uint8_t *deg = s4_ctx_deg(ctx);
    uint32_t min_d = 999u, max_d = 0u, min_v = 0u, max_v = 0u;
    for (uint32_t i = 0; i < S4_NV; i++) {
        if (deg[i] < min_d) { min_d = deg[i]; min_v = i; }
        if (deg[i] > max_d) { max_d = deg[i]; max_v = i; }
    }
    uint32_t lf_min[4] = {0}, lf_max[4] = {0};
    s4_ctx_link_stats(ctx, min_v, 0u, lf_min, NULL, NULL);
    s4_ctx_link_stats(ctx, max_v, 0u, lf_max, NULL, NULL);

    int ok_deg = (min_d == 19u && min_v == 81u && lf_min[3] == 66u &&
                  max_d == 71u && max_v == 52u && lf_max[3] == 332u);
    check(ok_deg, "k83_degrees", "min/max degree or star size mismatch");
    if (ok_f && ok_deg) {
        printf("OK k83_comb    f=[%u,%u,%u,%u,%u] chi=%d min=v%u(deg%u,st%u) max=v%u(deg%u,st%u)\n",
               f[0], f[1], f[2], f[3], f[4], chi,
               min_v, min_d, lf_min[3], max_v, max_d, lf_max[3]);
    }
}

static void test_puncture(const S4Ctx *ctx)
{
    uint32_t f[5] = {0};
    int32_t chi = 0;
    uint32_t bnd = 0, non_m = 0;
    s4_ctx_combinatorics(ctx, 1u, f, &chi, &bnd, &non_m);

    uint8_t pv[5] = {14u, 32u, 55u, 72u, 79u};
    int ok_pv = 1;
    for (uint32_t k = 0; k < 5u; k++) {
        if (K83_SIMPLICES[K83_PUNCTURE_IDX][k] != pv[k]) ok_pv = 0;
    }

    uint8_t bv[S4_NV];
    uint8_t be[S4_NV][S4_NV];
    uint32_t bt_keys[40u];
    uint32_t btk = 0u, bf3 = 0u;
    memset(bv, 0, sizeof(bv));
    memset(be, 0, sizeof(be));
    for (uint32_t s = 0; s < S4_NF4; s++) {
        if (s == K83_PUNCTURE_IDX) continue;
        const uint8_t *sv = K83_SIMPLICES[s];
        uint8_t shared[5];
        uint32_t sc = 0u;
        for (uint32_t a = 0; a < 5u; a++) {
            for (uint32_t b = 0; b < 5u; b++) {
                if (sv[a] == pv[b]) shared[sc++] = sv[a];
            }
        }
        if (sc == 4u) {
            bf3++;
            for (uint32_t a = 0; a < 4u; a++) {
                bv[shared[a]] = 1u;
                for (uint32_t b = a + 1u; b < 4u; b++) {
                    be[shared[a]][shared[b]] = 1u;
                    for (uint32_t c = b + 1u; c < 4u; c++) {
                        uint32_t key = ((uint32_t)shared[a] << 14u) | ((uint32_t)shared[b] << 7u) | shared[c];
                        int dup = 0;
                        for (uint32_t u = 0; u < btk; u++) if (bt_keys[u] == key) dup = 1;
                        if (!dup && btk < 40u) bt_keys[btk++] = key;
                    }
                }
            }
        }
    }
    uint32_t bf0 = 0u, bf1 = 0u, bf2 = btk;
    for (uint32_t i = 0; i < S4_NV; i++) {
        bf0 += bv[i];
        for (uint32_t j = i + 1u; j < S4_NV; j++) bf1 += be[i][j];
    }
    int ok = (ok_pv && f[4] == 3371u && chi == 1 && bnd == 5u && non_m == 0u &&
              bf0 == 5u && bf1 == 10u && bf2 == 10u && bf3 == 5u);
    check(ok, "k83_puncture", "punctured 4-ball combinatorics mismatch");
    if (ok) {
        printf("OK k83_punc    f4=%u chi=%d bnd_tets=%u f_bnd=[%u,%u,%u,%u]\n",
               f[4], chi, bnd, bf0, bf1, bf2, bf3);
    }
}

static void test_spectrum(const S4Ctx *ctx)
{
    const uint8_t *deg = s4_ctx_deg(ctx);
    uint8_t adj[S4_NV][S4_NV];
    memset(adj, 0, sizeof(adj));
    const uint16_t *edges = s4_ctx_edges(ctx);
    for (uint32_t e = 0; e < S4_MAX_EDGES; e++) {
        uint16_t a = edges[e * 2u], b = edges[e * 2u + 1u];
        adj[a][b] = 1u;
        adj[b][a] = 1u;
    }

    double ref_un[6] = {0.0000, 18.0858, 18.6539, 23.1678, 29.6810, 29.9312};
    double ref_nm[5] = {0.0000, 0.5193, 0.7487, 0.8263, 0.8446};

    for (uint32_t lap = 0; lap < 2u; lap++) {
        const double *ev = s4_ctx_eigvals(ctx, lap);
        const double *V = s4_ctx_eigvecs(ctx, lap);
        double ortho_err = 0.0;
        double res_err = 0.0;

        for (uint32_t i = 0; i < S4_NV; i++) {
            for (uint32_t j = 0; j < S4_NV; j++) {
                double dot = 0.0;
                for (uint32_t k = 0; k < S4_NV; k++) {
                    dot += V[i * S4_NV + k] * V[j * S4_NV + k];
                }
                double e = fabs(dot - ((i == j) ? 1.0 : 0.0));
                if (e > ortho_err) ortho_err = e;
            }
        }

        for (uint32_t k = 0; k < S4_NV; k++) {
            const double *vk = &V[k * S4_NV];
            double lam = ev[k];
            for (uint32_t i = 0; i < S4_NV; i++) {
                double lv = 0.0;
                if (lap == 0u) {
                    lv = (double)deg[i] * vk[i];
                    for (uint32_t j = 0; j < S4_NV; j++) {
                        if (adj[i][j]) lv -= vk[j];
                    }
                } else {
                    double isdi = 1.0 / sqrt((double)deg[i]);
                    lv = vk[i];
                    for (uint32_t j = 0; j < S4_NV; j++) {
                        if (adj[i][j]) lv -= isdi * (1.0 / sqrt((double)deg[j])) * vk[j];
                    }
                }
                double r = fabs(lv - lam * vk[i]);
                if (r > res_err) res_err = r;
            }
        }

        double max_ref_err = 0.0;
        uint32_t nref = (lap == 0u) ? 6u : 5u;
        const double *ref = (lap == 0u) ? ref_un : ref_nm;
        for (uint32_t k = 0; k < nref; k++) {
            double de = fabs(ev[k] - ref[k]);
            if (de > max_ref_err) max_ref_err = de;
        }

        int ok = (ortho_err < 1e-9 && res_err < 1e-9 && max_ref_err < 1e-3);
        check(ok, lap == 0u ? "k83_spec_L" : "k83_spec_Ln", "spectrum ortho/residual/ref failed");
        if (ok) {
            printf("OK %-11s ortho=%.2e res=%.2e ref_err=%.2e ev=[%.4f,%.4f,%.4f,%.4f,%.4f]\n",
                   lap == 0u ? "k83_spec_L" : "k83_spec_Ln",
                   ortho_err, res_err, max_ref_err,
                   ev[0], ev[1], ev[2], ev[3], ev[4]);
        }
    }
    const S4State *st = s4_ctx_state(ctx);
    printf("OK k83_spec_tm both_laplacians=%.2fms\n", st->spec_ms);
}

static void test_links(const S4Ctx *ctx)
{
    uint32_t bad_chi = 0u, bad_man = 0u;
    for (uint32_t v = 0; v < S4_NV; v++) {
        uint32_t lf[4] = {0};
        int32_t chi = -999;
        uint32_t non_m = 0u;
        s4_ctx_link_stats(ctx, v, 0u, lf, &chi, &non_m);
        if (chi != 0) bad_chi++;
        if (non_m != 0u) bad_man++;
    }
    int ok = (bad_chi == 0u && bad_man == 0u);
    check(ok, "k83_links", "vertex link chi != 0 or non-manifold tri");
    if (ok) {
        printf("OK k83_links   all 83 vertices chi(lk(v))=0 manifold_tris=100%%\n");
    }
}

static void test_tomograph(S4Ctx *ctx)
{
    uint32_t bad_fp = 0u;
    uint32_t mid_tris = 0u;
    uint32_t max_tris = 0u;
    double sum_ms = 0.0;

    for (int i = 0; i < 21; i++) {
        float c = -1.0f + 0.1f * (float)i;
        uint32_t nt = s4_ctx_slice(ctx, c);
        const S4State *st = s4_ctx_state(ctx);
        sum_ms += (double)st->tomo_ms;
        if (nt > max_tris) max_tris = nt;
        if (i == 10) mid_tris = nt;

        const float *tp = s4_ctx_tomo_pos(ctx);
        const float *tn = s4_ctx_tomo_nrm(ctx);
        const float *ta = s4_ctx_tomo_attr(ctx);
        for (uint32_t k = 0; k < nt * 9u; k++) {
            if (!isfinite(tp[k]) || !isfinite(tn[k])) { bad_fp++; break; }
        }
        for (uint32_t k = 0; k < nt * 3u; k++) {
            if (!isfinite(ta[k])) { bad_fp++; break; }
        }
    }

    uint32_t out_lo = s4_ctx_slice(ctx, -1.05f);
    uint32_t out_hi = s4_ctx_slice(ctx, 1.05f);
    double avg_ms = sum_ms / 21.0;

    int ok = (bad_fp == 0u && mid_tris > 100u && out_lo == 0u && out_hi == 0u);
    check(ok, "k83_tomograph", "tomograph NaN, empty center, or non-empty outside |c|>1.01");
    if (ok) {
        printf("OK k83_tomo    21 slices mid=%u max=%u out=[%u,%u] avg=%.3fms/slice\n",
               mid_tris, max_tris, out_lo, out_hi, avg_ms);
    }
}

static void test_api_and_5d(S4Ctx *ctx)
{
    int rc_oob0 = s4_ctx_set_eigs(ctx, 0u, 2u, 3u, 4u, 5u);
    int rc_oob83 = s4_ctx_set_eigs(ctx, 1u, 2u, 3u, 83u, 5u);
    int rc_dup4 = s4_ctx_set_eigs(ctx, 1u, 1u, 3u, 4u, 5u);
    check(rc_oob0 < 0 && rc_oob83 < 0 && rc_dup4 < 0, "k83_eig_val", "invalid eigs accepted");

    s4_ctx_set_dim(ctx, 4u, 1u);
    int rc_4d_clash = s4_ctx_set_eigs(ctx, 1u, 2u, 3u, 5u, 5u);
    const S4State *st = s4_ctx_state(ctx);
    int ok_4to5 = (rc_4d_clash == 0 && st->eig_idx[4] != 5u && st->eig_idx[4] >= 1u && st->eig_idx[4] < S4_NV);
    s4_ctx_set_dim(ctx, 5u, 1u);
    for (uint32_t i = 0; i < 5u; i++) {
        for (uint32_t j = i + 1u; j < 5u; j++) {
            if (st->eig_idx[i] == st->eig_idx[j]) ok_4to5 = 0;
        }
    }
    int rc_dup5 = s4_ctx_set_eigs(ctx, 1u, 2u, 3u, 4u, 4u);
    if (rc_dup5 >= 0) ok_4to5 = 0;
    check(ok_4to5, "k83_4d_to_5d", "4D->5D mode uniqueness failed");

    s4_ctx_set_dim(ctx, 4u, 0u);
    s4_ctx_set_eigs(ctx, 1u, 2u, 3u, 4u, 5u);
    s4_ctx_set_rotation(ctx, 0.3f, 0.2f, 0.0f, 0.0f, 0.0f);
    float pos4d[S4_NV * 3u];
    memcpy(pos4d, s4_ctx_pos3(ctx), sizeof(pos4d));

    s4_ctx_set_dim(ctx, 5u, 0u);
    s4_ctx_set_rotation(ctx, 0.3f, 0.2f, 0.0f, 0.0f, 0.0f);
    const float *pos5d = s4_ctx_pos3(ctx);
    float max_diff = 0.0f;
    uint32_t bad_fp = 0u;
    for (uint32_t k = 0; k < S4_NV * 3u; k++) {
        if (!isfinite(pos5d[k])) bad_fp++;
        float df = fabsf(pos5d[k] - pos4d[k]);
        if (df > max_diff) max_diff = df;
    }

    s4_ctx_set_rotation(ctx, 0.4f, 0.25f, 0.1f, 0.35f, 0.5f);
    s4_ctx_set_puncture(ctx, 1u);
    s4_ctx_build_link(ctx, 52u);
    const float *lp = s4_ctx_link_pos(ctx);
    const float *ln = s4_ctx_link_nrm(ctx);
    const float *la = s4_ctx_link_attr(ctx);
    const float *pp = s4_ctx_punc_pos(ctx);
    const float *pn = s4_ctx_punc_nrm(ctx);
    for (uint32_t k = 0; k < st->link_ntris * 9u; k++) {
        if (!isfinite(lp[k]) || !isfinite(ln[k])) bad_fp++;
    }
    for (uint32_t k = 0; k < st->link_ntris * 3u; k++) {
        if (!isfinite(la[k])) bad_fp++;
    }
    for (uint32_t k = 0; k < st->punc_ntris * 9u; k++) {
        if (!isfinite(pp[k]) || !isfinite(pn[k])) bad_fp++;
    }
    int ok_5d = (bad_fp == 0u && max_diff > 1e-2f && st->link_ntris > 100u && st->punc_ntris == 20u);
    check(ok_5d, "k83_5d_buffers", "5D cascade projection or link/punc buffer check failed");
    if (ok_4to5 && ok_5d) {
        printf("OK k83_api_5d  5d_diff=%.3f link_tris=%u punc_tris=%u eig4_fix=%u\n",
               max_diff, st->link_ntris, st->punc_ntris, st->eig_idx[4]);
    }
}

int main(void)
{
    S4Ctx *ctx = s4_ctx_create();
    if (!ctx || s4_ctx_init(ctx) != 0) {
        fprintf(stderr, "FAIL s4_init\n");
        return 1;
    }
    test_combinatorics(ctx);
    test_puncture(ctx);
    test_spectrum(ctx);
    test_links(ctx);
    test_tomograph(ctx);
    test_api_and_5d(ctx);
    s4_ctx_destroy(ctx);
    return g_fail ? 1 : 0;
}
