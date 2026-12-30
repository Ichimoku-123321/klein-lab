#include "s4_exotic.h"
#include "k83_data.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

struct S4Ctx {
    S4State  st;
    uint8_t  adj[S4_NV][S4_NV];
    uint8_t  deg[S4_NV];
    uint8_t  is_punc_v[S4_NV];
    uint8_t  punc_adj_s4[S4_NF4];
    uint16_t edges[S4_MAX_EDGES * 2u];
    double   eigval[2][S4_NV];
    double   eigvec[2][S4_NV][S4_NV];
    float    eigval_f32[S4_NV];
    float    raw_pos[S4_NV * 5u];
    float    rot_pos[S4_NV * 5u];
    float    pos3[S4_NV * 3u];
    float    vattr[S4_NV];
    float    tomo_pos[S4_MAX_TOMO_TRIS * 9u];
    float    tomo_nrm[S4_MAX_TOMO_TRIS * 9u];
    float    tomo_attr[S4_MAX_TOMO_TRIS * 3u];
    float    tomo_punc[S4_MAX_TOMO_TRIS * 3u];
    float    link_pos[S4_MAX_LINK_TRIS * 9u];
    float    link_nrm[S4_MAX_LINK_TRIS * 9u];
    float    link_attr[S4_MAX_LINK_TRIS * 3u];
    float    link_punc[S4_MAX_LINK_TRIS * 3u];
    float    punc_pos[S4_PUNC_TRIS * 9u];
    float    punc_nrm[S4_PUNC_TRIS * 9u];
    double   work_mat[S4_NV][S4_NV];
    double   work_zt[S4_NV][S4_NV];
};

static S4Ctx *g_s4_ctx = NULL;

static const S4AbiInfo g_s4_abi = {
    S4_ABI_VERSION,
    (uint32_t)sizeof(S4State),
    (uint32_t)sizeof(S4Ctx),
    S4_NV,
    S4_NF4,
    S4_MAX_EDGES,
    (uint32_t)offsetof(S4State, lap_type),
    (uint32_t)offsetof(S4State, dim_mode),
    (uint32_t)offsetof(S4State, normalize_sphere),
    (uint32_t)offsetof(S4State, punctured),
    (uint32_t)offsetof(S4State, color_mode),
    (uint32_t)offsetof(S4State, link_v),
    (uint32_t)offsetof(S4State, n_edges),
    (uint32_t)offsetof(S4State, active_nf4),
    (uint32_t)offsetof(S4State, tomo_ntris),
    (uint32_t)offsetof(S4State, link_ntris),
    (uint32_t)offsetof(S4State, punc_ntris),
    (uint32_t)offsetof(S4State, chi),
    (uint32_t)offsetof(S4State, link_chi),
    (uint32_t)offsetof(S4State, eig_idx),
    (uint32_t)offsetof(S4State, link_f),
    (uint32_t)offsetof(S4State, slice_c),
    (uint32_t)offsetof(S4State, spec_ms),
    (uint32_t)offsetof(S4State, tomo_ms)
};

static double now_ms(void)
{
#ifdef __EMSCRIPTEN__
    return emscripten_get_now();
#else
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va > vb) - (va < vb);
}

static double pythag_d(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    if (aa > ab) {
        double r = ab / aa;
        return aa * sqrt(1.0 + r * r);
    }
    if (ab == 0.0) return 0.0;
    double r = aa / ab;
    return ab * sqrt(1.0 + r * r);
}

static void sym_eigen_83(double z[S4_NV][S4_NV], double zt[S4_NV][S4_NV], double d[S4_NV], double evec[S4_NV][S4_NV])
{
    double e[S4_NV];
    int n = (int)S4_NV;
    int i, j, k, l, m;

    for (i = n - 1; i > 0; i--) {
        l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (k = 0; k <= l; k++) scale += fabs(z[i][k]);
            if (scale == 0.0) {
                e[i] = z[i][l];
            } else {
                double inv_sc = 1.0 / scale;
                for (k = 0; k <= l; k++) {
                    z[i][k] *= inv_sc;
                    h += z[i][k] * z[i][k];
                }
                double f = z[i][l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i][l] = f - g;
                f = 0.0;
                for (j = 0; j <= l; j++) {
                    z[j][i] = z[i][j] / h;
                    g = 0.0;
                    for (k = 0; k <= j; k++) g += z[j][k] * z[i][k];
                    for (k = j + 1; k <= l; k++) g += z[k][j] * z[i][k];
                    e[j] = g / h;
                    f += e[j] * z[i][j];
                }
                double hh = f / (h + h);
                for (j = 0; j <= l; j++) {
                    f = z[i][j];
                    e[j] = g = e[j] - hh * f;
                    for (k = 0; k <= j; k++) z[j][k] -= (f * e[k] + g * z[i][k]);
                }
            }
        } else {
            e[i] = z[i][l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    for (i = 0; i < n; i++) {
        l = i - 1;
        if (d[i] != 0.0) {
            for (j = 0; j <= l; j++) {
                double g = 0.0;
                for (k = 0; k <= l; k++) g += z[i][k] * z[k][j];
                for (k = 0; k <= l; k++) z[k][j] -= g * z[k][i];
            }
        }
        d[i] = z[i][i];
        z[i][i] = 1.0;
        for (j = 0; j <= l; j++) {
            z[j][i] = 0.0;
            z[i][j] = 0.0;
        }
    }

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) zt[i][j] = z[j][i];
    }

    for (i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (l = 0; l < n; l++) {
        int iter = 0;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m != l) {
                if (++iter > 40) break;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag_d(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + ((g >= 0.0) ? fabs(r) : -fabs(r)));
                double s = 1.0, c = 1.0, p = 0.0;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = pythag_d(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    double *zi = zt[i];
                    double *zi1 = zt[i + 1];
                    for (k = 0; k < n; k++) {
                        double t0 = zi1[k];
                        double t1 = zi[k];
                        zi1[k] = s * t1 + c * t0;
                        zi[k] = c * t1 - s * t0;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    uint32_t ord[S4_NV];
    for (uint32_t u = 0; u < S4_NV; u++) ord[u] = u;
    for (uint32_t u = 0; u < S4_NV; u++) {
        uint32_t best = u;
        for (uint32_t w = u + 1u; w < S4_NV; w++) {
            if (d[ord[w]] < d[ord[best]]) best = w;
        }
        uint32_t tmp = ord[u];
        ord[u] = ord[best];
        ord[best] = tmp;
    }

    double eval_sorted[S4_NV];
    for (uint32_t u = 0; u < S4_NV; u++) {
        uint32_t col = ord[u];
        eval_sorted[u] = d[col];
        double max_abs = 0.0, sign = 1.0;
        for (uint32_t w = 0; w < S4_NV; w++) {
            double val = zt[col][w];
            if (fabs(val) > max_abs) {
                max_abs = fabs(val);
                sign = (val < 0.0) ? -1.0 : 1.0;
            }
        }
        for (uint32_t w = 0; w < S4_NV; w++) {
            evec[u][w] = sign * zt[col][w];
        }
    }
    for (uint32_t u = 0; u < S4_NV; u++) d[u] = eval_sorted[u];
}

static void solve_spectra(S4Ctx *ctx)
{
    double t0 = now_ms();
    uint32_t i, j;

    for (i = 0; i < S4_NV; i++) {
        for (j = 0; j < S4_NV; j++) {
            if (i == j) ctx->work_mat[i][j] = (double)ctx->deg[i];
            else ctx->work_mat[i][j] = ctx->adj[i][j] ? -1.0 : 0.0;
        }
    }
    sym_eigen_83(ctx->work_mat, ctx->work_zt, ctx->eigval[0], ctx->eigvec[0]);

    double inv_sd[S4_NV];
    for (i = 0; i < S4_NV; i++) {
        inv_sd[i] = (ctx->deg[i] > 0u) ? (1.0 / sqrt((double)ctx->deg[i])) : 0.0;
    }
    for (i = 0; i < S4_NV; i++) {
        for (j = 0; j < S4_NV; j++) {
            if (i == j) ctx->work_mat[i][j] = 1.0;
            else ctx->work_mat[i][j] = ctx->adj[i][j] ? (-inv_sd[i] * inv_sd[j]) : 0.0;
        }
    }
    sym_eigen_83(ctx->work_mat, ctx->work_zt, ctx->eigval[1], ctx->eigvec[1]);

    ctx->st.spec_ms = (float)(now_ms() - t0);
}

static void update_vattr(S4Ctx *ctx)
{
    uint32_t i;
    uint32_t lap = ctx->st.lap_type & 1u;
    uint32_t cm = ctx->st.color_mode;
    if (cm == 0u) {
        float lo = 19.0f, hi = 71.0f;
        for (i = 0; i < S4_NV; i++) {
            float t = ((float)ctx->deg[i] - lo) / (hi - lo);
            if (t < 0.0f) t = 0.0f;
            if (t > 1.0f) t = 1.0f;
            ctx->vattr[i] = t;
        }
    } else if (cm == 1u) {
        double max_a = 1e-12;
        for (i = 0; i < S4_NV; i++) {
            double a = fabs(ctx->eigvec[lap][1][i]);
            if (a > max_a) max_a = a;
        }
        for (i = 0; i < S4_NV; i++) {
            ctx->vattr[i] = (float)(0.5 + 0.5 * (ctx->eigvec[lap][1][i] / max_a));
        }
    } else {
        for (i = 0; i < S4_NV; i++) {
            ctx->vattr[i] = ctx->is_punc_v[i] ? 1.0f : 0.0f;
        }
    }
}

static void rebuild_raw_embedding(S4Ctx *ctx)
{
    uint32_t lap = ctx->st.lap_type & 1u;
    uint32_t dim = (ctx->st.dim_mode == 5u) ? 5u : 4u;
    uint32_t i, d;

    for (i = 0; i < S4_NV; i++) {
        ctx->eigval_f32[i] = (float)ctx->eigval[lap][i];
    }

    float max_r = 1e-12f;
    for (i = 0; i < S4_NV; i++) {
        float r2 = 0.0f;
        for (d = 0; d < 5u; d++) {
            float val = (d < dim) ? (float)ctx->eigvec[lap][ctx->st.eig_idx[d]][i] : 0.0f;
            ctx->raw_pos[i * 5u + d] = val;
            r2 += val * val;
        }
        float r = sqrtf(r2);
        if (ctx->st.normalize_sphere && r > 1e-12f) {
            float inv = 1.0f / r;
            for (d = 0; d < dim; d++) ctx->raw_pos[i * 5u + d] *= inv;
            r = 1.0f;
        }
        if (r > max_r) max_r = r;
    }

    if (!ctx->st.normalize_sphere && max_r > 1e-12f) {
        float inv = 1.0f / max_r;
        for (i = 0; i < S4_NV; i++) {
            for (d = 0; d < dim; d++) ctx->raw_pos[i * 5u + d] *= inv;
        }
    }
    update_vattr(ctx);
}

static void emit_tri(float *pos_buf, float *nrm_buf, float *attr_buf, float *punc_buf,
                     uint32_t *ntris, uint32_t max_tris,
                     const float a[3], const float b[3], const float c[3],
                     const float ref_center[3],
                     float aa, float ab, float ac, float pflag)
{
    if (*ntris >= max_tris) return;
    float e1[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] };
    float e2[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
    float n[3] = {
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0]
    };
    float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len < 1e-9f || !isfinite(len)) return;
    float inv = 1.0f / len;
    n[0] *= inv; n[1] *= inv; n[2] *= inv;

    float mid[3] = {
        (a[0] + b[0] + c[0]) * (1.0f / 3.0f) - ref_center[0],
        (a[1] + b[1] + c[1]) * (1.0f / 3.0f) - ref_center[1],
        (a[2] + b[2] + c[2]) * (1.0f / 3.0f) - ref_center[2]
    };
    int flip = (n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] < 0.0f);
    if (flip) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
    }

    uint32_t t = (*ntris)++;
    float *p = &pos_buf[t * 9u];
    float *nm = &nrm_buf[t * 9u];
    p[0] = a[0]; p[1] = a[1]; p[2] = a[2];
    if (!flip) {
        p[3] = b[0]; p[4] = b[1]; p[5] = b[2];
        p[6] = c[0]; p[7] = c[1]; p[8] = c[2];
    } else {
        p[3] = c[0]; p[4] = c[1]; p[5] = c[2];
        p[6] = b[0]; p[7] = b[1]; p[8] = b[2];
    }
    for (uint32_t k = 0; k < 3u; k++) {
        nm[k * 3u + 0u] = n[0];
        nm[k * 3u + 1u] = n[1];
        nm[k * 3u + 2u] = n[2];
    }
    if (attr_buf) {
        attr_buf[t * 3u + 0u] = aa;
        attr_buf[t * 3u + 1u] = flip ? ac : ab;
        attr_buf[t * 3u + 2u] = flip ? ab : ac;
    }
    if (punc_buf) {
        punc_buf[t * 3u + 0u] = pflag;
        punc_buf[t * 3u + 1u] = pflag;
        punc_buf[t * 3u + 2u] = pflag;
    }
}

static void rebuild_punc_boundary_tris(S4Ctx *ctx)
{
    static const uint8_t tet_faces[4][3] = {
        {0u, 1u, 2u}, {0u, 1u, 3u}, {0u, 2u, 3u}, {1u, 2u, 3u}
    };
    uint32_t ntris = 0u;
    for (uint32_t drop = 0; drop < 5u; drop++) {
        uint8_t tv[4];
        uint32_t k = 0u;
        for (uint32_t j = 0; j < 5u; j++) {
            if (j != drop) tv[k++] = K83_PUNCTURE_VERTS[j];
        }
        float cen[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t j = 0; j < 4u; j++) {
            const float *p = &ctx->pos3[tv[j] * 3u];
            cen[0] += p[0] * 0.25f;
            cen[1] += p[1] * 0.25f;
            cen[2] += p[2] * 0.25f;
        }
        for (uint32_t f = 0; f < 4u; f++) {
            const float *a = &ctx->pos3[tv[tet_faces[f][0]] * 3u];
            const float *b = &ctx->pos3[tv[tet_faces[f][1]] * 3u];
            const float *c = &ctx->pos3[tv[tet_faces[f][2]] * 3u];
            emit_tri(ctx->punc_pos, ctx->punc_nrm, NULL, NULL,
                     &ntris, S4_PUNC_TRIS, a, b, c, cen, 1.0f, 1.0f, 1.0f, 1.0f);
        }
    }
    ctx->st.punc_ntris = ntris;
}

static void apply_rotation(S4Ctx *ctx)
{
    float cxw = cosf(ctx->st.rot_xw), sxw = sinf(ctx->st.rot_xw);
    float cyw = cosf(ctx->st.rot_yw), syw = sinf(ctx->st.rot_yw);
    float czw = cosf(ctx->st.rot_zw), szw = sinf(ctx->st.rot_zw);
    float cxv = cosf(ctx->st.rot_xv), sxv = sinf(ctx->st.rot_xv);
    float cwv = cosf(ctx->st.rot_wv), swv = sinf(ctx->st.rot_wv);
    int is5 = (ctx->st.dim_mode == 5u);

    for (uint32_t i = 0; i < S4_NV; i++) {
        float x = ctx->raw_pos[i * 5u + 0u];
        float y = ctx->raw_pos[i * 5u + 1u];
        float z = ctx->raw_pos[i * 5u + 2u];
        float w = ctx->raw_pos[i * 5u + 3u];
        float v = is5 ? ctx->raw_pos[i * 5u + 4u] : 0.0f;
        float t0, t1;

        t0 = cxw * x - sxw * w; t1 = sxw * x + cxw * w; x = t0; w = t1;
        t0 = cyw * y - syw * w; t1 = syw * y + cyw * w; y = t0; w = t1;
        t0 = czw * z - szw * w; t1 = szw * z + czw * w; z = t0; w = t1;
        if (is5) {
            t0 = cxv * x - sxv * v; t1 = sxv * x + cxv * v; x = t0; v = t1;
            t0 = cwv * w - swv * v; t1 = swv * w + cwv * v; w = t0; v = t1;
        }

        ctx->rot_pos[i * 5u + 0u] = x;
        ctx->rot_pos[i * 5u + 1u] = y;
        ctx->rot_pos[i * 5u + 2u] = z;
        ctx->rot_pos[i * 5u + 3u] = w;
        ctx->rot_pos[i * 5u + 4u] = v;

        float px = x, py = y, pz = z, pw = w;
        if (is5) {
            float d5 = 2.6f - v;
            if (d5 < 0.35f) d5 = 0.35f;
            float s5 = 2.2f / d5;
            px *= s5; py *= s5; pz *= s5; pw *= s5;
        }
        float d4 = 2.6f - pw;
        if (d4 < 0.35f) d4 = 0.35f;
        float s4 = 2.2f / d4;
        ctx->pos3[i * 3u + 0u] = px * s4;
        ctx->pos3[i * 3u + 1u] = py * s4;
        ctx->pos3[i * 3u + 2u] = pz * s4;
    }
    rebuild_punc_boundary_tris(ctx);
}

static void rebuild_link_mesh(S4Ctx *ctx)
{
    static const uint8_t tet_faces[4][3] = {
        {0u, 1u, 2u}, {0u, 1u, 3u}, {0u, 2u, 3u}, {1u, 2u, 3u}
    };
    uint32_t v = ctx->st.link_v;
    uint32_t ntris = 0u;
    uint32_t punc = ctx->st.punctured;
    float shrink = 0.88f;

    for (uint32_t s = 0; s < S4_NF4; s++) {
        if (punc && s == K83_PUNCTURE_IDX) continue;
        const uint8_t *sv = K83_SIMPLICES[s];
        int found = -1;
        for (uint32_t k = 0; k < 5u; k++) {
            if (sv[k] == v) { found = (int)k; break; }
        }
        if (found < 0) continue;

        uint8_t tv[4];
        uint32_t m = 0u;
        for (uint32_t k = 0; k < 5u; k++) {
            if ((int)k != found) tv[m++] = sv[k];
        }

        float pts[4][3];
        float cen[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t j = 0; j < 4u; j++) {
            const float *p = &ctx->pos3[tv[j] * 3u];
            cen[0] += p[0] * 0.25f;
            cen[1] += p[1] * 0.25f;
            cen[2] += p[2] * 0.25f;
        }
        for (uint32_t j = 0; j < 4u; j++) {
            const float *p = &ctx->pos3[tv[j] * 3u];
            pts[j][0] = cen[0] + shrink * (p[0] - cen[0]);
            pts[j][1] = cen[1] + shrink * (p[1] - cen[1]);
            pts[j][2] = cen[2] + shrink * (p[2] - cen[2]);
        }

        float pflag = (punc && ctx->punc_adj_s4[s]) ? 1.0f : 0.0f;
        for (uint32_t f = 0; f < 4u; f++) {
            uint8_t i0 = tet_faces[f][0], i1 = tet_faces[f][1], i2 = tet_faces[f][2];
            emit_tri(ctx->link_pos, ctx->link_nrm, ctx->link_attr, ctx->link_punc,
                     &ntris, S4_MAX_LINK_TRIS,
                     pts[i0], pts[i1], pts[i2], cen,
                     ctx->vattr[tv[i0]], ctx->vattr[tv[i1]], ctx->vattr[tv[i2]], pflag);
        }
    }
    ctx->st.link_ntris = ntris;
}

S4EXPORT const S4AbiInfo *s4_abi_info(void)
{
    return &g_s4_abi;
}

S4EXPORT S4Ctx *s4_ctx_create(void)
{
    S4Ctx *ctx = (S4Ctx *)calloc(1u, sizeof(S4Ctx));
    return ctx;
}

S4EXPORT void s4_ctx_destroy(S4Ctx *ctx)
{
    free(ctx);
}

S4EXPORT int s4_ctx_init(S4Ctx *ctx)
{
    if (!ctx) return -1;
    memset(ctx, 0, sizeof(S4Ctx));

    for (uint32_t k = 0; k < 5u; k++) {
        ctx->is_punc_v[K83_PUNCTURE_VERTS[k]] = 1u;
    }

    for (uint32_t s = 0; s < S4_NF4; s++) {
        const uint8_t *sv = K83_SIMPLICES[s];
        uint32_t pcnt = 0u;
        for (uint32_t a = 0; a < 5u; a++) {
            if (ctx->is_punc_v[sv[a]]) pcnt++;
            for (uint32_t b = a + 1u; b < 5u; b++) {
                ctx->adj[sv[a]][sv[b]] = 1u;
                ctx->adj[sv[b]][sv[a]] = 1u;
            }
        }
        ctx->punc_adj_s4[s] = (s != K83_PUNCTURE_IDX && pcnt == 4u) ? 1u : 0u;
    }

    uint32_t ne = 0u;
    for (uint32_t i = 0; i < S4_NV; i++) {
        uint8_t d = 0u;
        for (uint32_t j = 0; j < S4_NV; j++) {
            if (ctx->adj[i][j]) {
                d++;
                if (j > i && ne < S4_MAX_EDGES) {
                    ctx->edges[ne * 2u + 0u] = (uint16_t)i;
                    ctx->edges[ne * 2u + 1u] = (uint16_t)j;
                    ne++;
                }
            }
        }
        ctx->deg[i] = d;
    }

    ctx->st.n_edges = ne;
    ctx->st.lap_type = 0u;
    ctx->st.dim_mode = 4u;
    ctx->st.normalize_sphere = 1u;
    ctx->st.punctured = 0u;
    ctx->st.color_mode = 0u;
    ctx->st.active_nf4 = S4_NF4;
    ctx->st.chi = 2;
    ctx->st.eig_idx[0] = 1u;
    ctx->st.eig_idx[1] = 2u;
    ctx->st.eig_idx[2] = 3u;
    ctx->st.eig_idx[3] = 4u;
    ctx->st.eig_idx[4] = 5u;
    ctx->st.link_v = 52u;
    ctx->st.slice_c = 0.0f;

    solve_spectra(ctx);
    rebuild_raw_embedding(ctx);
    apply_rotation(ctx);
    s4_ctx_slice(ctx, 0.0f);
    s4_ctx_build_link(ctx, 52u);
    return 0;
}

S4EXPORT void s4_ctx_set_lap(S4Ctx *ctx, uint32_t lap_type)
{
    if (!ctx) return;
    ctx->st.lap_type = lap_type ? 1u : 0u;
    rebuild_raw_embedding(ctx);
    apply_rotation(ctx);
    s4_ctx_slice(ctx, ctx->st.slice_c);
    rebuild_link_mesh(ctx);
}

static void ensure_distinct_m4(uint32_t m[5])
{
    int clash = 0;
    for (uint32_t i = 0; i < 4u; i++) {
        if (m[4] == m[i]) clash = 1;
    }
    if (!clash && m[4] >= 1u && m[4] < S4_NV) return;
    for (uint32_t cand = 1u; cand < S4_NV; cand++) {
        int used = 0;
        for (uint32_t i = 0; i < 4u; i++) {
            if (m[i] == cand) used = 1;
        }
        if (!used) { m[4] = cand; return; }
    }
}

S4EXPORT void s4_ctx_set_dim(S4Ctx *ctx, uint32_t dim_mode, uint32_t normalize_sphere)
{
    if (!ctx) return;
    ctx->st.dim_mode = (dim_mode == 5u) ? 5u : 4u;
    ctx->st.normalize_sphere = normalize_sphere ? 1u : 0u;
    if (ctx->st.dim_mode == 5u) ensure_distinct_m4(ctx->st.eig_idx);
    rebuild_raw_embedding(ctx);
    apply_rotation(ctx);
    s4_ctx_slice(ctx, ctx->st.slice_c);
    rebuild_link_mesh(ctx);
}

S4EXPORT int s4_ctx_set_eigs(S4Ctx *ctx, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4)
{
    if (!ctx) return -1;
    uint32_t m[5] = { m0, m1, m2, m3, m4 };
    uint32_t lim = (ctx->st.dim_mode == 5u) ? 5u : 4u;
    for (uint32_t i = 0; i < 5u; i++) {
        if (m[i] < 1u || m[i] >= S4_NV) return -2;
    }
    for (uint32_t i = 0; i < lim; i++) {
        for (uint32_t j = i + 1u; j < lim; j++) {
            if (m[i] == m[j]) return -3;
        }
    }
    if (lim == 4u) ensure_distinct_m4(m);
    for (uint32_t i = 0; i < 5u; i++) ctx->st.eig_idx[i] = m[i];
    rebuild_raw_embedding(ctx);
    apply_rotation(ctx);
    s4_ctx_slice(ctx, ctx->st.slice_c);
    rebuild_link_mesh(ctx);
    return 0;
}

S4EXPORT void s4_ctx_set_puncture(S4Ctx *ctx, uint32_t punctured)
{
    if (!ctx) return;
    ctx->st.punctured = punctured ? 1u : 0u;
    ctx->st.active_nf4 = ctx->st.punctured ? (S4_NF4 - 1u) : S4_NF4;
    ctx->st.chi = ctx->st.punctured ? 1 : 2;
    s4_ctx_slice(ctx, ctx->st.slice_c);
    s4_ctx_build_link(ctx, ctx->st.link_v);
}

S4EXPORT void s4_ctx_set_color_mode(S4Ctx *ctx, uint32_t color_mode)
{
    if (!ctx) return;
    ctx->st.color_mode = (color_mode <= 2u) ? color_mode : 0u;
    update_vattr(ctx);
    s4_ctx_slice(ctx, ctx->st.slice_c);
    rebuild_link_mesh(ctx);
}

S4EXPORT void s4_ctx_set_rotation(S4Ctx *ctx, float xw, float yw, float zw, float xv, float wv)
{
    if (!ctx) return;
    ctx->st.rot_xw = xw;
    ctx->st.rot_yw = yw;
    ctx->st.rot_zw = zw;
    ctx->st.rot_xv = xv;
    ctx->st.rot_wv = wv;
    apply_rotation(ctx);
}

S4EXPORT uint32_t s4_ctx_slice(S4Ctx *ctx, float c)
{
    if (!ctx) return 0u;
    double t0 = now_ms();
    ctx->st.slice_c = c;
    uint32_t ntris = 0u;
    uint32_t punc = ctx->st.punctured;

    float sv_val[S4_NV];
    for (uint32_t i = 0; i < S4_NV; i++) {
        sv_val[i] = ctx->rot_pos[i * 5u + 3u] - c;
    }

    for (uint32_t s = 0; s < S4_NF4; s++) {
        if (punc && s == K83_PUNCTURE_IDX) continue;
        const uint8_t *v = K83_SIMPLICES[s];
        uint8_t neg[5], pos[5];
        uint32_t nn = 0u, np = 0u;
        for (uint32_t k = 0; k < 5u; k++) {
            if (sv_val[v[k]] < 0.0f) neg[nn++] = v[k];
            else pos[np++] = v[k];
        }
        if (nn == 0u || np == 0u) continue;

        uint8_t *lo = (nn <= np) ? neg : pos;
        uint8_t *hi = (nn <= np) ? pos : neg;
        uint32_t nlo = (nn <= np) ? nn : np;
        int is_padj = (punc && ctx->punc_adj_s4[s]);

        if (nlo == 1u) {
            static const uint8_t tf[4][3] = {
                {0u, 1u, 2u}, {0u, 1u, 3u}, {0u, 2u, 3u}, {1u, 2u, 3u}
            };
            float q[4][3], qa[4];
            uint8_t qp[4];
            float cen[3] = {0.0f, 0.0f, 0.0f};
            uint8_t a = lo[0];
            float sa = sv_val[a];
            const float *pa = &ctx->rot_pos[a * 5u];
            float aa = ctx->vattr[a];
            for (uint32_t k = 0; k < 4u; k++) {
                uint8_t b = hi[k];
                float sb = sv_val[b];
                float denom = sb - sa;
                float t = (fabsf(denom) > 1e-12f) ? (-sa / denom) : 0.5f;
                if (t < 0.0f) t = 0.0f;
                if (t > 1.0f) t = 1.0f;
                const float *pb = &ctx->rot_pos[b * 5u];
                q[k][0] = pa[0] + t * (pb[0] - pa[0]);
                q[k][1] = pa[1] + t * (pb[1] - pa[1]);
                q[k][2] = pa[2] + t * (pb[2] - pa[2]);
                qa[k] = aa + t * (ctx->vattr[b] - aa);
                qp[k] = (is_padj && ctx->is_punc_v[a] && ctx->is_punc_v[b]) ? 1u : 0u;
                cen[0] += q[k][0] * 0.25f;
                cen[1] += q[k][1] * 0.25f;
                cen[2] += q[k][2] * 0.25f;
            }
            for (uint32_t f = 0; f < 4u; f++) {
                uint8_t i0 = tf[f][0], i1 = tf[f][1], i2 = tf[f][2];
                float pf = (qp[i0] && qp[i1] && qp[i2]) ? 1.0f : 0.0f;
                emit_tri(ctx->tomo_pos, ctx->tomo_nrm, ctx->tomo_attr, ctx->tomo_punc,
                         &ntris, S4_MAX_TOMO_TRIS,
                         q[i0], q[i1], q[i2], cen, qa[i0], qa[i1], qa[i2], pf);
            }
        } else {
            static const uint8_t pf_idx[8][3] = {
                {0u, 1u, 2u}, {3u, 4u, 5u},
                {0u, 1u, 4u}, {0u, 4u, 3u},
                {1u, 2u, 5u}, {1u, 5u, 4u},
                {2u, 0u, 3u}, {2u, 3u, 5u}
            };
            float q[6][3], qa[6];
            uint8_t qp[6];
            float cen[3] = {0.0f, 0.0f, 0.0f};
            for (uint32_t i = 0; i < 2u; i++) {
                uint8_t a = lo[i];
                float sa = sv_val[a];
                const float *pa = &ctx->rot_pos[a * 5u];
                float aa = ctx->vattr[a];
                for (uint32_t j = 0; j < 3u; j++) {
                    uint8_t b = hi[j];
                    float sb = sv_val[b];
                    float denom = sb - sa;
                    float t = (fabsf(denom) > 1e-12f) ? (-sa / denom) : 0.5f;
                    if (t < 0.0f) t = 0.0f;
                    if (t > 1.0f) t = 1.0f;
                    const float *pb = &ctx->rot_pos[b * 5u];
                    uint32_t idx = i * 3u + j;
                    q[idx][0] = pa[0] + t * (pb[0] - pa[0]);
                    q[idx][1] = pa[1] + t * (pb[1] - pa[1]);
                    q[idx][2] = pa[2] + t * (pb[2] - pa[2]);
                    qa[idx] = aa + t * (ctx->vattr[b] - aa);
                    qp[idx] = (is_padj && ctx->is_punc_v[a] && ctx->is_punc_v[b]) ? 1u : 0u;
                    cen[0] += q[idx][0] * (1.0f / 6.0f);
                    cen[1] += q[idx][1] * (1.0f / 6.0f);
                    cen[2] += q[idx][2] * (1.0f / 6.0f);
                }
            }
            for (uint32_t f = 0; f < 8u; f++) {
                uint8_t i0 = pf_idx[f][0], i1 = pf_idx[f][1], i2 = pf_idx[f][2];
                float pf = (qp[i0] && qp[i1] && qp[i2]) ? 1.0f : 0.0f;
                emit_tri(ctx->tomo_pos, ctx->tomo_nrm, ctx->tomo_attr, ctx->tomo_punc,
                         &ntris, S4_MAX_TOMO_TRIS,
                         q[i0], q[i1], q[i2], cen, qa[i0], qa[i1], qa[i2], pf);
            }
        }
    }

    ctx->st.tomo_ntris = ntris;
    ctx->st.tomo_ms = (float)(now_ms() - t0);
    return ntris;
}

S4EXPORT int s4_ctx_link_stats(const S4Ctx *ctx, uint32_t v, uint32_t punctured,
                               uint32_t out_f[4], int32_t *out_chi,
                               uint32_t *out_non_manifold_tris)
{
    (void)ctx;
    if (v >= S4_NV) return -1;

    uint8_t v_seen[S4_NV];
    memset(v_seen, 0, sizeof(v_seen));
    uint32_t *edge_keys = (uint32_t *)malloc(sizeof(uint32_t) * 4096u);
    uint32_t *tri_keys = (uint32_t *)malloc(sizeof(uint32_t) * 2048u);
    if (!edge_keys || !tri_keys) {
        free(edge_keys);
        free(tri_keys);
        return -1;
    }
    uint32_t ne = 0u, nt = 0u, ntet = 0u;

    for (uint32_t s = 0; s < S4_NF4; s++) {
        if (punctured && s == K83_PUNCTURE_IDX) continue;
        const uint8_t *sv = K83_SIMPLICES[s];
        int found = -1;
        for (uint32_t k = 0; k < 5u; k++) {
            if (sv[k] == v) { found = (int)k; break; }
        }
        if (found < 0) continue;

        uint8_t tv[4];
        uint32_t m = 0u;
        for (uint32_t k = 0; k < 5u; k++) {
            if ((int)k != found) {
                tv[m++] = sv[k];
                v_seen[sv[k]] = 1u;
            }
        }
        ntet++;
        for (uint32_t a = 0; a < 4u; a++) {
            for (uint32_t b = a + 1u; b < 4u; b++) {
                if (ne < 4096u) edge_keys[ne++] = ((uint32_t)tv[a] << 7u) | (uint32_t)tv[b];
            }
        }
        for (uint32_t drop = 0; drop < 4u; drop++) {
            uint8_t f3[3];
            uint32_t c = 0u;
            for (uint32_t k = 0; k < 4u; k++) {
                if (k != drop) f3[c++] = tv[k];
            }
            if (nt < 2048u) {
                tri_keys[nt++] = ((uint32_t)f3[0] << 14u) | ((uint32_t)f3[1] << 7u) | (uint32_t)f3[2];
            }
        }
    }

    uint32_t f0 = 0u;
    for (uint32_t i = 0; i < S4_NV; i++) f0 += v_seen[i];

    qsort(edge_keys, ne, sizeof(uint32_t), cmp_u32);
    uint32_t f1 = 0u;
    for (uint32_t i = 0; i < ne; i++) {
        if (i == 0u || edge_keys[i] != edge_keys[i - 1u]) f1++;
    }

    qsort(tri_keys, nt, sizeof(uint32_t), cmp_u32);
    uint32_t f2 = 0u, non_m = 0u;
    uint32_t i = 0u;
    while (i < nt) {
        uint32_t j = i + 1u;
        while (j < nt && tri_keys[j] == tri_keys[i]) j++;
        uint32_t mult = j - i;
        f2++;
        if (mult != 2u) non_m++;
        i = j;
    }

    if (out_f) {
        out_f[0] = f0;
        out_f[1] = f1;
        out_f[2] = f2;
        out_f[3] = ntet;
    }
    if (out_chi) *out_chi = (int32_t)f0 - (int32_t)f1 + (int32_t)f2 - (int32_t)ntet;
    if (out_non_manifold_tris) *out_non_manifold_tris = non_m;
    free(edge_keys);
    free(tri_keys);
    return 0;
}

S4EXPORT int s4_ctx_build_link(S4Ctx *ctx, uint32_t v)
{
    if (!ctx || v >= S4_NV) return -1;
    ctx->st.link_v = v;
    s4_ctx_link_stats(ctx, v, ctx->st.punctured, ctx->st.link_f, &ctx->st.link_chi, NULL);
    rebuild_link_mesh(ctx);
    return 0;
}

S4EXPORT void s4_ctx_combinatorics(const S4Ctx *ctx, uint32_t punctured,
                                   uint32_t out_f[5], int32_t *out_chi,
                                   uint32_t *out_bnd_tets, uint32_t *out_non_manifold_tets)
{
    (void)ctx;
    uint32_t nf4 = punctured ? (S4_NF4 - 1u) : S4_NF4;
    uint32_t *e_keys = (uint32_t *)malloc(sizeof(uint32_t) * S4_NF4 * 10u);
    uint32_t *f2_keys = (uint32_t *)malloc(sizeof(uint32_t) * S4_NF4 * 10u);
    uint32_t *f3_keys = (uint32_t *)malloc(sizeof(uint32_t) * S4_NF4 * 5u);
    uint8_t v_seen[S4_NV];
    memset(v_seen, 0, sizeof(v_seen));

    uint32_t ne = 0u, n2 = 0u, n3 = 0u;
    for (uint32_t s = 0; s < S4_NF4; s++) {
        if (punctured && s == K83_PUNCTURE_IDX) continue;
        const uint8_t *sv = K83_SIMPLICES[s];
        for (uint32_t a = 0; a < 5u; a++) {
            v_seen[sv[a]] = 1u;
            for (uint32_t b = a + 1u; b < 5u; b++) {
                e_keys[ne++] = ((uint32_t)sv[a] << 7u) | (uint32_t)sv[b];
                for (uint32_t c = b + 1u; c < 5u; c++) {
                    f2_keys[n2++] = ((uint32_t)sv[a] << 14u) | ((uint32_t)sv[b] << 7u) | (uint32_t)sv[c];
                }
            }
        }
        for (uint32_t drop = 0; drop < 5u; drop++) {
            uint8_t t[4];
            uint32_t m = 0u;
            for (uint32_t k = 0; k < 5u; k++) {
                if (k != drop) t[m++] = sv[k];
            }
            f3_keys[n3++] = ((uint32_t)t[0] << 21u) | ((uint32_t)t[1] << 14u) |
                            ((uint32_t)t[2] << 7u) | (uint32_t)t[3];
        }
    }

    uint32_t f0 = 0u;
    for (uint32_t i = 0; i < S4_NV; i++) f0 += v_seen[i];

    qsort(e_keys, ne, sizeof(uint32_t), cmp_u32);
    uint32_t f1 = 0u;
    for (uint32_t i = 0; i < ne; i++) {
        if (i == 0u || e_keys[i] != e_keys[i - 1u]) f1++;
    }

    qsort(f2_keys, n2, sizeof(uint32_t), cmp_u32);
    uint32_t f2 = 0u;
    for (uint32_t i = 0; i < n2; i++) {
        if (i == 0u || f2_keys[i] != f2_keys[i - 1u]) f2++;
    }

    qsort(f3_keys, n3, sizeof(uint32_t), cmp_u32);
    uint32_t f3 = 0u, bnd = 0u, non_m = 0u;
    uint32_t i = 0u;
    while (i < n3) {
        uint32_t j = i + 1u;
        while (j < n3 && f3_keys[j] == f3_keys[i]) j++;
        uint32_t mult = j - i;
        f3++;
        if (mult == 1u) bnd++;
        else if (mult != 2u) non_m++;
        i = j;
    }

    free(e_keys);
    free(f2_keys);
    free(f3_keys);

    if (out_f) {
        out_f[0] = f0;
        out_f[1] = f1;
        out_f[2] = f2;
        out_f[3] = f3;
        out_f[4] = nf4;
    }
    if (out_chi) *out_chi = (int32_t)f0 - (int32_t)f1 + (int32_t)f2 - (int32_t)f3 + (int32_t)nf4;
    if (out_bnd_tets) *out_bnd_tets = bnd;
    if (out_non_manifold_tets) *out_non_manifold_tets = non_m;
}

S4EXPORT const S4State *s4_ctx_state(const S4Ctx *ctx) { return ctx ? &ctx->st : NULL; }
S4EXPORT const float *s4_ctx_pos3(const S4Ctx *ctx) { return ctx ? ctx->pos3 : NULL; }
S4EXPORT const float *s4_ctx_vattr(const S4Ctx *ctx) { return ctx ? ctx->vattr : NULL; }
S4EXPORT const uint16_t *s4_ctx_edges(const S4Ctx *ctx) { return ctx ? ctx->edges : NULL; }
S4EXPORT const uint8_t *s4_ctx_deg(const S4Ctx *ctx) { return ctx ? ctx->deg : NULL; }
S4EXPORT const uint8_t *s4_ctx_is_punc(const S4Ctx *ctx) { return ctx ? ctx->is_punc_v : NULL; }
S4EXPORT const double *s4_ctx_eigvals(const S4Ctx *ctx, uint32_t lap_type) { return ctx ? ctx->eigval[lap_type & 1u] : NULL; }
S4EXPORT const double *s4_ctx_eigvecs(const S4Ctx *ctx, uint32_t lap_type) { return ctx ? &ctx->eigvec[lap_type & 1u][0][0] : NULL; }
S4EXPORT const float *s4_ctx_eigvals_f32(const S4Ctx *ctx) { return ctx ? ctx->eigval_f32 : NULL; }
S4EXPORT const float *s4_ctx_tomo_pos(const S4Ctx *ctx) { return ctx ? ctx->tomo_pos : NULL; }
S4EXPORT const float *s4_ctx_tomo_nrm(const S4Ctx *ctx) { return ctx ? ctx->tomo_nrm : NULL; }
S4EXPORT const float *s4_ctx_tomo_attr(const S4Ctx *ctx) { return ctx ? ctx->tomo_attr : NULL; }
S4EXPORT const float *s4_ctx_tomo_punc(const S4Ctx *ctx) { return ctx ? ctx->tomo_punc : NULL; }
S4EXPORT const float *s4_ctx_link_pos(const S4Ctx *ctx) { return ctx ? ctx->link_pos : NULL; }
S4EXPORT const float *s4_ctx_link_nrm(const S4Ctx *ctx) { return ctx ? ctx->link_nrm : NULL; }
S4EXPORT const float *s4_ctx_link_attr(const S4Ctx *ctx) { return ctx ? ctx->link_attr : NULL; }
S4EXPORT const float *s4_ctx_link_punc(const S4Ctx *ctx) { return ctx ? ctx->link_punc : NULL; }
S4EXPORT const float *s4_ctx_punc_pos(const S4Ctx *ctx) { return ctx ? ctx->punc_pos : NULL; }
S4EXPORT const float *s4_ctx_punc_nrm(const S4Ctx *ctx) { return ctx ? ctx->punc_nrm : NULL; }

static S4Ctx *ensure_s4(void)
{
    if (!g_s4_ctx) {
        g_s4_ctx = s4_ctx_create();
        if (g_s4_ctx) s4_ctx_init(g_s4_ctx);
    }
    return g_s4_ctx;
}

S4EXPORT int s4_init(void)
{
    if (!g_s4_ctx) g_s4_ctx = s4_ctx_create();
    return s4_ctx_init(g_s4_ctx);
}

S4EXPORT void s4_set_lap(uint32_t lap_type) { s4_ctx_set_lap(ensure_s4(), lap_type); }
S4EXPORT void s4_set_dim(uint32_t dim_mode, uint32_t normalize_sphere) { s4_ctx_set_dim(ensure_s4(), dim_mode, normalize_sphere); }
S4EXPORT int s4_set_eigs(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4) { return s4_ctx_set_eigs(ensure_s4(), m0, m1, m2, m3, m4); }
S4EXPORT void s4_set_puncture(uint32_t punctured) { s4_ctx_set_puncture(ensure_s4(), punctured); }
S4EXPORT void s4_set_color_mode(uint32_t color_mode) { s4_ctx_set_color_mode(ensure_s4(), color_mode); }
S4EXPORT void s4_set_rotation(float xw, float yw, float zw, float xv, float wv) { s4_ctx_set_rotation(ensure_s4(), xw, yw, zw, xv, wv); }
S4EXPORT uint32_t s4_slice(float c) { return s4_ctx_slice(ensure_s4(), c); }
S4EXPORT int s4_build_link(uint32_t v) { return s4_ctx_build_link(ensure_s4(), v); }
S4EXPORT const S4State *s4_state_ptr(void) { return s4_ctx_state(ensure_s4()); }
S4EXPORT const float *s4_pos3_ptr(void) { return s4_ctx_pos3(ensure_s4()); }
S4EXPORT const float *s4_vattr_ptr(void) { return s4_ctx_vattr(ensure_s4()); }
S4EXPORT const uint16_t *s4_edges_ptr(void) { return s4_ctx_edges(ensure_s4()); }
S4EXPORT const uint8_t *s4_deg_ptr(void) { return s4_ctx_deg(ensure_s4()); }
S4EXPORT const uint8_t *s4_is_punc_ptr(void) { return s4_ctx_is_punc(ensure_s4()); }
S4EXPORT const float *s4_eigvals_f32_ptr(void) { return s4_ctx_eigvals_f32(ensure_s4()); }
S4EXPORT const float *s4_tomo_pos_ptr(void) { return s4_ctx_tomo_pos(ensure_s4()); }
S4EXPORT const float *s4_tomo_nrm_ptr(void) { return s4_ctx_tomo_nrm(ensure_s4()); }
S4EXPORT const float *s4_tomo_attr_ptr(void) { return s4_ctx_tomo_attr(ensure_s4()); }
S4EXPORT const float *s4_tomo_punc_ptr(void) { return s4_ctx_tomo_punc(ensure_s4()); }
S4EXPORT const float *s4_link_pos_ptr(void) { return s4_ctx_link_pos(ensure_s4()); }
S4EXPORT const float *s4_link_nrm_ptr(void) { return s4_ctx_link_nrm(ensure_s4()); }
S4EXPORT const float *s4_link_attr_ptr(void) { return s4_ctx_link_attr(ensure_s4()); }
S4EXPORT const float *s4_link_punc_ptr(void) { return s4_ctx_link_punc(ensure_s4()); }
S4EXPORT const float *s4_punc_pos_ptr(void) { return s4_ctx_punc_pos(ensure_s4()); }
S4EXPORT const float *s4_punc_nrm_ptr(void) { return s4_ctx_punc_nrm(ensure_s4()); }
