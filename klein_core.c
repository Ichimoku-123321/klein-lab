#include "klein_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#define KPI  3.14159265358979323846f
#define K2PI 6.28318530717958647692f

struct KleinCtx {
    _Alignas(64) KleinState st;
    _Alignas(16) float      pos4[KMAX_V * 4u];
    _Alignas(16) float      pos3[KMAX_V * 3u];
    _Alignas(16) float      norm3[KMAX_V * 3u];
    _Alignas(16) float      grad4[KMAX_V * 4u];
    _Alignas(16) float      work4[KMAX_V * 4u];
    _Alignas(16) float      mean4[KMAX_V * 4u];
    _Alignas(16) float      pos_bak[KMAX_V * 4u];
    _Alignas(16) float      dir4[KMAX_V * 4u];
    _Alignas(16) float      pcg_r[KMAX_V * 4u];
    _Alignas(16) float      pcg_p[KMAX_V * 4u];
    _Alignas(16) float      pcg_ap[KMAX_V * 4u];
    _Alignas(16) float      pcg_z[KMAX_V * 4u];
    _Alignas(16) float      mass[KMAX_V];
    _Alignas(16) float      bar_m[KMAX_V];
    _Alignas(16) float      pcg_diag[KMAX_V];
    _Alignas(16) uint8_t    is_bnd[KMAX_V];

    _Alignas(16) uint32_t   tri[KMAX_F * 3u];
    _Alignas(16) float      tc[KMAX_F * 4u];
    _Alignas(16) float      te1[KMAX_F * 4u];
    _Alignas(16) float      te2[KMAX_F * 4u];
    _Alignas(16) float      ta[KMAX_F];
    _Alignas(16) float      tlu[KMAX_F];
    _Alignas(16) float      tlw[KMAX_F];
    _Alignas(16) float      tgam[KMAX_F];
    _Alignas(16) uint32_t   tflags[KMAX_F];

    _Alignas(16) float      s_tcx[KMAX_F + 4u];
    _Alignas(16) float      s_tcy[KMAX_F + 4u];
    _Alignas(16) float      s_tcz[KMAX_F + 4u];
    _Alignas(16) float      s_tcw[KMAX_F + 4u];
    _Alignas(16) float      s_ta[KMAX_F + 4u];
    _Alignas(16) uint32_t   s_v0[KMAX_F + 4u];
    _Alignas(16) uint32_t   s_v1[KMAX_F + 4u];
    _Alignas(16) uint32_t   s_v2[KMAX_F + 4u];
    _Alignas(16) float      s_gcx[KMAX_F + 4u];
    _Alignas(16) float      s_gcy[KMAX_F + 4u];
    _Alignas(16) float      s_gcz[KMAX_F + 4u];
    _Alignas(16) float      s_gcw[KMAX_F + 4u];
    _Alignas(16) float      s_ga[KMAX_F + 4u];

    _Alignas(16) BvhNode    bvh[KMAX_BVH];
    _Alignas(16) float      bvh_gc[KMAX_BVH * 4u];
    _Alignas(16) float      bvh_ga[KMAX_BVH];
    _Alignas(16) uint32_t   morton[KMAX_F];
    _Alignas(16) uint32_t   order[KMAX_F];
    _Alignas(16) uint32_t   tmp_m[KMAX_F];
    _Alignas(16) uint32_t   tmp_o[KMAX_F];
    _Alignas(16) uint32_t   radix[256u];

    _Alignas(16) uint32_t   csr_row[KMAX_V + 1u];
    _Alignas(16) uint32_t   csr_col[KMAX_CSR_NNZ];
    _Alignas(16) float      csr_w[KMAX_CSR_NNZ];
    _Alignas(16) uint16_t   csr_ecnt[KMAX_CSR_NNZ];
    _Alignas(16) uint32_t   deg[KMAX_V];
    _Alignas(16) uint32_t   cur[KMAX_V];

    _Alignas(16) LogEntry   log[KLOG_CAP];
    uint32_t                rng;
};

static _Alignas(64) KleinCtx g_default_ctx;

static const KleinAbiInfo g_abi_info = {
    KLEIN_ABI_VERSION,
    (uint32_t)sizeof(KleinState),
    (uint32_t)sizeof(LogEntry),
    KLOG_CAP,
    KMAX_V,
    KMAX_F,
    (uint32_t)offsetof(KleinState, mode),
    (uint32_t)offsetof(KleinState, preset),
    (uint32_t)offsetof(KleinState, step),
    (uint32_t)offsetof(KleinState, n_v),
    (uint32_t)offsetof(KleinState, n_f),
    (uint32_t)offsetof(KleinState, isect_cnt),
    (uint32_t)offsetof(KleinState, is_4d),
    (uint32_t)offsetof(KleinState, log_head),
    (uint32_t)offsetof(KleinState, log_seq),
    (uint32_t)offsetof(KleinState, has_simd128),
    (uint32_t)offsetof(KleinState, tpe_p),
    (uint32_t)offsetof(KleinState, willmore_beta),
    (uint32_t)offsetof(KleinState, gauss_eps),
    (uint32_t)offsetof(KleinState, area_w),
    (uint32_t)offsetof(KleinState, dt_max),
    (uint32_t)offsetof(KleinState, total_area),
    (uint32_t)offsetof(KleinState, e_tpe),
    (uint32_t)offsetof(KleinState, e_will),
    (uint32_t)offsetof(KleinState, e_gauss),
    (uint32_t)offsetof(KleinState, e_mink),
    (uint32_t)offsetof(KleinState, gnorm),
    (uint32_t)offsetof(KleinState, min_sep),
    (uint32_t)offsetof(LogEntry, seq),
    (uint32_t)offsetof(LogEntry, step),
    (uint32_t)offsetof(LogEntry, tag),
    (uint32_t)offsetof(LogEntry, isect_cnt),
    (uint32_t)offsetof(LogEntry, e_tpe),
    (uint32_t)offsetof(LogEntry, e_will),
    (uint32_t)offsetof(LogEntry, e_gauss),
    (uint32_t)offsetof(LogEntry, e_mink),
    (uint32_t)offsetof(LogEntry, gnorm),
    (uint32_t)offsetof(LogEntry, dt),
    (uint32_t)offsetof(LogEntry, ms),
    (uint32_t)offsetof(LogEntry, min_sep),
    (uint32_t)offsetof(LogEntry, area_err),
    (uint32_t)offsetof(LogEntry, total_area),
    (uint32_t)offsetof(LogEntry, n_v),
    (uint32_t)offsetof(LogEntry, n_f)
};

KEXPORT const KleinAbiInfo *klein_abi_info(void) { return &g_abi_info; }
KEXPORT size_t klein_ctx_size(void) { return sizeof(KleinCtx); }
KEXPORT KleinCtx *klein_ctx_default(void) { return &g_default_ctx; }

KEXPORT KleinCtx *klein_ctx_create(void)
{
    size_t sz = (sizeof(KleinCtx) + 63u) & ~(size_t)63u;
    KleinCtx *c = (KleinCtx *)aligned_alloc(64u, sz);
    if (c) {
        memset(c, 0, sizeof(KleinCtx));
        c->rng = 0x9e3779b9u;
    }
    return c;
}

KEXPORT void klein_ctx_destroy(KleinCtx *ctx)
{
    if (ctx && ctx != &g_default_ctx)
        free(ctx);
}

static inline uint32_t xorshift32(KleinCtx *ctx)
{
    uint32_t x = ctx->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    ctx->rng = x;
    return x;
}

static inline float rand_sym(KleinCtx *ctx)
{
    return (float)(xorshift32(ctx) & 0x00ffffffu) * (1.0f / 8388608.0f) - 1.0f;
}

static inline float v4_dot(const float *a, const float *b)
{
#ifdef __wasm_simd128__
    v128_t p = wasm_f32x4_mul(wasm_v128_load(a), wasm_v128_load(b));
    v128_t s = wasm_f32x4_add(p, wasm_i32x4_shuffle(p, p, 2, 3, 0, 1));
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
#else
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
#endif
}

static inline void v4_sub(float *dst, const float *a, const float *b)
{
#ifdef __wasm_simd128__
    wasm_v128_store(dst, wasm_f32x4_sub(wasm_v128_load(a), wasm_v128_load(b)));
#else
    dst[0] = a[0] - b[0];
    dst[1] = a[1] - b[1];
    dst[2] = a[2] - b[2];
    dst[3] = a[3] - b[3];
#endif
}

static inline void v4_axpy(float *dst, const float *a, float s, const float *b)
{
#ifdef __wasm_simd128__
    v128_t va = wasm_v128_load(a);
    v128_t vb = wasm_v128_load(b);
    wasm_v128_store(dst, wasm_f32x4_add(va, wasm_f32x4_mul(vb, wasm_f32x4_splat(s))));
#else
    dst[0] = a[0] + s * b[0];
    dst[1] = a[1] + s * b[1];
    dst[2] = a[2] + s * b[2];
    dst[3] = a[3] + s * b[3];
#endif
}

static inline void v4_scale(float *dst, const float *a, float s)
{
#ifdef __wasm_simd128__
    wasm_v128_store(dst, wasm_f32x4_mul(wasm_v128_load(a), wasm_f32x4_splat(s)));
#else
    dst[0] = a[0] * s;
    dst[1] = a[1] * s;
    dst[2] = a[2] * s;
    dst[3] = a[3] * s;
#endif
}

static inline void v4_add_scaled(float *dst, const float *a, float s)
{
    v4_axpy(dst, dst, s, a);
}

static inline uint32_t part1by3(uint32_t x)
{
    x &= 0xffu;
    x = (x | (x << 12)) & 0x000f000fu;
    x = (x | (x << 6))  & 0x03030303u;
    x = (x | (x << 3))  & 0x11111111u;
    return x;
}

static inline uint32_t morton4_8(uint32_t x, uint32_t y, uint32_t z, uint32_t w)
{
    return part1by3(x) | (part1by3(y) << 1) | (part1by3(z) << 2) | (part1by3(w) << 3);
}

static inline uint32_t q8(float v, float lo, float inv)
{
    float t = (v - lo) * inv;
    if (t <= 0.0f) return 0u;
    if (t >= 1.0f) return 255u;
    return (uint32_t)(t * 255.0f);
}

static inline void add_quad_tris(KleinCtx *ctx, uint32_t *fi, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    uint32_t f = *fi;
    ctx->tri[f * 3u + 0u] = a; ctx->tri[f * 3u + 1u] = b; ctx->tri[f * 3u + 2u] = c;
    f++;
    ctx->tri[f * 3u + 0u] = a; ctx->tri[f * 3u + 1u] = c; ctx->tri[f * 3u + 2u] = d;
    *fi = f + 1u;
}

static inline int tris_share_vertex(const KleinCtx *ctx, uint32_t f0, uint32_t f1)
{
    uint32_t a0 = ctx->tri[f0 * 3u + 0u], a1 = ctx->tri[f0 * 3u + 1u], a2 = ctx->tri[f0 * 3u + 2u];
    uint32_t b0 = ctx->tri[f1 * 3u + 0u], b1 = ctx->tri[f1 * 3u + 1u], b2 = ctx->tri[f1 * 3u + 2u];
    return (a0 == b0 || a0 == b1 || a0 == b2 ||
            a1 == b0 || a1 == b1 || a1 == b2 ||
            a2 == b0 || a2 == b1 || a2 == b2);
}

static inline void tri_area_grad(const KleinCtx *ctx, uint32_t f, float scale, float *grad)
{
    float lu = ctx->tlu[f], lw = ctx->tlw[f];
    if (lu <= 1e-12f || lw <= 1e-12f) return;
    uint32_t i0 = ctx->tri[f * 3u + 0u];
    uint32_t i1 = ctx->tri[f * 3u + 1u];
    uint32_t i2 = ctx->tri[f * 3u + 2u];
    const float *e1 = &ctx->te1[f * 4u];
    const float *e2 = &ctx->te2[f * 4u];
    float gam = ctx->tgam[f];
    _Alignas(16) float gu[4], gw[4];
    v4_scale(gu, e1, 0.5f * lw);
    v4_axpy(gu, gu, -0.5f * gam, e2);
    v4_scale(gw, e2, 0.5f * lu);
    v4_scale(gu, gu, scale);
    v4_scale(gw, gw, scale);
    v4_add_scaled(&grad[i1 * 4u], gu, 1.0f);
    v4_add_scaled(&grad[i2 * 4u], gw, 1.0f);
    v4_add_scaled(&grad[i0 * 4u], gu, -1.0f);
    v4_add_scaled(&grad[i0 * 4u], gw, -1.0f);
}

KEXPORT void klein_ctx_log_emit(KleinCtx *ctx, uint16_t tag, float e_tpe, float e_will, float e_gauss,
                                float e_mink, float gnorm, float dt, float ms, float min_sep)
{
    uint32_t idx = ctx->st.log_head & KLOG_MASK;
    LogEntry *e = &ctx->log[idx];
    ctx->st.log_seq++;
    e->seq = ctx->st.log_seq;
    e->step = ctx->st.step;
    e->tag = tag;
    e->mode = (uint16_t)ctx->st.mode;
    e->isect_cnt = ctx->st.isect_cnt;
    e->e_tpe = e_tpe;
    e->e_will = e_will;
    e->e_gauss = e_gauss;
    e->e_mink = e_mink;
    e->gnorm = gnorm;
    e->dt = dt;
    e->ms = ms;
    e->min_sep = min_sep;
    e->area_err = (ctx->st.target_area > 1e-12f) ? (ctx->st.total_area / ctx->st.target_area - 1.0f) : 0.0f;
    e->total_area = ctx->st.total_area;
    e->n_v = ctx->st.n_v;
    e->n_f = ctx->st.n_f;
    ctx->st.log_head = (ctx->st.log_head + 1u) & KLOG_MASK;
}

KEXPORT void klein_ctx_log_set_ms(KleinCtx *ctx, float ms)
{
    if (ctx->st.log_seq == 0u) return;
    uint32_t idx = (ctx->st.log_head - 1u) & KLOG_MASK;
    ctx->log[idx].ms = ms;
}

static void gen_klein_grid(KleinCtx *ctx, uint32_t nu, uint32_t nv, uint32_t preset, float noise)
{
    uint32_t i, j, fi = 0;
    int half_v = (preset == KPRESET_LAWSON_4D);
    for (i = 0; i < nu; i++) {
        float u = (float)i * (K2PI / (float)nu);
        float cu = cosf(u), su = sinf(u);
        float cu2 = cosf(0.5f * u), su2 = sinf(0.5f * u);
        for (j = 0; j < nv; j++) {
            float v = ((float)j + (half_v ? 0.5f : 0.0f)) * (K2PI / (float)nv);
            float cv = cosf(v), sv = sinf(v);
            float *p = &ctx->pos4[(i * nv + j) * 4u];
            if (preset == KPRESET_KLEIN_4D) {
                float r = 1.0f + 0.42f * cv;
                p[0] = r * cu;
                p[1] = r * su;
                p[2] = 0.42f * sv * cu2;
                p[3] = 0.42f * sv * su2;
            } else if (preset == KPRESET_LAWSON_4D) {
                float a = 1.45f;
                p[0] = a * cu * cv;
                p[1] = a * su * cv;
                p[2] = a * cu2 * sv;
                p[3] = a * su2 * sv;
            } else if (preset == KPRESET_KLEIN_3D) {
                float r = 1.15f + 0.48f * (cu2 * sv - su2 * sinf(2.0f * v));
                p[0] = r * cu;
                p[1] = r * su;
                p[2] = 0.48f * (su2 * sv + cu2 * sinf(2.0f * v));
                p[3] = 0.0f;
            } else {
                float r = 1.0f + 0.38f * cv;
                p[0] = r * cu;
                p[1] = r * su;
                p[2] = 0.38f * sv;
                p[3] = 0.0f;
            }
            if (noise > 0.0f) {
                p[0] += noise * rand_sym(ctx);
                p[1] += noise * rand_sym(ctx);
                p[2] += noise * rand_sym(ctx);
                if (ctx->st.is_4d) p[3] += noise * rand_sym(ctx);
            }
        }
    }
    for (i = 0; i < nu; i++) {
        uint32_t in = (i + 1u == nu) ? 0u : i + 1u;
        int flip = (i + 1u == nu) && (preset != KPRESET_TORUS_3D);
        for (j = 0; j < nv; j++) {
            uint32_t jn = (j + 1u == nv) ? 0u : j + 1u;
            uint32_t j1 = flip ? (half_v ? (nv - 1u - j) : ((nv - j) % nv)) : j;
            uint32_t j2 = flip ? (half_v ? (nv - 1u - jn) : ((nv - jn) % nv)) : jn;
            add_quad_tris(ctx, &fi, i * nv + j, in * nv + j1, in * nv + j2, i * nv + jn);
        }
    }
    ctx->st.n_v = nu * nv;
    ctx->st.n_f = fi;
}

static void gen_mobius_grid(KleinCtx *ctx, uint32_t nu, uint32_t nv, float noise)
{
    uint32_t i, j, fi = 0;
    for (i = 0; i < nu; i++) {
        float u = (float)i * (K2PI / (float)nu);
        float cu = cosf(u), su = sinf(u);
        float cu2 = cosf(0.5f * u), su2 = sinf(0.5f * u);
        for (j = 0; j < nv; j++) {
            float v = -1.38f + 2.76f * ((float)j / (float)(nv - 1u));
            float r = 0.55f + 0.85f * v * cu2;
            float *p = &ctx->pos4[(i * nv + j) * 4u];
            p[0] = r * cu;
            p[1] = r * su;
            p[2] = 0.65f * v * su2 + 0.42f * v * sinf(1.5f * u);
            p[3] = 0.0f;
            if (noise > 0.0f) {
                p[0] += noise * rand_sym(ctx);
                p[1] += noise * rand_sym(ctx);
                p[2] += noise * rand_sym(ctx);
            }
        }
    }
    for (i = 0; i < nu; i++) {
        uint32_t in = (i + 1u == nu) ? 0u : i + 1u;
        int flip = (i + 1u == nu);
        for (j = 0; j + 1u < nv; j++) {
            uint32_t j1 = flip ? (nv - 1u - j) : j;
            uint32_t j2 = flip ? (nv - 2u - j) : (j + 1u);
            add_quad_tris(ctx, &fi, i * nv + j, in * nv + j1, in * nv + j2, i * nv + (j + 1u));
        }
    }
    ctx->st.n_v = nu * nv;
    ctx->st.n_f = fi;
}

KEXPORT void klein_ctx_update_geom(KleinCtx *ctx)
{
    uint32_t f, nf = ctx->st.n_f;
    float total_area = 0.0f;
    for (f = 0; f < nf; f++) {
        const float *p0 = &ctx->pos4[ctx->tri[f * 3u + 0u] * 4u];
        const float *p1 = &ctx->pos4[ctx->tri[f * 3u + 1u] * 4u];
        const float *p2 = &ctx->pos4[ctx->tri[f * 3u + 2u] * 4u];
        float *c = &ctx->tc[f * 4u];
        float *e1 = &ctx->te1[f * 4u];
        float *e2 = &ctx->te2[f * 4u];
        _Alignas(16) float u[4], w[4], wp[4];
        float lu2, lu, proj, lw2, lw;
#ifdef __wasm_simd128__
        v128_t s = wasm_f32x4_add(wasm_f32x4_add(wasm_v128_load(p0), wasm_v128_load(p1)),
                                  wasm_v128_load(p2));
        wasm_v128_store(c, wasm_f32x4_mul(s, wasm_f32x4_splat(1.0f / 3.0f)));
#else
        c[0] = (p0[0] + p1[0] + p2[0]) * (1.0f / 3.0f);
        c[1] = (p0[1] + p1[1] + p2[1]) * (1.0f / 3.0f);
        c[2] = (p0[2] + p1[2] + p2[2]) * (1.0f / 3.0f);
        c[3] = (p0[3] + p1[3] + p2[3]) * (1.0f / 3.0f);
#endif
        v4_sub(u, p1, p0);
        v4_sub(w, p2, p0);
        lu2 = v4_dot(u, u);
        if (lu2 > 1e-20f) {
            lu = sqrtf(lu2);
            v4_scale(e1, u, 1.0f / lu);
            proj = v4_dot(w, e1);
            v4_axpy(wp, w, -proj, e1);
            proj += v4_dot(wp, e1);
            v4_axpy(wp, w, -proj, e1);
            lw2 = v4_dot(wp, wp);
            if (lw2 > 1e-12f * lu2) {
                lw = sqrtf(lw2);
                v4_scale(e2, wp, 1.0f / lw);
                ctx->ta[f] = 0.5f * lu * lw;
                ctx->tlu[f] = lu;
                ctx->tlw[f] = lw;
                ctx->tgam[f] = proj;
            } else {
                memset(e2, 0, sizeof(float) * 4u);
                ctx->ta[f] = 0.0f;
                ctx->tlu[f] = lu;
                ctx->tlw[f] = 0.0f;
                ctx->tgam[f] = 0.0f;
            }
        } else {
            memset(e1, 0, sizeof(float) * 4u);
            memset(e2, 0, sizeof(float) * 4u);
            ctx->ta[f] = 0.0f;
            ctx->tlu[f] = 0.0f;
            ctx->tlw[f] = 0.0f;
            ctx->tgam[f] = 0.0f;
        }
        total_area += ctx->ta[f];
    }
    ctx->st.total_area = total_area;
}

static void radix_sort_morton(KleinCtx *ctx, uint32_t n)
{
    uint32_t pass, i;
    uint32_t *km = ctx->morton, *ko = ctx->order;
    uint32_t *tm = ctx->tmp_m, *to = ctx->tmp_o;
    for (pass = 0; pass < 4u; pass++) {
        uint32_t shift = pass * 8u;
        uint32_t sum = 0;
        memset(ctx->radix, 0, sizeof(ctx->radix));
        for (i = 0; i < n; i++)
            ctx->radix[(km[i] >> shift) & 255u]++;
        for (i = 0; i < 256u; i++) {
            uint32_t c = ctx->radix[i];
            ctx->radix[i] = sum;
            sum += c;
        }
        for (i = 0; i < n; i++) {
            uint32_t b = (km[i] >> shift) & 255u;
            uint32_t dst = ctx->radix[b]++;
            tm[dst] = km[i];
            to[dst] = ko[i];
        }
        {
            uint32_t *sw = km; km = tm; tm = sw;
            sw = ko; ko = to; to = sw;
        }
    }
}

static void bvh_compute_leaf(KleinCtx *ctx, BvhNode *nd)
{
    uint32_t i, k;
    float csum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float asum = 0.0f;
    float rmax2 = 0.0f;
    for (k = 0; k < 4u; k++) {
        nd->bmin[k] = 1e30f;
        nd->bmax[k] = -1e30f;
    }
    for (i = 0; i < nd->count; i++) {
        uint32_t pos = nd->first + i;
        uint32_t f = ctx->order[pos];
        float a = ctx->ta[f];
        const float *tc = &ctx->tc[f * 4u];
        ctx->s_tcx[pos] = tc[0];
        ctx->s_tcy[pos] = tc[1];
        ctx->s_tcz[pos] = tc[2];
        ctx->s_tcw[pos] = tc[3];
        ctx->s_ta[pos] = a;
        ctx->s_v0[pos] = ctx->tri[f * 3u + 0u];
        ctx->s_v1[pos] = ctx->tri[f * 3u + 1u];
        ctx->s_v2[pos] = ctx->tri[f * 3u + 2u];
        asum += a;
        for (k = 0; k < 4u; k++)
            csum[k] += tc[k] * a;
        for (uint32_t j = 0; j < 3u; j++) {
            const float *p = &ctx->pos4[ctx->tri[f * 3u + j] * 4u];
            for (k = 0; k < 4u; k++) {
                if (p[k] < nd->bmin[k]) nd->bmin[k] = p[k];
                if (p[k] > nd->bmax[k]) nd->bmax[k] = p[k];
            }
        }
    }
    nd->area = asum;
    if (asum > 1e-20f) {
        float inv = 1.0f / asum;
        for (k = 0; k < 4u; k++)
            nd->center[k] = csum[k] * inv;
    } else {
        for (k = 0; k < 4u; k++)
            nd->center[k] = 0.5f * (nd->bmin[k] + nd->bmax[k]);
    }
    for (i = 0; i < nd->count; i++) {
        uint32_t f = ctx->order[nd->first + i];
        _Alignas(16) float d[4];
        v4_sub(d, &ctx->tc[f * 4u], nd->center);
        float d2 = v4_dot(d, d);
        if (d2 > rmax2) rmax2 = d2;
    }
    nd->radius = sqrtf(rmax2);
}

static void bvh_merge_children(BvhNode *nd, const BvhNode *lc, const BvhNode *rc)
{
    uint32_t k;
    float asum = lc->area + rc->area;
    nd->area = asum;
    for (k = 0; k < 4u; k++) {
        nd->bmin[k] = (lc->bmin[k] < rc->bmin[k]) ? lc->bmin[k] : rc->bmin[k];
        nd->bmax[k] = (lc->bmax[k] > rc->bmax[k]) ? lc->bmax[k] : rc->bmax[k];
    }
    if (asum > 1e-20f) {
        float inv = 1.0f / asum;
        for (k = 0; k < 4u; k++)
            nd->center[k] = (lc->center[k] * lc->area + rc->center[k] * rc->area) * inv;
    } else {
        for (k = 0; k < 4u; k++)
            nd->center[k] = 0.5f * (nd->bmin[k] + nd->bmax[k]);
    }
    _Alignas(16) float dl[4], dr[4];
    v4_sub(dl, lc->center, nd->center);
    v4_sub(dr, rc->center, nd->center);
    float rl = sqrtf(v4_dot(dl, dl)) + lc->radius;
    float rr = sqrtf(v4_dot(dr, dr)) + rc->radius;
    nd->radius = (rl > rr) ? rl : rr;
}

static uint32_t bvh_build_rec(KleinCtx *ctx, uint32_t first, uint32_t count, uint32_t *alloc)
{
    if (*alloc >= KMAX_BVH)
        return 0xffffffffu;
    uint32_t idx = (*alloc)++;
    BvhNode *nd = &ctx->bvh[idx];
    nd->first = first;
    nd->count = count;
    if (count <= 8u || (*alloc + 2u) > KMAX_BVH) {
        nd->left = 0xffffffffu;
        nd->right = 0xffffffffu;
        bvh_compute_leaf(ctx, nd);
        return idx;
    }
    {
        uint32_t mid = count >> 1;
        uint32_t li = bvh_build_rec(ctx, first, mid, alloc);
        uint32_t ri = bvh_build_rec(ctx, first + mid, count - mid, alloc);
        nd->left = li;
        nd->right = ri;
        bvh_merge_children(nd, &ctx->bvh[li], &ctx->bvh[ri]);
    }
    return idx;
}

KEXPORT uint32_t klein_ctx_bvh_build(KleinCtx *ctx)
{
    uint32_t f, k, nf = ctx->st.n_f;
    float lo[4] = { 1e30f, 1e30f, 1e30f, 1e30f };
    float hi[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    float inv[4];
    uint32_t alloc = 0;
    if (nf == 0u) {
        ctx->st.bvh_nodes = 0u;
        return 0u;
    }
    for (f = 0; f < nf; f++) {
        const float *c = &ctx->tc[f * 4u];
        for (k = 0; k < 4u; k++) {
            if (c[k] < lo[k]) lo[k] = c[k];
            if (c[k] > hi[k]) hi[k] = c[k];
        }
    }
    for (k = 0; k < 4u; k++) {
        float sp = hi[k] - lo[k];
        inv[k] = (sp > 1e-12f) ? (1.0f / sp) : 0.0f;
    }
    for (f = 0; f < nf; f++) {
        const float *c = &ctx->tc[f * 4u];
        ctx->morton[f] = morton4_8(q8(c[0], lo[0], inv[0]),
                                   q8(c[1], lo[1], inv[1]),
                                   q8(c[2], lo[2], inv[2]),
                                   q8(c[3], lo[3], inv[3]));
        ctx->order[f] = f;
    }
    radix_sort_morton(ctx, nf);
    bvh_build_rec(ctx, 0u, nf, &alloc);
    ctx->st.bvh_nodes = alloc;
    return alloc;
}

KEXPORT void klein_ctx_bvh_refit(KleinCtx *ctx)
{
    uint32_t n = ctx->st.bvh_nodes;
    if (n == 0u) return;
    for (uint32_t idx = n; idx > 0u; idx--) {
        BvhNode *nd = &ctx->bvh[idx - 1u];
        if (nd->left == 0xffffffffu)
            bvh_compute_leaf(ctx, nd);
        else
            bvh_merge_children(nd, &ctx->bvh[nd->left], &ctx->bvh[nd->right]);
    }
}

static void sort_unique_row(uint32_t *a, uint32_t *len)
{
    uint32_t n = *len, i, j, w = 0;
    for (i = 1; i < n; i++) {
        uint32_t key = a[i];
        j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
    for (i = 0; i < n; i++) {
        if (w == 0u || a[i] != a[w - 1u])
            a[w++] = a[i];
    }
    *len = w;
}

KEXPORT uint32_t klein_ctx_csr_build(KleinCtx *ctx)
{
    uint32_t nv = ctx->st.n_v, nf = ctx->st.n_f;
    uint32_t i, f, off = 0, nnz = 0;
    memset(ctx->deg, 0, sizeof(uint32_t) * nv);
    for (f = 0; f < nf; f++) {
        ctx->deg[ctx->tri[f * 3u + 0u]] += 2u;
        ctx->deg[ctx->tri[f * 3u + 1u]] += 2u;
        ctx->deg[ctx->tri[f * 3u + 2u]] += 2u;
    }
    for (i = 0; i < nv; i++) {
        ctx->csr_row[i] = off;
        ctx->cur[i] = off;
        off += ctx->deg[i] + 1u;
    }
    ctx->csr_row[nv] = off;
    if (off > KMAX_CSR_NNZ) {
        ctx->st.csr_nnz = 0u;
        return 0u;
    }
    for (i = 0; i < nv; i++)
        ctx->csr_col[ctx->cur[i]++] = i;
    for (f = 0; f < nf; f++) {
        uint32_t a = ctx->tri[f * 3u + 0u];
        uint32_t b = ctx->tri[f * 3u + 1u];
        uint32_t c = ctx->tri[f * 3u + 2u];
        ctx->csr_col[ctx->cur[a]++] = b; ctx->csr_col[ctx->cur[a]++] = c;
        ctx->csr_col[ctx->cur[b]++] = a; ctx->csr_col[ctx->cur[b]++] = c;
        ctx->csr_col[ctx->cur[c]++] = a; ctx->csr_col[ctx->cur[c]++] = b;
    }
    for (i = 0; i < nv; i++) {
        uint32_t start = ctx->csr_row[i];
        uint32_t len = ctx->cur[i] - start;
        sort_unique_row(&ctx->csr_col[start], &len);
        ctx->csr_row[i] = nnz;
        if (nnz != start)
            memmove(&ctx->csr_col[nnz], &ctx->csr_col[start], sizeof(uint32_t) * len);
        nnz += len;
    }
    ctx->csr_row[nv] = nnz;
    ctx->st.csr_nnz = nnz;
    memset(ctx->is_bnd, 0, sizeof(uint8_t) * nv);
    memset(ctx->csr_ecnt, 0, sizeof(uint16_t) * nnz);
    for (f = 0; f < nf; f++) {
        uint32_t v[3];
        v[0] = ctx->tri[f * 3u + 0u];
        v[1] = ctx->tri[f * 3u + 1u];
        v[2] = ctx->tri[f * 3u + 2u];
        for (uint32_t e = 0; e < 3u; e++) {
            uint32_t u0 = v[e], u1 = v[(e + 1u) % 3u];
            if (u0 > u1) { uint32_t tmp = u0; u0 = u1; u1 = tmp; }
            for (uint32_t p = ctx->csr_row[u0]; p < ctx->csr_row[u0 + 1u]; p++) {
                if (ctx->csr_col[p] == u1) {
                    ctx->csr_ecnt[p]++;
                    break;
                }
            }
        }
    }
    for (i = 0; i < nv; i++) {
        for (uint32_t p = ctx->csr_row[i]; p < ctx->csr_row[i + 1u]; p++) {
            uint32_t j = ctx->csr_col[p];
            if (j > i && ctx->csr_ecnt[p] == 1u) {
                ctx->is_bnd[i] = 1u;
                ctx->is_bnd[j] = 1u;
            }
        }
    }
    return nnz;
}

KEXPORT uint32_t klein_ctx_count_boundary(const KleinCtx *ctx)
{
    uint32_t i, c = 0;
    for (i = 0; i < ctx->st.n_v; i++)
        c += ctx->is_bnd[i];
    return c;
}

static inline void csr_add_edge_w(KleinCtx *ctx, uint32_t u, uint32_t v, float lw)
{
    uint32_t b = ctx->csr_row[u], e = ctx->csr_row[u + 1u];
    for (uint32_t k = b; k < e; k++) {
        if (ctx->csr_col[k] == v) {
            ctx->csr_w[k] += lw;
            return;
        }
    }
}

static void h1_build_csr(KleinCtx *ctx, float lambda)
{
    uint32_t nv = ctx->st.n_v, nf = ctx->st.n_f, nnz = ctx->st.csr_nnz, i, f;
    float m_floor = (nv > 0u && ctx->st.total_area > 1e-8f) ? (1e-4f * ctx->st.total_area / (float)nv) : 1e-6f;
    memset(ctx->mass, 0, sizeof(float) * nv);
    memset(ctx->pcg_diag, 0, sizeof(float) * nv);
    if (nnz > 0u) memset(ctx->csr_w, 0, sizeof(float) * nnz);
    for (f = 0; f < nf; f++) {
        uint32_t idx[3];
        idx[0] = ctx->tri[f * 3u + 0u];
        idx[1] = ctx->tri[f * 3u + 1u];
        idx[2] = ctx->tri[f * 3u + 2u];
        float a = ctx->ta[f];
        if (a <= 1e-12f) continue;
        float a3 = a * (1.0f / 3.0f);
        ctx->mass[idx[0]] += a3;
        ctx->mass[idx[1]] += a3;
        ctx->mass[idx[2]] += a3;
        float inv4a = 1.0f / (4.0f * a);
        for (uint32_t k = 0; k < 3u; k++) {
            uint32_t u = idx[k], v = idx[(k + 1u) % 3u], opp = idx[(k + 2u) % 3u];
            _Alignas(16) float e1[4], e2[4];
            v4_sub(e1, &ctx->pos4[u * 4u], &ctx->pos4[opp * 4u]);
            v4_sub(e2, &ctx->pos4[v * 4u], &ctx->pos4[opp * 4u]);
            float w = v4_dot(e1, e2) * inv4a;
            if (w < 0.05f) w = 0.05f;
            if (w > 12.0f) w = 12.0f;
            float lw = lambda * w;
            ctx->pcg_diag[u] += lw;
            ctx->pcg_diag[v] += lw;
            csr_add_edge_w(ctx, u, v, lw);
            csr_add_edge_w(ctx, v, u, lw);
        }
    }
    for (i = 0; i < nv; i++) {
        if (ctx->mass[i] < m_floor) ctx->mass[i] = m_floor;
        ctx->pcg_diag[i] += ctx->mass[i];
    }
}

static void h1_matvec_csr(const KleinCtx *ctx, const float *in4, float *out4)
{
    uint32_t nv = ctx->st.n_v, i;
    for (i = 0; i < nv; i++) {
        const float *xi = &in4[i * 4u];
        float d = ctx->pcg_diag[i];
        float o0 = d * xi[0], o1 = d * xi[1], o2 = d * xi[2], o3 = d * xi[3];
        uint32_t b = ctx->csr_row[i], e = ctx->csr_row[i + 1u];
        for (uint32_t k = b; k < e; k++) {
            float w = ctx->csr_w[k];
            if (w == 0.0f) continue;
            const float *xj = &in4[ctx->csr_col[k] * 4u];
            o0 -= w * xj[0];
            o1 -= w * xj[1];
            o2 -= w * xj[2];
            o3 -= w * xj[3];
        }
        out4[i * 4u + 0u] = o0;
        out4[i * 4u + 1u] = o1;
        out4[i * 4u + 2u] = o2;
        out4[i * 4u + 3u] = o3;
    }
}

KEXPORT void klein_ctx_h1_matvec(KleinCtx *ctx, const float *in4, float *out4, float lambda)
{
    h1_build_csr(ctx, lambda);
    h1_matvec_csr(ctx, in4, out4);
}

KEXPORT void klein_ctx_sobolev_smooth(KleinCtx *ctx, const float *in4, float *out4, float lambda, uint32_t iters)
{
    uint32_t nv = ctx->st.n_v, i, it;
    if (nv == 0u || lambda <= 0.0f || iters == 0u) {
        memcpy(out4, in4, sizeof(float) * nv * 4u);
        return;
    }
    h1_build_csr(ctx, lambda);
    memset(out4, 0, sizeof(float) * nv * 4u);
    memcpy(ctx->pcg_r, in4, sizeof(float) * nv * 4u);
    double rz = 0.0;
    for (i = 0; i < nv; i++) {
        float invd = 1.0f / ctx->pcg_diag[i];
        v4_scale(&ctx->pcg_z[i * 4u], &ctx->pcg_r[i * 4u], invd);
        memcpy(&ctx->pcg_p[i * 4u], &ctx->pcg_z[i * 4u], sizeof(float) * 4u);
        rz += (double)v4_dot(&ctx->pcg_r[i * 4u], &ctx->pcg_z[i * 4u]);
    }
    if (rz <= 1e-30) return;
    for (it = 0; it < iters; it++) {
        h1_matvec_csr(ctx, ctx->pcg_p, ctx->pcg_ap);
        double pap = 0.0;
        for (i = 0; i < nv; i++)
            pap += (double)v4_dot(&ctx->pcg_p[i * 4u], &ctx->pcg_ap[i * 4u]);
        if (pap <= 1e-30) break;
        float alpha = (float)(rz / pap);
        double rz_new = 0.0;
        for (i = 0; i < nv; i++) {
            v4_add_scaled(&out4[i * 4u], &ctx->pcg_p[i * 4u], alpha);
            v4_add_scaled(&ctx->pcg_r[i * 4u], &ctx->pcg_ap[i * 4u], -alpha);
            float invd = 1.0f / ctx->pcg_diag[i];
            v4_scale(&ctx->pcg_z[i * 4u], &ctx->pcg_r[i * 4u], invd);
            rz_new += (double)v4_dot(&ctx->pcg_r[i * 4u], &ctx->pcg_z[i * 4u]);
        }
        if (rz_new <= 1e-24) break;
        float beta = (float)(rz_new / rz);
        for (i = 0; i < nv; i++)
            v4_axpy(&ctx->pcg_p[i * 4u], &ctx->pcg_z[i * 4u], beta, &ctx->pcg_p[i * 4u]);
        rz = rz_new;
    }
}

static inline float fast_tpe_pow(float q, float hp)
{
    if (hp == 3.0f) return q * q * q;
    if (hp == 2.0f) return q * q;
    if (hp == 1.0f) return q;
    if (hp == 4.0f) { float q2 = q * q; return q2 * q2; }
    if (hp == 1.5f) return q * sqrtf(q);
    if (hp == 2.5f) return q * q * sqrtf(q);
    return powf(q, hp);
}

#ifdef __wasm_simd128__
static inline v128_t fast_tpe_pow_v4(v128_t q, float hp)
{
    if (hp == 3.0f) return wasm_f32x4_mul(wasm_f32x4_mul(q, q), q);
    if (hp == 2.0f) return wasm_f32x4_mul(q, q);
    if (hp == 1.0f) return q;
    if (hp == 4.0f) { v128_t q2 = wasm_f32x4_mul(q, q); return wasm_f32x4_mul(q2, q2); }
    if (hp == 1.5f) return wasm_f32x4_mul(q, wasm_f32x4_sqrt(q));
    if (hp == 2.5f) return wasm_f32x4_mul(wasm_f32x4_mul(q, q), wasm_f32x4_sqrt(q));
    _Alignas(16) float tmp[4];
    wasm_v128_store(tmp, q);
    tmp[0] = powf(tmp[0], hp);
    tmp[1] = powf(tmp[1], hp);
    tmp[2] = powf(tmp[2], hp);
    tmp[3] = powf(tmp[3], hp);
    return wasm_v128_load(tmp);
}
#endif

typedef struct {
    _Alignas(16) float gd[4];
    _Alignas(16) float vu[4];
    _Alignas(16) float vw[4];
    float              af;
} TpeSrcAcc;

static inline float tpe_pair_accum(KleinCtx *ctx, uint32_t f, const float *y, float ay, int target_f,
                                   int node_idx, float p, float *min_sep, int eval_grad, TpeSrcAcc *acc)
{
    float as = ctx->ta[f];
    if (as <= 1e-12f || ay <= 1e-12f) return 0.0f;
    const float *xs = &ctx->tc[f * 4u];
    const float *e1 = &ctx->te1[f * 4u];
    const float *e2 = &ctx->te2[f * 4u];
    _Alignas(16) float d[4], vp[4], gd[4];
    v4_sub(d, xs, y);
    float r2 = v4_dot(d, d);
    if (r2 < 1e-10f) r2 = 1e-10f;
    if (min_sep && r2 < *min_sep) *min_sep = r2;
    float t1 = v4_dot(d, e1);
    float t2 = v4_dot(d, e2);
    v4_axpy(vp, d, -t1, e1);
    v4_axpy(vp, vp, -t2, e2);
    float n2 = v4_dot(vp, vp);
    if (n2 < 1e-16f) return 0.0f;
    float inv_r2 = 1.0f / r2;
    float q = n2 * inv_r2 * inv_r2;
    float k = fast_tpe_pow(q, 0.5f * p);
    float contrib = as * ay * k;
    if (!eval_grad)
        return contrib;
    float s_vp = contrib * (p / n2);
    float s_d = contrib * (-2.0f * p * inv_r2);
    v4_scale(gd, vp, s_vp);
    v4_axpy(gd, gd, s_d, d);

    float beta = t2 / ctx->tlw[f];
    float alpha = (t1 - beta * ctx->tgam[f]) / ctx->tlu[f];
    v4_add_scaled(acc->gd, gd, 1.0f);
    v4_add_scaled(acc->vu, vp, -s_vp * alpha);
    v4_add_scaled(acc->vw, vp, -s_vp * beta);
    acc->af += ay * k;

    if (target_f >= 0) {
        uint32_t tf = (uint32_t)target_f;
        uint32_t j0 = ctx->tri[tf * 3u + 0u];
        uint32_t j1 = ctx->tri[tf * 3u + 1u];
        uint32_t j2 = ctx->tri[tf * 3u + 2u];
        float mg3 = -1.0f / 3.0f;
        v4_add_scaled(&ctx->grad4[j0 * 4u], gd, mg3);
        v4_add_scaled(&ctx->grad4[j1 * 4u], gd, mg3);
        v4_add_scaled(&ctx->grad4[j2 * 4u], gd, mg3);
        tri_area_grad(ctx, tf, as * k, ctx->grad4);
    } else if (node_idx >= 0) {
        uint32_t ni = (uint32_t)node_idx;
        float inv_ay = 1.0f / ay;
        v4_add_scaled(&ctx->bvh_gc[ni * 4u], gd, -inv_ay);
        ctx->bvh_ga[ni] += as * k + v4_dot(gd, y) * inv_ay;
    }
    return contrib;
}

static inline double tpe_leaf_soa4(KleinCtx *ctx, uint32_t f, uint32_t base,
                                   uint32_t i0, uint32_t i1, uint32_t i2,
                                   float p, float *min_sep, int eval_grad, TpeSrcAcc *acc)
{
    float as = ctx->ta[f];
    if (as <= 1e-12f) return 0.0;
    const float *xs = &ctx->tc[f * 4u];
    const float *e1 = &ctx->te1[f * 4u];
    const float *e2 = &ctx->te2[f * 4u];
    float hp = 0.5f * p;
    float xs0 = xs[0], xs1 = xs[1], xs2 = xs[2], xs3 = xs[3];
    float e10 = e1[0], e11 = e1[1], e12 = e1[2], e13 = e1[3];
    float e20 = e2[0], e21 = e2[1], e22 = e2[2], e23 = e2[3];

    _Alignas(16) float vmask[4];
    uint32_t any_valid = 0u;
    for (uint32_t l = 0; l < 4u; l++) {
        uint32_t pos = base + l;
        uint32_t tf = ctx->order[pos];
        uint32_t b0 = ctx->s_v0[pos], b1 = ctx->s_v1[pos], b2 = ctx->s_v2[pos];
        uint32_t ok = (tf != f && ctx->s_ta[pos] > 1e-12f &&
                       i0 != b0 && i0 != b1 && i0 != b2 &&
                       i1 != b0 && i1 != b1 && i1 != b2 &&
                       i2 != b0 && i2 != b1 && i2 != b2) ? 1u : 0u;
        vmask[l] = ok ? 1.0f : 0.0f;
        any_valid |= ok;
    }
    if (!any_valid) return 0.0;

    float inv_tlu = eval_grad ? (1.0f / ctx->tlu[f]) : 0.0f;
    float inv_tlw = eval_grad ? (1.0f / ctx->tlw[f]) : 0.0f;
    float gam = ctx->tgam[f];

#ifdef __wasm_simd128__
    v128_t vm = wasm_v128_load(vmask);
    v128_t vdx = wasm_f32x4_sub(wasm_f32x4_splat(xs0), wasm_v128_load(&ctx->s_tcx[base]));
    v128_t vdy = wasm_f32x4_sub(wasm_f32x4_splat(xs1), wasm_v128_load(&ctx->s_tcy[base]));
    v128_t vdz = wasm_f32x4_sub(wasm_f32x4_splat(xs2), wasm_v128_load(&ctx->s_tcz[base]));
    v128_t vdw = wasm_f32x4_sub(wasm_f32x4_splat(xs3), wasm_v128_load(&ctx->s_tcw[base]));
    v128_t vr2 = wasm_f32x4_add(
        wasm_f32x4_add(wasm_f32x4_mul(vdx, vdx), wasm_f32x4_mul(vdy, vdy)),
        wasm_f32x4_add(wasm_f32x4_mul(vdz, vdz), wasm_f32x4_mul(vdw, vdw)));
    vr2 = wasm_f32x4_max(vr2, wasm_f32x4_splat(1e-10f));
    if (min_sep) {
        _Alignas(16) float r2_tmp[4];
        wasm_v128_store(r2_tmp, vr2);
        float ms = *min_sep;
        for (uint32_t l = 0; l < 4u; l++)
            if (vmask[l] > 0.5f && r2_tmp[l] < ms) ms = r2_tmp[l];
        *min_sep = ms;
    }
    v128_t vt1 = wasm_f32x4_add(
        wasm_f32x4_add(wasm_f32x4_mul(vdx, wasm_f32x4_splat(e10)), wasm_f32x4_mul(vdy, wasm_f32x4_splat(e11))),
        wasm_f32x4_add(wasm_f32x4_mul(vdz, wasm_f32x4_splat(e12)), wasm_f32x4_mul(vdw, wasm_f32x4_splat(e13))));
    v128_t vt2 = wasm_f32x4_add(
        wasm_f32x4_add(wasm_f32x4_mul(vdx, wasm_f32x4_splat(e20)), wasm_f32x4_mul(vdy, wasm_f32x4_splat(e21))),
        wasm_f32x4_add(wasm_f32x4_mul(vdz, wasm_f32x4_splat(e22)), wasm_f32x4_mul(vdw, wasm_f32x4_splat(e23))));
    v128_t vvpx = wasm_f32x4_sub(wasm_f32x4_sub(vdx, wasm_f32x4_mul(vt1, wasm_f32x4_splat(e10))), wasm_f32x4_mul(vt2, wasm_f32x4_splat(e20)));
    v128_t vvpy = wasm_f32x4_sub(wasm_f32x4_sub(vdy, wasm_f32x4_mul(vt1, wasm_f32x4_splat(e11))), wasm_f32x4_mul(vt2, wasm_f32x4_splat(e21)));
    v128_t vvpz = wasm_f32x4_sub(wasm_f32x4_sub(vdz, wasm_f32x4_mul(vt1, wasm_f32x4_splat(e12))), wasm_f32x4_mul(vt2, wasm_f32x4_splat(e22)));
    v128_t vvpw = wasm_f32x4_sub(wasm_f32x4_sub(vdw, wasm_f32x4_mul(vt1, wasm_f32x4_splat(e13))), wasm_f32x4_mul(vt2, wasm_f32x4_splat(e23)));
    v128_t vn2 = wasm_f32x4_add(
        wasm_f32x4_add(wasm_f32x4_mul(vvpx, vvpx), wasm_f32x4_mul(vvpy, vvpy)),
        wasm_f32x4_add(wasm_f32x4_mul(vvpz, vvpz), wasm_f32x4_mul(vvpw, vvpw)));
    v128_t vgt = wasm_f32x4_ge(vn2, wasm_f32x4_splat(1e-16f));
    vm = wasm_v128_and(vm, vgt);
    v128_t vinv = wasm_f32x4_div(wasm_f32x4_splat(1.0f), vr2);
    v128_t vq = wasm_f32x4_mul(vn2, wasm_f32x4_mul(vinv, vinv));
    v128_t vk = wasm_f32x4_mul(fast_tpe_pow_v4(vq, hp), vm);
    v128_t vay = wasm_v128_load(&ctx->s_ta[base]);
    v128_t vayk = wasm_f32x4_mul(vay, vk);
    v128_t vcontrib = wasm_f32x4_mul(wasm_f32x4_splat(as), vayk);

    _Alignas(16) float c_tmp[4];
    wasm_v128_store(c_tmp, vcontrib);
    double sum = (double)c_tmp[0] + (double)c_tmp[1] + (double)c_tmp[2] + (double)c_tmp[3];
    if (!eval_grad) return sum;

    v128_t vn2_safe = wasm_f32x4_max(vn2, wasm_f32x4_splat(1e-16f));
    v128_t vsvp = wasm_f32x4_mul(vcontrib, wasm_f32x4_div(wasm_f32x4_splat(p), vn2_safe));
    v128_t vsd  = wasm_f32x4_mul(vcontrib, wasm_f32x4_mul(wasm_f32x4_splat(-2.0f * p), vinv));
    v128_t vgd0 = wasm_f32x4_add(wasm_f32x4_mul(vvpx, vsvp), wasm_f32x4_mul(vdx, vsd));
    v128_t vgd1 = wasm_f32x4_add(wasm_f32x4_mul(vvpy, vsvp), wasm_f32x4_mul(vdy, vsd));
    v128_t vgd2 = wasm_f32x4_add(wasm_f32x4_mul(vvpz, vsvp), wasm_f32x4_mul(vdz, vsd));
    v128_t vgd3 = wasm_f32x4_add(wasm_f32x4_mul(vvpw, vsvp), wasm_f32x4_mul(vdw, vsd));

    wasm_v128_store(&ctx->s_gcx[base], wasm_f32x4_add(wasm_v128_load(&ctx->s_gcx[base]), vgd0));
    wasm_v128_store(&ctx->s_gcy[base], wasm_f32x4_add(wasm_v128_load(&ctx->s_gcy[base]), vgd1));
    wasm_v128_store(&ctx->s_gcz[base], wasm_f32x4_add(wasm_v128_load(&ctx->s_gcz[base]), vgd2));
    wasm_v128_store(&ctx->s_gcw[base], wasm_f32x4_add(wasm_v128_load(&ctx->s_gcw[base]), vgd3));
    wasm_v128_store(&ctx->s_ga[base],  wasm_f32x4_add(wasm_v128_load(&ctx->s_ga[base]),
                                                      wasm_f32x4_mul(wasm_f32x4_splat(as), vk)));

    v128_t vbeta  = wasm_f32x4_mul(vt2, wasm_f32x4_splat(inv_tlw));
    v128_t valpha = wasm_f32x4_mul(wasm_f32x4_sub(vt1, wasm_f32x4_mul(vbeta, wasm_f32x4_splat(gam))),
                                   wasm_f32x4_splat(inv_tlu));
    v128_t vcu = wasm_f32x4_neg(wasm_f32x4_mul(vsvp, valpha));
    v128_t vcw = wasm_f32x4_neg(wasm_f32x4_mul(vsvp, vbeta));

    _Alignas(16) float t[4];
    wasm_v128_store(t, vgd0); acc->gd[0] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, vgd1); acc->gd[1] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, vgd2); acc->gd[2] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, vgd3); acc->gd[3] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpx, vcu)); acc->vu[0] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpy, vcu)); acc->vu[1] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpz, vcu)); acc->vu[2] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpw, vcu)); acc->vu[3] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpx, vcw)); acc->vw[0] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpy, vcw)); acc->vw[1] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpz, vcw)); acc->vw[2] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, wasm_f32x4_mul(vvpw, vcw)); acc->vw[3] += t[0] + t[1] + t[2] + t[3];
    wasm_v128_store(t, vayk); acc->af += t[0] + t[1] + t[2] + t[3];
    return sum;
#else
    const float *restrict cx = &ctx->s_tcx[base];
    const float *restrict cy = &ctx->s_tcy[base];
    const float *restrict cz = &ctx->s_tcz[base];
    const float *restrict cw = &ctx->s_tcw[base];
    const float *restrict ta = &ctx->s_ta[base];
    float *restrict gcx = &ctx->s_gcx[base];
    float *restrict gcy = &ctx->s_gcy[base];
    float *restrict gcz = &ctx->s_gcz[base];
    float *restrict gcw = &ctx->s_gcw[base];
    float *restrict ga  = &ctx->s_ga[base];

    _Alignas(16) float dx[4], dy[4], dz[4], dw[4];
    _Alignas(16) float r2[4], inv_r2[4], t1[4], t2[4];
    _Alignas(16) float vpx[4], vpy[4], vpz[4], vpw[4];
    _Alignas(16) float n2[4], q4[4], k4[4];

    for (uint32_t l = 0; l < 4u; l++) {
        dx[l] = xs0 - cx[l];
        dy[l] = xs1 - cy[l];
        dz[l] = xs2 - cz[l];
        dw[l] = xs3 - cw[l];
        float rr = dx[l] * dx[l] + dy[l] * dy[l] + dz[l] * dz[l] + dw[l] * dw[l];
        r2[l] = (rr < 1e-10f) ? 1e-10f : rr;
        inv_r2[l] = 1.0f / r2[l];
        t1[l] = dx[l] * e10 + dy[l] * e11 + dz[l] * e12 + dw[l] * e13;
        t2[l] = dx[l] * e20 + dy[l] * e21 + dz[l] * e22 + dw[l] * e23;
        vpx[l] = dx[l] - t1[l] * e10 - t2[l] * e20;
        vpy[l] = dy[l] - t1[l] * e11 - t2[l] * e21;
        vpz[l] = dz[l] - t1[l] * e12 - t2[l] * e22;
        vpw[l] = dw[l] - t1[l] * e13 - t2[l] * e23;
        n2[l] = vpx[l] * vpx[l] + vpy[l] * vpy[l] + vpz[l] * vpz[l] + vpw[l] * vpw[l];
        q4[l] = n2[l] * inv_r2[l] * inv_r2[l];
    }

    if (min_sep) {
        float ms = *min_sep;
        for (uint32_t l = 0; l < 4u; l++)
            if (vmask[l] > 0.5f && r2[l] < ms) ms = r2[l];
        *min_sep = ms;
    }

    if (hp == 3.0f) {
        for (uint32_t l = 0; l < 4u; l++) {
            float m2 = (n2[l] >= 1e-16f) ? vmask[l] : 0.0f;
            float q = q4[l];
            k4[l] = q * q * q * m2;
        }
    } else if (hp == 2.0f) {
        for (uint32_t l = 0; l < 4u; l++) {
            float m2 = (n2[l] >= 1e-16f) ? vmask[l] : 0.0f;
            float q = q4[l];
            k4[l] = q * q * m2;
        }
    } else {
        for (uint32_t l = 0; l < 4u; l++) {
            float m2 = (n2[l] >= 1e-16f) ? vmask[l] : 0.0f;
            k4[l] = fast_tpe_pow(q4[l], hp) * m2;
        }
    }

    float sum_f = 0.0f;
    if (!eval_grad) {
        for (uint32_t l = 0; l < 4u; l++)
            sum_f += as * ta[l] * k4[l];
        return (double)sum_f;
    }

    float gd0s = 0.0f, gd1s = 0.0f, gd2s = 0.0f, gd3s = 0.0f;
    float vu0s = 0.0f, vu1s = 0.0f, vu2s = 0.0f, vu3s = 0.0f;
    float vw0s = 0.0f, vw1s = 0.0f, vw2s = 0.0f, vw3s = 0.0f;
    float afs  = 0.0f;
    for (uint32_t l = 0; l < 4u; l++) {
        float ayk = ta[l] * k4[l];
        float contrib = as * ayk;
        sum_f += contrib;
        float n2s = (n2[l] >= 1e-16f) ? n2[l] : 1e-16f;
        float s_vp = contrib * (p / n2s);
        float s_d  = contrib * (-2.0f * p * inv_r2[l]);
        float gd0 = vpx[l] * s_vp + dx[l] * s_d;
        float gd1 = vpy[l] * s_vp + dy[l] * s_d;
        float gd2 = vpz[l] * s_vp + dz[l] * s_d;
        float gd3 = vpw[l] * s_vp + dw[l] * s_d;
        gcx[l] += gd0;
        gcy[l] += gd1;
        gcz[l] += gd2;
        gcw[l] += gd3;
        ga[l]  += as * k4[l];
        float beta = t2[l] * inv_tlw;
        float alpha = (t1[l] - beta * gam) * inv_tlu;
        float cu = -s_vp * alpha;
        float cwv = -s_vp * beta;
        gd0s += gd0; gd1s += gd1; gd2s += gd2; gd3s += gd3;
        vu0s += vpx[l] * cu; vu1s += vpy[l] * cu; vu2s += vpz[l] * cu; vu3s += vpw[l] * cu;
        vw0s += vpx[l] * cwv; vw1s += vpy[l] * cwv; vw2s += vpz[l] * cwv; vw3s += vpw[l] * cwv;
        afs  += ayk;
    }
    acc->gd[0] += gd0s; acc->gd[1] += gd1s; acc->gd[2] += gd2s; acc->gd[3] += gd3s;
    acc->vu[0] += vu0s; acc->vu[1] += vu1s; acc->vu[2] += vu2s; acc->vu[3] += vu3s;
    acc->vw[0] += vw0s; acc->vw[1] += vw1s; acc->vw[2] += vw2s; acc->vw[3] += vw3s;
    acc->af    += afs;
    return (double)sum_f;
#endif
}

static void bvh_push_down_grad(KleinCtx *ctx)
{
    uint32_t n = ctx->st.bvh_nodes;
    if (n == 0u) return;
    for (uint32_t idx = 0; idx < n; idx++) {
        const BvhNode *nd = &ctx->bvh[idx];
        const float *vn = &ctx->bvh_gc[idx * 4u];
        float sn = ctx->bvh_ga[idx];
        if (nd->left != 0xffffffffu) {
            uint32_t li = nd->left, ri = nd->right;
            v4_add_scaled(&ctx->bvh_gc[li * 4u], vn, 1.0f);
            v4_add_scaled(&ctx->bvh_gc[ri * 4u], vn, 1.0f);
            ctx->bvh_ga[li] += sn;
            ctx->bvh_ga[ri] += sn;
        } else {
            for (uint32_t k = 0; k < nd->count; k++) {
                uint32_t tf = ctx->order[nd->first + k];
                float at = ctx->ta[tf];
                if (at <= 1e-12f) continue;
                float g3 = at * (1.0f / 3.0f);
                uint32_t j0 = ctx->tri[tf * 3u + 0u];
                uint32_t j1 = ctx->tri[tf * 3u + 1u];
                uint32_t j2 = ctx->tri[tf * 3u + 2u];
                v4_add_scaled(&ctx->grad4[j0 * 4u], vn, g3);
                v4_add_scaled(&ctx->grad4[j1 * 4u], vn, g3);
                v4_add_scaled(&ctx->grad4[j2 * 4u], vn, g3);
                float ga = sn + v4_dot(vn, &ctx->tc[tf * 4u]);
                tri_area_grad(ctx, tf, ga, ctx->grad4);
            }
        }
    }
}

static float eval_tpe_internal(KleinCtx *ctx, int use_bvh, float *min_sep_out, int eval_grad)
{
    uint32_t f, nf = ctx->st.n_f;
    float p = ctx->st.tpe_p;
    float theta = ctx->st.tpe_theta;
    float th2 = theta * theta;
    double total = 0.0;
    float min_r2 = 1e30f;
    uint32_t stack[256u];
    int bvh_ovf = 0;

    if (use_bvh && eval_grad && ctx->st.bvh_nodes > 0u) {
        memset(ctx->bvh_gc, 0, sizeof(float) * ctx->st.bvh_nodes * 4u);
        memset(ctx->bvh_ga, 0, sizeof(float) * ctx->st.bvh_nodes);
        memset(ctx->s_gcx, 0, sizeof(float) * nf);
        memset(ctx->s_gcy, 0, sizeof(float) * nf);
        memset(ctx->s_gcz, 0, sizeof(float) * nf);
        memset(ctx->s_gcw, 0, sizeof(float) * nf);
        memset(ctx->s_ga,  0, sizeof(float) * nf);
    }

    for (f = 0; f < nf; f++) {
        TpeSrcAcc acc;
        memset(&acc, 0, sizeof(acc));
        uint32_t i0 = ctx->tri[f * 3u + 0u];
        uint32_t i1 = ctx->tri[f * 3u + 1u];
        uint32_t i2 = ctx->tri[f * 3u + 2u];

        if (!use_bvh || ctx->st.bvh_nodes == 0u) {
            for (uint32_t t = 0; t < nf; t++) {
                if (t == f || tris_share_vertex(ctx, f, t)) continue;
                total += tpe_pair_accum(ctx, f, &ctx->tc[t * 4u], ctx->ta[t], (int)t, -1, p, &min_r2, eval_grad, &acc);
            }
        } else {
            uint32_t sp = 0u;
            const float *xs = &ctx->tc[f * 4u];
            stack[sp++] = 0u;
            while (sp > 0u) {
                uint32_t ni = stack[--sp];
                const BvhNode *nd = &ctx->bvh[ni];
                _Alignas(16) float d[4];
                v4_sub(d, xs, nd->center);
                float d2 = v4_dot(d, d);
                if (nd->left == 0xffffffffu) {
                    uint32_t k = 0;
                    for (; k + 4u <= nd->count; k += 4u)
                        total += tpe_leaf_soa4(ctx, f, nd->first + k, i0, i1, i2, p, &min_r2, eval_grad, &acc);
                    for (; k < nd->count; k++) {
                        uint32_t t = ctx->order[nd->first + k];
                        if (t == f || tris_share_vertex(ctx, f, t)) continue;
                        total += tpe_pair_accum(ctx, f, &ctx->tc[t * 4u], ctx->ta[t], (int)t, -1, p, &min_r2, eval_grad, &acc);
                    }
                } else if (nd->radius * nd->radius < th2 * d2) {
                    total += tpe_pair_accum(ctx, f, nd->center, nd->area, -1, (int)ni, p, &min_r2, eval_grad, &acc);
                } else if (sp + 2u <= 256u) {
                    stack[sp++] = nd->left;
                    stack[sp++] = nd->right;
                } else {
                    bvh_ovf = 1;
                }
            }
        }

        if (eval_grad) {
            float g3 = 1.0f / 3.0f;
            v4_add_scaled(&ctx->grad4[i0 * 4u], acc.gd, g3);
            v4_add_scaled(&ctx->grad4[i1 * 4u], acc.gd, g3);
            v4_add_scaled(&ctx->grad4[i2 * 4u], acc.gd, g3);
            v4_add_scaled(&ctx->grad4[i1 * 4u], acc.vu, 1.0f);
            v4_add_scaled(&ctx->grad4[i2 * 4u], acc.vw, 1.0f);
            v4_add_scaled(&ctx->grad4[i0 * 4u], acc.vu, -1.0f);
            v4_add_scaled(&ctx->grad4[i0 * 4u], acc.vw, -1.0f);
            tri_area_grad(ctx, f, acc.af, ctx->grad4);
        }
    }
    if (use_bvh && eval_grad && ctx->st.bvh_nodes > 0u) {
        float mg3 = -1.0f / 3.0f;
        for (uint32_t pos = 0; pos < nf; pos++) {
            float ga = ctx->s_ga[pos];
            float gx = ctx->s_gcx[pos], gy = ctx->s_gcy[pos];
            float gz = ctx->s_gcz[pos], gw = ctx->s_gcw[pos];
            if (ga != 0.0f || gx != 0.0f || gy != 0.0f || gz != 0.0f || gw != 0.0f) {
                uint32_t j0 = ctx->s_v0[pos], j1 = ctx->s_v1[pos], j2 = ctx->s_v2[pos];
                ctx->grad4[j0 * 4u + 0u] += gx * mg3; ctx->grad4[j0 * 4u + 1u] += gy * mg3;
                ctx->grad4[j0 * 4u + 2u] += gz * mg3; ctx->grad4[j0 * 4u + 3u] += gw * mg3;
                ctx->grad4[j1 * 4u + 0u] += gx * mg3; ctx->grad4[j1 * 4u + 1u] += gy * mg3;
                ctx->grad4[j1 * 4u + 2u] += gz * mg3; ctx->grad4[j1 * 4u + 3u] += gw * mg3;
                ctx->grad4[j2 * 4u + 0u] += gx * mg3; ctx->grad4[j2 * 4u + 1u] += gy * mg3;
                ctx->grad4[j2 * 4u + 2u] += gz * mg3; ctx->grad4[j2 * 4u + 3u] += gw * mg3;
                if (ga != 0.0f) tri_area_grad(ctx, ctx->order[pos], ga, ctx->grad4);
            }
        }
        bvh_push_down_grad(ctx);
    }
    if (bvh_ovf)
        klein_ctx_log_emit(ctx, KLOG_WARN, (float)total, ctx->st.e_will, ctx->st.e_gauss,
                           ctx->st.e_mink, ctx->st.gnorm, 0.0f, 0.0f, 0.0f);
    if (min_sep_out)
        *min_sep_out = (min_r2 < 1e29f) ? sqrtf(min_r2) : 0.0f;
    return (float)total;
}

KEXPORT float klein_ctx_eval_tpe(KleinCtx *ctx, int use_bvh, float *min_sep_out)
{
    return eval_tpe_internal(ctx, use_bvh, min_sep_out, 1);
}

static float eval_willmore_internal(KleinCtx *ctx, int eval_grad)
{
    uint32_t i, f, nv = ctx->st.n_v, nf = ctx->st.n_f;
    double ew = 0.0;
    memset(ctx->work4, 0, sizeof(float) * nv * 4u);
    memset(ctx->mass, 0, sizeof(float) * nv);

    for (f = 0; f < nf; f++) {
        uint32_t idx[3];
        idx[0] = ctx->tri[f * 3u + 0u];
        idx[1] = ctx->tri[f * 3u + 1u];
        idx[2] = ctx->tri[f * 3u + 2u];
        float a = ctx->ta[f];
        if (a <= 1e-12f) continue;
        float a3 = a * (1.0f / 3.0f);
        ctx->mass[idx[0]] += a3;
        ctx->mass[idx[1]] += a3;
        ctx->mass[idx[2]] += a3;
        float inv4a = 1.0f / (4.0f * a);
        for (uint32_t k = 0; k < 3u; k++) {
            uint32_t u = idx[k], v = idx[(k + 1u) % 3u], opp = idx[(k + 2u) % 3u];
            _Alignas(16) float e1[4], e2[4], diff[4];
            v4_sub(e1, &ctx->pos4[u * 4u], &ctx->pos4[opp * 4u]);
            v4_sub(e2, &ctx->pos4[v * 4u], &ctx->pos4[opp * 4u]);
            float w = v4_dot(e1, e2) * inv4a;
            v4_sub(diff, &ctx->pos4[u * 4u], &ctx->pos4[v * 4u]);
            v4_add_scaled(&ctx->work4[u * 4u], diff, w);
            v4_add_scaled(&ctx->work4[v * 4u], diff, -w);
        }
    }

    for (i = 0; i < nv; i++) {
        if (ctx->is_bnd[i] || ctx->mass[i] <= 1e-12f) {
            memset(&ctx->mean4[i * 4u], 0, sizeof(float) * 4u);
            ctx->bar_m[i] = 0.0f;
            continue;
        }
        float invm = 1.0f / ctx->mass[i];
        const float *li = &ctx->work4[i * 4u];
        float *hi = &ctx->mean4[i * 4u];
        v4_scale(hi, li, invm);
        float h2 = v4_dot(hi, hi);
        ew += 0.5 * (double)v4_dot(li, hi);
        ctx->bar_m[i] = -0.5f * h2;
    }

    if (!eval_grad)
        return (float)ew;

    float beta = ctx->st.willmore_beta;
    for (f = 0; f < nf; f++) {
        uint32_t idx[3];
        idx[0] = ctx->tri[f * 3u + 0u];
        idx[1] = ctx->tri[f * 3u + 1u];
        idx[2] = ctx->tri[f * 3u + 2u];
        float a = ctx->ta[f];
        if (a <= 1e-12f) continue;
        float inv4a = 1.0f / (4.0f * a);
        float bar_a = (ctx->bar_m[idx[0]] + ctx->bar_m[idx[1]] + ctx->bar_m[idx[2]]) * (1.0f / 3.0f);
        for (uint32_t k = 0; k < 3u; k++) {
            uint32_t u = idx[k], v = idx[(k + 1u) % 3u], opp = idx[(k + 2u) % 3u];
            _Alignas(16) float e1[4], e2[4], diff[4], dbar[4];
            v4_sub(e1, &ctx->pos4[u * 4u], &ctx->pos4[opp * 4u]);
            v4_sub(e2, &ctx->pos4[v * 4u], &ctx->pos4[opp * 4u]);
            v4_sub(diff, &ctx->pos4[u * 4u], &ctx->pos4[v * 4u]);
            v4_sub(dbar, &ctx->mean4[u * 4u], &ctx->mean4[v * 4u]);
            float w = v4_dot(e1, e2) * inv4a;
            float bw = v4_dot(dbar, diff);
            v4_add_scaled(&ctx->grad4[u * 4u], dbar, beta * w);
            v4_add_scaled(&ctx->grad4[v * 4u], dbar, -beta * w);
            float c = beta * bw * inv4a;
            v4_add_scaled(&ctx->grad4[u * 4u], e2, c);
            v4_add_scaled(&ctx->grad4[opp * 4u], e2, -c);
            v4_add_scaled(&ctx->grad4[v * 4u], e1, c);
            v4_add_scaled(&ctx->grad4[opp * 4u], e1, -c);
            bar_a -= bw * (w / a);
        }
        tri_area_grad(ctx, f, beta * bar_a, ctx->grad4);
    }
    return (float)ew;
}

KEXPORT float klein_ctx_eval_willmore(KleinCtx *ctx)
{
    return eval_willmore_internal(ctx, 1);
}

static float eval_area_internal(KleinCtx *ctx, int eval_grad)
{
    if (ctx->st.area_w <= 0.0f || ctx->st.target_area <= 1e-12f)
        return 0.0f;
    float ratio = ctx->st.total_area / ctx->st.target_area - 1.0f;
    float e = ctx->st.area_w * ratio * ratio;
    if (eval_grad) {
        float coeff = 2.0f * ctx->st.area_w * ratio / ctx->st.target_area;
        for (uint32_t f = 0; f < ctx->st.n_f; f++)
            tri_area_grad(ctx, f, coeff, ctx->grad4);
    }
    return e;
}

KEXPORT float klein_ctx_eval_area_penalty(KleinCtx *ctx)
{
    return eval_area_internal(ctx, 1);
}

static inline float gauss_pair_accum(KleinCtx *ctx, uint32_t f, uint32_t t, float inv_eps2, float scale, int eval_grad)
{
    float as = ctx->ta[f], at = ctx->ta[t];
    if (as <= 1e-12f || at <= 1e-12f) return 0.0f;
    _Alignas(16) float d[4];
    v4_sub(d, &ctx->tc[f * 4u], &ctx->tc[t * 4u]);
    float r2 = v4_dot(d, d);
    float arg = r2 * inv_eps2;
    if (arg > 16.0f) return 0.0f;
    float g = expf(-arg) * inv_eps2;
    float contrib = scale * as * at * g;
    if (!eval_grad)
        return contrib;
    float gd_s = -2.0f * contrib * inv_eps2 * (1.0f / 3.0f);
    uint32_t i0 = ctx->tri[f * 3u + 0u], i1 = ctx->tri[f * 3u + 1u], i2 = ctx->tri[f * 3u + 2u];
    uint32_t j0 = ctx->tri[t * 3u + 0u], j1 = ctx->tri[t * 3u + 1u], j2 = ctx->tri[t * 3u + 2u];
    v4_add_scaled(&ctx->grad4[i0 * 4u], d, gd_s);
    v4_add_scaled(&ctx->grad4[i1 * 4u], d, gd_s);
    v4_add_scaled(&ctx->grad4[i2 * 4u], d, gd_s);
    v4_add_scaled(&ctx->grad4[j0 * 4u], d, -gd_s);
    v4_add_scaled(&ctx->grad4[j1 * 4u], d, -gd_s);
    v4_add_scaled(&ctx->grad4[j2 * 4u], d, -gd_s);
    tri_area_grad(ctx, f, scale * at * g, ctx->grad4);
    tri_area_grad(ctx, t, scale * as * g, ctx->grad4);
    return contrib;
}

static inline float pt_aabb_dist2(const float *p, const BvhNode *nd)
{
    float d2 = 0.0f;
    for (uint32_t k = 0; k < 4u; k++) {
        float v = p[k];
        if (v < nd->bmin[k]) { float q = nd->bmin[k] - v; d2 += q * q; }
        else if (v > nd->bmax[k]) { float q = v - nd->bmax[k]; d2 += q * q; }
    }
    return d2;
}

static float eval_gaussian_internal(KleinCtx *ctx, int use_bvh, int eval_grad)
{
    uint32_t f, nf = ctx->st.n_f;
    float eps = ctx->st.gauss_eps;
    if (eps < 1e-4f) eps = 1e-4f;
    float inv_eps2 = 1.0f / (eps * eps);
    float cut2 = 16.0f * eps * eps;
    float total = 0.0f;
    uint32_t stack[256u];
    int bvh_ovf = 0;

    for (f = 0; f < nf; f++) {
        if (!use_bvh || ctx->st.bvh_nodes == 0u) {
            for (uint32_t t = f + 1u; t < nf; t++) {
                if (tris_share_vertex(ctx, f, t)) continue;
                total += gauss_pair_accum(ctx, f, t, inv_eps2, ctx->st.gauss_w, eval_grad);
            }
        } else {
            uint32_t sp = 0u;
            const float *xs = &ctx->tc[f * 4u];
            stack[sp++] = 0u;
            while (sp > 0u) {
                const BvhNode *nd = &ctx->bvh[stack[--sp]];
                if (pt_aabb_dist2(xs, nd) > cut2) continue;
                if (nd->left == 0xffffffffu) {
                    for (uint32_t k = 0; k < nd->count; k++) {
                        uint32_t t = ctx->order[nd->first + k];
                        if (t <= f || tris_share_vertex(ctx, f, t)) continue;
                        total += gauss_pair_accum(ctx, f, t, inv_eps2, ctx->st.gauss_w, eval_grad);
                    }
                } else if (sp + 2u <= 256u) {
                    stack[sp++] = nd->left;
                    stack[sp++] = nd->right;
                } else {
                    bvh_ovf = 1;
                }
            }
        }
    }
    if (bvh_ovf)
        klein_ctx_log_emit(ctx, KLOG_WARN, ctx->st.e_tpe, ctx->st.e_will, total,
                           ctx->st.e_mink, ctx->st.gnorm, 0.0f, 0.0f, ctx->st.min_sep);
    return total;
}

KEXPORT float klein_ctx_eval_gaussian(KleinCtx *ctx, int use_bvh)
{
    return eval_gaussian_internal(ctx, use_bvh, 1);
}

static inline void v3_cross(float *o, const float *a, const float *b)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static inline float v3_dot(const float *a, const float *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

typedef struct {
    float    d;
    float    u[3];
    float    v_len;
    int      axis_type;
    int      ei;
    int      ej;
    int      sign_pos;
    int      ka_cnt;
    int      kb_cnt;
    int      ka[3];
    int      kb[3];
} SatBest;

static inline int sat_test_axis(const float *axis, int axis_type, int ei, int ej,
                                const float *pa[3], const float *pb[3], SatBest *best, int *coplanar)
{
    float l2 = v3_dot(axis, axis);
    if (l2 < 1e-14f) return 1;
    float len = sqrtf(l2);
    float inv = 1.0f / len;
    float ux = axis[0] * inv, uy = axis[1] * inv, uz = axis[2] * inv;
    float da[3], db[3];
    float amin = 1e30f, amax = -1e30f;
    float bmin = 1e30f, bmax = -1e30f;
    for (int k = 0; k < 3; k++) {
        da[k] = pa[k][0] * ux + pa[k][1] * uy + pa[k][2] * uz;
        db[k] = pb[k][0] * ux + pb[k][1] * uy + pb[k][2] * uz;
        if (da[k] < amin) amin = da[k];
        if (da[k] > amax) amax = da[k];
        if (db[k] < bmin) bmin = db[k];
        if (db[k] > bmax) bmax = db[k];
    }
    float lo = amin - bmax;
    float hi = amax - bmin;
    if (lo > 1e-7f || hi < -1e-7f) return 0;
    if (fabsf(lo) <= 1e-7f && fabsf(hi) <= 1e-7f) {
        if (coplanar && axis_type <= 1) *coplanar = 1;
        return 1;
    }
    float d_pos = -lo;
    float d_neg = hi;
    if (d_pos < best->d) {
        best->d = d_pos;
        best->u[0] = ux; best->u[1] = uy; best->u[2] = uz;
        best->v_len = len;
        best->axis_type = axis_type;
        best->ei = ei; best->ej = ej;
        best->sign_pos = 1;
        best->ka_cnt = 0; best->kb_cnt = 0;
        for (int k = 0; k < 3; k++) {
            if (da[k] <= amin + 1e-5f) best->ka[best->ka_cnt++] = k;
            if (db[k] >= bmax - 1e-5f) best->kb[best->kb_cnt++] = k;
        }
    }
    if (d_neg < best->d) {
        best->d = d_neg;
        best->u[0] = -ux; best->u[1] = -uy; best->u[2] = -uz;
        best->v_len = len;
        best->axis_type = axis_type;
        best->ei = ei; best->ej = ej;
        best->sign_pos = -1;
        best->ka_cnt = 0; best->kb_cnt = 0;
        for (int k = 0; k < 3; k++) {
            if (da[k] >= amax - 1e-5f) best->ka[best->ka_cnt++] = k;
            if (db[k] <= bmin + 1e-5f) best->kb[best->kb_cnt++] = k;
        }
    }
    return 1;
}

static inline void add_edge_grad(KleinCtx *ctx, uint32_t f, int ei, const float *gv)
{
    uint32_t i0 = ctx->tri[f * 3u + (uint32_t)ei];
    uint32_t i1 = ctx->tri[f * 3u + (uint32_t)((ei + 1) % 3)];
    ctx->grad4[i1 * 4u + 0u] += gv[0];
    ctx->grad4[i1 * 4u + 1u] += gv[1];
    ctx->grad4[i1 * 4u + 2u] += gv[2];
    ctx->grad4[i0 * 4u + 0u] -= gv[0];
    ctx->grad4[i0 * 4u + 1u] -= gv[1];
    ctx->grad4[i0 * 4u + 2u] -= gv[2];
}

static float minkowski_tri_pair(KleinCtx *ctx, uint32_t f0, uint32_t f1, int apply_grad)
{
    const float *pa[3], *pb[3];
    float ea[3][3], eb[3][3], na[3], nb[3], ax[3];
    SatBest best;
    int coplanar = 0, i, j;
    best.d = 1e30f;
    best.u[0] = best.u[1] = best.u[2] = 0.0f;
    best.v_len = 1.0f;
    best.axis_type = -1;
    best.ei = best.ej = 0;
    best.sign_pos = 1;
    best.ka_cnt = best.kb_cnt = 0;

    for (i = 0; i < 3; i++) {
        pa[i] = &ctx->pos4[ctx->tri[f0 * 3u + (uint32_t)i] * 4u];
        pb[i] = &ctx->pos4[ctx->tri[f1 * 3u + (uint32_t)i] * 4u];
    }
    for (i = 0; i < 3; i++) {
        int jn = (i + 1) % 3;
        for (int k = 0; k < 3; k++) {
            ea[i][k] = pa[jn][k] - pa[i][k];
            eb[i][k] = pb[jn][k] - pb[i][k];
        }
    }
    v3_cross(na, ea[0], ea[1]);
    v3_cross(nb, eb[0], eb[1]);
    if (!sat_test_axis(na, 0, 0, 1, pa, pb, &best, &coplanar)) return 0.0f;
    if (!sat_test_axis(nb, 1, 0, 1, pa, pb, &best, &coplanar)) return 0.0f;
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            v3_cross(ax, ea[i], eb[j]);
            if (!sat_test_axis(ax, 2, i, j, pa, pb, &best, NULL)) return 0.0f;
        }
    }
    if (coplanar) {
        for (i = 0; i < 3; i++) {
            v3_cross(ax, na, ea[i]);
            if (!sat_test_axis(ax, 3, i, 0, pa, pb, &best, NULL)) return 0.0f;
            v3_cross(ax, nb, eb[i]);
            if (!sat_test_axis(ax, 4, i, 0, pa, pb, &best, NULL)) return 0.0f;
        }
    }
    if (best.d >= 1e29f || best.d <= 1e-8f) return 0.0f;

    ctx->st.isect_cnt++;
    ctx->tflags[f0] |= 1u;
    ctx->tflags[f1] |= 1u;

    float w = ctx->st.mink_w;
    float e = w * best.d * best.d;
    if (apply_grad && best.ka_cnt > 0 && best.kb_cnt > 0) {
        float c2wd = 2.0f * w * best.d;
        float ca = -c2wd / (float)best.ka_cnt;
        float cb =  c2wd / (float)best.kb_cnt;
        float mean_a[3] = { 0.0f, 0.0f, 0.0f };
        float mean_b[3] = { 0.0f, 0.0f, 0.0f };
        for (i = 0; i < best.ka_cnt; i++) {
            int k = best.ka[i];
            uint32_t vi = ctx->tri[f0 * 3u + (uint32_t)k];
            ctx->grad4[vi * 4u + 0u] += ca * best.u[0];
            ctx->grad4[vi * 4u + 1u] += ca * best.u[1];
            ctx->grad4[vi * 4u + 2u] += ca * best.u[2];
            mean_a[0] += pa[k][0]; mean_a[1] += pa[k][1]; mean_a[2] += pa[k][2];
        }
        for (i = 0; i < best.kb_cnt; i++) {
            int k = best.kb[i];
            uint32_t vi = ctx->tri[f1 * 3u + (uint32_t)k];
            ctx->grad4[vi * 4u + 0u] += cb * best.u[0];
            ctx->grad4[vi * 4u + 1u] += cb * best.u[1];
            ctx->grad4[vi * 4u + 2u] += cb * best.u[2];
            mean_b[0] += pb[k][0]; mean_b[1] += pb[k][1]; mean_b[2] += pb[k][2];
        }
        for (int c = 0; c < 3; c++) {
            mean_a[c] /= (float)best.ka_cnt;
            mean_b[c] /= (float)best.kb_cnt;
        }
        float diff[3] = { mean_b[0] - mean_a[0], mean_b[1] - mean_a[1], mean_b[2] - mean_a[2] };
        float bu[3] = { c2wd * diff[0], c2wd * diff[1], c2wd * diff[2] };
        float udot = v3_dot(bu, best.u);
        float sgn = (float)best.sign_pos;
        float invl = sgn / best.v_len;
        float bv[3] = {
            (bu[0] - udot * best.u[0]) * invl,
            (bu[1] - udot * best.u[1]) * invl,
            (bu[2] - udot * best.u[2]) * invl
        };
        float g1[3], g2[3];
        if (best.axis_type == 0) {
            v3_cross(g1, ea[1], bv);
            v3_cross(g2, bv, ea[0]);
            add_edge_grad(ctx, f0, 0, g1);
            add_edge_grad(ctx, f0, 1, g2);
        } else if (best.axis_type == 1) {
            v3_cross(g1, eb[1], bv);
            v3_cross(g2, bv, eb[0]);
            add_edge_grad(ctx, f1, 0, g1);
            add_edge_grad(ctx, f1, 1, g2);
        } else if (best.axis_type == 2) {
            v3_cross(g1, eb[best.ej], bv);
            v3_cross(g2, bv, ea[best.ei]);
            add_edge_grad(ctx, f0, best.ei, g1);
            add_edge_grad(ctx, f1, best.ej, g2);
        } else if (best.axis_type == 3) {
            float g_n[3], g_e[3];
            v3_cross(g_n, ea[best.ei], bv);
            v3_cross(g_e, bv, na);
            add_edge_grad(ctx, f0, best.ei, g_e);
            v3_cross(g1, ea[1], g_n);
            v3_cross(g2, g_n, ea[0]);
            add_edge_grad(ctx, f0, 0, g1);
            add_edge_grad(ctx, f0, 1, g2);
        } else if (best.axis_type == 4) {
            float g_n[3], g_e[3];
            v3_cross(g_n, eb[best.ei], bv);
            v3_cross(g_e, bv, nb);
            add_edge_grad(ctx, f1, best.ei, g_e);
            v3_cross(g1, eb[1], g_n);
            v3_cross(g2, g_n, eb[0]);
            add_edge_grad(ctx, f1, 0, g1);
            add_edge_grad(ctx, f1, 1, g2);
        }
    }
    return e;
}

static inline int aabb3_overlap(const BvhNode *a, const BvhNode *b)
{
    return (a->bmin[0] <= b->bmax[0] && a->bmax[0] >= b->bmin[0] &&
            a->bmin[1] <= b->bmax[1] && a->bmax[1] >= b->bmin[1] &&
            a->bmin[2] <= b->bmax[2] && a->bmax[2] >= b->bmin[2]);
}

KEXPORT float klein_ctx_eval_minkowski_ex(KleinCtx *ctx, int apply_grad)
{
    uint32_t nf = ctx->st.n_f;
    float total = 0.0f;
    ctx->st.isect_cnt = 0u;
    memset(ctx->tflags, 0, sizeof(uint32_t) * nf);
    if (ctx->st.is_4d || ctx->st.bvh_nodes == 0u) return 0.0f;

    uint32_t st_a[1024u], st_b[1024u];
    uint32_t sp = 0u;
    int bvh_ovf = 0;
    st_a[sp] = 0u; st_b[sp] = 0u; sp++;
    while (sp > 0u) {
        sp--;
        uint32_t ia = st_a[sp], ib = st_b[sp];
        const BvhNode *na = &ctx->bvh[ia];
        const BvhNode *nb = &ctx->bvh[ib];
        if (!aabb3_overlap(na, nb)) continue;
        if (na->left == 0xffffffffu && nb->left == 0xffffffffu) {
            for (uint32_t i = 0; i < na->count; i++) {
                uint32_t f0 = ctx->order[na->first + i];
                uint32_t j0 = (ia == ib) ? (i + 1u) : 0u;
                for (uint32_t j = j0; j < nb->count; j++) {
                    uint32_t f1 = ctx->order[nb->first + j];
                    if (tris_share_vertex(ctx, f0, f1)) continue;
                    total += minkowski_tri_pair(ctx, f0, f1, apply_grad);
                }
            }
        } else if (ia == ib) {
            if (sp + 3u <= 1024u) {
                st_a[sp] = na->left;  st_b[sp] = na->left;  sp++;
                st_a[sp] = na->right; st_b[sp] = na->right; sp++;
                st_a[sp] = na->left;  st_b[sp] = na->right; sp++;
            } else {
                bvh_ovf = 1;
            }
        } else if (na->left == 0xffffffffu || (nb->left != 0xffffffffu && nb->count > na->count)) {
            if (sp + 2u <= 1024u) {
                st_a[sp] = ia; st_b[sp] = nb->left;  sp++;
                st_a[sp] = ia; st_b[sp] = nb->right; sp++;
            } else {
                bvh_ovf = 1;
            }
        } else {
            if (sp + 2u <= 1024u) {
                st_a[sp] = na->left;  st_b[sp] = ib; sp++;
                st_a[sp] = na->right; st_b[sp] = ib; sp++;
            } else {
                bvh_ovf = 1;
            }
        }
    }
    if (bvh_ovf)
        klein_ctx_log_emit(ctx, KLOG_WARN, ctx->st.e_tpe, ctx->st.e_will, ctx->st.e_gauss,
                           total, ctx->st.gnorm, 0.0f, 0.0f, ctx->st.min_sep);
    return total;
}

static void recenter_barycenter(KleinCtx *ctx)
{
    uint32_t i, f, nv = ctx->st.n_v, nf = ctx->st.n_f, bn = ctx->st.bvh_nodes;
    _Alignas(16) float mean[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float inv = 1.0f / (float)nv;
    for (i = 0; i < nv; i++)
        v4_add_scaled(mean, &ctx->pos4[i * 4u], inv);
    for (i = 0; i < nv; i++)
        v4_add_scaled(&ctx->pos4[i * 4u], mean, -1.0f);
    for (f = 0; f < nf; f++) {
        v4_add_scaled(&ctx->tc[f * 4u], mean, -1.0f);
        ctx->s_tcx[f] -= mean[0];
        ctx->s_tcy[f] -= mean[1];
        ctx->s_tcz[f] -= mean[2];
        ctx->s_tcw[f] -= mean[3];
    }
    for (i = 0; i < bn; i++) {
        BvhNode *nd = &ctx->bvh[i];
        for (uint32_t k = 0; k < 4u; k++) {
            nd->bmin[k] -= mean[k];
            nd->bmax[k] -= mean[k];
            nd->center[k] -= mean[k];
        }
    }
}

static float eval_objective(KleinCtx *ctx, int eval_grad, float *o_tpe, float *o_will,
                            float *o_gauss, float *o_mink, float *o_min_sep)
{
    float e_tpe = 0.0f, e_will = 0.0f, e_gauss = 0.0f, e_mink = 0.0f, e_area = 0.0f;
    float min_sep = 0.0f;
    if (eval_grad)
        memset(ctx->grad4, 0, sizeof(float) * ctx->st.n_v * 4u);
    if (ctx->st.mode == KMODE_TPE_4D) {
        e_tpe = eval_tpe_internal(ctx, 1, &min_sep, eval_grad);
        if (ctx->st.willmore_beta > 0.0f)
            e_will = eval_willmore_internal(ctx, eval_grad);
        e_area = eval_area_internal(ctx, eval_grad);
        if (eval_grad) {
            ctx->st.isect_cnt = 0u;
            memset(ctx->tflags, 0, sizeof(uint32_t) * ctx->st.n_f);
        }
    } else if (ctx->st.mode == KMODE_SANDBOX_3D) {
        e_tpe = eval_tpe_internal(ctx, 1, &min_sep, eval_grad);
        if (ctx->st.willmore_beta > 0.0f)
            e_will = eval_willmore_internal(ctx, eval_grad);
        e_area = eval_area_internal(ctx, eval_grad);
    } else {
        e_gauss = eval_gaussian_internal(ctx, 1, eval_grad);
        e_mink = klein_ctx_eval_minkowski_ex(ctx, eval_grad);
        if (ctx->st.willmore_beta > 0.0f)
            e_will = eval_willmore_internal(ctx, eval_grad);
        e_area = eval_area_internal(ctx, eval_grad);
    }
    if (o_tpe) *o_tpe = e_tpe;
    if (o_will) *o_will = e_will;
    if (o_gauss) *o_gauss = e_gauss;
    if (o_mink) *o_mink = e_mink;
    if (o_min_sep) *o_min_sep = min_sep;
    return e_tpe + e_gauss + e_mink + ctx->st.willmore_beta * e_will + e_area;
}

KEXPORT void klein_ctx_step(KleinCtx *ctx, float ms_hint)
{
    uint32_t i, nv = ctx->st.n_v;
    uint32_t prev_isect = ctx->st.isect_cnt;
    float e_tpe = 0.0f, e_will = 0.0f, e_gauss = 0.0f, e_mink = 0.0f;
    float min_sep = 0.0f, dmax = 0.0f, gsum2 = 0.0f, gdotd = 0.0f, dt;
    float e0, e_trial;
    uint16_t log_tag = KLOG_STEP;

    e0 = eval_objective(ctx, 1, &e_tpe, &e_will, &e_gauss, &e_mink, &min_sep);

    for (i = 0; i < nv; i++) {
        float *g = &ctx->grad4[i * 4u];
        if (!ctx->st.is_4d) g[3] = 0.0f;
        gsum2 += v4_dot(g, g);
    }
    ctx->st.gnorm = sqrtf(gsum2);

    if (ctx->st.gnorm < 1e-5f) {
        ctx->st.step++;
        klein_ctx_log_emit(ctx, KLOG_CONV, e_tpe, e_will, e_gauss, e_mink, ctx->st.gnorm, 0.0f, ms_hint, min_sep);
        return;
    }

    {
        float lam = (ctx->st.mode == KMODE_UNTANGLE_2026) ? 1.5f : 0.8f;
        klein_ctx_sobolev_smooth(ctx, ctx->grad4, ctx->dir4, lam, 12u);
    }
    for (i = 0; i < nv; i++) {
        float *d = &ctx->dir4[i * 4u];
        if (!ctx->st.is_4d) d[3] = 0.0f;
        gdotd += v4_dot(&ctx->grad4[i * 4u], d);
        float d2 = v4_dot(d, d);
        if (d2 > dmax) dmax = d2;
    }
    if (gdotd <= 0.0f) {
        memcpy(ctx->dir4, ctx->grad4, sizeof(float) * nv * 4u);
        gdotd = gsum2;
        dmax = 0.0f;
        for (i = 0; i < nv; i++) {
            float d2 = v4_dot(&ctx->dir4[i * 4u], &ctx->dir4[i * 4u]);
            if (d2 > dmax) dmax = d2;
        }
    }
    dmax = sqrtf(dmax);

    dt = ctx->st.dt_max;
    if (dmax > 1e-12f && dt * dmax > 0.03f)
        dt = 0.03f / dmax;

    memcpy(ctx->pos_bak, ctx->pos4, sizeof(float) * nv * 4u);
    int accepted = 0;
    float tr_tpe = e_tpe, tr_will = e_will, tr_gauss = e_gauss, tr_mink = e_mink, tr_sep = min_sep;
    for (uint32_t ls = 0; ls < 10u; ls++) {
        for (i = 0; i < nv; i++)
            v4_axpy(&ctx->pos4[i * 4u], &ctx->pos_bak[i * 4u], -dt, &ctx->dir4[i * 4u]);
        klein_ctx_update_geom(ctx);
        klein_ctx_bvh_refit(ctx);
        e_trial = eval_objective(ctx, 0, &tr_tpe, &tr_will, &tr_gauss, &tr_mink, &tr_sep);
        if (isfinite(e_trial) && e_trial <= e0 - 1e-4f * dt * gdotd) {
            accepted = 1;
            break;
        }
        dt *= 0.5f;
    }

    if (!accepted) {
        memcpy(ctx->pos4, ctx->pos_bak, sizeof(float) * nv * 4u);
        klein_ctx_update_geom(ctx);
        klein_ctx_bvh_refit(ctx);
        dt = 0.0f;
        log_tag = KLOG_WARN;
    } else {
        e_tpe = tr_tpe;
        e_will = tr_will;
        e_gauss = tr_gauss;
        e_mink = tr_mink;
        min_sep = tr_sep;
        recenter_barycenter(ctx);
        if ((ctx->st.step & 7u) == 7u)
            klein_ctx_bvh_build(ctx);
    }

    if (ctx->st.mode == KMODE_SANDBOX_3D)
        klein_ctx_eval_minkowski_ex(ctx, 0);

    if (accepted && ctx->st.isect_cnt != prev_isect)
        log_tag = KLOG_ISCT;

    ctx->st.step++;
    ctx->st.e_tpe = e_tpe;
    ctx->st.e_will = e_will;
    ctx->st.e_gauss = e_gauss;
    ctx->st.e_mink = e_mink;
    ctx->st.min_sep = min_sep;

    klein_ctx_log_emit(ctx, log_tag, e_tpe, e_will, e_gauss, e_mink, ctx->st.gnorm, dt, ms_hint, min_sep);
}

KEXPORT void klein_ctx_project_4d(KleinCtx *ctx, float axw, float ayw, float azw, float stereo_w)
{
    uint32_t i, f, nv = ctx->st.n_v, nf = ctx->st.n_f;
    float cxw = cosf(axw), sxw = sinf(axw);
    float cyw = cosf(ayw), syw = sinf(ayw);
    float czw = cosf(azw), szw = sinf(azw);
    for (i = 0; i < nv; i++) {
        float x = ctx->pos4[i * 4u + 0u];
        float y = ctx->pos4[i * 4u + 1u];
        float z = ctx->pos4[i * 4u + 2u];
        float w = ctx->pos4[i * 4u + 3u];
        if (ctx->st.is_4d) {
            float nx = x * cxw - w * sxw;
            float nw = x * sxw + w * cxw;
            x = nx; w = nw;
            float ny = y * cyw - w * syw;
            nw = y * syw + w * cyw;
            y = ny; w = nw;
            float nz = z * czw - w * szw;
            nw = z * szw + w * czw;
            z = nz; w = nw;
            if (stereo_w > 0.01f) {
                float denom = stereo_w - w;
                float dmin = 0.45f * stereo_w;
                if (denom < dmin) denom = dmin;
                float s = stereo_w / denom;
                x *= s; y *= s; z *= s;
            }
        }
        ctx->pos3[i * 3u + 0u] = x;
        ctx->pos3[i * 3u + 1u] = y;
        ctx->pos3[i * 3u + 2u] = z;
    }
    memset(ctx->norm3, 0, sizeof(float) * nv * 3u);
    for (f = 0; f < nf; f++) {
        uint32_t idx[3];
        idx[0] = ctx->tri[f * 3u + 0u];
        idx[1] = ctx->tri[f * 3u + 1u];
        idx[2] = ctx->tri[f * 3u + 2u];
        const float *a = &ctx->pos3[idx[0] * 3u];
        const float *b = &ctx->pos3[idx[1] * 3u];
        const float *c = &ctx->pos3[idx[2] * 3u];
        float ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
        float vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;
        for (uint32_t k = 0; k < 3u; k++) {
            float *dst = &ctx->norm3[idx[k] * 3u];
            float dot = dst[0] * nx + dst[1] * ny + dst[2] * nz;
            float sgn = (dot < 0.0f) ? -1.0f : 1.0f;
            dst[0] += sgn * nx;
            dst[1] += sgn * ny;
            dst[2] += sgn * nz;
        }
    }
    for (i = 0; i < nv; i++) {
        float *n = &ctx->norm3[i * 3u];
        float l2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if (l2 > 1e-20f) {
            float inv = 1.0f / sqrtf(l2);
            n[0] *= inv; n[1] *= inv; n[2] *= inv;
        }
    }
}

KEXPORT void klein_ctx_set_mode(KleinCtx *ctx, uint32_t mode)
{
    if (mode > KMODE_UNTANGLE_2026)
        mode = KMODE_TPE_4D;
    ctx->st.mode = mode;
    klein_ctx_log_emit(ctx, KLOG_MODE, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
}

KEXPORT void klein_ctx_set_params(KleinCtx *ctx, float tpe_p, float willmore_beta, float gauss_eps,
                                  float area_w, float dt_max)
{
    if (tpe_p >= 1.5f && tpe_p <= 8.0f) ctx->st.tpe_p = tpe_p;
    if (willmore_beta >= 0.0f) ctx->st.willmore_beta = willmore_beta;
    if (gauss_eps >= 0.01f) ctx->st.gauss_eps = gauss_eps;
    if (area_w >= 0.0f) ctx->st.area_w = area_w;
    if (dt_max > 0.0f) ctx->st.dt_max = dt_max;
}

KEXPORT int32_t klein_ctx_load_mesh(KleinCtx *ctx, uint32_t n_v, uint32_t n_f, uint32_t is_4d)
{
    uint32_t f;
    if (n_v == 0u || n_v > KMAX_V || n_f == 0u || n_f > KMAX_F)
        return -1;
    for (f = 0; f < n_f * 3u; f++) {
        if (ctx->tri[f] >= n_v)
            return -2;
    }
    ctx->st.n_v = n_v;
    ctx->st.n_f = n_f;
    ctx->st.is_4d = is_4d ? 1u : 0u;
    ctx->st.step = 0u;
    ctx->st.isect_cnt = 0u;
    if (ctx->st.tpe_p <= 0.0f || ctx->st.dt_max <= 0.0f) {
        ctx->st.mode = ctx->st.is_4d ? KMODE_TPE_4D : KMODE_UNTANGLE_2026;
        ctx->st.tpe_p = ctx->st.is_4d ? 6.0f : 3.5f;
        ctx->st.tpe_theta = 0.7f;
        ctx->st.willmore_beta = ctx->st.is_4d ? 0.01f : 0.005f;
        ctx->st.gauss_eps = 0.24f;
        ctx->st.gauss_w = ctx->st.is_4d ? 1.0f : 4.0f;
        ctx->st.mink_w = 80.0f;
        ctx->st.area_w = ctx->st.is_4d ? 10.0f : 2.0f;
        ctx->st.dt_max = ctx->st.is_4d ? 0.01f : 0.02f;
#ifdef __wasm_simd128__
        ctx->st.has_simd128 = 1u;
#else
        ctx->st.has_simd128 = 0u;
#endif
    }
    memset(ctx->tflags, 0, sizeof(uint32_t) * n_f);
    klein_ctx_update_geom(ctx);
    ctx->st.target_area = ctx->st.total_area;
    klein_ctx_bvh_build(ctx);
    klein_ctx_csr_build(ctx);
    klein_ctx_project_4d(ctx, 0.0f, 0.0f, 0.0f, 2.4f);
    klein_ctx_log_emit(ctx, KLOG_LOAD, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    return 0;
}

KEXPORT void klein_ctx_init(KleinCtx *ctx, uint32_t preset, uint32_t nu, uint32_t nv, float noise)
{
    if (preset >= KPRESET_COUNT)
        preset = KPRESET_KLEIN_4D;
    if (nu < 8u) nu = 8u;
    if (nv < 6u) nv = 6u;
    while (nu * nv > KMAX_V || nu * nv * 2u > KMAX_F) {
        if (nu > nv) nu--; else nv--;
    }
    memset(&ctx->st, 0, sizeof(ctx->st));
    ctx->rng = 0x9e3779b9u ^ (preset * 2654435761u);
    ctx->st.preset = preset;
    ctx->st.is_4d = (preset == KPRESET_KLEIN_4D || preset == KPRESET_LAWSON_4D) ? 1u : 0u;
    ctx->st.mode = ctx->st.is_4d ? KMODE_TPE_4D :
                   (preset == KPRESET_MOBIUS_3D ? KMODE_UNTANGLE_2026 : KMODE_SANDBOX_3D);
    ctx->st.tpe_p = ctx->st.is_4d ? 6.0f : 3.5f;
    ctx->st.tpe_theta = 0.7f;
    ctx->st.willmore_beta = (preset == KPRESET_MOBIUS_3D) ? 0.003f : 0.01f;
    ctx->st.gauss_eps = (preset == KPRESET_MOBIUS_3D) ? 0.42f : 0.24f;
    ctx->st.gauss_w = (preset == KPRESET_MOBIUS_3D) ? 4.0f : 1.0f;
    ctx->st.mink_w = 80.0f;
    ctx->st.area_w = (preset == KPRESET_MOBIUS_3D) ? 2.0f : 10.0f;
    ctx->st.dt_max = (preset == KPRESET_MOBIUS_3D) ? 0.020f : 0.01f;
#ifdef __wasm_simd128__
    ctx->st.has_simd128 = 1u;
#else
    ctx->st.has_simd128 = 0u;
#endif
    if (preset == KPRESET_MOBIUS_3D)
        gen_mobius_grid(ctx, nu, nv, noise);
    else
        gen_klein_grid(ctx, nu, nv, preset, noise);
    memset(ctx->tflags, 0, sizeof(uint32_t) * ctx->st.n_f);
    klein_ctx_update_geom(ctx);
    ctx->st.target_area = ctx->st.total_area;
    klein_ctx_bvh_build(ctx);
    klein_ctx_csr_build(ctx);
    klein_ctx_project_4d(ctx, 0.0f, 0.0f, 0.0f, 2.4f);
    klein_ctx_log_emit(ctx, KLOG_INIT, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
}

KEXPORT const KleinState *klein_ctx_state(const KleinCtx *ctx) { return &ctx->st; }
KEXPORT float *klein_ctx_pos4(KleinCtx *ctx) { return ctx->pos4; }
KEXPORT float *klein_ctx_pos3(KleinCtx *ctx) { return ctx->pos3; }
KEXPORT float *klein_ctx_norm3(KleinCtx *ctx) { return ctx->norm3; }
KEXPORT float *klein_ctx_grad4(KleinCtx *ctx) { return ctx->grad4; }
KEXPORT uint32_t *klein_ctx_tri(KleinCtx *ctx) { return ctx->tri; }
KEXPORT uint32_t *klein_ctx_tri_flags(KleinCtx *ctx) { return ctx->tflags; }
KEXPORT const LogEntry *klein_ctx_log(const KleinCtx *ctx) { return ctx->log; }

KEXPORT void klein_init(uint32_t preset, uint32_t nu, uint32_t nv, float noise) { klein_ctx_init(&g_default_ctx, preset, nu, nv, noise); }
KEXPORT void klein_set_mode(uint32_t mode) { klein_ctx_set_mode(&g_default_ctx, mode); }
KEXPORT void klein_set_params(float p, float wb, float ge, float aw, float dm) { klein_ctx_set_params(&g_default_ctx, p, wb, ge, aw, dm); }
KEXPORT int32_t klein_load_mesh(uint32_t nv, uint32_t nf, uint32_t is4d) { return klein_ctx_load_mesh(&g_default_ctx, nv, nf, is4d); }
KEXPORT void klein_update_geom(void) { klein_ctx_update_geom(&g_default_ctx); }
KEXPORT uint32_t klein_bvh_build(void) { return klein_ctx_bvh_build(&g_default_ctx); }
KEXPORT void klein_bvh_refit(void) { klein_ctx_bvh_refit(&g_default_ctx); }
KEXPORT uint32_t klein_csr_build(void) { return klein_ctx_csr_build(&g_default_ctx); }
KEXPORT uint32_t klein_count_boundary(void) { return klein_ctx_count_boundary(&g_default_ctx); }
KEXPORT void klein_h1_matvec(const float *in4, float *out4, float lam) { klein_ctx_h1_matvec(&g_default_ctx, in4, out4, lam); }
KEXPORT void klein_sobolev_smooth(const float *in4, float *out4, float lam, uint32_t it) { klein_ctx_sobolev_smooth(&g_default_ctx, in4, out4, lam, it); }
KEXPORT void klein_project_4d(float axw, float ayw, float azw, float sw) { klein_ctx_project_4d(&g_default_ctx, axw, ayw, azw, sw); }
KEXPORT float klein_eval_tpe(int use_bvh, float *ms) { return klein_ctx_eval_tpe(&g_default_ctx, use_bvh, ms); }
KEXPORT float klein_eval_willmore(void) { return klein_ctx_eval_willmore(&g_default_ctx); }
KEXPORT float klein_eval_gaussian(int use_bvh) { return klein_ctx_eval_gaussian(&g_default_ctx, use_bvh); }
KEXPORT float klein_eval_minkowski(void) { return klein_ctx_eval_minkowski_ex(&g_default_ctx, 1); }
KEXPORT float klein_eval_minkowski_ex(int ag) { return klein_ctx_eval_minkowski_ex(&g_default_ctx, ag); }
KEXPORT float klein_eval_area_penalty(void) { return klein_ctx_eval_area_penalty(&g_default_ctx); }
KEXPORT void klein_step(float ms_hint) { klein_ctx_step(&g_default_ctx, ms_hint); }
KEXPORT void klein_log_emit(uint16_t tag, float et, float ew, float eg, float em, float gn, float dt, float ms, float sep) { klein_ctx_log_emit(&g_default_ctx, tag, et, ew, eg, em, gn, dt, ms, sep); }
KEXPORT void klein_log_set_ms(float ms) { klein_ctx_log_set_ms(&g_default_ctx, ms); }

KEXPORT uintptr_t klein_ptr_state(void)      { return (uintptr_t)&g_default_ctx.st; }
KEXPORT uintptr_t klein_ptr_pos4(void)       { return (uintptr_t)g_default_ctx.pos4; }
KEXPORT uintptr_t klein_ptr_pos3(void)       { return (uintptr_t)g_default_ctx.pos3; }
KEXPORT uintptr_t klein_ptr_norm3(void)      { return (uintptr_t)g_default_ctx.norm3; }
KEXPORT uintptr_t klein_ptr_grad4(void)      { return (uintptr_t)g_default_ctx.grad4; }
KEXPORT uintptr_t klein_ptr_tri(void)        { return (uintptr_t)g_default_ctx.tri; }
KEXPORT uintptr_t klein_ptr_tri_center(void) { return (uintptr_t)g_default_ctx.tc; }
KEXPORT uintptr_t klein_ptr_tri_e1(void)     { return (uintptr_t)g_default_ctx.te1; }
KEXPORT uintptr_t klein_ptr_tri_e2(void)     { return (uintptr_t)g_default_ctx.te2; }
KEXPORT uintptr_t klein_ptr_tri_area(void)   { return (uintptr_t)g_default_ctx.ta; }
KEXPORT uintptr_t klein_ptr_tri_flags(void)  { return (uintptr_t)g_default_ctx.tflags; }
KEXPORT uintptr_t klein_ptr_bvh(void)        { return (uintptr_t)g_default_ctx.bvh; }
KEXPORT uintptr_t klein_ptr_csr_row(void)    { return (uintptr_t)g_default_ctx.csr_row; }
KEXPORT uintptr_t klein_ptr_csr_col(void)    { return (uintptr_t)g_default_ctx.csr_col; }
KEXPORT uintptr_t klein_ptr_log(void)        { return (uintptr_t)g_default_ctx.log; }
