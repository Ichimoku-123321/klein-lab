#include "klein_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef float (*eval_fn_t)(void);

static float eval_tpe_bvh(void)
{
    klein_bvh_refit();
    return klein_eval_tpe(1, NULL);
}

static float eval_willmore_scaled(void)
{
    const KleinState *st = (const KleinState *)klein_ptr_state();
    return st->willmore_beta * klein_eval_willmore();
}

static float eval_mink_fd(void)
{
    klein_bvh_refit();
    return klein_eval_minkowski();
}

static int run_fd_check(const char *name, eval_fn_t fn, float eps, float tol, uint32_t stride_v)
{
    const KleinState *st = (const KleinState *)klein_ptr_state();
    float *pos = (float *)klein_ptr_pos4();
    float *grad = (float *)klein_ptr_grad4();
    uint32_t nv = st->n_v, i, c;
    uint32_t dim = st->is_4d ? 4u : 3u;
    float *g_ref = (float *)malloc(sizeof(float) * nv * 4u);
    float max_rel = 0.0f, max_g = 0.0f;

    memset(grad, 0, sizeof(float) * nv * 4u);
    float e0 = fn();
    memcpy(g_ref, grad, sizeof(float) * nv * 4u);
    for (i = 0; i < nv * 4u; i++) {
        float a = fabsf(g_ref[i]);
        if (a > max_g) max_g = a;
    }

    for (i = 0; i < nv; i += stride_v) {
        for (c = 0; c < dim; c++) {
            float orig = pos[i * 4u + c];
            pos[i * 4u + c] = orig + eps;
            klein_update_geom();
            memset(grad, 0, sizeof(float) * nv * 4u);
            float ep = fn();
            pos[i * 4u + c] = orig - eps;
            klein_update_geom();
            memset(grad, 0, sizeof(float) * nv * 4u);
            float em = fn();
            pos[i * 4u + c] = orig;
            klein_update_geom();
            float fd = (ep - em) / (2.0f * eps);
            float an = g_ref[i * 4u + c];
            float denom = fmaxf(fabsf(fd), fmaxf(fabsf(an), 1e-2f * max_g + 1e-3f));
            float rel = fabsf(fd - an) / denom;
            if (rel > max_rel) max_rel = rel;
        }
    }
    free(g_ref);
    if (!isfinite(e0) || max_rel > tol) {
        fprintf(stderr, "FAIL fd %-14s E=%10.4f max_rel=%.3e tol=%.3e\n", name, e0, max_rel, tol);
        return 1;
    }
    printf("OK fd %-14s E=%10.4f max_rel=%.3e\n", name, e0, max_rel);
    return 0;
}

static int test_bvh_4d_morton(void)
{
    float *pos = (float *)klein_ptr_pos4();
    uint32_t *tri = (uint32_t *)klein_ptr_tri();
    uint32_t nv = 0, nf = 0;
    for (int sheet = 0; sheet < 2; sheet++) {
        float w = (sheet == 0) ? -2.0f : 2.0f;
        for (int g = 0; g < 16; g++) {
            float x = (float)(g % 4) * 0.2f;
            float y = (float)(g / 4) * 0.2f;
            uint32_t b = nv;
            pos[(b + 0u) * 4u + 0u] = x;        pos[(b + 0u) * 4u + 1u] = y;        pos[(b + 0u) * 4u + 2u] = 0.0f; pos[(b + 0u) * 4u + 3u] = w;
            pos[(b + 1u) * 4u + 0u] = x + 0.1f; pos[(b + 1u) * 4u + 1u] = y;        pos[(b + 1u) * 4u + 2u] = 0.0f; pos[(b + 1u) * 4u + 3u] = w;
            pos[(b + 2u) * 4u + 0u] = x;        pos[(b + 2u) * 4u + 1u] = y + 0.1f; pos[(b + 2u) * 4u + 2u] = 0.0f; pos[(b + 2u) * 4u + 3u] = w;
            tri[nf * 3u + 0u] = b;
            tri[nf * 3u + 1u] = b + 1u;
            tri[nf * 3u + 2u] = b + 2u;
            nv += 3u;
            nf++;
        }
    }
    if (klein_load_mesh(nv, nf, 1u) != 0) {
        fprintf(stderr, "FAIL bvh_4d load\n");
        return 1;
    }
    const KleinState *st = (const KleinState *)klein_ptr_state();
    const BvhNode *bvh = (const BvhNode *)klein_ptr_bvh();
    float max_leaf_r = 0.0f;
    for (uint32_t i = 0; i < st->bvh_nodes; i++) {
        if (bvh[i].left == 0xffffffffu && bvh[i].radius > max_leaf_r)
            max_leaf_r = bvh[i].radius;
    }
    if (max_leaf_r > 0.6f) {
        fprintf(stderr, "FAIL bvh_4d leaf radius bloated: %.4f\n", max_leaf_r);
        return 1;
    }
    printf("OK bvh_4d      nodes=%u max_leaf_r=%.4f (sheets at w=+-2 separated)\n", st->bvh_nodes, max_leaf_r);
    return 0;
}

static int test_newton3_bvh_tpe(void)
{
    klein_init(KPRESET_KLEIN_4D, 16u, 10u, 0.06f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    float *grad = (float *)klein_ptr_grad4();
    memset(grad, 0, sizeof(float) * st->n_v * 4u);
    klein_eval_tpe(1, NULL);
    double sum[4] = { 0.0, 0.0, 0.0, 0.0 };
    double gnorm2 = 0.0;
    for (uint32_t i = 0; i < st->n_v; i++) {
        for (uint32_t c = 0; c < 4u; c++) {
            double g = (double)grad[i * 4u + c];
            sum[c] += g;
            gnorm2 += g * g;
        }
    }
    double snorm = sqrt(sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2] + sum[3] * sum[3]);
    double rel = snorm / (sqrt(gnorm2) + 1e-12);
    if (rel > 1e-4) {
        fprintf(stderr, "FAIL newton3_bvh sum_rel=%.3e\n", rel);
        return 1;
    }
    printf("OK newton3_bvh sum_rel=%.3e\n", rel);
    return run_fd_check("tpe_bvh_4d", eval_tpe_bvh, 2e-4f, 3.0e-2f, 11u);
}

static int test_fd_willmore(void)
{
    int fail = 0;
    klein_init(KPRESET_KLEIN_4D, 12u, 8u, 0.05f);
    klein_set_params(6.0f, 1.0f, 0.24f, 10.0f, 0.01f);
    fail |= run_fd_check("willmore_4d", eval_willmore_scaled, 1e-3f, 8e-3f, 7u);

    klein_init(KPRESET_MOBIUS_3D, 12u, 8u, 0.03f);
    klein_set_params(3.5f, 1.0f, 0.24f, 10.0f, 0.01f);
    fail |= run_fd_check("willmore_mob3d", eval_willmore_scaled, 5e-4f, 1e-2f, 7u);
    return fail;
}

static int test_sat_coplanar_and_fd(void)
{
    float *pos = (float *)klein_ptr_pos4();
    uint32_t *tri = (uint32_t *)klein_ptr_tri();
    const KleinState *st = (const KleinState *)klein_ptr_state();

    const float vc[6][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f, 0.0f },
        { 0.2f, 0.2f, 0.0f, 0.0f }, { 1.2f, 0.2f, 0.0f, 0.0f }, { 0.2f, 1.2f, 0.0f, 0.0f }
    };
    const uint32_t fc[2][3] = { { 0u, 1u, 2u }, { 3u, 4u, 5u } };
    memcpy(pos, vc, sizeof(vc));
    memcpy(tri, fc, sizeof(fc));
    klein_load_mesh(6u, 2u, 0u);
    klein_eval_minkowski_ex(0);
    if (st->isect_cnt != 1u) {
        fprintf(stderr, "FAIL sat_coplanar isect=%u\n", st->isect_cnt);
        return 1;
    }
    printf("OK sat_coplanar isect=%u\n", st->isect_cnt);

    const float vi[6][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f }, { 1.4f, 0.1f, 0.0f, 0.0f }, { 0.2f, 1.3f, 0.05f, 0.0f },
        { 0.45f, 0.35f, -0.35f, 0.0f }, { 0.55f, 0.42f, 0.45f, 0.0f }, { 1.15f, 0.95f, 0.25f, 0.0f }
    };
    memcpy(pos, vi, sizeof(vi));
    memcpy(tri, fc, sizeof(fc));
    klein_load_mesh(6u, 2u, 0u);
    return run_fd_check("minkowski_sat", eval_mink_fd, 5e-4f, 1.0e-2f, 1u);
}

static int test_h1_pcg(void)
{
    klein_init(KPRESET_KLEIN_4D, 16u, 10u, 0.08f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    uint32_t nv = st->n_v, i;
    float *x = (float *)malloc(sizeof(float) * nv * 4u);
    float *y = (float *)malloc(sizeof(float) * nv * 4u);
    float *ax = (float *)malloc(sizeof(float) * nv * 4u);
    float *ay = (float *)malloc(sizeof(float) * nv * 4u);
    for (i = 0; i < nv * 4u; i++) {
        x[i] = sinf((float)i * 0.37f);
        y[i] = cosf((float)i * 0.53f);
    }
    klein_h1_matvec(x, ax, 1.2f);
    klein_h1_matvec(y, ay, 1.2f);
    double x_ay = 0.0, ax_y = 0.0;
    for (i = 0; i < nv * 4u; i++) {
        x_ay += (double)x[i] * (double)ay[i];
        ax_y += (double)ax[i] * (double)y[i];
    }
    double sym_err = fabs(x_ay - ax_y) / (fabs(x_ay) + 1e-12);

    klein_sobolev_smooth(x, y, 1.2f, 24u);
    klein_h1_matvec(y, ay, 1.2f);
    double r2 = 0.0, b2 = 0.0, gd = 0.0;
    for (i = 0; i < nv * 4u; i++) {
        double diff = (double)ay[i] - (double)x[i];
        r2 += diff * diff;
        b2 += (double)x[i] * (double)x[i];
        gd += (double)x[i] * (double)y[i];
    }
    double rel_res = sqrt(r2 / b2);
    free(x); free(y); free(ax); free(ay);
    if (sym_err > 1e-5 || rel_res > 1e-3 || !(gd > 0.0)) {
        fprintf(stderr, "FAIL h1_pcg sym=%.2e res=%.2e gd=%.2e\n", sym_err, rel_res, gd);
        return 1;
    }
    printf("OK h1_pcg      sym_err=%.2e res=%.2e gd=%.2f\n", sym_err, rel_res, gd);
    return 0;
}

static int test_armijo_and_speed(void)
{
    klein_init(KPRESET_KLEIN_4D, 32u, 16u, 0.10f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    float prev = 1e30f;
    int spikes = 0;
    clock_t t0 = clock();
    for (int s = 0; s < 30; s++) {
        klein_step(0.0f);
        float ratio = st->total_area / st->target_area - 1.0f;
        float et = st->e_tpe + st->willmore_beta * st->e_will + st->area_w * ratio * ratio;
        if (s > 0 && et > prev + 1e-3f)
            spikes++;
        prev = et;
    }
    clock_t t1 = clock();
    double ms = (double)(t1 - t0) * 1000.0 / ((double)CLOCKS_PER_SEC * 30.0);
    if (spikes != 0) {
        fprintf(stderr, "FAIL armijo_6a spikes=%d\n", spikes);
        return 1;
    }
    printf("OK armijo_6a   30 steps spikes=0 final_E=%.2f %.2fms/step\n", prev, ms);
    return 0;
}

static int test_fd_coplanar_sat35(void)
{
    klein_init(KPRESET_TORUS_3D, 8u, 6u, 0.0f);
    float *p4 = (float *)(uintptr_t)klein_ptr_pos4();
    uint32_t *tri = (uint32_t *)(uintptr_t)klein_ptr_tri();
    float ang = 35.0f * 3.14159265f / 180.0f;
    float ca = cosf(ang), sa = sinf(ang);
    float base[6][2] = {
        {0.0f, 0.0f}, {1.0f, 0.0f}, {0.2f, 0.9f},
        {0.35f, 0.15f}, {1.35f, 0.20f}, {0.55f, 1.05f}
    };
    for (int i = 0; i < 6; i++) {
        float x = base[i][0], y = base[i][1];
        if (i >= 3) {
            float rx = x * ca - y * sa + 0.18f;
            float ry = x * sa + y * ca - 0.12f;
            x = rx; y = ry;
        }
        p4[i * 4 + 0] = x; p4[i * 4 + 1] = y; p4[i * 4 + 2] = 0.0f; p4[i * 4 + 3] = 0.0f;
    }
    tri[0] = 0u; tri[1] = 1u; tri[2] = 2u;
    tri[3] = 3u; tri[4] = 4u; tri[5] = 5u;
    klein_load_mesh(6u, 2u, 0u);
    float *g4 = (float *)(uintptr_t)klein_ptr_grad4();
    memset(g4, 0, sizeof(float) * 6u * 4u);
    float e0 = klein_eval_minkowski_ex(1);
    float an[24];
    memcpy(an, g4, sizeof(an));
    float eps = 1e-4f, max_rel = 0.0f;
    for (int i = 0; i < 6; i++) {
        for (int d = 0; d < 2; d++) {
            float orig = p4[i * 4 + d];
            p4[i * 4 + d] = orig + eps;
            klein_update_geom(); klein_bvh_refit();
            float ep = klein_eval_minkowski_ex(0);
            p4[i * 4 + d] = orig - eps;
            klein_update_geom(); klein_bvh_refit();
            float em = klein_eval_minkowski_ex(0);
            p4[i * 4 + d] = orig;
            float fd = (ep - em) / (2.0f * eps);
            float a = an[i * 4 + d];
            float denom = fmaxf(fmaxf(fabsf(fd), fabsf(a)), 1.0f);
            float rel = fabsf(a - fd) / denom;
            if (rel > max_rel) max_rel = rel;
        }
    }
    klein_update_geom(); klein_bvh_refit();
    if (!(e0 > 0.0f) || max_rel > 2e-2f) {
        fprintf(stderr, "FAIL fd_copl_sat35 E=%.4f max_rel=%.3e\n", e0, max_rel);
        return 1;
    }
    printf("OK fd copl_sat35   E=%9.4f max_rel=%.3e\n", e0, max_rel);
    return 0;
}

int main(void)
{
    int fail = 0;
    fail |= test_bvh_4d_morton();
    fail |= test_newton3_bvh_tpe();
    fail |= test_fd_willmore();
    fail |= test_sat_coplanar_and_fd();
    fail |= test_fd_coplanar_sat35();
    fail |= test_h1_pcg();
    fail |= test_armijo_and_speed();
    return fail;
}
