#include "klein_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int check_finite_pos(const KleinState *st)
{
    const float *pos = (const float *)klein_ptr_pos4();
    for (uint32_t i = 0; i < st->n_v * 4u; i++) {
        if (!isfinite(pos[i]) || fabsf(pos[i]) > 1e3f)
            return 0;
    }
    return 1;
}

static int test_boundary_detection(void)
{
    klein_init(KPRESET_KLEIN_4D, 32u, 16u, 0.0f);
    uint32_t b_k4 = klein_count_boundary();
    klein_init(KPRESET_TORUS_3D, 32u, 16u, 0.0f);
    uint32_t b_t3 = klein_count_boundary();
    klein_init(KPRESET_MOBIUS_3D, 32u, 16u, 0.0f);
    uint32_t b_m3 = klein_count_boundary();
    if (b_k4 != 0u || b_t3 != 0u || b_m3 != 64u) {
        fprintf(stderr, "FAIL boundary k4=%u t3=%u m3=%u\n", b_k4, b_t3, b_m3);
        return 1;
    }
    printf("OK boundary    k4=%u t3=%u m3=%u\n", b_k4, b_t3, b_m3);
    return 0;
}

static int test_sobolev_preconditioner(void)
{
    klein_init(KPRESET_KLEIN_4D, 24u, 12u, 0.1f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    uint32_t nv = st->n_v;
    float *in4 = (float *)calloc(nv * 4u, sizeof(float));
    float *out4 = (float *)calloc(nv * 4u, sizeof(float));
    float dot = 0.0f, norm_in = 0.0f, norm_out = 0.0f;
    for (uint32_t i = 0; i < nv; i++) {
        float sgn = (i & 1u) ? 1.0f : -1.0f;
        in4[i * 4u + 0u] = sgn;
        in4[i * 4u + 1u] = -sgn * 0.5f;
    }
    klein_sobolev_smooth(in4, out4, 3.0f, 8u);
    for (uint32_t i = 0; i < nv * 4u; i++) {
        dot += in4[i] * out4[i];
        norm_in += in4[i] * in4[i];
        norm_out += out4[i] * out4[i];
    }
    free(in4);
    free(out4);
    float ratio = sqrtf(norm_out / norm_in);
    if (!(dot > 0.0f) || ratio > 0.65f) {
        fprintf(stderr, "FAIL sobolev dot=%.4f ratio=%.4f\n", dot, ratio);
        return 1;
    }
    printf("OK sobolev     dot=%.2f hf_damp=%.3f\n", dot, ratio);
    return 0;
}

static int test_isolation_4d_and_sandbox(void)
{
    klein_init(KPRESET_KLEIN_4D, 24u, 12u, 0.1f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    const uint32_t *flags = (const uint32_t *)klein_ptr_tri_flags();
    float em4 = klein_eval_minkowski();
    uint32_t fcnt = 0;
    for (uint32_t f = 0; f < st->n_f; f++) fcnt += (flags[f] != 0u);
    if (em4 != 0.0f || st->isect_cnt != 0u || fcnt != 0u) {
        fprintf(stderr, "FAIL 4d_sat_iso em=%.4f isect=%u flags=%u\n", em4, st->isect_cnt, fcnt);
        return 1;
    }

    klein_init(KPRESET_KLEIN_3D, 24u, 12u, 0.0f);
    float *grad = (float *)klein_ptr_grad4();
    memset(grad, 0, sizeof(float) * st->n_v * 4u);
    klein_eval_minkowski_ex(0);
    float gmax = 0.0f;
    for (uint32_t i = 0; i < st->n_v * 4u; i++) {
        float a = fabsf(grad[i]);
        if (a > gmax) gmax = a;
    }
    if (st->isect_cnt == 0u || gmax != 0.0f) {
        fprintf(stderr, "FAIL sandbox_iso isect=%u gmax=%.6f\n", st->isect_cnt, gmax);
        return 1;
    }
    printf("OK isolation   4d_isect=0 sandbox_isect=%u grad_leak=%.1e\n", st->isect_cnt, gmax);
    return 0;
}

static int test_seam_normals(void)
{
    uint32_t presets[2] = { KPRESET_KLEIN_4D, KPRESET_MOBIUS_3D };
    const char *names[2] = { "klein4d", "mobius3d" };
    for (int p = 0; p < 2; p++) {
        klein_init(presets[p], 32u, 16u, 0.0f);
        klein_project_4d(0.45f, 0.25f, 0.1f, 2.4f);
        const KleinState *st = (const KleinState *)klein_ptr_state();
        const float *n3 = (const float *)klein_ptr_norm3();
        float min_len = 1e9f, max_err = 0.0f;
        for (uint32_t i = 0; i < st->n_v; i++) {
            float nx = n3[i * 3u + 0u], ny = n3[i * 3u + 1u], nz = n3[i * 3u + 2u];
            float len = sqrtf(nx * nx + ny * ny + nz * nz);
            if (len < min_len) min_len = len;
            float err = fabsf(len - 1.0f);
            if (err > max_err) max_err = err;
        }
        if (min_len < 0.99f || max_err > 1e-4f) {
            fprintf(stderr, "FAIL seam_norm %s min_len=%.6f max_err=%.2e\n", names[p], min_len, max_err);
            return 1;
        }
        printf("OK seam_norm   %-8s min_len=%.6f err=%.2e\n", names[p], min_len, max_err);
    }
    return 0;
}

static int test_armijo_monotonicity(void)
{
    klein_init(KPRESET_KLEIN_4D, 24u, 12u, 0.08f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    float prev = 1e30f;
    int spikes = 0;
    for (int s = 0; s < 25; s++) {
        klein_step(0.0f);
        float ratio = st->total_area / st->target_area - 1.0f;
        float e_tot = st->e_tpe + st->willmore_beta * st->e_will + st->area_w * ratio * ratio;
        if (s > 0 && e_tot > prev + 1e-2f * (1.0f + fabsf(prev)))
            spikes++;
        prev = e_tot;
    }
    if (spikes != 0) {
        fprintf(stderr, "FAIL armijo spikes=%d\n", spikes);
        return 1;
    }
    printf("OK armijo      25 steps spikes=0 final_E=%.2f\n", prev);
    return 0;
}

static int test_load_mesh_validation(void)
{
    float *pos = (float *)klein_ptr_pos4();
    uint32_t *tri = (uint32_t *)klein_ptr_tri();
    const float v[4][4] = {
        { 0.0f, 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f, 0.0f },
        { 0.5f, 0.866f, 0.0f, 0.0f },
        { 0.5f, 0.289f, 0.816f, 0.0f }
    };
    const uint32_t f[4][3] = {
        { 0u, 2u, 1u }, { 0u, 1u, 3u }, { 1u, 2u, 3u }, { 2u, 0u, 3u }
    };
    memcpy(pos, v, sizeof(v));
    memcpy(tri, f, sizeof(f));
    if (klein_load_mesh(4u, 4u, 0u) != 0 || klein_count_boundary() != 0u) {
        fprintf(stderr, "FAIL load_mesh valid tet\n");
        return 1;
    }
    if (klein_load_mesh(0u, 4u, 0u) != -1 || klein_load_mesh(KMAX_V + 1u, 4u, 0u) != -1) {
        fprintf(stderr, "FAIL load_mesh bounds\n");
        return 1;
    }
    tri[0] = 99u;
    if (klein_load_mesh(4u, 4u, 0u) != -2) {
        fprintf(stderr, "FAIL load_mesh bad index\n");
        return 1;
    }
    printf("OK load_mesh   valid=0 bnd=0 oob=-1 bad_idx=-2\n");
    return 0;
}

static int test_fast_tpe_powers(void)
{
    const float ps[7] = { 2.0f, 3.0f, 3.5f, 4.0f, 5.0f, 6.0f, 8.0f };
    klein_init(KPRESET_KLEIN_4D, 16u, 8u, 0.0f);
    for (int i = 0; i < 7; i++) {
        klein_set_params(ps[i], 0.01f, 0.24f, 10.0f, 0.01f);
        float e = klein_eval_tpe(1, NULL);
        if (!isfinite(e) || e <= 0.0f) {
            fprintf(stderr, "FAIL fast_tpe p=%.1f e=%.4f\n", ps[i], e);
            return 1;
        }
    }
    printf("OK fast_tpe    7 exponents finite & positive\n");
    return 0;
}

static int test_long_horizon(void)
{
    const KleinState *st = (const KleinState *)klein_ptr_state();
    clock_t t0, t1;

    klein_init(KPRESET_KLEIN_4D, 32u, 16u, 0.12f);
    float e0_4d = klein_eval_tpe(1, NULL);
    t0 = clock();
    for (int s = 0; s < 60; s++) klein_step(0.0f);
    t1 = clock();
    double ms_4d = (double)(t1 - t0) * 1000.0 / ((double)CLOCKS_PER_SEC * 60.0);
    if (!check_finite_pos(st) || st->e_tpe >= e0_4d * 0.65f || st->e_will > 2000.0f || st->isect_cnt != 0u) {
        fprintf(stderr, "FAIL long_4d e0=%.2f e60=%.2f will=%.2f is=%u\n",
                e0_4d, st->e_tpe, st->e_will, st->isect_cnt);
        return 1;
    }
    printf("OK long_4d     tpe %.2f -> %.2f will=%.2f sep=%.4f %.2fms/step\n",
           e0_4d, st->e_tpe, st->e_will, st->min_sep, ms_4d);

    klein_init(KPRESET_KLEIN_3D, 32u, 16u, 0.0f);
    float e0_3d = klein_eval_tpe(1, NULL);
    for (int s = 0; s < 60; s++) klein_step(0.0f);
    if (!check_finite_pos(st) || st->e_tpe >= e0_3d * 0.85f || st->e_will > 2000.0f) {
        fprintf(stderr, "FAIL long_3d e0=%.2f e60=%.2f will=%.2f is=%u\n",
                e0_3d, st->e_tpe, st->e_will, st->isect_cnt);
        return 1;
    }
    printf("OK long_3d     tpe %.2f -> %.2f will=%.2f is=%u\n",
           e0_3d, st->e_tpe, st->e_will, st->isect_cnt);

    klein_init(KPRESET_MOBIUS_3D, 32u, 16u, 0.0f);
    float m0 = klein_eval_minkowski_ex(0);
    uint32_t is0 = st->isect_cnt;
    for (int s = 0; s < 120; s++) klein_step(0.0f);
    if (!check_finite_pos(st) || st->e_will > 2000.0f || st->e_mink >= m0 * 0.5f || st->isect_cnt != 0u) {
        fprintf(stderr, "FAIL mobius26 is %u -> %u mink %.3f -> %.3f will=%.2f\n",
                is0, st->isect_cnt, m0, st->e_mink, st->e_will);
        return 1;
    }
    printf("OK mobius26    is %u -> %u mink %.3f -> %.3f will=%.2f\n",
           is0, st->isect_cnt, m0, st->e_mink, st->e_will);
    return 0;
}

int main(void)
{
    int fail = 0;
    fail |= test_boundary_detection();
    fail |= test_sobolev_preconditioner();
    fail |= test_isolation_4d_and_sandbox();
    fail |= test_seam_normals();
    fail |= test_armijo_monotonicity();
    fail |= test_load_mesh_validation();
    fail |= test_fast_tpe_powers();
    fail |= test_long_horizon();
    return fail;
}
