#include "klein_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg)
{
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

typedef float (*EvalFn)(void);

static float eval_tpe_exact(void)   { return klein_eval_tpe(0, NULL); }
static float eval_gauss_exact(void) { return klein_eval_gaussian(0); }
static float eval_area_exact(void)  { return klein_eval_area_penalty(); }

static void check_fd_grad(const char *name, EvalFn fn, uint32_t dim, float tol)
{
    const KleinState *st = (const KleinState *)klein_ptr_state();
    float *pos4 = (float *)klein_ptr_pos4();
    float *grad4 = (float *)klein_ptr_grad4();
    float ana[4], num[4];
    float eps = 1e-3f;
    float max_rel = 0.0f;
    uint32_t probes[4] = { 0u, st->n_v / 3u, (2u * st->n_v) / 3u, st->n_v - 1u };

    memset(grad4, 0, sizeof(float) * st->n_v * 4u);
    float e0 = fn();
    if (!isfinite(e0)) die("non-finite energy");

    for (uint32_t pi = 0; pi < 4u; pi++) {
        uint32_t v = probes[pi];
        memset(grad4, 0, sizeof(float) * st->n_v * 4u);
        fn();
        memcpy(ana, &grad4[v * 4u], sizeof(float) * 4u);
        for (uint32_t c = 0; c < dim; c++) {
            float orig = pos4[v * 4u + c];
            pos4[v * 4u + c] = orig + eps;
            klein_update_geom();
            memset(grad4, 0, sizeof(float) * st->n_v * 4u);
            float ep = fn();
            pos4[v * 4u + c] = orig - eps;
            klein_update_geom();
            memset(grad4, 0, sizeof(float) * st->n_v * 4u);
            float em = fn();
            pos4[v * 4u + c] = orig;
            klein_update_geom();
            num[c] = (ep - em) / (2.0f * eps);
            float err = fabsf(ana[c] - num[c]);
            float denom = fmaxf(1.0f, fmaxf(fabsf(ana[c]), fabsf(num[c])));
            float rel = err / denom;
            if (rel > max_rel) max_rel = rel;
        }
    }
    if (max_rel > tol) {
        fprintf(stderr, "FAIL %s fd rel=%.4e > tol=%.4e\n", name, max_rel, tol);
        exit(1);
    }
    printf("OK fd %-12s E=%10.4f max_rel=%.2e\n", name, e0, max_rel);
}

static void check_convergence_4d(void)
{
    klein_init(KPRESET_KLEIN_4D, 16u, 10u, 0.06f);
    klein_set_params(6.0f, 0.01f, 0.2f, 10.0f, 0.01f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    klein_step(0.0f);
    float e0 = st->e_tpe;
    for (int i = 0; i < 20; i++)
        klein_step(0.0f);
    float e1 = st->e_tpe;
    if (!(isfinite(e1) && e1 < e0)) die("4d tpe did not decrease");
    printf("OK conv 4d_tpe     E0=%10.2f -> E20=%10.2f sep=%.4f\n", e0, e1, st->min_sep);
}

static void check_convergence_3d_sandbox(void)
{
    klein_init(KPRESET_KLEIN_3D, 16u, 10u, 0.04f);
    klein_set_params(3.2f, 0.05f, 0.2f, 10.0f, 0.01f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    klein_step(0.0f);
    float e0 = st->e_tpe + 0.05f * st->e_will;
    for (int i = 0; i < 20; i++)
        klein_step(0.0f);
    float e1 = st->e_tpe + 0.05f * st->e_will;
    if (!(isfinite(e1) && e1 < e0)) die("3d sandbox did not decrease");
    printf("OK conv 3d_sandbox E0=%10.2f -> E20=%10.2f isect=%u\n", e0, e1, st->isect_cnt);
}

static void check_untangle_mobius(void)
{
    klein_init(KPRESET_MOBIUS_3D, 20u, 10u, 0.0f);
    klein_set_params(3.5f, 0.005f, 0.25f, 5.0f, 0.01f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    klein_step(0.0f);
    uint32_t i0 = st->isect_cnt;
    float em0 = st->e_mink;
    for (int i = 0; i < 35; i++)
        klein_step(0.0f);
    uint32_t i1 = st->isect_cnt;
    float em1 = st->e_mink;
    if (!(isfinite(em1) && em1 < em0)) die("mobius minkowski did not decrease");
    printf("OK conv mobius2026 isect %u -> %u  E_mink %.4f -> %.4f\n", i0, i1, em0, em1);
}

int main(void)
{
    klein_init(KPRESET_KLEIN_4D, 10u, 8u, 0.05f);
    klein_set_params(6.0f, 0.0f, 0.35f, 10.0f, 0.01f);
    check_fd_grad("tpe_4d", eval_tpe_exact, 4u, 2e-2f);
    check_fd_grad("gauss_4d", eval_gauss_exact, 4u, 5e-3f);
    ((float *)klein_ptr_pos4())[0] += 0.15f;
    klein_update_geom();
    check_fd_grad("area_4d", eval_area_exact, 4u, 5e-3f);

    klein_init(KPRESET_KLEIN_3D, 10u, 8u, 0.05f);
    klein_set_params(3.5f, 0.0f, 0.35f, 10.0f, 0.01f);
    check_fd_grad("tpe_3d", eval_tpe_exact, 3u, 2e-2f);

    check_convergence_4d();
    check_convergence_3d_sandbox();
    check_untangle_mobius();
    return 0;
}
