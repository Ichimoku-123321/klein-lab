#include "klein_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static int g_fail = 0;

static void check(int cond, const char *name, const char *detail) {
    if (!cond) {
        fprintf(stderr, "FAIL %-18s %s\n", name, detail ? detail : "");
        g_fail++;
    }
}

static void test_abi_info(void) {
    const KleinAbiInfo *abi = klein_abi_info();
    size_t csz = klein_ctx_size();
    int ok = 1;
    if (!abi) ok = 0;
    if (ok && abi->version != KLEIN_ABI_VERSION) ok = 0;
    if (ok && abi->state_bytes != (uint32_t)sizeof(KleinState)) ok = 0;
    if (ok && abi->log_entry_bytes != (uint32_t)sizeof(LogEntry)) ok = 0;
    if (ok && abi->log_cap != KLOG_CAP) ok = 0;
    if (ok && abi->max_v != KMAX_V) ok = 0;
    if (ok && abi->max_f != KMAX_F) ok = 0;
    if (ok && abi->off_mode != (uint32_t)offsetof(KleinState, mode)) ok = 0;
    if (ok && abi->off_preset != (uint32_t)offsetof(KleinState, preset)) ok = 0;
    if (ok && abi->off_step != (uint32_t)offsetof(KleinState, step)) ok = 0;
    if (ok && abi->off_nv != (uint32_t)offsetof(KleinState, n_v)) ok = 0;
    if (ok && abi->off_nf != (uint32_t)offsetof(KleinState, n_f)) ok = 0;
    if (ok && abi->off_isect != (uint32_t)offsetof(KleinState, isect_cnt)) ok = 0;
    if (ok && abi->off_is4d != (uint32_t)offsetof(KleinState, is_4d)) ok = 0;
    if (ok && abi->off_log_head != (uint32_t)offsetof(KleinState, log_head)) ok = 0;
    if (ok && abi->off_log_seq != (uint32_t)offsetof(KleinState, log_seq)) ok = 0;
    if (ok && abi->off_simd != (uint32_t)offsetof(KleinState, has_simd128)) ok = 0;
    if (ok && abi->off_tpe_p != (uint32_t)offsetof(KleinState, tpe_p)) ok = 0;
    if (ok && abi->off_will_beta != (uint32_t)offsetof(KleinState, willmore_beta)) ok = 0;
    if (ok && abi->off_gauss_eps != (uint32_t)offsetof(KleinState, gauss_eps)) ok = 0;
    if (ok && abi->off_area_w != (uint32_t)offsetof(KleinState, area_w)) ok = 0;
    if (ok && abi->off_dt_max != (uint32_t)offsetof(KleinState, dt_max)) ok = 0;
    if (ok && abi->off_total_area != (uint32_t)offsetof(KleinState, total_area)) ok = 0;
    if (ok && abi->off_e_tpe != (uint32_t)offsetof(KleinState, e_tpe)) ok = 0;
    if (ok && abi->off_e_will != (uint32_t)offsetof(KleinState, e_will)) ok = 0;
    if (ok && abi->off_e_gauss != (uint32_t)offsetof(KleinState, e_gauss)) ok = 0;
    if (ok && abi->off_e_mink != (uint32_t)offsetof(KleinState, e_mink)) ok = 0;
    if (ok && abi->off_gnorm != (uint32_t)offsetof(KleinState, gnorm)) ok = 0;
    if (ok && abi->off_min_sep != (uint32_t)offsetof(KleinState, min_sep)) ok = 0;
    if (ok && abi->off_log_seq_f != (uint32_t)offsetof(LogEntry, seq)) ok = 0;
    if (ok && abi->off_log_step_f != (uint32_t)offsetof(LogEntry, step)) ok = 0;
    if (ok && abi->off_log_tag_mode != (uint32_t)offsetof(LogEntry, tag)) ok = 0;
    if (ok && abi->off_log_isect != (uint32_t)offsetof(LogEntry, isect_cnt)) ok = 0;
    if (ok && abi->off_log_e_tpe != (uint32_t)offsetof(LogEntry, e_tpe)) ok = 0;
    if (ok && abi->off_log_e_will != (uint32_t)offsetof(LogEntry, e_will)) ok = 0;
    if (ok && abi->off_log_e_gauss != (uint32_t)offsetof(LogEntry, e_gauss)) ok = 0;
    if (ok && abi->off_log_e_mink != (uint32_t)offsetof(LogEntry, e_mink)) ok = 0;
    if (ok && abi->off_log_gnorm != (uint32_t)offsetof(LogEntry, gnorm)) ok = 0;
    if (ok && abi->off_log_dt != (uint32_t)offsetof(LogEntry, dt)) ok = 0;
    if (ok && abi->off_log_ms != (uint32_t)offsetof(LogEntry, ms)) ok = 0;
    if (ok && abi->off_log_min_sep != (uint32_t)offsetof(LogEntry, min_sep)) ok = 0;
    if (ok && abi->off_log_area_err != (uint32_t)offsetof(LogEntry, area_err)) ok = 0;
    if (ok && abi->off_log_total_area != (uint32_t)offsetof(LogEntry, total_area)) ok = 0;
    if (ok && abi->off_log_nv != (uint32_t)offsetof(LogEntry, n_v)) ok = 0;
    if (ok && abi->off_log_nf != (uint32_t)offsetof(LogEntry, n_f)) ok = 0;
    if (csz < sizeof(KleinState)) ok = 0;
    check(ok, "abi_info", "ABI version or struct offset mismatch");
    if (ok) {
        printf("OK abi_info    ver=0x%08x state=%uB log=%uB ctx=%.1fKB\n",
               abi->version, abi->state_bytes, abi->log_entry_bytes, (double)csz / 1024.0);
    }
}

static void test_ctx_isolation(void) {
    KleinCtx *a = klein_ctx_create();
    KleinCtx *b = klein_ctx_create();
    KleinCtx *a_ref = klein_ctx_create();
    KleinCtx *b_ref = klein_ctx_create();
    int ok = (a && b && a_ref && b_ref);
    if (!ok) {
        check(0, "ctx_isolation", "allocation failed");
        klein_ctx_destroy(a);
        klein_ctx_destroy(b);
        klein_ctx_destroy(a_ref);
        klein_ctx_destroy(b_ref);
        return;
    }

    klein_ctx_init(a, KPRESET_KLEIN_4D, 16, 8, 0.14f);
    klein_ctx_init(b, KPRESET_MOBIUS_3D, 16, 8, 0.14f);
    for (int s = 0; s < 15; s++) {
        klein_ctx_step(a, 0.0f);
        klein_ctx_step(b, 0.0f);
    }

    klein_ctx_init(a_ref, KPRESET_KLEIN_4D, 16, 8, 0.14f);
    for (int s = 0; s < 15; s++) klein_ctx_step(a_ref, 0.0f);

    klein_ctx_init(b_ref, KPRESET_MOBIUS_3D, 16, 8, 0.14f);
    for (int s = 0; s < 15; s++) klein_ctx_step(b_ref, 0.0f);

    const KleinState *sa = klein_ctx_state(a);
    const KleinState *sar = klein_ctx_state(a_ref);
    const KleinState *sb = klein_ctx_state(b);
    const KleinState *sbr = klein_ctx_state(b_ref);

    int cmp_a = memcmp(klein_ctx_pos4(a), klein_ctx_pos4(a_ref), (size_t)sa->n_v * 4u * sizeof(float));
    int cmp_b = memcmp(klein_ctx_pos4(b), klein_ctx_pos4(b_ref), (size_t)sb->n_v * 4u * sizeof(float));
    int st_a = memcmp(sa, sar, sizeof(KleinState));
    int st_b = memcmp(sb, sbr, sizeof(KleinState));

    ok = (cmp_a == 0 && cmp_b == 0 && st_a == 0 && st_b == 0);
    check(ok, "ctx_isolation", "interleaved contexts diverged from sequential runs");
    if (ok) {
        printf("OK ctx_isol    bit-exact A(E=%.3f) B(E=%.3f is=%u)\n",
               sa->e_tpe, sb->e_mink, sb->isect_cnt);
    }

    klein_ctx_destroy(a);
    klein_ctx_destroy(b);
    klein_ctx_destroy(a_ref);
    klein_ctx_destroy(b_ref);
}

static void test_log_set_ms_and_isct(void) {
    KleinCtx *ctx = klein_ctx_create();
    if (!ctx) {
        check(0, "log_set_ms", "allocation failed");
        return;
    }
    klein_ctx_init(ctx, KPRESET_MOBIUS_3D, 24, 12, 0.14f);
    klein_ctx_step(ctx, 0.0f);
    klein_ctx_log_set_ms(ctx, 12.75f);

    const KleinState *st = klein_ctx_state(ctx);
    const LogEntry *ring = klein_ctx_log(ctx);
    uint32_t last_idx = (st->log_head - 1u) & KLOG_MASK;
    float got_ms = ring[last_idx].ms;

    int saw_isct = 0;
    for (int s = 0; s < 30; s++) {
        klein_ctx_step(ctx, 1.5f);
        uint32_t idx = (st->log_head - 1u) & KLOG_MASK;
        if (ring[idx].tag == KLOG_ISCT) saw_isct = 1;
    }

    int ok = (fabsf(got_ms - 12.75f) < 1e-6f && saw_isct);
    check(ok, "log_set_ms", "log_set_ms or KLOG_ISCT tag failed");
    if (ok) {
        printf("OK log_ms_isct ms=%.2f isect_tag=%d final_is=%u\n",
               got_ms, saw_isct, st->isect_cnt);
    }
    klein_ctx_destroy(ctx);
}

static void test_degenerate_bvh_safety(void) {
    KleinCtx *ctx = klein_ctx_create();
    if (!ctx) {
        check(0, "bvh_degen", "allocation failed");
        return;
    }
    float *p4 = klein_ctx_pos4(ctx);
    uint32_t *tri = klein_ctx_tri(ctx);
    uint32_t nf = 128u;
    uint32_t nv = nf * 3u;
    for (uint32_t f = 0; f < nf; f++) {
        float ang = (float)f * 0.049087385f;
        float r = 0.25f;
        float c = cosf(ang) * r;
        float s = sinf(ang) * r;
        float z = (f & 1u) ? 0.02f : -0.02f;
        uint32_t v0 = f * 3u;
        uint32_t v1 = v0 + 1u;
        uint32_t v2 = v0 + 2u;
        p4[v0 * 4u + 0u] = c;
        p4[v0 * 4u + 1u] = s;
        p4[v0 * 4u + 2u] = z;
        p4[v0 * 4u + 3u] = 0.0f;
        p4[v1 * 4u + 0u] = -0.5f * c - 0.8660254f * s;
        p4[v1 * 4u + 1u] = 0.8660254f * c - 0.5f * s;
        p4[v1 * 4u + 2u] = -z;
        p4[v1 * 4u + 3u] = 0.0f;
        p4[v2 * 4u + 0u] = -0.5f * c + 0.8660254f * s;
        p4[v2 * 4u + 1u] = -0.8660254f * c - 0.5f * s;
        p4[v2 * 4u + 2u] = 0.0f;
        p4[v2 * 4u + 3u] = 0.0f;
        tri[f * 3u + 0u] = v0;
        tri[f * 3u + 1u] = v1;
        tri[f * 3u + 2u] = v2;
    }
    int32_t rc4 = klein_ctx_load_mesh(ctx, nv, nf, 1u);
    uint32_t nodes4 = klein_ctx_bvh_build(ctx);
    float min_sep = 0.0f;
    float et = klein_ctx_eval_tpe(ctx, 1, &min_sep);
    float eg = klein_ctx_eval_gaussian(ctx, 1);

    int32_t rc3 = klein_ctx_load_mesh(ctx, nv, nf, 0u);
    uint32_t nodes3 = klein_ctx_bvh_build(ctx);
    float em = klein_ctx_eval_minkowski_ex(ctx, 1);
    const KleinState *st = klein_ctx_state(ctx);
    uint32_t isc = st->isect_cnt;

    int ok = (rc4 == 0 && rc3 == 0 && nodes4 > 0u && nodes3 > 0u &&
              nodes4 <= KMAX_BVH && nodes3 <= KMAX_BVH &&
              isfinite(et) && isfinite(eg) && isfinite(em) &&
              isc > 0u && em > 0.0f);
    check(ok, "bvh_degen", "coincident-centroid 4D/3D BVH or Minkowski failed");
    if (ok) {
        printf("OK bvh_degen   nodes=%u tpe=%.2f gauss=%.2f mink=%.2f is=%u\n",
               nodes3, et, eg, em, isc);
    }
    klein_ctx_destroy(ctx);
}

static void test_lawson_and_fresh_load(void) {
    KleinCtx *ctx = klein_ctx_create();
    if (!ctx) {
        check(0, "lawson_dup", "allocation failed");
        return;
    }
    klein_ctx_init(ctx, KPRESET_LAWSON_4D, 32, 16, 0.0f);
    const KleinState *st = klein_ctx_state(ctx);
    const float *p4 = klein_ctx_pos4(ctx);
    uint32_t dups = 0u;
    float min_d2 = 1e30f;
    float max_s3_err = 0.0f;
    for (uint32_t i = 0; i < st->n_v; i++) {
        float n2 = p4[i * 4u + 0u] * p4[i * 4u + 0u] + p4[i * 4u + 1u] * p4[i * 4u + 1u] +
                   p4[i * 4u + 2u] * p4[i * 4u + 2u] + p4[i * 4u + 3u] * p4[i * 4u + 3u];
        float err = fabsf(sqrtf(n2) - 1.45f);
        if (err > max_s3_err) max_s3_err = err;
        for (uint32_t j = i + 1u; j < st->n_v; j++) {
            float d2 = 0.0f;
            for (uint32_t k = 0; k < 4u; k++) {
                float d = p4[i * 4u + k] - p4[j * 4u + k];
                d2 += d * d;
            }
            if (d2 < min_d2) min_d2 = d2;
            if (d2 < 1e-6f) dups++;
        }
    }
    float et_lawson = klein_ctx_eval_tpe(ctx, 1, NULL);
    int ok_law = (max_s3_err < 1e-5f && dups == 0u && sqrtf(min_d2) > 0.05f && isfinite(et_lawson));
    check(ok_law, "lawson_s3", "LAWSON_4D off S3, duplicate vertices, or NaN");
    if (ok_law) {
        printf("OK lawson_4d   s3_err=%.2e dups=%u min_vdist=%.4f E_tpe=%.2f\n",
               max_s3_err, dups, sqrtf(min_d2), et_lawson);
    }
    klein_ctx_destroy(ctx);

    KleinCtx *fresh = klein_ctx_create();
    float *fp = klein_ctx_pos4(fresh);
    uint32_t *ft = klein_ctx_tri(fresh);
    float coords[6][3] = {
        {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.2f, 0.9f, 0.0f},
        {0.3f, 0.2f, -0.3f}, {0.4f, 0.3f, 0.5f}, {0.8f, 0.6f, 0.0f}
    };
    for (int i = 0; i < 6; i++) {
        fp[i * 4 + 0] = coords[i][0];
        fp[i * 4 + 1] = coords[i][1];
        fp[i * 4 + 2] = coords[i][2];
        fp[i * 4 + 3] = 0.0f;
    }
    ft[0] = 0u; ft[1] = 1u; ft[2] = 2u;
    ft[3] = 3u; ft[4] = 4u; ft[5] = 5u;
    int32_t rc = klein_ctx_load_mesh(fresh, 6u, 2u, 0u);
    klein_ctx_step(fresh, 0.0f);
    const KleinState *fs = klein_ctx_state(fresh);
    int ok_fr = (rc == 0 && fs->mink_w > 0.0f && fs->dt_max > 0.0f && fs->e_mink > 0.0f && fs->gnorm > 0.0f);
    check(ok_fr, "fresh_load", "fresh ctx load_mesh missing solver defaults");
    if (ok_fr) {
        printf("OK fresh_load  mink_w=%.1f dt=%.3f E_mink=%.3f |g|=%.2f\n",
               fs->mink_w, fs->dt_max, fs->e_mink, fs->gnorm);
    }
    klein_ctx_destroy(fresh);
}

static void test_soa_speed_bench(void) {
    KleinCtx *ctx = klein_ctx_create();
    if (!ctx) {
        check(0, "soa_bench", "allocation failed");
        return;
    }
    klein_ctx_init(ctx, KPRESET_KLEIN_4D, 32, 16, 0.14f);
    clock_t t0 = clock();
    for (int s = 0; s < 30; s++) klein_ctx_step(ctx, 0.0f);
    clock_t t1 = clock();
    double ms_4d = 1000.0 * (double)(t1 - t0) / ((double)CLOCKS_PER_SEC * 30.0);
    const KleinState *st = klein_ctx_state(ctx);
    float e4d = st->e_tpe;
    float sep4d = st->min_sep;

    klein_ctx_init(ctx, KPRESET_MOBIUS_3D, 32, 16, 0.14f);
    klein_ctx_eval_minkowski_ex(ctx, 0);
    uint32_t is0 = st->isect_cnt;
    clock_t t2 = clock();
    for (int s = 0; s < 30; s++) klein_ctx_step(ctx, 0.0f);
    clock_t t3 = clock();
    double ms_mob = 1000.0 * (double)(t3 - t2) / ((double)CLOCKS_PER_SEC * 30.0);
    uint32_t is1 = st->isect_cnt;

    int ok = (isfinite(e4d) && e4d > 0.0f && sep4d > 0.0f && is1 <= is0);
    check(ok, "soa_bench", "SoA benchmark failed sanity check");
    if (ok) {
        printf("OK soa_bench   4d=%.2fms/step (E=%.2f sep=%.4f) mob26=%.2fms/step (is %u->%u)\n",
               ms_4d, e4d, sep4d, ms_mob, is0, is1);
    }
    klein_ctx_destroy(ctx);
}

int main(void) {
    test_abi_info();
    test_ctx_isolation();
    test_log_set_ms_and_isct();
    test_degenerate_bvh_safety();
    test_lawson_and_fresh_load();
    test_soa_speed_bench();
    if (g_fail) {
        fprintf(stderr, "TOTAL FAILURES: %d\n", g_fail);
        return 1;
    }
    return 0;
}
