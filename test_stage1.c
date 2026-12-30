#include "klein_core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void die(const char *msg)
{
    fprintf(stderr, "FAIL: %s\n", msg);
    exit(1);
}

static float dot4(const float *a, const float *b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static void check_preset(uint32_t preset, const char *name)
{
    klein_init(preset, 32u, 16u, 0.03f);
    const KleinState *st = (const KleinState *)klein_ptr_state();
    const float *pos4 = (const float *)klein_ptr_pos4();
    const float *e1 = (const float *)klein_ptr_tri_e1();
    const float *e2 = (const float *)klein_ptr_tri_e2();
    const float *ta = (const float *)klein_ptr_tri_area();
    const BvhNode *bvh = (const BvhNode *)klein_ptr_bvh();
    const uint32_t *row = (const uint32_t *)klein_ptr_csr_row();
    const uint32_t *col = (const uint32_t *)klein_ptr_csr_col();
    uint32_t i, f;
    float max_ortho = 0.0f;

    if (st->n_v == 0u || st->n_f == 0u) die("empty mesh");
    if (st->bvh_nodes == 0u) die("empty bvh");
    if (st->csr_nnz < st->n_v) die("empty csr");
    if (!(st->total_area > 0.1f && isfinite(st->total_area))) die("bad total area");

    for (i = 0; i < st->n_v * 4u; i++) {
        if (!isfinite(pos4[i])) die("non-finite pos4");
    }
    for (f = 0; f < st->n_f; f++) {
        if (!(ta[f] > 0.0f && isfinite(ta[f]))) continue;
        float d11 = fabsf(dot4(&e1[f * 4u], &e1[f * 4u]) - 1.0f);
        float d22 = fabsf(dot4(&e2[f * 4u], &e2[f * 4u]) - 1.0f);
        float d12 = fabsf(dot4(&e1[f * 4u], &e2[f * 4u]));
        if (d11 > max_ortho) max_ortho = d11;
        if (d22 > max_ortho) max_ortho = d22;
        if (d12 > max_ortho) max_ortho = d12;
    }
    if (max_ortho > 1e-5f) die("4d frame not orthonormal");

    if (fabsf(bvh[0].area - st->total_area) > 1e-3f * st->total_area)
        die("bvh root area mismatch");

    for (i = 0; i < st->n_v; i++) {
        uint32_t a = row[i], b = row[i + 1u];
        if (a >= b) die("empty csr row");
        for (uint32_t k = a + 1u; k < b; k++) {
            if (col[k] <= col[k - 1u]) die("csr row not strictly sorted");
        }
    }
    printf("OK %-10s V=%4u F=%4u BVH=%4u CSR=%5u A=%7.3f ortho=%.1e\n",
           name, st->n_v, st->n_f, st->bvh_nodes, st->csr_nnz, st->total_area, max_ortho);
}

static void check_ring_log(void)
{
    uint32_t i;
    const KleinState *st = (const KleinState *)klein_ptr_state();
    const LogEntry *log = (const LogEntry *)klein_ptr_log();
    uint32_t seq0 = st->log_seq;
    for (i = 0; i < KLOG_CAP + 37u; i++)
        klein_log_emit(KLOG_STEP, (float)i, 0.0f, 0.0f, 0.0f, 1.0f, 0.01f, 0.5f, 0.1f);
    if (st->log_seq != seq0 + KLOG_CAP + 37u) die("log seq mismatch");
    uint32_t last = (st->log_head - 1u) & KLOG_MASK;
    if (log[last].seq != st->log_seq) die("log head mismatch");
    if (log[last].e_tpe != (float)(KLOG_CAP + 36u)) die("log payload mismatch");
    printf("OK ring_log   cap=%u seq=%u head=%u\n", KLOG_CAP, st->log_seq, st->log_head);
}

int main(void)
{
    check_preset(KPRESET_KLEIN_4D,  "klein4d");
    check_preset(KPRESET_LAWSON_4D, "lawson4d");
    check_preset(KPRESET_KLEIN_3D,  "klein3d");
    check_preset(KPRESET_MOBIUS_3D, "mobius3d");
    check_preset(KPRESET_TORUS_3D,  "torus3d");
    check_ring_log();
    return 0;
}
