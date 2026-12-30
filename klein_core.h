#ifndef KLEIN_CORE_H
#define KLEIN_CORE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define KEXPORT EMSCRIPTEN_KEEPALIVE
#else
#define KEXPORT
#endif

#define KLEIN_ABI_VERSION 0x00070000u
#define KMAX_V            4096u
#define KMAX_F            8192u
#define KMAX_BVH          (KMAX_F * 2u)
#define KMAX_CSR_NNZ      (KMAX_F * 6u + KMAX_V)
#define KLOG_CAP          256u
#define KLOG_MASK         (KLOG_CAP - 1u)

enum {
    KPRESET_KLEIN_4D = 0,
    KPRESET_LAWSON_4D = 1,
    KPRESET_KLEIN_3D = 2,
    KPRESET_MOBIUS_3D = 3,
    KPRESET_TORUS_3D = 4,
    KPRESET_COUNT = 5
};

enum {
    KMODE_TPE_4D = 0,
    KMODE_SANDBOX_3D = 1,
    KMODE_UNTANGLE_2026 = 2
};

enum {
    KLOG_INIT = 1,
    KLOG_MODE = 2,
    KLOG_STEP = 3,
    KLOG_ISCT = 4,
    KLOG_CONV = 5,
    KLOG_WARN = 6,
    KLOG_LOAD = 7
};

typedef struct {
    uint32_t seq;
    uint32_t step;
    uint16_t tag;
    uint16_t mode;
    uint32_t isect_cnt;
    float    e_tpe;
    float    e_will;
    float    e_gauss;
    float    e_mink;
    float    gnorm;
    float    dt;
    float    ms;
    float    min_sep;
    float    area_err;
    float    total_area;
    uint32_t n_v;
    uint32_t n_f;
} LogEntry;

_Static_assert(sizeof(LogEntry) == 64, "LogEntry must be 64 bytes");

typedef struct {
    float    bmin[4];
    float    bmax[4];
    float    center[4];
    float    area;
    float    radius;
    uint32_t left;
    uint32_t right;
    uint32_t first;
    uint32_t count;
} BvhNode;

_Static_assert(sizeof(BvhNode) == 72, "BvhNode layout");

typedef struct {
    uint32_t mode;
    uint32_t preset;
    uint32_t step;
    uint32_t n_v;
    uint32_t n_f;
    uint32_t bvh_nodes;
    uint32_t csr_nnz;
    uint32_t isect_cnt;
    uint32_t is_4d;
    uint32_t log_head;
    uint32_t log_seq;
    uint32_t has_simd128;
    float    tpe_p;
    float    tpe_theta;
    float    willmore_beta;
    float    gauss_eps;
    float    gauss_w;
    float    mink_w;
    float    area_w;
    float    dt_max;
    float    target_area;
    float    total_area;
    float    e_tpe;
    float    e_will;
    float    e_gauss;
    float    e_mink;
    float    gnorm;
    float    min_sep;
} KleinState;

typedef struct {
    uint32_t version;
    uint32_t state_bytes;
    uint32_t log_entry_bytes;
    uint32_t log_cap;
    uint32_t max_v;
    uint32_t max_f;
    uint32_t off_mode;
    uint32_t off_preset;
    uint32_t off_step;
    uint32_t off_nv;
    uint32_t off_nf;
    uint32_t off_isect;
    uint32_t off_is4d;
    uint32_t off_log_head;
    uint32_t off_log_seq;
    uint32_t off_simd;
    uint32_t off_tpe_p;
    uint32_t off_will_beta;
    uint32_t off_gauss_eps;
    uint32_t off_area_w;
    uint32_t off_dt_max;
    uint32_t off_total_area;
    uint32_t off_e_tpe;
    uint32_t off_e_will;
    uint32_t off_e_gauss;
    uint32_t off_e_mink;
    uint32_t off_gnorm;
    uint32_t off_min_sep;
    uint32_t off_log_seq_f;
    uint32_t off_log_step_f;
    uint32_t off_log_tag_mode;
    uint32_t off_log_isect;
    uint32_t off_log_e_tpe;
    uint32_t off_log_e_will;
    uint32_t off_log_e_gauss;
    uint32_t off_log_e_mink;
    uint32_t off_log_gnorm;
    uint32_t off_log_dt;
    uint32_t off_log_ms;
    uint32_t off_log_min_sep;
    uint32_t off_log_area_err;
    uint32_t off_log_total_area;
    uint32_t off_log_nv;
    uint32_t off_log_nf;
} KleinAbiInfo;

typedef struct KleinCtx KleinCtx;

KEXPORT const KleinAbiInfo *klein_abi_info(void);
KEXPORT size_t    klein_ctx_size(void);
KEXPORT KleinCtx *klein_ctx_create(void);
KEXPORT void      klein_ctx_destroy(KleinCtx *ctx);
KEXPORT KleinCtx *klein_ctx_default(void);
KEXPORT void      klein_ctx_init(KleinCtx *ctx, uint32_t preset, uint32_t nu, uint32_t nv, float noise);
KEXPORT void      klein_ctx_set_mode(KleinCtx *ctx, uint32_t mode);
KEXPORT void      klein_ctx_set_params(KleinCtx *ctx, float tpe_p, float willmore_beta, float gauss_eps,
                                       float area_w, float dt_max);
KEXPORT int32_t   klein_ctx_load_mesh(KleinCtx *ctx, uint32_t n_v, uint32_t n_f, uint32_t is_4d);
KEXPORT void      klein_ctx_update_geom(KleinCtx *ctx);
KEXPORT uint32_t  klein_ctx_bvh_build(KleinCtx *ctx);
KEXPORT void      klein_ctx_bvh_refit(KleinCtx *ctx);
KEXPORT uint32_t  klein_ctx_csr_build(KleinCtx *ctx);
KEXPORT uint32_t  klein_ctx_count_boundary(const KleinCtx *ctx);
KEXPORT void      klein_ctx_h1_matvec(KleinCtx *ctx, const float *in4, float *out4, float lambda);
KEXPORT void      klein_ctx_sobolev_smooth(KleinCtx *ctx, const float *in4, float *out4, float lambda, uint32_t iters);
KEXPORT void      klein_ctx_project_4d(KleinCtx *ctx, float axw, float ayw, float azw, float stereo_w);
KEXPORT float     klein_ctx_eval_tpe(KleinCtx *ctx, int use_bvh, float *min_sep_out);
KEXPORT float     klein_ctx_eval_willmore(KleinCtx *ctx);
KEXPORT float     klein_ctx_eval_gaussian(KleinCtx *ctx, int use_bvh);
KEXPORT float     klein_ctx_eval_minkowski_ex(KleinCtx *ctx, int apply_grad);
KEXPORT float     klein_ctx_eval_area_penalty(KleinCtx *ctx);
KEXPORT void      klein_ctx_step(KleinCtx *ctx, float ms_hint);
KEXPORT void      klein_ctx_log_emit(KleinCtx *ctx, uint16_t tag, float e_tpe, float e_will, float e_gauss,
                                     float e_mink, float gnorm, float dt, float ms, float min_sep);
KEXPORT void      klein_ctx_log_set_ms(KleinCtx *ctx, float ms);
KEXPORT const KleinState *klein_ctx_state(const KleinCtx *ctx);
KEXPORT float    *klein_ctx_pos4(KleinCtx *ctx);
KEXPORT float    *klein_ctx_pos3(KleinCtx *ctx);
KEXPORT float    *klein_ctx_norm3(KleinCtx *ctx);
KEXPORT float    *klein_ctx_grad4(KleinCtx *ctx);
KEXPORT uint32_t *klein_ctx_tri(KleinCtx *ctx);
KEXPORT uint32_t *klein_ctx_tri_flags(KleinCtx *ctx);
KEXPORT const LogEntry *klein_ctx_log(const KleinCtx *ctx);

KEXPORT void     klein_init(uint32_t preset, uint32_t nu, uint32_t nv, float noise);
KEXPORT void     klein_set_mode(uint32_t mode);
KEXPORT void     klein_set_params(float tpe_p, float willmore_beta, float gauss_eps,
                                  float area_w, float dt_max);
KEXPORT int32_t  klein_load_mesh(uint32_t n_v, uint32_t n_f, uint32_t is_4d);
KEXPORT void     klein_update_geom(void);
KEXPORT uint32_t klein_bvh_build(void);
KEXPORT void     klein_bvh_refit(void);
KEXPORT uint32_t klein_csr_build(void);
KEXPORT uint32_t klein_count_boundary(void);
KEXPORT void     klein_h1_matvec(const float *in4, float *out4, float lambda);
KEXPORT void     klein_sobolev_smooth(const float *in4, float *out4, float lambda, uint32_t iters);
KEXPORT void     klein_project_4d(float axw, float ayw, float azw, float stereo_w);
KEXPORT float    klein_eval_tpe(int use_bvh, float *min_sep_out);
KEXPORT float    klein_eval_willmore(void);
KEXPORT float    klein_eval_gaussian(int use_bvh);
KEXPORT float    klein_eval_minkowski(void);
KEXPORT float    klein_eval_minkowski_ex(int apply_grad);
KEXPORT float    klein_eval_area_penalty(void);
KEXPORT void     klein_step(float ms_hint);
KEXPORT void     klein_log_emit(uint16_t tag, float e_tpe, float e_will, float e_gauss,
                                float e_mink, float gnorm, float dt, float ms, float min_sep);
KEXPORT void     klein_log_set_ms(float ms);

KEXPORT uintptr_t klein_ptr_state(void);
KEXPORT uintptr_t klein_ptr_pos4(void);
KEXPORT uintptr_t klein_ptr_pos3(void);
KEXPORT uintptr_t klein_ptr_norm3(void);
KEXPORT uintptr_t klein_ptr_grad4(void);
KEXPORT uintptr_t klein_ptr_tri(void);
KEXPORT uintptr_t klein_ptr_tri_center(void);
KEXPORT uintptr_t klein_ptr_tri_e1(void);
KEXPORT uintptr_t klein_ptr_tri_e2(void);
KEXPORT uintptr_t klein_ptr_tri_area(void);
KEXPORT uintptr_t klein_ptr_tri_flags(void);
KEXPORT uintptr_t klein_ptr_bvh(void);
KEXPORT uintptr_t klein_ptr_csr_row(void);
KEXPORT uintptr_t klein_ptr_csr_col(void);
KEXPORT uintptr_t klein_ptr_log(void);

#endif
