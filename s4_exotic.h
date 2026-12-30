#ifndef S4_EXOTIC_H
#define S4_EXOTIC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define S4EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define S4EXPORT
#endif

#define S4_ABI_VERSION  0x00090000u
#define S4_NV           83u
#define S4_NF4          3372u
#define S4_MAX_EDGES    1929u
#define S4_MAX_TOMO_TRIS (S4_NF4 * 8u)
#define S4_MAX_LINK_TRIS 2048u
#define S4_PUNC_TRIS    20u

typedef struct {
    uint32_t lap_type;
    uint32_t dim_mode;
    uint32_t normalize_sphere;
    uint32_t punctured;
    uint32_t color_mode;
    uint32_t link_v;
    uint32_t n_edges;
    uint32_t active_nf4;
    uint32_t tomo_ntris;
    uint32_t link_ntris;
    uint32_t punc_ntris;
    int32_t  chi;
    int32_t  link_chi;
    uint32_t eig_idx[5];
    uint32_t link_f[4];
    float    slice_c;
    float    spec_ms;
    float    tomo_ms;
    float    rot_xw;
    float    rot_yw;
    float    rot_zw;
    float    rot_xv;
    float    rot_wv;
} S4State;

typedef struct {
    uint32_t abi_version;
    uint32_t state_size;
    uint32_t ctx_size;
    uint32_t nv;
    uint32_t nf4;
    uint32_t max_edges;
    uint32_t off_lap_type;
    uint32_t off_dim_mode;
    uint32_t off_normalize_sphere;
    uint32_t off_punctured;
    uint32_t off_color_mode;
    uint32_t off_link_v;
    uint32_t off_n_edges;
    uint32_t off_active_nf4;
    uint32_t off_tomo_ntris;
    uint32_t off_link_ntris;
    uint32_t off_punc_ntris;
    uint32_t off_chi;
    uint32_t off_link_chi;
    uint32_t off_eig_idx;
    uint32_t off_link_f;
    uint32_t off_slice_c;
    uint32_t off_spec_ms;
    uint32_t off_tomo_ms;
} S4AbiInfo;

typedef struct S4Ctx S4Ctx;

S4EXPORT const S4AbiInfo *s4_abi_info(void);
S4EXPORT S4Ctx *s4_ctx_create(void);
S4EXPORT void s4_ctx_destroy(S4Ctx *ctx);
S4EXPORT int s4_ctx_init(S4Ctx *ctx);

S4EXPORT void s4_ctx_set_lap(S4Ctx *ctx, uint32_t lap_type);
S4EXPORT void s4_ctx_set_dim(S4Ctx *ctx, uint32_t dim_mode, uint32_t normalize_sphere);
S4EXPORT int s4_ctx_set_eigs(S4Ctx *ctx, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4);
S4EXPORT void s4_ctx_set_puncture(S4Ctx *ctx, uint32_t punctured);
S4EXPORT void s4_ctx_set_color_mode(S4Ctx *ctx, uint32_t color_mode);
S4EXPORT void s4_ctx_set_rotation(S4Ctx *ctx, float xw, float yw, float zw, float xv, float wv);
S4EXPORT uint32_t s4_ctx_slice(S4Ctx *ctx, float c);
S4EXPORT int s4_ctx_build_link(S4Ctx *ctx, uint32_t v);

S4EXPORT void s4_ctx_combinatorics(const S4Ctx *ctx, uint32_t punctured,
                                   uint32_t out_f[5], int32_t *out_chi,
                                   uint32_t *out_bnd_tets, uint32_t *out_non_manifold_tets);
S4EXPORT int s4_ctx_link_stats(const S4Ctx *ctx, uint32_t v, uint32_t punctured,
                               uint32_t out_f[4], int32_t *out_chi,
                               uint32_t *out_non_manifold_tris);

S4EXPORT const S4State *s4_ctx_state(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_pos3(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_vattr(const S4Ctx *ctx);
S4EXPORT const uint16_t *s4_ctx_edges(const S4Ctx *ctx);
S4EXPORT const uint8_t *s4_ctx_deg(const S4Ctx *ctx);
S4EXPORT const uint8_t *s4_ctx_is_punc(const S4Ctx *ctx);
S4EXPORT const double *s4_ctx_eigvals(const S4Ctx *ctx, uint32_t lap_type);
S4EXPORT const double *s4_ctx_eigvecs(const S4Ctx *ctx, uint32_t lap_type);
S4EXPORT const float *s4_ctx_eigvals_f32(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_tomo_pos(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_tomo_nrm(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_tomo_attr(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_tomo_punc(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_link_pos(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_link_nrm(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_link_attr(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_link_punc(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_punc_pos(const S4Ctx *ctx);
S4EXPORT const float *s4_ctx_punc_nrm(const S4Ctx *ctx);

S4EXPORT int s4_init(void);
S4EXPORT void s4_set_lap(uint32_t lap_type);
S4EXPORT void s4_set_dim(uint32_t dim_mode, uint32_t normalize_sphere);
S4EXPORT int s4_set_eigs(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4);
S4EXPORT void s4_set_puncture(uint32_t punctured);
S4EXPORT void s4_set_color_mode(uint32_t color_mode);
S4EXPORT void s4_set_rotation(float xw, float yw, float zw, float xv, float wv);
S4EXPORT uint32_t s4_slice(float c);
S4EXPORT int s4_build_link(uint32_t v);
S4EXPORT const S4State *s4_state_ptr(void);
S4EXPORT const float *s4_pos3_ptr(void);
S4EXPORT const float *s4_vattr_ptr(void);
S4EXPORT const uint16_t *s4_edges_ptr(void);
S4EXPORT const uint8_t *s4_deg_ptr(void);
S4EXPORT const uint8_t *s4_is_punc_ptr(void);
S4EXPORT const float *s4_eigvals_f32_ptr(void);
S4EXPORT const float *s4_tomo_pos_ptr(void);
S4EXPORT const float *s4_tomo_nrm_ptr(void);
S4EXPORT const float *s4_tomo_attr_ptr(void);
S4EXPORT const float *s4_tomo_punc_ptr(void);
S4EXPORT const float *s4_link_pos_ptr(void);
S4EXPORT const float *s4_link_nrm_ptr(void);
S4EXPORT const float *s4_link_attr_ptr(void);
S4EXPORT const float *s4_link_punc_ptr(void);
S4EXPORT const float *s4_punc_pos_ptr(void);
S4EXPORT const float *s4_punc_nrm_ptr(void);

#endif
