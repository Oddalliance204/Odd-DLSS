#pragma once
// POD parameter structs passed to NVAPI D3D12/D3D11 CUBIN kernels for DLSS 4.5 Preset L.
// All GPU buffer pointers are raw uint64_t virtual addresses (ID3D12Resource::GetGPUVirtualAddress / NvAPI_D3D11_GetResourceGPUVirtualAddress).
// All D3D texture/surface handles are uint32_t NVAPI texture/surface handles (TIC | (TSC << 20)).
#include <cstdint>

namespace bpl {

struct alignas(8) CubinClearTemporalArgsL {
    uint64_t d_exp;
    uint64_t d_exp_sum;
    uint64_t d_exp_cnt;
    uint32_t s_hist0;
    uint32_t s_hist1;
    uint32_t s_reduced;
    uint32_t s_mhist0;
    uint32_t s_mhist1;
    uint32_t s_latent0;
    uint32_t s_latent1;
    int32_t  dw, dh, rw, rh;
    uint32_t pad0;
};

struct alignas(8) CubinExpFusedArgsL {
    uint64_t d_exp_sum;
    uint64_t d_exp_cnt;
    uint64_t d_exp;
    uint32_t h_col;
    uint32_t col_bx, col_by;
    int32_t  rw, rh;
    float    inv_col_w, inv_col_h;
    float    inv_pre_exp;
    float    alpha;
    int32_t  reset;
};

struct alignas(8) CubinExpFinishArgsL {
    uint64_t d_exp_sum;
    uint64_t d_exp;
    uint32_t h_ext_exp;
    int32_t  use_auto_exp;
    int32_t  has_ext_exp;
    int32_t  rw, rh;
    float    alpha;
    float    exp_scale;
    int32_t  reset;
};

// Fused Preset L enc0: 3x3 depth/MV dilation + 20-ch dither + stem1 (20->32 ReLU_FP8)
//                    + stem2 (32->32 FP16) + enc0_swin (C=32, H=2, M=128) -> skip0 FP8!
struct alignas(8) CubinEnc0StemSwinArgsL {
    uint64_t d_motion_col;   // [rh, rw] uint4: {m_near_h2, enc_col_11_11_10, m_far_h2, m_center_h2}
    uint64_t d_exp;          // [2] float: {e_cur, e_prev}
    uint64_t d_skip0;        // [fh, fw, 32] uint8 FP8 output
    uint64_t stem1_W_u4;     // [2][32] uint4
    uint64_t stem1_b_u4;     // [4] uint4
    uint64_t stem2_W_u4;     // [2][32] uint4
    uint64_t stem2_b_u4;     // [4] uint4
    uint64_t d_T_tab;        // [8*16*16] uint8
    // enc0_swin (C=32, H=2, M=128)
    uint64_t gamma1_h2;      // [4] uint4
    uint64_t gamma2_h2;      // [4] uint4
    uint64_t Wqk_u4;         // [2][2][32] uint4
    uint64_t Wv_u4;          // [2][2][32] uint4
    uint64_t B_h2;           // [2][2][32] uint2
    uint64_t Wp_u4;          // [2][2][32] uint4
    uint64_t bp_h2;          // [4] uint4
    uint64_t W1_u4;          // [4][2][32] uint4
    uint64_t b1_h2;          // [4*4] uint4
    uint64_t W2_u4;          // [4][2][32] uint4
    uint64_t b2_h2;          // [4] uint4

    uint32_t h_col;
    uint32_t h_dep;
    uint32_t h_mv;
    uint32_t h_reduced;
    uint32_t h_mhist_prev;
    uint32_t h_latent_prev;
    uint32_t s_mhist_out;
    int32_t  rw, rh, fw, fh, dw, dh, mv_w, mv_h;
    int32_t  ox, oy, nwx, nwy;
    uint32_t col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by;
    float    inv_col_w, inv_col_h;
    float    inv_dep_w, inv_dep_h;
    float    inv_mv_w,  inv_mv_h;
    float    inv_dw, inv_dh, inv_rw, inv_rh;
    float    jx, jy, jpx, jpy;
    float    sigma1, sigma2;
    float    kx, ky, inv_kx, inv_ky, sc_mv;
    float    mv_sx, mv_sy, mv_jit_dx, mv_jit_dy;
    float    inv_pre_exp;
    int32_t  reset, frame, depth_inverted, decode_srgb;
};

struct alignas(8) CubinMergeSwinArgsL {
    uint64_t s_in;
    uint64_t x_out;
    uint64_t Wm;
    uint64_t bm_h2;
    uint64_t gamma1_h2;
    uint64_t gamma2_h2;
    uint64_t Wqk_u4;
    uint64_t Wv_u4;
    uint64_t B_h2;
    uint64_t Wp_u4;
    uint64_t bp_h2;
    uint64_t W1_u4;
    uint64_t b1_h2;
    uint64_t W2_u4;
    uint64_t b2_h2;
    int32_t  H_in, W_in, H, W, ox, oy, nwx, nwy;
};

struct alignas(8) CubinSwinBlockU4ArgsL {
    uint64_t x_in;
    uint64_t x_out;
    uint64_t gamma1_h2;
    uint64_t gamma2_h2;
    uint64_t Wqk_u4;
    uint64_t Wv_u4;
    uint64_t B_h2;
    uint64_t Wp_u4;
    uint64_t bp_h2;
    uint64_t W1_u4;
    uint64_t b1_h2;
    uint64_t W2_u4;
    uint64_t b2_h2;
    int32_t  H, W, ox, oy, nwx, nwy;
};

struct alignas(8) CubinSwinExpandArgsL {
    uint64_t x_in;
    uint64_t skip_in;   // 0 if no skip (b5+expand2)
    uint64_t e_out;
    uint64_t gamma1_h2;
    uint64_t gamma2_h2;
    uint64_t Wqk_u4;
    uint64_t Wv_u4;
    uint64_t B_h2;
    uint64_t Wp_u4;
    uint64_t bp_h2;
    uint64_t W1_u4;
    uint64_t b1_h2;
    uint64_t W2_u4;
    uint64_t b2_h2;
    uint64_t We;
    uint64_t be_h2;
    int32_t  H, W, H_out, W_out, ox, oy, nwx, nwy;
};

// Fused Preset L dec0: expand0 (64->32) + dec0_swin (C=32, H=2, M=128, HAS_SKIP) + direct 13-ch decode
//                      -> compact 16B RenderFeat (out_rf0) + RGBA8SN s_latent_out!
struct alignas(8) CubinDec0DecodeArgsL {
    uint64_t x_in;          // d_dec1_out [fh/2, fw/2, 64] FP8
    uint64_t skip_in;       // d_skip0 [fh, fw, 32] FP8
    uint64_t We;            // expand0 weights (4 * 2 * 2 * 32 uint4)
    uint64_t be_h2;         // expand0 bias (4 * 4 uint4)
    uint64_t out_rf0;       // [rh, rw] uint4 compact 16B RenderFeat
    uint64_t gamma1_h2;
    uint64_t gamma2_h2;
    uint64_t Wqk_u4;
    uint64_t Wv_u4;
    uint64_t B_h2;
    uint64_t Wp_u4;
    uint64_t bp_h2;
    uint64_t W1_u4;
    uint64_t b1_h2;
    uint64_t W2_u4;
    uint64_t b2_h2;
    uint32_t s_latent_out;
    float    dec0_S;
    float    dec0_T;
    int32_t  H, W, ox, oy, nwx, nwy;
    int32_t  rw, rh;
    uint32_t pad0;
};

struct alignas(8) CubinPostReconArgsL {
    uint64_t in_rf0;
    uint64_t d_motion_col;
    uint64_t disp_out_4b;
    uint64_t d_exp;
    uint32_t h_col;
    uint32_t h_hist_prev;
    uint32_t s_hist_out;
    uint32_t s_reduced_out;
    int32_t  rw, rh, dw, dh;
    uint32_t col_bx, col_by;
    float    inv_col_w, inv_col_h;
    float    inv_dw, inv_dh;
    float    rx, ry;
    float    jx, jy;
    float    s_param;
    float    inv_pre_exp;
    int32_t  reset;
    int32_t  decode_srgb;
};

struct alignas(8) CubinOutputFilterArgsL {
    uint64_t disp_4b;
    uint64_t d_exp;
    uint32_t s_out;
    uint32_t out_bx, out_by;
    int32_t  out_fmt_kind;
    int32_t  dw, dh, ow, oh;
    float    pre_exp;
    int32_t  encode_srgb;
    float    w_even[5];
    float    w_odd[5];
    uint32_t h_hist_out;
    uint32_t pad0;
};

} // namespace bpl
