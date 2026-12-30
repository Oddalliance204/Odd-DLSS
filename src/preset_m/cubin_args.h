#pragma once
// Host/device POD argument structs for native D3D12 NVAPI CUBIN Preset M kernels.
#include <cstdint>

namespace bpm {

struct CubinExpFusedArgs {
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

struct CubinExpFinishArgs {
    uint64_t d_exp_sum;
    uint64_t d_exp;
    uint32_t h_ext_exp;
    int32_t  use_auto_exp;
    int32_t  has_ext_exp;
    int32_t  rw, rh;
    float    alpha, exp_scale;
    int32_t  reset;
};

struct CubinEnc0Args {
    uint64_t d_motion_col, d_exp, d_enc0;
    uint64_t d_W, d_b_h2, d_T_tab;
    uint32_t h_col, h_dep, h_mv, h_reduced, h_mhist_prev, h_latent_prev, s_mhist_out, pad0;
    int32_t  rw, rh, fw, fh, dw, dh, mv_w, mv_h;
    uint32_t col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by;
    float    inv_col_w, inv_col_h, inv_dep_w, inv_dep_h, inv_mv_w, inv_mv_h;
    float    inv_dw, inv_dh, inv_rw, inv_rh;
    float    jx, jy, jpx, jpy, sigma1, sigma2, kx, ky, inv_kx, inv_ky, sc_mv;
    float    mv_sx, mv_sy, mv_jit_dx, mv_jit_dy, inv_pre_exp;
    int32_t  reset, frame, depth_inverted, decode_srgb;
};

struct CubinSwinBlockArgs {
    uint64_t x_in, skip_in, x_out;
    int32_t  H, W, ox, oy, nwx, nwy;
    uint64_t gamma1_h2, gamma2_h2, Wqk, Wv, B_h2, Wp, bp_h2, W1, b1_h2, W2, b2_h2;
    uint64_t Wqk_u4, Wv_u4, Wp_u4, W1_u4, W2_u4;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
};

struct CubinSwinBlockU4Args {
    uint64_t x_in, x_out;
    int32_t  H, W, ox, oy, nwx, nwy;
    uint64_t gamma1_h2, gamma2_h2, Wqk_u4, Wv_u4, B_h2, Wp_u4, bp_h2, W1_u4, b1_h2, W2_u4, b2_h2;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
};

struct CubinPatchMergeArgs {
    uint64_t d_in, d_out, d_Wm, d_bm_h2;
    int32_t  H, W;
};

struct CubinSwinExpandU4Args {
    uint64_t x_in, e_out;
    int32_t  H, W, H_out, W_out, ox, oy, nwx, nwy;
    uint64_t gamma1_h2, gamma2_h2, Wqk_u4, Wv_u4, B_h2, Wp_u4, bp_h2, W1_u4, b1_h2, W2_u4, b2_h2, We, be_h2;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
};

struct CubinMergeSwinArgs {
    uint64_t s_in, x_out;
    int32_t  H_in, W_in, H, W, ox, oy, nwx, nwy;
    uint64_t Wm, bm_h2;
    uint64_t gamma1_h2, gamma2_h2, Wqk_u4, Wv_u4, B_h2, Wp_u4, bp_h2, W1_u4, b1_h2, W2_u4, b2_h2;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
};

struct CubinSwinExpandArgs {
    uint64_t x_in, skip_in, e_out;
    int32_t  H, W, H_out, W_out, ox, oy, nwx, nwy;
    uint64_t gamma1_h2, gamma2_h2, Wqk, Wv, B_h2, Wp, bp_h2, W1, b1_h2, W2, b2_h2, We, be_h2;
    uint64_t Wqk_u4, Wv_u4, Wp_u4, W1_u4, W2_u4;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
};

struct CubinDec1Dec0Args {
    uint64_t x_in, skip_in, gamma1_h2, gamma2_h2, Wqk, Wv, B_h2, Wp, bp_h2, W1, b1_h2, W2, b2_h2;
    uint64_t Wqk_u4, Wv_u4, Wp_u4, W1_u4, W2_u4;
    uint64_t W1_fp4, SF1_fp4, W2_fp4, SF2_fp4, gamma2_fp4_h2, inv_s2_fp4;
    uint64_t d_motion_col, out_rf0, d_exp, dec0_W, dec0_b_h2, dec0_tab;
    uint32_t h_col, h_latent_prev, s_latent_out, pad0;
    int32_t  H, W, ox, oy, nwx, nwy, rw, rh, dw, dh;
    uint32_t col_bx, col_by;
    float    inv_col_w, inv_col_h, inv_rw, inv_rh, jx, jy, jpx, jpy, inv_pre_exp;
    int32_t  reset, decode_srgb;
};

struct CubinPostReconArgs {
    uint64_t in_rf0, d_motion_col, disp_out_4b, d_exp;
    uint32_t h_col, h_hist_prev, s_hist_out, s_reduced_out;
    int32_t  rw, rh, dw, dh;
    uint32_t col_bx, col_by;
    float    inv_col_w, inv_col_h, inv_dw, inv_dh, rx, ry, jx, jy, s_param, inv_pre_exp;
    int32_t  reset, decode_srgb;
};

struct CubinOutputFilterArgs {
    uint64_t disp_4b, d_exp;
    uint32_t s_out, out_bx, out_by;
    int32_t  out_fmt_kind;
    int32_t  dw, dh, ow, oh;
    float    pre_exp;
    int32_t  encode_srgb;
    float    w_even[5];
    float    w_odd[5];
    uint32_t h_hist_out, pad0;
};

struct CubinSwinStageU4 {
    int32_t  ox, oy, nwx, nwy;
    uint64_t gamma1_h2, gamma2_h2, Wqk_u4, Wv_u4, B_h2, Wp_u4, bp_h2, W1_u4, b1_h2, W2_u4, b2_h2;
};

struct CubinSwinB14PersistArgs {
    uint64_t buf0, buf1, d_sync;
    int32_t  H, W;
    uint32_t base_sense, pad0;
    CubinSwinStageU4 st[4];
};

struct CubinClearTemporalArgs {
    uint64_t d_exp, d_exp_sum, d_exp_cnt, d_bsync;
    uint32_t s_hist0, s_hist1, s_reduced, s_mhist0, s_mhist1, s_latent0, s_latent1, pad0;
    int32_t  dw, dh, rw, rh;
};

} // namespace bpm
