#pragma once
// Shared __grid_constant__ argument structs between host (nvapi_k_pipeline.h) and SM 12.0 CUBIN (cubin_k_kernels.cu).
#include <cstdint>

namespace bpk {

struct alignas(16) KClearArgs {
    uint64_t d_exp_state; // float[4]: E_cur, E_prev, E_aux, prev_E_cur
    uint64_t d_xs;        // float[4]: kappa, rho, lam, kinv
    uint64_t d_exp_sum;   // float[1]
    uint64_t d_exp_cnt;   // uint32_t[1]
    uint64_t d_L0;        // half[2*H16 * 2*W16]
    uint64_t d_L1;        // half[2*H16 * 2*W16]
    uint64_t d_grid_sync; // uint32_t[4] persistent mid-stage sync counters
    uint32_t s_Hc0;       // RGBA16F surface [W16, H16]
    uint32_t s_Hc1;
    uint32_t s_Hh0;       // RGBA16F surface [Bw, Bh]
    uint32_t s_Hh1;
    uint32_t s_L0;        // R16F surface [2*W16, 2*H16] (0 if buffer mode)
    uint32_t s_L1;
    int W16, H16, Bw, Bh;
};

struct alignas(16) KExpoFusedArgs {
    uint64_t d_exp_sum;   // float[1]
    uint64_t d_exp_cnt;   // uint32_t[1]
    uint64_t d_exp_state; // float[4]
    uint64_t d_xs;        // float[4]: kappa, rho, lam, kinv
    uint32_t h_col;       // game color SRV (point)
    uint32_t h_ext_exp;   // external exposure SRV (point), 0 if none
    int col_bx, col_by;
    int rw, rh;
    float inv_col_w, inv_col_h;
    float inv_pre_exp;
    float exp_scale;
    int is_hdr;
    int use_auto_exp;
    int has_ext_exp;
    int reset;
    int first_frame;
    int pad0;
};

struct alignas(16) KInStageArgs {
    uint64_t d_xs;        // float[4]: kappa, rho, lam, kinv
    uint64_t d_x0;        // half[Bh * Bw * 16]
    uint64_t d_ctap;      // uint2 (half4)[rh * rw]
    uint64_t d_ctapT;     // half[rh * rw]
    uint64_t d_mv_dil;    // float2[rh * rw] pre-dilated low-res MV (0 if unused)
    uint32_t h_col;       // game color SRV (point)
    uint32_t h_dep;       // game depth SRV (point)
    uint32_t h_mv;        // game MV SRV (point)
    uint32_t h_Hc;        // internal Hc SRV (linear!)
    uint32_t h_Hh;        // internal Hh SRV (linear!)
    uint32_t s_ctap;      // internal ctap UAV (RGBA16F, 0 if buffer mode)
    int col_bx, col_by, dep_bx, dep_by, mv_bx, mv_by;
    int W, H, W16, H16, rw, rh, Bw, Bh;
    float inv_col_w, inv_col_h, inv_dep_w, inv_dep_h, inv_mv_w, inv_mv_h;
    float jx, jy, sx, sy, mox, moy;
    float xi_x, xi_y, a_x, a_y, h_x, h_y, g_x, g_y, sp_x, sp_y, mp_x, mp_y;
    int is_hdr, mv_lowres, depth_inverted, reset;
};

struct alignas(16) KStageArgs {
    uint64_t x_in;     // input map: X0 (e0), A/B (e1..e4, m, d4..d0)
    uint64_t x_skip;   // skip map S0..S4 (decoders only)
    uint64_t x_block;  // block output S0..S4 or A/B (0 for d0)
    uint64_t x_merged; // merged output A/B (encoders only)
    uint64_t x_head;   // compact pixel head [2*Bh][2*Bw][4] FP16 (d0 only)
    uint32_t s_Hh_out; // RGBA16F surface [Bw, Bh] (d0 only)
    uint32_t pad0;
    // Weight pointers inside single weights_buf_
    uint64_t w_g1;     // uint32_t (half2)[C/2]
    uint64_t w_g2;     // uint32_t (half2)[C/2]
    uint64_t w_qkv;    // uint4 tiles
    uint64_t w_mix;    // uint4 packed B or M [heads][4][4][32]
    uint64_t w_wo;     // uint4 tiles [C/16][D/16][32]
    uint64_t w_bo;     // uint32_t (half2)[C/2]
    uint64_t w_w1;     // uint4 tiles [4C/16][C/16][32]
    uint64_t w_b1;     // uint32_t (half2)[2C]
    uint64_t w_w2;     // uint4 tiles [4C/16][C/16][32] (kn order!)
    uint64_t w_b2;     // uint32_t (half2)[C/2]
    uint64_t w_wa;     // embed We (e0) or expand Wx (d4..d0) uint4 tiles
    uint64_t w_ba;     // embed be or expand bx half2
    uint64_t w_wz;     // merge Wm (e0..e4) or head Wh (d0) uint4 tiles
    uint64_t w_bz;     // merge bm or head bh half2
    int W, H;          // block level size
    int cw, ch;        // coarse level size (decoders) or merged size (encoders)
    int ox, oy;        // window offset
    int nwx, nwy;      // window grid
};

struct alignas(16) KPersistMidArgs {
    KStageArgs st[7];     // [0]=e2, [1]=e3, [2]=e4, [3]=m, [4]=d4, [5]=d3, [6]=d2
    uint64_t d_grid_sync; // uint32_t[4]: [0]=arrive, [1]=release
    uint32_t sync_base;   // monotonic generation base before this launch
    int run_e2_d2;        // 1 => run all 7 (e2..d2), 0 => run 5 (e3..d3)
};

struct alignas(16) KOutStageArgs {
    uint64_t d_xs;        // float[4]: kappa, rho, lam, kinv
    uint64_t d_head_pix;  // uint32_t[2*Bh * 2*Bw] pre-packed compact pixel head
    uint64_t d_ctap;      // uint2 (half4)[rh * rw]
    uint64_t d_ctapT;     // half[rh * rw]
    uint64_t d_mv_dil;    // float2[rh * rw] pre-dilated low-res MV
    uint64_t d_L_in;      // half[2*H16 * 2*W16]
    uint64_t d_L_out;     // half[2*H16 * 2*W16]
    uint64_t d_table;     // uint4 (half8)[2048] for current filter level
    uint32_t h_dep;       // game depth SRV (point)
    uint32_t h_mv;        // game MV SRV (point)
    uint32_t h_Hc;        // internal Hc SRV (linear!)
    uint32_t s_Hc_out;    // internal Hc_out UAV (RGBA16F)
    uint32_t h_L_in;      // internal L_in SRV (R16F linear, 0 if buffer mode)
    uint32_t s_L_out;     // internal L_out UAV (R16F, 0 if buffer mode)
    uint32_t h_ctap;      // internal ctap SRV (RGBA16F linear, 0 if buffer mode)
    uint32_t s_out;       // game output UAV
    int out_fmt_kind;     // 0=RGBA16F, 1=R11G11B10F, 2=R10G10B10A2, 3=RGBA8, 4=BGRA8, 5=RGBA32F, 6=RGBA16_UNORM
    int dep_bx, dep_by, mv_bx, mv_by, out_bx, out_by;
    int W, H, W16, H16, rw, rh, Bw, Bh;
    float inv_dep_w, inv_dep_h, inv_mv_w, inv_mv_h;
    float invW, invH, rhox, rhoy, rho2x, rho2y;
    float jmx, jmy, spx, spy, mox, moy;
    float invW16, invH16;
    float inv_rw, inv_rh;
    float s_factor;
    uint32_t kux_kvy;     // low16=kux, high16=kvy (FP16 bits)
    int is_hdr, mv_lowres, depth_inverted, reset, encode_srgb, pad0;
};

} // namespace bpk
