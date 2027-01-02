// Blackwell SM 12.0 Pure-CUDA FP8 Preset L CUBIN Kernels (NVAPI Native D3D12 + D3D11 Path).
// Compiled to PTX -> patched with `.target sm_120, texmode_independent` -> ptxas -arch=sm_120 -v.
// Zero register spills target on EVERY kernel.
// Every texture read uses explicit 2-handle (TIC, TSC) PTX tex.2d matching NvAPI_D3D12/11_GetCudaTextureObject.
#include "cubin_args_l.h"
#include "ptx_sm120.cuh"

#include <cuda_fp16.h>
#include <cstdint>

#ifndef BPL_APPROX_MODE
#define BPL_APPROX_MODE 0
#endif
#ifndef BPL_POST_SPLAT_MODE
// 0 = exact 4x4 (16-tap) Gaussian, 1 = 3x3 (9-tap), 2 = 2x2 (4-tap), 3 = 12-tap octagonal (4x4 minus 4 far corners)
#define BPL_POST_SPLAT_MODE 0
#endif
#ifndef BPL_TANH_GELU
#define BPL_TANH_GELU 0
#endif
#ifndef BPL_POST_1TAP
#define BPL_POST_1TAP 0
#endif
#ifndef BPL_POST_SKIP_H2
#define BPL_POST_SKIP_H2 0
#endif
#ifndef BPL_SKIP_DISP4B
#define BPL_SKIP_DISP4B 0
#endif
#ifndef BPL_OUT_TEX_MODE
#define BPL_OUT_TEX_MODE 0
#endif

namespace bpl_cubin {

using namespace bpl;

// =============================================================================
// 1. SM 12.0 texmode_independent, Subwarp, FP16x2 & Packing Helpers
// =============================================================================
#ifdef BPL_CUDA_PROF_TEX
__constant__ cudaTextureObject_t g_bpl_prof_tex[16];
__device__ __forceinline__ float4 d3d_tex2d(uint32_t h_nvapi, float u, float v) {
    return tex2D<float4>(g_bpl_prof_tex[h_nvapi & 15u], u, v);
}
#else
__device__ __forceinline__ float4 d3d_tex2d(uint32_t h_nvapi, float u, float v) {
    uint64_t tic = uint64_t(h_nvapi & 0xFFFFFu);
    uint64_t tsc = uint64_t(h_nvapi >> 20);
    float r, g, b, a;
    asm volatile(
        "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, %5, {%6, %7}];\n"
        : "=f"(r), "=f"(g), "=f"(b), "=f"(a)
        : "l"(tic), "l"(tsc), "f"(u), "f"(v));
    return make_float4(r, g, b, a);
}
#endif

__device__ __forceinline__ int mirror_dev(int x, int n) {
    if (x < 0) return -x;
    if (x >= n) return 2 * n - 2 - x;
    return x;
}

__device__ __forceinline__ int reflect_dev(int p, int n) {
    p = abs(p);
    if (p >= n) p = 2 * n - p - 2;
    return max(0, min(p, n - 1));
}

__device__ __forceinline__ float subwarp4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, __half2 b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hr = __hmul2(ha, b);
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t hmul2_g_u32(uint32_t a, __half2 inv, uint32_t g_u32) {
    __half2 ha = *reinterpret_cast<const __half2*>(&a);
    __half2 hg = *reinterpret_cast<const __half2*>(&g_u32);
    __half2 hr = __hmul2(__hmul2(ha, inv), hg);
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ float add_f16x2_sq_f32(float acc, uint32_t u) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    return fmaf(f.y, f.y, fmaf(f.x, f.x, acc));
}

__device__ __forceinline__ __half2 add_f16x2_sq_h2(__half2 acc, uint32_t u) {
    __half2 h = *reinterpret_cast<const __half2*>(&u);
    return __hfma2(h, h, acc);
}

__device__ __forceinline__ float h2_sum_f32(__half2 s) {
    float2 f = __half22float2(s);
    return f.x + f.y;
}

__device__ __forceinline__ float srgb_to_lin(float c) {
    c = fmaxf(c, 0.0f);
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : __powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

__device__ __forceinline__ float lin_to_srgb(float c) {
    c = fmaxf(c, 0.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * __powf(c, 1.0f / 2.4f) - 0.055f);
}

__device__ __forceinline__ float sanitize_pos(float v) {
    if (isnan(v) || v <= 0.0f) return 0.0f;
    return fminf(v, 65504.0f);
}

template <bool kDecodeSrgb>
__device__ __forceinline__ float3 read_game_color_t(
    uint32_t h_col, int gx, int gy, float inv_w, float inv_h, float inv_pre_exp)
{
    float4 c = d3d_tex2d(h_col, (float(gx) + 0.5f) * inv_w, (float(gy) + 0.5f) * inv_h);
    if constexpr (kDecodeSrgb) {
        c.x = srgb_to_lin(c.x);
        c.y = srgb_to_lin(c.y);
        c.z = srgb_to_lin(c.z);
    }
    return make_float3(sanitize_pos(c.x * inv_pre_exp), sanitize_pos(c.y * inv_pre_exp), sanitize_pos(c.z * inv_pre_exp));
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float enc_log10(float v) {
    constexpr float K = 0.36f * 0.3010299956639812f;
    float arg = fmaxf(1.0f + 100.0f * v, 1e-4f);
    return K * __log2f(arg);
}

__device__ __forceinline__ float enc_color_in(float c, float e) {
    if (isnan(c) || c <= 0.0f) return 0.0f;
    float ec = e * fminf(c, 65504.0f);
    return enc_log10(fminf(ec, 32752.0f));
}

__device__ __forceinline__ float dec_100_fast(float q) {
    constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
    return ex2_approx_f32(fminf(fmaxf(q, 1e-4f), 3.0f) * INV_K);
}

__device__ __forceinline__ uint32_t pack_r10_from_100(float r100, float g100, float b100) {
    constexpr float K_R10 = (0.36f * 0.3010299956639812f) / 2.45f;
    uint32_t ir = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(r100, 1e-4f))) * 1023.0f);
    uint32_t ig = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(g100, 1e-4f))) * 1023.0f);
    uint32_t ib = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(b100, 1e-4f))) * 1023.0f);
    return ir | (ig << 10) | (ib << 20);
}

__device__ __forceinline__ uint32_t pack_e_11_11_10(float r, float g, float b) {
    constexpr float S11 = 2047.0f / 2.45f;
    constexpr float S10 = 1023.0f / 2.45f;
    uint32_t ir = uint32_t(rintf(fminf(fmaxf(r, 0.0f), 2.45f) * S11));
    uint32_t ig = uint32_t(rintf(fminf(fmaxf(g, 0.0f), 2.45f) * S11));
    uint32_t ib = uint32_t(rintf(fminf(fmaxf(b, 0.0f), 2.45f) * S10));
    return (ir & 0x7FFu) | ((ig & 0x7FFu) << 11) | ((ib & 0x3FFu) << 22);
}

__device__ __forceinline__ float3 unpack_disp_11_11_10(uint32_t p) {
    constexpr float I11 = 2.45f / 2047.0f;
    constexpr float I10 = 2.45f / 1023.0f;
    return make_float3(float(p & 0x7FFu) * I11, float((p >> 11) & 0x7FFu) * I11, float((p >> 22) & 0x3FFu) * I10);
}

__device__ __forceinline__ uint32_t pack_f11(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 65024.0f) return (30u << 6) | 63u;
    uint32_t f = __float_as_uint(v);
    int exp = int((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -6) return 0u;
        uint32_t m = (0x800000u | man) >> (17 + (1 - exp));
        return m & 0x3Fu;
    }
    uint32_t round_m = (man + (1u << 16)) >> 17;
    if (round_m >= 64u) { round_m = 0u; exp += 1; }
    if (exp >= 31) return (30u << 6) | 63u;
    return (uint32_t(exp) << 6) | (round_m & 0x3Fu);
}

__device__ __forceinline__ uint32_t pack_f10(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 64512.0f) return (30u << 5) | 31u;
    uint32_t f = __float_as_uint(v);
    int exp = int((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = f & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -5) return 0u;
        uint32_t m = (0x800000u | man) >> (18 + (1 - exp));
        return m & 0x1Fu;
    }
    uint32_t round_m = (man + (1u << 17)) >> 18;
    if (round_m >= 32u) { round_m = 0u; exp += 1; }
    if (exp >= 31) return (30u << 5) | 31u;
    return (uint32_t(exp) << 5) | (round_m & 0x1Fu);
}

__device__ __forceinline__ uint32_t swin_gelu_h2(uint32_t h) {
    return gelu_q7_h2(h);
}

struct Catmull5TC {
    float x0, x12, x3;
    float y0, y12, y3;
    __half2 fxy, sxy;
};

__device__ __forceinline__ Catmull5TC catmull5_tc(float inv_dw, float inv_dh, float qx, float qy) {
    float tx = qx - 0.5f, ty = qy - 0.5f;
    float ix0 = floorf(tx), iy0 = floorf(ty);
    float fx = tx - ix0, fy = ty - iy0;
    __half2 fxy = __floats2half2_rn(fx, fy);
    const __half2 h_one  = __float2half2_rn(1.0f);
    const __half2 h_half = __float2half2_rn(0.5f);
    __half2 sxy = __hmul2(h_half, __hmul2(fxy, __hsub2(h_one, fxy)));
    __half2 w2xy = __hmul2(fxy, __hfma2(fxy, __hfma2(__float2half2_rn(-1.5f), fxy, __float2half2_rn(2.0f)), h_half));
    __half2 inv12xy = __hfma2(sxy, __hfma2(sxy, __hsub2(h_one, sxy), __float2half2_rn(-1.0f)), h_one);
    float2 off = __half22float2(__hmul2(w2xy, inv12xy));

    Catmull5TC tc;
    tc.x0  = (ix0 - 0.5f) * inv_dw;
    tc.x12 = fmaf(off.x + 1.0f, inv_dw, tc.x0);
    tc.x3  = fmaf(3.0f, inv_dw, tc.x0);
    tc.y0  = (iy0 - 0.5f) * inv_dh;
    tc.y12 = fmaf(off.y + 1.0f, inv_dh, tc.y0);
    tc.y3  = fmaf(3.0f, inv_dh, tc.y0);
    tc.fxy = fxy;
    tc.sxy = sxy;
    return tc;
}

__device__ __forceinline__ float3 catmull5_eval_log2(
    __half2 fxy, __half2 sxy, float4 c_top, float4 c_lft, float4 c_ctr, float4 c_rgt, float4 c_bot)
{
    constexpr float K_R10_TO_LOG2 = 2.45f / (0.36f * 0.3010299956639812f);
    const __half2 h_one = __float2half2_rn(1.0f);
    __half2 omfxy = __hsub2(h_one, fxy);
    __half2 w12xy = __hadd2(h_one, sxy);
    __half2 w12_yx = __lowhigh2highlow(w12xy);
    __half2 msw = __hneg2(__hmul2(sxy, w12_yx));
    __half2 w_lr_h = __hmul2(__low2half2(msw),  __halves2half2(__low2half(omfxy),  __low2half(fxy)));
    __half2 w_tb_h = __hmul2(__high2half2(msw), __halves2half2(__high2half(omfxy), __high2half(fxy)));
    float2 w_lr = __half22float2(w_lr_h);
    float2 w_tb = __half22float2(w_tb_h);
    float2 w12  = __half22float2(w12xy);
    float2 s    = __half22float2(sxy);
    float w_ctr = w12.x * w12.y;
    float sxsy  = s.x * s.y;
    float inv   = K_R10_TO_LOG2 * fmaf(sxsy, sxsy + 1.0f, 1.0f);
    return make_float3(
        fmaf(w_tb.x, c_top.x, fmaf(w_lr.x, c_lft.x, fmaf(w_ctr, c_ctr.x, fmaf(w_lr.y, c_rgt.x, w_tb.y * c_bot.x)))) * inv,
        fmaf(w_tb.x, c_top.y, fmaf(w_lr.x, c_lft.y, fmaf(w_ctr, c_ctr.y, fmaf(w_lr.y, c_rgt.y, w_tb.y * c_bot.y)))) * inv,
        fmaf(w_tb.x, c_top.z, fmaf(w_lr.x, c_lft.z, fmaf(w_ctr, c_ctr.z, fmaf(w_lr.y, c_rgt.z, w_tb.y * c_bot.z)))) * inv);
}

// Interleaved A/B Softmax using hardware MUFU ex2.approx.f16x2 (offloads idle XU pipe!)
__device__ __forceinline__ void compute_att_pair_ex2(
    uint2 B0h, uint2 B1h,
    uint32_t uA0, uint32_t uA1, uint32_t uA2, uint32_t uA3,
    uint32_t uB0, uint32_t uB1, uint32_t uB2, uint32_t uB3,
    uint32_t& attA0, uint32_t& attA1, uint32_t& attA2, uint32_t& attA3,
    uint32_t& attB0, uint32_t& attB1, uint32_t& attB2, uint32_t& attB3)
{
    uint32_t sA00, sA01, sA10, sA11, sB00, sB01, sB10, sB11;
    mma_m16n8k32_f16_e4m3(sA00, sA01, uA0, uA1, uA2, uA3, uA0, uA2, B0h.x, B0h.y);
    mma_m16n8k32_f16_e4m3(sB00, sB01, uB0, uB1, uB2, uB3, uB0, uB2, B0h.x, B0h.y);
    mma_m16n8k32_f16_e4m3(sA10, sA11, uA0, uA1, uA2, uA3, uA1, uA3, B1h.x, B1h.y);
    mma_m16n8k32_f16_e4m3(sB10, sB11, uB0, uB1, uB2, uB3, uB1, uB3, B1h.x, B1h.y);

    uint32_t eA00_u = softmax_q7_exp_h2(sA00), eA01_u = softmax_q7_exp_h2(sA10);
    uint32_t eB00_u = softmax_q7_exp_h2(sB00), eB01_u = softmax_q7_exp_h2(sB10);
    uint32_t eA10_u = softmax_q7_exp_h2(sA01), eA11_u = softmax_q7_exp_h2(sA11);
    uint32_t eB10_u = softmax_q7_exp_h2(sB01), eB11_u = softmax_q7_exp_h2(sB11);

    __half2 eA00 = *reinterpret_cast<__half2*>(&eA00_u), eA01 = *reinterpret_cast<__half2*>(&eA01_u);
    __half2 eA10 = *reinterpret_cast<__half2*>(&eA10_u), eA11 = *reinterpret_cast<__half2*>(&eA11_u);
    __half2 eB00 = *reinterpret_cast<__half2*>(&eB00_u), eB01 = *reinterpret_cast<__half2*>(&eB01_u);
    __half2 eB10 = *reinterpret_cast<__half2*>(&eB10_u), eB11 = *reinterpret_cast<__half2*>(&eB11_u);

    __half2 sA0 = __hadd2(eA00, eA01), sB0 = __hadd2(eB00, eB01);
    __half2 sA1 = __hadd2(eA10, eA11), sB1 = __hadd2(eB10, eB11);
    sA0 = __hadd2(sA0, __shfl_xor_sync(0xFFFFFFFFu, sA0, 1));
    sB0 = __hadd2(sB0, __shfl_xor_sync(0xFFFFFFFFu, sB0, 1));
    sA1 = __hadd2(sA1, __shfl_xor_sync(0xFFFFFFFFu, sA1, 1));
    sB1 = __hadd2(sB1, __shfl_xor_sync(0xFFFFFFFFu, sB1, 1));
    sA0 = __hadd2(sA0, __shfl_xor_sync(0xFFFFFFFFu, sA0, 2));
    sB0 = __hadd2(sB0, __shfl_xor_sync(0xFFFFFFFFu, sB0, 2));
    sA1 = __hadd2(sA1, __shfl_xor_sync(0xFFFFFFFFu, sA1, 2));
    sB1 = __hadd2(sB1, __shfl_xor_sync(0xFFFFFFFFu, sB1, 2));

    float rA0, rA1, rB0, rB1;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rA0) : "f"(fmaxf(__half2float(__hadd(__low2half(sA0), __high2half(sA0))), 1e-6f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rB0) : "f"(fmaxf(__half2float(__hadd(__low2half(sB0), __high2half(sB0))), 1e-6f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rA1) : "f"(fmaxf(__half2float(__hadd(__low2half(sA1), __high2half(sA1))), 1e-6f)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rB1) : "f"(fmaxf(__half2float(__hadd(__low2half(sB1), __high2half(sB1))), 1e-6f)));

    __half2 wA0 = __float2half2_rn(rA0), wA1 = __float2half2_rn(rA1);
    __half2 wB0 = __float2half2_rn(rB0), wB1 = __float2half2_rn(rB1);
    __half2 aA0 = __hmul2(eA00, wA0), aA2 = __hmul2(eA01, wA0), aA1 = __hmul2(eA10, wA1), aA3 = __hmul2(eA11, wA1);
    __half2 aB0 = __hmul2(eB00, wB0), aB2 = __hmul2(eB01, wB0), aB1 = __hmul2(eB10, wB1), aB3 = __hmul2(eB11, wB1);
    attA0 = *reinterpret_cast<uint32_t*>(&aA0); attA1 = *reinterpret_cast<uint32_t*>(&aA1);
    attA2 = *reinterpret_cast<uint32_t*>(&aA2); attA3 = *reinterpret_cast<uint32_t*>(&aA3);
    attB0 = *reinterpret_cast<uint32_t*>(&aB0); attB1 = *reinterpret_cast<uint32_t*>(&aB1);
    attB2 = *reinterpret_cast<uint32_t*>(&aB2); attB3 = *reinterpret_cast<uint32_t*>(&aB3);
}

// =============================================================================
// SM 12.0 Hardware movmatrix Attention Helper (WPW=2, u4 weights)
//   - Variant A: aB in SMEM (C=64, 96, 128)
//   - Variant B: aB in registers (C=32 -> KB=1, 0 SMEM!)
// =============================================================================
template <int KB, int NT>
__device__ __forceinline__ void swin_attn_movm_wpw2_u4(
    int hd,
    const uint4* Wqk_u4, const uint4* Wv_u4, const uint2* B_h2, const uint4* Wp_u4,
    const uint4 aA[KB], const uint4 smem_aB[KB][32],
    uint32_t x1A[NT][2], uint32_t x1B[NT][2],
    int lane)
{
    const uint4* wq_hd = Wqk_u4 + size_t(hd) * KB * 2 * 32;
    const uint4* wv_hd = Wv_u4  + size_t(hd) * KB * 2 * 32;
    const uint2* Bh_hd = B_h2   + size_t(hd) * 2 * 32;
    const uint4* wp_hd = Wp_u4  + size_t(hd) * (NT / 2) * 32;

    uint32_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
    {
        uint32_t hA0[4] = {}, hA1[4] = {}, hB0[4] = {}, hB1[4] = {};
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 b01 = __ldg(&wq_hd[(kb * 2 + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
            mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
            mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
            mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
            uint4 b23 = __ldg(&wq_hd[(kb * 2 + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
            mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
            mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
            mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
        }
        uA0 = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]); uA1 = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
        uA2 = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]); uA3 = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
        uB0 = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]); uB1 = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
        uB2 = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]); uB3 = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
    }

    uint2 B0h = __ldg(&Bh_hd[lane]), B1h = __ldg(&Bh_hd[32 + lane]);
    uint32_t attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3;
    compute_att_pair_ex2(B0h, B1h, uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3,
                         attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3);

    uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
        uint32_t vA0[2] = {}, vA1[2] = {}, vB0[2] = {}, vB1[2] = {};
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 bv = __ldg(&wv_hd[(kb * 2 + np) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(vA0[0], vA1[0], aa.x, aa.y, aa.z, aa.w, bv.x, bv.y, vA0[0], vA1[0]);
            mma_m16n8k32_f16_e4m3(vB0[0], vB1[0], ab.x, ab.y, ab.z, ab.w, bv.x, bv.y, vB0[0], vB1[0]);
            mma_m16n8k32_f16_e4m3(vA0[1], vA1[1], aa.x, aa.y, aa.z, aa.w, bv.z, bv.w, vA0[1], vA1[1]);
            mma_m16n8k32_f16_e4m3(vB0[1], vB1[1], ab.x, ab.y, ab.z, ab.w, bv.z, bv.w, vB0[1], vB1[1]);
        }
        uint32_t vb0A0 = movmatrix_m8n8_trans_b16(vA0[0]), vb1A0 = movmatrix_m8n8_trans_b16(vA1[0]);
        uint32_t vb0B0 = movmatrix_m8n8_trans_b16(vB0[0]), vb1B0 = movmatrix_m8n8_trans_b16(vB1[0]);
        uint32_t vb0A1 = movmatrix_m8n8_trans_b16(vA0[1]), vb1A1 = movmatrix_m8n8_trans_b16(vA1[1]);
        uint32_t vb0B1 = movmatrix_m8n8_trans_b16(vB0[1]), vb1B1 = movmatrix_m8n8_trans_b16(vB1[1]);
        uint32_t hA00 = 0, hA10 = 0, hB00 = 0, hB10 = 0, hA01 = 0, hA11 = 0, hB01 = 0, hB11 = 0;
        mma_m16n8k16_f16_f16(hA00, hA10, attA0, attA1, attA2, attA3, vb0A0, vb1A0, 0u, 0u);
        mma_m16n8k16_f16_f16(hB00, hB10, attB0, attB1, attB2, attB3, vb0B0, vb1B0, 0u, 0u);
        mma_m16n8k16_f16_f16(hA01, hA11, attA0, attA1, attA2, attA3, vb0A1, vb1A1, 0u, 0u);
        mma_m16n8k16_f16_f16(hB01, hB11, attB0, attB1, attB2, attB3, vb0B1, vb1B1, 0u, 0u);
        if (np == 0) {
            oA0 = cvt_f16x4_to_e4m3x4(hA00, hA01); oA1 = cvt_f16x4_to_e4m3x4(hA10, hA11);
            oB0 = cvt_f16x4_to_e4m3x4(hB00, hB01); oB1 = cvt_f16x4_to_e4m3x4(hB10, hB11);
        } else {
            oA2 = cvt_f16x4_to_e4m3x4(hA00, hA01); oA3 = cvt_f16x4_to_e4m3x4(hA10, hA11);
            oB2 = cvt_f16x4_to_e4m3x4(hB00, hB01); oB3 = cvt_f16x4_to_e4m3x4(hB10, hB11);
        }
    }

    #pragma unroll
    for (int np = 0; np < NT / 2; ++np) {
        uint4 b = __ldg(&wp_hd[np * 32 + lane]);
        mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
        mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
        mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], oA0, oA1, oA2, oA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
        mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], oB0, oB1, oB2, oB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
    }
}

// Register-only C=32 (KB=1, NT=4) movmatrix attention for enc0_swin & dec0_swin (0 SMEM!)
__device__ __forceinline__ void swin_attn_movm_wpw2_c32_u4(
    int hd,
    const uint4* Wqk_u4, const uint4* Wv_u4, const uint2* B_h2, const uint4* Wp_u4,
    uint4 aa, uint4 ab,
    uint32_t x1A[4][2], uint32_t x1B[4][2],
    int lane)
{
    const uint4* wq_hd = Wqk_u4 + size_t(hd) * 2 * 32;
    const uint4* wv_hd = Wv_u4  + size_t(hd) * 2 * 32;
    const uint2* Bh_hd = B_h2   + size_t(hd) * 2 * 32;
    const uint4* wp_hd = Wp_u4  + size_t(hd) * 2 * 32;

    uint32_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
    {
        uint32_t hA0[4] = {}, hA1[4] = {}, hB0[4] = {}, hB1[4] = {};
        uint4 b01 = __ldg(&wq_hd[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, 0u, 0u);
        uint4 b23 = __ldg(&wq_hd[1 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, 0u, 0u);
        mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, 0u, 0u);
        uA0 = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]); uA1 = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
        uA2 = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]); uA3 = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
        uB0 = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]); uB1 = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
        uB2 = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]); uB3 = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
    }

    uint2 B0h = __ldg(&Bh_hd[lane]), B1h = __ldg(&Bh_hd[32 + lane]);
    uint32_t attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3;
    compute_att_pair_ex2(B0h, B1h, uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3,
                         attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3);

    uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
    #pragma unroll
    for (int np = 0; np < 2; ++np) {
        uint32_t vA0[2], vA1[2], vB0[2], vB1[2];
        uint4 bv = __ldg(&wv_hd[np * 32 + lane]);
        mma_m16n8k32_f16_e4m3(vA0[0], vA1[0], aa.x, aa.y, aa.z, aa.w, bv.x, bv.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(vB0[0], vB1[0], ab.x, ab.y, ab.z, ab.w, bv.x, bv.y, 0u, 0u);
        mma_m16n8k32_f16_e4m3(vA0[1], vA1[1], aa.x, aa.y, aa.z, aa.w, bv.z, bv.w, 0u, 0u);
        mma_m16n8k32_f16_e4m3(vB0[1], vB1[1], ab.x, ab.y, ab.z, ab.w, bv.z, bv.w, 0u, 0u);
        uint32_t vb0A0 = movmatrix_m8n8_trans_b16(vA0[0]), vb1A0 = movmatrix_m8n8_trans_b16(vA1[0]);
        uint32_t vb0B0 = movmatrix_m8n8_trans_b16(vB0[0]), vb1B0 = movmatrix_m8n8_trans_b16(vB1[0]);
        uint32_t vb0A1 = movmatrix_m8n8_trans_b16(vA0[1]), vb1A1 = movmatrix_m8n8_trans_b16(vA1[1]);
        uint32_t vb0B1 = movmatrix_m8n8_trans_b16(vB0[1]), vb1B1 = movmatrix_m8n8_trans_b16(vB1[1]);
        uint32_t hA00 = 0, hA10 = 0, hB00 = 0, hB10 = 0, hA01 = 0, hA11 = 0, hB01 = 0, hB11 = 0;
        mma_m16n8k16_f16_f16(hA00, hA10, attA0, attA1, attA2, attA3, vb0A0, vb1A0, 0u, 0u);
        mma_m16n8k16_f16_f16(hB00, hB10, attB0, attB1, attB2, attB3, vb0B0, vb1B0, 0u, 0u);
        mma_m16n8k16_f16_f16(hA01, hA11, attA0, attA1, attA2, attA3, vb0A1, vb1A1, 0u, 0u);
        mma_m16n8k16_f16_f16(hB01, hB11, attB0, attB1, attB2, attB3, vb0B1, vb1B1, 0u, 0u);
        if (np == 0) {
            oA0 = cvt_f16x4_to_e4m3x4(hA00, hA01); oA1 = cvt_f16x4_to_e4m3x4(hA10, hA11);
            oB0 = cvt_f16x4_to_e4m3x4(hB00, hB01); oB1 = cvt_f16x4_to_e4m3x4(hB10, hB11);
        } else {
            oA2 = cvt_f16x4_to_e4m3x4(hA00, hA01); oA3 = cvt_f16x4_to_e4m3x4(hA10, hA11);
            oB2 = cvt_f16x4_to_e4m3x4(hB00, hB01); oB3 = cvt_f16x4_to_e4m3x4(hB10, hB11);
        }
    }

    #pragma unroll
    for (int np = 0; np < 2; ++np) {
        uint4 b = __ldg(&wp_hd[np * 32 + lane]);
        mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
        mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
        mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], oA0, oA1, oA2, oA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
        mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], oB0, oB1, oB2, oB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
    }
}

} // namespace bpl_cubin

using namespace bpl;
using namespace bpl_cubin;

// =============================================================================
// 2. Clear Temporal State (init / resize)
// =============================================================================
extern "C" __global__ void bpl_clear_temporal(const __grid_constant__ CubinClearTemporalArgsL a) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x == 0 && y == 0) {
        float* exp_p = reinterpret_cast<float*>(a.d_exp);
        exp_p[0] = 1.0f;
        exp_p[1] = 1.0f;
        *reinterpret_cast<float*>(a.d_exp_sum) = 0.0f;
        *reinterpret_cast<uint32_t*>(a.d_exp_cnt) = 0u;
    }
    if (x < a.dw && y < a.dh) {
        surf2Dwrite(0u, (cudaSurfaceObject_t)a.s_hist0, x * 4, y);
        surf2Dwrite(0u, (cudaSurfaceObject_t)a.s_hist1, x * 4, y);
    }
    if (x < (a.dw >> 1) && y < (a.dh >> 1)) {
        surf2Dwrite(0u, (cudaSurfaceObject_t)a.s_reduced, x * 4, y);
    }
    if (x < a.rw && y < a.rh) {
        surf2Dwrite(uint32_t(0u), (cudaSurfaceObject_t)a.s_mhist0, x * 4, y);
        surf2Dwrite(uint32_t(0u), (cudaSurfaceObject_t)a.s_mhist1, x * 4, y);
        surf2Dwrite(uint32_t(0u), (cudaSurfaceObject_t)a.s_latent0, x * 4, y);
        surf2Dwrite(uint32_t(0u), (cudaSurfaceObject_t)a.s_latent1, x * 4, y);
    }
}

// =============================================================================
// 3. Single-Pass Fused Auto-Exposure & External Exposure Finish
// =============================================================================
template <bool kDecodeSrgb>
__device__ __forceinline__ void bpl_exposure_fused_impl(const CubinExpFusedArgsL& a) {
    constexpr int nx = 64, ny = 64;
    constexpr int total = nx * ny;
    const int tid = threadIdx.x;
    const int idx0 = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float local_sum = 0.0f;
    for (int idx = idx0; idx < total; idx += stride) {
        int j = idx / nx;
        int i = idx - j * nx;
        int x = (2 * i * (a.rw - 1) + (nx - 1)) / (2 * (nx - 1));
        int y = (2 * j * (a.rh - 1) + (ny - 1)) / (2 * (ny - 1));
        float3 col = read_game_color_t<kDecodeSrgb>(a.h_col, int(a.col_bx) + x, int(a.col_by) + y,
                                                    a.inv_col_w, a.inv_col_h, a.inv_pre_exp);
        float L = 0.25f * col.x + 0.5f * col.y + 0.25f * col.z;
        if (isfinite(L) && L > 0.0f) local_sum += __logf(L + 1e-6f);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
    __shared__ float smem[8];
    if ((tid & 31) == 0) smem[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w];
        float* d_sum = reinterpret_cast<float*>(a.d_exp_sum);
        uint32_t* d_cnt = reinterpret_cast<uint32_t*>(a.d_exp_cnt);
        atomicAdd(d_sum, tot);
        __threadfence();
        if (atomicAdd(d_cnt, 1u) == (gridDim.x - 1u)) {
            float sum_val = __uint_as_float(atomicExch(reinterpret_cast<uint32_t*>(d_sum), 0u));
            atomicExch(d_cnt, 0u);
            float m = sum_val / float(nx * ny);
            float K = a.alpha / (1.0f - a.alpha);
            float e = __half2float(__float2half_rn(fminf(K * expf(-m), 65504.0f)));
            if (e == 0.0f || !isfinite(e)) e = 1.0f;
            float* d_exp = reinterpret_cast<float*>(a.d_exp);
            float prev = d_exp[0];
            d_exp[0] = e;
            d_exp[1] = (a.reset || !isfinite(prev) || prev <= 0.0f) ? e : prev;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_exposure_fused_hdr(const __grid_constant__ CubinExpFusedArgsL a) {
    bpl_exposure_fused_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_exposure_fused_sdr(const __grid_constant__ CubinExpFusedArgsL a) {
    bpl_exposure_fused_impl<true>(a);
}

extern "C" __global__ void bpl_exposure_finish(const __grid_constant__ CubinExpFinishArgsL a) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float* d_sum = reinterpret_cast<float*>(a.d_exp_sum);
    float* d_exp = reinterpret_cast<float*>(a.d_exp);
    float e = 1.0f;
    if (a.use_auto_exp) {
        constexpr int nx = 64, ny = 64;
        float m = d_sum[0] / float(nx * ny);
        d_sum[0] = 0.0f;
        float K = a.alpha / (1.0f - a.alpha);
        e = __half2float(__float2half_rn(fminf(K * expf(-m), 65504.0f)));
        if (e == 0.0f || !isfinite(e)) e = 1.0f;
    } else {
        if (a.has_ext_exp) {
            e = d3d_tex2d(a.h_ext_exp, 0.5f, 0.5f).x;
        }
        e *= a.exp_scale;
        if (!isfinite(e) || e <= 1e-4f) e = 1.0f;
        e = fminf(e, 65504.0f);
    }
    float prev = d_exp[0];
    d_exp[0] = e;
    d_exp[1] = (a.reset || !isfinite(prev) || prev <= 0.0f) ? e : prev;
}

// =============================================================================
// 4. Fused Preset L enc0: motion dilation + 20-ch dither + stem1 (20->32 ReLU_FP8)
//    + stem2 (32->32 FP16) + enc0_swin (C=32, H=2, M=128) -> skip0 FP8!
//    WARPS=4, WPW=2 (32 pixels = 1 pixel/lane!), 0 d_stem0 DRAM, 0 spills!
// =============================================================================
template <bool kDecodeSrgb>
__device__ __forceinline__ void bpl_enc0_stem_swin_impl(const CubinEnc0StemSwinArgsL& a) {
    constexpr int WARPS = 4;
    constexpr int C = 32, HEADS = 2, MLP = 128;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    union Enc0Smem {
        struct {
            float   d[6][10];
            __half2 mv[6][10];
        } dm;
        uint32_t q[32][8]; // 32 pixels x 32 bytes (20ch + 12 zero pad) = 1024 B/warp
    };
    __shared__ Enc0Smem smem[WARPS];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int winA = (blockIdx.x * WARPS + wid) * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    const int wyA = winA / a.nwx, wxA = winA - wyA * a.nwx;
    const int wyB = winB / a.nwx, wxB = winB - wyB * a.nwx;

    const int px0 = wxA * 4 - a.ox;
    const int py0 = wyA * 4 - a.oy;
    const bool interior8x4 = hasB && (wyA == wyB) && (wxB == wxA + 1)
                          && (px0 >= 1) && (px0 + 7 <= a.rw - 2)
                          && (py0 >= 1) && (py0 + 3 <= a.rh - 2);

    const float* d_exp = reinterpret_cast<const float*>(a.d_exp);
    const float e_cur  = d_exp[0];
    const float e_prev = d_exp[1];
    const float eratio = e_cur / e_prev;
    const bool same_exp = (fabsf(eratio - 1.0f) <= 1e-4f);

    uint4*         motion_col_out = reinterpret_cast<uint4*>(a.d_motion_col);
    uint8_t*       skip0_out      = reinterpret_cast<uint8_t*>(a.d_skip0);
    const uint8_t* T_tab          = reinterpret_cast<const uint8_t*>(a.d_T_tab);

    auto read_depth = [&](int gx, int gy) -> float {
        float d = d3d_tex2d(a.h_dep, (float(int(a.dep_bx) + gx) + 0.5f) * a.inv_dep_w,
                                     (float(int(a.dep_by) + gy) + 0.5f) * a.inv_dep_h).x;
        if (!isfinite(d)) d = 0.0f;
        return a.depth_inverted ? d : (1.0f - d);
    };

    auto read_scaled_mv = [&](int gx, int gy) -> __half2 {
        int sx = (a.mv_w == a.rw) ? gx : min(a.mv_w - 1, max(0, int((float(gx) + 0.5f) * float(a.mv_w) * a.inv_rw)));
        int sy = (a.mv_h == a.rh) ? gy : min(a.mv_h - 1, max(0, int((float(gy) + 0.5f) * float(a.mv_h) * a.inv_rh)));
        float4 m4 = d3d_tex2d(a.h_mv, (float(int(a.mv_bx) + sx) + 0.5f) * a.inv_mv_w,
                                      (float(int(a.mv_by) + sy) + 0.5f) * a.inv_mv_h);
        float vx = isfinite(m4.x) ? fminf(fmaxf(fmaf(m4.x, a.mv_sx, a.mv_jit_dx), -8192.0f), 8192.0f) : 0.0f;
        float vy = isfinite(m4.y) ? fminf(fmaxf(fmaf(m4.y, a.mv_sy, a.mv_jit_dy), -8192.0f), 8192.0f) : 0.0f;
        return __floats2half2_rn(a.kx * vx, a.ky * vy);
    };

    if (interior8x4) {
        // Cooperatively load 10x6 = 60 depth + MV values in 2 warp passes (9x fewer TEX fetches!)
        #pragma unroll
        for (int i = lane; i < 60; i += 32) {
            int dy = i / 10;
            int dx = i - dy * 10;
            int gx = px0 - 1 + dx;
            int gy = py0 - 1 + dy;
            smem[wid].dm.d[dy][dx]  = read_depth(gx, gy);
            smem[wid].dm.mv[dy][dx] = read_scaled_mv(gx, gy);
        }
        __syncwarp();
    }

    // Each lane computes 1 full-res pixel: lane 0..15 -> winA, lane 16..31 -> winB
    const bool isB = (lane >= 16);
    const int tok  = lane & 15;
    const int raw_x = (isB ? wxB : wxA) * 4 - a.ox + (tok & 3);
    const int raw_y = (isB ? wyB : wyA) * 4 - a.oy + (tok >> 2);
    const int mx = interior8x4 ? raw_x : mirror_dev(raw_x, a.fw);
    const int my = interior8x4 ? raw_y : mirror_dev(raw_y, a.fh);
    const int xr = interior8x4 ? raw_x : reflect_dev(mx, a.rw);
    const int yr = interior8x4 ? raw_y : reflect_dev(my, a.rh);

    __half2 mc_h, mn_h, mf_h;
    if (interior8x4) {
        int lx = (raw_x - px0) + 1;
        int ly = (raw_y - py0) + 1;
        int nlx = lx, nly = ly, flx = lx, fly = ly;
        float d0 = smem[wid].dm.d[ly][lx];
        float lo_v = d0, hi_v = d0;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                float dv = smem[wid].dm.d[ly + dy][lx + dx];
                if (dv < lo_v) { lo_v = dv; flx = lx + dx; fly = ly + dy; }
                if (dv > hi_v) { hi_v = dv; nlx = lx + dx; nly = ly + dy; }
            }
        }
        mc_h = smem[wid].dm.mv[ly][lx];
        mn_h = smem[wid].dm.mv[nly][nlx];
        mf_h = smem[wid].dm.mv[fly][flx];
    } else {
        int nx = xr, ny = yr, fx = xr, fy = yr;
        float d0 = read_depth(xr, yr);
        float lo_v = d0, hi_v = d0;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = max(0, min(yr + dy, a.rh - 1));
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = max(0, min(xr + dx, a.rw - 1));
                float dv = read_depth(cx, cy);
                if (dv < lo_v) { lo_v = dv; fx = cx; fy = cy; }
                if (dv > hi_v) { hi_v = dv; nx = cx; ny = cy; }
            }
        }
        mc_h = read_scaled_mv(xr, yr);
        mn_h = (nx == xr && ny == yr) ? mc_h : read_scaled_mv(nx, ny);
        mf_h = (fx == xr && fy == yr) ? mc_h : ((fx == nx && fy == ny) ? mn_h : read_scaled_mv(fx, fy));
    }

    // Issue ALL texture fetches (col + reduced + latent + mhist) together to overlap TEX latency!
    float2 mn = __half22float2(mn_h), mf = __half22float2(mf_h), mc = __half22float2(mc_h);
    float bx = float(xr) + 0.5f - a.jx, by = float(yr) + 0.5f - a.jy;
    float2 p_near   = make_float2(bx * a.kx + mn.x, by * a.ky + mn.y);
    float2 p_center = make_float2(bx * a.kx + mc.x, by * a.ky + mc.y);
    float2 p_far    = make_float2(bx * a.kx + mf.x, by * a.ky + mf.y);
    float2 p_unjit  = make_float2((float(xr) + 0.5f) * a.kx + mc.x, (float(yr) + 0.5f) * a.ky + mc.y);

    const bool ok_n = !a.reset && p_near.x   >= 0.0f && p_near.x   <= float(a.dw) && p_near.y   >= 0.0f && p_near.y   <= float(a.dh);
    const bool ok_c = !a.reset && p_center.x >= 0.0f && p_center.x <= float(a.dw) && p_center.y >= 0.0f && p_center.y <= float(a.dh);
    const bool ok_f = !a.reset && p_far.x    >= 0.0f && p_far.x    <= float(a.dw) && p_far.y    >= 0.0f && p_far.y    <= float(a.dh);
    const bool ok_u = !a.reset && p_unjit.x  >= 0.0f && p_unjit.x  <= float(a.dw) && p_unjit.y  >= 0.0f && p_unjit.y  <= float(a.dh);
#if BPL_APPROX_MODE >= 2
    const bool need_c = false;
    const bool need_f = false;
#elif BPL_APPROX_MODE == 1
    const bool need_c = !(mc.x == mn.x && mc.y == mn.y);
    const bool need_f = false;
#else
    const bool need_c = !(mc.x == mn.x && mc.y == mn.y);
    const bool need_f = !(mf.x == mc.x && mf.y == mc.y) && !(mf.x == mn.x && mf.y == mn.y);
#endif

    float4 col4 = d3d_tex2d(a.h_col, (float(int(a.col_bx) + xr) + 0.5f) * a.inv_col_w,
                                     (float(int(a.col_by) + yr) + 0.5f) * a.inv_col_h);
    float4 sn{}, sc{}, sf{}, su{}, mold{}, lat{};
    if (ok_n) {
        sn  = d3d_tex2d(a.h_reduced, p_near.x * a.inv_dw, p_near.y * a.inv_dh);
        lat = d3d_tex2d(a.h_latent_prev, (p_near.x * a.inv_kx + a.jpx) * a.inv_rw,
                                         (p_near.y * a.inv_ky + a.jpy) * a.inv_rh);
    }
    if (need_c && ok_c) sc = d3d_tex2d(a.h_reduced, p_center.x * a.inv_dw, p_center.y * a.inv_dh);
    if (need_f && ok_f) sf = d3d_tex2d(a.h_reduced, p_far.x    * a.inv_dw, p_far.y    * a.inv_dh);
    if (ok_u)           su = d3d_tex2d(a.h_reduced, p_unjit.x  * a.inv_dw, p_unjit.y  * a.inv_dh);
    if (!a.reset) {
        float ux = fminf(fmaxf(bx + a.jpx + mn.x * a.inv_kx, 0.0f), float(a.rw));
        float uy = fminf(fmaxf(by + a.jpy + mn.y * a.inv_ky, 0.0f), float(a.rh));
        mold = d3d_tex2d(a.h_mhist_prev, ux * a.inv_rw, uy * a.inv_rh);
    }

    if constexpr (kDecodeSrgb) {
        col4.x = srgb_to_lin(col4.x);
        col4.y = srgb_to_lin(col4.y);
        col4.z = srgb_to_lin(col4.z);
    }
    float c0 = enc_color_in(sanitize_pos(col4.x * a.inv_pre_exp), e_cur);
    float c1 = enc_color_in(sanitize_pos(col4.y * a.inv_pre_exp), e_cur);
    float c2 = enc_color_in(sanitize_pos(col4.z * a.inv_pre_exp), e_cur);

    // Every pixel in [0..rw) x [0..rh) belongs to a unique (wi, tok): write motion_col & mhist_out ONCE!
    const bool en_lane = !isB || hasB;
    if (interior8x4 || (en_lane && raw_x >= 0 && raw_x < a.rw && raw_y >= 0 && raw_y < a.rh)) {
        uint32_t mn_u = *reinterpret_cast<const uint32_t*>(&mn_h);
        size_t ridx = size_t(raw_y) * a.rw + raw_x;
        motion_col_out[ridx] = make_uint4(
            mn_u,
            pack_e_11_11_10(c0, c1, c2),
            *reinterpret_cast<const uint32_t*>(&mf_h),
            *reinterpret_cast<const uint32_t*>(&mc_h));
        surf2Dwrite(mn_u, (cudaSurfaceObject_t)a.s_mhist_out, raw_x * 4, raw_y);
    }

    auto cvt_red = [&](bool ok, float4 s) -> float3 {
        if (!ok) return make_float3(c0, c1, c2);
        if (same_exp) return make_float3(fmaxf(2.45f * s.x, 1e-4f), fmaxf(2.45f * s.y, 1e-4f), fmaxf(2.45f * s.z, 1e-4f));
        constexpr float K = 0.36f * 0.3010299956639812f;
        const float one_m_er = 1.0f - eratio;
        return make_float3(
            K * __log2f(fmaxf(fmaf(dec_100_fast(2.45f * s.x), eratio, one_m_er), 1e-4f)),
            K * __log2f(fmaxf(fmaf(dec_100_fast(2.45f * s.y), eratio, one_m_er), 1e-4f)),
            K * __log2f(fmaxf(fmaf(dec_100_fast(2.45f * s.z), eratio, one_m_er), 1e-4f)));
    };
    float3 hn = cvt_red(ok_n, sn);
#if BPL_APPROX_MODE >= 2
    float3 hc = hn;
    float3 hf = hn;
#elif BPL_APPROX_MODE == 1
    float3 hc = need_c ? cvt_red(ok_c, sc) : hn;
    float3 hf = hc;
#else
    float3 hc = need_c ? cvt_red(ok_c, sc) : hn;
    float3 hf = (mf.x == mc.x && mf.y == mc.y) ? hc : ((mf.x == mn.x && mf.y == mn.y) ? hn : cvt_red(ok_f, sf));
#endif
    float3 hu = cvt_red(ok_u, su);

    float v15 = 0.0f;
    if (!a.reset) {
        float vx = a.sc_mv * (mn.x - mold.x) * a.inv_kx;
        float vy = a.sc_mv * (mn.y - mold.y) * a.inv_ky;
        v15 = a.sigma2 * __logf(1.0f + sqrtf(fmaf(vx, vx, vy * vy)));
    }

    uint8_t tval = T_tab[(a.frame & 7) * 256 + (my & 15) * 16 + (mx & 15)];
    const uint32_t t2 = uint32_t(tval) | (uint32_t(tval) << 16);
    auto pack4 = [&](float av, float bv, float cv, float dv) -> uint32_t {
        __half2 h01 = __floats2half2_rn(av, bv);
        __half2 h23 = __floats2half2_rn(cv, dv);
        uint16_t d0 = cvt_f16x2_to_e4m3x2((*reinterpret_cast<uint32_t*>(&h01) + t2) & 0xFF80FF80u);
        uint16_t d1 = cvt_f16x2_to_e4m3x2((*reinterpret_cast<uint32_t*>(&h23) + t2) & 0xFF80FF80u);
        return uint32_t(d0) | (uint32_t(d1) << 16);
    };

    uint32_t q0 = pack4(c0, c1, c2, hn.x);
    uint32_t q1 = pack4(hn.y, hn.z, hc.x, hc.y);
    uint32_t q2 = pack4(hc.z, hf.x, hf.y, hf.z);
    uint32_t q3 = pack4(hu.x, hu.y, hu.z, v15);
    uint32_t q4 = ok_n ? pack4(lat.x, lat.y, lat.z, lat.w) : 0u;

    // Ensure all lanes finished reading smem.dm before writing smem.q!
    __syncwarp();
    smem[wid].q[lane][0] = q0;
    smem[wid].q[lane][1] = q1;
    smem[wid].q[lane][2] = q2;
    smem[wid].q[lane][3] = q3;
    smem[wid].q[lane][4] = q4;
    smem[wid].q[lane][5] = 0u;
    smem[wid].q[lane][6] = 0u;
    smem[wid].q[lane][7] = 0u;
    __syncwarp();

    // Load A-fragments for winA (0..15) and winB (16..31)
    uint4 aA = make_uint4(smem[wid].q[g][t],      smem[wid].q[g8][t],      smem[wid].q[g][4 + t],      smem[wid].q[g8][4 + t]);
    uint4 aB = make_uint4(smem[wid].q[16 + g][t], smem[wid].q[16 + g8][t], smem[wid].q[16 + g][4 + t], smem[wid].q[16 + g8][4 + t]);

    // Stem Layer 1: 20 -> 32 + ReLU_FP8
    uint4 s1A, s1B;
    {
        const uint4* s1W = reinterpret_cast<const uint4*>(a.stem1_W_u4);
        const uint4* s1b = reinterpret_cast<const uint4*>(a.stem1_b_u4);
        uint4 bh = __ldg(&s1b[t]);
        uint32_t hA0[4] = { bh.x, bh.y, bh.z, bh.w };
        uint32_t hA1[4] = { bh.x, bh.y, bh.z, bh.w };
        uint32_t hB0[4] = { bh.x, bh.y, bh.z, bh.w };
        uint32_t hB1[4] = { bh.x, bh.y, bh.z, bh.w };
        uint4 b01 = __ldg(&s1W[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aA.x, aA.y, aA.z, aA.w, b01.x, b01.y, hA0[0], hA1[0]);
        mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], aB.x, aB.y, aB.z, aB.w, b01.x, b01.y, hB0[0], hB1[0]);
        mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aA.x, aA.y, aA.z, aA.w, b01.z, b01.w, hA0[1], hA1[1]);
        mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], aB.x, aB.y, aB.z, aB.w, b01.z, b01.w, hB0[1], hB1[1]);
        uint4 b23 = __ldg(&s1W[1 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aA.x, aA.y, aA.z, aA.w, b23.x, b23.y, hA0[2], hA1[2]);
        mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], aB.x, aB.y, aB.z, aB.w, b23.x, b23.y, hB0[2], hB1[2]);
        mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aA.x, aA.y, aA.z, aA.w, b23.z, b23.w, hA0[3], hA1[3]);
        mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], aB.x, aB.y, aB.z, aB.w, b23.z, b23.w, hB0[3], hB1[3]);

        auto relu4 = [](uint32_t u0, uint32_t u1) -> uint32_t {
            return uint32_t(cvt_f16x2_relu_to_e4m3x2(u0)) | (uint32_t(cvt_f16x2_relu_to_e4m3x2(u1)) << 16);
        };
        s1A = make_uint4(relu4(hA0[0], hA0[1]), relu4(hA1[0], hA1[1]), relu4(hA0[2], hA0[3]), relu4(hA1[2], hA1[3]));
        s1B = make_uint4(relu4(hB0[0], hB0[1]), relu4(hB1[0], hB1[1]), relu4(hB0[2], hB0[3]), relu4(hB1[2], hB1[3]));
    }

    // Stem Layer 2: 32 -> 32 FP16 (row_perm_d2a=true -> feeds x1A/x1B of enc0_swin directly!)
    uint32_t x1A[4][2], x1B[4][2];
    {
        const uint4* s2W = reinterpret_cast<const uint4*>(a.stem2_W_u4);
        const uint4* s2b = reinterpret_cast<const uint4*>(a.stem2_b_u4);
        uint4 bh = __ldg(&s2b[t]);
        x1A[0][0] = x1A[0][1] = x1B[0][0] = x1B[0][1] = bh.x;
        x1A[1][0] = x1A[1][1] = x1B[1][0] = x1B[1][1] = bh.y;
        x1A[2][0] = x1A[2][1] = x1B[2][0] = x1B[2][1] = bh.z;
        x1A[3][0] = x1A[3][1] = x1B[3][0] = x1B[3][1] = bh.w;
        uint4 b01 = __ldg(&s2W[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(x1A[0][0], x1A[0][1], s1A.x, s1A.y, s1A.z, s1A.w, b01.x, b01.y, x1A[0][0], x1A[0][1]);
        mma_m16n8k32_f16_e4m3(x1B[0][0], x1B[0][1], s1B.x, s1B.y, s1B.z, s1B.w, b01.x, b01.y, x1B[0][0], x1B[0][1]);
        mma_m16n8k32_f16_e4m3(x1A[1][0], x1A[1][1], s1A.x, s1A.y, s1A.z, s1A.w, b01.z, b01.w, x1A[1][0], x1A[1][1]);
        mma_m16n8k32_f16_e4m3(x1B[1][0], x1B[1][1], s1B.x, s1B.y, s1B.z, s1B.w, b01.z, b01.w, x1B[1][0], x1B[1][1]);
        uint4 b23 = __ldg(&s2W[1 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(x1A[2][0], x1A[2][1], s1A.x, s1A.y, s1A.z, s1A.w, b23.x, b23.y, x1A[2][0], x1A[2][1]);
        mma_m16n8k32_f16_e4m3(x1B[2][0], x1B[2][1], s1B.x, s1B.y, s1B.z, s1B.w, b23.x, b23.y, x1B[2][0], x1B[2][1]);
        mma_m16n8k32_f16_e4m3(x1A[3][0], x1A[3][1], s1A.x, s1A.y, s1A.z, s1A.w, b23.z, b23.w, x1A[3][0], x1A[3][1]);
        mma_m16n8k32_f16_e4m3(x1B[3][0], x1B[3][1], s1B.x, s1B.y, s1B.z, s1B.w, b23.z, b23.w, x1B[3][0], x1B[3][1]);
    }

    // ---- enc0_swin (C=32, H=2, M=128) directly in registers! (gamma1/gamma2 folded offline!) ----
    const uint4* Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4* Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2* B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4* Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4* bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4* W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4* b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4* W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4* b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    // RMSNorm1 (compute A then B so peak regs <= 80 with 0 spills!)
    const __half2 h_zero = __float2half2_rn(0.0f);
    {
        const uint4* g1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
        uint4 g1 = __ldg(&g1_u4[t]);
        __half2 sq0 = h_zero, sq1 = h_zero;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sq0 = add_f16x2_sq_h2(sq0, x1A[nt][0]); sq1 = add_f16x2_sq_h2(sq1, x1A[nt][1]); }
        __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq0)) * INV_C + NORM_EPS));
        __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq1)) * INV_C + NORM_EPS));
        aA = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][0], inv0, g1.x), hmul2_g_u32(x1A[1][0], inv0, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][1], inv1, g1.x), hmul2_g_u32(x1A[1][1], inv1, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][0], inv0, g1.z), hmul2_g_u32(x1A[3][0], inv0, g1.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][1], inv1, g1.z), hmul2_g_u32(x1A[3][1], inv1, g1.w)));
        sq0 = h_zero; sq1 = h_zero;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sq0 = add_f16x2_sq_h2(sq0, x1B[nt][0]); sq1 = add_f16x2_sq_h2(sq1, x1B[nt][1]); }
        inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq0)) * INV_C + NORM_EPS));
        inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq1)) * INV_C + NORM_EPS));
        aB = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][0], inv0, g1.x), hmul2_g_u32(x1B[1][0], inv0, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][1], inv1, g1.x), hmul2_g_u32(x1B[1][1], inv1, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][0], inv0, g1.z), hmul2_g_u32(x1B[3][0], inv0, g1.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][1], inv1, g1.z), hmul2_g_u32(x1B[3][1], inv1, g1.w)));
        uint4 bp4 = __ldg(&bp_u4[t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[n][0] = add_f16x2(x1A[n][0], bpa[n]); x1A[n][1] = add_f16x2(x1A[n][1], bpa[n]);
            x1B[n][0] = add_f16x2(x1B[n][0], bpa[n]); x1B[n][1] = add_f16x2(x1B[n][1], bpa[n]);
        }
    }

    #pragma unroll
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_c32_u4(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, aB, x1A, x1B, lane);
    }

    // RMSNorm2 (compute A then B for 0 spills!)
    {
        const uint4* g2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
        uint4 g2 = __ldg(&g2_u4[t]);
        __half2 sq0 = h_zero, sq1 = h_zero;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sq0 = add_f16x2_sq_h2(sq0, x1A[nt][0]); sq1 = add_f16x2_sq_h2(sq1, x1A[nt][1]); }
        __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq0)) * INV_C + NORM_EPS));
        __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq1)) * INV_C + NORM_EPS));
        aA = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][0], inv0, g2.x), hmul2_g_u32(x1A[1][0], inv0, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][1], inv1, g2.x), hmul2_g_u32(x1A[1][1], inv1, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][0], inv0, g2.z), hmul2_g_u32(x1A[3][0], inv0, g2.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][1], inv1, g2.z), hmul2_g_u32(x1A[3][1], inv1, g2.w)));
        sq0 = h_zero; sq1 = h_zero;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { sq0 = add_f16x2_sq_h2(sq0, x1B[nt][0]); sq1 = add_f16x2_sq_h2(sq1, x1B[nt][1]); }
        inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq0)) * INV_C + NORM_EPS));
        inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(sq1)) * INV_C + NORM_EPS));
        aB = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][0], inv0, g2.x), hmul2_g_u32(x1B[1][0], inv0, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][1], inv1, g2.x), hmul2_g_u32(x1B[1][1], inv1, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][0], inv0, g2.z), hmul2_g_u32(x1B[3][0], inv0, g2.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][1], inv1, g2.z), hmul2_g_u32(x1B[3][1], inv1, g2.w)));
        uint4 b24 = __ldg(&b2_u4[t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[n][0] = add_f16x2(x1A[n][0], b2a[n]); x1A[n][1] = add_f16x2(x1A[n][1], b2a[n]);
            x1B[n][0] = add_f16x2(x1B[n][0], b2a[n]); x1B[n][1] = add_f16x2(x1B[n][1], b2a[n]);
        }
    }

    // MLP (M=128 -> 4 chunks of 32)
    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * 2 * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t hA0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hA1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint4 b01 = __ldg(&w1_mb[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aA.x, aA.y, aA.z, aA.w, b01.x, b01.y, hA0[0], hA1[0]);
        mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], aB.x, aB.y, aB.z, aB.w, b01.x, b01.y, hB0[0], hB1[0]);
        mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aA.x, aA.y, aA.z, aA.w, b01.z, b01.w, hA0[1], hA1[1]);
        mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], aB.x, aB.y, aB.z, aB.w, b01.z, b01.w, hB0[1], hB1[1]);
        uint4 b23 = __ldg(&w1_mb[1 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aA.x, aA.y, aA.z, aA.w, b23.x, b23.y, hA0[2], hA1[2]);
        mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], aB.x, aB.y, aB.z, aB.w, b23.x, b23.y, hB0[2], hB1[2]);
        mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aA.x, aA.y, aA.z, aA.w, b23.z, b23.w, hA0[3], hA1[3]);
        mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], aB.x, aB.y, aB.z, aB.w, b23.z, b23.w, hB0[3], hB1[3]);

        uint32_t pA0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[0]), swin_gelu_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[0]), swin_gelu_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[2]), swin_gelu_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[2]), swin_gelu_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[0]), swin_gelu_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[0]), swin_gelu_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[2]), swin_gelu_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[2]), swin_gelu_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[4][2]) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < a.fh && c0 >= 0 && c0 < a.fw);
        const bool v1 = enabled && (r1 >= 0 && r1 < a.fh && c1 >= 0 && c1 < a.fw);
        const int off0 = t * 4, off1 = off0 + 16;
        if (v0) {
            const size_t ob = (size_t(r0) * a.fw + c0) * C;
            *reinterpret_cast<uint32_t*>(&skip0_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1[0][0], x1[1][0]);
            *reinterpret_cast<uint32_t*>(&skip0_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1[2][0], x1[3][0]);
        }
        if (v1) {
            const size_t ob = (size_t(r1) * a.fw + c1) * C;
            *reinterpret_cast<uint32_t*>(&skip0_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1[0][1], x1[1][1]);
            *reinterpret_cast<uint32_t*>(&skip0_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1[2][1], x1[3][1]);
        }
    };
    const int wiA_s = (blockIdx.x * WARPS + wid) * 2;
    const bool hasB_s = (wiA_s + 1) < (a.nwx * a.nwy);
    store_win(wiA_s, true, x1A);
    store_win(hasB_s ? (wiA_s + 1) : wiA_s, hasB_s, x1B);
}

extern "C" __global__ __launch_bounds__(128, 6)
void bpl_enc0_stem_swin_hdr(const __grid_constant__ CubinEnc0StemSwinArgsL a) {
    bpl_enc0_stem_swin_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(128, 6)
void bpl_enc0_stem_swin_sdr(const __grid_constant__ CubinEnc0StemSwinArgsL a) {
    bpl_enc0_stem_swin_impl<true>(a);
}

// =============================================================================
// 5. 10-Stage Middle Swin U-Net (Pure-FP8, 0 spills, u4 LDG.128, movmatrix!)
// =============================================================================
template <int C_IN, int C_OUT, int HEADS, int MLP, bool kClampMerge>
__device__ __forceinline__ void swin_merge_u4_impl(const CubinMergeSwinArgsL& a) {
    constexpr int KB_IN = C_IN / 32;
    constexpr int KB = C_OUT / 32, NT = C_OUT / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C_OUT);
    constexpr float INV_C = 1.0f / float(C_OUT);

    __shared__ uint4 smem_aB[KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    const uint8_t*  s_in      = reinterpret_cast<const uint8_t*>(a.s_in);
    uint8_t*        x_out     = reinterpret_cast<uint8_t*>(a.x_out);
    const uint4*    Wm        = reinterpret_cast<const uint4*>(a.Wm);
    const uint4*    bm_u4     = reinterpret_cast<const uint4*>(a.bm_h2);
    const uint4*    Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*    Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*    B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*    Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*    bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*    W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*    b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*    W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*    b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    uint32_t x1A[NT][2], x1B[NT][2];
    #pragma unroll
    for (int g_b = 0; g_b < NT / 4; ++g_b) {
        uint4 bh4 = __ldg(&bm_u4[g_b * 4 + t]);
        uint32_t ba[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * g_b + n][0] = ba[n]; x1A[4 * g_b + n][1] = ba[n];
            x1B[4 * g_b + n][0] = ba[n]; x1B[4 * g_b + n][1] = ba[n];
        }
    }

    const int wyA = winA / a.nwx, wxA = winA - wyA * a.nwx;
    const int wyB = winB / a.nwx, wxB = winB - wyB * a.nwx;
    const uint32_t p0A_base = (uint32_t(2 * mirror_dev(wyA * 4 - a.oy + (g >> 2),  a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wxA * 4 - a.ox + (g & 3),  a.W))) * C_IN;
    const uint32_t p1A_base = (uint32_t(2 * mirror_dev(wyA * 4 - a.oy + (g8 >> 2), a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wxA * 4 - a.ox + (g8 & 3), a.W))) * C_IN;
    const uint32_t p0B_base = (uint32_t(2 * mirror_dev(wyB * 4 - a.oy + (g >> 2),  a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wxB * 4 - a.ox + (g & 3),  a.W))) * C_IN;
    const uint32_t p1B_base = (uint32_t(2 * mirror_dev(wyB * 4 - a.oy + (g8 >> 2), a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wxB * 4 - a.ox + (g8 & 3), a.W))) * C_IN;
    const uint32_t row_stride = uint32_t(a.W_in) * C_IN;

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const uint32_t sp_off = ((sp >> 1) ? row_stride : 0u) + ((sp & 1) ? uint32_t(C_IN) : 0u);
        const uint8_t* s0A = s_in + p0A_base + sp_off;
        const uint8_t* s1A = s_in + p1A_base + sp_off;
        const uint8_t* s0B = s_in + p0B_base + sp_off;
        const uint8_t* s1B = s_in + p1B_base + sp_off;
        #pragma unroll
        for (int kb = 0; kb < KB_IN; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t a0A = *reinterpret_cast<const uint32_t*>(&s0A[off0]);
            uint32_t a1A = *reinterpret_cast<const uint32_t*>(&s1A[off0]);
            uint32_t a2A = *reinterpret_cast<const uint32_t*>(&s0A[off1]);
            uint32_t a3A = *reinterpret_cast<const uint32_t*>(&s1A[off1]);
            uint32_t a0B = *reinterpret_cast<const uint32_t*>(&s0B[off0]);
            uint32_t a1B = *reinterpret_cast<const uint32_t*>(&s1B[off0]);
            uint32_t a2B = *reinterpret_cast<const uint32_t*>(&s0B[off1]);
            uint32_t a3B = *reinterpret_cast<const uint32_t*>(&s1B[off1]);
            const int kt = sp * KB_IN + kb;
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint4 b = __ldg(&Wm[(kt * (NT / 2) + np) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], a0A, a1A, a2A, a3A, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
                mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], a0B, a1B, a2B, a3B, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
                mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], a0A, a1A, a2A, a3A, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
                mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], a0B, a1B, a2B, a3B, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
            }
        }
    }

    const __half2 h_zero = __float2half2_rn(0.0f);
    __half2 s0A = h_zero, s1A = h_zero, s0B = h_zero, s1B = h_zero;
    auto fp8_rt_pair = [&](uint32_t& h0, uint32_t& h1, __half2& ss) {
        if constexpr (kClampMerge) {
            __half2 hh0 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h0), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
            __half2 hh1 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h1), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
            h0 = *reinterpret_cast<uint32_t*>(&hh0);
            h1 = *reinterpret_cast<uint32_t*>(&hh1);
        }
        uint32_t q = cvt_f16x4_to_e4m3x4(h0, h1);
        h0 = cvt_e4m3x2_to_f16x2(q & 0xFFFFu);
        h1 = cvt_e4m3x2_to_f16x2(q >> 16);
        ss = add_f16x2_sq_h2(ss, h0);
        ss = add_f16x2_sq_h2(ss, h1);
    };
    #pragma unroll
    for (int h = 0; h < NT / 2; ++h) {
        fp8_rt_pair(x1A[2 * h + 0][0], x1A[2 * h + 1][0], s0A);
        fp8_rt_pair(x1A[2 * h + 0][1], x1A[2 * h + 1][1], s1A);
        fp8_rt_pair(x1B[2 * h + 0][0], x1B[2 * h + 1][0], s0B);
        fp8_rt_pair(x1B[2 * h + 0][1], x1B[2 * h + 1][1], s1B);
    }
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));

    uint4 aA[KB];
    {
        const uint4* g1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g1 = __ldg(&g1_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g1.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g1.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g1.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g1.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g1.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g1.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g1.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g1.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g1.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g1.w)));
            uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
            uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
            }
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    s0A = h_zero; s1A = h_zero; s0B = h_zero; s1B = h_zero;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        s0A = add_f16x2_sq_h2(s0A, x1A[nt][0]); s1A = add_f16x2_sq_h2(s1A, x1A[nt][1]);
        s0B = add_f16x2_sq_h2(s0B, x1B[nt][0]); s1B = add_f16x2_sq_h2(s1B, x1B[nt][1]);
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));
    {
        const uint4* g2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g2 = __ldg(&g2_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g2.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g2.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g2.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g2.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g2.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g2.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g2.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g2.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g2.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g2.w)));
            uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
            uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
            }
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * (NT / 2) * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t hA0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hA1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB1[4] = { b14.x, b14.y, b14.z, b14.w };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 b01 = __ldg(&w1_mb[(kb * 2 + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
            mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
            mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
            mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
            uint4 b23 = __ldg(&w1_mb[(kb * 2 + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
            mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
            mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
            mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
        }
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[0]), swin_gelu_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[0]), swin_gelu_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[2]), swin_gelu_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[2]), swin_gelu_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[0]), swin_gelu_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[0]), swin_gelu_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[2]), swin_gelu_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[2]), swin_gelu_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[NT][2]) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < a.H && c0 >= 0 && c0 < a.W);
        const bool v1 = enabled && (r1 >= 0 && r1 < a.H && c1 >= 0 && c1 < a.W);
        const size_t ob0 = (size_t(r0) * a.W + c0) * C_OUT, ob1 = (size_t(r1) * a.W + c1) * C_OUT;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            if (v0) {
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]);
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]);
            }
            if (v1) {
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]);
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]);
            }
        }
    };
    const int winA_s = blockIdx.x * 2;
    const bool hasB_s = (winA_s + 1) < (a.nwx * a.nwy);
    store_win(winA_s, true, x1A);
    store_win(hasB_s ? (winA_s + 1) : winA_s, hasB_s, x1B);
}

extern "C" __global__ __launch_bounds__(32, 20)
void bpl_merge0_enc1_u4(const __grid_constant__ CubinMergeSwinArgsL a) {
    swin_merge_u4_impl<32, 64, 2, 256, false>(a);
}

extern "C" __global__ __launch_bounds__(32, 16)
void bpl_merge1_enc2_u4(const __grid_constant__ CubinMergeSwinArgsL a) {
    swin_merge_u4_impl<64, 96, 4, 384, true>(a);
}

extern "C" __global__ __launch_bounds__(32, 12)
void bpl_merge2_b0_u4(const __grid_constant__ CubinMergeSwinArgsL a) {
    swin_merge_u4_impl<96, 128, 4, 512, true>(a);
}

// WPW=2 C=128 Swin Block (b1..b4)
extern "C" __global__ __launch_bounds__(32, 12)
void bpl_swin_c128_u4(const __grid_constant__ CubinSwinBlockU4ArgsL a) {
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4 smem_aB[KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    const uint8_t* x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*       x_out     = reinterpret_cast<uint8_t*>(a.x_out);
    const uint4*   Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*   Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*   B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*   Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*   bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*   W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*   b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*   W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*   b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];
    const __half2 h_zero = __float2half2_rn(0.0f);

    auto load_win = [&](int wi, uint32_t x1[NT][2], __half2& ss0, __half2& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;
        ss0 = h_zero; ss1 = h_zero;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
            uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
            uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
            uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
            uint32_t h0[4] = { cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                               cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16) };
            uint32_t h1[4] = { cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                               cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16) };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                ss0 = add_f16x2_sq_h2(ss0, h0[n]); ss1 = add_f16x2_sq_h2(ss1, h1[n]);
                x1[4 * kb + n][0] = h0[n]; x1[4 * kb + n][1] = h1[n];
            }
        }
    };
    __half2 s0A, s1A, s0B, s1B;
    load_win(winA, x1A, s0A, s1A);
    load_win(winB, x1B, s0B, s1B);
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));

    {
        const uint4* g1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g1 = __ldg(&g1_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g1.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g1.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g1.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g1.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g1.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g1.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g1.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g1.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g1.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g1.w)));
            uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
            uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
            }
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    s0A = h_zero; s1A = h_zero; s0B = h_zero; s1B = h_zero;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        s0A = add_f16x2_sq_h2(s0A, x1A[nt][0]); s1A = add_f16x2_sq_h2(s1A, x1A[nt][1]);
        s0B = add_f16x2_sq_h2(s0B, x1B[nt][0]); s1B = add_f16x2_sq_h2(s1B, x1B[nt][1]);
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));
    {
        const uint4* g2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g2 = __ldg(&g2_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g2.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g2.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g2.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g2.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g2.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g2.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g2.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g2.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g2.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g2.w)));
            uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
            uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
            }
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * (NT / 2) * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t hA0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hA1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB1[4] = { b14.x, b14.y, b14.z, b14.w };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 b01 = __ldg(&w1_mb[(kb * 2 + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
            mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
            mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
            mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
            uint4 b23 = __ldg(&w1_mb[(kb * 2 + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
            mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
            mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
            mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
        }
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[0]), swin_gelu_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[0]), swin_gelu_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[2]), swin_gelu_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[2]), swin_gelu_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[0]), swin_gelu_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[0]), swin_gelu_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[2]), swin_gelu_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[2]), swin_gelu_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[NT][2]) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < a.H && c0 >= 0 && c0 < a.W);
        const bool v1 = enabled && (r1 >= 0 && r1 < a.H && c1 >= 0 && c1 < a.W);
        const size_t ob0 = (size_t(r0) * a.W + c0) * C, ob1 = (size_t(r1) * a.W + c1) * C;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            if (v0) {
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]);
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]);
            }
            if (v1) {
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]);
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]);
            }
        }
    };
    store_win(winA, true, x1A);
    store_win(winB, hasB, x1B);
}

// WPW=1 zero-SMEM C=128 helpers (perfect 26-SM load balance when nwx*nwy <= 512!)
template <int C, int HEADS, int MLP>
__device__ __forceinline__ void swin_c128_body_wpw1(
    uint32_t x1[C / 8][2],
    const uint4* g1_u4, const uint4* g2_u4,
    const uint4* Wqk_u4, const uint4* Wv_u4, const uint2* B_h2,
    const uint4* Wp_u4, const uint4* bp_u4,
    const uint4* W1_u4, const uint4* b1_u4,
    const uint4* W2_u4, const uint4* b2_u4,
    __half2 s0_in, __half2 s1_in, int lane, int t)
{
    constexpr int KB = C / 32, NT = C / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0_in)) * INV_C + NORM_EPS));
    __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1_in)) * INV_C + NORM_EPS));
    uint4 a_reg[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g1 = __ldg(&g1_u4[kb * 4 + t]);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+0][0], inv0, g1.x), hmul2_g_u32(x1[4*kb+1][0], inv0, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+0][1], inv1, g1.x), hmul2_g_u32(x1[4*kb+1][1], inv1, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+2][0], inv0, g1.z), hmul2_g_u32(x1[4*kb+3][0], inv0, g1.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+2][1], inv1, g1.z), hmul2_g_u32(x1[4*kb+3][1], inv1, g1.w)));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1[4*kb+n][0] = add_f16x2(x1[4*kb+n][0], bpa[n]);
            x1[4*kb+n][1] = add_f16x2(x1[4*kb+n][1], bpa[n]);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint4* wq_hd = Wqk_u4 + size_t(hd) * KB * 2 * 32;
        const uint4* wv_hd = Wv_u4  + size_t(hd) * KB * 2 * 32;
        const uint2* Bh_hd = B_h2   + size_t(hd) * 2 * 32;
        const uint4* wp_hd = Wp_u4  + size_t(hd) * (NT / 2) * 32;
        uint32_t u0, u1, u2, u3;
        {
            uint32_t h0[4] = {}, h1[4] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 aa = a_reg[kb];
                uint4 b01 = __ldg(&wq_hd[(kb * 2 + 0) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[0], h1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, h0[0], h1[0]);
                mma_m16n8k32_f16_e4m3(h0[1], h1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, h0[1], h1[1]);
                uint4 b23 = __ldg(&wq_hd[(kb * 2 + 1) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[2], h1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, h0[2], h1[2]);
                mma_m16n8k32_f16_e4m3(h0[3], h1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, h0[3], h1[3]);
            }
            u0 = cvt_f16x4_to_e4m3x4(h0[0], h0[1]); u1 = cvt_f16x4_to_e4m3x4(h1[0], h1[1]);
            u2 = cvt_f16x4_to_e4m3x4(h0[2], h0[3]); u3 = cvt_f16x4_to_e4m3x4(h1[2], h1[3]);
        }
        uint2 B0h = __ldg(&Bh_hd[lane]), B1h = __ldg(&Bh_hd[32 + lane]);
        uint32_t s00_h, s01_h, s10_h, s11_h;
        mma_m16n8k32_f16_e4m3(s00_h, s01_h, u0, u1, u2, u3, u0, u2, B0h.x, B0h.y);
        mma_m16n8k32_f16_e4m3(s10_h, s11_h, u0, u1, u2, u3, u1, u3, B1h.x, B1h.y);
        uint32_t e00_u = softmax_q7_exp_h2(s00_h), e01_u = softmax_q7_exp_h2(s10_h);
        uint32_t e10_u = softmax_q7_exp_h2(s01_h), e11_u = softmax_q7_exp_h2(s11_h);
        __half2 e00h = *reinterpret_cast<__half2*>(&e00_u), e01h = *reinterpret_cast<__half2*>(&e01_u);
        __half2 e10h = *reinterpret_cast<__half2*>(&e10_u), e11h = *reinterpret_cast<__half2*>(&e11_u);
        __half2 sum0p = __hadd2(e00h, e01h), sum1p = __hadd2(e10h, e11h);
        sum0p = __hadd2(sum0p, __shfl_xor_sync(0xFFFFFFFFu, sum0p, 1)); sum0p = __hadd2(sum0p, __shfl_xor_sync(0xFFFFFFFFu, sum0p, 2));
        sum1p = __hadd2(sum1p, __shfl_xor_sync(0xFFFFFFFFu, sum1p, 1)); sum1p = __hadd2(sum1p, __shfl_xor_sync(0xFFFFFFFFu, sum1p, 2));
        float r0s, r1s;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0s) : "f"(fmaxf(__half2float(__hadd(__low2half(sum0p), __high2half(sum0p))), 1e-6f)));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1s) : "f"(fmaxf(__half2float(__hadd(__low2half(sum1p), __high2half(sum1p))), 1e-6f)));
        __half2 w0 = __float2half2_rn(r0s), w1 = __float2half2_rn(r1s);
        __half2 a0h = __hmul2(e00h, w0), a2h = __hmul2(e01h, w0), a1h = __hmul2(e10h, w1), a3h = __hmul2(e11h, w1);
        uint32_t att0 = *reinterpret_cast<uint32_t*>(&a0h), att1 = *reinterpret_cast<uint32_t*>(&a1h);
        uint32_t att2 = *reinterpret_cast<uint32_t*>(&a2h), att3 = *reinterpret_cast<uint32_t*>(&a3h);
        uint32_t o0, o1, o2, o3;
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t v0[2] = {}, v1[2] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 aa = a_reg[kb];
                uint4 bv = __ldg(&wv_hd[(kb * 2 + np) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(v0[0], v1[0], aa.x, aa.y, aa.z, aa.w, bv.x, bv.y, v0[0], v1[0]);
                mma_m16n8k32_f16_e4m3(v0[1], v1[1], aa.x, aa.y, aa.z, aa.w, bv.z, bv.w, v0[1], v1[1]);
            }
            uint16_t or0[2], or1[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t vb0 = movmatrix_m8n8_trans_b16(v0[j]);
                uint32_t vb1 = movmatrix_m8n8_trans_b16(v1[j]);
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                or0[j] = cvt_f16x2_to_e4m3x2(h0); or1[j] = cvt_f16x2_to_e4m3x2(h1);
            }
            if (np == 0) { o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16); o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16); }
            else         { o2 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16); o3 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16); }
        }
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&wp_hd[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], o0, o1, o2, o3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], o0, o1, o2, o3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }

    const __half2 h_zero = __float2half2_rn(0.0f);
    __half2 s0 = h_zero, s1 = h_zero;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { s0 = add_f16x2_sq_h2(s0, x1[nt][0]); s1 = add_f16x2_sq_h2(s1, x1[nt][1]); }
    inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0)) * INV_C + NORM_EPS));
    inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1)) * INV_C + NORM_EPS));
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g2 = __ldg(&g2_u4[kb * 4 + t]);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+0][0], inv0, g2.x), hmul2_g_u32(x1[4*kb+1][0], inv0, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+0][1], inv1, g2.x), hmul2_g_u32(x1[4*kb+1][1], inv1, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+2][0], inv0, g2.z), hmul2_g_u32(x1[4*kb+3][0], inv0, g2.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1[4*kb+2][1], inv1, g2.z), hmul2_g_u32(x1[4*kb+3][1], inv1, g2.w)));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1[4*kb+n][0] = add_f16x2(x1[4*kb+n][0], b2a[n]);
            x1[4*kb+n][1] = add_f16x2(x1[4*kb+n][1], b2a[n]);
        }
    }
    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * (NT / 2) * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t h0[4] = { b14.x, b14.y, b14.z, b14.w }, h1[4] = { b14.x, b14.y, b14.z, b14.w };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 aa = a_reg[kb];
            uint4 b01 = __ldg(&w1_mb[(kb * 2 + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(h0[0], h1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, h0[0], h1[0]);
            mma_m16n8k32_f16_e4m3(h0[1], h1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, h0[1], h1[1]);
            uint4 b23 = __ldg(&w1_mb[(kb * 2 + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(h0[2], h1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, h0[2], h1[2]);
            mma_m16n8k32_f16_e4m3(h0[3], h1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, h0[3], h1[3]);
        }
        uint32_t p0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(h0[0]), swin_gelu_h2(h0[1]));
        uint32_t p1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(h1[0]), swin_gelu_h2(h1[1]));
        uint32_t p2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(h0[2]), swin_gelu_h2(h0[3]));
        uint32_t p3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(h1[2]), swin_gelu_h2(h1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], p0, p1, p2, p3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], p0, p1, p2, p3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 16)
void bpl_swin_c128_wpw1_u4(const __grid_constant__ CubinSwinBlockU4ArgsL a) {
    constexpr int C = 128, KB = 4, NT = 16;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;
    const int wi = blockIdx.x;
    if (wi >= a.nwx * a.nwy) return;

    const uint8_t* x_in  = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*       x_out = reinterpret_cast<uint8_t*>(a.x_out);
    const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
    const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
    const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;

    uint32_t x1[NT][2];
    __half2 s0 = __float2half2_rn(0.0f), s1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
        uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
        uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
        uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
        uint32_t h0[4] = { cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                           cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16) };
        uint32_t h1[4] = { cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                           cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16) };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s0 = add_f16x2_sq_h2(s0, h0[n]); s1 = add_f16x2_sq_h2(s1, h1[n]);
            x1[4*kb+n][0] = h0[n]; x1[4*kb+n][1] = h1[n];
        }
    }
    swin_c128_body_wpw1<128, 4, 512>(
        x1,
        reinterpret_cast<const uint4*>(a.gamma1_h2), reinterpret_cast<const uint4*>(a.gamma2_h2),
        reinterpret_cast<const uint4*>(a.Wqk_u4),    reinterpret_cast<const uint4*>(a.Wv_u4),
        reinterpret_cast<const uint2*>(a.B_h2),      reinterpret_cast<const uint4*>(a.Wp_u4),
        reinterpret_cast<const uint4*>(a.bp_h2),     reinterpret_cast<const uint4*>(a.W1_u4),
        reinterpret_cast<const uint4*>(a.b1_h2),     reinterpret_cast<const uint4*>(a.W2_u4),
        reinterpret_cast<const uint4*>(a.b2_h2),     s0, s1, lane, t);

    const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
    const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
    const bool v0 = (r0 >= 0 && r0 < a.H && c0 >= 0 && c0 < a.W);
    const bool v1 = (r1 >= 0 && r1 < a.H && c1 >= 0 && c1 < a.W);
    const size_t ob0 = (size_t(r0) * a.W + c0) * C, ob1 = (size_t(r1) * a.W + c1) * C;
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        if (v0) {
            *reinterpret_cast<uint32_t*>(&x_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]);
            *reinterpret_cast<uint32_t*>(&x_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]);
        }
        if (v1) {
            *reinterpret_cast<uint32_t*>(&x_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]);
            *reinterpret_cast<uint32_t*>(&x_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 16)
void bpl_merge2_b0_wpw1_u4(const __grid_constant__ CubinMergeSwinArgsL a) {
    constexpr int C_IN = 96, C = 128, KB_IN = 3, KB = 4, NT = 16;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;
    const int wi = blockIdx.x;
    if (wi >= a.nwx * a.nwy) return;

    const uint8_t* s_in  = reinterpret_cast<const uint8_t*>(a.s_in);
    const uint4*   Wm    = reinterpret_cast<const uint4*>(a.Wm);
    const uint4*   bm_u4 = reinterpret_cast<const uint4*>(a.bm_h2);

    uint32_t x1[NT][2];
    #pragma unroll
    for (int gb = 0; gb < NT / 4; ++gb) {
        uint4 bh4 = __ldg(&bm_u4[gb * 4 + t]);
        uint32_t ba[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) { x1[4*gb+n][0] = ba[n]; x1[4*gb+n][1] = ba[n]; }
    }

    const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
    const uint32_t p0_base = (uint32_t(2 * mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wx * 4 - a.ox + (g & 3),  a.W))) * C_IN;
    const uint32_t p1_base = (uint32_t(2 * mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W))) * C_IN;
    const uint32_t row_stride = uint32_t(a.W_in) * C_IN;

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const uint32_t sp_off = ((sp >> 1) ? row_stride : 0u) + ((sp & 1) ? uint32_t(C_IN) : 0u);
        const uint8_t* s0 = s_in + p0_base + sp_off;
        const uint8_t* s1 = s_in + p1_base + sp_off;
        #pragma unroll
        for (int kb = 0; kb < KB_IN; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s0[off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s1[off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s0[off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s1[off1]);
            const int kt = sp * KB_IN + kb;
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint4 b = __ldg(&Wm[(kt * (NT / 2) + np) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], a0, a1, a2, a3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
                mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], a0, a1, a2, a3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
            }
        }
    }

    __half2 s0 = __float2half2_rn(0.0f), s1 = __float2half2_rn(0.0f);
    auto fp8_rt_pair = [&](uint32_t& h0, uint32_t& h1, __half2& ss) {
        __half2 hh0 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h0), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        __half2 hh1 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h1), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        uint32_t q = cvt_f16x4_to_e4m3x4(*reinterpret_cast<uint32_t*>(&hh0), *reinterpret_cast<uint32_t*>(&hh1));
        h0 = cvt_e4m3x2_to_f16x2(q & 0xFFFFu);
        h1 = cvt_e4m3x2_to_f16x2(q >> 16);
        ss = add_f16x2_sq_h2(ss, h0);
        ss = add_f16x2_sq_h2(ss, h1);
    };
    #pragma unroll
    for (int h = 0; h < NT / 2; ++h) {
        fp8_rt_pair(x1[2*h+0][0], x1[2*h+1][0], s0);
        fp8_rt_pair(x1[2*h+0][1], x1[2*h+1][1], s1);
    }

    swin_c128_body_wpw1<128, 4, 512>(
        x1,
        reinterpret_cast<const uint4*>(a.gamma1_h2), reinterpret_cast<const uint4*>(a.gamma2_h2),
        reinterpret_cast<const uint4*>(a.Wqk_u4),    reinterpret_cast<const uint4*>(a.Wv_u4),
        reinterpret_cast<const uint2*>(a.B_h2),      reinterpret_cast<const uint4*>(a.Wp_u4),
        reinterpret_cast<const uint4*>(a.bp_h2),     reinterpret_cast<const uint4*>(a.W1_u4),
        reinterpret_cast<const uint4*>(a.b1_h2),     reinterpret_cast<const uint4*>(a.W2_u4),
        reinterpret_cast<const uint4*>(a.b2_h2),     s0, s1, lane, t);

    uint8_t* x_out = reinterpret_cast<uint8_t*>(a.x_out);
    const int wi_s = blockIdx.x;
    const int wy_s = wi_s / a.nwx, wx_s = wi_s - wy_s * a.nwx;
    const int r0 = wy_s * 4 - a.oy + (g >> 2),  c0 = wx_s * 4 - a.ox + (g & 3);
    const int r1 = wy_s * 4 - a.oy + (g8 >> 2), c1 = wx_s * 4 - a.ox + (g8 & 3);
    const bool v0 = (r0 >= 0 && r0 < a.H && c0 >= 0 && c0 < a.W);
    const bool v1 = (r1 >= 0 && r1 < a.H && c1 >= 0 && c1 < a.W);
    const size_t ob0 = (size_t(r0) * a.W + c0) * C, ob1 = (size_t(r1) * a.W + c1) * C;
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        if (v0) {
            *reinterpret_cast<uint32_t*>(&x_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]);
            *reinterpret_cast<uint32_t*>(&x_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]);
        }
        if (v1) {
            *reinterpret_cast<uint32_t*>(&x_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]);
            *reinterpret_cast<uint32_t*>(&x_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]);
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 16)
void bpl_swin_expand_128_96_wpw1_u4(const __grid_constant__ CubinSwinExpandArgsL a) {
    constexpr int C = 128, KB = 4, NT = 16, C_OUT = 96, NT_OUT = 12;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;
    const int wi = blockIdx.x;
    if (wi >= a.nwx * a.nwy) return;

    const uint8_t* x_in  = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*       e_out = reinterpret_cast<uint8_t*>(a.e_out);
    const uint4*   We_u4 = reinterpret_cast<const uint4*>(a.We);
    const uint4*   be_u4 = reinterpret_cast<const uint4*>(a.be_h2);

    const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
    const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
    const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;

    uint32_t x1[NT][2];
    __half2 s0 = __float2half2_rn(0.0f), s1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
        uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
        uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
        uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
        uint32_t h0[4] = { cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                           cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16) };
        uint32_t h1[4] = { cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                           cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16) };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            s0 = add_f16x2_sq_h2(s0, h0[n]); s1 = add_f16x2_sq_h2(s1, h1[n]);
            x1[4*kb+n][0] = h0[n]; x1[4*kb+n][1] = h1[n];
        }
    }
    swin_c128_body_wpw1<128, 4, 512>(
        x1,
        reinterpret_cast<const uint4*>(a.gamma1_h2), reinterpret_cast<const uint4*>(a.gamma2_h2),
        reinterpret_cast<const uint4*>(a.Wqk_u4),    reinterpret_cast<const uint4*>(a.Wv_u4),
        reinterpret_cast<const uint2*>(a.B_h2),      reinterpret_cast<const uint4*>(a.Wp_u4),
        reinterpret_cast<const uint4*>(a.bp_h2),     reinterpret_cast<const uint4*>(a.W1_u4),
        reinterpret_cast<const uint4*>(a.b1_h2),     reinterpret_cast<const uint4*>(a.W2_u4),
        reinterpret_cast<const uint4*>(a.b2_h2),     s0, s1, lane, t);

    uint4 a_reg[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]));
    }
    const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
    const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
    const bool v0 = (r0 >= 0 && r0 < a.H && c0 >= 0 && c0 < a.W);
    const bool v1 = (r1 >= 0 && r1 < a.H && c1 >= 0 && c1 < a.W);
    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const uint4* we_sp  = We_u4 + size_t(sp) * KB * (NT_OUT / 2) * 32;
        const uint4* beh_sp = be_u4 + size_t(sp) * (C_OUT / 8);
        #pragma unroll
        for (int kb_o = 0; kb_o < C_OUT / 32; ++kb_o) {
            uint4 bh4 = __ldg(&beh_sp[kb_o * 4 + t]);
            uint32_t h0[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
            uint32_t h1[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 aa = a_reg[kb];
                uint4 b01 = __ldg(&we_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 0) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[0], h1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, h0[0], h1[0]);
                mma_m16n8k32_f16_e4m3(h0[1], h1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, h0[1], h1[1]);
                uint4 b23 = __ldg(&we_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 1) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[2], h1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, h0[2], h1[2]);
                mma_m16n8k32_f16_e4m3(h0[3], h1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, h0[3], h1[3]);
            }
            const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
            if (v0) {
                const size_t ob = (size_t(2 * r0 + dy) * a.W_out + (2 * c0 + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(h0[0], h0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(h0[2], h0[3]);
            }
            if (v1) {
                const size_t ob = (size_t(2 * r1 + dy) * a.W_out + (2 * c1 + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(h1[0], h1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(h1[2], h1[3]);
            }
        }
    }
}

// Generic Fused Swin + Expand (WPW=2, u4, movmatrix):
//   - b5 + expand2  (128 -> 96, HAS_SKIP = false)
//   - dec2 + expand1 (96 -> 64, HAS_SKIP = true)
//   - dec1 + expand0 (64 -> 32, HAS_SKIP = true)
template <int C, int HEADS, int MLP, bool HAS_SKIP, int C_OUT, bool DO_EXPAND = true>
__device__ __forceinline__ void swin_expand_fused_u4_impl(const CubinSwinExpandArgsL& a) {
    constexpr int KB = C / 32, NT = C / 8, NT_OUT = C_OUT / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4 smem_aB[KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    const uint8_t* x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    const uint8_t* skip_in   = reinterpret_cast<const uint8_t*>(a.skip_in);
    uint8_t*       e_out     = reinterpret_cast<uint8_t*>(a.e_out);
    const uint4*   Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*   Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*   B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*   Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*   bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*   W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*   b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*   W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*   b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);
    const uint4*   We        = reinterpret_cast<const uint4*>(a.We);
    const uint4*   be_u4     = reinterpret_cast<const uint4*>(a.be_h2);

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];
    const __half2 h_zero = __float2half2_rn(0.0f);

    auto load_win = [&](int wi, uint32_t x1[NT][2], __half2& ss0, __half2& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;
        ss0 = h_zero; ss1 = h_zero;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
            uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
            uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
            uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
            uint32_t h0[4] = { cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                               cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16) };
            uint32_t h1[4] = { cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                               cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16) };
            if constexpr (HAS_SKIP) {
                uint32_t s0a = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off0]);
                uint32_t s0b = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off1]);
                uint32_t s1a = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off0]);
                uint32_t s1b = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off1]);
                h0[0] = add_f16x2(h0[0], cvt_e4m3x2_to_f16x2(s0a & 0xFFFFu));
                h0[1] = add_f16x2(h0[1], cvt_e4m3x2_to_f16x2(s0a >> 16));
                h0[2] = add_f16x2(h0[2], cvt_e4m3x2_to_f16x2(s0b & 0xFFFFu));
                h0[3] = add_f16x2(h0[3], cvt_e4m3x2_to_f16x2(s0b >> 16));
                h1[0] = add_f16x2(h1[0], cvt_e4m3x2_to_f16x2(s1a & 0xFFFFu));
                h1[1] = add_f16x2(h1[1], cvt_e4m3x2_to_f16x2(s1a >> 16));
                h1[2] = add_f16x2(h1[2], cvt_e4m3x2_to_f16x2(s1b & 0xFFFFu));
                h1[3] = add_f16x2(h1[3], cvt_e4m3x2_to_f16x2(s1b >> 16));
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                ss0 = add_f16x2_sq_h2(ss0, h0[n]); ss1 = add_f16x2_sq_h2(ss1, h1[n]);
                x1[4 * kb + n][0] = h0[n]; x1[4 * kb + n][1] = h1[n];
            }
        }
    };
    __half2 s0A, s1A, s0B, s1B;
    load_win(winA, x1A, s0A, s1A);
    load_win(winB, x1B, s0B, s1B);
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));

    {
        const uint4* g1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g1 = __ldg(&g1_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g1.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g1.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g1.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g1.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g1.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g1.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g1.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g1.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g1.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g1.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g1.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g1.w)));
            uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
            uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
            }
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    s0A = h_zero; s1A = h_zero; s0B = h_zero; s1B = h_zero;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        s0A = add_f16x2_sq_h2(s0A, x1A[nt][0]); s1A = add_f16x2_sq_h2(s1A, x1A[nt][1]);
        s0B = add_f16x2_sq_h2(s0B, x1B[nt][0]); s1B = add_f16x2_sq_h2(s1B, x1B[nt][1]);
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));
    {
        const uint4* g2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 g2 = __ldg(&g2_u4[kb * 4 + t]);
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][0], inv0A, g2.x), hmul2_g_u32(x1A[4*kb+1][0], inv0A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+0][1], inv1A, g2.x), hmul2_g_u32(x1A[4*kb+1][1], inv1A, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][0], inv0A, g2.z), hmul2_g_u32(x1A[4*kb+3][0], inv0A, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[4*kb+2][1], inv1A, g2.z), hmul2_g_u32(x1A[4*kb+3][1], inv1A, g2.w)));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][0], inv0B, g2.x), hmul2_g_u32(x1B[4*kb+1][0], inv0B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+0][1], inv1B, g2.x), hmul2_g_u32(x1B[4*kb+1][1], inv1B, g2.y)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][0], inv0B, g2.z), hmul2_g_u32(x1B[4*kb+3][0], inv0B, g2.w)),
                cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[4*kb+2][1], inv1B, g2.z), hmul2_g_u32(x1B[4*kb+3][1], inv1B, g2.w)));
            uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
            uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
            }
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * (NT / 2) * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t hA0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hA1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB1[4] = { b14.x, b14.y, b14.z, b14.w };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 b01 = __ldg(&w1_mb[(kb * 2 + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
            mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
            mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
            mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
            uint4 b23 = __ldg(&w1_mb[(kb * 2 + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
            mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
            mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
            mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
        }
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[0]), swin_gelu_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[0]), swin_gelu_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[2]), swin_gelu_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[2]), swin_gelu_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[0]), swin_gelu_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[0]), swin_gelu_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[2]), swin_gelu_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[2]), swin_gelu_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }

    const int wyA = winA / a.nwx, wxA = winA - wyA * a.nwx;
    const int wyB = winB / a.nwx, wxB = winB - wyB * a.nwx;
    const int r0A = wyA * 4 - a.oy + (g >> 2),  c0A = wxA * 4 - a.ox + (g & 3);
    const int r1A = wyA * 4 - a.oy + (g8 >> 2), c1A = wxA * 4 - a.ox + (g8 & 3);
    const int r0B = wyB * 4 - a.oy + (g >> 2),  c0B = wxB * 4 - a.ox + (g & 3);
    const int r1B = wyB * 4 - a.oy + (g8 >> 2), c1B = wxB * 4 - a.ox + (g8 & 3);
    const bool v0A = (r0A >= 0 && r0A < a.H && c0A >= 0 && c0A < a.W);
    const bool v1A = (r1A >= 0 && r1A < a.H && c1A >= 0 && c1A < a.W);
    const bool v0B = hasB && (r0B >= 0 && r0B < a.H && c0B >= 0 && c0B < a.W);
    const bool v1B = hasB && (r1B >= 0 && r1B < a.H && c1B >= 0 && c1B < a.W);

    if constexpr (!DO_EXPAND) {
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            if (v0A) {
                const size_t ob = (size_t(r0A) * a.W + c0A) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]);
            }
            if (v1A) {
                const size_t ob = (size_t(r1A) * a.W + c1A) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]);
            }
            if (v0B) {
                const size_t ob = (size_t(r0B) * a.W + c0B) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]);
            }
            if (v1B) {
                const size_t ob = (size_t(r1B) * a.W + c1B) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]);
            }
        }
    } else {
        // Fused Expand epilogue (C -> 4 x C_OUT FP8)
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            aA[kb] = make_uint4(
                cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]),
                cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]),
                cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]),
                cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]));
            smem_aB[kb][lane] = make_uint4(
                cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]),
                cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]),
                cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]),
                cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]));
        }

        #pragma unroll 1
        for (int sp = 0; sp < 4; ++sp) {
            const int dy = sp >> 1, dx = sp & 1;
            const uint4* we_sp  = We    + size_t(sp) * KB * (NT_OUT / 2) * 32;
            const uint4* beh_sp = be_u4 + size_t(sp) * (C_OUT / 8);
            #pragma unroll
            for (int kb_o = 0; kb_o < C_OUT / 32; ++kb_o) {
                uint4 bh4 = __ldg(&beh_sp[kb_o * 4 + t]);
                uint32_t hA0[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
                uint32_t hA1[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
                uint32_t hB0[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
                uint32_t hB1[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 aa = aA[kb], ab = smem_aB[kb][lane];
                    uint4 b01 = __ldg(&we_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 0) * 32 + lane]);
                    mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
                    mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
                    mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
                    mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
                    uint4 b23 = __ldg(&we_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 1) * 32 + lane]);
                    mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
                    mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
                    mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
                    mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
                }
                const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
                if (v0A) {
                    const size_t ob = (size_t(2 * r0A + dy) * a.W_out + (2 * c0A + dx)) * C_OUT;
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]);
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]);
                }
                if (v1A) {
                    const size_t ob = (size_t(2 * r1A + dy) * a.W_out + (2 * c1A + dx)) * C_OUT;
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
                }
                if (v0B) {
                    const size_t ob = (size_t(2 * r0B + dy) * a.W_out + (2 * c0B + dx)) * C_OUT;
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]);
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]);
                }
                if (v1B) {
                    const size_t ob = (size_t(2 * r1B + dy) * a.W_out + (2 * c1B + dx)) * C_OUT;
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
                    *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 12)
void bpl_swin_expand_128_96_u4(const __grid_constant__ CubinSwinExpandArgsL a) {
    swin_expand_fused_u4_impl<128, 4, 512, false, 96>(a);
}

extern "C" __global__ __launch_bounds__(32, 12)
void bpl_swin_expand_96_64_u4(const __grid_constant__ CubinSwinExpandArgsL a) {
    swin_expand_fused_u4_impl<96, 4, 384, true, 64>(a);
}

extern "C" __global__ __launch_bounds__(32, 20)
void bpl_dec1_c64_u4(const __grid_constant__ CubinSwinExpandArgsL a) {
    swin_expand_fused_u4_impl<64, 2, 256, true, 64, false>(a);
}

// =============================================================================
// 6. Fused Preset L expand0 (64->32) + dec0_swin (C=32, H=2, M=128, HAS_SKIP)
//    + Direct 13-ch FP16 Decode -> compact 16B RenderFeat + RGBA8SN s_latent_out!
//    - Eliminates 32 MB (66 MB @ 4K Perf) e0 DRAM round-trip completely!
//    - 4 warps cooperate with 100% full M=16 Tensor Cores on 32 half-res tokens!
//    - 0 extra SMEM (4,096 B e0 unioned inside 4,608 B smem.out), 0 spills!
// =============================================================================
extern "C" __global__ __launch_bounds__(128, 6)
void bpl_dec0_swin_decode(const __grid_constant__ CubinDec0DecodeArgsL a) {
    constexpr int WARPS = 4;
    constexpr int C = 32, HEADS = 2, MLP = 128;
    constexpr int C_LOW = 64, KB_LOW = 2;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);
    constexpr float M_LOG2E = 1.4426950408889634f;
    constexpr float M_HALF_LOG2E = -0.7213475204444817f;

    union Dec0Smem {
        uint32_t e0[8][16][8];      // 8 wins x 16 pix (4 htok * 4 sp) x 32 B FP8 = 4096 B
        uint32_t out[WARPS][32][9]; // 4 warps x 32 pix x 9 uint32 = 4608 B
    };
    __shared__ Dec0Smem smem;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int win_base = blockIdx.x * 8;
    const int H_low = a.H >> 1, W_low = a.W >> 1;

    auto win_hr_base = [&](int wi, int& hx_b, int& hy_b) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int c0 = wx * 4 - a.ox, r0 = wy * 4 - a.oy;
        hx_b = (c0 < 0) ? 0 : ((c0 + 3 >= a.W) ? (W_low - 2) : (c0 >> 1));
        hy_b = (r0 < 0) ? 0 : ((r0 + 3 >= a.H) ? (H_low - 2) : (r0 >> 1));
    };

    // Phase 0: 4 warps cooperatively run expand0 (64 -> 4x32 FP8) at 100% full M=16 TC!
    {
        const uint8_t* dec1_in = reinterpret_cast<const uint8_t*>(a.x_in);
        const uint4*   We      = reinterpret_cast<const uint4*>(a.We);
        const uint4*   be_u4   = reinterpret_cast<const uint4*>(a.be_h2);

        const int grp     = wid >> 1;         // 0 -> local wins 0..3, 1 -> local wins 4..7
        const int sp_base = (wid & 1) * 2;    // even warp -> sp=0,1; odd warp -> sp=2,3
        const int lw0 = grp * 4 + (g >> 2);
        const int lw1 = grp * 4 + 2 + (g >> 2);
        const int ht  = g & 3;                // 2x2 half-res token index within window

        const int wi0 = min(win_base + lw0, total_wins - 1);
        const int wi1 = min(win_base + lw1, total_wins - 1);
        int hx0, hy0, hx1, hy1;
        win_hr_base(wi0, hx0, hy0);
        win_hr_base(wi1, hx1, hy1);
        const size_t b0 = (size_t(hy0 + (ht >> 1)) * W_low + (hx0 + (ht & 1))) * C_LOW;
        const size_t b1 = (size_t(hy1 + (ht >> 1)) * W_low + (hx1 + (ht & 1))) * C_LOW;

        uint4 a_hr[KB_LOW];
        #pragma unroll
        for (int kb = 0; kb < KB_LOW; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            a_hr[kb] = make_uint4(
                __ldg(reinterpret_cast<const uint32_t*>(&dec1_in[b0 + off0])),
                __ldg(reinterpret_cast<const uint32_t*>(&dec1_in[b1 + off0])),
                __ldg(reinterpret_cast<const uint32_t*>(&dec1_in[b0 + off1])),
                __ldg(reinterpret_cast<const uint32_t*>(&dec1_in[b1 + off1])));
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int sp = sp_base + k;
            const uint4* we_sp  = We    + size_t(sp) * KB_LOW * 2 * 32;
            const uint4* beh_sp = be_u4 + size_t(sp) * 4;
            uint4 bh4 = __ldg(&beh_sp[t]);
            uint32_t h0[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
            uint32_t h1[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
            #pragma unroll
            for (int kb = 0; kb < KB_LOW; ++kb) {
                uint4 aa = a_hr[kb];
                uint4 b01 = __ldg(&we_sp[(kb * 2 + 0) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[0], h1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, h0[0], h1[0]);
                mma_m16n8k32_f16_e4m3(h0[1], h1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, h0[1], h1[1]);
                uint4 b23 = __ldg(&we_sp[(kb * 2 + 1) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(h0[2], h1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, h0[2], h1[2]);
                mma_m16n8k32_f16_e4m3(h0[3], h1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, h0[3], h1[3]);
            }
            const int slot = ht * 4 + sp;
            smem.e0[lw0][slot][t]     = cvt_f16x4_to_e4m3x4(h0[0], h0[1]);
            smem.e0[lw0][slot][t + 4] = cvt_f16x4_to_e4m3x4(h0[2], h0[3]);
            smem.e0[lw1][slot][t]     = cvt_f16x4_to_e4m3x4(h1[0], h1[1]);
            smem.e0[lw1][slot][t + 4] = cvt_f16x4_to_e4m3x4(h1[2], h1[3]);
        }
    }
    __syncthreads();

    const int lwA  = wid * 2;
    const int lwB  = wid * 2 + 1;
    const int winA_raw = win_base + lwA;
    const bool hasA = (winA_raw < total_wins);
    const bool hasB = (winA_raw + 1) < total_wins;
    const int winA = hasA ? winA_raw : (total_wins - 1);
    const int winB = hasB ? (winA_raw + 1) : winA;

    const uint8_t* skip_in   = reinterpret_cast<const uint8_t*>(a.skip_in);
    const uint4*   Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*   Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*   B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*   Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*   bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*   W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*   b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*   W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*   b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    uint32_t x1A[4][2], x1B[4][2];
    const __half2 h_zero = __float2half2_rn(0.0f);
    auto load_win = [&](int lw, int wi, uint32_t x1[4][2], __half2& ss0, __half2& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        int hx_b, hy_b;
        win_hr_base(wi, hx_b, hy_b);
        const int r0_m = mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H);
        const int c0_m = mirror_dev(wx * 4 - a.ox + (g & 3),   a.W);
        const int r1_m = mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H);
        const int c1_m = mirror_dev(wx * 4 - a.ox + (g8 & 3),  a.W);
        const int slot0 = ((((r0_m >> 1) - hy_b) << 1) | ((c0_m >> 1) - hx_b)) * 4 + (((r0_m & 1) << 1) | (c0_m & 1));
        const int slot1 = ((((r1_m >> 1) - hy_b) << 1) | ((c1_m >> 1) - hx_b)) * 4 + (((r1_m & 1) << 1) | (c1_m & 1));
        uint32_t v0a = smem.e0[lw][slot0][t];
        uint32_t v0b = smem.e0[lw][slot0][t + 4];
        uint32_t v1a = smem.e0[lw][slot1][t];
        uint32_t v1b = smem.e0[lw][slot1][t + 4];

        const size_t b0 = (size_t(r0_m) * a.W + c0_m) * C;
        const size_t b1 = (size_t(r1_m) * a.W + c1_m) * C;
        const int off0 = t * 4, off1 = off0 + 16;
        uint32_t s0a = __ldg(reinterpret_cast<const uint32_t*>(&skip_in[b0 + off0]));
        uint32_t s0b = __ldg(reinterpret_cast<const uint32_t*>(&skip_in[b0 + off1]));
        uint32_t s1a = __ldg(reinterpret_cast<const uint32_t*>(&skip_in[b1 + off0]));
        uint32_t s1b = __ldg(reinterpret_cast<const uint32_t*>(&skip_in[b1 + off1]));
        uint32_t h0[4] = {
            add_f16x2(cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(s0a & 0xFFFFu)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v0a >> 16),     cvt_e4m3x2_to_f16x2(s0a >> 16)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(s0b & 0xFFFFu)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v0b >> 16),     cvt_e4m3x2_to_f16x2(s0b >> 16))
        };
        uint32_t h1[4] = {
            add_f16x2(cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(s1a & 0xFFFFu)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v1a >> 16),     cvt_e4m3x2_to_f16x2(s1a >> 16)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(s1b & 0xFFFFu)),
            add_f16x2(cvt_e4m3x2_to_f16x2(v1b >> 16),     cvt_e4m3x2_to_f16x2(s1b >> 16))
        };
        ss0 = h_zero; ss1 = h_zero;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            ss0 = add_f16x2_sq_h2(ss0, h0[n]); ss1 = add_f16x2_sq_h2(ss1, h1[n]);
            x1[n][0] = h0[n]; x1[n][1] = h1[n];
        }
    };
    __half2 s0A, s1A, s0B, s1B;
    load_win(lwA, winA, x1A, s0A, s1A);
    load_win(hasB ? lwB : lwA, winB, x1B, s0B, s1B);
    // Ensure all 4 warps finished reading smem.e0 before anyone writes smem.out!
    __syncthreads();
    if (!hasA) return;

    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));

    uint4 aA, aB;
    {
        const uint4* g1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
        uint4 g1 = __ldg(&g1_u4[t]);
        aA = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][0], inv0A, g1.x), hmul2_g_u32(x1A[1][0], inv0A, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][1], inv1A, g1.x), hmul2_g_u32(x1A[1][1], inv1A, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][0], inv0A, g1.z), hmul2_g_u32(x1A[3][0], inv0A, g1.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][1], inv1A, g1.z), hmul2_g_u32(x1A[3][1], inv1A, g1.w)));
        aB = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][0], inv0B, g1.x), hmul2_g_u32(x1B[1][0], inv0B, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][1], inv1B, g1.x), hmul2_g_u32(x1B[1][1], inv1B, g1.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][0], inv0B, g1.z), hmul2_g_u32(x1B[3][0], inv0B, g1.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][1], inv1B, g1.z), hmul2_g_u32(x1B[3][1], inv1B, g1.w)));
        uint4 bp4 = __ldg(&bp_u4[t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[n][0] = add_f16x2(x1A[n][0], bpa[n]); x1A[n][1] = add_f16x2(x1A[n][1], bpa[n]);
            x1B[n][0] = add_f16x2(x1B[n][0], bpa[n]); x1B[n][1] = add_f16x2(x1B[n][1], bpa[n]);
        }
    }

    #pragma unroll
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_c32_u4(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, aB, x1A, x1B, lane);
    }

    s0A = h_zero; s1A = h_zero; s0B = h_zero; s1B = h_zero;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        s0A = add_f16x2_sq_h2(s0A, x1A[nt][0]); s1A = add_f16x2_sq_h2(s1A, x1A[nt][1]);
        s0B = add_f16x2_sq_h2(s0B, x1B[nt][0]); s1B = add_f16x2_sq_h2(s1B, x1B[nt][1]);
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0A)) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1A)) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s0B)) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(h2_sum_f32(s1B)) * INV_C + NORM_EPS));
    {
        const uint4* g2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
        uint4 g2 = __ldg(&g2_u4[t]);
        aA = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][0], inv0A, g2.x), hmul2_g_u32(x1A[1][0], inv0A, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[0][1], inv1A, g2.x), hmul2_g_u32(x1A[1][1], inv1A, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][0], inv0A, g2.z), hmul2_g_u32(x1A[3][0], inv0A, g2.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1A[2][1], inv1A, g2.z), hmul2_g_u32(x1A[3][1], inv1A, g2.w)));
        aB = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][0], inv0B, g2.x), hmul2_g_u32(x1B[1][0], inv0B, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[0][1], inv1B, g2.x), hmul2_g_u32(x1B[1][1], inv1B, g2.y)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][0], inv0B, g2.z), hmul2_g_u32(x1B[3][0], inv0B, g2.w)),
            cvt_f16x4_to_e4m3x4(hmul2_g_u32(x1B[2][1], inv1B, g2.z), hmul2_g_u32(x1B[3][1], inv1B, g2.w)));
        uint4 b24 = __ldg(&b2_u4[t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[n][0] = add_f16x2(x1A[n][0], b2a[n]); x1A[n][1] = add_f16x2(x1A[n][1], b2a[n]);
            x1B[n][0] = add_f16x2(x1B[n][0], b2a[n]); x1B[n][1] = add_f16x2(x1B[n][1], b2a[n]);
        }
    }

    // MLP: only channels 0..15 (np == 0 -> x1[0..1]) are needed after MLP!
    // Wait: we still compute np=0..1 or ONLY np=0!
    // CHECK: dec0_swin outputs ch 0..12 ONLY — ch 16..31 are NEVER read by anything!
    // Skipping np == 1 in W2 saves 50% of W2 MMAs & weight reads with 0.0000 dB difference (exact)!
    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * 2 * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t hA0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hA1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t hB1[4] = { b14.x, b14.y, b14.z, b14.w };
        uint4 b01 = __ldg(&w1_mb[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aA.x, aA.y, aA.z, aA.w, b01.x, b01.y, hA0[0], hA1[0]);
        mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], aB.x, aB.y, aB.z, aB.w, b01.x, b01.y, hB0[0], hB1[0]);
        mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aA.x, aA.y, aA.z, aA.w, b01.z, b01.w, hA0[1], hA1[1]);
        mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], aB.x, aB.y, aB.z, aB.w, b01.z, b01.w, hB0[1], hB1[1]);
        uint4 b23 = __ldg(&w1_mb[1 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aA.x, aA.y, aA.z, aA.w, b23.x, b23.y, hA0[2], hA1[2]);
        mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], aB.x, aB.y, aB.z, aB.w, b23.x, b23.y, hB0[2], hB1[2]);
        mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aA.x, aA.y, aA.z, aA.w, b23.z, b23.w, hA0[3], hA1[3]);
        mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], aB.x, aB.y, aB.z, aB.w, b23.z, b23.w, hB0[3], hB1[3]);

        uint32_t pA0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[0]), swin_gelu_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[0]), swin_gelu_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA0[2]), swin_gelu_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hA1[2]), swin_gelu_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[0]), swin_gelu_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[0]), swin_gelu_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB0[2]), swin_gelu_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(swin_gelu_h2(hB1[2]), swin_gelu_h2(hB1[3]));

        uint4 b = __ldg(&w2_mb[0 * 32 + lane]);
        mma_m16n8k32_f16_e4m3(x1A[0][0], x1A[0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[0][0], x1A[0][1]);
        mma_m16n8k32_f16_e4m3(x1B[0][0], x1B[0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[0][0], x1B[0][1]);
        mma_m16n8k32_f16_e4m3(x1A[1][0], x1A[1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[1][0], x1A[1][1]);
        mma_m16n8k32_f16_e4m3(x1B[1][0], x1B[1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[1][0], x1B[1][1]);
    }

    // Scatter ch 0..15 for all 32 tokens (winA + winB) into smem.out[wid][0..31][0..7]
    smem.out[wid][g][2 * t + 0]      = x1A[0][0];
    smem.out[wid][g][2 * t + 1]      = x1A[1][0];
    smem.out[wid][g8][2 * t + 0]     = x1A[0][1];
    smem.out[wid][g8][2 * t + 1]     = x1A[1][1];
    smem.out[wid][16 + g][2 * t + 0] = x1B[0][0];
    smem.out[wid][16 + g][2 * t + 1] = x1B[1][0];
    smem.out[wid][16 + g8][2 * t + 0]= x1B[0][1];
    smem.out[wid][16 + g8][2 * t + 1]= x1B[1][1];
    __syncwarp();

    // All 32 lanes decode 1 pixel each in parallel! (recompute wi to keep 0 spills at 80 regs!)
    const int winA_s = blockIdx.x * 8 + wid * 2;
    const bool isB = (lane >= 16);
    const int wi = isB ? (winA_s + 1) : winA_s;
    if (wi >= a.nwx * a.nwy) return;
    const int tok = lane & 15;
    const int wy  = wi / a.nwx, wx = wi - wy * a.nwx;
    const int pr  = wy * 4 - a.oy + (tok >> 2);
    const int pc  = wx * 4 - a.ox + (tok & 3);
    if (pr < 0 || pr >= a.rh || pc < 0 || pc >= a.rw) return;

    // Native SM 12.0 MUFU.TANH.F16x2 direct decode (~100 fewer FP32/MUFU ops per pixel!)
    uint32_t u01 = smem.out[wid][lane][0];
    uint32_t u23 = smem.out[wid][lane][1];
    uint32_t u45 = smem.out[wid][lane][2];
    uint32_t u67 = smem.out[wid][lane][3];
    uint32_t u89 = smem.out[wid][lane][4];
    uint32_t uAB = smem.out[wid][lane][5];
    uint32_t uCD = smem.out[wid][lane][6];

    const __half2 h_half = __float2half2_rn(0.5f);
    // AjabGateOgate: sig(ch0)=gbar, sig(ch1)=bh via 0.5 + 0.5 * tanh(0.5 * x)
    __half2 s01 = __hfma2(tanh_approx_f16x2(__hmul2(*reinterpret_cast<const __half2*>(&u01), h_half)), h_half, h_half);
    float2 f01 = __half22float2(s01);
    uint32_t a0 = uint32_t(__float2uint_rn(__saturatef(f01.x) * 255.0f));
    uint32_t a1 = uint32_t(__float2uint_rn(__saturatef(f01.y) * 255.0f));

    // HiddenHistory (RGBA8SN): direct tanh(ch2..ch5) via 2x MUFU.TANH.F16x2
    float2 f23 = __half22float2(tanh_approx_f16x2(*reinterpret_cast<const __half2*>(&u23)));
    float2 f45 = __half22float2(tanh_approx_f16x2(*reinterpret_cast<const __half2*>(&u45)));
    int8_t lq0 = int8_t(rintf(fminf(fmaxf(f23.x, -1.0f), 1.0f) * 127.0f));
    int8_t lq1 = int8_t(rintf(fminf(fmaxf(f23.y, -1.0f), 1.0f) * 127.0f));
    int8_t lq2 = int8_t(rintf(fminf(fmaxf(f45.x, -1.0f), 1.0f) * 127.0f));
    int8_t lq3 = int8_t(rintf(fminf(fmaxf(f45.y, -1.0f), 1.0f) * 127.0f));

    // bo (sig(ch6)) + rho (tanh(dec0_T * ch12)) packed into 1 MUFU.TANH.F16x2!
    __half2 h6_12 = __halves2half2(__low2half(*reinterpret_cast<const __half2*>(&u67)),
                                   __low2half(*reinterpret_cast<const __half2*>(&uCD)));
    float2 t6_12 = __half22float2(tanh_approx_f16x2(__hmul2(h6_12, __floats2half2_rn(0.5f, a.dec0_T))));
    uint32_t a2 = uint32_t(__float2uint_rn(__saturatef(fmaf(0.5f, t6_12.x, 0.5f)) * 255.0f));
    float rho = t6_12.y;

    // MvecFactors: softmax3(ch7, ch8, ch9)
    float ch7 = __high2float(*reinterpret_cast<const __half2*>(&u67));
    float2 f89 = __half22float2(*reinterpret_cast<const __half2*>(&u89));
    float vm = fmaxf(fmaxf(ch7, f89.x), f89.y);
    float e0 = ex2_approx_f32((ch7   - vm) * M_LOG2E);
    float e1 = ex2_approx_f32((f89.x - vm) * M_LOG2E);
    float e2 = ex2_approx_f32((f89.y - vm) * M_LOG2E);
    float isum; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(isum) : "f"((e0 + e1) + e2));
    uint32_t b0 = uint32_t(__float2uint_rn(__saturatef(e0 * isum) * 255.0f));
    uint32_t b1 = uint32_t(__float2uint_rn(__saturatef(e1 * isum) * 255.0f));
    uint32_t b2 = uint32_t(__float2uint_rn(__saturatef(e2 * isum) * 255.0f));

    // Aniso sx, sy (ch10, ch11) via 1 MUFU.TANH.F16x2!
    __half2 sAB = __hfma2(tanh_approx_f16x2(__hmul2(*reinterpret_cast<const __half2*>(&uAB), h_half)), h_half, h_half);
    float2 sxy = __half22float2(__hmul2(__float2half2_rn(a.dec0_S), sAB));
    float sx = sxy.x, sy = sxy.y;

    uint32_t c0h = uint32_t(__half_as_ushort(__float2half_rn(M_HALF_LOG2E * (sx * sx))));
    uint32_t c1h = uint32_t(__half_as_ushort(__float2half_rn(M_HALF_LOG2E * (sy * sy))));
    uint32_t c2h = uint32_t(__half_as_ushort(__float2half_rn(-M_LOG2E * (sx * sy) * rho)));

    const size_t ridx = size_t(pr) * a.rw + pc;
    uint4* out_rf0 = reinterpret_cast<uint4*>(a.out_rf0);
    uint32_t w1 = c0h | (c1h << 16);
    uint32_t w2 = c2h | (b0 << 16) | (b1 << 24);
    uint32_t w3 = b2  | (a0 << 8)  | (a1 << 16) | (a2 << 24);
    out_rf0[ridx] = make_uint4(0u, w1, w2, w3);

    surf2Dwrite(make_char4(lq0, lq1, lq2, lq3), (cudaSurfaceObject_t)a.s_latent_out, pc * 4, pr);
}

// =============================================================================
// 7. 2-Vertical-Pixels/Thread Preset L Post Reconstruction
//    - Exact 4x4 (16-tap) anisotropic Gaussian splat (SplatMode = 0)
//    - Exact Linear-HDR history decode BEFORE blending (h1_100, h2_100)
//    - Direct D3D12/D3D11 SRV/UAV (zero interop, zero spills!)
// =============================================================================
template <bool kDecodeSrgb, int SplatMode = 0, bool k1TapHist = false, bool kSkipH2 = false>
__device__ __forceinline__ void bpl_post_recon_l_impl(const CubinPostReconArgsL& a) {
    // 4x4 splat worst-case tile (rx <= 0.75): 31*0.75 + 4 <= 28 cols, 14*0.75 + 4 <= 15 rows -> [16][28]
    __shared__ uint4   sm_h0[16][28];
    __shared__ uint2   sm_h1[16][28];
    __shared__ uint2   sm_mnf[16][28];
    __shared__ __half2 sm_mc[16][28];

    const int bx0 = blockIdx.x * 32;
    const int by0 = blockIdx.y * 16;

    constexpr int kLoHalo = (SplatMode == 2) ? 0 : 1;
    constexpr int kHiHalo = (SplatMode == 2) ? 1 : 2;
    const int tile_x0 = int(floorf((float(bx0) + 0.5f) * a.rx + a.jx - 0.5f)) - kLoHalo;
    const int tile_y0 = int(floorf((float(by0) + 0.5f) * a.ry + a.jy - 0.5f)) - kLoHalo;
    const int tile_x1 = int(floorf((float(min(bx0 + 31, a.dw - 1)) + 0.5f) * a.rx + a.jx - 0.5f)) + kHiHalo;
    const int tile_y1 = int(floorf((float(min(by0 + 15, a.dh - 1) & ~1) + 0.5f) * a.ry + a.jy - 0.5f)) + kHiHalo;
    const int nx_rf = min(tile_x1 - tile_x0 + 1, 28);
    const int ny_rf = min(tile_y1 - tile_y0 + 1, 16);

    const uint4* in_rf0       = reinterpret_cast<const uint4*>(a.in_rf0);
    const uint4* d_motion_col = reinterpret_cast<const uint4*>(a.d_motion_col);
    uint32_t*    disp_out_4b  = reinterpret_cast<uint32_t*>(a.disp_out_4b);
    const float* d_exp        = reinterpret_cast<const float*>(a.d_exp);

    const int rx_l = int(threadIdx.x);
    constexpr float INV255 = 1.0f / 255.0f;
    if (rx_l < nx_rf) {
        const int gx = max(0, min(tile_x0 + rx_l, a.rw - 1));
        for (int ry_l = int(threadIdx.y); ry_l < ny_rf; ry_l += 8) {
            const int gy = max(0, min(tile_y0 + ry_l, a.rh - 1));
            const size_t ridx = size_t(gy) * a.rw + gx;
            uint4 rf  = __ldg(&in_rf0[ridx]);
            uint4 mc4 = __ldg(&d_motion_col[ridx]);
            sm_mnf[ry_l][rx_l] = make_uint2(mc4.x, mc4.z);
            sm_mc[ry_l][rx_l]  = *reinterpret_cast<const __half2*>(&mc4.w);

            float3 ec = unpack_disp_11_11_10(mc4.y);
            __half2 ec_rg = __floats2half2_rn(ec.x, ec.y);
            uint32_t c02  = (rf.y & 0xFFFFu) | ((rf.z & 0xFFFFu) << 16);
            __half2 b01   = __floats2half2_rn(float((rf.z >> 16) & 0xFFu) * INV255, float((rf.z >> 24) & 0xFFu) * INV255);
            __half2 b2a0  = __floats2half2_rn(float(rf.w & 0xFFu) * INV255, float((rf.w >> 8) & 0xFFu) * INV255);
#if BPL_SKIP_DISP4B
            // 4-accumulator layout (bo is dead when disp_4b is skipped!):
            //   sm_h0 = { {ec.r, ec.g}, {ec.b, bh}, {b0, b1}, {b2, a0} }
            //   sm_h1 = { {c0, c2}, {c1, 0} }
            __half2 ec_bh = __floats2half2_rn(ec.z, float((rf.w >> 16) & 0xFFu) * INV255);
            sm_h0[ry_l][rx_l] = make_uint4(*reinterpret_cast<uint32_t*>(&ec_rg), *reinterpret_cast<uint32_t*>(&ec_bh),
                                           *reinterpret_cast<uint32_t*>(&b01),   *reinterpret_cast<uint32_t*>(&b2a0));
            sm_h1[ry_l][rx_l] = make_uint2(c02, rf.y & 0xFFFF0000u);
#else
            uint32_t ebh  = uint32_t(__half_as_ushort(__float2half_rn(ec.z)));
            // Pack {ec.b, c1} in h0.y and {c0, c2} in h0.z so c0*u^2 & c2*u fuse into 1 HMUL2!
            uint32_t ebc1 = ebh | (rf.y & 0xFFFF0000u);
            __half2 a12   = __floats2half2_rn(float((rf.w >> 16) & 0xFFu) * INV255, float((rf.w >> 24) & 0xFFu) * INV255);
            sm_h0[ry_l][rx_l] = make_uint4(*reinterpret_cast<uint32_t*>(&ec_rg), ebc1, c02, *reinterpret_cast<uint32_t*>(&b01));
            sm_h1[ry_l][rx_l] = make_uint2(*reinterpret_cast<uint32_t*>(&b2a0), *reinterpret_cast<uint32_t*>(&a12));
#endif
        }
    }
    __syncthreads();

    const int x = bx0 + int(threadIdx.x);
    const int y_even = by0 + int(threadIdx.y) * 2;
    const float e_cur = d_exp[0];
    const float e_prev_tmp = d_exp[1];
    const float er = (e_cur != e_prev_tmp) ? (e_cur / e_prev_tmp) : 1.0f;
    float3 Hh_sum = make_float3(0.0f, 0.0f, 0.0f);

    if (x < a.dw && y_even < a.dh) {
        const float px   = (float(x) + 0.5f) * a.rx + a.jx;
        const float py_e = (float(y_even) + 0.5f) * a.ry + a.jy;
        const float py_o = py_e + a.ry;
        const int ax = int(floorf(px - 0.5f));
        const int by = int(floorf(py_e - 0.5f));

        const int lx0 = (ax - 1) - tile_x0;
        const int ly0 = (by - 1) - tile_y0;
        const float u0f   = float(ax) - 0.5f - px;
        const float v0f_e = float(by) - 0.5f - py_e;
        const float v0f_o = v0f_e - a.ry;

        const __half u0 = __float2half_rn(u0f);
        const __half u1 = __float2half_rn(u0f + 1.0f);
        const __half u2 = __float2half_rn(u0f + 2.0f);
        const __half u3 = __float2half_rn(u0f + 3.0f);
        const __half u2_0 = __hmul(u0, u0);
        const __half u2_1 = __hmul(u1, u1);
        const __half u2_2 = __hmul(u2, u2);
        const __half u2_3 = __hmul(u3, u3);

        const __half2 h_zero   = __float2half2_rn(0.0f);
        const __half2 h_one    = __float2half2_rn(1.0f);

        __half2 Wsum_eo = h_zero;
        __half2 e_rg = h_zero, e_bw = h_zero, e_b01 = h_zero, e_b2a = h_zero, e_a12 = h_zero;
        __half2 o_rg = h_zero, o_bw = h_zero, o_b01 = h_zero, o_b2a = h_zero, o_a12 = h_zero;

        auto accum_pair = [&](int ly, int lx, __half2 u2_u, __half2 v_eo, __half2 v2_eo) {
            uint4 h0 = sm_h0[ly][lx];
            uint2 h1 = sm_h1[ly][lx];
#if BPL_SKIP_DISP4B
            __half2 c02u  = __hmul2(*reinterpret_cast<__half2*>(&h1.x), u2_u);
            __half2 c1_h2 = *reinterpret_cast<__half2*>(&h1.y);
            __half2 ex_eo = __hfma2(__high2half2(c1_h2), v2_eo,
                            __hfma2(__high2half2(c02u), v_eo, __low2half2(c02u)));
            __half2 w_eo = ex2_approx_f16x2(ex_eo);
            Wsum_eo = __hadd2(Wsum_eo, w_eo);

            __half2 we = __low2half2(w_eo);
            __half2 wo = __high2half2(w_eo);
            __half2 t_rg  = *reinterpret_cast<__half2*>(&h0.x);
            __half2 t_bbh = *reinterpret_cast<__half2*>(&h0.y);
            __half2 t_b01 = *reinterpret_cast<__half2*>(&h0.z);
            __half2 t_b2a = *reinterpret_cast<__half2*>(&h0.w);

            e_rg  = __hfma2(we, t_rg,  e_rg);   o_rg  = __hfma2(wo, t_rg,  o_rg);
            e_bw  = __hfma2(we, t_bbh, e_bw);   o_bw  = __hfma2(wo, t_bbh, o_bw);
            e_b01 = __hfma2(we, t_b01, e_b01);  o_b01 = __hfma2(wo, t_b01, o_b01);
            e_b2a = __hfma2(we, t_b2a, e_b2a);  o_b2a = __hfma2(wo, t_b2a, o_b2a);
#else
            __half2 ebc1 = *reinterpret_cast<__half2*>(&h0.y);
            __half2 c02u = __hmul2(*reinterpret_cast<__half2*>(&h0.z), u2_u);
            __half2 ex_eo = __hfma2(__high2half2(ebc1), v2_eo,
                            __hfma2(__high2half2(c02u), v_eo, __low2half2(c02u)));
            __half2 w_eo = ex2_approx_f16x2(ex_eo);
            Wsum_eo = __hadd2(Wsum_eo, w_eo);

            __half2 we = __low2half2(w_eo);
            __half2 wo = __high2half2(w_eo);
            __half2 t_rg  = *reinterpret_cast<__half2*>(&h0.x);
            __half2 t_b01 = *reinterpret_cast<__half2*>(&h0.w);
            __half2 t_b2a = *reinterpret_cast<__half2*>(&h1.x);
            __half2 t_a12 = *reinterpret_cast<__half2*>(&h1.y);

            e_rg  = __hfma2(we, t_rg,  e_rg);   o_rg  = __hfma2(wo, t_rg,  o_rg);
            e_bw  = __hfma2(we, ebc1,  e_bw);   o_bw  = __hfma2(wo, ebc1,  o_bw);
            e_b01 = __hfma2(we, t_b01, e_b01);  o_b01 = __hfma2(wo, t_b01, o_b01);
            e_b2a = __hfma2(we, t_b2a, e_b2a);  o_b2a = __hfma2(wo, t_b2a, o_b2a);
            e_a12 = __hfma2(we, t_a12, e_a12);  o_a12 = __hfma2(wo, t_a12, o_a12);
#endif
        };

        if constexpr (SplatMode == 0) {
            // Exact Preset L 4x4 (16-tap) anisotropic Gaussian splat (i, j in {-1, 0, +1, +2})
            const __half2 u2u_0 = __halves2half2(u2_0, u0);
            const __half2 u2u_1 = __halves2half2(u2_1, u1);
            const __half2 u2u_2 = __halves2half2(u2_2, u2);
            const __half2 u2u_3 = __halves2half2(u2_3, u3);
            __half2 v_eo = __floats2half2_rn(v0f_e, v0f_o);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = ly0 + j;
                accum_pair(ly, lx0 + 0, u2u_0, v_eo, v2_eo);
                accum_pair(ly, lx0 + 1, u2u_1, v_eo, v2_eo);
                accum_pair(ly, lx0 + 2, u2u_2, v_eo, v2_eo);
                accum_pair(ly, lx0 + 3, u2u_3, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        } else if constexpr (SplatMode == 1) {
            // Symmetrically-centered 3x3 (9-tap) anisotropic Gaussian splat around floor(px), floor(py_e)
            const int cx = int(floorf(px));
            const int cy = int(floorf(py_e));
            const int lxc = (cx - 1) - tile_x0;
            const int lyc = (cy - 1) - tile_y0;
            const float uc0f = float(cx) - 0.5f - px;
            const __half uc0 = __float2half_rn(uc0f);
            const __half uc1 = __float2half_rn(uc0f + 1.0f);
            const __half uc2 = __float2half_rn(uc0f + 2.0f);
            const __half2 u2u_0 = __halves2half2(__hmul(uc0, uc0), uc0);
            const __half2 u2u_1 = __halves2half2(__hmul(uc1, uc1), uc1);
            const __half2 u2u_2 = __halves2half2(__hmul(uc2, uc2), uc2);
            const float vc0f_e = float(cy) - 0.5f - py_e;
            __half2 v_eo = __floats2half2_rn(vc0f_e, vc0f_e - a.ry);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = lyc + j;
                accum_pair(ly, lxc + 0, u2u_0, v_eo, v2_eo);
                accum_pair(ly, lxc + 1, u2u_1, v_eo, v2_eo);
                accum_pair(ly, lxc + 2, u2u_2, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        } else if constexpr (SplatMode == 3) {
            // 12-tap octagonal splat: exact 4x4 minus the 4 far corners (0,0),(0,3),(3,0),(3,3) where u^2+v^2 >= 2.0
            const __half2 u2u_0 = __halves2half2(u2_0, u0);
            const __half2 u2u_1 = __halves2half2(u2_1, u1);
            const __half2 u2u_2 = __halves2half2(u2_2, u2);
            const __half2 u2u_3 = __halves2half2(u2_3, u3);
            __half2 v_eo = __floats2half2_rn(v0f_e, v0f_o);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = ly0 + j;
                if (j == 1 || j == 2) accum_pair(ly, lx0 + 0, u2u_0, v_eo, v2_eo);
                accum_pair(ly, lx0 + 1, u2u_1, v_eo, v2_eo);
                accum_pair(ly, lx0 + 2, u2u_2, v_eo, v2_eo);
                if (j == 1 || j == 2) accum_pair(ly, lx0 + 3, u2u_3, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        } else {
            // 2x2 (4-tap) anisotropic Gaussian splat (i, j in {0, +1})
            const __half2 u2u_1 = __halves2half2(u2_1, u1);
            const __half2 u2u_2 = __halves2half2(u2_2, u2);
            __half2 v_eo = __floats2half2_rn(v0f_e + 1.0f, v0f_o + 1.0f);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = ly0 + 1 + j;
                accum_pair(ly, lx0 + 1, u2u_1, v_eo, v2_eo);
                accum_pair(ly, lx0 + 2, u2u_2, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        }

        const int fx  = max(0, min(int(floorf(px)), a.rw - 1));
        const int flx = max(0, min(fx - tile_x0, nx_rf - 1));
        const float tx_mc = (px - 0.5f) - float(ax);
        const __half2 txh = __float2half2_rn(tx_mc);
        const int cx0 = max(0, min(lx0 + 1, nx_rf - 2));
        const float2 Wsum_f2 = __half22float2(Wsum_eo);

        struct PixPrep {
            float3  cbar_l2;
            __half  w2_h;
            float   bh2, bo2;
            float2  mv1, mv2;
            bool    oob1, oob2, has2;
        };
        auto prep_pixel = [&](int y, float py, int ay, float Wsum,
                              __half2 a_rg, __half2 a_bw, __half2 a_b01, __half2 a_b2a, __half2 a_a12) -> PixPrep {
            constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
            PixPrep r{};
            float invW; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(invW) : "f"(fmaxf(Wsum, 1e-4f)));
            const float invW_K = invW * INV_K;
            float2 rg_f = __half22float2(a_rg);
#if BPL_SKIP_DISP4B
            float2 b_bh = __half22float2(a_bw);
            r.cbar_l2 = make_float3(rg_f.x * invW_K, rg_f.y * invW_K, b_bh.x * invW_K);
            float bh_n = b_bh.y * invW;
#else
            r.cbar_l2 = make_float3(rg_f.x * invW_K, rg_f.y * invW_K, __low2float(a_bw) * invW_K);
            __half2 invWh = __float2half2_rn(invW);
            float2 bhbo = __half22float2(__hmul2(a_a12, invWh));
#endif
            float s0, s1, s2;
            if constexpr (kSkipH2) {
                // argmax(s0, s1, s2) is invariant to invW > 0 -> skip HMUL2 normalization!
                float2 raw01 = __half22float2(a_b01);
                s0 = raw01.x; s1 = raw01.y; s2 = __low2float(a_b2a);
            } else {
                __half2 invWh_s = __float2half2_rn(invW);
                float2 sig01 = __half22float2(__hmul2(a_b01, invWh_s));
                float2 sig2g = __half22float2(__hmul2(a_b2a, invWh_s));
                s0 = sig01.x; s1 = sig01.y; s2 = sig2g.x;
            }
            int first = 0, second = 1;
            float sv1 = s0, sv2 = s1;
            if (s1 > s0) { first = 1; second = 0; sv1 = s1; sv2 = s0; }
            if (s2 > sv1) { second = first; sv2 = sv1; first = 2; sv1 = s2; }
            else if (s2 > sv2) { second = 2; sv2 = s2; }

            float w2 = 0.0f;
            if constexpr (!kSkipH2) {
                float q1 = __saturatef(fmaf(1.1f, sv1, -0.05f));
                float q2 = __saturatef(fmaf(1.1f, sv2, -0.05f));
                float den = fmaxf(q1 + q2, 1e-10f);
                float inv_den; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_den) : "f"(den));
                w2 = q2 * inv_den;
                if (w2 < (k1TapHist ? 0.05f : (1.0f / 255.0f))) w2 = 0.0f;
            }

            const int fy  = max(0, min(int(floorf(py)), a.rh - 1));
            const int fly = max(0, min(fy - tile_y0, ny_rf - 1));

            r.oob1 = (a.reset != 0);
            r.oob2 = false;
            r.has2 = false;
            if (a.reset == 0) {
                uint2 mnf = sm_mnf[fly][flx];
                float2 mv_mc = make_float2(0.0f, 0.0f);
                if (first == 1 || (!kSkipH2 && w2 != 0.0f && second == 1)) {
                    __half2 tyh = __float2half2_rn((py - 0.5f) - float(ay));
                    int cy0 = max(0, min(ay - tile_y0, ny_rf - 2));
                    __half2 m00 = sm_mc[cy0    ][cx0    ], m10 = sm_mc[cy0    ][cx0 + 1];
                    __half2 m01 = sm_mc[cy0 + 1][cx0    ], m11 = sm_mc[cy0 + 1][cx0 + 1];
                    __half2 t0 = __hfma2(__hsub2(m10, m00), txh, m00);
                    __half2 t1 = __hfma2(__hsub2(m11, m01), txh, m01);
                    mv_mc = __half22float2(__hfma2(__hsub2(t1, t0), tyh, t0));
                }
                auto pick_mv = [&](int k) -> float2 {
                    if (k == 1) return mv_mc;
                    uint32_t raw = (k == 0) ? mnf.x : mnf.y;
                    return __half22float2(*reinterpret_cast<const __half2*>(&raw));
                };
                float2 mv1 = pick_mv(first);
                r.mv1  = make_float2(float(x) + 0.5f + mv1.x, float(y) + 0.5f + mv1.y);
                r.oob1 = !(r.mv1.x >= 0.0f && r.mv1.x <= float(a.dw) && r.mv1.y >= 0.0f && r.mv1.y <= float(a.dh));
                if constexpr (!kSkipH2) {
                    if (w2 != 0.0f) {
                        float2 mv2 = pick_mv(second);
                        r.mv2  = make_float2(float(x) + 0.5f + mv2.x, float(y) + 0.5f + mv2.y);
                        r.oob2 = !(r.mv2.x >= 0.0f && r.mv2.x <= float(a.dw) && r.mv2.y >= 0.0f && r.mv2.y <= float(a.dh));
                        r.has2 = !r.oob2;
                    }
                }
            } else {
                w2 = 0.0f;
            }
            r.w2_h = __float2half_rn(w2);
            float alpha = __saturatef(a.s_param * __high2float(a_b2a));
#if BPL_SKIP_DISP4B
            r.bh2 = fmaf(alpha, 1.0f - bh_n, bh_n);
            r.bo2 = r.bh2;
#else
            r.bh2 = fmaf(alpha, 1.0f - bhbo.x, bhbo.x);
            r.bo2 = fmaf(alpha, 1.0f - bhbo.y, bhbo.y);
#endif
            return r;
        };

        // Preset L exact linear-HDR history decode BEFORE blending!
        // h1_l2, h2_l2, and p.cbar_l2 are ALREADY in log2(1 + 100*e*c) units!
        auto finish_pixel = [&](int y, float py, const PixPrep& p, float3 h1_l2, float3 h2_l2) -> float3 {
            constexpr float K_R10 = (0.36f * 0.3010299956639812f) / 2.45f;
            const float one_m_er = 1.0f - er;

            float3 fb100 = make_float3(1.0f, 1.0f, 1.0f);
            if (p.oob1 || p.oob2) {
                int oob_fx = max(0, min(int(floorf(px)), a.rw - 1));
                int oob_fy = max(0, min(int(floorf(py)), a.rh - 1));
                float3 col = read_game_color_t<kDecodeSrgb>(a.h_col, int(a.col_bx) + oob_fx, int(a.col_by) + oob_fy,
                                                            a.inv_col_w, a.inv_col_h, a.inv_pre_exp);
                const float s100e = 100.0f * e_cur;
                fb100 = make_float3(fmaf(s100e, col.x, 1.0f), fmaf(s100e, col.y, 1.0f), fmaf(s100e, col.z, 1.0f));
            }
            float3 h1_100 = p.oob1 ? fb100 : make_float3(
                fmaf(ex2_approx_f32(h1_l2.x), er, one_m_er),
                fmaf(ex2_approx_f32(h1_l2.y), er, one_m_er),
                fmaf(ex2_approx_f32(h1_l2.z), er, one_m_er));

            const float w2 = __half2float(p.w2_h);
            float3 H100 = h1_100;
            if constexpr (!kSkipH2) {
                if (w2 != 0.0f) {
                    float3 h2_100 = p.oob2 ? fb100 : make_float3(
                        fmaf(ex2_approx_f32(h2_l2.x), er, one_m_er),
                        fmaf(ex2_approx_f32(h2_l2.y), er, one_m_er),
                        fmaf(ex2_approx_f32(h2_l2.z), er, one_m_er));
                    H100 = make_float3(
                        fmaf(w2, h2_100.x - h1_100.x, h1_100.x),
                        fmaf(w2, h2_100.y - h1_100.y, h1_100.y),
                        fmaf(w2, h2_100.z - h1_100.z, h1_100.z));
                }
            }

            float3 C100 = make_float3(
                ex2_approx_f32(p.cbar_l2.x),
                ex2_approx_f32(p.cbar_l2.y),
                ex2_approx_f32(p.cbar_l2.z));

            float3 dCH = make_float3(C100.x - H100.x, C100.y - H100.y, C100.z - H100.z);
            float3 Hh  = make_float3(fmaf(dCH.x, p.bh2, H100.x), fmaf(dCH.y, p.bh2, H100.y), fmaf(dCH.z, p.bh2, H100.z));

            float lhr = __saturatef(K_R10 * __log2f(fmaxf(Hh.x, 1.0f)));
            float lhg = __saturatef(K_R10 * __log2f(fmaxf(Hh.y, 1.0f)));
            float lhb = __saturatef(K_R10 * __log2f(fmaxf(Hh.z, 1.0f)));
            uint32_t ph = __float2uint_rn(lhr * 1023.0f)
                        | (__float2uint_rn(lhg * 1023.0f) << 10)
                        | (__float2uint_rn(lhb * 1023.0f) << 20);
            surf2Dwrite(ph, (cudaSurfaceObject_t)a.s_hist_out, x * 4, y);
#if !BPL_SKIP_DISP4B
            float3 Oh = make_float3(fmaf(dCH.x, p.bo2, H100.x), fmaf(dCH.y, p.bo2, H100.y), fmaf(dCH.z, p.bo2, H100.z));
            float lor  = __saturatef(K_R10 * __log2f(fmaxf(Oh.x, 1.0f)));
            float log_ = __saturatef(K_R10 * __log2f(fmaxf(Oh.y, 1.0f)));
            float lob  = __saturatef(K_R10 * __log2f(fmaxf(Oh.z, 1.0f)));
            uint32_t pd = __float2uint_rn(lor  * 2047.0f)
                        | (__float2uint_rn(log_ * 2047.0f) << 11)
                        | (__float2uint_rn(lob  * 1023.0f) << 22);
            disp_out_4b[size_t(y) * a.dw + x] = pd;
            return Hh;
#else
            return make_float3(lhr, lhg, lhb);
#endif
        };

        constexpr float K_R10_TO_LOG2 = 2.45f / (0.36f * 0.3010299956639812f);
        if constexpr (k1TapHist) {
            const bool has_o = (y_even + 1 < a.dh);
            PixPrep pe = prep_pixel(y_even, py_e, by, Wsum_f2.x, e_rg, e_bw, e_b01, e_b2a, e_a12);
            PixPrep po{};
            if (has_o) po = prep_pixel(y_even + 1, py_o, int(floorf(py_o - 0.5f)), Wsum_f2.y, o_rg, o_bw, o_b01, o_b2a, o_a12);
            float4 ce1{}, ce2{}, co1{}, co2{};
            if (a.reset == 0) {
                if (!pe.oob1) ce1 = d3d_tex2d(a.h_hist_prev, pe.mv1.x * a.inv_dw, pe.mv1.y * a.inv_dh);
                if (has_o && !po.oob1) co1 = d3d_tex2d(a.h_hist_prev, po.mv1.x * a.inv_dw, po.mv1.y * a.inv_dh);
                if (pe.has2) ce2 = d3d_tex2d(a.h_hist_prev, pe.mv2.x * a.inv_dw, pe.mv2.y * a.inv_dh);
                if (has_o && po.has2) co2 = d3d_tex2d(a.h_hist_prev, po.mv2.x * a.inv_dw, po.mv2.y * a.inv_dh);
            }
            Hh_sum = finish_pixel(y_even, py_e, pe,
                make_float3(K_R10_TO_LOG2 * ce1.x, K_R10_TO_LOG2 * ce1.y, K_R10_TO_LOG2 * ce1.z),
                make_float3(K_R10_TO_LOG2 * ce2.x, K_R10_TO_LOG2 * ce2.y, K_R10_TO_LOG2 * ce2.z));
            if (has_o) {
                float3 Hh_o = finish_pixel(y_even + 1, py_o, po,
                    make_float3(K_R10_TO_LOG2 * co1.x, K_R10_TO_LOG2 * co1.y, K_R10_TO_LOG2 * co1.z),
                    make_float3(K_R10_TO_LOG2 * co2.x, K_R10_TO_LOG2 * co2.y, K_R10_TO_LOG2 * co2.z));
                Hh_sum.x += Hh_o.x; Hh_sum.y += Hh_o.y; Hh_sum.z += Hh_o.z;
            }
        } else {
            const bool has_o = (y_even + 1 < a.dh);
            PixPrep pe = prep_pixel(y_even, py_e, by, Wsum_f2.x, e_rg, e_bw, e_b01, e_b2a, e_a12);
            Catmull5TC tce{};
            float4 cte{}, cle{}, cce{}, cre{}, cbe{}, c2e{};
            if (a.reset == 0) {
                if (!pe.oob1) {
                    tce = catmull5_tc(a.inv_dw, a.inv_dh, pe.mv1.x, pe.mv1.y);
                    cte = d3d_tex2d(a.h_hist_prev, tce.x12, tce.y0);
                    cle = d3d_tex2d(a.h_hist_prev, tce.x0,  tce.y12);
                    cce = d3d_tex2d(a.h_hist_prev, tce.x12, tce.y12);
                    cre = d3d_tex2d(a.h_hist_prev, tce.x3,  tce.y12);
                    cbe = d3d_tex2d(a.h_hist_prev, tce.x12, tce.y3);
                }
                if (pe.has2) c2e = d3d_tex2d(a.h_hist_prev, pe.mv2.x * a.inv_dw, pe.mv2.y * a.inv_dh);
            }
            // Hide odd-pixel prep behind even-pixel 5-tap TEX latency!
            PixPrep po{};
            if (has_o) po = prep_pixel(y_even + 1, py_o, int(floorf(py_o - 0.5f)), Wsum_f2.y, o_rg, o_bw, o_b01, o_b2a, o_a12);
            float3 h1e = make_float3(0.0f, 0.0f, 0.0f), h2e = make_float3(0.0f, 0.0f, 0.0f);
            if (a.reset == 0) {
                if (!pe.oob1) {
                    h1e = catmull5_eval_log2(tce.fxy, tce.sxy, cte, cle, cce, cre, cbe);
                    h1e = make_float3(fminf(fmaxf(h1e.x, 0.0f), 27.68f), fminf(fmaxf(h1e.y, 0.0f), 27.68f), fminf(fmaxf(h1e.z, 0.0f), 27.68f));
                }
                if (pe.has2) h2e = make_float3(K_R10_TO_LOG2 * c2e.x, K_R10_TO_LOG2 * c2e.y, K_R10_TO_LOG2 * c2e.z);
            }
            Catmull5TC tco{};
            float4 cto{}, clo{}, cco{}, cro{}, cbo{}, c2o{};
            if (has_o && a.reset == 0) {
                if (!po.oob1) {
                    tco = catmull5_tc(a.inv_dw, a.inv_dh, po.mv1.x, po.mv1.y);
                    cto = d3d_tex2d(a.h_hist_prev, tco.x12, tco.y0);
                    clo = d3d_tex2d(a.h_hist_prev, tco.x0,  tco.y12);
                    cco = d3d_tex2d(a.h_hist_prev, tco.x12, tco.y12);
                    cro = d3d_tex2d(a.h_hist_prev, tco.x3,  tco.y12);
                    cbo = d3d_tex2d(a.h_hist_prev, tco.x12, tco.y3);
                }
                if (po.has2) c2o = d3d_tex2d(a.h_hist_prev, po.mv2.x * a.inv_dw, po.mv2.y * a.inv_dh);
            }
            // Hide odd-pixel 5-tap TEX latency behind even-pixel finish_pixel (MUFU + surf2Dwrite)!
            Hh_sum = finish_pixel(y_even, py_e, pe, h1e, h2e);
            if (has_o) {
                float3 h1o = make_float3(0.0f, 0.0f, 0.0f), h2o = make_float3(0.0f, 0.0f, 0.0f);
                if (a.reset == 0) {
                    if (!po.oob1) {
                        h1o = catmull5_eval_log2(tco.fxy, tco.sxy, cto, clo, cco, cro, cbo);
                        h1o = make_float3(fminf(fmaxf(h1o.x, 0.0f), 27.68f), fminf(fmaxf(h1o.y, 0.0f), 27.68f), fminf(fmaxf(h1o.z, 0.0f), 27.68f));
                    }
                    if (po.has2) h2o = make_float3(K_R10_TO_LOG2 * c2o.x, K_R10_TO_LOG2 * c2o.y, K_R10_TO_LOG2 * c2o.z);
                }
                float3 Hh_o = finish_pixel(y_even + 1, py_o, po, h1o, h2o);
                Hh_sum.x += Hh_o.x; Hh_sum.y += Hh_o.y; Hh_sum.z += Hh_o.z;
            }
        }
    }

    float mr = 0.25f * (Hh_sum.x + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.x, 1));
    float mg = 0.25f * (Hh_sum.y + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.y, 1));
    float mb = 0.25f * (Hh_sum.z + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.z, 1));
    if ((x & 1) == 0 && (x + 1) < a.dw && (y_even + 1) < a.dh) {
#if !BPL_SKIP_DISP4B
        surf2Dwrite(pack_r10_from_100(mr, mg, mb), (cudaSurfaceObject_t)a.s_reduced_out, (x >> 1) * 4, y_even >> 1);
#else
        uint32_t pr = __float2uint_rn(__saturatef(mr) * 1023.0f)
                    | (__float2uint_rn(__saturatef(mg) * 1023.0f) << 10)
                    | (__float2uint_rn(__saturatef(mb) * 1023.0f) << 20);
        surf2Dwrite(pr, (cudaSurfaceObject_t)a.s_reduced_out, (x >> 1) * 4, y_even >> 1);
#endif
    }
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_post_recon_l_hdr(const __grid_constant__ CubinPostReconArgsL a) {
    bpl_post_recon_l_impl<false, BPL_POST_SPLAT_MODE, BPL_POST_1TAP != 0, BPL_POST_SKIP_H2 != 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_post_recon_l_sdr(const __grid_constant__ CubinPostReconArgsL a) {
    bpl_post_recon_l_impl<true, BPL_POST_SPLAT_MODE, BPL_POST_1TAP != 0, BPL_POST_SKIP_H2 != 0>(a);
}

// =============================================================================
// 8. 1-Pass 2D-Tiled Separable 5-Tap Output Filter -> Direct D3D12/D3D11 UAV!
// =============================================================================
template <bool kSpecializeEncodeSrgb, int kOutFmtKind>
__device__ __forceinline__ void bpl_output_filter_impl(const CubinOutputFilterArgsL& a) {
#if BPL_OUT_TEX_MODE > 0
    const int ox = blockIdx.x * 32 + threadIdx.x;
    const int oy0 = blockIdx.y * 16 + threadIdx.y;
    if (ox >= a.ow) return;
    const float inv_dw = 1.0f / float(a.dw);
    const float inv_dh = 1.0f / float(a.dh);
    const float inv_e = 1.0f / reinterpret_cast<const float*>(a.d_exp)[0];
    constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
    const float out_scale = 0.01f * inv_e * a.pre_exp;
    const float out_bias  = -out_scale;
    const float cx = 1.5f * float(ox) + 0.75f;
    const float u  = cx * inv_dw;
    const int gx = int(a.out_bx) + ox;
    const cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;

    const int oy1 = oy0 + 8;
    const bool v0 = (oy0 < a.oh);
    const bool v1 = (oy1 < a.oh);
    float4 s0{}, s1{};
    if (v0) s0 = d3d_tex2d(a.h_hist_out, u, (1.5f * float(oy0) + 0.75f) * inv_dh);
    if (v1) s1 = d3d_tex2d(a.h_hist_out, u, (1.5f * float(oy1) + 0.75f) * inv_dh);
    auto write_pix = [&](int oy, float4 s) {
        const int gy = int(a.out_by) + oy;
        float r = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(2.45f * s.x, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float g = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(2.45f * s.y, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float b = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(2.45f * s.z, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        const bool do_srgb = kSpecializeEncodeSrgb ? false : (a.encode_srgb != 0);
        if (do_srgb) { r = lin_to_srgb(fminf(r, 1.0f)); g = lin_to_srgb(fminf(g, 1.0f)); b = lin_to_srgb(fminf(b, 1.0f)); }
        const int fmt_kind = (kOutFmtKind >= 0) ? kOutFmtKind : a.out_fmt_kind;
        switch (fmt_kind) {
            case 0: {
                __half2 o01 = __floats2half2_rn(r, g), o23 = __floats2half2_rn(b, 1.0f);
                ushort4 out_h;
                out_h.x = *reinterpret_cast<uint16_t*>(&o01); out_h.y = *(reinterpret_cast<uint16_t*>(&o01) + 1);
                out_h.z = *reinterpret_cast<uint16_t*>(&o23); out_h.w = *(reinterpret_cast<uint16_t*>(&o23) + 1);
                surf2Dwrite(out_h, s_out, gx * 8, gy); break;
            }
            case 1: surf2Dwrite(pack_f11(r) | (pack_f11(g) << 11) | (pack_f10(b) << 22), s_out, gx * 4, gy); break;
            case 2: surf2Dwrite(uint32_t(__float2uint_rn(__saturatef(r)*1023.f)) | (uint32_t(__float2uint_rn(__saturatef(g)*1023.f))<<10) | (uint32_t(__float2uint_rn(__saturatef(b)*1023.f))<<20) | (3u<<30), s_out, gx * 4, gy); break;
            case 3: surf2Dwrite(make_uchar4(uint8_t(__float2uint_rn(__saturatef(r)*255.f)), uint8_t(__float2uint_rn(__saturatef(g)*255.f)), uint8_t(__float2uint_rn(__saturatef(b)*255.f)), 255), s_out, gx * 4, gy); break;
            case 4: surf2Dwrite(make_uchar4(uint8_t(__float2uint_rn(__saturatef(b)*255.f)), uint8_t(__float2uint_rn(__saturatef(g)*255.f)), uint8_t(__float2uint_rn(__saturatef(r)*255.f)), 255), s_out, gx * 4, gy); break;
            case 5: surf2Dwrite(make_float4(r, g, b, 1.0f), s_out, gx * 16, gy); break;
            case 6: surf2Dwrite(make_ushort4(uint16_t(__float2uint_rn(__saturatef(r)*65535.f)), uint16_t(__float2uint_rn(__saturatef(g)*65535.f)), uint16_t(__float2uint_rn(__saturatef(b)*65535.f)), 65535), s_out, gx * 8, gy); break;
            default: break;
        }
    };
    if (v0) write_pix(oy0, s0);
    if (v1) write_pix(oy1, s1);
#else
    __shared__ __half2 smem_in_rg[28][53];
    __shared__ __half2 smem_in_b2[14][53];
    __shared__ __half2 smem_h_rg[28][33];
    __shared__ __half2 smem_h_b2[14][33];

    const uint32_t* disp_4b = reinterpret_cast<const uint32_t*>(a.disp_4b);
    const float inv_e = 1.0f / reinterpret_cast<const float*>(a.d_exp)[0];
    const int ox0 = blockIdx.x * 32;
    const int oy0 = blockIdx.y * 16;
    const int in_x0 = 3 * (ox0 >> 1) - 2;
    const int in_y0 = 3 * (oy0 >> 1) - 2;

    const int tid = threadIdx.y * 32 + threadIdx.x;
    const bool interior = (in_x0 >= 0) && (in_x0 + 52 <= a.dw) && (in_y0 >= 0) && (in_y0 + 28 <= a.dh) && ((a.dw & 1) == 0);

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int qidx = tid + iter * 256;
        if (qidx < 364) {
            int r = (qidx * 2521) >> 16;
            int cx2 = (qidx - r * 26) * 2;
            uint32_t p00, p01, p10, p11;
            if (interior) {
                const uint32_t* row0 = disp_4b + size_t(in_y0 + 2 * r) * a.dw + (in_x0 + cx2);
                const uint32_t* row1 = row0 + a.dw;
                uint2 u0 = __ldg(reinterpret_cast<const uint2*>(row0));
                uint2 u1 = __ldg(reinterpret_cast<const uint2*>(row1));
                p00 = u0.x; p01 = u0.y; p10 = u1.x; p11 = u1.y;
            } else {
                int gy0 = max(0, min(in_y0 + 2 * r,     a.dh - 1));
                int gy1 = max(0, min(in_y0 + 2 * r + 1, a.dh - 1));
                int gx0 = max(0, min(in_x0 + cx2,       a.dw - 1));
                int gx1 = max(0, min(in_x0 + cx2 + 1,   a.dw - 1));
                p00 = __ldg(&disp_4b[size_t(gy0) * a.dw + gx0]);
                p01 = __ldg(&disp_4b[size_t(gy0) * a.dw + gx1]);
                p10 = __ldg(&disp_4b[size_t(gy1) * a.dw + gx0]);
                p11 = __ldg(&disp_4b[size_t(gy1) * a.dw + gx1]);
            }
            float3 v00 = unpack_disp_11_11_10(p00);
            float3 v01 = unpack_disp_11_11_10(p01);
            float3 v10 = unpack_disp_11_11_10(p10);
            float3 v11 = unpack_disp_11_11_10(p11);
            smem_in_rg[2 * r    ][cx2    ] = __floats2half2_rn(v00.x, v00.y);
            smem_in_rg[2 * r    ][cx2 + 1] = __floats2half2_rn(v01.x, v01.y);
            smem_in_rg[2 * r + 1][cx2    ] = __floats2half2_rn(v10.x, v10.y);
            smem_in_rg[2 * r + 1][cx2 + 1] = __floats2half2_rn(v11.x, v11.y);
            smem_in_b2[r][cx2    ] = __floats2half2_rn(v00.z, v10.z);
            smem_in_b2[r][cx2 + 1] = __floats2half2_rn(v01.z, v11.z);
        }
    }
    __syncthreads();

    const int lx = threadIdx.x;
    const int ox = ox0 + lx;
    const int cx_rel = (3 * (lx >> 1) + 2 * (lx & 1)) + 2;
    const float* wx_f = (lx & 1) ? a.w_odd : a.w_even;
    __half2 wx2[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) wx2[i] = __float2half2_rn(wx_f[i]);

    for (int r = threadIdx.y; r < 14; r += 8) {
        const int ly0 = 2 * r;
        const int ly1 = ly0 + 1;
        __half2 rg0 = smem_in_rg[ly0][cx_rel - 2];
        __half2 rg1 = smem_in_rg[ly1][cx_rel - 2];
        __half2 b2  = smem_in_b2[r  ][cx_rel - 2];

        __half2 acc0 = __hmul2(wx2[0], rg0), lo0 = rg0, hi0 = rg0;
        __half2 acc1 = __hmul2(wx2[0], rg1), lo1 = rg1, hi1 = rg1;
        __half2 accb = __hmul2(wx2[0], b2),  lob = b2,  hib = b2;
        #pragma unroll
        for (int k = 1; k < 5; ++k) {
            __half2 t0 = smem_in_rg[ly0][cx_rel - 2 + k];
            __half2 t1 = smem_in_rg[ly1][cx_rel - 2 + k];
            __half2 tb = smem_in_b2[r  ][cx_rel - 2 + k];
            acc0 = __hfma2(wx2[k], t0, acc0); lo0 = __hmin2(lo0, t0); hi0 = __hmax2(hi0, t0);
            acc1 = __hfma2(wx2[k], t1, acc1); lo1 = __hmin2(lo1, t1); hi1 = __hmax2(hi1, t1);
            accb = __hfma2(wx2[k], tb, accb); lob = __hmin2(lob, tb); hib = __hmax2(hib, tb);
        }
        smem_h_rg[ly0][lx] = __hmin2(__hmax2(acc0, lo0), hi0);
        smem_h_rg[ly1][lx] = __hmin2(__hmax2(acc1, lo1), hi1);
        smem_h_b2[r  ][lx] = __hmin2(__hmax2(accb, lob), hib);
    }
    __syncthreads();

    if (ox >= a.ow) return;
    const float* wy_f = (threadIdx.y & 1) ? a.w_odd : a.w_even;
    __half2 wy2[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) wy2[i] = __float2half2_rn(wy_f[i]);
    constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
    const float out_scale = 0.01f * inv_e * a.pre_exp;
    const float out_bias  = -out_scale;

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        int dy = threadIdx.y + step * 8;
        int oy = oy0 + dy;
        if (oy >= a.oh) continue;
        int cy_start = 3 * (dy >> 1) + 2 * (dy & 1);
        int r0 = cy_start >> 1;

        __half2 rg0 = smem_h_rg[cy_start][lx];
        __half2 acc_rg = __hmul2(wy2[0], rg0), lo_rg = rg0, hi_rg = rg0;
        #pragma unroll
        for (int k = 1; k < 5; ++k) {
            __half2 rg = smem_h_rg[cy_start + k][lx];
            acc_rg = __hfma2(wy2[k], rg, acc_rg);
            lo_rg = __hmin2(lo_rg, rg); hi_rg = __hmax2(hi_rg, rg);
        }

        __half2 bp0 = smem_h_b2[r0    ][lx];
        __half2 bp1 = smem_h_b2[r0 + 1][lx];
        __half2 bp2 = smem_h_b2[r0 + 2][lx];
        __half bt[5];
        if ((cy_start & 1) == 0) {
            bt[0] = __low2half(bp0); bt[1] = __high2half(bp0);
            bt[2] = __low2half(bp1); bt[3] = __high2half(bp1);
            bt[4] = __low2half(bp2);
        } else {
            bt[0] = __high2half(bp0); bt[1] = __low2half(bp1);
            bt[2] = __high2half(bp1); bt[3] = __low2half(bp2);
            bt[4] = __high2half(bp2);
        }
        __half acc_b = __hmul(__low2half(wy2[0]), bt[0]);
        __half lo_b = bt[0], hi_b = bt[0];
        #pragma unroll
        for (int k = 1; k < 5; ++k) {
            acc_b = __hfma(__low2half(wy2[k]), bt[k], acc_b);
            lo_b = __hmin(lo_b, bt[k]); hi_b = __hmax(hi_b, bt[k]);
        }

        const int gx = int(a.out_bx) + ox;
        const int gy = int(a.out_by) + oy;
        const cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;

        __half2 q_rg = __hmin2(__hmax2(acc_rg, lo_rg), hi_rg);
        __half  q_b  = __hmin(__hmax(acc_b, lo_b), hi_b);
        float2 qrg = __half22float2(q_rg);
        float  qb  = __half2float(q_b);

        float r = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(qrg.x, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float g = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(qrg.y, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float b = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(qb,    1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);

        const bool do_srgb = kSpecializeEncodeSrgb ? false : (a.encode_srgb != 0);
        if (do_srgb) {
            r = lin_to_srgb(fminf(r, 1.0f));
            g = lin_to_srgb(fminf(g, 1.0f));
            b = lin_to_srgb(fminf(b, 1.0f));
        }

        const int fmt_kind = (kOutFmtKind >= 0) ? kOutFmtKind : a.out_fmt_kind;
        switch (fmt_kind) {
            case 0: {
                __half2 o01 = __floats2half2_rn(r, g), o23 = __floats2half2_rn(b, 1.0f);
                ushort4 out_h;
                out_h.x = *reinterpret_cast<uint16_t*>(&o01); out_h.y = *(reinterpret_cast<uint16_t*>(&o01) + 1);
                out_h.z = *reinterpret_cast<uint16_t*>(&o23); out_h.w = *(reinterpret_cast<uint16_t*>(&o23) + 1);
                surf2Dwrite(out_h, s_out, gx * 8, gy); break;
            }
            case 1: surf2Dwrite(pack_f11(r) | (pack_f11(g) << 11) | (pack_f10(b) << 22), s_out, gx * 4, gy); break;
            case 2: surf2Dwrite(uint32_t(__float2uint_rn(__saturatef(r)*1023.f)) | (uint32_t(__float2uint_rn(__saturatef(g)*1023.f))<<10) | (uint32_t(__float2uint_rn(__saturatef(b)*1023.f))<<20) | (3u<<30), s_out, gx * 4, gy); break;
            case 3: surf2Dwrite(make_uchar4(uint8_t(__float2uint_rn(__saturatef(r)*255.f)), uint8_t(__float2uint_rn(__saturatef(g)*255.f)), uint8_t(__float2uint_rn(__saturatef(b)*255.f)), 255), s_out, gx * 4, gy); break;
            case 4: surf2Dwrite(make_uchar4(uint8_t(__float2uint_rn(__saturatef(b)*255.f)), uint8_t(__float2uint_rn(__saturatef(g)*255.f)), uint8_t(__float2uint_rn(__saturatef(r)*255.f)), 255), s_out, gx * 4, gy); break;
            case 5: surf2Dwrite(make_float4(r, g, b, 1.0f), s_out, gx * 16, gy); break;
            case 6: surf2Dwrite(make_ushort4(uint16_t(__float2uint_rn(__saturatef(r)*65535.f)), uint16_t(__float2uint_rn(__saturatef(g)*65535.f)), uint16_t(__float2uint_rn(__saturatef(b)*65535.f)), 65535), s_out, gx * 8, gy); break;
            default: break;
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_output_filter_hdr_f16(const __grid_constant__ CubinOutputFilterArgsL a) {
    bpl_output_filter_impl<true, 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_output_filter_hdr_r11(const __grid_constant__ CubinOutputFilterArgsL a) {
    bpl_output_filter_impl<true, 1>(a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpl_output_filter_gen(const __grid_constant__ CubinOutputFilterArgsL a) {
    bpl_output_filter_impl<false, -1>(a);
}
