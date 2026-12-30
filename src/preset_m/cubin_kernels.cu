// Blackwell SM 12.0 Pure-CUDA FP8 Preset M CUBIN Kernels (NVAPI Native D3D12 Path).
// Compiled to PTX -> patched with `.target sm_120, texmode_independent` -> ptxas -arch=sm_120.
// Every texture read uses explicit 2-handle (TIC, TSC) PTX tex.2d matching NvAPI_D3D12_GetCudaTextureObject!
#include "cubin_args.h"
#ifndef BPM_USE_NVFP4_MLP
#define BPM_USE_NVFP4_MLP 0
#endif
#ifndef BPM_NVFP4_STAGE_MASK
#define BPM_NVFP4_STAGE_MASK 0x1F
#endif
#if BPM_USE_NVFP4_MLP
#include "nvfp4_mlp.cuh"
#endif
#include "kernels_swin_wpw2.cuh"

#include <cuda_fp16.h>
#include <cstdint>

#ifndef BPM_V13A_APPROX
#define BPM_V13A_APPROX 0
#endif

#ifndef BPM_V13B_SKIP_U
#define BPM_V13B_SKIP_U 0
#endif
#ifndef BPM_V13B_SPLAT_MODE
#define BPM_V13B_SPLAT_MODE 2
#endif
#ifndef BPM_SKIP_DISP4B
#define BPM_SKIP_DISP4B 0
#endif
#ifndef BPM_OUT_TEX_MODE
#define BPM_OUT_TEX_MODE 0
#endif
#ifndef BPM_POST_MUFU_EXP
#define BPM_POST_MUFU_EXP 0
#endif

namespace bpm_cubin {

using namespace bpm;

// =============================================================================
// 1. SM 12.0 texmode_independent & Math Helpers
// =============================================================================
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

__device__ __forceinline__ float3 read_game_color(
    uint32_t h_col, int gx, int gy, float inv_w, float inv_h, float inv_pre_exp, int decode_srgb)
{
    return decode_srgb ? read_game_color_t<true>(h_col, gx, gy, inv_w, inv_h, inv_pre_exp)
                       : read_game_color_t<false>(h_col, gx, gy, inv_w, inv_h, inv_pre_exp);
}

__device__ __forceinline__ int reflect_dev(int p, int n) {
    p = abs(p);
    if (p >= n) p = 2 * n - p - 2;
    return max(0, min(p, n - 1));
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Zero-MUFU IEEE-754 log2(x) for x > 0 (quartic minimax on [1,2), max err 0.000146 = 0.013 LSB @ 11b)
__device__ __forceinline__ float fast_log2_fma(float x) {
    uint32_t u = __float_as_uint(x);
    float e = float(int(u >> 23) - 127);
    float t = __uint_as_float((u & 0x007FFFFFu) | 0x3F800000u) - 1.0f;
    return fmaf(t, fmaf(t, fmaf(t, fmaf(-0.0832289f, t, 0.3218538f), -0.6771900f), 1.4384189f), e);
}

// Zero-MUFU IEEE-754 exp2(x) for x in [0, 28] (cubic minimax on [0,1), max rel err 0.000088)
__device__ __forceinline__ float fast_exp2_pos_fma(float x) {
    float xf = floorf(x);
    int n = int(xf);
    float f = x - xf;
    float p = fmaf(f, fmaf(f, fmaf(0.0771191f, f, 0.2275644f), 0.6951461f), 1.0f);
    return __uint_as_float(__float_as_uint(p) + (uint32_t(n) << 23));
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

__device__ __forceinline__ uint32_t pack_r10_from_100_fma(float r100, float g100, float b100) {
    constexpr float K_R10 = (0.36f * 0.3010299956639812f) / 2.45f;
    uint32_t ir = __float2uint_rn(__saturatef(K_R10 * fast_log2_fma(fmaxf(r100, 1e-4f))) * 1023.0f);
    uint32_t ig = __float2uint_rn(__saturatef(K_R10 * fast_log2_fma(fmaxf(g100, 1e-4f))) * 1023.0f);
    uint32_t ib = __float2uint_rn(__saturatef(K_R10 * fast_log2_fma(fmaxf(b100, 1e-4f))) * 1023.0f);
    return ir | (ig << 10) | (ib << 20);
}

__device__ __forceinline__ uint32_t pack_r10_from_100(float r100, float g100, float b100) {
    constexpr float K_R10 = (0.36f * 0.3010299956639812f) / 2.45f;
    uint32_t ir = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(r100, 1e-4f))) * 1023.0f);
    uint32_t ig = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(g100, 1e-4f))) * 1023.0f);
    uint32_t ib = __float2uint_rn(__saturatef(K_R10 * __log2f(fmaxf(b100, 1e-4f))) * 1023.0f);
    return ir | (ig << 10) | (ib << 20);
}

__device__ __forceinline__ uint32_t pack_r10_from_log(float r, float g, float b) {
    constexpr float INV245 = 1.0f / 2.45f;
    uint32_t ir = __float2uint_rn(__saturatef(r * INV245) * 1023.0f);
    uint32_t ig = __float2uint_rn(__saturatef(g * INV245) * 1023.0f);
    uint32_t ib = __float2uint_rn(__saturatef(b * INV245) * 1023.0f);
    return ir | (ig << 10) | (ib << 20);
}

__device__ __forceinline__ uint32_t pack_disp11_from_100(float r100, float g100, float b100) {
    constexpr float K_D = (0.36f * 0.3010299956639812f) / 2.45f;
    uint32_t ir = __float2uint_rn(__saturatef(K_D * __log2f(fmaxf(r100, 1e-4f))) * 2047.0f);
    uint32_t ig = __float2uint_rn(__saturatef(K_D * __log2f(fmaxf(g100, 1e-4f))) * 2047.0f);
    uint32_t ib = __float2uint_rn(__saturatef(K_D * __log2f(fmaxf(b100, 1e-4f))) * 1023.0f);
    return ir | (ig << 11) | (ib << 22);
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

struct Catmull5TC {
    float x0, x12, x3;
    float y0, y12, y3;
    __half2 fxy;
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
    return tc;
}

__device__ __forceinline__ float3 catmull5_eval(
    __half2 fxy, float4 c_top, float4 c_lft, float4 c_ctr, float4 c_rgt, float4 c_bot)
{
    const __half2 h_one = __float2half2_rn(1.0f);
    __half2 omfxy = __hsub2(h_one, fxy);
    __half2 sxy   = __hmul2(__float2half2_rn(0.5f), __hmul2(fxy, omfxy));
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
    float inv   = 2.45f * fmaf(sxsy, sxsy + 1.0f, 1.0f);
    return make_float3(
        fmaf(w_tb.x, c_top.x, fmaf(w_lr.x, c_lft.x, fmaf(w_ctr, c_ctr.x, fmaf(w_lr.y, c_rgt.x, w_tb.y * c_bot.x)))) * inv,
        fmaf(w_tb.x, c_top.y, fmaf(w_lr.x, c_lft.y, fmaf(w_ctr, c_ctr.y, fmaf(w_lr.y, c_rgt.y, w_tb.y * c_bot.y)))) * inv,
        fmaf(w_tb.x, c_top.z, fmaf(w_lr.x, c_lft.z, fmaf(w_ctr, c_ctr.z, fmaf(w_lr.y, c_rgt.z, w_tb.y * c_bot.z)))) * inv);
}

__device__ __forceinline__ float3 sample_hist_catmull5_d3d(uint32_t h_hist, float inv_dw, float inv_dh, float qx, float qy) {
    Catmull5TC tc = catmull5_tc(inv_dw, inv_dh, qx, qy);
    float4 c_top = d3d_tex2d(h_hist, tc.x12, tc.y0);
    float4 c_lft = d3d_tex2d(h_hist, tc.x0,  tc.y12);
    float4 c_ctr = d3d_tex2d(h_hist, tc.x12, tc.y12);
    float4 c_rgt = d3d_tex2d(h_hist, tc.x3,  tc.y12);
    float4 c_bot = d3d_tex2d(h_hist, tc.x12, tc.y3);
    return catmull5_eval(tc.fxy, c_top, c_lft, c_ctr, c_rgt, c_bot);
}

__device__ __forceinline__ SwinKernelParams make_swin_params_from_args(const CubinSwinBlockArgs& a) {
    SwinKernelParams p{};
    p.gamma1_h2 = reinterpret_cast<const uint32_t*>(a.gamma1_h2);
    p.gamma2_h2 = reinterpret_cast<const uint32_t*>(a.gamma2_h2);
    p.Wqk       = reinterpret_cast<const uint2*>(a.Wqk);
    p.Wv        = reinterpret_cast<const uint2*>(a.Wv);
    p.B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    p.Wp        = reinterpret_cast<const uint2*>(a.Wp);
    p.bp_h2     = reinterpret_cast<const uint32_t*>(a.bp_h2);
    p.W1        = reinterpret_cast<const uint2*>(a.W1);
    p.b1_h2     = reinterpret_cast<const uint32_t*>(a.b1_h2);
    p.W2        = reinterpret_cast<const uint2*>(a.W2);
    p.b2_h2     = reinterpret_cast<const uint32_t*>(a.b2_h2);
    return p;
}

__device__ __forceinline__ SwinU4Params make_swin_u4_params_from_args(
    uint64_t gamma1_h2, uint64_t gamma2_h2, uint64_t Wqk_u4, uint64_t Wv_u4,
    uint64_t B_h2, uint64_t Wp_u4, uint64_t bp_h2, uint64_t W1_u4,
    uint64_t b1_h2, uint64_t W2_u4, uint64_t b2_h2)
{
    SwinU4Params p{};
    p.gamma1_h2 = reinterpret_cast<const uint32_t*>(gamma1_h2);
    p.gamma2_h2 = reinterpret_cast<const uint32_t*>(gamma2_h2);
    p.Wqk_u4    = reinterpret_cast<const uint4*>(Wqk_u4);
    p.Wv_u4     = reinterpret_cast<const uint4*>(Wv_u4);
    p.B_h2      = reinterpret_cast<const uint2*>(B_h2);
    p.Wp_u4     = reinterpret_cast<const uint4*>(Wp_u4);
    p.bp_h2     = reinterpret_cast<const uint32_t*>(bp_h2);
    p.W1_u4     = reinterpret_cast<const uint4*>(W1_u4);
    p.b1_h2     = reinterpret_cast<const uint32_t*>(b1_h2);
    p.W2_u4     = reinterpret_cast<const uint4*>(W2_u4);
    p.b2_h2     = reinterpret_cast<const uint32_t*>(b2_h2);
    return p;
}

} // namespace bpm_cubin

using namespace bpm;
using namespace bpm_cubin;

// =============================================================================
// 2. Clear Temporal State (init / resize)
// =============================================================================
extern "C" __global__ void bpm_clear_temporal(const __grid_constant__ CubinClearTemporalArgs a) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x == 0 && y == 0) {
        float* exp_p = reinterpret_cast<float*>(a.d_exp);
        exp_p[0] = 1.0f;
        exp_p[1] = 1.0f;
        *reinterpret_cast<float*>(a.d_exp_sum) = 0.0f;
        *reinterpret_cast<uint32_t*>(a.d_exp_cnt) = 0u;
        uint32_t* bsync = reinterpret_cast<uint32_t*>(a.d_bsync);
        bsync[0] = 0u;
        bsync[1] = 0u;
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
__device__ __forceinline__ void bpm_exposure_fused_impl(const CubinExpFusedArgs& a) {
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
void bpm_exposure_fused_hdr(const __grid_constant__ CubinExpFusedArgs a) {
    bpm_exposure_fused_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void bpm_exposure_fused_sdr(const __grid_constant__ CubinExpFusedArgs a) {
    bpm_exposure_fused_impl<true>(a);
}

extern "C" __global__ void bpm_exposure_finish(const __grid_constant__ CubinExpFinishArgs a) {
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
// 4. Fused enc0_motion + enc0_project (WARPS=4, __syncwarp()-only, 0 spills!)
// =============================================================================
template <bool kDecodeSrgb>
__device__ __forceinline__ void bpm_enc0_fused_impl(const CubinEnc0Args& a) {
    constexpr int WARPS = 4;
    __shared__ float   smem_d[WARPS][10][10];
    __shared__ __half2 smem_mv[WARPS][10][10];
    __shared__ uint8_t smem_q[WARPS][16][80];

    const int H = a.fh >> 1, Wf = a.fw >> 1;
    const int ntx = (Wf + 3) >> 2, nty = (H + 3) >> 2;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;

    const int tidx = blockIdx.x * WARPS + wid;
    if (tidx >= ntx * nty) return;
    const int ty = tidx / ntx, tx = tidx - ty * ntx;

    const int px0 = tx * 8;
    const int py0 = ty * 8;
    const bool interior = (px0 + 7 < a.rw) && (py0 + 7 < a.rh);

    const float* d_exp = reinterpret_cast<const float*>(a.d_exp);
    const float e_cur  = d_exp[0];
    const float e_prev = d_exp[1];
    const float eratio = e_cur / e_prev;
    const bool same_exp = (fabsf(eratio - 1.0f) <= 1e-4f);

    uint4*   motion_col_out = reinterpret_cast<uint4*>(a.d_motion_col);
    uint8_t* feat_out       = reinterpret_cast<uint8_t*>(a.d_enc0);
    const uint4* W          = reinterpret_cast<const uint4*>(a.d_W);
    const uint4* b_u4       = reinterpret_cast<const uint4*>(a.d_b_h2);
    const uint8_t* T_tab    = reinterpret_cast<const uint8_t*>(a.d_T_tab);

    auto read_depth = [&](int gx, int gy) -> float {
        float d = d3d_tex2d(a.h_dep, (float(int(a.dep_bx) + gx) + 0.5f) * a.inv_dep_w,
                                     (float(int(a.dep_by) + gy) + 0.5f) * a.inv_dep_h).x;
        if (!isfinite(d)) d = 0.0f;
        return a.depth_inverted ? d : (1.0f - d);
    };

    auto read_scaled_mv = [&](int gx, int gy) -> __half2 {
        int sx = (a.mv_w == a.rw) ? gx : min(a.mv_w - 1, max(0, int((float(gx) + 0.5f) * (float(a.mv_w) / float(a.rw)))));
        int sy = (a.mv_h == a.rh) ? gy : min(a.mv_h - 1, max(0, int((float(gy) + 0.5f) * (float(a.mv_h) / float(a.rh)))));
        float4 m4 = d3d_tex2d(a.h_mv, (float(int(a.mv_bx) + sx) + 0.5f) * a.inv_mv_w,
                                      (float(int(a.mv_by) + sy) + 0.5f) * a.inv_mv_h);
        float vx = isfinite(m4.x) ? fminf(fmaxf(fmaf(m4.x, a.mv_sx, a.mv_jit_dx), -8192.0f), 8192.0f) : 0.0f;
        float vy = isfinite(m4.y) ? fminf(fmaxf(fmaf(m4.y, a.mv_sy, a.mv_jit_dy), -8192.0f), 8192.0f) : 0.0f;
        return __floats2half2_rn(a.kx * vx, a.ky * vy);
    };

    if (interior) {
        #pragma unroll
        for (int i = lane; i < 100; i += 32) {
            int dy = i / 10;
            int dx = i - dy * 10;
            int gx = max(0, min(px0 - 1 + dx, a.rw - 1));
            int gy = max(0, min(py0 - 1 + dy, a.rh - 1));
            smem_d[wid][dy][dx]  = read_depth(gx, gy);
            smem_mv[wid][dy][dx] = read_scaled_mv(gx, gy);
        }
        __syncwarp();
    }

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        int idx64 = pass * 32 + lane;
        int tok = idx64 >> 2, sp = idx64 & 3;
        int oy = ty * 4 + (tok >> 2), ox = tx * 4 + (tok & 3);
        int px = min(ox, Wf - 1) * 2 + (sp & 1);
        int py = min(oy, H - 1) * 2 + (sp >> 1);
        int xr = interior ? px : reflect_dev(px, a.rw);
        int yr = interior ? py : reflect_dev(py, a.rh);
        size_t ridx = size_t(yr) * a.rw + xr;

        float4 col4 = d3d_tex2d(a.h_col, (float(int(a.col_bx) + xr) + 0.5f) * a.inv_col_w,
                                         (float(int(a.col_by) + yr) + 0.5f) * a.inv_col_h);

        __half2 mc_h, mn_h, mf_h;
        if (interior) {
            int lx = (px - px0) + 1;
            int ly = (py - py0) + 1;
            int nlx = lx, nly = ly, flx = lx, fly = ly;
            float d0 = smem_d[wid][ly][lx];
            float lo_v = d0, hi_v = d0;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    float dv = smem_d[wid][ly + dy][lx + dx];
                    if (dv < lo_v) { lo_v = dv; flx = lx + dx; fly = ly + dy; }
                    if (dv > hi_v) { hi_v = dv; nlx = lx + dx; nly = ly + dy; }
                }
            }
            mc_h = smem_mv[wid][ly][lx];
            mn_h = smem_mv[wid][nly][nlx];
            mf_h = smem_mv[wid][fly][flx];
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

        if constexpr (kDecodeSrgb) {
            col4.x = srgb_to_lin(col4.x);
            col4.y = srgb_to_lin(col4.y);
            col4.z = srgb_to_lin(col4.z);
        }
        float c0 = enc_color_in(sanitize_pos(col4.x * a.inv_pre_exp), e_cur);
        float c1 = enc_color_in(sanitize_pos(col4.y * a.inv_pre_exp), e_cur);
        float c2 = enc_color_in(sanitize_pos(col4.z * a.inv_pre_exp), e_cur);
        if (interior || (px < a.rw && py < a.rh && ox < Wf && oy < H)) {
            uint32_t mn_u = *reinterpret_cast<const uint32_t*>(&mn_h);
            motion_col_out[ridx] = make_uint4(
                mn_u,
                pack_e_11_11_10(c0, c1, c2),
                *reinterpret_cast<const uint32_t*>(&mf_h),
                *reinterpret_cast<const uint32_t*>(&mc_h));
            surf2Dwrite(mn_u, (cudaSurfaceObject_t)a.s_mhist_out, xr * 4, yr);
        }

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
#if BPM_V13A_APPROX >= 2
        const bool need_c = false;
        const bool need_f = false;
#elif BPM_V13A_APPROX == 1
        const bool need_c = !(mc.x == mn.x && mc.y == mn.y);
        const bool need_f = false;
#else
        const bool need_c = !(mc.x == mn.x && mc.y == mn.y);
        const bool need_f = !(mf.x == mc.x && mf.y == mc.y) && !(mf.x == mn.x && mf.y == mn.y);
#endif

        float4 sn{}, sc{}, sf{}, su{}, mold{}, lat{};
        if (ok_n) {
            sn  = d3d_tex2d(a.h_reduced, p_near.x * a.inv_dw, p_near.y * a.inv_dh);
            lat = d3d_tex2d(a.h_latent_prev, (p_near.x * a.inv_kx + a.jpx) * a.inv_rw,
                                             (p_near.y * a.inv_ky + a.jpy) * a.inv_rh);
        }
        if (need_c && ok_c) sc = d3d_tex2d(a.h_reduced, p_center.x * a.inv_dw, p_center.y * a.inv_dh);
        if (need_f && ok_f) sf = d3d_tex2d(a.h_reduced, p_far.x    * a.inv_dw, p_far.y    * a.inv_dh);
#if !(BPM_V13A_APPROX >= 2 && BPM_V13B_SKIP_U)
        if (ok_u)           su = d3d_tex2d(a.h_reduced, p_unjit.x  * a.inv_dw, p_unjit.y  * a.inv_dh);
#endif
        if (!a.reset) {
            float ux = fminf(fmaxf(bx + a.jpx + mn.x * a.inv_kx, 0.0f), float(a.rw));
            float uy = fminf(fmaxf(by + a.jpy + mn.y * a.inv_ky, 0.0f), float(a.rh));
            mold = d3d_tex2d(a.h_mhist_prev, ux * a.inv_rw, uy * a.inv_rh);
        }

        uint8_t tval = T_tab[(a.frame & 7) * 256 + (py & 15) * 16 + (px & 15)];
        const uint32_t t2 = uint32_t(tval) | (uint32_t(tval) << 16);
        auto pack4 = [&](float av, float bv, float cv, float dv) -> uint32_t {
            __half2 h01 = __floats2half2_rn(av, bv);
            __half2 h23 = __floats2half2_rn(cv, dv);
            uint16_t d0 = cvt_f16x2_to_e4m3x2((*reinterpret_cast<uint32_t*>(&h01) + t2) & 0xFF80FF80u);
            uint16_t d1 = cvt_f16x2_to_e4m3x2((*reinterpret_cast<uint32_t*>(&h23) + t2) & 0xFF80FF80u);
            return uint32_t(d0) | (uint32_t(d1) << 16);
        };
        uint32_t* qdst = reinterpret_cast<uint32_t*>(&smem_q[wid][tok][sp * 20]);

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
#if BPM_V13A_APPROX >= 2
        float3 hc = hn;
        float3 hf = hn;
#elif BPM_V13A_APPROX == 1
        float3 hc = need_c ? cvt_red(ok_c, sc) : hn;
        float3 hf = hc;
#else
        float3 hc = need_c ? cvt_red(ok_c, sc) : hn;
        float3 hf = (mf.x == mc.x && mf.y == mc.y) ? hc : ((mf.x == mn.x && mf.y == mn.y) ? hn : cvt_red(ok_f, sf));
#endif
#if BPM_V13A_APPROX >= 2 && BPM_V13B_SKIP_U
        float3 hu = hn;
#else
        float3 hu = cvt_red(ok_u, su);
#endif
        float v15 = 0.0f;
        if (!a.reset) {
            float vx = a.sc_mv * (mn.x - mold.x) * a.inv_kx;
            float vy = a.sc_mv * (mn.y - mold.y) * a.inv_ky;
            v15 = a.sigma2 * __logf(1.0f + sqrtf(fmaf(vx, vx, vy * vy)));
        }
        qdst[0] = pack4(c0, c1, c2, hn.x);
        qdst[1] = pack4(hn.y, hn.z, hc.x, hc.y);
        qdst[2] = pack4(hc.z, hf.x, hf.y, hf.z);
        qdst[3] = pack4(hu.x, hu.y, hu.z, v15);
        qdst[4] = ok_n ? pack4(lat.x, lat.y, lat.z, lat.w) : 0u;
    }
    __syncwarp();

    uint32_t act[3][4];
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        act[kb][0] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g][kb * 32 + t * 4]);
        act[kb][1] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g + 8][kb * 32 + t * 4]);
        act[kb][2] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g][kb * 32 + t * 4 + 16]);
        act[kb][3] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g + 8][kb * 32 + t * 4 + 16]);
    }
    act[2][0] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g][64 + t * 4]);
    act[2][1] = *reinterpret_cast<const uint32_t*>(&smem_q[wid][g + 8][64 + t * 4]);
    act[2][2] = 0u; act[2][3] = 0u;

    const int y0 = ty * 4 + (g >> 2), x0 = tx * 4 + (g & 3);
    const int g8 = g + 8, y1 = ty * 4 + (g8 >> 2), x1 = tx * 4 + (g8 & 3);
    const bool v0 = (y0 < H && x0 < Wf), v1 = (y1 < H && x1 < Wf);
    const size_t ob0 = (size_t(y0) * Wf + x0) * 64, ob1 = (size_t(y1) * Wf + x1) * 64;
    const __half2 h_lo = __float2half2_rn(-6.28125f);
    const __half2 h_hi = __float2half2_rn(6.28125f);

    #pragma unroll
    for (int kb_o = 0; kb_o < 2; ++kb_o) {
        uint4 bh4 = __ldg(&b_u4[kb_o * 4 + t]);
        uint32_t h0[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
        uint32_t h1[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
        #pragma unroll
        for (int kb = 0; kb < 3; ++kb) {
            uint4 b01 = __ldg(&W[(kb * 4 + 2 * kb_o + 0) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(h0[0], h1[0], act[kb][0], act[kb][1], act[kb][2], act[kb][3], b01.x, b01.y, h0[0], h1[0]);
            mma_m16n8k32_f16_e4m3(h0[1], h1[1], act[kb][0], act[kb][1], act[kb][2], act[kb][3], b01.z, b01.w, h0[1], h1[1]);
            uint4 b23 = __ldg(&W[(kb * 4 + 2 * kb_o + 1) * 32 + lane]);
            mma_m16n8k32_f16_e4m3(h0[2], h1[2], act[kb][0], act[kb][1], act[kb][2], act[kb][3], b23.x, b23.y, h0[2], h1[2]);
            mma_m16n8k32_f16_e4m3(h0[3], h1[3], act[kb][0], act[kb][1], act[kb][2], act[kb][3], b23.z, b23.w, h0[3], h1[3]);
        }
        uint16_t q0[4], q1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            __half2 hh0 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h0[n]), h_lo), h_hi);
            __half2 hh1 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h1[n]), h_lo), h_hi);
            q0[n] = cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&hh0));
            q1[n] = cvt_f16x2_to_e4m3x2(*reinterpret_cast<uint32_t*>(&hh1));
        }
        const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
        if (v0) {
            *reinterpret_cast<uint32_t*>(&feat_out[ob0 + off0]) = uint32_t(q0[0]) | (uint32_t(q0[1]) << 16);
            *reinterpret_cast<uint32_t*>(&feat_out[ob0 + off1]) = uint32_t(q0[2]) | (uint32_t(q0[3]) << 16);
        }
        if (v1) {
            *reinterpret_cast<uint32_t*>(&feat_out[ob1 + off0]) = uint32_t(q1[0]) | (uint32_t(q1[1]) << 16);
            *reinterpret_cast<uint32_t*>(&feat_out[ob1 + off1]) = uint32_t(q1[2]) | (uint32_t(q1[3]) << 16);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8)
void bpm_enc0_fused_hdr(const __grid_constant__ CubinEnc0Args a) {
    bpm_enc0_fused_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(128, 8)
void bpm_enc0_fused(const __grid_constant__ CubinEnc0Args a) {
    bpm_enc0_fused_impl<true>(a);
}
// =============================================================================
// 5. 10-Stage Swin U-Net Kernels (0 spills, u4 LDG.128, Fused merge->swin!)
// =============================================================================
template <int C_IN, int C_OUT, int HEADS, int MLP, bool kF16Sq = false>
__device__ __forceinline__ void swin_merge_u4_impl(const CubinMergeSwinArgs& a) {
    constexpr int KB_IN = C_IN / 32, KT_ALL = 4 * KB_IN;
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
    const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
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

    #pragma unroll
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

    // Bit-exact clamp + E4M3 round-trip in registers + RMSNorm1 sum-of-squares
    float ss0A = 0.0f, ss1A = 0.0f, ss0B = 0.0f, ss1B = 0.0f;
    uint32_t s0Au = 0u, s1Au = 0u, s0Bu = 0u, s1Bu = 0u;
    auto fp8_rt_pair = [&](uint32_t& h0, uint32_t& h1, float& ss, uint32_t& su) {
        __half2 hh0 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h0), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        __half2 hh1 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h1), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        uint32_t q = cvt_f16x4_to_e4m3x4(*reinterpret_cast<uint32_t*>(&hh0), *reinterpret_cast<uint32_t*>(&hh1));
        h0 = cvt_e4m3x2_to_f16x2(q & 0xFFFFu);
        h1 = cvt_e4m3x2_to_f16x2(q >> 16);
        if constexpr (kF16Sq) { su = add_f16x2_sq_h2(su, h0); su = add_f16x2_sq_h2(su, h1); }
        else { ss = add_f16x2_sq_f32(ss, h0); ss = add_f16x2_sq_f32(ss, h1); }
    };
    #pragma unroll
    for (int h = 0; h < NT / 2; ++h) {
        fp8_rt_pair(x1A[2 * h + 0][0], x1A[2 * h + 1][0], ss0A, s0Au);
        fp8_rt_pair(x1A[2 * h + 0][1], x1A[2 * h + 1][1], ss1A, s1Au);
        fp8_rt_pair(x1B[2 * h + 0][0], x1B[2 * h + 1][0], ss0B, s0Bu);
        fp8_rt_pair(x1B[2 * h + 0][1], x1B[2 * h + 1][1], ss1B, s1Bu);
    }
    if constexpr (kF16Sq) {
        ss0A = f16x2_to_sum(s0Au); ss1A = f16x2_to_sum(s1Au);
        ss0B = f16x2_to_sum(s0Bu); ss1B = f16x2_to_sum(s1Bu);
    }
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));

    uint4 aA[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    ss0A = 0.0f; ss1A = 0.0f; ss0B = 0.0f; ss1B = 0.0f;
    if constexpr (kF16Sq) {
        s0Au = 0u; s1Au = 0u; s0Bu = 0u; s1Bu = 0u;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s0Au = add_f16x2_sq_h2(s0Au, x1A[nt][0]); s1Au = add_f16x2_sq_h2(s1Au, x1A[nt][1]);
            s0Bu = add_f16x2_sq_h2(s0Bu, x1B[nt][0]); s1Bu = add_f16x2_sq_h2(s1Bu, x1B[nt][1]);
        }
        ss0A = f16x2_to_sum(s0Au); ss1A = f16x2_to_sum(s1Au);
        ss0B = f16x2_to_sum(s0Bu); ss1B = f16x2_to_sum(s1Bu);
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ss0A = add_f16x2_sq_f32(ss0A, x1A[nt][0]); ss1A = add_f16x2_sq_f32(ss1A, x1A[nt][1]);
            ss0B = add_f16x2_sq_f32(ss0B, x1B[nt][0]); ss1B = add_f16x2_sq_f32(ss1B, x1B[nt][1]);
        }
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP
    if constexpr ((C_OUT == 96 && ((BPM_NVFP4_STAGE_MASK & 0x02) != 0)) ||
                  (C_OUT == 128 && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0))) {
        uint4 aA_fp4[(C_OUT + 63) / 64];
        rmsnorm2_to_nvfp4_static_2win<C_OUT, NT>(x1A, x1B, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0A, inv1A, inv0B, inv1B, aA_fp4, smem_aB, lane, t);
        swin_mlp_nvfp4_static_2win<C_OUT, MLP, NT>(
            reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
            reinterpret_cast<const float*>(a.inv_s2_fp4),
            reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
            aA_fp4, smem_aB, x1A, x1B, lane, t);
    } else
#endif
    {
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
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
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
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
    store_win(winA, true, x1A);
    store_win(winB, hasB, x1B);
}

template <bool kF16Sq = false>
__device__ __forceinline__ void swin_expand_fused_u4_c96_impl(const CubinSwinExpandArgs& a) {
    constexpr int C = 96, HEADS = 4, MLP = 384, KB = 3, NT = 12, C_OUT = 64, NT_OUT = 8;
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

    const uint8_t*  x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    const uint8_t*  skip_in   = reinterpret_cast<const uint8_t*>(a.skip_in);
    uint8_t*        e_out     = reinterpret_cast<uint8_t*>(a.e_out);
    const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
    const uint4*    Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*    Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*    B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*    Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*    bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*    W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*    b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*    W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*    b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);
    const uint4*    We        = reinterpret_cast<const uint4*>(a.We);
    const uint4*    be_u4     = reinterpret_cast<const uint4*>(a.be_h2);

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];
    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
            uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
            uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
            uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
            uint32_t s0a = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off0]);
            uint32_t s0b = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off1]);
            uint32_t s1a = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off0]);
            uint32_t s1b = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off1]);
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
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                if constexpr (kF16Sq) { s0u = add_f16x2_sq_h2(s0u, h0[n]); s1u = add_f16x2_sq_h2(s1u, h1[n]); }
                else { ss0 = add_f16x2_sq_f32(ss0, h0[n]); ss1 = add_f16x2_sq_f32(ss1, h1[n]); }
                x1[4 * kb + n][0] = h0[n]; x1[4 * kb + n][1] = h1[n];
            }
        }
        if constexpr (kF16Sq) { ss0 = f16x2_to_sum(s0u); ss1 = f16x2_to_sum(s1u); }
    };
    float ss0A, ss1A, ss0B, ss1B;
    load_win(winA, x1A, ss0A, ss1A);
    load_win(winB, x1B, ss0B, ss1B);
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    ss0A = 0.0f; ss1A = 0.0f; ss0B = 0.0f; ss1B = 0.0f;
    if constexpr (kF16Sq) {
        uint32_t s0Au = 0u, s1Au = 0u, s0Bu = 0u, s1Bu = 0u;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s0Au = add_f16x2_sq_h2(s0Au, x1A[nt][0]); s1Au = add_f16x2_sq_h2(s1Au, x1A[nt][1]);
            s0Bu = add_f16x2_sq_h2(s0Bu, x1B[nt][0]); s1Bu = add_f16x2_sq_h2(s1Bu, x1B[nt][1]);
        }
        ss0A = f16x2_to_sum(s0Au); ss1A = f16x2_to_sum(s1Au);
        ss0B = f16x2_to_sum(s0Bu); ss1B = f16x2_to_sum(s1Bu);
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ss0A = add_f16x2_sq_f32(ss0A, x1A[nt][0]); ss1A = add_f16x2_sq_f32(ss1A, x1A[nt][1]);
            ss0B = add_f16x2_sq_f32(ss0B, x1B[nt][0]); ss1B = add_f16x2_sq_f32(ss1B, x1B[nt][1]);
        }
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x08) != 0)
    {
        uint4 aA_fp4[2];
        rmsnorm2_to_nvfp4_static_2win<96, 12>(x1A, x1B, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0A, inv1A, inv0B, inv1B, aA_fp4, smem_aB, lane, t);
        swin_mlp_nvfp4_static_2win<96, 384, 12>(
            reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
            reinterpret_cast<const float*>(a.inv_s2_fp4),
            reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
            aA_fp4, smem_aB, x1A, x1B, lane, t);
    }
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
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
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }
#endif

    // Fused expand1 epilogue (C=96 -> C_OUT=64)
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

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const uint4* we_sp = We + size_t(sp) * KB * (NT_OUT / 2) * 32;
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

template <bool kF16Sq = false>
__device__ __forceinline__ void bpm_swin_c64_u4_impl(const CubinSwinBlockArgs& a) {
    constexpr int C = 64, HEADS = 2, MLP = 256, KB = 2, NT = 8;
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

    const uint8_t*  x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*        x_out     = reinterpret_cast<uint8_t*>(a.x_out);
    const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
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
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3), a.W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
            uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
            uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
            uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
            uint32_t h0[4] = {
                cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16)
            };
            uint32_t h1[4] = {
                cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16)
            };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                if constexpr (kF16Sq) { s0u = add_f16x2_sq_h2(s0u, h0[n]); s1u = add_f16x2_sq_h2(s1u, h1[n]); }
                else { ss0 = add_f16x2_sq_f32(ss0, h0[n]); ss1 = add_f16x2_sq_f32(ss1, h1[n]); }
                x1[4 * kb + n][0] = h0[n]; x1[4 * kb + n][1] = h1[n];
            }
        }
        if constexpr (kF16Sq) { ss0 = f16x2_to_sum(s0u); ss1 = f16x2_to_sum(s1u); }
    };
    float ss0A, ss1A, ss0B, ss1B;
    load_win(winA, x1A, ss0A, ss1A);
    load_win(winB, x1B, ss0B, ss1B);
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB, x1A, x1B, lane);
    }

    ss0A = 0.0f; ss1A = 0.0f; ss0B = 0.0f; ss1B = 0.0f;
    if constexpr (kF16Sq) {
        uint32_t s0Au = 0u, s1Au = 0u, s0Bu = 0u, s1Bu = 0u;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s0Au = add_f16x2_sq_h2(s0Au, x1A[nt][0]); s1Au = add_f16x2_sq_h2(s1Au, x1A[nt][1]);
            s0Bu = add_f16x2_sq_h2(s0Bu, x1B[nt][0]); s1Bu = add_f16x2_sq_h2(s1Bu, x1B[nt][1]);
        }
        ss0A = f16x2_to_sum(s0Au); ss1A = f16x2_to_sum(s1Au);
        ss0B = f16x2_to_sum(s0Bu); ss1B = f16x2_to_sum(s1Bu);
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ss0A = add_f16x2_sq_f32(ss0A, x1A[nt][0]); ss1A = add_f16x2_sq_f32(ss1A, x1A[nt][1]);
            ss0B = add_f16x2_sq_f32(ss0B, x1B[nt][0]); ss1B = add_f16x2_sq_f32(ss1B, x1B[nt][1]);
        }
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x01) != 0)
    {
        uint4 aA_fp4[1];
        rmsnorm2_to_nvfp4_static_2win<64, 8>(x1A, x1B, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0A, inv1A, inv0B, inv1B, aA_fp4, smem_aB, lane, t);
        swin_mlp_nvfp4_static_2win<64, 256, 8>(
            reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
            reinterpret_cast<const float*>(a.inv_s2_fp4),
            reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
            aA_fp4, smem_aB, x1A, x1B, lane, t);
    }
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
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
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }
#endif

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

extern "C" __global__ __launch_bounds__(32, 20)
void bpm_swin_c64(const __grid_constant__ CubinSwinBlockArgs a) {
    bpm_swin_c64_u4_impl<false>(a);
}
#if BPM_USE_NVFP4_MLP
extern "C" __global__ __launch_bounds__(32, 12)
#else
extern "C" __global__ __launch_bounds__(32, 16)
#endif
void bpm_merge1_enc2_u4(const __grid_constant__ CubinMergeSwinArgs a) {
    swin_merge_u4_impl<64, 96, 4, 384, false>(a);
}

#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
extern "C" __global__ __launch_bounds__(32, 8)
#else
extern "C" __global__ __launch_bounds__(32, 12)
#endif
void bpm_merge2_b0_u4(const __grid_constant__ CubinMergeSwinArgs a) {
    swin_merge_u4_impl<96, 128, 4, 512, false>(a);
}

#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
extern "C" __global__ __launch_bounds__(32, 8)
#else
extern "C" __global__ __launch_bounds__(32, 12)
#endif
void bpm_swin_c128_u4(const __grid_constant__ CubinSwinBlockU4Args a) {
    swin_block_wpw2_u4_c128_impl<CubinSwinBlockU4Args, false, true>(
        reinterpret_cast<const uint8_t*>(a.x_in),
        reinterpret_cast<uint8_t*>(a.x_out),
        a.H, a.W, a.ox, a.oy, a.nwx, a.nwy, a);
}

// WPW=1 zero-SMEM C=128 Swin kernel (1 warp/CTA -> perfect 26-SM load balance, 0 SMEM!)
extern "C" __global__ __launch_bounds__(32, 16)
void bpm_swin_c128_wpw1_u4(const __grid_constant__ CubinSwinBlockU4Args a) {
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int wi = blockIdx.x;
    if (wi >= total_wins) return;

    const uint8_t*  x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*        x_out     = reinterpret_cast<uint8_t*>(a.x_out);
    const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
    const uint4*    Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*    Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*    B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*    Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*    bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*    W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*    b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*    W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*    b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    size_t b0, b1;
    {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        b0 = (size_t(mirror_dev(r0, a.H)) * a.W + mirror_dev(c0, a.W)) * C;
        b1 = (size_t(mirror_dev(r1, a.H)) * a.W + mirror_dev(c1, a.W)) * C;
    }

    uint32_t x1[NT][2];
    uint4 a_reg[KB];
    float ss0 = 0.0f, ss1 = 0.0f;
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
            ss0 = add_f16x2_sq_f32(ss0, h0[n]);
            ss1 = add_f16x2_sq_f32(ss1, h1[n]);
            x1[4 * kb + n][0] = h0[n];
            x1[4 * kb + n][1] = h1[n];
        }
    }
    __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1[4 * kb + n][0] = add_f16x2(x1[4 * kb + n][0], bpa[n]);
            x1[4 * kb + n][1] = add_f16x2(x1[4 * kb + n][1], bpa[n]);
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
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0s) : "f"(__half2float(__hadd(__low2half(sum0p), __high2half(sum0p)))));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1s) : "f"(__half2float(__hadd(__low2half(sum1p), __high2half(sum1p)))));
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
            if (np == 0) {
                o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16);
                o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            } else {
                o2 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16);
                o3 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            }
        }

        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&wp_hd[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], o0, o1, o2, o3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], o0, o1, o2, o3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }

    ss0 = 0.0f; ss1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        ss0 = add_f16x2_sq_f32(ss0, x1[nt][0]);
        ss1 = add_f16x2_sq_f32(ss1, x1[nt][1]);
    }
    inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
    rmsnorm2_and_mlp_nvfp4_static_1win<128, 512, 16>(
        x1, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0, inv1,
        reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
        reinterpret_cast<const float*>(a.inv_s2_fp4),
        reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
        lane, t);
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1[4 * kb + n][0] = add_f16x2(x1[4 * kb + n][0], b2a[n]);
            x1[4 * kb + n][1] = add_f16x2(x1[4 * kb + n][1], b2a[n]);
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = W1_u4 + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = W2_u4 + size_t(mb) * (NT / 2) * 32;
        uint4 b14 = __ldg(&b1_u4[mb * 4 + t]);
        uint32_t h0[4] = { b14.x, b14.y, b14.z, b14.w };
        uint32_t h1[4] = { b14.x, b14.y, b14.z, b14.w };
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
        uint32_t p0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[0]), gelu_q7_h2(h0[1]));
        uint32_t p1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[0]), gelu_q7_h2(h1[1]));
        uint32_t p2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[2]), gelu_q7_h2(h0[3]));
        uint32_t p3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[2]), gelu_q7_h2(h1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], p0, p1, p2, p3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], p0, p1, p2, p3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }
#endif

    const int wy_e = wi / a.nwx, wx_e = wi - wy_e * a.nwx;
    const int r0 = wy_e * 4 - a.oy + (g >> 2),  c0 = wx_e * 4 - a.ox + (g & 3);
    const int r1 = wy_e * 4 - a.oy + (g8 >> 2), c1 = wx_e * 4 - a.ox + (g8 & 3);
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

// WPW=1 zero-SMEM fused merge2+b0 (96->128, 1 warp/CTA -> perfect 26-SM load balance, 0 SMEM, 0 spills!)
extern "C" __global__ __launch_bounds__(32, 12)
void bpm_merge2_b0_wpw1_u4(const __grid_constant__ CubinMergeSwinArgs a) {
    constexpr int C_IN = 96, C = 128, HEADS = 4, MLP = 512, KB_IN = 3, KB = 4, NT = 16;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int wi = blockIdx.x;
    if (wi >= total_wins) return;

    const uint8_t* s_in      = reinterpret_cast<const uint8_t*>(a.s_in);
    uint8_t*       x_out     = reinterpret_cast<uint8_t*>(a.x_out);
    const uint4*   Wm        = reinterpret_cast<const uint4*>(a.Wm);
    const uint4*   bm_u4     = reinterpret_cast<const uint4*>(a.bm_h2);
    const uint4*   gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*   gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
    const uint4*   Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*   Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*   B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*   Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*   bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*   W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*   b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*   W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*   b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);

    uint32_t x1[NT][2];
    #pragma unroll
    for (int gb = 0; gb < NT / 4; ++gb) {
        uint4 bh4 = __ldg(&bm_u4[gb * 4 + t]);
        uint32_t ba[4] = { bh4.x, bh4.y, bh4.z, bh4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) { x1[4*gb+n][0] = ba[n]; x1[4*gb+n][1] = ba[n]; }
    }

    uint32_t p0_base, p1_base;
    {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        p0_base = (uint32_t(2 * mirror_dev(r0, a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(c0, a.W))) * C_IN;
        p1_base = (uint32_t(2 * mirror_dev(r1, a.H)) * uint32_t(a.W_in) + uint32_t(2 * mirror_dev(c1, a.W))) * C_IN;
    }
    const uint32_t row_stride = uint32_t(a.W_in) * C_IN;

    #pragma unroll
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

    float ss0 = 0.0f, ss1 = 0.0f;
    auto fp8_rt_pair = [&](uint32_t& h0, uint32_t& h1, float& ss) {
        __half2 hh0 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h0), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        __half2 hh1 = __hmin2(__hmax2(*reinterpret_cast<__half2*>(&h1), __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
        uint32_t q = cvt_f16x4_to_e4m3x4(*reinterpret_cast<uint32_t*>(&hh0), *reinterpret_cast<uint32_t*>(&hh1));
        h0 = cvt_e4m3x2_to_f16x2(q & 0xFFFFu);
        h1 = cvt_e4m3x2_to_f16x2(q >> 16);
        ss = add_f16x2_sq_f32(ss, h0);
        ss = add_f16x2_sq_f32(ss, h1);
    };
    #pragma unroll
    for (int h = 0; h < NT / 2; ++h) {
        fp8_rt_pair(x1[2*h+0][0], x1[2*h+1][0], ss0);
        fp8_rt_pair(x1[2*h+0][1], x1[2*h+1][1], ss1);
    }
    __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));

    uint4 a_reg[KB];
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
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
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0s) : "f"(__half2float(__hadd(__low2half(sum0p), __high2half(sum0p)))));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1s) : "f"(__half2float(__hadd(__low2half(sum1p), __high2half(sum1p)))));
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

    ss0 = 0.0f; ss1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { ss0 = add_f16x2_sq_f32(ss0, x1[nt][0]); ss1 = add_f16x2_sq_f32(ss1, x1[nt][1]); }
    inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
    rmsnorm2_and_mlp_nvfp4_static_1win<128, 512, 16>(
        x1, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0, inv1,
        reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
        reinterpret_cast<const float*>(a.inv_s2_fp4),
        reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
        lane, t);
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) { x1[4*kb+n][0] = add_f16x2(x1[4*kb+n][0], b2a[n]); x1[4*kb+n][1] = add_f16x2(x1[4*kb+n][1], b2a[n]); }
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
        uint32_t p0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[0]), gelu_q7_h2(h0[1]));
        uint32_t p1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[0]), gelu_q7_h2(h1[1]));
        uint32_t p2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[2]), gelu_q7_h2(h0[3]));
        uint32_t p3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[2]), gelu_q7_h2(h1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], p0, p1, p2, p3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], p0, p1, p2, p3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }
#endif

    const int wy_e = wi / a.nwx, wx_e = wi - wy_e * a.nwx;
    const int r0 = wy_e * 4 - a.oy + (g >> 2),  c0 = wx_e * 4 - a.ox + (g & 3);
    const int r1 = wy_e * 4 - a.oy + (g8 >> 2), c1 = wx_e * 4 - a.ox + (g8 & 3);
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

// WPW=1 zero-SMEM fused b5+expand2 (128->96, 1 warp/CTA -> perfect 26-SM load balance, 0 SMEM!)
extern "C" __global__ __launch_bounds__(32, 16)
void bpm_swin_expand_128_96_wpw1_u4(const __grid_constant__ CubinSwinExpandU4Args a) {
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16, C_OUT = 96, NT_OUT = 12;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int wi = blockIdx.x;
    if (wi >= total_wins) return;

    const uint8_t* x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    uint8_t*       e_out     = reinterpret_cast<uint8_t*>(a.e_out);
    const uint4*   gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*   gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
    const uint4*   Wqk_u4    = reinterpret_cast<const uint4*>(a.Wqk_u4);
    const uint4*   Wv_u4     = reinterpret_cast<const uint4*>(a.Wv_u4);
    const uint2*   B_h2      = reinterpret_cast<const uint2*>(a.B_h2);
    const uint4*   Wp_u4     = reinterpret_cast<const uint4*>(a.Wp_u4);
    const uint4*   bp_u4     = reinterpret_cast<const uint4*>(a.bp_h2);
    const uint4*   W1_u4     = reinterpret_cast<const uint4*>(a.W1_u4);
    const uint4*   b1_u4     = reinterpret_cast<const uint4*>(a.b1_h2);
    const uint4*   W2_u4     = reinterpret_cast<const uint4*>(a.W2_u4);
    const uint4*   b2_u4     = reinterpret_cast<const uint4*>(a.b2_h2);
    const uint4*   We_u4     = reinterpret_cast<const uint4*>(a.We);
    const uint4*   be_u4     = reinterpret_cast<const uint4*>(a.be_h2);

    size_t b0, b1;
    {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const int r0 = wy * 4 - a.oy + (g >> 2),  c0 = wx * 4 - a.ox + (g & 3);
        const int r1 = wy * 4 - a.oy + (g8 >> 2), c1 = wx * 4 - a.ox + (g8 & 3);
        b0 = (size_t(mirror_dev(r0, a.H)) * a.W + mirror_dev(c0, a.W)) * C;
        b1 = (size_t(mirror_dev(r1, a.H)) * a.W + mirror_dev(c1, a.W)) * C;
    }

    uint32_t x1[NT][2];
    uint4 a_reg[KB];
    float ss0 = 0.0f, ss1 = 0.0f;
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
            ss0 = add_f16x2_sq_f32(ss0, h0[n]); ss1 = add_f16x2_sq_f32(ss1, h1[n]);
            x1[4*kb+n][0] = h0[n]; x1[4*kb+n][1] = h1[n];
        }
    }
    __half2 inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    __half2 inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) { x1[4*kb+n][0] = add_f16x2(x1[4*kb+n][0], bpa[n]); x1[4*kb+n][1] = add_f16x2(x1[4*kb+n][1], bpa[n]); }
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
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0s) : "f"(__half2float(__hadd(__low2half(sum0p), __high2half(sum0p)))));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1s) : "f"(__half2float(__hadd(__low2half(sum1p), __high2half(sum1p)))));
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

    ss0 = 0.0f; ss1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { ss0 = add_f16x2_sq_f32(ss0, x1[nt][0]); ss1 = add_f16x2_sq_f32(ss1, x1[nt][1]); }
    inv0 = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
    inv1 = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
    rmsnorm2_and_mlp_nvfp4_static_1win<128, 512, 16>(
        x1, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0, inv1,
        reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
        reinterpret_cast<const float*>(a.inv_s2_fp4),
        reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
        lane, t);
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][0], __hmul2(ga, inv0)), hmul2_u32(x1[4*kb+1][0], __hmul2(gb, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+0][1], __hmul2(ga, inv1)), hmul2_u32(x1[4*kb+1][1], __hmul2(gb, inv1))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][0], __hmul2(gc, inv0)), hmul2_u32(x1[4*kb+3][0], __hmul2(gd, inv0))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1[4*kb+2][1], __hmul2(gc, inv1)), hmul2_u32(x1[4*kb+3][1], __hmul2(gd, inv1))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) { x1[4*kb+n][0] = add_f16x2(x1[4*kb+n][0], b2a[n]); x1[4*kb+n][1] = add_f16x2(x1[4*kb+n][1], b2a[n]); }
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
        uint32_t p0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[0]), gelu_q7_h2(h0[1]));
        uint32_t p1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[0]), gelu_q7_h2(h1[1]));
        uint32_t p2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h0[2]), gelu_q7_h2(h0[3]));
        uint32_t p3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(h1[2]), gelu_q7_h2(h1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1[2*np+0][0], x1[2*np+0][1], p0, p1, p2, p3, b.x, b.y, x1[2*np+0][0], x1[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1[2*np+1][0], x1[2*np+1][1], p0, p1, p2, p3, b.z, b.w, x1[2*np+1][0], x1[2*np+1][1]);
        }
    }
#endif

    // Fused expand2 epilogue (C=128 -> C_OUT=96, 0 SMEM!)
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        a_reg[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1[4*kb+0][0], x1[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+0][1], x1[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+2][0], x1[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1[4*kb+2][1], x1[4*kb+3][1]));
    }
    const int wy_e = wi / a.nwx, wx_e = wi - wy_e * a.nwx;
    const int r0 = wy_e * 4 - a.oy + (g >> 2),  c0 = wx_e * 4 - a.ox + (g & 3);
    const int r1 = wy_e * 4 - a.oy + (g8 >> 2), c1 = wx_e * 4 - a.ox + (g8 & 3);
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

__device__ __forceinline__ uint32_t ldg_cg_u32(const void* ptr) {
    uint32_t val;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    return val;
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpm_swin_b1_b4_persist(const __grid_constant__ CubinSwinB14PersistArgs a) {
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16, WARPS = 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    // Zero-barrier movmatrix persistent kernel: 16,384 B SMEM (8 warps/SM, 256-reg budget -> 0 spills!)
    __shared__ uint4 smem_aB[WARPS][KB][32];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;
    const int global_wid = blockIdx.x * WARPS + wid;
    const int total_warps = gridDim.x * WARPS;

    const uint8_t* buf0 = reinterpret_cast<const uint8_t*>(a.buf0);
    const uint8_t* buf1 = reinterpret_cast<const uint8_t*>(a.buf1);

    for (int s = 0; s < 4; ++s) {
        const CubinSwinStageU4& p = a.st[s];
        const uint8_t* x_in  = (s & 1) ? buf1 : buf0;
        uint8_t*       x_out = const_cast<uint8_t*>((s & 1) ? buf0 : buf1);
        const int total_wins = p.nwx * p.nwy;
        const int num_pairs = (total_wins + 1) >> 1;

        for (int pair = global_wid; pair < num_pairs; pair += total_warps) {
            const int winA = pair * 2;
            const bool hasB = (winA + 1) < total_wins;
            const int winB = hasB ? (winA + 1) : winA;

            uint32_t x1A[NT][2], x1B[NT][2];
            uint4 aA[KB];

            auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
                const int wy = wi / p.nwx, wx = wi - wy * p.nwx;
                const size_t b0 = (size_t(mirror_dev(wy * 4 - p.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - p.ox + (g & 3),  a.W)) * C;
                const size_t b1 = (size_t(mirror_dev(wy * 4 - p.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - p.ox + (g8 & 3), a.W)) * C;
                ss0 = 0.0f; ss1 = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    int off0 = kb * 32 + t * 4, off1 = off0 + 16;
                    uint32_t v0a = ldg_cg_u32(&x_in[b0 + off0]);
                    uint32_t v0b = ldg_cg_u32(&x_in[b0 + off1]);
                    uint32_t v1a = ldg_cg_u32(&x_in[b1 + off0]);
                    uint32_t v1b = ldg_cg_u32(&x_in[b1 + off1]);
                    uint32_t h0[4] = { cvt_e4m3x2_to_f16x2(v0a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0a >> 16),
                                       cvt_e4m3x2_to_f16x2(v0b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v0b >> 16) };
                    uint32_t h1[4] = { cvt_e4m3x2_to_f16x2(v1a & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1a >> 16),
                                       cvt_e4m3x2_to_f16x2(v1b & 0xFFFFu), cvt_e4m3x2_to_f16x2(v1b >> 16) };
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        ss0 = add_f16x2_sq_f32(ss0, h0[n]);
                        ss1 = add_f16x2_sq_f32(ss1, h1[n]);
                        x1[4 * kb + n][0] = h0[n];
                        x1[4 * kb + n][1] = h1[n];
                    }
                }
            };
            float ss0A, ss1A, ss0B, ss1B;
            load_win(winA, x1A, ss0A, ss1A);
            load_win(winB, x1B, ss0B, ss1B);
            __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
            __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
            __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
            __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));

            const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(p.gamma1_h2);
            const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(p.gamma2_h2);
            const uint4*    Wqk_u4    = reinterpret_cast<const uint4*>(p.Wqk_u4);
            const uint4*    Wv_u4     = reinterpret_cast<const uint4*>(p.Wv_u4);
            const uint2*    B_h2      = reinterpret_cast<const uint2*>(p.B_h2);
            const uint4*    Wp_u4     = reinterpret_cast<const uint4*>(p.Wp_u4);
            const uint4*    bp_u4     = reinterpret_cast<const uint4*>(p.bp_h2);
            const uint4*    W1_u4     = reinterpret_cast<const uint4*>(p.W1_u4);
            const uint4*    b1_u4     = reinterpret_cast<const uint4*>(p.b1_h2);
            const uint4*    W2_u4     = reinterpret_cast<const uint4*>(p.W2_u4);
            const uint4*    b2_u4     = reinterpret_cast<const uint4*>(p.b2_h2);

            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
                __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
                __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
                aA[kb] = make_uint4(
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
                smem_aB[wid][kb][lane] = make_uint4(
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
                uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
                uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
                    x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
                }
            }

            #pragma unroll 1
            for (int hd = 0; hd < HEADS; ++hd) {
                swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem_aB[wid], x1A, x1B, lane);
            }

            ss0A = 0.0f; ss1A = 0.0f; ss0B = 0.0f; ss1B = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                ss0A = add_f16x2_sq_f32(ss0A, x1A[nt][0]); ss1A = add_f16x2_sq_f32(ss1A, x1A[nt][1]);
                ss0B = add_f16x2_sq_f32(ss0B, x1B[nt][0]); ss1B = add_f16x2_sq_f32(ss1B, x1B[nt][1]);
            }
            inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
            inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
            inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
            inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
                __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
                __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
                aA[kb] = make_uint4(
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
                smem_aB[wid][kb][lane] = make_uint4(
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
                    cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
                uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
                uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
                    x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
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
                    uint4 ab = smem_aB[wid][kb][lane], aa = aA[kb];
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
                uint32_t pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
                uint32_t pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
                uint32_t pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
                uint32_t pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
                uint32_t pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
                uint32_t pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
                uint32_t pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
                uint32_t pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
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
                const int wy = wi / p.nwx, wx = wi - wy * p.nwx;
                const int r0 = wy * 4 - p.oy + (g >> 2),  c0 = wx * 4 - p.ox + (g & 3);
                const int r1 = wy * 4 - p.oy + (g8 >> 2), c1 = wx * 4 - p.ox + (g8 & 3);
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

        if (s < 3) {
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t* sync = reinterpret_cast<uint32_t*>(a.d_sync);
                uint32_t expected = a.base_sense + uint32_t(s + 1);
                __threadfence();
                if (atomicAdd(&sync[0], 1u) == gridDim.x - 1u) {
                    sync[0] = 0u;
                    __threadfence();
                    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(&sync[1]), "r"(expected));
                } else {
                    uint32_t cur = 0u;
                    do {
                        asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(&sync[1]));
                    } while (cur != expected);
                }
            }
            __syncthreads();
        }
    }
}

#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
extern "C" __global__ __launch_bounds__(32, 8)
#else
extern "C" __global__ __launch_bounds__(32, 12)
#endif
void bpm_swin_expand_128_96_u4(const __grid_constant__ CubinSwinExpandU4Args a) {
    swin_expand_fused_u4_c128_impl<CubinSwinExpandU4Args, false, true>(
        reinterpret_cast<const uint8_t*>(a.x_in),
        reinterpret_cast<uint8_t*>(a.e_out),
        a.H, a.W, a.H_out, a.W_out, a.ox, a.oy, a.nwx, a.nwy, a,
        reinterpret_cast<const uint2*>(a.We),
        reinterpret_cast<const uint32_t*>(a.be_h2));
}

extern "C" __global__ __launch_bounds__(32, 12)
void bpm_swin_expand_96_64_u4(const __grid_constant__ CubinSwinExpandArgs a) {
    swin_expand_fused_u4_c96_impl<false>(a);
}

// =============================================================================
// 6. Fused dec1 + dec0 (WPW=2, 0-barrier 20 warps/SM, dual-pass prefetch!)
// =============================================================================
template <bool kDecodeSrgb, bool kF16Sq = false>
__device__ __forceinline__ void bpm_dec1_dec0_u4_impl(const CubinDec1Dec0Args& a) {
    constexpr int C = 64, HEADS = 2, MLP = 256, KB = 2, NT = 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    union FusedSmem {
        struct {
            uint4 aB[KB][32];
        } sw;
        uint8_t h[16][72];
    };
    __shared__ FusedSmem smem;

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = a.nwx * a.nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    const uint8_t*  x_in      = reinterpret_cast<const uint8_t*>(a.x_in);
    const uint8_t*  skip_in   = reinterpret_cast<const uint8_t*>(a.skip_in);
    const uint4*    gamma1_u4 = reinterpret_cast<const uint4*>(a.gamma1_h2);
    const uint4*    gamma2_u4 = reinterpret_cast<const uint4*>(a.gamma2_h2);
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
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / a.nwx, wx = wi - wy * a.nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - a.oy + (g >> 2),  a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g & 3),  a.W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - a.oy + (g8 >> 2), a.H)) * a.W + mirror_dev(wx * 4 - a.ox + (g8 & 3), a.W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t v0a = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off0]);
            uint32_t v0b = *reinterpret_cast<const uint32_t*>(&x_in[b0 + off1]);
            uint32_t v1a = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off0]);
            uint32_t v1b = *reinterpret_cast<const uint32_t*>(&x_in[b1 + off1]);
            uint32_t s0a = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off0]);
            uint32_t s0b = *reinterpret_cast<const uint32_t*>(&skip_in[b0 + off1]);
            uint32_t s1a = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off0]);
            uint32_t s1b = *reinterpret_cast<const uint32_t*>(&skip_in[b1 + off1]);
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
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                if constexpr (kF16Sq) { s0u = add_f16x2_sq_h2(s0u, h0[n]); s1u = add_f16x2_sq_h2(s1u, h1[n]); }
                else { ss0 = add_f16x2_sq_f32(ss0, h0[n]); ss1 = add_f16x2_sq_f32(ss1, h1[n]); }
                x1[4 * kb + n][0] = h0[n];
                x1[4 * kb + n][1] = h1[n];
            }
        }
        if constexpr (kF16Sq) { ss0 = f16x2_to_sum(s0u); ss1 = f16x2_to_sum(s1u); }
    };
    float ss0A, ss1A, ss0B, ss1B;
    load_win(winA, x1A, ss0A, ss1A);
    load_win(winB, x1B, ss0B, ss1B);
    __half2 inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    __half2 inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    __half2 inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    __half2 inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma1_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem.sw.aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 bp4 = __ldg(&bp_u4[kb * 4 + t]);
        uint32_t bpa[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bpa[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bpa[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bpa[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bpa[n]);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, Wqk_u4, Wv_u4, B_h2, Wp_u4, aA, smem.sw.aB, x1A, x1B, lane);
    }

    ss0A = 0.0f; ss1A = 0.0f; ss0B = 0.0f; ss1B = 0.0f;
    if constexpr (kF16Sq) {
        uint32_t s0Au = 0u, s1Au = 0u, s0Bu = 0u, s1Bu = 0u;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s0Au = add_f16x2_sq_h2(s0Au, x1A[nt][0]); s1Au = add_f16x2_sq_h2(s1Au, x1A[nt][1]);
            s0Bu = add_f16x2_sq_h2(s0Bu, x1B[nt][0]); s1Bu = add_f16x2_sq_h2(s1Bu, x1B[nt][1]);
        }
        ss0A = f16x2_to_sum(s0Au); ss1A = f16x2_to_sum(s1Au);
        ss0B = f16x2_to_sum(s0Bu); ss1B = f16x2_to_sum(s1Bu);
    } else {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            ss0A = add_f16x2_sq_f32(ss0A, x1A[nt][0]); ss1A = add_f16x2_sq_f32(ss1A, x1A[nt][1]);
            ss0B = add_f16x2_sq_f32(ss0B, x1B[nt][0]); ss1B = add_f16x2_sq_f32(ss1B, x1B[nt][1]);
        }
    }
    inv0A = __float2half2_rn(rsqrtf(subwarp4_sum(ss0A) * INV_C + NORM_EPS));
    inv1A = __float2half2_rn(rsqrtf(subwarp4_sum(ss1A) * INV_C + NORM_EPS));
    inv0B = __float2half2_rn(rsqrtf(subwarp4_sum(ss0B) * INV_C + NORM_EPS));
    inv1B = __float2half2_rn(rsqrtf(subwarp4_sum(ss1B) * INV_C + NORM_EPS));
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x10) != 0)
    {
        uint4 aA_fp4[1];
        rmsnorm2_to_nvfp4_static_2win<64, 8>(x1A, x1B, reinterpret_cast<const uint4*>(a.gamma2_fp4_h2), b2_u4, inv0A, inv1A, inv0B, inv1B, aA_fp4, smem.sw.aB, lane, t);
        swin_mlp_nvfp4_static_2win<64, 256, 8>(
            reinterpret_cast<const uint4*>(a.W1_fp4), reinterpret_cast<const uint2*>(a.SF1_fp4), b1_u4,
            reinterpret_cast<const float*>(a.inv_s2_fp4),
            reinterpret_cast<const uint4*>(a.W2_fp4), reinterpret_cast<const uint32_t*>(a.SF2_fp4),
            aA_fp4, smem.sw.aB, x1A, x1B, lane, t);
    }
#else
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint4 g4 = __ldg(&gamma2_u4[kb * 4 + t]);
        __half2 ga = *reinterpret_cast<__half2*>(&g4.x), gb = *reinterpret_cast<__half2*>(&g4.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g4.z), gd = *reinterpret_cast<__half2*>(&g4.w);
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem.sw.aB[kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        uint4 b24 = __ldg(&b2_u4[kb * 4 + t]);
        uint32_t b2a[4] = { b24.x, b24.y, b24.z, b24.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2a[n]);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2a[n]);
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
            uint4 ab = smem.sw.aB[kb][lane], aa = aA[kb];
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
        uint32_t pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
        uint32_t pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
        uint32_t pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
        uint32_t pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
        uint32_t pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
        uint32_t pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
        uint32_t pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
        uint32_t pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&w2_mb[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
    }
#endif

    uint4 dA[2], dB[2];
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        dA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]));
        dB[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]));
    }

    const uint4*    dec0_W       = reinterpret_cast<const uint4*>(a.dec0_W);
    const uint32_t* dec0_b_h2    = reinterpret_cast<const uint32_t*>(a.dec0_b_h2);
    const uint4*    d_motion_col = reinterpret_cast<const uint4*>(a.d_motion_col);
    const uint32_t* dec0_tab     = reinterpret_cast<const uint32_t*>(a.dec0_tab);
    uint4*          out_rf0      = reinterpret_cast<uint4*>(a.out_rf0);

    const float kx = float(a.dw) / float(a.rw), ky = float(a.dh) / float(a.rh);
    const float inv_kx = float(a.rw) / float(a.dw), inv_ky = float(a.rh) / float(a.dh);

    auto decode_window = [&](int wy, int wx) {
        struct Pref {
            bool valid;
            int px, py;
            size_t ridx;
            uint32_t w0;
            float4 prev;
        };
        Pref pf[2];
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx64 = pass * 32 + lane;
            int tok = idx64 >> 2, sp = idx64 & 3;
            int r_tok = wy * 4 - a.oy + (tok >> 2);
            int c_tok = wx * 4 - a.ox + (tok & 3);
            int px = c_tok * 2 + (sp & 1);
            int py = r_tok * 2 + (sp >> 1);
            bool ok = (r_tok >= 0 && r_tok < a.H && c_tok >= 0 && c_tok < a.W && px < a.rw && py < a.rh);
            pf[pass].valid = ok;
            pf[pass].px = px;
            pf[pass].py = py;
            pf[pass].w0 = 0u;
            pf[pass].prev = make_float4(0, 0, 0, 0);
            if (ok) {
                size_t ridx = size_t(py) * a.rw + px;
                pf[pass].ridx = ridx;
                uint2 mc_pair = __ldg(reinterpret_cast<const uint2*>(&d_motion_col[ridx]));
                pf[pass].w0 = mc_pair.y;
                float2 mv = __half22float2(*reinterpret_cast<const __half2*>(&mc_pair.x));
                float hx = ((float(px) + 0.5f) - a.jx) * kx + mv.x;
                float hy = ((float(py) + 0.5f) - a.jy) * ky + mv.y;
                if (!a.reset && hx >= 0.0f && hx <= float(a.dw) && hy >= 0.0f && hy <= float(a.dh)) {
                    pf[pass].prev = d3d_tex2d(a.h_latent_prev, (hx * inv_kx + a.jpx) * a.inv_rw,
                                                               (hy * inv_ky + a.jpy) * a.inv_rh);
                }
            }
        }

        constexpr float M_LOG2E = -1.4426950408889634f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (!pf[pass].valid) continue;
            int idx64 = pass * 32 + lane;
            int tok = idx64 >> 2, sp = idx64 & 3;
            const uint8_t* codes = &smem.h[tok][sp * 17];

            uint32_t h34 = cvt_e4m3x2_to_f16x2(uint16_t(codes[3]) | (uint16_t(codes[4]) << 8));
            float2 f34 = __half22float2(*reinterpret_cast<__half2*>(&h34));
            uint32_t h5 = cvt_e4m3x2_to_f16x2(uint16_t(codes[5]));
            float v3 = f34.x, v4 = f34.y, v5 = __low2float(*reinterpret_cast<__half2*>(&h5));
            float vm = fmaxf(fmaxf(v3, v4), v5);
            constexpr float LOG2E = 1.4426950408889634f;
            float2 e34 = __half22float2(ex2_approx_f16x2(__floats2half2_rn((v3 - vm) * LOG2E, (v4 - vm) * LOG2E)));
            float e3 = e34.x, e4 = e34.y;
            float e5 = __half2float(ex2_approx_f16(__float2half_rn((v5 - vm) * LOG2E)));
            float isum;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(isum) : "f"((e3 + e4) + e5));

            const uint8_t c6 = codes[6], c7 = codes[7];
            uint32_t a0 = __ldg(&dec0_tab[codes[0]]) & 0xFFu;
            uint32_t a1 = __ldg(&dec0_tab[codes[1]]) & 0xFFu;
            uint32_t a2 = __ldg(&dec0_tab[codes[2]]) & 0xFFu;
            const uint2* tab_sc = reinterpret_cast<const uint2*>(&dec0_tab[1536]);
            uint2 sc6 = __ldg(&tab_sc[c6]);
            uint2 sc7 = __ldg(&tab_sc[c7]);
            uint32_t c0h_bits = sc6.y >> 16;
            uint32_t c1h_bits = sc7.y >> 16;
            float sx = __uint_as_float(sc6.x);
            float sy = __uint_as_float(sc7.x);
            float rho = __uint_as_float(__ldg(&dec0_tab[512 + codes[8]]));
            uint32_t c2h_bits = uint32_t(__half_as_ushort(__float2half_rn(M_LOG2E * (sx * sy) * rho)));

            uint32_t w1 = c0h_bits | (c1h_bits << 16);
            uint32_t b0 = uint32_t(__float2uint_rn(__saturatef(e3 * isum) * 255.0f));
            uint32_t b1 = uint32_t(__float2uint_rn(__saturatef(e4 * isum) * 255.0f));
            uint32_t b2 = uint32_t(__float2uint_rn(__saturatef(e5 * isum) * 255.0f));
            uint32_t w2 = c2h_bits | (b0 << 16) | (b1 << 24);
            uint32_t w3 = b2 | (a0 << 8) | (a1 << 16) | (a2 << 24);
            out_rf0[pf[pass].ridx] = make_uint4(pf[pass].w0, w1, w2, w3);

            float p_arr[4] = {pf[pass].prev.x, pf[pass].prev.y, pf[pass].prev.z, pf[pass].prev.w};
            int8_t lq[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t zg = __ldg(&dec0_tab[768 + codes[13 + c]]);
                uint32_t gg = __ldg(&dec0_tab[768 + codes[9 + c]]);
                float z = __half2float(*reinterpret_cast<__half*>(&zg));
                uint16_t gh_bits = uint16_t(gg >> 16);
                float gv = __half2float(*reinterpret_cast<__half*>(&gh_bits));
                float L = fmaf(z, gv - p_arr[c], p_arr[c]);
                lq[c] = int8_t(rintf(fminf(fmaxf(L, -1.0f), 1.0f) * 127.0f));
            }
            surf2Dwrite(make_char4(lq[0], lq[1], lq[2], lq[3]), (cudaSurfaceObject_t)a.s_latent_out, pf[pass].px * 4, pf[pass].py);
        }
    };

    __syncwarp();
    uint16_t qB0[9], qB1[9];
    #pragma unroll
    for (int nt = 0; nt < 9; ++nt) {
        uint32_t bh = __ldg(&dec0_b_h2[nt * 4 + t]);
        uint32_t hA0 = bh, hA1 = bh, hB0 = bh, hB1 = bh;
        uint4 bw = __ldg(&dec0_W[nt * 32 + lane]);
        mma_m16n8k32_f16_e4m3(hA0, hA1, dA[0].x, dA[0].y, dA[0].z, dA[0].w, bw.x, bw.y, hA0, hA1);
        mma_m16n8k32_f16_e4m3(hB0, hB1, dB[0].x, dB[0].y, dB[0].z, dB[0].w, bw.x, bw.y, hB0, hB1);
        mma_m16n8k32_f16_e4m3(hA0, hA1, dA[1].x, dA[1].y, dA[1].z, dA[1].w, bw.z, bw.w, hA0, hA1);
        mma_m16n8k32_f16_e4m3(hB0, hB1, dB[1].x, dB[1].y, dB[1].z, dB[1].w, bw.z, bw.w, hB0, hB1);
        *reinterpret_cast<uint16_t*>(&smem.h[g][nt * 8 + 2 * t])  = cvt_f16x2_to_e4m3x2(hA0);
        *reinterpret_cast<uint16_t*>(&smem.h[g8][nt * 8 + 2 * t]) = cvt_f16x2_to_e4m3x2(hA1);
        qB0[nt] = cvt_f16x2_to_e4m3x2(hB0);
        qB1[nt] = cvt_f16x2_to_e4m3x2(hB1);
    }
    __syncwarp();
    const int wyA = winA / a.nwx, wxA = winA - wyA * a.nwx;
    decode_window(wyA, wxA);
    if (hasB) {
        __syncwarp();
        #pragma unroll
        for (int nt = 0; nt < 9; ++nt) {
            *reinterpret_cast<uint16_t*>(&smem.h[g][nt * 8 + 2 * t])  = qB0[nt];
            *reinterpret_cast<uint16_t*>(&smem.h[g8][nt * 8 + 2 * t]) = qB1[nt];
        }
        __syncwarp();
        const int wyB = winB / a.nwx, wxB = winB - wyB * a.nwx;
        decode_window(wyB, wxB);
    }
}

extern "C" __global__ __launch_bounds__(32, 20)
void bpm_dec1_dec0_hdr(const __grid_constant__ CubinDec1Dec0Args a) {
    bpm_dec1_dec0_u4_impl<false, false>(a);
}

extern "C" __global__ __launch_bounds__(32, 20)
void bpm_dec1_dec0_fused(const __grid_constant__ CubinDec1Dec0Args a) {
    bpm_dec1_dec0_u4_impl<true, false>(a);
}

// =============================================================================
// 7. 2-Vertical-Pixels/Thread Post Reconstruction (Direct D3D12 SRV/UAV!)
// =============================================================================
template <bool kDecodeSrgb, int SplatMode = 0, bool k1TapHist = false, bool kLogBlend = true, bool kSkipH2 = false>
__device__ __forceinline__ void bpm_post_recon_impl(const CubinPostReconArgs& a) {
    __shared__ uint4   sm_h0[14][24];
    __shared__ uint2   sm_h1[14][24];
    __shared__ uint2   sm_mnf[14][24];
    __shared__ __half2 sm_mc[14][24];

    const int bx0 = blockIdx.x * 32;
    const int by0 = blockIdx.y * 16;

    constexpr int kHalo = (SplatMode >= 2) ? 0 : 1;
    const int tile_x0 = int(floorf((float(bx0) + 0.5f) * a.rx + a.jx - 0.5f)) - kHalo;
    const int tile_y0 = int(floorf((float(by0) + 0.5f) * a.ry + a.jy - 0.5f)) - kHalo;
    const int tile_x1 = int(floorf((float(min(bx0 + 31, a.dw - 1)) + 0.5f) * a.rx + a.jx - 0.5f)) + 1;
    const int tile_y1 = int(floorf((float(min(by0 + 15, a.dh - 1) & ~1) + 0.5f) * a.ry + a.jy - 0.5f)) + 1;
    const int nx_rf = min(tile_x1 - tile_x0 + 1, 24);
    const int ny_rf = min(tile_y1 - tile_y0 + 1, 14);

    const uint4*   in_rf0       = reinterpret_cast<const uint4*>(a.in_rf0);
    const uint4*   d_motion_col = reinterpret_cast<const uint4*>(a.d_motion_col);
    uint32_t* disp_out_4b       = reinterpret_cast<uint32_t*>(a.disp_out_4b);
    const float* d_exp          = reinterpret_cast<const float*>(a.d_exp);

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

            float3 ec = unpack_disp_11_11_10(rf.x);
            __half2 ec_rg = __floats2half2_rn(ec.x, ec.y);
            uint32_t ebh  = uint32_t(__half_as_ushort(__float2half_rn(ec.z)));
            uint32_t ebc0 = ebh | ((rf.y & 0xFFFFu) << 16);
            uint32_t c12  = (rf.y >> 16) | ((rf.z & 0xFFFFu) << 16);
            __half2 b01   = __floats2half2_rn(float((rf.z >> 16) & 0xFFu) * INV255, float((rf.z >> 24) & 0xFFu) * INV255);
            __half2 b2a0  = __floats2half2_rn(float(rf.w & 0xFFu) * INV255, float((rf.w >> 8) & 0xFFu) * INV255);
            __half2 a12   = __floats2half2_rn(float((rf.w >> 16) & 0xFFu) * INV255, float((rf.w >> 24) & 0xFFu) * INV255);
            sm_h0[ry_l][rx_l] = make_uint4(*reinterpret_cast<uint32_t*>(&ec_rg), ebc0, c12, *reinterpret_cast<uint32_t*>(&b01));
            sm_h1[ry_l][rx_l] = make_uint2(*reinterpret_cast<uint32_t*>(&b2a0), *reinterpret_cast<uint32_t*>(&a12));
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
        const float px = (float(x) + 0.5f) * a.rx + a.jx;
        const float py_e = (float(y_even) + 0.5f) * a.ry + a.jy;
        const float py_o = py_e + a.ry;
        const int ax = int(floorf(px - 0.5f));
        const int by = int(floorf(py_e - 0.5f));

        const int lx0 = ax - tile_x0 - 1;
        const int ly0 = by - tile_y0 - 1;
        const float u0f = float(ax) - 0.5f - px;
        const float v0f_e = float(by) - 0.5f - py_e;
        const float v0f_o = v0f_e - a.ry;

        const __half u0 = __float2half_rn(u0f);
        const __half u1 = __float2half_rn(u0f + 1.0f);
        const __half u2 = __float2half_rn(u0f + 2.0f);
        const __half u2_0 = __hmul(u0, u0);
        const __half u2_1 = __hmul(u1, u1);
        const __half u2_2 = __hmul(u2, u2);

        const __half2 h_zero = __float2half2_rn(0.0f);
        const __half2 h_one  = __float2half2_rn(1.0f);
        const __half2 h_min_ex = __float2half2_rn(-13.0f);

        __half2 Wsum_eo = h_zero;
        __half2 e_rg = h_zero, e_bw = h_zero, e_b01 = h_zero, e_b2a = h_zero, e_a12 = h_zero;
        __half2 o_rg = h_zero, o_bw = h_zero, o_b01 = h_zero, o_b2a = h_zero, o_a12 = h_zero;

        auto accum_pair = [&](int ly, int lx, __half u, __half u2, __half2 v_eo, __half2 v2_eo) {
            uint4 h0 = sm_h0[ly][lx];
            uint2 h1 = sm_h1[ly][lx];
            __half2 ebc0 = *reinterpret_cast<__half2*>(&h0.y);
            __half2 c12  = *reinterpret_cast<__half2*>(&h0.z);
            __half c0u2  = __hmul(__high2half(ebc0), u2);
            __half c2u   = __hmul(__high2half(c12), u);
            __half2 ex_eo = __hfma2(__half2half2(__low2half(c12)), v2_eo,
                            __hfma2(__half2half2(c2u), v_eo, __half2half2(c0u2)));
            ex_eo = __hmax2(__hmin2(ex_eo, h_zero), h_min_ex);
            __half2 w_eo = ex2_approx_f16x2(ex_eo);
            Wsum_eo = __hadd2(Wsum_eo, w_eo);

            __half2 we = __low2half2(w_eo);
            __half2 wo = __high2half2(w_eo);
            __half2 t_rg  = *reinterpret_cast<__half2*>(&h0.x);
            __half2 t_b01 = *reinterpret_cast<__half2*>(&h0.w);
            __half2 t_b2a = *reinterpret_cast<__half2*>(&h1.x);
            __half2 t_a12 = *reinterpret_cast<__half2*>(&h1.y);

            e_rg  = __hfma2(we, t_rg,  e_rg);   o_rg  = __hfma2(wo, t_rg,  o_rg);
            e_bw  = __hfma2(we, ebc0,  e_bw);   o_bw  = __hfma2(wo, ebc0,  o_bw);
            e_b01 = __hfma2(we, t_b01, e_b01);  o_b01 = __hfma2(wo, t_b01, o_b01);
            e_b2a = __hfma2(we, t_b2a, e_b2a);  o_b2a = __hfma2(wo, t_b2a, o_b2a);
            e_a12 = __hfma2(we, t_a12, e_a12);  o_a12 = __hfma2(wo, t_a12, o_a12);
        };

        if constexpr (SplatMode == 2) {
            __half2 v_eo = __floats2half2_rn(v0f_e + 1.0f, v0f_o + 1.0f);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = ly0 + 1 + j;
                accum_pair(ly, lx0 + 1, u1, u2_1, v_eo, v2_eo);
                accum_pair(ly, lx0 + 2, u2, u2_2, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        } else if constexpr (SplatMode == 3) {
            // Zero-MUFU 2x2 bilinear splat inside loaded [ly0+1..2, lx0+1..2]
            float fx   = __saturatef(-(u0f + 1.0f));
            float omfx = 1.0f - fx;
            float fy_e = __saturatef(-(v0f_e + 1.0f));
            float fy_o = __saturatef(-(v0f_o + 1.0f));
            __half2 h_fx   = __float2half2_rn(fx);
            __half2 h_omfx = __float2half2_rn(omfx);
            __half2 h_fy   = __floats2half2_rn(fy_e, fy_o);
            __half2 h_omfy = __hsub2(h_one, h_fy);
            __half2 w_row[2][2] = {
                { __hmul2(h_omfx, h_omfy), __hmul2(h_fx, h_omfy) },
                { __hmul2(h_omfx, h_fy),   __hmul2(h_fx, h_fy)   }
            };
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ly = ly0 + 1 + j;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int lx = lx0 + 1 + i;
                    uint4 h0 = sm_h0[ly][lx];
                    uint2 h1 = sm_h1[ly][lx];
                    __half2 w_eo = w_row[j][i];
                    __half2 we = __low2half2(w_eo);
                    __half2 wo = __high2half2(w_eo);
                    __half2 t_rg  = *reinterpret_cast<__half2*>(&h0.x);
                    __half2 ebc0  = *reinterpret_cast<__half2*>(&h0.y);
                    __half2 t_b01 = *reinterpret_cast<__half2*>(&h0.w);
                    __half2 t_b2a = *reinterpret_cast<__half2*>(&h1.x);
                    __half2 t_a12 = *reinterpret_cast<__half2*>(&h1.y);
                    e_rg  = __hfma2(we, t_rg,  e_rg);   o_rg  = __hfma2(wo, t_rg,  o_rg);
                    e_bw  = __hfma2(we, ebc0,  e_bw);   o_bw  = __hfma2(wo, ebc0,  o_bw);
                    e_b01 = __hfma2(we, t_b01, e_b01);  o_b01 = __hfma2(wo, t_b01, o_b01);
                    e_b2a = __hfma2(we, t_b2a, e_b2a);  o_b2a = __hfma2(wo, t_b2a, o_b2a);
                    e_a12 = __hfma2(we, t_a12, e_a12);  o_a12 = __hfma2(wo, t_a12, o_a12);
                }
            }
            Wsum_eo = h_one;
        } else {
            __half2 v_eo = __floats2half2_rn(v0f_e, v0f_o);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                __half2 v2_eo = __hmul2(v_eo, v_eo);
                const int ly = ly0 + j;
                accum_pair(ly, lx0,     u0, u2_0, v_eo, v2_eo);
                accum_pair(ly, lx0 + 1, u1, u2_1, v_eo, v2_eo);
                accum_pair(ly, lx0 + 2, u2, u2_2, v_eo, v2_eo);
                v_eo = __hadd2(v_eo, h_one);
            }
        }

        const int fx = max(0, min(int(floorf(px)), a.rw - 1));
        const int flx = max(0, min(fx - tile_x0, nx_rf - 1));
        const float tx_mc = (px - 0.5f) - float(ax);
        const __half2 txh = __float2half2_rn(tx_mc);
        const int cx0 = lx0 + 1;
        const float2 Wsum_f2 = __half22float2(Wsum_eo);

        struct PixPrep {
            __half2 cbar_rg;
            __half  cbar_b;
            __half  w2_h;
            float   bh2, bo2;
            float2  mv1, mv2;
            bool    oob1, oob2, has2;
        };
        auto prep_pixel = [&](int y, float py, int ay, float Wsum,
                              __half2 a_rg, __half2 a_bw, __half2 a_b01, __half2 a_b2a, __half2 a_a12) -> PixPrep {
            PixPrep r{};
            float invW; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(invW) : "f"(fmaxf(Wsum, 1e-4f)));
            __half2 invWh = __float2half2_rn(invW);
            r.cbar_rg    = __hmul2(a_rg,  invWh);
            r.cbar_b     = __low2half(__hmul2(a_bw, invWh));
            float2 sig01 = __half22float2(__hmul2(a_b01, invWh));
            float2 sig2g = __half22float2(__hmul2(a_b2a, invWh));
            float2 bhbo  = __half22float2(__hmul2(a_a12, invWh));

            const float s0 = sig01.x, s1 = sig01.y, s2 = sig2g.x;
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

            const int fy = max(0, min(int(floorf(py)), a.rh - 1));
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
                r.mv1 = make_float2(float(x) + 0.5f + mv1.x, float(y) + 0.5f + mv1.y);
                r.oob1 = !(r.mv1.x >= 0.0f && r.mv1.x <= float(a.dw) && r.mv1.y >= 0.0f && r.mv1.y <= float(a.dh));
                if constexpr (!kSkipH2) {
                    if (w2 != 0.0f) {
                        float2 mv2 = pick_mv(second);
                        r.mv2 = make_float2(float(x) + 0.5f + mv2.x, float(y) + 0.5f + mv2.y);
                        r.oob2 = !(r.mv2.x >= 0.0f && r.mv2.x <= float(a.dw) && r.mv2.y >= 0.0f && r.mv2.y <= float(a.dh));
                        r.has2 = !r.oob2;
                    }
                }
            } else {
                w2 = 0.0f;
            }
            r.w2_h = __float2half_rn(w2);
            float alpha = __saturatef(a.s_param * Wsum * sig2g.y);
            r.bh2 = fmaf(alpha, 1.0f - bhbo.x, bhbo.x);
            r.bo2 = fmaf(alpha, 1.0f - bhbo.y, bhbo.y);
            return r;
        };

        auto finish_pixel = [&](int y, float py, const PixPrep& p, float3 h1, float3 h2) -> float3 {
            if (p.oob1 || p.oob2) {
                int oob_fx = max(0, min(int(floorf(px)), a.rw - 1));
                int oob_fy = max(0, min(int(floorf(py)), a.rh - 1));
                const float e_prev_fb = d_exp[1];
                float3 col = read_game_color_t<kDecodeSrgb>(a.h_col, int(a.col_bx) + oob_fx, int(a.col_by) + oob_fy,
                                                            a.inv_col_w, a.inv_col_h, a.inv_pre_exp);
                float3 fb = make_float3(enc_color_in(col.x, e_prev_fb), enc_color_in(col.y, e_prev_fb), enc_color_in(col.z, e_prev_fb));
                if (p.oob1) h1 = fb;
                if (p.oob2) h2 = fb;
            }
            const float w2 = __half2float(p.w2_h);
            float3 H = kSkipH2 ? h1 : make_float3(fmaf(w2, h2.x - h1.x, h1.x), fmaf(w2, h2.y - h1.y, h1.y), fmaf(w2, h2.z - h1.z, h1.z));
            float2 cbar_rg_f = __half22float2(p.cbar_rg);
            float cbar_b_f = __half2float(p.cbar_b);
            if constexpr (kLogBlend) {
                float3 Clog = make_float3(cbar_rg_f.x, cbar_rg_f.y, cbar_b_f);
                if (fabsf(er - 1.0f) > 1e-4f) {
                    constexpr float K = 0.36f * 0.3010299956639812f;
                    const float one_m_er = 1.0f - er;
                    H.x = K * __log2f(fmaxf(fmaf(dec_100_fast(H.x), er, one_m_er), 1e-4f));
                    H.y = K * __log2f(fmaxf(fmaf(dec_100_fast(H.y), er, one_m_er), 1e-4f));
                    H.z = K * __log2f(fmaxf(fmaf(dec_100_fast(H.z), er, one_m_er), 1e-4f));
                }
                float3 Hh = make_float3(fmaf(Clog.x - H.x, p.bh2, H.x), fmaf(Clog.y - H.y, p.bh2, H.y), fmaf(Clog.z - H.z, p.bh2, H.z));
                if (!isfinite(Hh.x + Hh.y + Hh.z)) Hh = Clog;
                surf2Dwrite(pack_r10_from_log(Hh.x, Hh.y, Hh.z), (cudaSurfaceObject_t)a.s_hist_out, x * 4, y);
#if !BPM_SKIP_DISP4B
                float3 Oh = make_float3(fmaf(Clog.x - H.x, p.bo2, H.x), fmaf(Clog.y - H.y, p.bo2, H.y), fmaf(Clog.z - H.z, p.bo2, H.z));
                if (!isfinite(Oh.x + Oh.y + Oh.z)) Oh = Clog;
                disp_out_4b[size_t(y) * a.dw + x] = pack_e_11_11_10(Oh.x, Oh.y, Oh.z);
#endif
                return Hh;
            } else {
                constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
                constexpr float K_R10 = (0.36f * 0.3010299956639812f) / 2.45f;
#if BPM_V13A_APPROX && !BPM_POST_MUFU_EXP
                float3 C100 = make_float3(
                    fast_exp2_pos_fma(fminf(fmaxf(cbar_rg_f.x, 1e-4f) * INV_K, 27.9f)),
                    fast_exp2_pos_fma(fminf(fmaxf(cbar_rg_f.y, 1e-4f) * INV_K, 27.9f)),
                    fast_exp2_pos_fma(fminf(fmaxf(cbar_b_f,    1e-4f) * INV_K, 27.9f)));
                float3 H100 = make_float3(
                    fast_exp2_pos_fma(fminf(fmaxf(H.x, 1e-4f), 3.0f) * INV_K),
                    fast_exp2_pos_fma(fminf(fmaxf(H.y, 1e-4f), 3.0f) * INV_K),
                    fast_exp2_pos_fma(fminf(fmaxf(H.z, 1e-4f), 3.0f) * INV_K));
#else
                float3 C100 = make_float3(
                    ex2_approx_f32(fmaxf(cbar_rg_f.x, 1e-4f) * INV_K),
                    ex2_approx_f32(fmaxf(cbar_rg_f.y, 1e-4f) * INV_K),
                    ex2_approx_f32(fmaxf(cbar_b_f,    1e-4f) * INV_K));
                float3 H100 = make_float3(dec_100_fast(H.x), dec_100_fast(H.y), dec_100_fast(H.z));
#endif
                if (er != 1.0f) {
                    const float one_m_er = 1.0f - er;
                    H100.x = fmaf(H100.x, er, one_m_er);
                    H100.y = fmaf(H100.y, er, one_m_er);
                    H100.z = fmaf(H100.z, er, one_m_er);
                }
                float3 dCH = make_float3(C100.x - H100.x, C100.y - H100.y, C100.z - H100.z);
                float3 Hh  = make_float3(fmaf(dCH.x, p.bh2, H100.x), fmaf(dCH.y, p.bh2, H100.y), fmaf(dCH.z, p.bh2, H100.z));

#if BPM_V13A_APPROX && !BPM_POST_MUFU_EXP
                float lhr = __saturatef(K_R10 * fast_log2_fma(fmaxf(Hh.x, 1e-4f)));
                float lhg = __saturatef(K_R10 * fast_log2_fma(fmaxf(Hh.y, 1e-4f)));
                float lhb = __saturatef(K_R10 * fast_log2_fma(fmaxf(Hh.z, 1e-4f)));
#else
                float lhr = __saturatef(K_R10 * __log2f(fmaxf(Hh.x, 1e-4f)));
                float lhg = __saturatef(K_R10 * __log2f(fmaxf(Hh.y, 1e-4f)));
                float lhb = __saturatef(K_R10 * __log2f(fmaxf(Hh.z, 1e-4f)));
#endif
                uint32_t ph = __float2uint_rn(lhr * 1023.0f)
                            | (__float2uint_rn(lhg * 1023.0f) << 10)
                            | (__float2uint_rn(lhb * 1023.0f) << 20);
                surf2Dwrite(ph, (cudaSurfaceObject_t)a.s_hist_out, x * 4, y);
#if !BPM_SKIP_DISP4B
                float lor = lhr, log_ = lhg, lob = lhb;
#if BPM_V13A_APPROX && !BPM_POST_MUFU_EXP
                if (fabsf(p.bh2 - p.bo2) > 0.04f) {
                    float3 Oh = make_float3(fmaf(dCH.x, p.bo2, H100.x), fmaf(dCH.y, p.bo2, H100.y), fmaf(dCH.z, p.bo2, H100.z));
                    lor  = __saturatef(K_R10 * fast_log2_fma(fmaxf(Oh.x, 1e-4f)));
                    log_ = __saturatef(K_R10 * fast_log2_fma(fmaxf(Oh.y, 1e-4f)));
                    lob  = __saturatef(K_R10 * fast_log2_fma(fmaxf(Oh.z, 1e-4f)));
                }
#else
                if (p.bh2 != p.bo2) {
                    float3 Oh = make_float3(fmaf(dCH.x, p.bo2, H100.x), fmaf(dCH.y, p.bo2, H100.y), fmaf(dCH.z, p.bo2, H100.z));
                    lor  = __saturatef(K_R10 * __log2f(fmaxf(Oh.x, 1e-4f)));
                    log_ = __saturatef(K_R10 * __log2f(fmaxf(Oh.y, 1e-4f)));
                    lob  = __saturatef(K_R10 * __log2f(fmaxf(Oh.z, 1e-4f)));
                }
#endif
                uint32_t pd = __float2uint_rn(lor  * 2047.0f)
                            | (__float2uint_rn(log_ * 2047.0f) << 11)
                            | (__float2uint_rn(lob  * 1023.0f) << 22);
                disp_out_4b[size_t(y) * a.dw + x] = pd;
#endif
                return Hh;
            }
        };

        if constexpr (k1TapHist) {
            // Overlap y_even and y_odd history TEX fetches in flight!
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
                make_float3(2.45f * ce1.x, 2.45f * ce1.y, 2.45f * ce1.z),
                make_float3(2.45f * ce2.x, 2.45f * ce2.y, 2.45f * ce2.z));
            if (has_o) {
                float3 Hh_o = finish_pixel(y_even + 1, py_o, po,
                    make_float3(2.45f * co1.x, 2.45f * co1.y, 2.45f * co1.z),
                    make_float3(2.45f * co2.x, 2.45f * co2.y, 2.45f * co2.z));
                Hh_sum.x += Hh_o.x; Hh_sum.y += Hh_o.y; Hh_sum.z += Hh_o.z;
            }
        } else {
            auto eval_5tap = [&](int y, float py, int ay, float Wsum,
                                 __half2 a_rg, __half2 a_bw, __half2 a_b01, __half2 a_b2a, __half2 a_a12) -> float3 {
                PixPrep p = prep_pixel(y, py, ay, Wsum, a_rg, a_bw, a_b01, a_b2a, a_a12);
                float3 h1 = make_float3(0.0f, 0.0f, 0.0f), h2 = make_float3(0.0f, 0.0f, 0.0f);
                if (a.reset == 0) {
                    Catmull5TC tc{};
                    float4 ct{}, cl{}, cc{}, cr{}, cb{}, c2{};
                    if (!p.oob1) {
                        tc = catmull5_tc(a.inv_dw, a.inv_dh, p.mv1.x, p.mv1.y);
                        ct = d3d_tex2d(a.h_hist_prev, tc.x12, tc.y0);
                        cl = d3d_tex2d(a.h_hist_prev, tc.x0,  tc.y12);
                        cc = d3d_tex2d(a.h_hist_prev, tc.x12, tc.y12);
                        cr = d3d_tex2d(a.h_hist_prev, tc.x3,  tc.y12);
                        cb = d3d_tex2d(a.h_hist_prev, tc.x12, tc.y3);
                    }
                    if (p.has2) c2 = d3d_tex2d(a.h_hist_prev, p.mv2.x * a.inv_dw, p.mv2.y * a.inv_dh);
                    if (!p.oob1) h1 = catmull5_eval(tc.fxy, ct, cl, cc, cr, cb);
                    if (p.has2)  h2 = make_float3(2.45f * c2.x, 2.45f * c2.y, 2.45f * c2.z);
                }
                return finish_pixel(y, py, p, h1, h2);
            };
            Hh_sum = eval_5tap(y_even, py_e, by, Wsum_f2.x, e_rg, e_bw, e_b01, e_b2a, e_a12);
            if (y_even + 1 < a.dh) {
                float3 Hh_o = eval_5tap(y_even + 1, py_o, int(floorf(py_o - 0.5f)), Wsum_f2.y, o_rg, o_bw, o_b01, o_b2a, o_a12);
                Hh_sum.x += Hh_o.x; Hh_sum.y += Hh_o.y; Hh_sum.z += Hh_o.z;
            }
        }
    }

    float mr = 0.25f * (Hh_sum.x + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.x, 1));
    float mg = 0.25f * (Hh_sum.y + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.y, 1));
    float mb = 0.25f * (Hh_sum.z + __shfl_xor_sync(0xFFFFFFFFu, Hh_sum.z, 1));
    if ((x & 1) == 0 && (x + 1) < a.dw && (y_even + 1) < a.dh) {
        if constexpr (kLogBlend) {
            surf2Dwrite(pack_r10_from_log(mr, mg, mb), (cudaSurfaceObject_t)a.s_reduced_out, (x >> 1) * 4, y_even >> 1);
        } else {
#if BPM_V13A_APPROX
            surf2Dwrite(pack_r10_from_100_fma(mr, mg, mb), (cudaSurfaceObject_t)a.s_reduced_out, (x >> 1) * 4, y_even >> 1);
#else
            surf2Dwrite(pack_r10_from_100(mr, mg, mb), (cudaSurfaceObject_t)a.s_reduced_out, (x >> 1) * 4, y_even >> 1);
#endif
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 5)
void bpm_post_recon_hdr(const __grid_constant__ CubinPostReconArgs a) {
#if defined(BPM_POST_CUSTOM)
    bpm_post_recon_impl<false, BPM_POST_SPLAT, BPM_POST_1TAP, BPM_POST_LOG_BLEND, BPM_POST_SKIP_H2>(a);
#elif BPM_V13A_APPROX >= 2
    bpm_post_recon_impl<false, BPM_V13B_SPLAT_MODE, true, true, true>(a);
#elif BPM_V13A_APPROX == 1
    bpm_post_recon_impl<false, 2, true, false, true>(a);
#else
    bpm_post_recon_impl<false, 2, false, false, false>(a);
#endif
}

extern "C" __global__ __launch_bounds__(256, 5)
void bpm_post_recon(const __grid_constant__ CubinPostReconArgs a) {
#if defined(BPM_POST_CUSTOM)
    bpm_post_recon_impl<true, BPM_POST_SPLAT, BPM_POST_1TAP, BPM_POST_LOG_BLEND, BPM_POST_SKIP_H2>(a);
#elif BPM_V13A_APPROX >= 2
    bpm_post_recon_impl<true, BPM_V13B_SPLAT_MODE, true, true, true>(a);
#elif BPM_V13A_APPROX == 1
    bpm_post_recon_impl<true, 2, true, false, true>(a);
#else
    bpm_post_recon_impl<true, 2, false, false, false>(a);
#endif
}

// =============================================================================
// 8. 1-Pass 2D-Tiled Separable 5-Tap Output Filter -> Direct D3D12 Output UAV!
// =============================================================================
template <bool kSpecializeEncodeSrgb, int kOutFmtKind>
__device__ __forceinline__ void bpm_output_filter_impl(const CubinOutputFilterArgs& a) {
#if BPM_OUT_TEX_MODE > 0
    // Zero-SMEM hardware-bilinear TEX downsampler reading h_hist_out directly!
    const int ox = blockIdx.x * 32 + threadIdx.x;
    const int oy0 = blockIdx.y * 16 + threadIdx.y;
    if (ox >= a.ow) return;
    const float inv_dw = 1.0f / float(a.dw);
    const float inv_dh = 1.0f / float(a.dh);
    const float inv_e = 1.0f / reinterpret_cast<const float*>(a.d_exp)[0];
    constexpr float INV_K = 1.0f / (0.36f * 0.3010299956639812f);
    const float out_scale = 0.01f * inv_e * a.pre_exp;
    const float out_bias  = -out_scale;
    const float log2_os   = __log2f(out_scale);
    const bool  fast_hdr_f16 = (out_scale >= 1e-3f);
    const __half2 h_inv_k   = __float2half2_rn(INV_K * 2.45f);
    const __half2 h_log2_os = __float2half2_rn(log2_os);
    const __half2 h_os      = __float2half2_rn(out_scale);
    const __half2 h_zero    = __float2half2_rn(0.0f);
    const __half2 h_15p99   = __float2half2_rn(15.99f);
    const __half2 h_1e4     = __float2half2_rn(1e-4f / 2.45f);
    const float cx = 1.5f * float(ox) + 0.75f;
    const float u  = cx * inv_dw;
    const int gx = int(a.out_bx) + ox;
    const cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;

    // Issue both vertical rows' TEX fetches back-to-back to overlap TEX latency!
    const int oy1 = oy0 + 8;
    const bool v0 = (oy0 < a.oh);
    const bool v1 = (oy1 < a.oh);
    float4 s0{}, s1{};
#if BPM_OUT_TEX_MODE == 1
    if (v0) s0 = d3d_tex2d(a.h_hist_out, u, (1.5f * float(oy0) + 0.75f) * inv_dh);
    if (v1) s1 = d3d_tex2d(a.h_hist_out, u, (1.5f * float(oy1) + 0.75f) * inv_dh);
#else
    // Mode 2: 5-tap sharpened cross (center + 4 corners at +-1.05 disp px, clamped to min/max)
    auto sample_sharp = [&](float cy) -> float4 {
        float vc = cy * inv_dh;
        float4 c  = d3d_tex2d(a.h_hist_out, u, vc);
        float4 t0 = d3d_tex2d(a.h_hist_out, (cx - 1.0f) * inv_dw, (cy - 1.0f) * inv_dh);
        float4 t1 = d3d_tex2d(a.h_hist_out, (cx + 1.0f) * inv_dw, (cy - 1.0f) * inv_dh);
        float4 t2 = d3d_tex2d(a.h_hist_out, (cx - 1.0f) * inv_dw, (cy + 1.0f) * inv_dh);
        float4 t3 = d3d_tex2d(a.h_hist_out, (cx + 1.0f) * inv_dw, (cy + 1.0f) * inv_dh);
        auto filt = [&](float cc, float a0, float a1, float a2, float a3) -> float {
            float lo = fminf(cc, fminf(fminf(a0, a1), fminf(a2, a3)));
            float hi = fmaxf(cc, fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)));
            float v  = fmaf(1.12f, cc, -0.03f * (a0 + a1 + a2 + a3));
            return fminf(fmaxf(v, lo), hi);
        };
        return make_float4(filt(c.x, t0.x, t1.x, t2.x, t3.x),
                           filt(c.y, t0.y, t1.y, t2.y, t3.y),
                           filt(c.z, t0.z, t1.z, t2.z, t3.z), 1.0f);
    };
    if (v0) s0 = sample_sharp(1.5f * float(oy0) + 0.75f);
    if (v1) s1 = sample_sharp(1.5f * float(oy1) + 0.75f);
#endif
    auto write_pix = [&](int oy, float4 s) {
        const int gy = int(a.out_by) + oy;
        if constexpr (kSpecializeEncodeSrgb && (kOutFmtKind == 0 || kOutFmtKind == 1)) {
            if (fast_hdr_f16) {
                __half2 q_rg   = __floats2half2_rn(s.x, s.y);
                __half  q_b    = __float2half_rn(s.z);
                __half2 x_rg   = __hmin2(__hfma2(__hmax2(q_rg, h_1e4), h_inv_k, h_log2_os), h_15p99);
                __half2 out_rg = __hmax2(__hsub2(ex2_approx_f16x2(x_rg), h_os), h_zero);
                __half  x_b    = __hmin(__hfma(__hmax(q_b, __low2half(h_1e4)), __low2half(h_inv_k), __low2half(h_log2_os)), __low2half(h_15p99));
                __half  out_b  = __hmax(__hsub(ex2_approx_f16(x_b), __low2half(h_os)), __low2half(h_zero));
                if constexpr (kOutFmtKind == 0) {
                    __half2 o23 = __halves2half2(out_b, __float2half_rn(1.0f));
                    ushort4 out_h;
                    out_h.x = *reinterpret_cast<uint16_t*>(&out_rg);
                    out_h.y = *(reinterpret_cast<uint16_t*>(&out_rg) + 1);
                    out_h.z = *reinterpret_cast<uint16_t*>(&o23);
                    out_h.w = *(reinterpret_cast<uint16_t*>(&o23) + 1);
                    surf2Dwrite(out_h, s_out, gx * 8, gy);
                } else {
                    float2 rgf = __half22float2(out_rg);
                    uint32_t v = pack_f11(rgf.x) | (pack_f11(rgf.y) << 11) | (pack_f10(__half2float(out_b)) << 22);
                    surf2Dwrite(v, s_out, gx * 4, gy);
                }
                return;
            }
        }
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
    const float log2_os   = __log2f(out_scale);
    const bool  fast_hdr_f16 = (out_scale >= 1e-3f);
    const __half2 h_inv_k   = __float2half2_rn(INV_K);
    const __half2 h_log2_os = __float2half2_rn(log2_os);
    const __half2 h_os      = __float2half2_rn(out_scale);
    const __half2 h_zero    = __float2half2_rn(0.0f);
    const __half2 h_15p99   = __float2half2_rn(15.99f);
    const __half2 h_1e4     = __float2half2_rn(1e-4f);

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

#if BPM_V13A_APPROX
        if constexpr (kSpecializeEncodeSrgb && (kOutFmtKind == 0 || kOutFmtKind == 1)) {
            if (fast_hdr_f16) {
                __half2 x_rg   = __hmin2(__hfma2(__hmax2(q_rg, h_1e4), h_inv_k, h_log2_os), h_15p99);
                __half2 out_rg = __hmax2(__hsub2(ex2_approx_f16x2(x_rg), h_os), h_zero);
                __half  x_b    = __hmin(__hfma(__hmax(q_b, __low2half(h_1e4)), __low2half(h_inv_k), __low2half(h_log2_os)), __low2half(h_15p99));
                __half  out_b  = __hmax(__hsub(ex2_approx_f16(x_b), __low2half(h_os)), __low2half(h_zero));
                if constexpr (kOutFmtKind == 0) {
                    __half2 o23 = __halves2half2(out_b, __float2half_rn(1.0f));
                    ushort4 out_h;
                    out_h.x = *reinterpret_cast<uint16_t*>(&out_rg);
                    out_h.y = *(reinterpret_cast<uint16_t*>(&out_rg) + 1);
                    out_h.z = *reinterpret_cast<uint16_t*>(&o23);
                    out_h.w = *(reinterpret_cast<uint16_t*>(&o23) + 1);
                    surf2Dwrite(out_h, s_out, gx * 8, gy);
                } else {
                    float2 rgf = __half22float2(out_rg);
                    uint32_t v = pack_f11(rgf.x) | (pack_f11(rgf.y) << 11) | (pack_f10(__half2float(out_b)) << 22);
                    surf2Dwrite(v, s_out, gx * 4, gy);
                }
                continue;
            }
        }
#endif

        float2 crg = __half22float2(q_rg);
        float  cb  = __half2float(q_b);

        float r = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(crg.x, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float g = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(crg.y, 1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);
        float b = fminf(fmaxf(fmaf(ex2_approx_f32(fminf(fmaxf(cb,    1e-4f), 3.0f) * INV_K), out_scale, out_bias), 0.0f), 65504.0f);

        const bool do_srgb = kSpecializeEncodeSrgb ? false : (a.encode_srgb != 0);
        if (do_srgb) {
            r = lin_to_srgb(fminf(r, 1.0f));
            g = lin_to_srgb(fminf(g, 1.0f));
            b = lin_to_srgb(fminf(b, 1.0f));
        }

        const int fmt_kind = (kOutFmtKind >= 0) ? kOutFmtKind : a.out_fmt_kind;
        switch (fmt_kind) {
            case 0: { // RGBA16F
                __half2 o01 = __floats2half2_rn(r, g);
                __half2 o23 = __floats2half2_rn(b, 1.0f);
                ushort4 out_h;
                out_h.x = *reinterpret_cast<uint16_t*>(&o01);
                out_h.y = *(reinterpret_cast<uint16_t*>(&o01) + 1);
                out_h.z = *reinterpret_cast<uint16_t*>(&o23);
                out_h.w = *(reinterpret_cast<uint16_t*>(&o23) + 1);
                surf2Dwrite(out_h, s_out, gx * 8, gy);
                break;
            }
            case 1: { // R11G11B10_FLOAT
                uint32_t v = pack_f11(r) | (pack_f11(g) << 11) | (pack_f10(b) << 22);
                surf2Dwrite(v, s_out, gx * 4, gy);
                break;
            }
            case 2: { // R10G10B10A2_UNORM
                uint32_t ir = uint32_t(__float2uint_rn(__saturatef(r) * 1023.0f));
                uint32_t ig = uint32_t(__float2uint_rn(__saturatef(g) * 1023.0f));
                uint32_t ib = uint32_t(__float2uint_rn(__saturatef(b) * 1023.0f));
                surf2Dwrite(ir | (ig << 10) | (ib << 20) | (3u << 30), s_out, gx * 4, gy);
                break;
            }
            case 3: { // R8G8B8A8_UNORM
                uchar4 u = make_uchar4(
                    uint8_t(__float2uint_rn(__saturatef(r) * 255.0f)),
                    uint8_t(__float2uint_rn(__saturatef(g) * 255.0f)),
                    uint8_t(__float2uint_rn(__saturatef(b) * 255.0f)), 255);
                surf2Dwrite(u, s_out, gx * 4, gy);
                break;
            }
            case 4: { // B8G8R8A8_UNORM
                uchar4 u = make_uchar4(
                    uint8_t(__float2uint_rn(__saturatef(b) * 255.0f)),
                    uint8_t(__float2uint_rn(__saturatef(g) * 255.0f)),
                    uint8_t(__float2uint_rn(__saturatef(r) * 255.0f)), 255);
                surf2Dwrite(u, s_out, gx * 4, gy);
                break;
            }
            case 5: { // R32G32B32A32_FLOAT
                surf2Dwrite(make_float4(r, g, b, 1.0f), s_out, gx * 16, gy);
                break;
            }
            case 6: { // R16G16B16A16_UNORM
                ushort4 u = make_ushort4(
                    uint16_t(__float2uint_rn(__saturatef(r) * 65535.0f)),
                    uint16_t(__float2uint_rn(__saturatef(g) * 65535.0f)),
                    uint16_t(__float2uint_rn(__saturatef(b) * 65535.0f)), 65535);
                surf2Dwrite(u, s_out, gx * 8, gy);
                break;
            }
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256, 6)
void bpm_output_filter_hdr_f16(const __grid_constant__ CubinOutputFilterArgs a) {
    bpm_output_filter_impl<true, 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 6)
void bpm_output_filter_hdr_r11(const __grid_constant__ CubinOutputFilterArgs a) {
    bpm_output_filter_impl<true, 1>(a);
}

extern "C" __global__ __launch_bounds__(256, 6)
void bpm_output_filter(const __grid_constant__ CubinOutputFilterArgs a) {
    bpm_output_filter_impl<false, -1>(a);
}
