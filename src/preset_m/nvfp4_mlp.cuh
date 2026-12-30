#pragma once
// Blackwell SM 12.0a (RTX 50-series) NVFP4 (e2m1 + ue4m3) Swin MLP Helpers & Offline Packers.
// Zero-Overhead Static-Scale NVFP4 with SmoothQuant alpha=0.5 RMSNorm2 Folding:
//   - Splits gamma2[c] = (sign * |g2|^0.5) on activation and |g2|^0.5 into W1 (alpha=0.5 SmoothQuant!)
//   - Analytical per-16-ch scales folded into gamma2_fp4_h2 (W1), gelu_q7_f32 coeffs (W2), and SF1/SF2!
//   - Zero absmax, zero shfl, zero rcp, zero FMUL rescaling, sfa = 0x38383838u (1.0f) constant!
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include "pack_sm120.h"

namespace bpm {

inline int d_col_to_a_k_fp4(int out_col) {
    int n = out_col >> 3;
    int t = (out_col >> 1) & 3;
    int j = out_col & 1;
    return ((n & 4) << 3) | (t << 3) | ((n & 3) << 1) | j;
}

inline int a_k_to_d_col_fp4(int k) {
    int hi32 = (k >> 5) & 1;
    int t    = (k >> 3) & 3;
    int n_lo = (k >> 1) & 3;
    int j    = k & 1;
    int n    = (hi32 << 2) | n_lo;
    return (n << 3) | (t << 1) | j;
}

inline int a_k_to_x1_col_fp4(int k) {
    int hi32 = (k >> 5) & 1;
    int t    = (k >> 3) & 3;
    int sub  = k & 7;
    return (hi32 << 5) + ((sub & 4) << 2) + (t << 2) + (sub & 3);
}

inline uint8_t nvfp4_e2m1_encode(float x) {
    static const float vals[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = std::fabs(x);
    int best = 0;
    float best_d = 1e30f;
    for (int i = 0; i < 8; ++i) {
        float d = std::fabs(ax - vals[i]);
        if (d < best_d || (d == best_d && (i & 1) == 0)) {
            best_d = d;
            best = i;
        }
    }
    return sign | uint8_t(best);
}

inline float nvfp4_ue4m3_decode(uint8_t b) {
    int exp = (b >> 3) & 0xF;
    int man = b & 7;
    if (exp == 0) return std::ldexp(float(man), -9);
    if (exp == 15 && man == 7) return 0.0f;
    return std::ldexp(1.0f + float(man) / 8.0f, exp - 7);
}

inline uint8_t nvfp4_ue4m3_encode(float x) {
    if (x <= 0.0f) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    uint8_t best = 0;
    float best_d = 1e30f;
    for (int b = 0; b <= 0x7E; ++b) {
        float v = nvfp4_ue4m3_decode(uint8_t(b));
        float d = std::fabs(x - v);
        if (d < best_d || (d == best_d && (b & 1) == 0)) {
            best_d = d;
            best = uint8_t(b);
        }
    }
    return best;
}

// SmoothQuant alpha=0.5 analytical scales from RMSNorm2 gamma2 + W1 + b1 (zero dataset!)
inline void compute_analytical_nvfp4_scales(
    const float* gamma2, const float* W1, const float* b1, int C, int MLP,
    std::vector<float>& gamma2_folded,
    std::vector<float>& W1_folded,
    std::vector<float>& s_act1,
    std::vector<float>& s_act2,
    std::vector<float>& inv_s2,
    float k_sigma1 = 3.0f, float k_sigma2 = 2.8f)
{
    const int C_pad = ((C + 63) / 64) * 64;
    const int KB64 = C_pad / 64;
    const int MB = MLP / 64;
    gamma2_folded.assign(C, 0.0f);
    W1_folded.resize(size_t(MLP) * C);
    s_act1.assign(C_pad / 16, 1.0f);
    s_act2.assign(MLP / 16, 1.0f);
    inv_s2.assign(MLP / 16, 1.0f);

    // SmoothQuant alpha = 0.5: g_w[c] = sqrt(|gamma2[c]|), g_act[c] = gamma2[c] / g_w[c]
    std::vector<float> g_act(C), g_w(C);
    for (int c = 0; c < C; ++c) {
        float gw = std::sqrt(std::fabs(gamma2[c]) + 1e-6f);
        g_w[c] = gw;
        g_act[c] = gamma2[c] / gw;
    }

    for (int kb = 0; kb < KB64; ++kb) {
        for (int blk = 0; blk < 4; ++blk) {
            float gmax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int lc = kb * 64 + a_k_to_x1_col_fp4(blk * 16 + j);
                if (lc < C) gmax = std::max(gmax, std::fabs(g_act[lc]));
            }
            float s = std::max((k_sigma1 * gmax) / 6.0f, 1e-4f);
            s_act1[kb * 4 + blk] = s;
            float inv = 1.0f / s;
            for (int j = 0; j < 16; ++j) {
                int lc = kb * 64 + a_k_to_x1_col_fp4(blk * 16 + j);
                if (lc < C) gamma2_folded[lc] = g_act[lc] * inv;
            }
        }
    }

    std::vector<float> peak_h(MLP, 0.25f);
    for (int m = 0; m < MLP; ++m) {
        double ss = 0.0;
        for (int c = 0; c < C; ++c) {
            float w = W1[size_t(m) * C + c];
            W1_folded[size_t(m) * C + c] = w * g_w[c];
            double wg = double(w) * double(gamma2[c]);
            ss += wg * wg;
        }
        float std_h = float(std::sqrt(ss));
        float p_pos = b1[m] + k_sigma2 * std_h;
        peak_h[m] = std::max(p_pos, 0.25f);
    }

    for (int mb = 0; mb < MB; ++mb) {
        for (int blk = 0; blk < 4; ++blk) {
            float hmax = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int lc = mb * 64 + a_k_to_d_col_fp4(blk * 16 + j);
                hmax = std::max(hmax, peak_h[lc]);
            }
            float s = std::max(hmax / 6.0f, 1e-4f);
            s_act2[mb * 4 + blk] = s;
            inv_s2[mb * 4 + blk] = 1.0f / s;
        }
    }
}

inline void pack_w1_nvfp4(
    const float* W1, int MLP, int C,
    std::vector<uint4>& w_u4, std::vector<uint2>& sf_u2,
    const float* s_act1 = nullptr)
{
    const int C_pad = ((C + 63) / 64) * 64;
    const int MB = MLP / 64;
    const int KB64 = C_pad / 64;
    w_u4.assign(size_t(MB) * KB64 * 4 * 32, make_uint4(0, 0, 0, 0));
    sf_u2.assign(size_t(MB) * KB64 * 32, make_uint2(0, 0));

    std::vector<uint8_t> nibs(size_t(MLP) * C_pad, 0);
    std::vector<uint8_t> sfs(size_t(MLP) * (C_pad / 16), 0);

    for (int r = 0; r < MLP; ++r) {
        for (int kb = 0; kb < KB64; ++kb) {
            for (int blk = 0; blk < 4; ++blk) {
                float sa = s_act1 ? s_act1[kb * 4 + blk] : 1.0f;
                float am = 0.0f;
                float vals[16];
                for (int j = 0; j < 16; ++j) {
                    int k_slot = blk * 16 + j;
                    int lc = kb * 64 + a_k_to_x1_col_fp4(k_slot);
                    vals[j] = (lc < C) ? W1[size_t(r) * C + lc] : 0.0f;
                    am = std::max(am, std::fabs(vals[j]));
                }
                uint8_t sb = nvfp4_ue4m3_encode((am / 6.0f) * sa);
                float sf_v = nvfp4_ue4m3_decode(sb);
                float inv_s = (sf_v > 0.0f) ? (sa / sf_v) : 0.0f;
                sfs[size_t(r) * (C_pad / 16) + kb * 4 + blk] = sb;
                for (int j = 0; j < 16; ++j) {
                    int k_slot = blk * 16 + j;
                    nibs[size_t(r) * C_pad + kb * 64 + k_slot] = nvfp4_e2m1_encode(vals[j] * inv_s);
                }
            }
        }
    }

    for (int mb = 0; mb < MB; ++mb) {
        for (int kb = 0; kb < KB64; ++kb) {
            for (int np = 0; np < 4; ++np) {
                uint4* dst = &w_u4[((size_t(mb) * KB64 + kb) * 4 + np) * 32];
                for (int lane = 0; lane < 32; ++lane) {
                    int g = lane >> 2, t = lane & 3;
                    auto pack_tile = [&](int nt_local, uint32_t& b0, uint32_t& b1) {
                        int r = mb * 64 + 8 * nt_local + g;
                        b0 = 0; b1 = 0;
                        for (int j = 0; j < 8; ++j) {
                            b0 |= uint32_t(nibs[size_t(r) * C_pad + kb * 64 + 8 * t + j]) << (4 * j);
                            b1 |= uint32_t(nibs[size_t(r) * C_pad + kb * 64 + 32 + 8 * t + j]) << (4 * j);
                        }
                    };
                    uint32_t a0, a1, c0, c1;
                    pack_tile(2 * np + 0, a0, a1);
                    pack_tile(2 * np + 1, c0, c1);
                    dst[lane] = make_uint4(a0, a1, c0, c1);
                }
            }
            uint2* sdst = &sf_u2[(size_t(mb) * KB64 + kb) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2, t = lane & 3;
                int r0 = mb * 64 + 8 * (0 + t) + g;
                int r1 = mb * 64 + 8 * (4 + t) + g;
                const uint8_t* sp0 = &sfs[size_t(r0) * (C_pad / 16) + kb * 4];
                const uint8_t* sp1 = &sfs[size_t(r1) * (C_pad / 16) + kb * 4];
                uint32_t u0 = uint32_t(sp0[0]) | (uint32_t(sp0[1]) << 8) | (uint32_t(sp0[2]) << 16) | (uint32_t(sp0[3]) << 24);
                uint32_t u1 = uint32_t(sp1[0]) | (uint32_t(sp1[1]) << 8) | (uint32_t(sp1[2]) << 16) | (uint32_t(sp1[3]) << 24);
                sdst[lane] = make_uint2(u0, u1);
            }
        }
    }
}

inline void pack_w2_nvfp4(
    const float* W2, int C, int MLP,
    std::vector<uint4>& w_u4, std::vector<uint32_t>& sf_u32,
    const float* s_act2 = nullptr)
{
    const int MB = MLP / 64;
    const int NT = C / 8;
    w_u4.assign(size_t(MB) * (NT / 2) * 32, make_uint4(0, 0, 0, 0));
    sf_u32.assign(size_t(MB) * (NT / 4) * 32, 0u);

    std::vector<uint8_t> nibs(size_t(C) * MLP, 0);
    std::vector<uint8_t> sfs(size_t(C) * (MLP / 16), 0);

    for (int r = 0; r < C; ++r) {
        int lr = (r & ~31) + d_col_to_a_k(r & 31);
        for (int mb = 0; mb < MB; ++mb) {
            for (int blk = 0; blk < 4; ++blk) {
                float sa = s_act2 ? s_act2[mb * 4 + blk] : 1.0f;
                float am = 0.0f;
                float vals[16];
                for (int j = 0; j < 16; ++j) {
                    int k_slot = blk * 16 + j;
                    int lc = mb * 64 + a_k_to_d_col_fp4(k_slot);
                    vals[j] = W2[size_t(lr) * MLP + lc];
                    am = std::max(am, std::fabs(vals[j]));
                }
                uint8_t sb = nvfp4_ue4m3_encode((am / 6.0f) * sa);
                float sf_v = nvfp4_ue4m3_decode(sb);
                float inv_s = (sf_v > 0.0f) ? (sa / sf_v) : 0.0f;
                sfs[size_t(r) * (MLP / 16) + mb * 4 + blk] = sb;
                for (int j = 0; j < 16; ++j) {
                    int k_slot = blk * 16 + j;
                    nibs[size_t(r) * MLP + mb * 64 + k_slot] = nvfp4_e2m1_encode(vals[j] * inv_s);
                }
            }
        }
    }

    for (int mb = 0; mb < MB; ++mb) {
        for (int np = 0; np < NT / 2; ++np) {
            uint4* dst = &w_u4[(size_t(mb) * (NT / 2) + np) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2, t = lane & 3;
                auto pack_tile = [&](int nt, uint32_t& b0, uint32_t& b1) {
                    int r = 8 * nt + g;
                    b0 = 0; b1 = 0;
                    for (int j = 0; j < 8; ++j) {
                        b0 |= uint32_t(nibs[size_t(r) * MLP + mb * 64 + 8 * t + j]) << (4 * j);
                        b1 |= uint32_t(nibs[size_t(r) * MLP + mb * 64 + 32 + 8 * t + j]) << (4 * j);
                    }
                };
                uint32_t a0, a1, c0, c1;
                pack_tile(2 * np + 0, a0, a1);
                pack_tile(2 * np + 1, c0, c1);
                dst[lane] = make_uint4(a0, a1, c0, c1);
            }
        }
        for (int nq = 0; nq < NT / 4; ++nq) {
            uint32_t* sdst = &sf_u32[(size_t(mb) * (NT / 4) + nq) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2, t = lane & 3;
                int r = 8 * (4 * nq + t) + g;
                const uint8_t* sp = &sfs[size_t(r) * (MLP / 16) + mb * 4];
                sdst[lane] = uint32_t(sp[0]) | (uint32_t(sp[1]) << 8)
                           | (uint32_t(sp[2]) << 16) | (uint32_t(sp[3]) << 24);
            }
        }
    }
}

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && BPM_USE_NVFP4_MLP

template <int TID_A, int TID_B>
__device__ __forceinline__ void mma_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb)
{
    if constexpr (TID_A == 0 && TID_B == 0) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{0,0},%15,{0,0};\n"
            : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c0),"f"(c1),"f"(c2),"f"(c3),"r"(sfa),"r"(sfb));
    } else if constexpr (TID_A == 0 && TID_B == 1) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{0,0},%15,{0,1};\n"
            : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c0),"f"(c1),"f"(c2),"f"(c3),"r"(sfa),"r"(sfb));
    } else if constexpr (TID_A == 0 && TID_B == 2) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{0,0},%15,{0,2};\n"
            : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c0),"f"(c1),"f"(c2),"f"(c3),"r"(sfa),"r"(sfb));
    } else if constexpr (TID_A == 0 && TID_B == 3) {
        asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13},%14,{0,0},%15,{0,3};\n"
            : "=f"(d0),"=f"(d1),"=f"(d2),"=f"(d3) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"f"(c0),"f"(c1),"f"(c2),"f"(c3),"r"(sfa),"r"(sfb));
    }
}

__device__ __forceinline__ float gelu_q7_f32_scaled(float h, float c0, float c1, float c2) {
    float y = fminf(fmaxf(h, -2.0f), 2.0f);
    return h * fmaf(y, fmaf(c2, fabsf(y), c1), c0);
}

__device__ __forceinline__ uint16_t cvt_4xf32_to_e2m1x4(float f0, float f1, float f2, float f3) {
    uint16_t out;
    asm("{\n"
        "  .reg .b8 b0, b1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3));
    return out;
}

__device__ __forceinline__ uint32_t cvt_8xf32_to_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7)
{
    uint32_t out;
    asm("{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3),
          "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
}

__device__ __forceinline__ uint32_t nvfp4_add_f16x2(uint32_t a, uint32_t b) {
    __half2 s = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&s);
}

__device__ __forceinline__ uint32_t add_f16x2_from_f32(uint32_t h2_u, float f0, float f1) {
    __half2 a = *reinterpret_cast<__half2*>(&h2_u);
    __half2 b = __floats2half2_rn(f0, f1);
    __half2 s = __hadd2(a, b);
    return *reinterpret_cast<uint32_t*>(&s);
}

__device__ __forceinline__ uint32_t cvt_4xh2_to_e2m1x8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    __half2 s0, __half2 s1, __half2 s2, __half2 s3)
{
    float2 f0 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&r0), s0));
    float2 f1 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&r1), s1));
    float2 f2 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&r2), s2));
    float2 f3 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&r3), s3));
    return cvt_8xf32_to_e2m1x8(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y);
}

// =============================================================================
// SMOOTHQUANT alpha=0.5 STATIC-SCALE NVFP4 RMSNorm2 + MLP (C=64, 96, 128; WPW=2)
// =============================================================================
template <int C, int NT>
__device__ __forceinline__ void rmsnorm2_to_nvfp4_static_2win(
    uint32_t x1A[NT][2], uint32_t x1B[NT][2],
    const uint4* __restrict__ gamma2_fp4_u4, const uint4* __restrict__ b2_u4,
    __half2 inv0A, __half2 inv1A, __half2 inv0B, __half2 inv1B,
    uint4 aA_fp4[(C + 63) / 64], uint4 smem_aB[C / 32][32],
    int lane, int t)
{
    constexpr int KB = C / 32;
    constexpr int KB64 = (C + 63) / 64;
    #pragma unroll
    for (int k64 = 0; k64 < KB64; ++k64) {
        int kb0 = 2 * k64 + 0, kb1 = 2 * k64 + 1;
        uint4 g0 = __ldg(&gamma2_fp4_u4[kb0 * 4 + t]);
        __half2 g0a = *reinterpret_cast<__half2*>(&g0.x), g0b = *reinterpret_cast<__half2*>(&g0.y);
        __half2 g0c = *reinterpret_cast<__half2*>(&g0.z), g0d = *reinterpret_cast<__half2*>(&g0.w);

        uint32_t qA0 = cvt_4xh2_to_e2m1x8(x1A[4*kb0+0][0], x1A[4*kb0+1][0], x1A[4*kb0+2][0], x1A[4*kb0+3][0],
                                          __hmul2(g0a, inv0A), __hmul2(g0b, inv0A), __hmul2(g0c, inv0A), __hmul2(g0d, inv0A));
        uint32_t qA1 = cvt_4xh2_to_e2m1x8(x1A[4*kb0+0][1], x1A[4*kb0+1][1], x1A[4*kb0+2][1], x1A[4*kb0+3][1],
                                          __hmul2(g0a, inv1A), __hmul2(g0b, inv1A), __hmul2(g0c, inv1A), __hmul2(g0d, inv1A));
        uint32_t qB0 = cvt_4xh2_to_e2m1x8(x1B[4*kb0+0][0], x1B[4*kb0+1][0], x1B[4*kb0+2][0], x1B[4*kb0+3][0],
                                          __hmul2(g0a, inv0B), __hmul2(g0b, inv0B), __hmul2(g0c, inv0B), __hmul2(g0d, inv0B));
        uint32_t qB1 = cvt_4xh2_to_e2m1x8(x1B[4*kb0+0][1], x1B[4*kb0+1][1], x1B[4*kb0+2][1], x1B[4*kb0+3][1],
                                          __hmul2(g0a, inv1B), __hmul2(g0b, inv1B), __hmul2(g0c, inv1B), __hmul2(g0d, inv1B));

        uint4 b20 = __ldg(&b2_u4[kb0 * 4 + t]);
        uint32_t b2a0[4] = { b20.x, b20.y, b20.z, b20.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1A[4*kb0+n][0] = nvfp4_add_f16x2(x1A[4*kb0+n][0], b2a0[n]); x1A[4*kb0+n][1] = nvfp4_add_f16x2(x1A[4*kb0+n][1], b2a0[n]);
            x1B[4*kb0+n][0] = nvfp4_add_f16x2(x1B[4*kb0+n][0], b2a0[n]); x1B[4*kb0+n][1] = nvfp4_add_f16x2(x1B[4*kb0+n][1], b2a0[n]);
        }

        uint32_t qA2 = 0u, qA3 = 0u, qB2 = 0u, qB3 = 0u;
        if (kb1 < KB) {
            uint4 g1 = __ldg(&gamma2_fp4_u4[kb1 * 4 + t]);
            __half2 g1a = *reinterpret_cast<__half2*>(&g1.x), g1b = *reinterpret_cast<__half2*>(&g1.y);
            __half2 g1c = *reinterpret_cast<__half2*>(&g1.z), g1d = *reinterpret_cast<__half2*>(&g1.w);
            qA2 = cvt_4xh2_to_e2m1x8(x1A[4*kb1+0][0], x1A[4*kb1+1][0], x1A[4*kb1+2][0], x1A[4*kb1+3][0],
                                     __hmul2(g1a, inv0A), __hmul2(g1b, inv0A), __hmul2(g1c, inv0A), __hmul2(g1d, inv0A));
            qA3 = cvt_4xh2_to_e2m1x8(x1A[4*kb1+0][1], x1A[4*kb1+1][1], x1A[4*kb1+2][1], x1A[4*kb1+3][1],
                                     __hmul2(g1a, inv1A), __hmul2(g1b, inv1A), __hmul2(g1c, inv1A), __hmul2(g1d, inv1A));
            qB2 = cvt_4xh2_to_e2m1x8(x1B[4*kb1+0][0], x1B[4*kb1+1][0], x1B[4*kb1+2][0], x1B[4*kb1+3][0],
                                     __hmul2(g1a, inv0B), __hmul2(g1b, inv0B), __hmul2(g1c, inv0B), __hmul2(g1d, inv0B));
            qB3 = cvt_4xh2_to_e2m1x8(x1B[4*kb1+0][1], x1B[4*kb1+1][1], x1B[4*kb1+2][1], x1B[4*kb1+3][1],
                                     __hmul2(g1a, inv1B), __hmul2(g1b, inv1B), __hmul2(g1c, inv1B), __hmul2(g1d, inv1B));
            uint4 b21 = __ldg(&b2_u4[kb1 * 4 + t]);
            uint32_t b2a1[4] = { b21.x, b21.y, b21.z, b21.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4*kb1+n][0] = nvfp4_add_f16x2(x1A[4*kb1+n][0], b2a1[n]); x1A[4*kb1+n][1] = nvfp4_add_f16x2(x1A[4*kb1+n][1], b2a1[n]);
                x1B[4*kb1+n][0] = nvfp4_add_f16x2(x1B[4*kb1+n][0], b2a1[n]); x1B[4*kb1+n][1] = nvfp4_add_f16x2(x1B[4*kb1+n][1], b2a1[n]);
            }
        }
        aA_fp4[k64] = make_uint4(qA0, qA1, qA2, qA3);
        smem_aB[k64][lane] = make_uint4(qB0, qB1, qB2, qB3);
    }
}

template <int C, int MLP, int NT>
__device__ __forceinline__ void swin_mlp_nvfp4_static_2win(
    const uint4*    __restrict__ W1_fp4,
    const uint2*    __restrict__ SF1_fp4,
    const uint4*    __restrict__ b1_u4,
    const float*    __restrict__ inv_s2_fp4,
    const uint4*    __restrict__ W2_fp4,
    const uint32_t* __restrict__ SF2_fp4,
    const uint4 aA_fp4[(C + 63) / 64],
    const uint4 smem_aB[C / 32][32],
    uint32_t x1A[NT][2], uint32_t x1B[NT][2],
    int lane, int t)
{
    constexpr int KB64 = (C + 63) / 64;
    constexpr int MB = MLP / 64;
    constexpr uint32_t SF_ONE = 0x38383838u;

    #pragma unroll 1
    for (int mb = 0; mb < MB; ++mb) {
        const uint4* w1_mb  = W1_fp4  + size_t(mb) * KB64 * 4 * 32;
        const uint2* sf1_mb = SF1_fp4 + size_t(mb) * KB64 * 32;

        uint32_t pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;

        // Scalar pA0..pB3 (no local-memory array indexing!) + 2-tile x 2-win W1 streaming!
        #pragma unroll
        for (int nq = 0; nq < 2; ++nq) {
            uint4 b14 = __ldg(&b1_u4[(2 * mb + nq) * 4 + t]);
            float inv_s = __ldg(&inv_s2_fp4[(2 * mb + nq) * 2 + (t >> 1)]);
            float c0 = 0.5f * inv_s, c1 = 0.412109375f * inv_s, c2 = -0.0810546875f * inv_s;

            uint32_t rA0, rA1, rB0, rB1;
            {
                float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&b14.x));
                float2 b1 = __half22float2(*reinterpret_cast<__half2*>(&b14.y));
                float hA00 = b0.x, hA01 = b0.y, hA02 = b0.x, hA03 = b0.y;
                float hB00 = b0.x, hB01 = b0.y, hB02 = b0.x, hB03 = b0.y;
                float hA10 = b1.x, hA11 = b1.y, hA12 = b1.x, hA13 = b1.y;
                float hB10 = b1.x, hB11 = b1.y, hB12 = b1.x, hB13 = b1.y;
                #pragma unroll
                for (int k64 = 0; k64 < KB64; ++k64) {
                    uint4 aa = aA_fp4[k64], ab = smem_aB[k64][lane];
                    uint2 sf12 = __ldg(&sf1_mb[k64 * 32 + lane]);
                    uint32_t sf1 = (nq == 0) ? sf12.x : sf12.y;
                    uint4 w01 = __ldg(&w1_mb[(k64 * 4 + 2 * nq + 0) * 32 + lane]);
                    mma_nvfp4<0, 0>(hA00, hA01, hA02, hA03, aa.x, aa.y, aa.z, aa.w, w01.x, w01.y, hA00, hA01, hA02, hA03, SF_ONE, sf1);
                    mma_nvfp4<0, 0>(hB00, hB01, hB02, hB03, ab.x, ab.y, ab.z, ab.w, w01.x, w01.y, hB00, hB01, hB02, hB03, SF_ONE, sf1);
                    mma_nvfp4<0, 1>(hA10, hA11, hA12, hA13, aa.x, aa.y, aa.z, aa.w, w01.z, w01.w, hA10, hA11, hA12, hA13, SF_ONE, sf1);
                    mma_nvfp4<0, 1>(hB10, hB11, hB12, hB13, ab.x, ab.y, ab.z, ab.w, w01.z, w01.w, hB10, hB11, hB12, hB13, SF_ONE, sf1);
                }
                rA0 = uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hA00, c0, c1, c2), gelu_q7_f32_scaled(hA01, c0, c1, c2),
                                                   gelu_q7_f32_scaled(hA10, c0, c1, c2), gelu_q7_f32_scaled(hA11, c0, c1, c2)));
                rA1 = uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hA02, c0, c1, c2), gelu_q7_f32_scaled(hA03, c0, c1, c2),
                                                   gelu_q7_f32_scaled(hA12, c0, c1, c2), gelu_q7_f32_scaled(hA13, c0, c1, c2)));
                rB0 = uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hB00, c0, c1, c2), gelu_q7_f32_scaled(hB01, c0, c1, c2),
                                                   gelu_q7_f32_scaled(hB10, c0, c1, c2), gelu_q7_f32_scaled(hB11, c0, c1, c2)));
                rB1 = uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hB02, c0, c1, c2), gelu_q7_f32_scaled(hB03, c0, c1, c2),
                                                   gelu_q7_f32_scaled(hB12, c0, c1, c2), gelu_q7_f32_scaled(hB13, c0, c1, c2)));
            }
            {
                float2 b2 = __half22float2(*reinterpret_cast<__half2*>(&b14.z));
                float2 b3 = __half22float2(*reinterpret_cast<__half2*>(&b14.w));
                float hA20 = b2.x, hA21 = b2.y, hA22 = b2.x, hA23 = b2.y;
                float hB20 = b2.x, hB21 = b2.y, hB22 = b2.x, hB23 = b2.y;
                float hA30 = b3.x, hA31 = b3.y, hA32 = b3.x, hA33 = b3.y;
                float hB30 = b3.x, hB31 = b3.y, hB32 = b3.x, hB33 = b3.y;
                #pragma unroll
                for (int k64 = 0; k64 < KB64; ++k64) {
                    uint4 aa = aA_fp4[k64], ab = smem_aB[k64][lane];
                    uint2 sf12 = __ldg(&sf1_mb[k64 * 32 + lane]);
                    uint32_t sf1 = (nq == 0) ? sf12.x : sf12.y;
                    uint4 w23 = __ldg(&w1_mb[(k64 * 4 + 2 * nq + 1) * 32 + lane]);
                    mma_nvfp4<0, 2>(hA20, hA21, hA22, hA23, aa.x, aa.y, aa.z, aa.w, w23.x, w23.y, hA20, hA21, hA22, hA23, SF_ONE, sf1);
                    mma_nvfp4<0, 2>(hB20, hB21, hB22, hB23, ab.x, ab.y, ab.z, ab.w, w23.x, w23.y, hB20, hB21, hB22, hB23, SF_ONE, sf1);
                    mma_nvfp4<0, 3>(hA30, hA31, hA32, hA33, aa.x, aa.y, aa.z, aa.w, w23.z, w23.w, hA30, hA31, hA32, hA33, SF_ONE, sf1);
                    mma_nvfp4<0, 3>(hB30, hB31, hB32, hB33, ab.x, ab.y, ab.z, ab.w, w23.z, w23.w, hB30, hB31, hB32, hB33, SF_ONE, sf1);
                }
                rA0 |= uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hA20, c0, c1, c2), gelu_q7_f32_scaled(hA21, c0, c1, c2),
                                                    gelu_q7_f32_scaled(hA30, c0, c1, c2), gelu_q7_f32_scaled(hA31, c0, c1, c2))) << 16;
                rA1 |= uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hA22, c0, c1, c2), gelu_q7_f32_scaled(hA23, c0, c1, c2),
                                                    gelu_q7_f32_scaled(hA32, c0, c1, c2), gelu_q7_f32_scaled(hA33, c0, c1, c2))) << 16;
                rB0 |= uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hB20, c0, c1, c2), gelu_q7_f32_scaled(hB21, c0, c1, c2),
                                                    gelu_q7_f32_scaled(hB30, c0, c1, c2), gelu_q7_f32_scaled(hB31, c0, c1, c2))) << 16;
                rB1 |= uint32_t(cvt_4xf32_to_e2m1x4(gelu_q7_f32_scaled(hB22, c0, c1, c2), gelu_q7_f32_scaled(hB23, c0, c1, c2),
                                                    gelu_q7_f32_scaled(hB32, c0, c1, c2), gelu_q7_f32_scaled(hB33, c0, c1, c2))) << 16;
            }
            if (nq == 0) { pA0 = rA0; pA1 = rA1; pB0 = rB0; pB1 = rB1; }
            else         { pA2 = rA0; pA3 = rA1; pB2 = rB0; pB3 = rB1; }
        }

        const uint4*    w2_mb  = W2_fp4  + size_t(mb) * (NT / 2) * 32;
        const uint32_t* sf2_mb = SF2_fp4 + size_t(mb) * (NT / 4) * 32;
        #pragma unroll
        for (int nq = 0; nq < NT / 4; ++nq) {
            uint32_t sf2 = __ldg(&sf2_mb[nq * 32 + lane]);
            const int n0 = 4 * nq;
            float dA0, dA1, dA2, dA3, dB0, dB1, dB2, dB3;

            uint4 w01 = __ldg(&w2_mb[(2 * nq + 0) * 32 + lane]);
            mma_nvfp4<0, 0>(dA0, dA1, dA2, dA3, pA0, pA1, pA2, pA3, w01.x, w01.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 0>(dB0, dB1, dB2, dB3, pB0, pB1, pB2, pB3, w01.x, w01.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1A[n0+0][0] = add_f16x2_from_f32(x1A[n0+0][0], dA0, dA1); x1A[n0+0][1] = add_f16x2_from_f32(x1A[n0+0][1], dA2, dA3);
            x1B[n0+0][0] = add_f16x2_from_f32(x1B[n0+0][0], dB0, dB1); x1B[n0+0][1] = add_f16x2_from_f32(x1B[n0+0][1], dB2, dB3);

            mma_nvfp4<0, 1>(dA0, dA1, dA2, dA3, pA0, pA1, pA2, pA3, w01.z, w01.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 1>(dB0, dB1, dB2, dB3, pB0, pB1, pB2, pB3, w01.z, w01.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1A[n0+1][0] = add_f16x2_from_f32(x1A[n0+1][0], dA0, dA1); x1A[n0+1][1] = add_f16x2_from_f32(x1A[n0+1][1], dA2, dA3);
            x1B[n0+1][0] = add_f16x2_from_f32(x1B[n0+1][0], dB0, dB1); x1B[n0+1][1] = add_f16x2_from_f32(x1B[n0+1][1], dB2, dB3);

            uint4 w23 = __ldg(&w2_mb[(2 * nq + 1) * 32 + lane]);
            mma_nvfp4<0, 2>(dA0, dA1, dA2, dA3, pA0, pA1, pA2, pA3, w23.x, w23.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 2>(dB0, dB1, dB2, dB3, pB0, pB1, pB2, pB3, w23.x, w23.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1A[n0+2][0] = add_f16x2_from_f32(x1A[n0+2][0], dA0, dA1); x1A[n0+2][1] = add_f16x2_from_f32(x1A[n0+2][1], dA2, dA3);
            x1B[n0+2][0] = add_f16x2_from_f32(x1B[n0+2][0], dB0, dB1); x1B[n0+2][1] = add_f16x2_from_f32(x1B[n0+2][1], dB2, dB3);

            mma_nvfp4<0, 3>(dA0, dA1, dA2, dA3, pA0, pA1, pA2, pA3, w23.z, w23.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 3>(dB0, dB1, dB2, dB3, pB0, pB1, pB2, pB3, w23.z, w23.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1A[n0+3][0] = add_f16x2_from_f32(x1A[n0+3][0], dA0, dA1); x1A[n0+3][1] = add_f16x2_from_f32(x1A[n0+3][1], dA2, dA3);
            x1B[n0+3][0] = add_f16x2_from_f32(x1B[n0+3][0], dB0, dB1); x1B[n0+3][1] = add_f16x2_from_f32(x1B[n0+3][1], dB2, dB3);
        }
    }
}

// =============================================================================
// WPW = 1 ZERO-SMEM SMOOTHQUANT STATIC-SCALE NVFP4 MLP (b1..b4!)
// =============================================================================
template <int C, int MLP, int NT>
__device__ __forceinline__ void rmsnorm2_and_mlp_nvfp4_static_1win(
    uint32_t x1[NT][2],
    const uint4*    __restrict__ gamma2_fp4_u4,
    const uint4*    __restrict__ b2_u4,
    __half2 inv0, __half2 inv1,
    const uint4*    __restrict__ W1_fp4,
    const uint2*    __restrict__ SF1_fp4,
    const uint4*    __restrict__ b1_u4,
    const float*    __restrict__ inv_s2_fp4,
    const uint4*    __restrict__ W2_fp4,
    const uint32_t* __restrict__ SF2_fp4,
    int lane, int t)
{
    constexpr int KB64 = C / 64;
    constexpr int MB = MLP / 64;
    constexpr uint32_t SF_ONE = 0x38383838u;

    uint4 a_fp4[KB64];
    #pragma unroll
    for (int k64 = 0; k64 < KB64; ++k64) {
        int kb0 = 2 * k64 + 0, kb1 = 2 * k64 + 1;
        uint4 g0 = __ldg(&gamma2_fp4_u4[kb0 * 4 + t]);
        uint4 g1 = __ldg(&gamma2_fp4_u4[kb1 * 4 + t]);
        __half2 g0a = *reinterpret_cast<__half2*>(&g0.x), g0b = *reinterpret_cast<__half2*>(&g0.y);
        __half2 g0c = *reinterpret_cast<__half2*>(&g0.z), g0d = *reinterpret_cast<__half2*>(&g0.w);
        __half2 g1a = *reinterpret_cast<__half2*>(&g1.x), g1b = *reinterpret_cast<__half2*>(&g1.y);
        __half2 g1c = *reinterpret_cast<__half2*>(&g1.z), g1d = *reinterpret_cast<__half2*>(&g1.w);
        a_fp4[k64] = make_uint4(
            cvt_4xh2_to_e2m1x8(x1[4*kb0+0][0], x1[4*kb0+1][0], x1[4*kb0+2][0], x1[4*kb0+3][0],
                               __hmul2(g0a, inv0), __hmul2(g0b, inv0), __hmul2(g0c, inv0), __hmul2(g0d, inv0)),
            cvt_4xh2_to_e2m1x8(x1[4*kb0+0][1], x1[4*kb0+1][1], x1[4*kb0+2][1], x1[4*kb0+3][1],
                               __hmul2(g0a, inv1), __hmul2(g0b, inv1), __hmul2(g0c, inv1), __hmul2(g0d, inv1)),
            cvt_4xh2_to_e2m1x8(x1[4*kb1+0][0], x1[4*kb1+1][0], x1[4*kb1+2][0], x1[4*kb1+3][0],
                               __hmul2(g1a, inv0), __hmul2(g1b, inv0), __hmul2(g1c, inv0), __hmul2(g1d, inv0)),
            cvt_4xh2_to_e2m1x8(x1[4*kb1+0][1], x1[4*kb1+1][1], x1[4*kb1+2][1], x1[4*kb1+3][1],
                               __hmul2(g1a, inv1), __hmul2(g1b, inv1), __hmul2(g1c, inv1), __hmul2(g1d, inv1)));
        uint4 b20 = __ldg(&b2_u4[kb0 * 4 + t]);
        uint4 b21 = __ldg(&b2_u4[kb1 * 4 + t]);
        uint32_t b2a0[4] = { b20.x, b20.y, b20.z, b20.w };
        uint32_t b2a1[4] = { b21.x, b21.y, b21.z, b21.w };
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            x1[4*kb0+n][0] = nvfp4_add_f16x2(x1[4*kb0+n][0], b2a0[n]); x1[4*kb0+n][1] = nvfp4_add_f16x2(x1[4*kb0+n][1], b2a0[n]);
            x1[4*kb1+n][0] = nvfp4_add_f16x2(x1[4*kb1+n][0], b2a1[n]); x1[4*kb1+n][1] = nvfp4_add_f16x2(x1[4*kb1+n][1], b2a1[n]);
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MB; ++mb) {
        const uint4* w1_mb  = W1_fp4  + size_t(mb) * KB64 * 4 * 32;
        const uint2* sf1_mb = SF1_fp4 + size_t(mb) * KB64 * 32;
        uint32_t p0, p1, p2, p3;
        #pragma unroll
        for (int nq = 0; nq < 2; ++nq) {
            uint4 b14 = __ldg(&b1_u4[(2 * mb + nq) * 4 + t]);
            float2 b0 = __half22float2(*reinterpret_cast<__half2*>(&b14.x));
            float2 b1 = __half22float2(*reinterpret_cast<__half2*>(&b14.y));
            float2 b2 = __half22float2(*reinterpret_cast<__half2*>(&b14.z));
            float2 b3 = __half22float2(*reinterpret_cast<__half2*>(&b14.w));
            float h[4][4] = {
                { b0.x, b0.y, b0.x, b0.y }, { b1.x, b1.y, b1.x, b1.y },
                { b2.x, b2.y, b2.x, b2.y }, { b3.x, b3.y, b3.x, b3.y }
            };
            #pragma unroll
            for (int k64 = 0; k64 < KB64; ++k64) {
                uint4 aa = a_fp4[k64];
                uint2 sf12 = __ldg(&sf1_mb[k64 * 32 + lane]);
                uint32_t sf1 = (nq == 0) ? sf12.x : sf12.y;
                uint4 w01 = __ldg(&w1_mb[(k64 * 4 + 2 * nq + 0) * 32 + lane]);
                uint4 w23 = __ldg(&w1_mb[(k64 * 4 + 2 * nq + 1) * 32 + lane]);
                mma_nvfp4<0, 0>(h[0][0], h[0][1], h[0][2], h[0][3], aa.x, aa.y, aa.z, aa.w, w01.x, w01.y, h[0][0], h[0][1], h[0][2], h[0][3], SF_ONE, sf1);
                mma_nvfp4<0, 1>(h[1][0], h[1][1], h[1][2], h[1][3], aa.x, aa.y, aa.z, aa.w, w01.z, w01.w, h[1][0], h[1][1], h[1][2], h[1][3], SF_ONE, sf1);
                mma_nvfp4<0, 2>(h[2][0], h[2][1], h[2][2], h[2][3], aa.x, aa.y, aa.z, aa.w, w23.x, w23.y, h[2][0], h[2][1], h[2][2], h[2][3], SF_ONE, sf1);
                mma_nvfp4<0, 3>(h[3][0], h[3][1], h[3][2], h[3][3], aa.x, aa.y, aa.z, aa.w, w23.z, w23.w, h[3][0], h[3][1], h[3][2], h[3][3], SF_ONE, sf1);
            }
            float inv_s = __ldg(&inv_s2_fp4[(2 * mb + nq) * 2 + (t >> 1)]);
            float c0 = 0.5f * inv_s, c1 = 0.412109375f * inv_s, c2 = -0.0810546875f * inv_s;
            uint32_t q0 = cvt_8xf32_to_e2m1x8(
                gelu_q7_f32_scaled(h[0][0], c0, c1, c2), gelu_q7_f32_scaled(h[0][1], c0, c1, c2),
                gelu_q7_f32_scaled(h[1][0], c0, c1, c2), gelu_q7_f32_scaled(h[1][1], c0, c1, c2),
                gelu_q7_f32_scaled(h[2][0], c0, c1, c2), gelu_q7_f32_scaled(h[2][1], c0, c1, c2),
                gelu_q7_f32_scaled(h[3][0], c0, c1, c2), gelu_q7_f32_scaled(h[3][1], c0, c1, c2));
            uint32_t q1 = cvt_8xf32_to_e2m1x8(
                gelu_q7_f32_scaled(h[0][2], c0, c1, c2), gelu_q7_f32_scaled(h[0][3], c0, c1, c2),
                gelu_q7_f32_scaled(h[1][2], c0, c1, c2), gelu_q7_f32_scaled(h[1][3], c0, c1, c2),
                gelu_q7_f32_scaled(h[2][2], c0, c1, c2), gelu_q7_f32_scaled(h[2][3], c0, c1, c2),
                gelu_q7_f32_scaled(h[3][2], c0, c1, c2), gelu_q7_f32_scaled(h[3][3], c0, c1, c2));
            if (nq == 0) { p0 = q0; p1 = q1; } else { p2 = q0; p3 = q1; }
        }

        const uint4*    w2_mb  = W2_fp4  + size_t(mb) * (NT / 2) * 32;
        const uint32_t* sf2_mb = SF2_fp4 + size_t(mb) * (NT / 4) * 32;
        #pragma unroll
        for (int nq = 0; nq < NT / 4; ++nq) {
            uint32_t sf2 = __ldg(&sf2_mb[nq * 32 + lane]);
            const int n0 = 4 * nq;
            float d00, d01, d02, d03, d10, d11, d12, d13;
            uint4 w01 = __ldg(&w2_mb[(2 * nq + 0) * 32 + lane]);
            mma_nvfp4<0, 0>(d00, d01, d02, d03, p0, p1, p2, p3, w01.x, w01.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 1>(d10, d11, d12, d13, p0, p1, p2, p3, w01.z, w01.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1[n0+0][0] = add_f16x2_from_f32(x1[n0+0][0], d00, d01); x1[n0+0][1] = add_f16x2_from_f32(x1[n0+0][1], d02, d03);
            x1[n0+1][0] = add_f16x2_from_f32(x1[n0+1][0], d10, d11); x1[n0+1][1] = add_f16x2_from_f32(x1[n0+1][1], d12, d13);
            uint4 w23 = __ldg(&w2_mb[(2 * nq + 1) * 32 + lane]);
            mma_nvfp4<0, 2>(d00, d01, d02, d03, p0, p1, p2, p3, w23.x, w23.y, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            mma_nvfp4<0, 3>(d10, d11, d12, d13, p0, p1, p2, p3, w23.z, w23.w, 0.f, 0.f, 0.f, 0.f, SF_ONE, sf2);
            x1[n0+2][0] = add_f16x2_from_f32(x1[n0+2][0], d00, d01); x1[n0+2][1] = add_f16x2_from_f32(x1[n0+2][1], d02, d03);
            x1[n0+3][0] = add_f16x2_from_f32(x1[n0+3][0], d10, d11); x1[n0+3][1] = add_f16x2_from_f32(x1[n0+3][1], d12, d13);
        }
    }
}

#endif // __CUDACC__ && __CUDA_ARCH__ >= 1200 && BPM_USE_NVFP4_MLP

} // namespace bpm
