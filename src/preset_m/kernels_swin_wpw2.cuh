#pragma once
// Blackwell SM 12.0 High-ILP Multi-Window-Per-Warp Register-Resident FP8->FP16 Swin Kernels:
//   - WPW=4 (4 windows/warp = 64 tokens!) for C=64 (enc1, dec1): 4x fewer weight loads, 0 spills!
//   - WPW=2 (2 windows/warp = 32 tokens!) for C=96 (enc2, dec2) & C=128 (b0..b5):
//       * aB staged in bank-conflict-free __shared__ -> 0 spills on C=128 & 4 CTAs/SM on C=96!
//       * kb-outer, n=0..3 inner loops -> 8-way to 16-way independent MMA ILP (0 Tensor Core stalls!)
//       * Native FP16x2 RMSNorm1 & RMSNorm2 using pre-packed gamma1_h2/gamma2_h2
#include "kernels_swin.cuh"
#ifndef BPM_USE_NVFP4_MLP
#define BPM_USE_NVFP4_MLP 0
#endif
#ifndef BPM_NVFP4_STAGE_MASK
#define BPM_NVFP4_STAGE_MASK 0x1F
#endif
#include "nvfp4_mlp.cuh"

namespace bpm {

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, __half2 b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hr = __hmul2(ha, b);
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ float f16x2_sum_sq(uint32_t u) {
    float2 f = __half22float2(*reinterpret_cast<__half2*>(&u));
    return fmaf(f.x, f.x, f.y * f.y);
}

__device__ __forceinline__ float add_f16x2_sq_f32(float acc, uint32_t u) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u));
    return fmaf(f.y, f.y, fmaf(f.x, f.x, acc));
}

__device__ __forceinline__ uint32_t add_f16x2_sq_h2(uint32_t acc, uint32_t u) {
    __half2 ha = *reinterpret_cast<const __half2*>(&u);
    __half2 hr = __hfma2(ha, ha, *reinterpret_cast<const __half2*>(&acc));
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ float f16x2_to_sum(uint32_t acc) {
    __half2 h = *reinterpret_cast<const __half2*>(&acc);
    return __half2float(__hadd(__low2half(h), __high2half(h)));
}

// =============================================================================
// WPW = 4 (4 windows/warp) for C=64 (enc1, dec1) — cuts weight loads by 4x!
// =============================================================================
template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFastGelu>
__global__ __launch_bounds__(128, 3)
void swin_block_wpw4_c64_kernel(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const __grid_constant__ SwinKernelParams p)
{
    static_assert(C == 64, "WPW4 kernel specialized for C=64");
    constexpr int KB = 2, NT = 8, WARPS = 4, WPW = 4;
    constexpr float TAU = 0.35337f, CAP = 32.369f;
    constexpr float INV_3CAP2 = 1.0f / (3.0f * CAP * CAP);
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ __half smem_V[WARPS][32][18];
    // Store a[1..3] in bank-conflict-free smem (3 * 2 * 4 * 32 * 4B = 3 KB/warp = 12 KB/CTA -> 0 spills!)
    __shared__ uint32_t smem_a[WARPS][3][KB][4][32];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int win0 = (blockIdx.x * WARPS + wid) * WPW;
    if (win0 >= total_wins) return;

    int r0[WPW], c0[WPW], r1[WPW], c1[WPW];
    bool en[WPW];
    uint32_t x1[WPW][NT][2];
    uint32_t a0[KB][4]; // window 0 stays in regs; windows 1..3 in smem_a!

    // Step 1 & 2: Load xw (+ skip), FP16x2 RMSNorm1, init x1 = xw + bp
    uint2 g1_0 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[(0 * 32 + t * 4) >> 1]);
    uint2 g1_1 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[(0 * 32 + t * 4 + 16) >> 1]);
    uint2 g1_2 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[(1 * 32 + t * 4) >> 1]);
    uint2 g1_3 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[(1 * 32 + t * 4 + 16) >> 1]);
    uint32_t bp_v[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) bp_v[nt] = p.bp_h2[nt * 4 + t];

    #pragma unroll
    for (int w = 0; w < WPW; ++w) {
        en[w] = (win0 + w) < total_wins;
        int wi = en[w] ? (win0 + w) : win0;
        int wy = wi / nwx, wx = wi - wy * nwx;
        r0[w] = wy * 4 - oy + (g >> 2);  c0[w] = wx * 4 - ox + (g & 3);
        r1[w] = wy * 4 - oy + (g8 >> 2); c1[w] = wx * 4 - ox + (g8 & 3);
        size_t b0 = (size_t(mirror_dev(r0[w], H)) * W + mirror_dev(c0[w], W)) * C;
        size_t b1 = (size_t(mirror_dev(r1[w], H)) * W + mirror_dev(c1[w], W)) * C;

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
                ss0 += f16x2_sum_sq(h0[n]);
                ss1 += f16x2_sum_sq(h1[n]);
                x1[w][4 * kb + n][0] = h0[n];
                x1[w][4 * kb + n][1] = h1[n];
            }
        }
        __half2 inv0_h = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
        __half2 inv1_h = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));

        uint2 gs0[2] = { g1_0, g1_2 }, gs1[2] = { g1_1, g1_3 };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            __half2 ga = *reinterpret_cast<__half2*>(&gs0[kb].x), gb = *reinterpret_cast<__half2*>(&gs0[kb].y);
            __half2 gc = *reinterpret_cast<__half2*>(&gs1[kb].x), gd = *reinterpret_cast<__half2*>(&gs1[kb].y);
            uint32_t qa0 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+0][0], __hmul2(ga, inv0_h)),
                                               hmul2_u32(x1[w][4*kb+1][0], __hmul2(gb, inv0_h)));
            uint32_t qa1 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+0][1], __hmul2(ga, inv1_h)),
                                               hmul2_u32(x1[w][4*kb+1][1], __hmul2(gb, inv1_h)));
            uint32_t qa2 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+2][0], __hmul2(gc, inv0_h)),
                                               hmul2_u32(x1[w][4*kb+3][0], __hmul2(gd, inv0_h)));
            uint32_t qa3 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+2][1], __hmul2(gc, inv1_h)),
                                               hmul2_u32(x1[w][4*kb+3][1], __hmul2(gd, inv1_h)));
            if (w == 0) { a0[kb][0] = qa0; a0[kb][1] = qa1; a0[kb][2] = qa2; a0[kb][3] = qa3; }
            else {
                smem_a[wid][w - 1][kb][0][lane] = qa0; smem_a[wid][w - 1][kb][1][lane] = qa1;
                smem_a[wid][w - 1][kb][2][lane] = qa2; smem_a[wid][w - 1][kb][3][lane] = qa3;
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1[w][4 * kb + n][0] = add_f16x2(x1[w][4 * kb + n][0], bp_v[4 * kb + n]);
                x1[w][4 * kb + n][1] = add_f16x2(x1[w][4 * kb + n][1], bp_v[4 * kb + n]);
            }
        }
    }

    // Steps 3-7: Multi-Head Attention sharing Wqk, Wv, B, Wp across ALL 4 windows!
    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint2* wq_hd = p.Wqk + size_t(hd) * 4 * KB * 32;
        const uint2* wv_hd = p.Wv  + size_t(hd) * 4 * KB * 32;
        const float4* B_hd = p.B   + size_t(hd) * 2 * 32;
        const uint2* wp_hd = p.Wp  + size_t(hd) * NT * 32;

        // Shared Wqk load across all 4 windows (4x reuse, 4-way MMA ILP!)
        uint32_t u[WPW][4];
        {
            uint16_t ur0[WPW][4], ur1[WPW][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t h0[WPW] = {0,0,0,0}, h1[WPW] = {0,0,0,0};
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wq_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(h0[0], h1[0], a0[kb][0], a0[kb][1], a0[kb][2], a0[kb][3], b.x, b.y, h0[0], h1[0]);
                    #pragma unroll
                    for (int w = 1; w < WPW; ++w) {
                        mma_m16n8k32_f16_e4m3(h0[w], h1[w],
                            smem_a[wid][w-1][kb][0][lane], smem_a[wid][w-1][kb][1][lane],
                            smem_a[wid][w-1][kb][2][lane], smem_a[wid][w-1][kb][3][lane],
                            b.x, b.y, h0[w], h1[w]);
                    }
                }
                #pragma unroll
                for (int w = 0; w < WPW; ++w) {
                    ur0[w][n] = cvt_f16x2_to_e4m3x2(h0[w]);
                    ur1[w][n] = cvt_f16x2_to_e4m3x2(h1[w]);
                }
            }
            #pragma unroll
            for (int w = 0; w < WPW; ++w) {
                u[w][0] = uint32_t(ur0[w][0]) | (uint32_t(ur0[w][1]) << 16);
                u[w][1] = uint32_t(ur1[w][0]) | (uint32_t(ur1[w][1]) << 16);
                u[w][2] = uint32_t(ur0[w][2]) | (uint32_t(ur0[w][3]) << 16);
                u[w][3] = uint32_t(ur1[w][2]) | (uint32_t(ur1[w][3]) << 16);
            }
        }

        // Shared Wv load across all 4 windows -> compute V_w -> smem_V -> O_w (streamed per window for smem_V, or load Wv once!)
        // Keep Wv loaded ONCE into 4x2 uint2 registers (16 regs) OR compute V for all 4 windows into smem?
        // 4 windows x 4 n x 2 h = 32 regs, or 2+2 batches (loads Wv twice = still 2x reuse, 0 spill!).
        // Better: compute all 4 V into 32 regs? No, 2 batches of 2 windows -> 8 regs for vB, reuse B0/B1 across all 4!
        float4 B0 = B_hd[lane], B1 = B_hd[32 + lane];
        uint32_t o[WPW][4];

        auto run_attn = [&](int w, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
            float s00, s01, s02, s03, s10, s11, s12, s13;
            mma_m16n8k32_f32_e4m3(s00, s01, s02, s03, u[w][0], u[w][1], u[w][2], u[w][3], u[w][0], u[w][2], B0.x, B0.y, B0.z, B0.w);
            mma_m16n8k32_f32_e4m3(s10, s11, s12, s13, u[w][0], u[w][1], u[w][2], u[w][3], u[w][1], u[w][3], B1.x, B1.y, B1.z, B1.w);
            auto cap_tau = [&](float s) -> float { float sc = fminf(fmaxf(s, -CAP), CAP); return TAU * (sc - sc * sc * sc * INV_3CAP2); };
            float z00 = cap_tau(s00), z01 = cap_tau(s01), z10 = cap_tau(s10), z11 = cap_tau(s11);
            float zm0 = subwarp4_max(fmaxf(fmaxf(z00, z01), fmaxf(z10, z11)));
            float e00 = __expf(z00 - zm0), e01 = __expf(z01 - zm0), e10 = __expf(z10 - zm0), e11 = __expf(z11 - zm0);
            float invs0 = __frcp_rn(subwarp4_sum((e00 + e01) + (e10 + e11)));
            uint32_t att0 = pack_f32x2_to_f16x2(e00 * invs0, e01 * invs0);
            uint32_t att2 = pack_f32x2_to_f16x2(e10 * invs0, e11 * invs0);
            float z02 = cap_tau(s02), z03 = cap_tau(s03), z12 = cap_tau(s12), z13 = cap_tau(s13);
            float zm1 = subwarp4_max(fmaxf(fmaxf(z02, z03), fmaxf(z12, z13)));
            float e02 = __expf(z02 - zm1), e03 = __expf(z03 - zm1), e12 = __expf(z12 - zm1), e13 = __expf(z13 - zm1);
            float invs1 = __frcp_rn(subwarp4_sum((e02 + e03) + (e12 + e13)));
            uint32_t att1 = pack_f32x2_to_f16x2(e02 * invs1, e03 * invs1);
            uint32_t att3 = pack_f32x2_to_f16x2(e12 * invs1, e13 * invs1);
            __syncwarp();
            uint16_t or0[4], or1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][2 * t]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][8 + 2 * t]);
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                or0[n] = cvt_f16x2_to_e4m3x2(h0); or1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
            o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16);
            o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            o2 = uint32_t(or0[2]) | (uint32_t(or0[3]) << 16);
            o3 = uint32_t(or1[2]) | (uint32_t(or1[3]) << 16);
            __syncwarp();
        };

        auto write_v_smem = [&](int n, uint32_t h0, uint32_t h1) {
            __half2 hh0 = *reinterpret_cast<__half2*>(&h0), hh1 = *reinterpret_cast<__half2*>(&h1);
            smem_V[wid][8 * n + 2 * t + 0][g]  = __low2half(hh0);
            smem_V[wid][8 * n + 2 * t + 1][g]  = __high2half(hh0);
            smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1);
            smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
        };

        // Batch 0: windows 0 & 1
        {
            uint32_t v1_h0[4], v1_h1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t ha0 = 0, ha1 = 0, hb0 = 0, hb1 = 0;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(ha0, ha1, a0[kb][0], a0[kb][1], a0[kb][2], a0[kb][3], b.x, b.y, ha0, ha1);
                    mma_m16n8k32_f16_e4m3(hb0, hb1, smem_a[wid][0][kb][0][lane], smem_a[wid][0][kb][1][lane],
                                          smem_a[wid][0][kb][2][lane], smem_a[wid][0][kb][3][lane], b.x, b.y, hb0, hb1);
                }
                write_v_smem(n, ha0, ha1);
                v1_h0[n] = hb0; v1_h1[n] = hb1;
            }
            run_attn(0, o[0][0], o[0][1], o[0][2], o[0][3]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) write_v_smem(n, v1_h0[n], v1_h1[n]);
            run_attn(1, o[1][0], o[1][1], o[1][2], o[1][3]);
        }
        // Batch 1: windows 2 & 3
        {
            uint32_t v3_h0[4], v3_h1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t ha0 = 0, ha1 = 0, hb0 = 0, hb1 = 0;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(ha0, ha1, smem_a[wid][1][kb][0][lane], smem_a[wid][1][kb][1][lane],
                                          smem_a[wid][1][kb][2][lane], smem_a[wid][1][kb][3][lane], b.x, b.y, ha0, ha1);
                    mma_m16n8k32_f16_e4m3(hb0, hb1, smem_a[wid][2][kb][0][lane], smem_a[wid][2][kb][1][lane],
                                          smem_a[wid][2][kb][2][lane], smem_a[wid][2][kb][3][lane], b.x, b.y, hb0, hb1);
                }
                write_v_smem(n, ha0, ha1);
                v3_h0[n] = hb0; v3_h1[n] = hb1;
            }
            run_attn(2, o[2][0], o[2][1], o[2][2], o[2][3]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) write_v_smem(n, v3_h0[n], v3_h1[n]);
            run_attn(3, o[3][0], o[3][1], o[3][2], o[3][3]);
        }

        // Shared Wp load across ALL 4 windows (4x reuse, 4-way MMA ILP!)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = wp_hd[nt * 32 + lane];
            #pragma unroll
            for (int w = 0; w < WPW; ++w) {
                mma_m16n8k32_f16_e4m3(x1[w][nt][0], x1[w][nt][1], o[w][0], o[w][1], o[w][2], o[w][3], b.x, b.y, x1[w][nt][0], x1[w][nt][1]);
            }
        }
    }

    // Step 8: FP16x2 RMSNorm2 across all 4 windows + shared gamma2_h2 & b2_h2
    {
        uint2 g2_0 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[(0 * 32 + t * 4) >> 1]);
        uint2 g2_1 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[(0 * 32 + t * 4 + 16) >> 1]);
        uint2 g2_2 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[(1 * 32 + t * 4) >> 1]);
        uint2 g2_3 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[(1 * 32 + t * 4 + 16) >> 1]);
        uint2 gs0[2] = { g2_0, g2_2 }, gs1[2] = { g2_1, g2_3 };
        uint32_t b2_v[NT];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) b2_v[nt] = p.b2_h2[nt * 4 + t];

        #pragma unroll
        for (int w = 0; w < WPW; ++w) {
            float ss0 = 0.0f, ss1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                ss0 += f16x2_sum_sq(x1[w][nt][0]);
                ss1 += f16x2_sum_sq(x1[w][nt][1]);
            }
            __half2 inv0_h = __float2half2_rn(rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS));
            __half2 inv1_h = __float2half2_rn(rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS));
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                __half2 ga = *reinterpret_cast<__half2*>(&gs0[kb].x), gb = *reinterpret_cast<__half2*>(&gs0[kb].y);
                __half2 gc = *reinterpret_cast<__half2*>(&gs1[kb].x), gd = *reinterpret_cast<__half2*>(&gs1[kb].y);
                uint32_t qa0 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+0][0], __hmul2(ga, inv0_h)),
                                                   hmul2_u32(x1[w][4*kb+1][0], __hmul2(gb, inv0_h)));
                uint32_t qa1 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+0][1], __hmul2(ga, inv1_h)),
                                                   hmul2_u32(x1[w][4*kb+1][1], __hmul2(gb, inv1_h)));
                uint32_t qa2 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+2][0], __hmul2(gc, inv0_h)),
                                                   hmul2_u32(x1[w][4*kb+3][0], __hmul2(gd, inv0_h)));
                uint32_t qa3 = cvt_f16x4_to_e4m3x4(hmul2_u32(x1[w][4*kb+2][1], __hmul2(gc, inv1_h)),
                                                   hmul2_u32(x1[w][4*kb+3][1], __hmul2(gd, inv1_h)));
                if (w == 0) { a0[kb][0] = qa0; a0[kb][1] = qa1; a0[kb][2] = qa2; a0[kb][3] = qa3; }
                else {
                    smem_a[wid][w - 1][kb][0][lane] = qa0; smem_a[wid][w - 1][kb][1][lane] = qa1;
                    smem_a[wid][w - 1][kb][2][lane] = qa2; smem_a[wid][w - 1][kb][3][lane] = qa3;
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    x1[w][4 * kb + n][0] = add_f16x2(x1[w][4 * kb + n][0], b2_v[4 * kb + n]);
                    x1[w][4 * kb + n][1] = add_f16x2(x1[w][4 * kb + n][1], b2_v[4 * kb + n]);
                }
            }
        }
    }

    // Steps 9 & 10: Streaming MLP sharing W1, b1, W2 across ALL 4 windows (4x weight reuse, 4-way MMA ILP!)
    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint2* w1_mb = p.W1 + size_t(mb) * 4 * KB * 32;
        const uint2* w2_mb = p.W2 + size_t(mb) * NT * 32;
        uint16_t hr0[WPW][4], hr1[WPW][4];

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b1h = p.b1_h2[(4 * mb + n) * 4 + t];
            uint32_t h0[WPW] = {b1h, b1h, b1h, b1h};
            uint32_t h1[WPW] = {b1h, b1h, b1h, b1h};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint2 b = w1_mb[(n * KB + kb) * 32 + lane];
                mma_m16n8k32_f16_e4m3(h0[0], h1[0], a0[kb][0], a0[kb][1], a0[kb][2], a0[kb][3], b.x, b.y, h0[0], h1[0]);
                #pragma unroll
                for (int w = 1; w < WPW; ++w) {
                    mma_m16n8k32_f16_e4m3(h0[w], h1[w],
                        smem_a[wid][w-1][kb][0][lane], smem_a[wid][w-1][kb][1][lane],
                        smem_a[wid][w-1][kb][2][lane], smem_a[wid][w-1][kb][3][lane],
                        b.x, b.y, h0[w], h1[w]);
                }
            }
            #pragma unroll
            for (int w = 0; w < WPW; ++w) {
                if constexpr (kFastGelu) {
                    hr0[w][n] = cvt_f16x2_to_e4m3x2(gelu_poly16_h2(h0[w]));
                    hr1[w][n] = cvt_f16x2_to_e4m3x2(gelu_poly16_h2(h1[w]));
                } else {
                    float d0, d1, d2, d3;
                    unpack_f16x2_to_f32x2(h0[w], d0, d1); unpack_f16x2_to_f32x2(h1[w], d2, d3);
                    hr0[w][n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d0), gelu_exact_f32(d1));
                    hr1[w][n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d2), gelu_exact_f32(d3));
                }
            }
        }
        uint32_t hv[WPW][4];
        #pragma unroll
        for (int w = 0; w < WPW; ++w) {
            hv[w][0] = uint32_t(hr0[w][0]) | (uint32_t(hr0[w][1]) << 16);
            hv[w][1] = uint32_t(hr1[w][0]) | (uint32_t(hr1[w][1]) << 16);
            hv[w][2] = uint32_t(hr0[w][2]) | (uint32_t(hr0[w][3]) << 16);
            hv[w][3] = uint32_t(hr1[w][2]) | (uint32_t(hr1[w][3]) << 16);
        }
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = w2_mb[nt * 32 + lane];
            #pragma unroll
            for (int w = 0; w < WPW; ++w) {
                mma_m16n8k32_f16_e4m3(x1[w][nt][0], x1[w][nt][1], hv[w][0], hv[w][1], hv[w][2], hv[w][3], b.x, b.y, x1[w][nt][0], x1[w][nt][1]);
            }
        }
    }

    // Store q8(x2) for all 4 windows
    #pragma unroll
    for (int w = 0; w < WPW; ++w) {
        const bool v0 = en[w] && (r0[w] >= 0 && r0[w] < H && c0[w] >= 0 && c0[w] < W);
        const bool v1 = en[w] && (r1[w] >= 0 && r1[w] < H && c1[w] >= 0 && c1[w] < W);
        const size_t ob0 = (size_t(r0[w]) * W + c0[w]) * C;
        const size_t ob1 = (size_t(r1[w]) * W + c1[w]) * C;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            if (v0) {
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(x1[w][4*kb+0][0], x1[w][4*kb+1][0]);
                *reinterpret_cast<uint32_t*>(&x_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(x1[w][4*kb+2][0], x1[w][4*kb+3][0]);
            }
            if (v1) {
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(x1[w][4*kb+0][1], x1[w][4*kb+1][1]);
                *reinterpret_cast<uint32_t*>(&x_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(x1[w][4*kb+2][1], x1[w][4*kb+3][1]);
            }
        }
    }
}

// =============================================================================
// WPW = 2 (2 windows/warp) for C=64, C=96 (enc2, dec2) & C=128 (b0..b5)
//   - aB staged in bank-conflict-free __shared__ -> 0 spills on C=128!
//   - kb-outer, n=0..3 inner -> 8-way independent MMA ILP!
//   - Native FP16x2 RMSNorm1 & RMSNorm2!
//   - kQ7Exact=true: FP16-acc S = U@U^T + B (2x TC rate!) + Q7 Softmax (0 ex2!) + Q7 GELU (5 FP16x2 ops!)
// =============================================================================
template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFastGelu, bool kQ7Exact = true, int WARPS = 4, bool kF16Sq = false>
__device__ __forceinline__ void swin_block_wpw2_impl(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    SwinKernelParams p)
{
    constexpr int KB = C / 32;
    constexpr int NT = C / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ __half smem_V[WARPS][32][18];       // 1.15 KB/warp
    __shared__ uint32_t smem_aB[WARPS][KB][4][32]; // 1/1.5/2 KB/warp -> frees 16 regs, 0 spills!

    const int wid = (WARPS == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int winA = (blockIdx.x * WARPS + wid) * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint32_t aA[KB][4];

    // Step 1 & 2: Load xw (+ skip) in FP16x2 + FP16x2 RMSNorm1 (recompute r/c at epilogue -> frees 8 regs, 0 spills!)
    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
                if constexpr (kF16Sq) { s0u = add_f16x2_sq_h2(s0u, h0[n]); s1u = add_f16x2_sq_h2(s1u, h1[n]); }
                else { ss0 = add_f16x2_sq_f32(ss0, h0[n]); ss1 = add_f16x2_sq_f32(ss1, h1[n]); }
                x1[4 * kb + n][0] = h0[n];  x1[4 * kb + n][1] = h1[n];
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
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);

        aA[kb][0] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A)));
        aA[kb][1] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A)));
        aA[kb][2] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A)));
        aA[kb][3] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A)));

        smem_aB[wid][kb][0][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B)));
        smem_aB[wid][kb][1][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B)));
        smem_aB[wid][kb][2][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B)));
        smem_aB[wid][kb][3][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B)));

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t bp_h = p.bp_h2[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h);
            x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h);
            x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
        }
    }

    // Steps 3-7: Multi-head Attention (kb-outer, n=0..3 inner -> 8-way independent MMA ILP!)
    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint2* wq_hd = p.Wqk + size_t(hd) * 4 * KB * 32;
        const uint2* wv_hd = p.Wv  + size_t(hd) * 4 * KB * 32;
        const uint2* wp_hd = p.Wp  + size_t(hd) * NT * 32;

        // 3a. Shared Wqk load (kb-outer, n=0..3 inner: 8 independent MMA chains!)
        uint32_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
        {
            uint32_t hA0[4] = {0,0,0,0}, hA1[4] = {0,0,0,0}, hB0[4] = {0,0,0,0}, hB1[4] = {0,0,0,0};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
                uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint2 b = wq_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                    mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab0, ab1, ab2, ab3, b.x, b.y, hB0[n], hB1[n]);
                }
            }
            uA0 = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]); uA1 = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
            uA2 = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]); uA3 = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            uB0 = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]); uB1 = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
            uB2 = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]); uB3 = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
        }

        // 3b. Shared Wv load (kb-outer, n=0..3 inner: 8 independent MMA chains!)
        uint32_t vB_h0[4] = {0,0,0,0}, vB_h1[4] = {0,0,0,0};
        {
            uint32_t vA_h0[4] = {0,0,0,0}, vA_h1[4] = {0,0,0,0};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
                uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(vA_h0[n], vA_h1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, vA_h0[n], vA_h1[n]);
                    mma_m16n8k32_f16_e4m3(vB_h0[n], vB_h1[n], ab0, ab1, ab2, ab3, b.x, b.y, vB_h0[n], vB_h1[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                __half2 hh0 = *reinterpret_cast<__half2*>(&vA_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vA_h1[n]);
                smem_V[wid][8 * n + 2 * t + 0][g]  = __low2half(hh0);
                smem_V[wid][8 * n + 2 * t + 1][g]  = __high2half(hh0);
                smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1);
                smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
            }
        }

        auto attn_from_smem = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                                  uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
            uint32_t att0, att1, att2, att3;
            if constexpr (kQ7Exact) {
                const uint2* Bh_hd = p.B_h2 + size_t(hd) * 2 * 32;
                uint2 B0h = Bh_hd[lane], B1h = Bh_hd[32 + lane];
                uint32_t s00_h, s01_h, s10_h, s11_h;
                mma_m16n8k32_f16_e4m3(s00_h, s01_h, u0, u1, u2, u3, u0, u2, B0h.x, B0h.y);
                mma_m16n8k32_f16_e4m3(s10_h, s11_h, u0, u1, u2, u3, u1, u3, B1h.x, B1h.y);
                uint32_t e00_u = softmax_q7_exp_h2(s00_h);
                uint32_t e01_u = softmax_q7_exp_h2(s10_h);
                uint32_t e10_u = softmax_q7_exp_h2(s01_h);
                uint32_t e11_u = softmax_q7_exp_h2(s11_h);
                __half2 e00h = *reinterpret_cast<__half2*>(&e00_u);
                __half2 e01h = *reinterpret_cast<__half2*>(&e01_u);
                __half2 e10h = *reinterpret_cast<__half2*>(&e10_u);
                __half2 e11h = *reinterpret_cast<__half2*>(&e11_u);
                __half2 sum0p = __hadd2(e00h, e01h);
                __half2 sum1p = __hadd2(e10h, e11h);
                sum0p = __hadd2(sum0p, __shfl_xor_sync(0xFFFFFFFFu, sum0p, 1));
                sum0p = __hadd2(sum0p, __shfl_xor_sync(0xFFFFFFFFu, sum0p, 2));
                sum1p = __hadd2(sum1p, __shfl_xor_sync(0xFFFFFFFFu, sum1p, 1));
                sum1p = __hadd2(sum1p, __shfl_xor_sync(0xFFFFFFFFu, sum1p, 2));
                __half tot0 = __hadd(__low2half(sum0p), __high2half(sum0p));
                __half tot1 = __hadd(__low2half(sum1p), __high2half(sum1p));
                float r0, r1;
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(__half2float(tot0)));
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(__half2float(tot1)));
                __half2 w0 = __float2half2_rn(r0);
                __half2 w1 = __float2half2_rn(r1);
                __half2 a0 = __hmul2(e00h, w0), a2 = __hmul2(e01h, w0);
                __half2 a1 = __hmul2(e10h, w1), a3 = __hmul2(e11h, w1);
                att0 = *reinterpret_cast<uint32_t*>(&a0);
                att1 = *reinterpret_cast<uint32_t*>(&a1);
                att2 = *reinterpret_cast<uint32_t*>(&a2);
                att3 = *reinterpret_cast<uint32_t*>(&a3);
            } else {
                constexpr float TAU = 0.35337f, CAP = 32.369f;
                constexpr float INV_3CAP2 = 1.0f / (3.0f * CAP * CAP);
                const float4* B_hd = p.B + size_t(hd) * 2 * 32;
                float4 B0 = B_hd[lane], B1 = B_hd[32 + lane];
                float s00, s01, s02, s03, s10, s11, s12, s13;
                mma_m16n8k32_f32_e4m3(s00, s01, s02, s03, u0, u1, u2, u3, u0, u2, B0.x, B0.y, B0.z, B0.w);
                mma_m16n8k32_f32_e4m3(s10, s11, s12, s13, u0, u1, u2, u3, u1, u3, B1.x, B1.y, B1.z, B1.w);
                auto cap_tau = [&](float s) -> float { float sc = fminf(fmaxf(s, -CAP), CAP); return TAU * (sc - sc * sc * sc * INV_3CAP2); };
                float z00 = cap_tau(s00), z01 = cap_tau(s01), z10 = cap_tau(s10), z11 = cap_tau(s11);
                float zm0 = subwarp4_max(fmaxf(fmaxf(z00, z01), fmaxf(z10, z11)));
                float e00 = __expf(z00 - zm0), e01 = __expf(z01 - zm0), e10 = __expf(z10 - zm0), e11 = __expf(z11 - zm0);
                float invs0 = __frcp_rn(subwarp4_sum((e00 + e01) + (e10 + e11)));
                att0 = pack_f32x2_to_f16x2(e00 * invs0, e01 * invs0);
                att2 = pack_f32x2_to_f16x2(e10 * invs0, e11 * invs0);
                float z02 = cap_tau(s02), z03 = cap_tau(s03), z12 = cap_tau(s12), z13 = cap_tau(s13);
                float zm1 = subwarp4_max(fmaxf(fmaxf(z02, z03), fmaxf(z12, z13)));
                float e02 = __expf(z02 - zm1), e03 = __expf(z03 - zm1), e12 = __expf(z12 - zm1), e13 = __expf(z13 - zm1);
                float invs1 = __frcp_rn(subwarp4_sum((e02 + e03) + (e12 + e13)));
                att1 = pack_f32x2_to_f16x2(e02 * invs1, e03 * invs1);
                att3 = pack_f32x2_to_f16x2(e12 * invs1, e13 * invs1);
            }
            __syncwarp();
            uint16_t or0[4], or1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][2 * t]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][8 + 2 * t]);
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                or0[n] = cvt_f16x2_to_e4m3x2(h0); or1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
            o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16);
            o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            o2 = uint32_t(or0[2]) | (uint32_t(or0[3]) << 16);
            o3 = uint32_t(or1[2]) | (uint32_t(or1[3]) << 16);
        };

        uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
        attn_from_smem(uA0, uA1, uA2, uA3, oA0, oA1, oA2, oA3);
        __syncwarp();
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            __half2 hh0 = *reinterpret_cast<__half2*>(&vB_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vB_h1[n]);
            smem_V[wid][8 * n + 2 * t + 0][g]  = __low2half(hh0);
            smem_V[wid][8 * n + 2 * t + 1][g]  = __high2half(hh0);
            smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1);
            smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
        }
        attn_from_smem(uB0, uB1, uB2, uB3, oB0, oB1, oB2, oB3);
        __syncwarp();

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = wp_hd[nt * 32 + lane];
            mma_m16n8k32_f16_e4m3(x1A[nt][0], x1A[nt][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[nt][0], x1A[nt][1]);
            mma_m16n8k32_f16_e4m3(x1B[nt][0], x1B[nt][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[nt][0], x1B[nt][1]);
        }
    }

    // Step 8: FP16x2 RMSNorm2 + shared b2_h2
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

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);

        aA[kb][0] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A)));
        aA[kb][1] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A)));
        aA[kb][2] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A)));
        aA[kb][3] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A)));

        smem_aB[wid][kb][0][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B)));
        smem_aB[wid][kb][1][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B)));
        smem_aB[wid][kb][2][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B)));
        smem_aB[wid][kb][3][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B)));

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b2_h = p.b2_h2[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h);
            x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h);
            x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
        }
    }

    // Steps 9 & 10: Streaming MLP (kb-outer, n=0..3 inner -> 8-way independent MMA ILP!)
    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint2* w1_mb = p.W1 + size_t(mb) * 4 * KB * 32;
        const uint2* w2_mb = p.W2 + size_t(mb) * NT * 32;

        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b1h = p.b1_h2[(4 * mb + n) * 4 + t];
            hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h;
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
            uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint2 b = w1_mb[(n * KB + kb) * 32 + lane];
                mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab0, ab1, ab2, ab3, b.x, b.y, hB0[n], hB1[n]);
            }
        }
        uint32_t pA0, pA1, pA2, pA3, pB0, pB1, pB2, pB3;
        if constexpr (kQ7Exact) {
            pA0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[0]), gelu_q7_h2(hA0[1]));
            pA1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[0]), gelu_q7_h2(hA1[1]));
            pA2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA0[2]), gelu_q7_h2(hA0[3]));
            pA3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hA1[2]), gelu_q7_h2(hA1[3]));
            pB0 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[0]), gelu_q7_h2(hB0[1]));
            pB1 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[0]), gelu_q7_h2(hB1[1]));
            pB2 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB0[2]), gelu_q7_h2(hB0[3]));
            pB3 = cvt_f16x4_to_e4m3x4(gelu_q7_h2(hB1[2]), gelu_q7_h2(hB1[3]));
        } else if constexpr (kFastGelu) {
            pA0 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hA0[0]), gelu_poly16_h2(hA0[1]));
            pA1 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hA1[0]), gelu_poly16_h2(hA1[1]));
            pA2 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hA0[2]), gelu_poly16_h2(hA0[3]));
            pA3 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hA1[2]), gelu_poly16_h2(hA1[3]));
            pB0 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hB0[0]), gelu_poly16_h2(hB0[1]));
            pB1 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hB1[0]), gelu_poly16_h2(hB1[1]));
            pB2 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hB0[2]), gelu_poly16_h2(hB0[3]));
            pB3 = cvt_f16x4_to_e4m3x4(gelu_poly16_h2(hB1[2]), gelu_poly16_h2(hB1[3]));
        } else {
            uint16_t a0r[4], a1r[4], b0r[4], b1r[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float d0, d1, d2, d3;
                unpack_f16x2_to_f32x2(hA0[n], d0, d1); unpack_f16x2_to_f32x2(hA1[n], d2, d3);
                a0r[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d0), gelu_exact_f32(d1));
                a1r[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d2), gelu_exact_f32(d3));
                unpack_f16x2_to_f32x2(hB0[n], d0, d1); unpack_f16x2_to_f32x2(hB1[n], d2, d3);
                b0r[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d0), gelu_exact_f32(d1));
                b1r[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d2), gelu_exact_f32(d3));
            }
            pA0 = uint32_t(a0r[0]) | (uint32_t(a0r[1]) << 16); pA1 = uint32_t(a1r[0]) | (uint32_t(a1r[1]) << 16);
            pA2 = uint32_t(a0r[2]) | (uint32_t(a0r[3]) << 16); pA3 = uint32_t(a1r[2]) | (uint32_t(a1r[3]) << 16);
            pB0 = uint32_t(b0r[0]) | (uint32_t(b0r[1]) << 16); pB1 = uint32_t(b1r[0]) | (uint32_t(b1r[1]) << 16);
            pB2 = uint32_t(b0r[2]) | (uint32_t(b0r[3]) << 16); pB3 = uint32_t(b1r[2]) | (uint32_t(b1r[3]) << 16);
        }

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = w2_mb[nt * 32 + lane];
            mma_m16n8k32_f16_e4m3(x1A[nt][0], x1A[nt][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[nt][0], x1A[nt][1]);
            mma_m16n8k32_f16_e4m3(x1B[nt][0], x1B[nt][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[nt][0], x1B[nt][1]);
        }
    }

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[NT][2]) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const int r0 = wy * 4 - oy + (g >> 2),  c0 = wx * 4 - ox + (g & 3);
        const int r1 = wy * 4 - oy + (g8 >> 2), c1 = wx * 4 - ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < H && c0 >= 0 && c0 < W);
        const bool v1 = enabled && (r1 >= 0 && r1 < H && c1 >= 0 && c1 < W);
        const size_t ob0 = (size_t(r0) * W + c0) * C;
        const size_t ob1 = (size_t(r1) * W + c1) * C;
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

template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFastGelu, int MIN_BLOCKS, bool kQ7Exact = true, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, MIN_BLOCKS)
void swin_block_wpw2_kernel(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const __grid_constant__ SwinKernelParams p)
{
    swin_block_wpw2_impl<C, HEADS, MLP, HAS_SKIP, kFastGelu, kQ7Exact, WARPS>(x_in, skip_in, x_out, H, W, ox, oy, nwx, nwy, p);
}

// =============================================================================
// WPW = 2 Patch Merge (2x weight reuse, 2x MMA ILP, Q7 +-6.28125 clamp!)
// =============================================================================
template <int C, int C_OUT, bool kClampMerge = true>
__device__ __forceinline__ void patch_merge_wpw2_impl(
    const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ m_out,
    int H, int W,
    const uint2* __restrict__ Wm,
    const uint32_t* __restrict__ bm_h2)
{
    constexpr int KB = C / 32;
    constexpr int KT_ALL = 4 * KB;
    constexpr int NT = C_OUT / 8;
    constexpr int WARPS = 4;

    const int H2 = H >> 1, W2 = W >> 1;
    const int ntx = (W2 + 3) >> 2, nty = (H2 + 3) >> 2;
    const int total = ntx * nty;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int tidxA = (blockIdx.x * WARPS + wid) * 2;
    if (tidxA >= total) return;
    const bool hasB = (tidxA + 1) < total;
    const int tidxB = hasB ? (tidxA + 1) : tidxA;

    const int tyA = tidxA / ntx, txA = tidxA - tyA * ntx;
    const int tyB = tidxB / ntx, txB = tidxB - tyB * ntx;

    const int y0A = tyA * 4 + (g >> 2),  x0A = txA * 4 + (g & 3);
    const int y1A = tyA * 4 + (g8 >> 2), x1A = txA * 4 + (g8 & 3);
    const int y0B = tyB * 4 + (g >> 2),  x0B = txB * 4 + (g & 3);
    const int y1B = tyB * 4 + (g8 >> 2), x1B = txB * 4 + (g8 & 3);

    const int cy0A = min(y0A, H2 - 1), cx0A = min(x0A, W2 - 1);
    const int cy1A = min(y1A, H2 - 1), cx1A = min(x1A, W2 - 1);
    const int cy0B = min(y0B, H2 - 1), cx0B = min(x0B, W2 - 1);
    const int cy1B = min(y1B, H2 - 1), cx1B = min(x1B, W2 - 1);

    uint32_t accA[NT][2], accB[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        uint32_t bh = bm_h2[nt * 4 + t];
        accA[nt][0] = bh; accA[nt][1] = bh;
        accB[nt][0] = bh; accB[nt][1] = bh;
    }

    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const size_t p0A = (size_t(2 * cy0A + dy) * W + (2 * cx0A + dx)) * C;
        const size_t p1A = (size_t(2 * cy1A + dy) * W + (2 * cx1A + dx)) * C;
        const size_t p0B = (size_t(2 * cy0B + dy) * W + (2 * cx0B + dx)) * C;
        const size_t p1B = (size_t(2 * cy1B + dy) * W + (2 * cx1B + dx)) * C;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint32_t aA0 = *reinterpret_cast<const uint32_t*>(&s_in[p0A + off0]);
            uint32_t aA1 = *reinterpret_cast<const uint32_t*>(&s_in[p1A + off0]);
            uint32_t aA2 = *reinterpret_cast<const uint32_t*>(&s_in[p0A + off1]);
            uint32_t aA3 = *reinterpret_cast<const uint32_t*>(&s_in[p1A + off1]);
            uint32_t aB0 = *reinterpret_cast<const uint32_t*>(&s_in[p0B + off0]);
            uint32_t aB1 = *reinterpret_cast<const uint32_t*>(&s_in[p1B + off0]);
            uint32_t aB2 = *reinterpret_cast<const uint32_t*>(&s_in[p0B + off1]);
            uint32_t aB3 = *reinterpret_cast<const uint32_t*>(&s_in[p1B + off1]);
            const int kt = sp * KB + kb;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint2 b = Wm[(nt * KT_ALL + kt) * 32 + lane];
                mma_m16n8k32_f16_e4m3(accA[nt][0], accA[nt][1], aA0, aA1, aA2, aA3, b.x, b.y, accA[nt][0], accA[nt][1]);
                mma_m16n8k32_f16_e4m3(accB[nt][0], accB[nt][1], aB0, aB1, aB2, aB3, b.x, b.y, accB[nt][0], accB[nt][1]);
            }
        }
    }

    auto clmp_h2 = [](uint32_t u) -> uint32_t {
        if constexpr (kClampMerge) {
            __half2 hh = *reinterpret_cast<__half2*>(&u);
            hh = __hmin2(__hmax2(hh, __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
            return *reinterpret_cast<uint32_t*>(&hh);
        }
        return u;
    };
    auto store_t = [&](int y0, int x0, int y1, int x1, bool en, const uint32_t acc[NT][2]) {
        const bool v0 = en && (y0 < H2 && x0 < W2);
        const bool v1 = en && (y1 < H2 && x1 < W2);
        const size_t ob0 = (size_t(y0) * W2 + x0) * C_OUT;
        const size_t ob1 = (size_t(y1) * W2 + x1) * C_OUT;
        #pragma unroll
        for (int kb = 0; kb < C_OUT / 32; ++kb) {
            const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            if (v0) {
                *reinterpret_cast<uint32_t*>(&m_out[ob0 + off0]) = cvt_f16x4_to_e4m3x4(clmp_h2(acc[4*kb+0][0]), clmp_h2(acc[4*kb+1][0]));
                *reinterpret_cast<uint32_t*>(&m_out[ob0 + off1]) = cvt_f16x4_to_e4m3x4(clmp_h2(acc[4*kb+2][0]), clmp_h2(acc[4*kb+3][0]));
            }
            if (v1) {
                *reinterpret_cast<uint32_t*>(&m_out[ob1 + off0]) = cvt_f16x4_to_e4m3x4(clmp_h2(acc[4*kb+0][1]), clmp_h2(acc[4*kb+1][1]));
                *reinterpret_cast<uint32_t*>(&m_out[ob1 + off1]) = cvt_f16x4_to_e4m3x4(clmp_h2(acc[4*kb+2][1]), clmp_h2(acc[4*kb+3][1]));
            }
        }
    };
    store_t(y0A, x0A, y1A, x1A, true, accA);
    store_t(y0B, x0B, y1B, x1B, hasB, accB);
}

template <int C, int C_OUT, bool kClampMerge = true>
__global__ __launch_bounds__(128, 4)
void patch_merge_wpw2_kernel(
    const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ m_out,
    int H, int W,
    const uint2* __restrict__ Wm,
    const uint32_t* __restrict__ bm_h2)
{
    patch_merge_wpw2_impl<C, C_OUT, kClampMerge>(s_in, m_out, H, W, Wm, bm_h2);
}

// =============================================================================
// WPW = 2 Expand (2x weight reuse, 8-way MMA ILP, 0 register spills!)
// =============================================================================
template <int C_LOW, int C>
__global__ __launch_bounds__(128, 4)
void expand_wpw2_kernel(
    const uint8_t* __restrict__ y_in,
    uint8_t* __restrict__ e_out,
    int Hy, int Wy, int H, int W,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    constexpr int KB_IN = C_LOW / 32;
    constexpr int NT = C / 8;
    constexpr int WARPS = 4;

    const int ntx = (Wy + 3) >> 2, nty = (Hy + 3) >> 2;
    const int total = ntx * nty;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int tidxA = (blockIdx.x * WARPS + wid) * 2;
    if (tidxA >= total) return;
    const bool hasB = (tidxA + 1) < total;
    const int tidxB = hasB ? (tidxA + 1) : tidxA;

    const int tyA = tidxA / ntx, txA = tidxA - tyA * ntx;
    const int tyB = tidxB / ntx, txB = tidxB - tyB * ntx;

    const int y0A = tyA * 4 + (g >> 2),  x0A = txA * 4 + (g & 3);
    const int y1A = tyA * 4 + (g8 >> 2), x1A = txA * 4 + (g8 & 3);
    const int y0B = tyB * 4 + (g >> 2),  x0B = txB * 4 + (g & 3);
    const int y1B = tyB * 4 + (g8 >> 2), x1B = txB * 4 + (g8 & 3);

    const size_t p0A = (size_t(min(y0A, Hy - 1)) * Wy + min(x0A, Wy - 1)) * C_LOW;
    const size_t p1A = (size_t(min(y1A, Hy - 1)) * Wy + min(x1A, Wy - 1)) * C_LOW;
    const size_t p0B = (size_t(min(y0B, Hy - 1)) * Wy + min(x0B, Wy - 1)) * C_LOW;
    const size_t p1B = (size_t(min(y1B, Hy - 1)) * Wy + min(x1B, Wy - 1)) * C_LOW;

    uint32_t aA[KB_IN][4], aB[KB_IN][4];
    #pragma unroll
    for (int kb = 0; kb < KB_IN; ++kb) {
        const int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        aA[kb][0] = *reinterpret_cast<const uint32_t*>(&y_in[p0A + off0]);
        aA[kb][1] = *reinterpret_cast<const uint32_t*>(&y_in[p1A + off0]);
        aA[kb][2] = *reinterpret_cast<const uint32_t*>(&y_in[p0A + off1]);
        aA[kb][3] = *reinterpret_cast<const uint32_t*>(&y_in[p1A + off1]);
        aB[kb][0] = *reinterpret_cast<const uint32_t*>(&y_in[p0B + off0]);
        aB[kb][1] = *reinterpret_cast<const uint32_t*>(&y_in[p1B + off0]);
        aB[kb][2] = *reinterpret_cast<const uint32_t*>(&y_in[p0B + off1]);
        aB[kb][3] = *reinterpret_cast<const uint32_t*>(&y_in[p1B + off1]);
    }

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const int oy0A = 2 * y0A + dy, ox0A = 2 * x0A + dx;
        const int oy1A = 2 * y1A + dy, ox1A = 2 * x1A + dx;
        const int oy0B = 2 * y0B + dy, ox0B = 2 * x0B + dx;
        const int oy1B = 2 * y1B + dy, ox1B = 2 * x1B + dx;
        const bool v0A = (oy0A < H && ox0A < W), v1A = (oy1A < H && ox1A < W);
        const bool v0B = hasB && (oy0B < H && ox0B < W), v1B = hasB && (oy1B < H && ox1B < W);

        const uint2* we_sp = We + size_t(sp) * NT * KB_IN * 32;
        const uint32_t* beh_sp = be_h2 + size_t(sp) * (C / 2);

        #pragma unroll
        for (int kb_o = 0; kb_o < C / 32; ++kb_o) {
            uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t bh = beh_sp[(4 * kb_o + n) * 4 + t];
                hA0[n] = bh; hA1[n] = bh; hB0[n] = bh; hB1[n] = bh;
            }
            #pragma unroll
            for (int kb = 0; kb < KB_IN; ++kb) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int nt = 4 * kb_o + n;
                    uint2 b = we_sp[(nt * KB_IN + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                    mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], aB[kb][0], aB[kb][1], aB[kb][2], aB[kb][3], b.x, b.y, hB0[n], hB1[n]);
                }
            }
            const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
            if (v0A) {
                const size_t ob = (size_t(oy0A) * W + ox0A) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]);
            }
            if (v1A) {
                const size_t ob = (size_t(oy1A) * W + ox1A) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            }
            if (v0B) {
                const size_t ob = (size_t(oy0B) * W + ox0B) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]);
            }
            if (v1B) {
                const size_t ob = (size_t(oy1B) * W + ox1B) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
            }
        }
    }
}

struct SwinU4Params {
    const uint32_t* gamma1_h2;
    const uint32_t* gamma2_h2;
    const uint4* Wqk_u4;
    const uint4* Wv_u4;
    const uint2* B_h2;
    const uint4* Wp_u4;
    const uint32_t* bp_h2;
    const uint4* W1_u4;
    const uint32_t* b1_h2;
    const uint4* W2_u4;
    const uint32_t* b2_h2;
};

inline SwinU4Params make_swin_u4_params(const PackedSwinStageGPU& g) {
    SwinU4Params p{};
    p.gamma1_h2 = g.d_gamma1_h2; p.gamma2_h2 = g.d_gamma2_h2;
    p.Wqk_u4 = g.d_Wqk_u4; p.Wv_u4 = g.d_Wv_u4; p.B_h2 = g.d_B_h2; p.Wp_u4 = g.d_Wp_u4;
    p.bp_h2 = g.d_bp_h2; p.W1_u4 = g.d_W1_u4; p.b1_h2 = g.d_b1_h2; p.W2_u4 = g.d_W2_u4; p.b2_h2 = g.d_b2_h2;
    return p;
}

template <typename T>
__device__ __forceinline__ const T* u4_ptr(const T* p) { return p; }
template <typename T>
__device__ __forceinline__ const T* u4_ptr(uint64_t p) { return reinterpret_cast<const T*>(p); }

// =============================================================================
// C=128 Bottleneck WPW=2 with uint4 (LDG.128) contiguous weights + uint4 smem_aB
// =============================================================================

// =============================================================================
// SM 12.0 Hardware movmatrix.sync.aligned.m8n8.trans.b16 + Softmax-Before-Wv
// Eliminates smem_V[32][18] (1,152 B), all STS.16/LDS.32, and all __syncwarp()!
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

    // Softmax BEFORE Wv: uA/uB die immediately, interleaved A & B for 2x ILP!
    uint2 B0h = __ldg(&Bh_hd[lane]), B1h = __ldg(&Bh_hd[32 + lane]);
    auto compute_att = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                           uint32_t& att0, uint32_t& att1, uint32_t& att2, uint32_t& att3) {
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
        att0 = *reinterpret_cast<uint32_t*>(&a0h); att1 = *reinterpret_cast<uint32_t*>(&a1h);
        att2 = *reinterpret_cast<uint32_t*>(&a2h); att3 = *reinterpret_cast<uint32_t*>(&a3h);
    };
    uint32_t attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3;
    compute_att(uA0, uA1, uA2, uA3, attA0, attA1, attA2, attA3);
    compute_att(uB0, uB1, uB2, uB3, attB0, attB1, attB2, attB3);

    // Stream Wv in 2 n-pairs + hardware movmatrix transpose -> zero smem_V, -8 peak regs!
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
        uint16_t or0A[2], or1A[2], or0B[2], or1B[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t vb0A = movmatrix_m8n8_trans_b16(vA0[j]);
            uint32_t vb1A = movmatrix_m8n8_trans_b16(vA1[j]);
            uint32_t hA0 = 0, hA1 = 0;
            mma_m16n8k16_f16_f16(hA0, hA1, attA0, attA1, attA2, attA3, vb0A, vb1A, 0u, 0u);
            uint32_t vb0B = movmatrix_m8n8_trans_b16(vB0[j]);
            uint32_t vb1B = movmatrix_m8n8_trans_b16(vB1[j]);
            uint32_t hB0 = 0, hB1 = 0;
            mma_m16n8k16_f16_f16(hB0, hB1, attB0, attB1, attB2, attB3, vb0B, vb1B, 0u, 0u);
            or0A[j] = cvt_f16x2_to_e4m3x2(hA0); or1A[j] = cvt_f16x2_to_e4m3x2(hA1);
            or0B[j] = cvt_f16x2_to_e4m3x2(hB0); or1B[j] = cvt_f16x2_to_e4m3x2(hB1);
        }
        if (np == 0) {
            oA0 = uint32_t(or0A[0]) | (uint32_t(or0A[1]) << 16);
            oA1 = uint32_t(or1A[0]) | (uint32_t(or1A[1]) << 16);
            oB0 = uint32_t(or0B[0]) | (uint32_t(or0B[1]) << 16);
            oB1 = uint32_t(or1B[0]) | (uint32_t(or1B[1]) << 16);
        } else {
            oA2 = uint32_t(or0A[0]) | (uint32_t(or0A[1]) << 16);
            oA3 = uint32_t(or1A[0]) | (uint32_t(or1A[1]) << 16);
            oB2 = uint32_t(or0B[0]) | (uint32_t(or0B[1]) << 16);
            oB3 = uint32_t(or1B[0]) | (uint32_t(or1B[1]) << 16);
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

// =============================================================================
// Multi-Warp Cooperative SMEM-Weight-Shared Swin Attention + MLP (8x-10x weight reuse!)
// =============================================================================
template <int WARPS, int KB, int HEADS, int NT>
__device__ __forceinline__ void swin_attn_all_heads_smem(
    const uint4* __restrict__ Wqk_u4, const uint4* __restrict__ Wv_u4,
    const uint2* __restrict__ B_h2,   const uint4* __restrict__ Wp_u4,
    const uint4 aA[KB], const uint4 smem_aB[KB][32],
    uint4 smem_w[2][4 * KB][32],
    uint32_t x1A[NT][2], uint32_t x1B[NT][2],
    int wid, int lane)
{
    constexpr int S_Q = 2 * KB;
    constexpr int S_P = NT / 2; // == 2 * KB

    auto load_qkv_hd = [&](int hd) {
        const uint4* wq = Wqk_u4 + size_t(hd) * S_Q * 32;
        const uint4* wv = Wv_u4  + size_t(hd) * S_Q * 32;
        #pragma unroll
        for (int s = wid; s < 2 * S_Q; s += WARPS) {
            if (s < S_Q) smem_w[0][s][lane] = __ldg(&wq[s * 32 + lane]);
            else         smem_w[0][s][lane] = __ldg(&wv[(s - S_Q) * 32 + lane]);
        }
    };
    auto load_wp_hd = [&](int hd) {
        const uint4* wp = Wp_u4 + size_t(hd) * S_P * 32;
        #pragma unroll
        for (int s = wid; s < S_P; s += WARPS) {
            smem_w[1][s][lane] = __ldg(&wp[s * 32 + lane]);
        }
    };

    load_qkv_hd(0);
    __syncthreads();

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        load_wp_hd(hd);

        uint32_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
        {
            uint32_t hA0[4] = {}, hA1[4] = {}, hB0[4] = {}, hB1[4] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 ab = smem_aB[kb][lane], aa = aA[kb];
                uint4 b01 = smem_w[0][kb * 2 + 0][lane];
                mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
                mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
                mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
                mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
                uint4 b23 = smem_w[0][kb * 2 + 1][lane];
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

        const uint2* Bh_hd = B_h2 + size_t(hd) * 2 * 32;
        uint2 B0h = __ldg(&Bh_hd[lane]), B1h = __ldg(&Bh_hd[32 + lane]);
        auto compute_att = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
                               uint32_t& att0, uint32_t& att1, uint32_t& att2, uint32_t& att3) {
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
            att0 = *reinterpret_cast<uint32_t*>(&a0h); att1 = *reinterpret_cast<uint32_t*>(&a1h);
            att2 = *reinterpret_cast<uint32_t*>(&a2h); att3 = *reinterpret_cast<uint32_t*>(&a3h);
        };
        uint32_t attA0, attA1, attA2, attA3, attB0, attB1, attB2, attB3;
        compute_att(uA0, uA1, uA2, uA3, attA0, attA1, attA2, attA3);
        compute_att(uB0, uB1, uB2, uB3, attB0, attB1, attB2, attB3);

        uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t vA0[2] = {}, vA1[2] = {}, vB0[2] = {}, vB1[2] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 ab = smem_aB[kb][lane], aa = aA[kb];
                uint4 bv = smem_w[0][S_Q + kb * 2 + np][lane];
                mma_m16n8k32_f16_e4m3(vA0[0], vA1[0], aa.x, aa.y, aa.z, aa.w, bv.x, bv.y, vA0[0], vA1[0]);
                mma_m16n8k32_f16_e4m3(vB0[0], vB1[0], ab.x, ab.y, ab.z, ab.w, bv.x, bv.y, vB0[0], vB1[0]);
                mma_m16n8k32_f16_e4m3(vA0[1], vA1[1], aa.x, aa.y, aa.z, aa.w, bv.z, bv.w, vA0[1], vA1[1]);
                mma_m16n8k32_f16_e4m3(vB0[1], vB1[1], ab.x, ab.y, ab.z, ab.w, bv.z, bv.w, vB0[1], vB1[1]);
            }
            uint16_t or0A[2], or1A[2], or0B[2], or1B[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t vb0A = movmatrix_m8n8_trans_b16(vA0[j]);
                uint32_t vb1A = movmatrix_m8n8_trans_b16(vA1[j]);
                uint32_t hA0 = 0, hA1 = 0;
                mma_m16n8k16_f16_f16(hA0, hA1, attA0, attA1, attA2, attA3, vb0A, vb1A, 0u, 0u);
                uint32_t vb0B = movmatrix_m8n8_trans_b16(vB0[j]);
                uint32_t vb1B = movmatrix_m8n8_trans_b16(vB1[j]);
                uint32_t hB0 = 0, hB1 = 0;
                mma_m16n8k16_f16_f16(hB0, hB1, attB0, attB1, attB2, attB3, vb0B, vb1B, 0u, 0u);
                or0A[j] = cvt_f16x2_to_e4m3x2(hA0); or1A[j] = cvt_f16x2_to_e4m3x2(hA1);
                or0B[j] = cvt_f16x2_to_e4m3x2(hB0); or1B[j] = cvt_f16x2_to_e4m3x2(hB1);
            }
            if (np == 0) {
                oA0 = uint32_t(or0A[0]) | (uint32_t(or0A[1]) << 16);
                oA1 = uint32_t(or1A[0]) | (uint32_t(or1A[1]) << 16);
                oB0 = uint32_t(or0B[0]) | (uint32_t(or0B[1]) << 16);
                oB1 = uint32_t(or1B[0]) | (uint32_t(or1B[1]) << 16);
            } else {
                oA2 = uint32_t(or0A[0]) | (uint32_t(or0A[1]) << 16);
                oA3 = uint32_t(or1A[0]) | (uint32_t(or1A[1]) << 16);
                oB2 = uint32_t(or0B[0]) | (uint32_t(or0B[1]) << 16);
                oB3 = uint32_t(or1B[0]) | (uint32_t(or1B[1]) << 16);
            }
        }

        __syncthreads();
        if (hd + 1 < HEADS) load_qkv_hd(hd + 1);

        #pragma unroll
        for (int np = 0; np < S_P; ++np) {
            uint4 b = smem_w[1][np][lane];
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], oA0, oA1, oA2, oA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], oB0, oB1, oB2, oB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }

        if (hd + 1 < HEADS) __syncthreads();
    }
}

template <int WARPS, int KB, int MLP, int NT>
__device__ __forceinline__ void swin_mlp_smem(
    const uint4* __restrict__ W1_u4, const uint32_t* __restrict__ b1_h2,
    const uint4* __restrict__ W2_u4,
    const uint4 aA[KB], const uint4 smem_aB[KB][32],
    uint4 smem_w[2][4 * KB][32],
    uint32_t x1A[NT][2], uint32_t x1B[NT][2],
    int wid, int lane)
{
    constexpr int S1 = 2 * KB;
    constexpr int S2 = NT / 2; // == 2 * KB
    constexpr int N_MB = MLP / 32;
    const int t = lane & 3;

    auto load_mb = [&](int mb, int buf) {
        const uint4* w1 = W1_u4 + size_t(mb) * S1 * 32;
        const uint4* w2 = W2_u4 + size_t(mb) * S2 * 32;
        #pragma unroll
        for (int s = wid; s < S1 + S2; s += WARPS) {
            if (s < S1) smem_w[buf][s][lane] = __ldg(&w1[s * 32 + lane]);
            else        smem_w[buf][s][lane] = __ldg(&w2[(s - S1) * 32 + lane]);
        }
    };

    // smem_w[0] was already synced before the last head's Wp phase -> safe to write now!
    load_mb(0, 0);
    __syncthreads();

    #pragma unroll 1
    for (int mb = 0; mb < N_MB; ++mb) {
        const int cur = mb & 1;
        const int nxt = cur ^ 1;
        if (mb + 1 < N_MB) load_mb(mb + 1, nxt);

        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b1h = __ldg(&b1_h2[(4 * mb + n) * 4 + t]);
            hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h;
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[kb][lane], aa = aA[kb];
            uint4 b01 = smem_w[cur][kb * 2 + 0][lane];
            mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
            mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
            mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
            mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
            uint4 b23 = smem_w[cur][kb * 2 + 1][lane];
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
        for (int np = 0; np < S2; ++np) {
            uint4 b = smem_w[cur][S1 + np][lane];
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], pA0, pA1, pA2, pA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], pB0, pB1, pB2, pB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
        if (mb + 1 < N_MB) __syncthreads();
    }
}

template <typename U4ParamsT, bool kF16Sq = false, bool kVecU4 = false>
__device__ __forceinline__ void swin_block_wpw2_u4_c128_impl(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const U4ParamsT& p)
{
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4  smem_aB[1][KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
        __half2 ga, gb, gc, gd;
        if constexpr (kVecU4) {
            uint4 g4 = __ldg(&u4_ptr<uint4>(p.gamma1_h2)[kb * 4 + t]);
            ga = *reinterpret_cast<__half2*>(&g4.x); gb = *reinterpret_cast<__half2*>(&g4.y);
            gc = *reinterpret_cast<__half2*>(&g4.z); gd = *reinterpret_cast<__half2*>(&g4.w);
        } else {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off0 >> 1]);
            uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off1 >> 1]);
            ga = *reinterpret_cast<__half2*>(&g0.x); gb = *reinterpret_cast<__half2*>(&g0.y);
            gc = *reinterpret_cast<__half2*>(&g1.x); gd = *reinterpret_cast<__half2*>(&g1.y);
        }
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[0][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        if constexpr (kVecU4) {
            uint4 bp4 = __ldg(&u4_ptr<uint4>(p.bp_h2)[kb * 4 + t]);
            uint32_t bp_a[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_a[n]);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t bp_h = u4_ptr<uint32_t>(p.bp_h2)[(4 * kb + n) * 4 + t];
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
            }
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, u4_ptr<uint4>(p.Wqk_u4), u4_ptr<uint4>(p.Wv_u4), u4_ptr<uint2>(p.B_h2), u4_ptr<uint4>(p.Wp_u4), aA, smem_aB[0], x1A, x1B, lane);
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
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
    if constexpr (kVecU4) {
        uint4 aA_fp4[2];
        rmsnorm2_to_nvfp4_static_2win<128, 16>(x1A, x1B, u4_ptr<uint4>(p.gamma2_fp4_h2), u4_ptr<uint4>(p.b2_h2), inv0A, inv1A, inv0B, inv1B, aA_fp4, smem_aB[0], lane, t);
        swin_mlp_nvfp4_static_2win<128, 512, 16>(
            u4_ptr<uint4>(p.W1_fp4), u4_ptr<uint2>(p.SF1_fp4), u4_ptr<uint4>(p.b1_h2),
            u4_ptr<float>(p.inv_s2_fp4),
            u4_ptr<uint4>(p.W2_fp4), u4_ptr<uint32_t>(p.SF2_fp4),
            aA_fp4, smem_aB[0], x1A, x1B, lane, t);
    } else
#endif
    {
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        __half2 ga, gb, gc, gd;
        if constexpr (kVecU4) {
            uint4 g4 = __ldg(&u4_ptr<uint4>(p.gamma2_h2)[kb * 4 + t]);
            ga = *reinterpret_cast<__half2*>(&g4.x); gb = *reinterpret_cast<__half2*>(&g4.y);
            gc = *reinterpret_cast<__half2*>(&g4.z); gd = *reinterpret_cast<__half2*>(&g4.w);
        } else {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off0 >> 1]);
            uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off1 >> 1]);
            ga = *reinterpret_cast<__half2*>(&g0.x); gb = *reinterpret_cast<__half2*>(&g0.y);
            gc = *reinterpret_cast<__half2*>(&g1.x); gd = *reinterpret_cast<__half2*>(&g1.y);
        }
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[0][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        if constexpr (kVecU4) {
            uint4 b24 = __ldg(&u4_ptr<uint4>(p.b2_h2)[kb * 4 + t]);
            uint32_t b2_a[4] = { b24.x, b24.y, b24.z, b24.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_a[n]);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b2_h = u4_ptr<uint32_t>(p.b2_h2)[(4 * kb + n) * 4 + t];
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
            }
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = u4_ptr<uint4>(p.W1_u4) + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = u4_ptr<uint4>(p.W2_u4) + size_t(mb) * (NT / 2) * 32;
        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        if constexpr (kVecU4) {
            uint4 b14 = __ldg(&u4_ptr<uint4>(p.b1_h2)[mb * 4 + t]);
            hA0[0] = hA1[0] = hB0[0] = hB1[0] = b14.x;
            hA0[1] = hA1[1] = hB0[1] = hB1[1] = b14.y;
            hA0[2] = hA1[2] = hB0[2] = hB1[2] = b14.z;
            hA0[3] = hA1[3] = hB0[3] = hB1[3] = b14.w;
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) { uint32_t b1h = u4_ptr<uint32_t>(p.b1_h2)[(4 * mb + n) * 4 + t]; hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h; }
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[0][kb][lane], aa = aA[kb];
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
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const int r0 = wy * 4 - oy + (g >> 2),  c0 = wx * 4 - ox + (g & 3);
        const int r1 = wy * 4 - oy + (g8 >> 2), c1 = wx * 4 - ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < H && c0 >= 0 && c0 < W);
        const bool v1 = enabled && (r1 >= 0 && r1 < H && c1 >= 0 && c1 < W);
        const size_t ob0 = (size_t(r0) * W + c0) * C, ob1 = (size_t(r1) * W + c1) * C;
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

__global__ __launch_bounds__(32, 12)
void swin_block_wpw2_u4_c128_kernel(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const __grid_constant__ SwinU4Params p)
{
    swin_block_wpw2_u4_c128_impl(x_in, x_out, H, W, ox, oy, nwx, nwy, p);
}

// Generalized 1-warp WPW=2 uint4 Swin block (used for C=64 @ 20 warps/SM)
template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kF16Sq, typename U4ArgsT>
__device__ __forceinline__ void swin_block_wpw2_u4_impl(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const U4ArgsT& p)
{
    constexpr int KB = C / 32, NT = C / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ __half smem_V[32][18];
    __shared__ uint4  smem_aB[KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
                h0[0] = add_f16x2(h0[0], cvt_e4m3x2_to_f16x2(s0a & 0xFFFFu)); h0[1] = add_f16x2(h0[1], cvt_e4m3x2_to_f16x2(s0a >> 16));
                h0[2] = add_f16x2(h0[2], cvt_e4m3x2_to_f16x2(s0b & 0xFFFFu)); h0[3] = add_f16x2(h0[3], cvt_e4m3x2_to_f16x2(s0b >> 16));
                h1[0] = add_f16x2(h1[0], cvt_e4m3x2_to_f16x2(s1a & 0xFFFFu)); h1[1] = add_f16x2(h1[1], cvt_e4m3x2_to_f16x2(s1a >> 16));
                h1[2] = add_f16x2(h1[2], cvt_e4m3x2_to_f16x2(s1b & 0xFFFFu)); h1[3] = add_f16x2(h1[3], cvt_e4m3x2_to_f16x2(s1b >> 16));
            }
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
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t bp_h = u4_ptr<uint32_t>(p.bp_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint4* wq_hd = u4_ptr<uint4>(p.Wqk_u4) + size_t(hd) * KB * 2 * 32;
        const uint4* wv_hd = u4_ptr<uint4>(p.Wv_u4)  + size_t(hd) * KB * 2 * 32;
        const uint2* Bh_hd = u4_ptr<uint2>(p.B_h2)   + size_t(hd) * 2 * 32;
        const uint4* wp_hd = u4_ptr<uint4>(p.Wp_u4)  + size_t(hd) * (NT / 2) * 32;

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
        uint32_t vB_h0[4] = {}, vB_h1[4] = {};
        {
            uint32_t vA_h0[4] = {}, vA_h1[4] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 ab = smem_aB[kb][lane], aa = aA[kb];
                uint4 b01 = __ldg(&wv_hd[(kb * 2 + 0) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(vA_h0[0], vA_h1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, vA_h0[0], vA_h1[0]);
                mma_m16n8k32_f16_e4m3(vB_h0[0], vB_h1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, vB_h0[0], vB_h1[0]);
                mma_m16n8k32_f16_e4m3(vA_h0[1], vA_h1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, vA_h0[1], vA_h1[1]);
                mma_m16n8k32_f16_e4m3(vB_h0[1], vB_h1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, vB_h0[1], vB_h1[1]);
                uint4 b23 = __ldg(&wv_hd[(kb * 2 + 1) * 32 + lane]);
                mma_m16n8k32_f16_e4m3(vA_h0[2], vA_h1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, vA_h0[2], vA_h1[2]);
                mma_m16n8k32_f16_e4m3(vB_h0[2], vB_h1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, vB_h0[2], vB_h1[2]);
                mma_m16n8k32_f16_e4m3(vA_h0[3], vA_h1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, vA_h0[3], vA_h1[3]);
                mma_m16n8k32_f16_e4m3(vB_h0[3], vB_h1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, vB_h0[3], vB_h1[3]);
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                __half2 hh0 = *reinterpret_cast<__half2*>(&vA_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vA_h1[n]);
                smem_V[8 * n + 2 * t + 0][g]  = __low2half(hh0); smem_V[8 * n + 2 * t + 1][g]  = __high2half(hh0);
                smem_V[8 * n + 2 * t + 0][g8] = __low2half(hh1); smem_V[8 * n + 2 * t + 1][g8] = __high2half(hh1);
            }
        }
        uint2 B0h = Bh_hd[lane], B1h = Bh_hd[32 + lane];
        auto attn = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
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
            __syncwarp();
            uint16_t or0[4], or1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smem_V[8 * n + g][2 * t]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smem_V[8 * n + g][8 + 2 * t]);
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                or0[n] = cvt_f16x2_to_e4m3x2(h0); or1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
            o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16); o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            o2 = uint32_t(or0[2]) | (uint32_t(or0[3]) << 16); o3 = uint32_t(or1[2]) | (uint32_t(or1[3]) << 16);
        };
        uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
        attn(uA0, uA1, uA2, uA3, oA0, oA1, oA2, oA3);
        __syncwarp();
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            __half2 hh0 = *reinterpret_cast<__half2*>(&vB_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vB_h1[n]);
            smem_V[8 * n + 2 * t + 0][g]  = __low2half(hh0); smem_V[8 * n + 2 * t + 1][g]  = __high2half(hh0);
            smem_V[8 * n + 2 * t + 0][g8] = __low2half(hh1); smem_V[8 * n + 2 * t + 1][g8] = __high2half(hh1);
        }
        attn(uB0, uB1, uB2, uB3, oB0, oB1, oB2, oB3);
        __syncwarp();
        #pragma unroll
        for (int np = 0; np < NT / 2; ++np) {
            uint4 b = __ldg(&wp_hd[np * 32 + lane]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+0][0], x1A[2*np+0][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[2*np+0][0], x1A[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+0][0], x1B[2*np+0][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[2*np+0][0], x1B[2*np+0][1]);
            mma_m16n8k32_f16_e4m3(x1A[2*np+1][0], x1A[2*np+1][1], oA0, oA1, oA2, oA3, b.z, b.w, x1A[2*np+1][0], x1A[2*np+1][1]);
            mma_m16n8k32_f16_e4m3(x1B[2*np+1][0], x1B[2*np+1][1], oB0, oB1, oB2, oB3, b.z, b.w, x1B[2*np+1][0], x1B[2*np+1][1]);
        }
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
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b2_h = u4_ptr<uint32_t>(p.b2_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = u4_ptr<uint4>(p.W1_u4) + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = u4_ptr<uint4>(p.W2_u4) + size_t(mb) * (NT / 2) * 32;
        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) { uint32_t b1h = u4_ptr<uint32_t>(p.b1_h2)[(4 * mb + n) * 4 + t]; hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h; }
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

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[NT][2]) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const int r0 = wy * 4 - oy + (g >> 2),  c0 = wx * 4 - ox + (g & 3);
        const int r1 = wy * 4 - oy + (g8 >> 2), c1 = wx * 4 - ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < H && c0 >= 0 && c0 < W);
        const bool v1 = enabled && (r1 >= 0 && r1 < H && c1 >= 0 && c1 < W);
        const size_t ob0 = (size_t(r0) * W + c0) * C, ob1 = (size_t(r1) * W + c1) * C;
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

template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFp16Acc, bool kFastGelu, bool kQ7Exact = true>
inline void launch_swin_block_wpw2(
    const uint8_t* x_in, const uint8_t* skip_in, uint8_t* x_out,
    int H, int W, int ox, int oy, const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    if constexpr (!kFp16Acc) {
        launch_swin_block<C, HEADS, MLP, HAS_SKIP, false, kFastGelu, kQ7Exact>(x_in, skip_in, x_out, H, W, ox, oy, g, stream);
    } else if constexpr (C == 128 && !HAS_SKIP && kQ7Exact) {
        const int nwx = (W + ox + 3) / 4;
        const int nwy = (H + oy + 3) / 4;
        const int blocks = (nwx * nwy + 1) / 2;
        if (g.d_W1_u4) {
            swin_block_wpw2_u4_c128_kernel<<<blocks, 32, 0, stream>>>(
                x_in, x_out, H, W, ox, oy, nwx, nwy, make_swin_u4_params(g));
        } else {
            swin_block_wpw2_kernel<C, HEADS, MLP, HAS_SKIP, kFastGelu, 12, kQ7Exact, 1><<<blocks, 32, 0, stream>>>(
                x_in, skip_in, x_out, H, W, ox, oy, nwx, nwy, make_swin_params(g));
        }
    } else {
        const int nwx = (W + ox + 3) / 4;
        const int nwy = (H + oy + 3) / 4;
        constexpr int WARPS = (C >= 96) ? 1 : 4;
        constexpr int MIN_B = (C == 64) ? 4 : ((C == 96) ? 16 : 12);
        const int blocks = (nwx * nwy + (WARPS * 2 - 1)) / (WARPS * 2);
        swin_block_wpw2_kernel<C, HEADS, MLP, HAS_SKIP, kFastGelu, MIN_B, kQ7Exact, WARPS><<<blocks, WARPS * 32, 0, stream>>>(
            x_in, skip_in, x_out, H, W, ox, oy, nwx, nwy, make_swin_params(g));
    }
}

// =============================================================================
// FUSED Swin + Expand (b5+expand2: C=128->96, dec2+expand1: C=96->64)
//   - 100% full M=16 Tensor Core utilization (WPW=2 = 2x full 16-token tiles!)
//   - Zero intermediate DRAM write/read (eliminates d_b1/d_d2 round-trip + launch!)
//   - Bit-exact on BOTH even and odd parities!
// =============================================================================
template <int C, int HEADS, int MLP, bool HAS_SKIP, int C_OUT, int WARPS, bool kF16Sq = false>
__device__ __forceinline__ void swin_expand_fused_impl(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ e_out,
    int H, int W, int H_out, int W_out, int ox, int oy, int nwx, int nwy,
    SwinKernelParams p,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    constexpr int KB = C / 32, NT = C / 8, NT_OUT = C_OUT / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ __half smem_V[WARPS][32][18];
    __shared__ uint32_t smem_aB[WARPS][KB][4][32];

    const int wid = (WARPS == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int winA = (blockIdx.x * WARPS + wid) * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2], aA[KB][4];
    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
                h0[0] = add_f16x2(h0[0], cvt_e4m3x2_to_f16x2(s0a & 0xFFFFu)); h0[1] = add_f16x2(h0[1], cvt_e4m3x2_to_f16x2(s0a >> 16));
                h0[2] = add_f16x2(h0[2], cvt_e4m3x2_to_f16x2(s0b & 0xFFFFu)); h0[3] = add_f16x2(h0[3], cvt_e4m3x2_to_f16x2(s0b >> 16));
                h1[0] = add_f16x2(h1[0], cvt_e4m3x2_to_f16x2(s1a & 0xFFFFu)); h1[1] = add_f16x2(h1[1], cvt_e4m3x2_to_f16x2(s1a >> 16));
                h1[2] = add_f16x2(h1[2], cvt_e4m3x2_to_f16x2(s1b & 0xFFFFu)); h1[3] = add_f16x2(h1[3], cvt_e4m3x2_to_f16x2(s1b >> 16));
            }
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
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&p.gamma1_h2[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
        aA[kb][0] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A)));
        aA[kb][1] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A)));
        aA[kb][2] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A)));
        aA[kb][3] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A)));
        smem_aB[wid][kb][0][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B)));
        smem_aB[wid][kb][1][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B)));
        smem_aB[wid][kb][2][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B)));
        smem_aB[wid][kb][3][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B)));
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t bp_h = p.bp_h2[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint2* wq_hd = p.Wqk + size_t(hd) * 4 * KB * 32;
        const uint2* wv_hd = p.Wv  + size_t(hd) * 4 * KB * 32;
        const uint2* Bh_hd = p.B_h2 + size_t(hd) * 2 * 32;
        const uint2* wp_hd = p.Wp  + size_t(hd) * NT * 32;
        uint32_t uA0, uA1, uA2, uA3, uB0, uB1, uB2, uB3;
        {
            uint32_t hA0[4] = {}, hA1[4] = {}, hB0[4] = {}, hB1[4] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
                uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint2 b = wq_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                    mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab0, ab1, ab2, ab3, b.x, b.y, hB0[n], hB1[n]);
                }
            }
            uA0 = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]); uA1 = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
            uA2 = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]); uA3 = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            uB0 = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]); uB1 = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
            uB2 = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]); uB3 = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
        }
        uint32_t vB_h0[4] = {}, vB_h1[4] = {};
        {
            uint32_t vA_h0[4] = {}, vA_h1[4] = {};
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
                uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(vA_h0[n], vA_h1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, vA_h0[n], vA_h1[n]);
                    mma_m16n8k32_f16_e4m3(vB_h0[n], vB_h1[n], ab0, ab1, ab2, ab3, b.x, b.y, vB_h0[n], vB_h1[n]);
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                __half2 hh0 = *reinterpret_cast<__half2*>(&vA_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vA_h1[n]);
                smem_V[wid][8 * n + 2 * t + 0][g] = __low2half(hh0); smem_V[wid][8 * n + 2 * t + 1][g] = __high2half(hh0);
                smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1); smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
            }
        }
        uint2 B0h = Bh_hd[lane], B1h = Bh_hd[32 + lane];
        auto attn = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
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
            __syncwarp();
            uint16_t or0[4], or1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][2 * t]);
                uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][8 + 2 * t]);
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                or0[n] = cvt_f16x2_to_e4m3x2(h0); or1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
            o0 = uint32_t(or0[0]) | (uint32_t(or0[1]) << 16); o1 = uint32_t(or1[0]) | (uint32_t(or1[1]) << 16);
            o2 = uint32_t(or0[2]) | (uint32_t(or0[3]) << 16); o3 = uint32_t(or1[2]) | (uint32_t(or1[3]) << 16);
        };
        uint32_t oA0, oA1, oA2, oA3, oB0, oB1, oB2, oB3;
        attn(uA0, uA1, uA2, uA3, oA0, oA1, oA2, oA3);
        __syncwarp();
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            __half2 hh0 = *reinterpret_cast<__half2*>(&vB_h0[n]), hh1 = *reinterpret_cast<__half2*>(&vB_h1[n]);
            smem_V[wid][8 * n + 2 * t + 0][g] = __low2half(hh0); smem_V[wid][8 * n + 2 * t + 1][g] = __high2half(hh0);
            smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1); smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
        }
        attn(uB0, uB1, uB2, uB3, oB0, oB1, oB2, oB3);
        __syncwarp();
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = wp_hd[nt * 32 + lane];
            mma_m16n8k32_f16_e4m3(x1A[nt][0], x1A[nt][1], oA0, oA1, oA2, oA3, b.x, b.y, x1A[nt][0], x1A[nt][1]);
            mma_m16n8k32_f16_e4m3(x1B[nt][0], x1B[nt][1], oB0, oB1, oB2, oB3, b.x, b.y, x1B[nt][0], x1B[nt][1]);
        }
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
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&p.gamma2_h2[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
        aA[kb][0] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A)));
        aA[kb][1] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A)));
        aA[kb][2] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A)));
        aA[kb][3] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A)));
        smem_aB[wid][kb][0][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B)));
        smem_aB[wid][kb][1][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B)));
        smem_aB[wid][kb][2][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B)));
        smem_aB[wid][kb][3][lane] = cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B)));
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b2_h = p.b2_h2[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint2* w1_mb = p.W1 + size_t(mb) * 4 * KB * 32;
        const uint2* w2_mb = p.W2 + size_t(mb) * NT * 32;
        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) { uint32_t b1h = p.b1_h2[(4 * mb + n) * 4 + t]; hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h; }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
            uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint2 b = w1_mb[(n * KB + kb) * 32 + lane];
                mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab0, ab1, ab2, ab3, b.x, b.y, hB0[n], hB1[n]);
            }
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
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = w2_mb[nt * 32 + lane];
            mma_m16n8k32_f16_e4m3(x1A[nt][0], x1A[nt][1], pA0, pA1, pA2, pA3, b.x, b.y, x1A[nt][0], x1A[nt][1]);
            mma_m16n8k32_f16_e4m3(x1B[nt][0], x1B[nt][1], pB0, pB1, pB2, pB3, b.x, b.y, x1B[nt][0], x1B[nt][1]);
        }
    }

    // ---- FUSED EXPAND EPILOGUE (zero DRAM round-trip!) ----
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        aA[kb][0] = cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]);
        aA[kb][1] = cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]);
        aA[kb][2] = cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]);
        aA[kb][3] = cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]);
        smem_aB[wid][kb][0][lane] = cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]);
        smem_aB[wid][kb][1][lane] = cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]);
        smem_aB[wid][kb][2][lane] = cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]);
        smem_aB[wid][kb][3][lane] = cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]);
    }
    const int wyA = winA / nwx, wxA = winA - wyA * nwx;
    const int wyB = winB / nwx, wxB = winB - wyB * nwx;
    const int r0A = wyA * 4 - oy + (g >> 2),  c0A = wxA * 4 - ox + (g & 3);
    const int r1A = wyA * 4 - oy + (g8 >> 2), c1A = wxA * 4 - ox + (g8 & 3);
    const int r0B = wyB * 4 - oy + (g >> 2),  c0B = wxB * 4 - ox + (g & 3);
    const int r1B = wyB * 4 - oy + (g8 >> 2), c1B = wxB * 4 - ox + (g8 & 3);
    const bool v0A = (r0A >= 0 && r0A < H && c0A >= 0 && c0A < W);
    const bool v1A = (r1A >= 0 && r1A < H && c1A >= 0 && c1A < W);
    const bool v0B = hasB && (r0B >= 0 && r0B < H && c0B >= 0 && c0B < W);
    const bool v1B = hasB && (r1B >= 0 && r1B < H && c1B >= 0 && c1B < W);

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const uint2* we_sp = We + size_t(sp) * NT_OUT * KB * 32;
        const uint32_t* beh_sp = be_h2 + size_t(sp) * (C_OUT / 2);

        #pragma unroll
        for (int kb_o = 0; kb_o < C_OUT / 32; ++kb_o) {
            uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t bh = beh_sp[(4 * kb_o + n) * 4 + t];
                hA0[n] = bh; hA1[n] = bh; hB0[n] = bh; hB1[n] = bh;
            }
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t ab0 = smem_aB[wid][kb][0][lane], ab1 = smem_aB[wid][kb][1][lane];
                uint32_t ab2 = smem_aB[wid][kb][2][lane], ab3 = smem_aB[wid][kb][3][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int nt = 4 * kb_o + n;
                    uint2 b = we_sp[(nt * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aA[kb][0], aA[kb][1], aA[kb][2], aA[kb][3], b.x, b.y, hA0[n], hA1[n]);
                    mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab0, ab1, ab2, ab3, b.x, b.y, hB0[n], hB1[n]);
                }
            }
            const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
            if (v0A) {
                const size_t ob = (size_t(2 * r0A + dy) * W_out + (2 * c0A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]);
            }
            if (v1A) {
                const size_t ob = (size_t(2 * r1A + dy) * W_out + (2 * c1A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            }
            if (v0B) {
                const size_t ob = (size_t(2 * r0B + dy) * W_out + (2 * c0B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]);
            }
            if (v1B) {
                const size_t ob = (size_t(2 * r1B + dy) * W_out + (2 * c1B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
            }
        }
    }
}

template <int C, int HEADS, int MLP, bool HAS_SKIP, int C_OUT, int WARPS, int MIN_BLOCKS>
__global__ __launch_bounds__(WARPS * 32, MIN_BLOCKS)
void swin_expand_fused_kernel(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in,
    uint8_t* __restrict__ e_out,
    int H, int W, int H_out, int W_out, int ox, int oy, int nwx, int nwy,
    const __grid_constant__ SwinKernelParams p,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    swin_expand_fused_impl<C, HEADS, MLP, HAS_SKIP, C_OUT, WARPS>(x_in, skip_in, e_out, H, W, H_out, W_out, ox, oy, nwx, nwy, p, We, be_h2);
}

// =============================================================================
// FUSED b5 + expand2 (C=128 -> 96) with uint4 (LDG.128) contiguous weights!
// =============================================================================
template <typename U4ParamsT, bool kF16Sq = false, bool kVecU4 = false>
__device__ __forceinline__ void swin_expand_fused_u4_c128_impl(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ e_out,
    int H, int W, int H_out, int W_out, int ox, int oy, int nwx, int nwy,
    const U4ParamsT& p,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    constexpr int C = 128, HEADS = 4, MLP = 512, C_OUT = 96;
    constexpr int KB = C / 32, NT = C / 8, NT_OUT = C_OUT / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4  smem_aB[1][KB][32];

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int winA = blockIdx.x * 2;
    if (winA >= total_wins) return;
    const bool hasB = (winA + 1) < total_wins;
    const int winB = hasB ? (winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
        __half2 ga, gb, gc, gd;
        if constexpr (kVecU4) {
            uint4 g4 = __ldg(&u4_ptr<uint4>(p.gamma1_h2)[kb * 4 + t]);
            ga = *reinterpret_cast<__half2*>(&g4.x); gb = *reinterpret_cast<__half2*>(&g4.y);
            gc = *reinterpret_cast<__half2*>(&g4.z); gd = *reinterpret_cast<__half2*>(&g4.w);
        } else {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off0 >> 1]);
            uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off1 >> 1]);
            ga = *reinterpret_cast<__half2*>(&g0.x); gb = *reinterpret_cast<__half2*>(&g0.y);
            gc = *reinterpret_cast<__half2*>(&g1.x); gd = *reinterpret_cast<__half2*>(&g1.y);
        }
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[0][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        if constexpr (kVecU4) {
            uint4 bp4 = __ldg(&u4_ptr<uint4>(p.bp_h2)[kb * 4 + t]);
            uint32_t bp_a[4] = { bp4.x, bp4.y, bp4.z, bp4.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_a[n]);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t bp_h = u4_ptr<uint32_t>(p.bp_h2)[(4 * kb + n) * 4 + t];
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
            }
        }
    }

    #pragma unroll 1
    for (int hd = 0; hd < HEADS; ++hd) {
        swin_attn_movm_wpw2_u4<KB, NT>(hd, u4_ptr<uint4>(p.Wqk_u4), u4_ptr<uint4>(p.Wv_u4), u4_ptr<uint2>(p.B_h2), u4_ptr<uint4>(p.Wp_u4), aA, smem_aB[0], x1A, x1B, lane);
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
#if BPM_USE_NVFP4_MLP && ((BPM_NVFP4_STAGE_MASK & 0x04) != 0)
    if constexpr (kVecU4) {
        uint4 aA_fp4[2];
        rmsnorm2_to_nvfp4_static_2win<128, 16>(x1A, x1B, u4_ptr<uint4>(p.gamma2_fp4_h2), u4_ptr<uint4>(p.b2_h2), inv0A, inv1A, inv0B, inv1B, aA_fp4, smem_aB[0], lane, t);
        swin_mlp_nvfp4_static_2win<128, 512, 16>(
            u4_ptr<uint4>(p.W1_fp4), u4_ptr<uint2>(p.SF1_fp4), u4_ptr<uint4>(p.b1_h2),
            u4_ptr<float>(p.inv_s2_fp4),
            u4_ptr<uint4>(p.W2_fp4), u4_ptr<uint32_t>(p.SF2_fp4),
            aA_fp4, smem_aB[0], x1A, x1B, lane, t);
    } else
#endif
    {
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        __half2 ga, gb, gc, gd;
        if constexpr (kVecU4) {
            uint4 g4 = __ldg(&u4_ptr<uint4>(p.gamma2_h2)[kb * 4 + t]);
            ga = *reinterpret_cast<__half2*>(&g4.x); gb = *reinterpret_cast<__half2*>(&g4.y);
            gc = *reinterpret_cast<__half2*>(&g4.z); gd = *reinterpret_cast<__half2*>(&g4.w);
        } else {
            int off0 = kb * 32 + t * 4, off1 = off0 + 16;
            uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off0 >> 1]);
            uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off1 >> 1]);
            ga = *reinterpret_cast<__half2*>(&g0.x); gb = *reinterpret_cast<__half2*>(&g0.y);
            gc = *reinterpret_cast<__half2*>(&g1.x); gd = *reinterpret_cast<__half2*>(&g1.y);
        }
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][0], __hmul2(ga, inv0A)), hmul2_u32(x1A[4*kb+1][0], __hmul2(gb, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+0][1], __hmul2(ga, inv1A)), hmul2_u32(x1A[4*kb+1][1], __hmul2(gb, inv1A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][0], __hmul2(gc, inv0A)), hmul2_u32(x1A[4*kb+3][0], __hmul2(gd, inv0A))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1A[4*kb+2][1], __hmul2(gc, inv1A)), hmul2_u32(x1A[4*kb+3][1], __hmul2(gd, inv1A))));
        smem_aB[0][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][0], __hmul2(ga, inv0B)), hmul2_u32(x1B[4*kb+1][0], __hmul2(gb, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+0][1], __hmul2(ga, inv1B)), hmul2_u32(x1B[4*kb+1][1], __hmul2(gb, inv1B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][0], __hmul2(gc, inv0B)), hmul2_u32(x1B[4*kb+3][0], __hmul2(gd, inv0B))),
            cvt_f16x4_to_e4m3x4(hmul2_u32(x1B[4*kb+2][1], __hmul2(gc, inv1B)), hmul2_u32(x1B[4*kb+3][1], __hmul2(gd, inv1B))));
        if constexpr (kVecU4) {
            uint4 b24 = __ldg(&u4_ptr<uint4>(p.b2_h2)[kb * 4 + t]);
            uint32_t b2_a[4] = { b24.x, b24.y, b24.z, b24.w };
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_a[n]); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_a[n]);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_a[n]); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_a[n]);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b2_h = u4_ptr<uint32_t>(p.b2_h2)[(4 * kb + n) * 4 + t];
                x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
                x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
            }
        }
    }

    #pragma unroll 1
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint4* w1_mb = u4_ptr<uint4>(p.W1_u4) + size_t(mb) * KB * 2 * 32;
        const uint4* w2_mb = u4_ptr<uint4>(p.W2_u4) + size_t(mb) * (NT / 2) * 32;
        uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
        if constexpr (kVecU4) {
            uint4 b14 = __ldg(&u4_ptr<uint4>(p.b1_h2)[mb * 4 + t]);
            hA0[0] = hA1[0] = hB0[0] = hB1[0] = b14.x;
            hA0[1] = hA1[1] = hB0[1] = hB1[1] = b14.y;
            hA0[2] = hA1[2] = hB0[2] = hB1[2] = b14.z;
            hA0[3] = hA1[3] = hB0[3] = hB1[3] = b14.w;
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) { uint32_t b1h = u4_ptr<uint32_t>(p.b1_h2)[(4 * mb + n) * 4 + t]; hA0[n] = b1h; hA1[n] = b1h; hB0[n] = b1h; hB1[n] = b1h; }
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 ab = smem_aB[0][kb][lane], aa = aA[kb];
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

    // ---- FUSED EXPAND EPILOGUE (zero DRAM round-trip!) ----
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]));
        smem_aB[0][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]));
    }
    const int wyA = winA / nwx, wxA = winA - wyA * nwx;
    const int wyB = winB / nwx, wxB = winB - wyB * nwx;
    const int r0A = wyA * 4 - oy + (g >> 2),  c0A = wxA * 4 - ox + (g & 3);
    const int r1A = wyA * 4 - oy + (g8 >> 2), c1A = wxA * 4 - ox + (g8 & 3);
    const int r0B = wyB * 4 - oy + (g >> 2),  c0B = wxB * 4 - ox + (g & 3);
    const int r1B = wyB * 4 - oy + (g8 >> 2), c1B = wxB * 4 - ox + (g8 & 3);
    const bool v0A = (r0A >= 0 && r0A < H && c0A >= 0 && c0A < W);
    const bool v1A = (r1A >= 0 && r1A < H && c1A >= 0 && c1A < W);
    const bool v0B = hasB && (r0B >= 0 && r0B < H && c0B >= 0 && c0B < W);
    const bool v1B = hasB && (r1B >= 0 && r1B < H && c1B >= 0 && c1B < W);

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const uint2* we_sp = We + size_t(sp) * NT_OUT * KB * 32;
        const uint4* we_u4_sp = reinterpret_cast<const uint4*>(We) + size_t(sp) * KB * (NT_OUT / 2) * 32;
        const uint32_t* beh_sp = be_h2 + size_t(sp) * (C_OUT / 2);
        const uint4* beh_u4_sp = reinterpret_cast<const uint4*>(be_h2) + size_t(sp) * (C_OUT / 8);

        #pragma unroll
        for (int kb_o = 0; kb_o < C_OUT / 32; ++kb_o) {
            uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
            if constexpr (kVecU4) {
                uint4 bh4 = __ldg(&beh_u4_sp[kb_o * 4 + t]);
                hA0[0] = hA1[0] = hB0[0] = hB1[0] = bh4.x;
                hA0[1] = hA1[1] = hB0[1] = hB1[1] = bh4.y;
                hA0[2] = hA1[2] = hB0[2] = hB1[2] = bh4.z;
                hA0[3] = hA1[3] = hB0[3] = hB1[3] = bh4.w;
            } else {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    uint32_t bh = beh_sp[(4 * kb_o + n) * 4 + t];
                    hA0[n] = bh; hA1[n] = bh; hB0[n] = bh; hB1[n] = bh;
                }
            }
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 aa = aA[kb], ab = smem_aB[0][kb][lane];
                if constexpr (kVecU4) {
                    uint4 b01 = __ldg(&we_u4_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 0) * 32 + lane]);
                    mma_m16n8k32_f16_e4m3(hA0[0], hA1[0], aa.x, aa.y, aa.z, aa.w, b01.x, b01.y, hA0[0], hA1[0]);
                    mma_m16n8k32_f16_e4m3(hB0[0], hB1[0], ab.x, ab.y, ab.z, ab.w, b01.x, b01.y, hB0[0], hB1[0]);
                    mma_m16n8k32_f16_e4m3(hA0[1], hA1[1], aa.x, aa.y, aa.z, aa.w, b01.z, b01.w, hA0[1], hA1[1]);
                    mma_m16n8k32_f16_e4m3(hB0[1], hB1[1], ab.x, ab.y, ab.z, ab.w, b01.z, b01.w, hB0[1], hB1[1]);
                    uint4 b23 = __ldg(&we_u4_sp[(kb * (NT_OUT / 2) + 2 * kb_o + 1) * 32 + lane]);
                    mma_m16n8k32_f16_e4m3(hA0[2], hA1[2], aa.x, aa.y, aa.z, aa.w, b23.x, b23.y, hA0[2], hA1[2]);
                    mma_m16n8k32_f16_e4m3(hB0[2], hB1[2], ab.x, ab.y, ab.z, ab.w, b23.x, b23.y, hB0[2], hB1[2]);
                    mma_m16n8k32_f16_e4m3(hA0[3], hA1[3], aa.x, aa.y, aa.z, aa.w, b23.z, b23.w, hA0[3], hA1[3]);
                    mma_m16n8k32_f16_e4m3(hB0[3], hB1[3], ab.x, ab.y, ab.z, ab.w, b23.z, b23.w, hB0[3], hB1[3]);
                } else {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int nt = 4 * kb_o + n;
                        uint2 b = we_sp[(nt * KB + kb) * 32 + lane];
                        mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aa.x, aa.y, aa.z, aa.w, b.x, b.y, hA0[n], hA1[n]);
                        mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab.x, ab.y, ab.z, ab.w, b.x, b.y, hB0[n], hB1[n]);
                    }
                }
            }
            const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
            if (v0A) {
                const size_t ob = (size_t(2 * r0A + dy) * W_out + (2 * c0A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]);
            }
            if (v1A) {
                const size_t ob = (size_t(2 * r1A + dy) * W_out + (2 * c1A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            }
            if (v0B) {
                const size_t ob = (size_t(2 * r0B + dy) * W_out + (2 * c0B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]);
            }
            if (v1B) {
                const size_t ob = (size_t(2 * r1B + dy) * W_out + (2 * c1B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
            }
        }
    }
}

__global__ __launch_bounds__(32, 12)
void swin_expand_fused_u4_c128_kernel(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ e_out,
    int H, int W, int H_out, int W_out, int ox, int oy, int nwx, int nwy,
    const __grid_constant__ SwinU4Params p,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    swin_expand_fused_u4_c128_impl(x_in, e_out, H, W, H_out, W_out, ox, oy, nwx, nwy, p, We, be_h2);
}

template <int C, int HEADS, int MLP, bool HAS_SKIP, int C_OUT>
inline void launch_swin_expand_fused(
    const uint8_t* x_in, const uint8_t* skip_in, uint8_t* e_out,
    int H, int W, int H_out, int W_out, int ox, int oy,
    const PackedSwinStageGPU& swin_g, const PackedSwinStageGPU& exp_g, cudaStream_t stream = 0)
{
    const int nwx = (W + ox + 3) / 4;
    const int nwy = (H + oy + 3) / 4;
    constexpr int WARPS = 1;
    constexpr int MIN_B = 12; // 0 spills on both C=96 and C=128!
    const int blocks = (nwx * nwy + 1) / 2;
    if constexpr (C == 128 && !HAS_SKIP) {
        if (swin_g.d_W1_u4) {
            swin_expand_fused_u4_c128_kernel<<<blocks, 32, 0, stream>>>(
                x_in, e_out, H, W, H_out, W_out, ox, oy, nwx, nwy, make_swin_u4_params(swin_g), exp_g.d_We, exp_g.d_be_h2);
            return;
        }
    }
    swin_expand_fused_kernel<C, HEADS, MLP, HAS_SKIP, C_OUT, WARPS, MIN_B><<<blocks, 32, 0, stream>>>(
        x_in, skip_in, e_out, H, W, H_out, W_out, ox, oy, nwx, nwy, make_swin_params(swin_g), exp_g.d_We, exp_g.d_be_h2);
}

template <int C, int C_OUT, bool kFp16Acc, bool kClampMerge = true>
inline void launch_patch_merge_wpw2(
    const uint8_t* d_in, uint8_t* d_out, int H, int W,
    const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    if constexpr (!kFp16Acc) {
        launch_patch_merge<C, C_OUT, false, kClampMerge>(d_in, d_out, H, W, g, stream);
    } else {
        const int ntx = ((W >> 1) + 3) / 4;
        const int nty = ((H >> 1) + 3) / 4;
        const int blocks = (ntx * nty + 7) / 8;
        patch_merge_wpw2_kernel<C, C_OUT, kClampMerge><<<blocks, 128, 0, stream>>>(
            d_in, d_out, H, W, g.d_Wm, g.d_bm_h2);
    }
}

template <int C_LOW, int C, bool kFp16Acc>
inline void launch_expand_wpw2(
    const uint8_t* d_in, uint8_t* d_out, int Hy, int Wy, int H, int W,
    const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    if constexpr (!kFp16Acc) {
        launch_expand<C_LOW, C, false>(d_in, d_out, Hy, Wy, H, W, g, stream);
    } else {
        const int ntx = (Wy + 3) / 4;
        const int nty = (Hy + 3) / 4;
        const int blocks = (ntx * nty + 7) / 8;
        expand_wpw2_kernel<C_LOW, C><<<blocks, 128, 0, stream>>>(
            d_in, d_out, Hy, Wy, H, W, g.d_We, g.d_be_h2);
    }
}

// =============================================================================
// Multi-Warp SMEM-Weight-Shared C=128 Swin Block & Fused Expand (128->96)
// =============================================================================
template <int WARPS, typename U4ParamsT, bool kF16Sq = false>
__device__ __forceinline__ void swin_block_smem_c128_impl(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    const U4ParamsT& p)
{
    constexpr int C = 128, HEADS = 4, MLP = 512, KB = 4, NT = 16;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4 smem_aB[WARPS][KB][32];
    __shared__ uint4 smem_w[2][4 * KB][32];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int raw_winA = (blockIdx.x * WARPS + wid) * 2;
    const bool hasA = raw_winA < total_wins;
    const bool hasB = (raw_winA + 1) < total_wins;
    const int winA = hasA ? raw_winA : (total_wins - 1);
    const int winB = hasB ? (raw_winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t bp_h = u4_ptr<uint32_t>(p.bp_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
        }
    }

    swin_attn_all_heads_smem<WARPS, KB, HEADS, NT>(
        u4_ptr<uint4>(p.Wqk_u4), u4_ptr<uint4>(p.Wv_u4), u4_ptr<uint2>(p.B_h2), u4_ptr<uint4>(p.Wp_u4),
        aA, smem_aB[wid], smem_w, x1A, x1B, wid, lane);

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
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b2_h = u4_ptr<uint32_t>(p.b2_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
        }
    }

    swin_mlp_smem<WARPS, KB, MLP, NT>(
        u4_ptr<uint4>(p.W1_u4), u4_ptr<uint32_t>(p.b1_h2), u4_ptr<uint4>(p.W2_u4),
        aA, smem_aB[wid], smem_w, x1A, x1B, wid, lane);

    auto store_win = [&](int wi, bool enabled, const uint32_t x1[NT][2]) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const int r0 = wy * 4 - oy + (g >> 2),  c0 = wx * 4 - ox + (g & 3);
        const int r1 = wy * 4 - oy + (g8 >> 2), c1 = wx * 4 - ox + (g8 & 3);
        const bool v0 = enabled && (r0 >= 0 && r0 < H && c0 >= 0 && c0 < W);
        const bool v1 = enabled && (r1 >= 0 && r1 < H && c1 >= 0 && c1 < W);
        const size_t ob0 = (size_t(r0) * W + c0) * C, ob1 = (size_t(r1) * W + c1) * C;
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
    store_win(winA, hasA, x1A);
    store_win(winB, hasB, x1B);
}

template <int WARPS, typename U4ParamsT, bool kF16Sq = false>
__device__ __forceinline__ void swin_expand_smem_c128_impl(
    const uint8_t* __restrict__ x_in,
    uint8_t* __restrict__ e_out,
    int H, int W, int H_out, int W_out, int ox, int oy, int nwx, int nwy,
    const U4ParamsT& p,
    const uint2* __restrict__ We,
    const uint32_t* __restrict__ be_h2)
{
    constexpr int C = 128, HEADS = 4, MLP = 512, C_OUT = 96;
    constexpr int KB = C / 32, NT = C / 8, NT_OUT = C_OUT / 8;
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    __shared__ uint4 smem_aB[WARPS][KB][32];
    __shared__ uint4 smem_w[2][4 * KB][32];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, g8 = g + 8;

    const int total_wins = nwx * nwy;
    const int raw_winA = (blockIdx.x * WARPS + wid) * 2;
    const bool hasA = raw_winA < total_wins;
    const bool hasB = (raw_winA + 1) < total_wins;
    const int winA = hasA ? raw_winA : (total_wins - 1);
    const int winB = hasB ? (raw_winA + 1) : winA;

    uint32_t x1A[NT][2], x1B[NT][2];
    uint4 aA[KB];

    auto load_win = [&](int wi, uint32_t x1[NT][2], float& ss0, float& ss1) {
        const int wy = wi / nwx, wx = wi - wy * nwx;
        const size_t b0 = (size_t(mirror_dev(wy * 4 - oy + (g >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g & 3), W)) * C;
        const size_t b1 = (size_t(mirror_dev(wy * 4 - oy + (g8 >> 2), H)) * W + mirror_dev(wx * 4 - ox + (g8 & 3), W)) * C;
        ss0 = 0.0f; ss1 = 0.0f;
        uint32_t s0u = 0u, s1u = 0u;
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
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma1_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t bp_h = u4_ptr<uint32_t>(p.bp_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], bp_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], bp_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], bp_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], bp_h);
        }
    }

    swin_attn_all_heads_smem<WARPS, KB, HEADS, NT>(
        u4_ptr<uint4>(p.Wqk_u4), u4_ptr<uint4>(p.Wv_u4), u4_ptr<uint2>(p.B_h2), u4_ptr<uint4>(p.Wp_u4),
        aA, smem_aB[wid], smem_w, x1A, x1B, wid, lane);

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
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        int off0 = kb * 32 + t * 4, off1 = off0 + 16;
        uint2 g0 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off0 >> 1]);
        uint2 g1 = *reinterpret_cast<const uint2*>(&u4_ptr<uint32_t>(p.gamma2_h2)[off1 >> 1]);
        __half2 ga = *reinterpret_cast<__half2*>(&g0.x), gb = *reinterpret_cast<__half2*>(&g0.y);
        __half2 gc = *reinterpret_cast<__half2*>(&g1.x), gd = *reinterpret_cast<__half2*>(&g1.y);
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
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t b2_h = u4_ptr<uint32_t>(p.b2_h2)[(4 * kb + n) * 4 + t];
            x1A[4 * kb + n][0] = add_f16x2(x1A[4 * kb + n][0], b2_h); x1A[4 * kb + n][1] = add_f16x2(x1A[4 * kb + n][1], b2_h);
            x1B[4 * kb + n][0] = add_f16x2(x1B[4 * kb + n][0], b2_h); x1B[4 * kb + n][1] = add_f16x2(x1B[4 * kb + n][1], b2_h);
        }
    }

    swin_mlp_smem<WARPS, KB, MLP, NT>(
        u4_ptr<uint4>(p.W1_u4), u4_ptr<uint32_t>(p.b1_h2), u4_ptr<uint4>(p.W2_u4),
        aA, smem_aB[wid], smem_w, x1A, x1B, wid, lane);

    // ---- FUSED EXPAND EPILOGUE (SMEM-shared We!) ----
    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        aA[kb] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][0], x1A[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+0][1], x1A[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][0], x1A[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1A[4*kb+2][1], x1A[4*kb+3][1]));
        smem_aB[wid][kb][lane] = make_uint4(
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][0], x1B[4*kb+1][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+0][1], x1B[4*kb+1][1]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][0], x1B[4*kb+3][0]),
            cvt_f16x4_to_e4m3x4(x1B[4*kb+2][1], x1B[4*kb+3][1]));
    }
    const int wyA = winA / nwx, wxA = winA - wyA * nwx;
    const int wyB = winB / nwx, wxB = winB - wyB * nwx;
    const int r0A = wyA * 4 - oy + (g >> 2),  c0A = wxA * 4 - ox + (g & 3);
    const int r1A = wyA * 4 - oy + (g8 >> 2), c1A = wxA * 4 - ox + (g8 & 3);
    const int r0B = wyB * 4 - oy + (g >> 2),  c0B = wxB * 4 - ox + (g & 3);
    const int r1B = wyB * 4 - oy + (g8 >> 2), c1B = wxB * 4 - ox + (g8 & 3);
    const bool v0A = hasA && (r0A >= 0 && r0A < H && c0A >= 0 && c0A < W);
    const bool v1A = hasA && (r1A >= 0 && r1A < H && c1A >= 0 && c1A < W);
    const bool v0B = hasB && (r0B >= 0 && r0B < H && c0B >= 0 && c0B < W);
    const bool v1B = hasB && (r1B >= 0 && r1B < H && c1B >= 0 && c1B < W);

    // Reuse smem_w (16 KB) to stage We per sp (NT_OUT * KB = 48 uint2[32] = 12 KB!)
    __syncthreads();
    uint2 (*smem_we)[32] = reinterpret_cast<uint2 (*)[32]>(smem_w);

    #pragma unroll 1
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const uint2* we_sp = We + size_t(sp) * NT_OUT * KB * 32;
        const uint32_t* beh_sp = be_h2 + size_t(sp) * (C_OUT / 2);

        #pragma unroll
        for (int s = wid; s < NT_OUT * KB; s += WARPS) {
            smem_we[s][lane] = __ldg(&we_sp[s * 32 + lane]);
        }
        __syncthreads();

        #pragma unroll
        for (int kb_o = 0; kb_o < C_OUT / 32; ++kb_o) {
            uint32_t hA0[4], hA1[4], hB0[4], hB1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t bh = __ldg(&beh_sp[(4 * kb_o + n) * 4 + t]);
                hA0[n] = bh; hA1[n] = bh; hB0[n] = bh; hB1[n] = bh;
            }
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 aa = aA[kb], ab = smem_aB[wid][kb][lane];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int nt = 4 * kb_o + n;
                    uint2 b = smem_we[nt * KB + kb][lane];
                    mma_m16n8k32_f16_e4m3(hA0[n], hA1[n], aa.x, aa.y, aa.z, aa.w, b.x, b.y, hA0[n], hA1[n]);
                    mma_m16n8k32_f16_e4m3(hB0[n], hB1[n], ab.x, ab.y, ab.z, ab.w, b.x, b.y, hB0[n], hB1[n]);
                }
            }
            const int off0 = kb_o * 32 + t * 4, off1 = off0 + 16;
            if (v0A) {
                const size_t ob = (size_t(2 * r0A + dy) * W_out + (2 * c0A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA0[0], hA0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA0[2], hA0[3]);
            }
            if (v1A) {
                const size_t ob = (size_t(2 * r1A + dy) * W_out + (2 * c1A + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hA1[0], hA1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hA1[2], hA1[3]);
            }
            if (v0B) {
                const size_t ob = (size_t(2 * r0B + dy) * W_out + (2 * c0B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB0[0], hB0[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB0[2], hB0[3]);
            }
            if (v1B) {
                const size_t ob = (size_t(2 * r1B + dy) * W_out + (2 * c1B + dx)) * C_OUT;
                *reinterpret_cast<uint32_t*>(&e_out[ob + off0]) = cvt_f16x4_to_e4m3x4(hB1[0], hB1[1]);
                *reinterpret_cast<uint32_t*>(&e_out[ob + off1]) = cvt_f16x4_to_e4m3x4(hB1[2], hB1[3]);
            }
        }
        if (sp + 1 < 4) __syncthreads();
    }
}

} // namespace bpm
