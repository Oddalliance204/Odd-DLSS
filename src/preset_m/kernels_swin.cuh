#pragma once
// Blackwell SM 12.0 Register-Resident Swin Block + PatchMerge + Expand Kernels.
// Supports BOTH:
//   kFp16Acc = false : FP8 x FP8 -> FP32 accumulate baseline (bit-near-exact to reference)
//   kFp16Acc = true  : FP8 x FP8 -> FP16 accumulate (2x GeForce Blackwell SM 12.0 Tensor Core throughput!)
#include "pack_sm120.h"
#include "ptx_sm120.cuh"

namespace bpm {

__device__ __forceinline__ int mirror_dev(int p, int n) {
    if (p < 0) p = -p;
    if (p >= n) p = 2 * (n - 1) - p;
    return max(0, min(p, n - 1));
}

// Helper: 4-lane sub-warp sum reduction (across t = 0..3 for fixed g)
__device__ __forceinline__ float subwarp4_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float subwarp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

struct SwinKernelParams {
    const float* gamma1;
    const float* gamma2;
    const uint32_t* gamma1_h2;
    const uint32_t* gamma2_h2;
    const uint2* Wqk;
    const uint2* Wv;
    const float4* B;
    const uint2* B_h2;
    const uint2* Wp;
    const float* bp;
    const uint32_t* bp_h2;
    const uint2* W1;
    const float* b1;
    const uint32_t* b1_h2;
    const uint2* W2;
    const float* b2;
    const uint32_t* b2_h2;
};

inline SwinKernelParams make_swin_params(const PackedSwinStageGPU& g) {
    return {g.d_gamma1, g.d_gamma2, g.d_gamma1_h2, g.d_gamma2_h2, g.d_Wqk, g.d_Wv, g.d_B, g.d_B_h2, g.d_Wp,
            g.d_bp, g.d_bp_h2, g.d_W1, g.d_b1, g.d_b1_h2, g.d_W2, g.d_b2, g.d_b2_h2};
}

// One warp (32 lanes) processes one 4x4 Swin window (16 tokens) completely in registers!
// Launch with blockDim.x = 128 (4 warps/block), gridDim.x = (nwx * nwy + 3) / 4.
template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFp16Acc, bool kFastGelu, bool kQ7Exact = false>
__global__ __launch_bounds__(128, 4)
void swin_block_kernel(
    const uint8_t* __restrict__ x_in,
    const uint8_t* __restrict__ skip_in, // only used when HAS_SKIP == true
    uint8_t* __restrict__ x_out,
    int H, int W, int ox, int oy, int nwx, int nwy,
    SwinKernelParams p)
{
    constexpr int KB = C / 32;
    constexpr int NT = C / 8;
    constexpr int WARPS = 4;
    constexpr float TAU = 0.35337f;
    constexpr float CAP = 32.369f;
    constexpr float INV_3CAP2 = 1.0f / (3.0f * CAP * CAP);
    constexpr float NORM_EPS = (1.0f / 8192.0f) / float(C);
    constexpr float INV_C = 1.0f / float(C);

    // 1152 bytes per warp for V[32][18] transpose (18 avoids 32-bank conflict!)
    __shared__ __half smem_V[WARPS][32][18];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2; // 0..7 (tokens g and g+8)
    const int t = lane & 3;  // 0..3

    const int win_idx = blockIdx.x * WARPS + wid;
    const int total_wins = nwx * nwy;
    if (win_idx >= total_wins) return;

    const int wy = win_idx / nwx;
    const int wx = win_idx - wy * nwx;

    // Coordinates for token g and token g+8
    const int r0 = wy * 4 - oy + (g >> 2);
    const int c0 = wx * 4 - ox + (g & 3);
    const int mr0 = mirror_dev(r0, H);
    const int mc0 = mirror_dev(c0, W);

    const int g8 = g + 8;
    const int r1 = wy * 4 - oy + (g8 >> 2);
    const int c1 = wx * 4 - ox + (g8 & 3);
    const int mr1 = mirror_dev(r1, H);
    const int mc1 = mirror_dev(c1, W);

    const size_t base0 = (size_t(mr0) * W + mc0) * C;
    const size_t base1 = (size_t(mr1) * W + mc1) * C;

    // -------------------------------------------------------------------------
    // Step 1 & 2: Load xw (and optional skip), compute RMSNorm1 -> a (FP8)
    // Also initialize residual accumulator x1 = xw + bp!
    // -------------------------------------------------------------------------
    float x1_f32[NT][4];     // used when !kFp16Acc (and also holds xw during norm)
    uint32_t x1_h2[NT][2];   // used when kFp16Acc
    uint32_t a_reg[KB][4];   // A-fragments for [16, C]

    float ss0 = 0.0f, ss1 = 0.0f;

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        uint32_t v0_a = *reinterpret_cast<const uint32_t*>(&x_in[base0 + off0]);
        uint32_t v0_b = *reinterpret_cast<const uint32_t*>(&x_in[base0 + off1]);
        uint32_t v1_a = *reinterpret_cast<const uint32_t*>(&x_in[base1 + off0]);
        uint32_t v1_b = *reinterpret_cast<const uint32_t*>(&x_in[base1 + off1]);

        float f0[8], f1[8];
        unpack_e4m3x4_to_f32x4(v0_a, f0[0], f0[1], f0[2], f0[3]);
        unpack_e4m3x4_to_f32x4(v0_b, f0[4], f0[5], f0[6], f0[7]);
        unpack_e4m3x4_to_f32x4(v1_a, f1[0], f1[1], f1[2], f1[3]);
        unpack_e4m3x4_to_f32x4(v1_b, f1[4], f1[5], f1[6], f1[7]);

        if constexpr (HAS_SKIP) {
            uint32_t s0_a = *reinterpret_cast<const uint32_t*>(&skip_in[base0 + off0]);
            uint32_t s0_b = *reinterpret_cast<const uint32_t*>(&skip_in[base0 + off1]);
            uint32_t s1_a = *reinterpret_cast<const uint32_t*>(&skip_in[base1 + off0]);
            uint32_t s1_b = *reinterpret_cast<const uint32_t*>(&skip_in[base1 + off1]);
            float sf0[8], sf1[8];
            unpack_e4m3x4_to_f32x4(s0_a, sf0[0], sf0[1], sf0[2], sf0[3]);
            unpack_e4m3x4_to_f32x4(s0_b, sf0[4], sf0[5], sf0[6], sf0[7]);
            unpack_e4m3x4_to_f32x4(s1_a, sf1[0], sf1[1], sf1[2], sf1[3]);
            unpack_e4m3x4_to_f32x4(s1_b, sf1[4], sf1[5], sf1[6], sf1[7]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { f0[i] += sf0[i]; f1[i] += sf1[i]; }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss0 = fmaf(f0[i], f0[i], ss0);
            ss1 = fmaf(f1[i], f1[i], ss1);
        }

        // Save xw temporarily in x1_f32 (or x1_h2)
        if constexpr (!kFp16Acc) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1_f32[4 * kb + n][0] = f0[2 * n + 0];
                x1_f32[4 * kb + n][1] = f0[2 * n + 1];
                x1_f32[4 * kb + n][2] = f1[2 * n + 0];
                x1_f32[4 * kb + n][3] = f1[2 * n + 1];
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                x1_h2[4 * kb + n][0] = pack_f32x2_to_f16x2(f0[2 * n + 0], f0[2 * n + 1]);
                x1_h2[4 * kb + n][1] = pack_f32x2_to_f16x2(f1[2 * n + 0], f1[2 * n + 1]);
            }
        }
    }

    float inv0 = rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS);
    float inv1 = rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS);

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        float4 g0 = *reinterpret_cast<const float4*>(&p.gamma1[off0]);
        float4 g1 = *reinterpret_cast<const float4*>(&p.gamma1[off1]);
        float f0[8], f1[8];
        if constexpr (!kFp16Acc) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                f0[2 * n + 0] = x1_f32[4 * kb + n][0];
                f0[2 * n + 1] = x1_f32[4 * kb + n][1];
                f1[2 * n + 0] = x1_f32[4 * kb + n][2];
                f1[2 * n + 1] = x1_f32[4 * kb + n][3];
                // Add bp into x1 accumulator right now!
                float bp0 = p.bp[(4 * kb + n) * 8 + 2 * t + 0];
                float bp1 = p.bp[(4 * kb + n) * 8 + 2 * t + 1];
                x1_f32[4 * kb + n][0] += bp0;
                x1_f32[4 * kb + n][1] += bp1;
                x1_f32[4 * kb + n][2] += bp0;
                x1_f32[4 * kb + n][3] += bp1;
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unpack_f16x2_to_f32x2(x1_h2[4 * kb + n][0], f0[2 * n + 0], f0[2 * n + 1]);
                unpack_f16x2_to_f32x2(x1_h2[4 * kb + n][1], f1[2 * n + 0], f1[2 * n + 1]);
                uint32_t bp_h = p.bp_h2[(4 * kb + n) * 4 + t];
                x1_h2[4 * kb + n][0] = add_f16x2(x1_h2[4 * kb + n][0], bp_h);
                x1_h2[4 * kb + n][1] = add_f16x2(x1_h2[4 * kb + n][1], bp_h);
            }
        }
        a_reg[kb][0] = cvt_f32x4_to_e4m3x4(f0[0] * g0.x * inv0, f0[1] * g0.y * inv0, f0[2] * g0.z * inv0, f0[3] * g0.w * inv0);
        a_reg[kb][1] = cvt_f32x4_to_e4m3x4(f1[0] * g0.x * inv1, f1[1] * g0.y * inv1, f1[2] * g0.z * inv1, f1[3] * g0.w * inv1);
        a_reg[kb][2] = cvt_f32x4_to_e4m3x4(f0[4] * g1.x * inv0, f0[5] * g1.y * inv0, f0[6] * g1.z * inv0, f0[7] * g1.w * inv0);
        a_reg[kb][3] = cvt_f32x4_to_e4m3x4(f1[4] * g1.x * inv1, f1[5] * g1.y * inv1, f1[6] * g1.z * inv1, f1[7] * g1.w * inv1);
    }

    // -------------------------------------------------------------------------
    // Steps 3-7: Multi-head Attention (streamed 1 head at a time) -> x1
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int hd = 0; hd < HEADS; ++hd) {
        const uint2* wq_hd = p.Wqk + size_t(hd) * 4 * KB * 32;
        const uint2* wv_hd = p.Wv  + size_t(hd) * 4 * KB * 32;
        const float4* B_hd = p.B   + size_t(hd) * 2 * 32;
        const uint2* wp_hd = p.Wp  + size_t(hd) * NT * 32;

        // 3a. U = q8(a @ Wqk^T) [16, 32] -> packs directly into u_reg[4]!
        uint16_t u_r0[4], u_r1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if constexpr (!kFp16Acc) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wq_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, d0, d1, d2, d3);
                }
                u_r0[n] = cvt_f32x2_to_e4m3x2(d0, d1);
                u_r1[n] = cvt_f32x2_to_e4m3x2(d2, d3);
            } else {
                uint32_t h0 = 0, h1 = 0;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wq_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(h0, h1, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, h0, h1);
                }
                u_r0[n] = cvt_f16x2_to_e4m3x2(h0);
                u_r1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
        }
        uint32_t u0 = uint32_t(u_r0[0]) | (uint32_t(u_r0[1]) << 16);
        uint32_t u1 = uint32_t(u_r1[0]) | (uint32_t(u_r1[1]) << 16);
        uint32_t u2 = uint32_t(u_r0[2]) | (uint32_t(u_r0[3]) << 16);
        uint32_t u3 = uint32_t(u_r1[2]) | (uint32_t(u_r1[3]) << 16);

        // 3b. V = f16(a @ Wv^T) [16, 32] -> write transposed to smem_V[wid][32][18]
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if constexpr (!kFp16Acc) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, d0, d1, d2, d3);
                }
                smem_V[wid][8 * n + 2 * t + 0][g] = __float2half_rn(d0);
                smem_V[wid][8 * n + 2 * t + 1][g] = __float2half_rn(d1);
                smem_V[wid][8 * n + 2 * t + 0][g8] = __float2half_rn(d2);
                smem_V[wid][8 * n + 2 * t + 1][g8] = __float2half_rn(d3);
            } else {
                uint32_t h0 = 0, h1 = 0;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = wv_hd[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(h0, h1, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, h0, h1);
                }
                __half2 hh0 = *reinterpret_cast<__half2*>(&h0);
                __half2 hh1 = *reinterpret_cast<__half2*>(&h1);
                smem_V[wid][8 * n + 2 * t + 0][g] = __low2half(hh0);
                smem_V[wid][8 * n + 2 * t + 1][g] = __high2half(hh0);
                smem_V[wid][8 * n + 2 * t + 0][g8] = __low2half(hh1);
                smem_V[wid][8 * n + 2 * t + 1][g8] = __high2half(hh1);
            }
        }

        // 4. Zero-shuffle S = U @ U^T + B (always FP32 acc for exact soft_cap + softmax!)
        float4 B0 = B_hd[lane];
        float4 B1 = B_hd[32 + lane];
        float s00, s01, s02, s03;
        float s10, s11, s12, s13;
        mma_m16n8k32_f32_e4m3(s00, s01, s02, s03, u0, u1, u2, u3, u0, u2, B0.x, B0.y, B0.z, B0.w);
        mma_m16n8k32_f32_e4m3(s10, s11, s12, s13, u0, u1, u2, u3, u1, u3, B1.x, B1.y, B1.z, B1.w);

        // 5. Soft-cap + Softmax in 4-lane sub-warps -> exact A-fragment [att0..att3] for O = A @ V!
        uint32_t att0, att1, att2, att3;
        if constexpr (kQ7Exact) {
            uint32_t e00_u = softmax_q7_exp_h2(pack_f32x2_to_f16x2(s00, s01));
            uint32_t e01_u = softmax_q7_exp_h2(pack_f32x2_to_f16x2(s10, s11));
            uint32_t e10_u = softmax_q7_exp_h2(pack_f32x2_to_f16x2(s02, s03));
            uint32_t e11_u = softmax_q7_exp_h2(pack_f32x2_to_f16x2(s12, s13));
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
            __half2 w0 = __half2half2(__float2half_rn(1.0f / __half2float(tot0)));
            __half2 w1 = __half2half2(__float2half_rn(1.0f / __half2float(tot1)));
            __half2 a0 = __hmul2(e00h, w0), a2 = __hmul2(e01h, w0);
            __half2 a1 = __hmul2(e10h, w1), a3 = __hmul2(e11h, w1);
            att0 = *reinterpret_cast<uint32_t*>(&a0);
            att1 = *reinterpret_cast<uint32_t*>(&a1);
            att2 = *reinterpret_cast<uint32_t*>(&a2);
            att3 = *reinterpret_cast<uint32_t*>(&a3);
        } else {
            auto cap_tau = [&](float s) -> float {
                float sc = fminf(fmaxf(s, -CAP), CAP);
                return TAU * (sc - sc * sc * sc * INV_3CAP2);
            };
            // Row g
            float z00 = cap_tau(s00), z01 = cap_tau(s01), z10 = cap_tau(s10), z11 = cap_tau(s11);
            float zm0 = subwarp4_max(fmaxf(fmaxf(z00, z01), fmaxf(z10, z11)));
            float e00 = __expf(z00 - zm0), e01 = __expf(z01 - zm0), e10 = __expf(z10 - zm0), e11 = __expf(z11 - zm0);
            float invs0 = __frcp_rn(subwarp4_sum((e00 + e01) + (e10 + e11)));
            att0 = pack_f32x2_to_f16x2(e00 * invs0, e01 * invs0);
            att2 = pack_f32x2_to_f16x2(e10 * invs0, e11 * invs0);

            // Row g+8
            float z02 = cap_tau(s02), z03 = cap_tau(s03), z12 = cap_tau(s12), z13 = cap_tau(s13);
            float zm1 = subwarp4_max(fmaxf(fmaxf(z02, z03), fmaxf(z12, z13)));
            float e02 = __expf(z02 - zm1), e03 = __expf(z03 - zm1), e12 = __expf(z12 - zm1), e13 = __expf(z13 - zm1);
            float invs1 = __frcp_rn(subwarp4_sum((e02 + e03) + (e12 + e13)));
            att1 = pack_f32x2_to_f16x2(e02 * invs1, e03 * invs1);
            att3 = pack_f32x2_to_f16x2(e12 * invs1, e13 * invs1);
        }

        __syncwarp();

        // 6. O = q8(A @ V) [16, 32] -> packs directly into o0..o3!
        uint16_t o_r0[4], o_r1[4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][2 * t]);
            uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&smem_V[wid][8 * n + g][8 + 2 * t]);
            if constexpr (!kFp16Acc) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, att0, att1, att2, att3, vb0, vb1, 0.0f, 0.0f, 0.0f, 0.0f);
                o_r0[n] = cvt_f32x2_to_e4m3x2(d0, d1);
                o_r1[n] = cvt_f32x2_to_e4m3x2(d2, d3);
            } else {
                uint32_t h0 = 0, h1 = 0;
                mma_m16n8k16_f16_f16(h0, h1, att0, att1, att2, att3, vb0, vb1, 0u, 0u);
                o_r0[n] = cvt_f16x2_to_e4m3x2(h0);
                o_r1[n] = cvt_f16x2_to_e4m3x2(h1);
            }
        }
        uint32_t o0 = uint32_t(o_r0[0]) | (uint32_t(o_r0[1]) << 16);
        uint32_t o1 = uint32_t(o_r1[0]) | (uint32_t(o_r1[1]) << 16);
        uint32_t o2 = uint32_t(o_r0[2]) | (uint32_t(o_r0[3]) << 16);
        uint32_t o3 = uint32_t(o_r1[2]) | (uint32_t(o_r1[3]) << 16);

        // 7. Accumulate x1 += q8(O_hd) @ Wp_hd^T
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = wp_hd[nt * 32 + lane];
            if constexpr (!kFp16Acc) {
                mma_m16n8k32_f32_e4m3(x1_f32[nt][0], x1_f32[nt][1], x1_f32[nt][2], x1_f32[nt][3],
                                      o0, o1, o2, o3, b.x, b.y,
                                      x1_f32[nt][0], x1_f32[nt][1], x1_f32[nt][2], x1_f32[nt][3]);
            } else {
                mma_m16n8k32_f16_e4m3(x1_h2[nt][0], x1_h2[nt][1],
                                      o0, o1, o2, o3, b.x, b.y,
                                      x1_h2[nt][0], x1_h2[nt][1]);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 8: RMSNorm2 on x1 -> m (reuses a_reg[KB][4]), add b2 to x1 -> x2!
    // -------------------------------------------------------------------------
    ss0 = 0.0f; ss1 = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (!kFp16Acc) {
            ss0 = fmaf(x1_f32[nt][0], x1_f32[nt][0], ss0);
            ss0 = fmaf(x1_f32[nt][1], x1_f32[nt][1], ss0);
            ss1 = fmaf(x1_f32[nt][2], x1_f32[nt][2], ss1);
            ss1 = fmaf(x1_f32[nt][3], x1_f32[nt][3], ss1);
        } else {
            float v0, v1, v2, v3;
            unpack_f16x2_to_f32x2(x1_h2[nt][0], v0, v1);
            unpack_f16x2_to_f32x2(x1_h2[nt][1], v2, v3);
            ss0 = fmaf(v0, v0, ss0);
            ss0 = fmaf(v1, v1, ss0);
            ss1 = fmaf(v2, v2, ss1);
            ss1 = fmaf(v3, v3, ss1);
        }
    }
    inv0 = rsqrtf(subwarp4_sum(ss0) * INV_C + NORM_EPS);
    inv1 = rsqrtf(subwarp4_sum(ss1) * INV_C + NORM_EPS);

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        float4 g0 = *reinterpret_cast<const float4*>(&p.gamma2[off0]);
        float4 g1 = *reinterpret_cast<const float4*>(&p.gamma2[off1]);
        float f0[8], f1[8];
        if constexpr (!kFp16Acc) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                f0[2 * n + 0] = x1_f32[4 * kb + n][0];
                f0[2 * n + 1] = x1_f32[4 * kb + n][1];
                f1[2 * n + 0] = x1_f32[4 * kb + n][2];
                f1[2 * n + 1] = x1_f32[4 * kb + n][3];
                float b2_0 = p.b2[(4 * kb + n) * 8 + 2 * t + 0];
                float b2_1 = p.b2[(4 * kb + n) * 8 + 2 * t + 1];
                x1_f32[4 * kb + n][0] += b2_0;
                x1_f32[4 * kb + n][1] += b2_1;
                x1_f32[4 * kb + n][2] += b2_0;
                x1_f32[4 * kb + n][3] += b2_1;
            }
        } else {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unpack_f16x2_to_f32x2(x1_h2[4 * kb + n][0], f0[2 * n + 0], f0[2 * n + 1]);
                unpack_f16x2_to_f32x2(x1_h2[4 * kb + n][1], f1[2 * n + 0], f1[2 * n + 1]);
                uint32_t b2_h = p.b2_h2[(4 * kb + n) * 4 + t];
                x1_h2[4 * kb + n][0] = add_f16x2(x1_h2[4 * kb + n][0], b2_h);
                x1_h2[4 * kb + n][1] = add_f16x2(x1_h2[4 * kb + n][1], b2_h);
            }
        }
        a_reg[kb][0] = cvt_f32x4_to_e4m3x4(f0[0] * g0.x * inv0, f0[1] * g0.y * inv0, f0[2] * g0.z * inv0, f0[3] * g0.w * inv0);
        a_reg[kb][1] = cvt_f32x4_to_e4m3x4(f1[0] * g0.x * inv1, f1[1] * g0.y * inv1, f1[2] * g0.z * inv1, f1[3] * g0.w * inv1);
        a_reg[kb][2] = cvt_f32x4_to_e4m3x4(f0[4] * g1.x * inv0, f0[5] * g1.y * inv0, f0[6] * g1.z * inv0, f0[7] * g1.w * inv0);
        a_reg[kb][3] = cvt_f32x4_to_e4m3x4(f1[4] * g1.x * inv1, f1[5] * g1.y * inv1, f1[6] * g1.z * inv1, f1[7] * g1.w * inv1);
    }

    // -------------------------------------------------------------------------
    // Steps 9 & 10: Streaming MLP (32 hidden channels per iteration) -> x2!
    // -------------------------------------------------------------------------
    for (int mb = 0; mb < MLP / 32; ++mb) {
        const uint2* w1_mb = p.W1 + size_t(mb) * 4 * KB * 32;
        const uint2* w2_mb = p.W2 + size_t(mb) * NT * 32;
        uint16_t h_r0[4], h_r1[4];

        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int nt_m = 4 * mb + n;
            if constexpr (!kFp16Acc) {
                float d0 = p.b1[nt_m * 8 + 2 * t + 0];
                float d1 = p.b1[nt_m * 8 + 2 * t + 1];
                float d2 = d0, d3 = d1;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = w1_mb[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, d0, d1, d2, d3);
                }
                if constexpr (kFastGelu) {
                    d0 = gelu_fast_f32(d0); d1 = gelu_fast_f32(d1);
                    d2 = gelu_fast_f32(d2); d3 = gelu_fast_f32(d3);
                } else {
                    d0 = gelu_exact_f32(d0); d1 = gelu_exact_f32(d1);
                    d2 = gelu_exact_f32(d2); d3 = gelu_exact_f32(d3);
                }
                h_r0[n] = cvt_f32x2_to_e4m3x2(d0, d1);
                h_r1[n] = cvt_f32x2_to_e4m3x2(d2, d3);
            } else {
                uint32_t h0 = p.b1_h2[nt_m * 4 + t];
                uint32_t h1 = h0;
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint2 b = w1_mb[(n * KB + kb) * 32 + lane];
                    mma_m16n8k32_f16_e4m3(h0, h1, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, h0, h1);
                }
                if constexpr (kQ7Exact) {
                    h0 = gelu_q7_h2(h0);
                    h1 = gelu_q7_h2(h1);
                    h_r0[n] = cvt_f16x2_to_e4m3x2(h0);
                    h_r1[n] = cvt_f16x2_to_e4m3x2(h1);
                } else if constexpr (kFastGelu) {
                    h0 = gelu_poly16_h2(h0);
                    h1 = gelu_poly16_h2(h1);
                    h_r0[n] = cvt_f16x2_to_e4m3x2(h0);
                    h_r1[n] = cvt_f16x2_to_e4m3x2(h1);
                } else {
                    float d0, d1, d2, d3;
                    unpack_f16x2_to_f32x2(h0, d0, d1);
                    unpack_f16x2_to_f32x2(h1, d2, d3);
                    h_r0[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d0), gelu_exact_f32(d1));
                    h_r1[n] = cvt_f32x2_to_e4m3x2(gelu_exact_f32(d2), gelu_exact_f32(d3));
                }
            }
        }
        uint32_t h0 = uint32_t(h_r0[0]) | (uint32_t(h_r0[1]) << 16);
        uint32_t h1 = uint32_t(h_r1[0]) | (uint32_t(h_r1[1]) << 16);
        uint32_t h2 = uint32_t(h_r0[2]) | (uint32_t(h_r0[3]) << 16);
        uint32_t h3 = uint32_t(h_r1[2]) | (uint32_t(h_r1[3]) << 16);

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint2 b = w2_mb[nt * 32 + lane];
            if constexpr (!kFp16Acc) {
                mma_m16n8k32_f32_e4m3(x1_f32[nt][0], x1_f32[nt][1], x1_f32[nt][2], x1_f32[nt][3],
                                      h0, h1, h2, h3, b.x, b.y,
                                      x1_f32[nt][0], x1_f32[nt][1], x1_f32[nt][2], x1_f32[nt][3]);
            } else {
                mma_m16n8k32_f16_e4m3(x1_h2[nt][0], x1_h2[nt][1],
                                      h0, h1, h2, h3, b.x, b.y,
                                      x1_h2[nt][0], x1_h2[nt][1]);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Store q8(x2) for valid (non-mirrored) tokens directly in natural [H, W, C] order!
    // -------------------------------------------------------------------------
    const bool valid0 = (r0 >= 0 && r0 < H && c0 >= 0 && c0 < W);
    const bool valid1 = (r1 >= 0 && r1 < H && c1 >= 0 && c1 < W);
    const size_t obase0 = (size_t(r0) * W + c0) * C;
    const size_t obase1 = (size_t(r1) * W + c1) * C;

    #pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        uint32_t q0_a, q0_b, q1_a, q1_b;
        if constexpr (!kFp16Acc) {
            q0_a = cvt_f32x4_to_e4m3x4(x1_f32[4*kb+0][0], x1_f32[4*kb+0][1], x1_f32[4*kb+1][0], x1_f32[4*kb+1][1]);
            q0_b = cvt_f32x4_to_e4m3x4(x1_f32[4*kb+2][0], x1_f32[4*kb+2][1], x1_f32[4*kb+3][0], x1_f32[4*kb+3][1]);
            q1_a = cvt_f32x4_to_e4m3x4(x1_f32[4*kb+0][2], x1_f32[4*kb+0][3], x1_f32[4*kb+1][2], x1_f32[4*kb+1][3]);
            q1_b = cvt_f32x4_to_e4m3x4(x1_f32[4*kb+2][2], x1_f32[4*kb+2][3], x1_f32[4*kb+3][2], x1_f32[4*kb+3][3]);
        } else {
            q0_a = cvt_f16x4_to_e4m3x4(x1_h2[4*kb+0][0], x1_h2[4*kb+1][0]);
            q0_b = cvt_f16x4_to_e4m3x4(x1_h2[4*kb+2][0], x1_h2[4*kb+3][0]);
            q1_a = cvt_f16x4_to_e4m3x4(x1_h2[4*kb+0][1], x1_h2[4*kb+1][1]);
            q1_b = cvt_f16x4_to_e4m3x4(x1_h2[4*kb+2][1], x1_h2[4*kb+3][1]);
        }
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        if (valid0) {
            *reinterpret_cast<uint32_t*>(&x_out[obase0 + off0]) = q0_a;
            *reinterpret_cast<uint32_t*>(&x_out[obase0 + off1]) = q0_b;
        }
        if (valid1) {
            *reinterpret_cast<uint32_t*>(&x_out[obase1 + off0]) = q1_a;
            *reinterpret_cast<uint32_t*>(&x_out[obase1 + off1]) = q1_b;
        }
    }
}

// -----------------------------------------------------------------------------
// Patch Merge: [H, W, C] FP8 -> [H/2, W/2, C_OUT] FP8
// 1 warp processes 16 output pixels (4x4 tile in H/2 x W/2) using mma_m16n8k32!
// -----------------------------------------------------------------------------
template <int C, int C_OUT, bool kFp16Acc, bool kClampMerge = false>
__global__ __launch_bounds__(128, 4)
void patch_merge_kernel(
    const uint8_t* __restrict__ s_in,
    uint8_t* __restrict__ m_out,
    int H, int W,
    const uint2* __restrict__ Wm,
    const float* __restrict__ bm,
    const uint32_t* __restrict__ bm_h2)
{
    constexpr int KB = C / 32;
    constexpr int KT_ALL = 4 * KB;
    constexpr int NT = C_OUT / 8;
    constexpr int WARPS = 4;

    const int H2 = H >> 1, W2 = W >> 1;
    const int ntx = (W2 + 3) >> 2;
    const int nty = (H2 + 3) >> 2;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tidx = blockIdx.x * WARPS + wid;
    if (tidx >= ntx * nty) return;
    const int ty = tidx / ntx;
    const int tx = tidx - ty * ntx;

    const int y0 = ty * 4 + (g >> 2);
    const int x0 = tx * 4 + (g & 3);
    const int g8 = g + 8;
    const int y1 = ty * 4 + (g8 >> 2);
    const int x1 = tx * 4 + (g8 & 3);

    const bool v0 = (y0 < H2 && x0 < W2);
    const bool v1 = (y1 < H2 && x1 < W2);
    const int cy0 = min(y0, H2 - 1), cx0 = min(x0, W2 - 1);
    const int cy1 = min(y1, H2 - 1), cx1 = min(x1, W2 - 1);

    float acc_f[NT][4];
    uint32_t acc_h[NT][2];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if constexpr (!kFp16Acc) {
            float b0 = bm[nt * 8 + 2 * t + 0];
            float b1 = bm[nt * 8 + 2 * t + 1];
            acc_f[nt][0] = b0; acc_f[nt][1] = b1; acc_f[nt][2] = b0; acc_f[nt][3] = b1;
        } else {
            uint32_t bh = bm_h2[nt * 4 + t];
            acc_h[nt][0] = bh; acc_h[nt][1] = bh;
        }
    }

    // Sub-pixels k = 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const size_t p0 = (size_t(2 * cy0 + dy) * W + (2 * cx0 + dx)) * C;
        const size_t p1 = (size_t(2 * cy1 + dy) * W + (2 * cx1 + dx)) * C;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const int off0 = kb * 32 + t * 4;
            const int off1 = off0 + 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_in[p0 + off0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_in[p1 + off0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_in[p0 + off1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_in[p1 + off1]);
            const int kt = sp * KB + kb;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint2 b = Wm[(nt * KT_ALL + kt) * 32 + lane];
                if constexpr (!kFp16Acc) {
                    mma_m16n8k32_f32_e4m3(acc_f[nt][0], acc_f[nt][1], acc_f[nt][2], acc_f[nt][3],
                                          a0, a1, a2, a3, b.x, b.y,
                                          acc_f[nt][0], acc_f[nt][1], acc_f[nt][2], acc_f[nt][3]);
                } else {
                    mma_m16n8k32_f16_e4m3(acc_h[nt][0], acc_h[nt][1],
                                          a0, a1, a2, a3, b.x, b.y,
                                          acc_h[nt][0], acc_h[nt][1]);
                }
            }
        }
    }

    const size_t ob0 = (size_t(y0) * W2 + x0) * C_OUT;
    const size_t ob1 = (size_t(y1) * W2 + x1) * C_OUT;
    #pragma unroll
    for (int kb = 0; kb < C_OUT / 32; ++kb) {
        uint32_t q0_a, q0_b, q1_a, q1_b;
        if constexpr (!kFp16Acc) {
            q0_a = cvt_f32x4_to_e4m3x4(acc_f[4*kb+0][0], acc_f[4*kb+0][1], acc_f[4*kb+1][0], acc_f[4*kb+1][1]);
            q0_b = cvt_f32x4_to_e4m3x4(acc_f[4*kb+2][0], acc_f[4*kb+2][1], acc_f[4*kb+3][0], acc_f[4*kb+3][1]);
            q1_a = cvt_f32x4_to_e4m3x4(acc_f[4*kb+0][2], acc_f[4*kb+0][3], acc_f[4*kb+1][2], acc_f[4*kb+1][3]);
            q1_b = cvt_f32x4_to_e4m3x4(acc_f[4*kb+2][2], acc_f[4*kb+2][3], acc_f[4*kb+3][2], acc_f[4*kb+3][3]);
        } else {
            auto clmp_h2 = [&](uint32_t u) -> uint32_t {
                if constexpr (kClampMerge) {
                    __half2 hh = *reinterpret_cast<__half2*>(&u);
                    hh = __hmin2(__hmax2(hh, __float2half2_rn(-6.28125f)), __float2half2_rn(6.28125f));
                    return *reinterpret_cast<uint32_t*>(&hh);
                }
                return u;
            };
            q0_a = cvt_f16x4_to_e4m3x4(clmp_h2(acc_h[4*kb+0][0]), clmp_h2(acc_h[4*kb+1][0]));
            q0_b = cvt_f16x4_to_e4m3x4(clmp_h2(acc_h[4*kb+2][0]), clmp_h2(acc_h[4*kb+3][0]));
            q1_a = cvt_f16x4_to_e4m3x4(clmp_h2(acc_h[4*kb+0][1]), clmp_h2(acc_h[4*kb+1][1]));
            q1_b = cvt_f16x4_to_e4m3x4(clmp_h2(acc_h[4*kb+2][1]), clmp_h2(acc_h[4*kb+3][1]));
        }
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        if (v0) {
            *reinterpret_cast<uint32_t*>(&m_out[ob0 + off0]) = q0_a;
            *reinterpret_cast<uint32_t*>(&m_out[ob0 + off1]) = q0_b;
        }
        if (v1) {
            *reinterpret_cast<uint32_t*>(&m_out[ob1 + off0]) = q1_a;
            *reinterpret_cast<uint32_t*>(&m_out[ob1 + off1]) = q1_b;
        }
    }
}

// -----------------------------------------------------------------------------
// Expand: [Hy, Wy, C_LOW] FP8 -> [H, W, C] FP8 (q8(y @ We^T + be) pixel-shuffled)
// 1 warp processes 16 input tokens (4x4 tile in Hy x Wy) and writes 4x 16 output tokens!
// -----------------------------------------------------------------------------
template <int C_LOW, int C, bool kFp16Acc>
__global__ __launch_bounds__(128, 4)
void expand_kernel(
    const uint8_t* __restrict__ y_in,
    uint8_t* __restrict__ e_out,
    int Hy, int Wy, int H, int W,
    const uint2* __restrict__ We,
    const float* __restrict__ be,
    const uint32_t* __restrict__ be_h2)
{
    constexpr int KB_IN = C_LOW / 32;
    constexpr int NT = C / 8;
    constexpr int WARPS = 4;

    const int ntx = (Wy + 3) >> 2;
    const int nty = (Hy + 3) >> 2;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tidx = blockIdx.x * WARPS + wid;
    if (tidx >= ntx * nty) return;
    const int ty = tidx / ntx;
    const int tx = tidx - ty * ntx;

    const int y0 = ty * 4 + (g >> 2);
    const int x0 = tx * 4 + (g & 3);
    const int g8 = g + 8;
    const int y1 = ty * 4 + (g8 >> 2);
    const int x1 = tx * 4 + (g8 & 3);

    const int cy0 = min(y0, Hy - 1), cx0 = min(x0, Wy - 1);
    const int cy1 = min(y1, Hy - 1), cx1 = min(x1, Wy - 1);
    const size_t p0 = (size_t(cy0) * Wy + cx0) * C_LOW;
    const size_t p1 = (size_t(cy1) * Wy + cx1) * C_LOW;

    uint32_t a_reg[KB_IN][4];
    #pragma unroll
    for (int kb = 0; kb < KB_IN; ++kb) {
        const int off0 = kb * 32 + t * 4;
        const int off1 = off0 + 16;
        a_reg[kb][0] = *reinterpret_cast<const uint32_t*>(&y_in[p0 + off0]);
        a_reg[kb][1] = *reinterpret_cast<const uint32_t*>(&y_in[p1 + off0]);
        a_reg[kb][2] = *reinterpret_cast<const uint32_t*>(&y_in[p0 + off1]);
        a_reg[kb][3] = *reinterpret_cast<const uint32_t*>(&y_in[p1 + off1]);
    }

    // 4 subpixels: sp = 0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int dy = sp >> 1, dx = sp & 1;
        const int oy0 = 2 * y0 + dy, ox0 = 2 * x0 + dx;
        const int oy1 = 2 * y1 + dy, ox1 = 2 * x1 + dx;
        const bool v0 = (oy0 < H && ox0 < W);
        const bool v1 = (oy1 < H && ox1 < W);
        const uint2* we_sp = We + size_t(sp) * NT * KB_IN * 32;
        const float* be_sp = be + size_t(sp) * C;
        const uint32_t* beh_sp = be_h2 + size_t(sp) * (C / 2);

        #pragma unroll
        for (int kb_o = 0; kb_o < C / 32; ++kb_o) {
            uint16_t q0[4], q1[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int nt = 4 * kb_o + n;
                if constexpr (!kFp16Acc) {
                    float d0 = be_sp[nt * 8 + 2 * t + 0];
                    float d1 = be_sp[nt * 8 + 2 * t + 1];
                    float d2 = d0, d3 = d1;
                    #pragma unroll
                    for (int kb = 0; kb < KB_IN; ++kb) {
                        uint2 b = we_sp[(nt * KB_IN + kb) * 32 + lane];
                        mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, d0, d1, d2, d3);
                    }
                    q0[n] = cvt_f32x2_to_e4m3x2(d0, d1);
                    q1[n] = cvt_f32x2_to_e4m3x2(d2, d3);
                } else {
                    uint32_t h0 = beh_sp[nt * 4 + t];
                    uint32_t h1 = h0;
                    #pragma unroll
                    for (int kb = 0; kb < KB_IN; ++kb) {
                        uint2 b = we_sp[(nt * KB_IN + kb) * 32 + lane];
                        mma_m16n8k32_f16_e4m3(h0, h1, a_reg[kb][0], a_reg[kb][1], a_reg[kb][2], a_reg[kb][3], b.x, b.y, h0, h1);
                    }
                    q0[n] = cvt_f16x2_to_e4m3x2(h0);
                    q1[n] = cvt_f16x2_to_e4m3x2(h1);
                }
            }
            const int off0 = kb_o * 32 + t * 4;
            const int off1 = off0 + 16;
            if (v0) {
                const size_t ob0 = (size_t(oy0) * W + ox0) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob0 + off0]) = uint32_t(q0[0]) | (uint32_t(q0[1]) << 16);
                *reinterpret_cast<uint32_t*>(&e_out[ob0 + off1]) = uint32_t(q0[2]) | (uint32_t(q0[3]) << 16);
            }
            if (v1) {
                const size_t ob1 = (size_t(oy1) * W + ox1) * C;
                *reinterpret_cast<uint32_t*>(&e_out[ob1 + off0]) = uint32_t(q1[0]) | (uint32_t(q1[1]) << 16);
                *reinterpret_cast<uint32_t*>(&e_out[ob1 + off1]) = uint32_t(q1[2]) | (uint32_t(q1[3]) << 16);
            }
        }
    }
}

template <int C, int HEADS, int MLP, bool HAS_SKIP, bool kFp16Acc, bool kFastGelu, bool kQ7Exact = false>
inline void launch_swin_block(
    const uint8_t* d_in, const uint8_t* d_skip, uint8_t* d_out,
    int H, int W, int ox, int oy, const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    int nwx = (W + ox + 3) / 4;
    int nwy = (H + oy + 3) / 4;
    int blocks = (nwx * nwy + 3) / 4;
    swin_block_kernel<C, HEADS, MLP, HAS_SKIP, kFp16Acc, kFastGelu, kQ7Exact><<<blocks, 128, 0, stream>>>(
        d_in, d_skip, d_out, H, W, ox, oy, nwx, nwy, make_swin_params(g));
}

template <int C, int C_OUT, bool kFp16Acc, bool kClampMerge = false>
inline void launch_patch_merge(
    const uint8_t* d_in, uint8_t* d_out, int H, int W,
    const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    int ntx = ((W >> 1) + 3) / 4;
    int nty = ((H >> 1) + 3) / 4;
    int blocks = (ntx * nty + 3) / 4;
    patch_merge_kernel<C, C_OUT, kFp16Acc, kClampMerge><<<blocks, 128, 0, stream>>>(
        d_in, d_out, H, W, g.d_Wm, g.d_bm, g.d_bm_h2);
}

template <int C_LOW, int C, bool kFp16Acc>
inline void launch_expand(
    const uint8_t* d_in, uint8_t* d_out, int Hy, int Wy, int H, int W,
    const PackedSwinStageGPU& g, cudaStream_t stream = 0)
{
    int ntx = (Wy + 3) / 4;
    int nty = (Hy + 3) / 4;
    int blocks = (ntx * nty + 3) / 4;
    expand_kernel<C_LOW, C, kFp16Acc><<<blocks, 128, 0, stream>>>(
        d_in, d_out, Hy, Wy, H, W, g.d_We, g.d_be, g.d_be_h2);
}

} // namespace bpm
