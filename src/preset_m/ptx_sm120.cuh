#pragma once
// Blackwell SM 12.0 PTX intrinsics for FP8 (E4M3FN) and FP16 Tensor Core MMA + fast conversions.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace bpm {

// PTX: cvt.rn.satfinite.e4m3x2.f32 d, a, b -> high byte = a, low byte = b.
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(res) : "f"(hi), "f"(lo));
    return res;
}

__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    uint16_t lo = cvt_f32x2_to_e4m3x2(v0, v1);
    uint16_t hi = cvt_f32x2_to_e4m3x2(v2, v3);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Single-instruction f16x2 -> e4m3x2 (SM 8.9 / SM 12.0)
__device__ __forceinline__ uint16_t cvt_f16x2_to_e4m3x2(uint32_t h2) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(res) : "r"(h2));
    return res;
}

__device__ __forceinline__ uint32_t cvt_f16x4_to_e4m3x4(uint32_t h2_lo, uint32_t h2_hi) {
    uint16_t lo = cvt_f16x2_to_e4m3x2(h2_lo);
    uint16_t hi = cvt_f16x2_to_e4m3x2(h2_hi);
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Single-instruction e4m3x2 -> f16x2 (exact, since E4M3FN is a strict subset of IEEE FP16!)
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e2) {
    uint32_t res;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(e2));
    return res;
}

// Convert 4 packed E4M3FN bytes -> 4 floats via hardware e4m3x2 -> f16x2 -> float2
__device__ __forceinline__ void unpack_e4m3x4_to_f32x4(uint32_t packed, float& f0, float& f1, float& f2, float& f3) {
    uint32_t hlo = cvt_e4m3x2_to_f16x2(uint16_t(packed & 0xFFFFu));
    uint32_t hhi = cvt_e4m3x2_to_f16x2(uint16_t(packed >> 16));
    __half2 hh0 = *reinterpret_cast<__half2*>(&hlo);
    __half2 hh1 = *reinterpret_cast<__half2*>(&hhi);
    f0 = __low2float(hh0);
    f1 = __high2float(hh0);
    f2 = __low2float(hh1);
    f3 = __high2float(hh1);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void unpack_f16x2_to_f32x2(uint32_t h2, float& lo, float& hi) {
    __half2 h = *reinterpret_cast<__half2*>(&h2);
    lo = __low2float(h);
    hi = __high2float(h);
}

// Packed f16x2 add
__device__ __forceinline__ uint32_t add_f16x2(uint32_t a, uint32_t b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hb = *reinterpret_cast<__half2*>(&b);
    __half2 hr = __hadd2(ha, hb);
    return *reinterpret_cast<uint32_t*>(&hr);
}

// SM 12.0 FP8 E4M3 x FP8 E4M3 -> FP32 accumulate (m16n8k32, A row-major, B col-major)
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// SM 12.0 FP8 E4M3 x FP8 E4M3 -> FP16 accumulate (m16n8k32, 2x GeForce Blackwell Tensor Core rate!)
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}

// SM 12.0 FP16 x FP16 -> FP32 accumulate (m16n8k16, A row-major, B col-major)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// SM 12.0 FP16 x FP16 -> FP16 accumulate (m16n8k16, 2x GeForce Blackwell Tensor Core rate!)
__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1));
}

// Fast exact-or-sigmoid GELU for Swin MLP
__device__ __forceinline__ float gelu_exact_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

// WrongGPU's fitted sigmoid GELU (0.8% 1-step FP8 diff vs exact, fast SFU exp2)
__device__ __forceinline__ float gelu_fast_f32(float x) {
    // x / (1 + exp(-x * (1.5998958857 + 0.0695159444 * x * x)))
    float z = x * fmaf(0.06951594437094213f, x * x, 1.59989588569617f);
    // exp(-z) = exp2(-z * log2(e))
    float e = __expf(-z);
    return x * __frcp_rn(1.0f + e);
}

// Packed FP16 polynomial GELU (matches clean/reference/swin.py gelu_poly16, zero transcendentals!)
__device__ __forceinline__ uint32_t gelu_poly16_h2(uint32_t x_h2) {
    __half2 x = *reinterpret_cast<__half2*>(&x_h2);
    const __half2 h_third = __float2half2_rn(0.33333334f);
    const __half2 h_m1 = __float2half2_rn(-1.0f);
    const __half2 h_p1 = __float2half2_rn(1.0f);
    __half2 u = __hmul2(x, h_third);
    u = __hmin2(__hmax2(u, h_m1), h_p1);
    __half2 t = __hmul2(u, u);
    __half2 p = __hfma2(t, __float2half2_rn(0.20285f), __float2half2_rn(-0.69135f));
    p = __hfma2(t, p, __float2half2_rn(1.0131f));
    p = __hfma2(t, p, __float2half2_rn(-0.8731f));
    p = __hfma2(t, p, __float2half2_rn(0.5985f));
    __half2 phi_half = __hfma2(u, p, __float2half2_rn(0.25f));
    __half2 xc = __hmin2(x, __float2half2_rn(448.0f));
    __half2 y = __hmul2(__hadd2(xc, xc), phi_half);
    return *reinterpret_cast<uint32_t*>(&y);
}

// Exact NVIDIA DLSS 4.5 Preset M ("q7") FP16x2 GELU (zero transcendentals, 6 FP16x2 ops!)
// y = clamp(h, -2, 2); g = h * (0.5 + y * (0x3698 - 0x2D30 * |y|))
__device__ __forceinline__ uint32_t gelu_q7_h2(uint32_t h_u32) {
    __half2 h = *reinterpret_cast<__half2*>(&h_u32);
    const __half2 h_m2 = __float2half2_rn(-2.0f);
    const __half2 h_p2 = __float2half2_rn(2.0f);
    __half2 y = __hmin2(__hmax2(h, h_m2), h_p2);
    __half2 ay = __habs2(y);
    const uint32_t cA_u = 0x36983698u;  // +0.412109375
    const uint32_t cNB_u = 0xAD30AD30u; // -0.0810546875
    const __half2 cA  = *reinterpret_cast<const __half2*>(&cA_u);
    const __half2 cNB = *reinterpret_cast<const __half2*>(&cNB_u);
    __half2 t0 = __hfma2(cNB, ay, cA);
    __half2 t1 = __hfma2(y, t0, __float2half2_rn(0.5f));
    __half2 g  = __hmul2(h, t1);
    return *reinterpret_cast<uint32_t*>(&g);
}

// Exact NVIDIA DLSS 4.5 Preset M ("q7") FP16x2 Softmax exponential (zero max-sub, zero ex2!)
// u = clamp(RN16(s * 0x2466), -0x3873, +0x3873)
// t = FMA16(u, -u, 0x3B6B); p = FMA16(u, t, 0x3D80); e = (bits(p) & 0x03FF) << 5
__device__ __forceinline__ uint32_t softmax_q7_exp_h2(uint32_t s_u32) {
    __half2 s = *reinterpret_cast<__half2*>(&s_u32);
    const uint32_t cS_u = 0x24662466u; // 0.017181396484375
    const uint32_t cC_u = 0x38733873u; // 0.55615234375
    const uint32_t cN_u = 0xB873B873u; // -0.55615234375
    const uint32_t cT_u = 0x3B6B3B6Bu; // 0.92724609375
    const uint32_t cP_u = 0x3D803D80u; // 1.375
    const __half2 cS = *reinterpret_cast<const __half2*>(&cS_u);
    const __half2 cC = *reinterpret_cast<const __half2*>(&cC_u);
    const __half2 cN = *reinterpret_cast<const __half2*>(&cN_u);
    const __half2 cT = *reinterpret_cast<const __half2*>(&cT_u);
    const __half2 cP = *reinterpret_cast<const __half2*>(&cP_u);
    __half2 u = __hmul2(s, cS);
    u = __hmin2(__hmax2(u, cN), cC);
    __half2 t = __hfma2(u, __hneg2(u), cT);
    __half2 p = __hfma2(u, t, cP);
    uint32_t pb = *reinterpret_cast<uint32_t*>(&p);
    return (pb & 0x03FF03FFu) << 5;
}

// Single-instruction SM 12.0 hardware SFU FP16 / FP16x2 exp2
__device__ __forceinline__ __half ex2_approx_f16(__half x) {
    uint16_t xi = __half_as_ushort(x);
    uint16_t yi;
    asm("ex2.approx.f16 %0, %1;" : "=h"(yi) : "h"(xi));
    return __ushort_as_half(yi);
}

__device__ __forceinline__ __half2 ex2_approx_f16x2(__half2 x) {
    uint32_t xi = *reinterpret_cast<uint32_t*>(&x);
    uint32_t yi;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(yi) : "r"(xi));
    return *reinterpret_cast<__half2*>(&yi);
}

// Single-instruction SM 12.0 hardware 8x8 FP16/BF16 warp register transpose
__device__ __forceinline__ uint32_t movmatrix_m8n8_trans_b16(uint32_t a) {
    uint32_t d;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
    return d;
}

} // namespace bpm
