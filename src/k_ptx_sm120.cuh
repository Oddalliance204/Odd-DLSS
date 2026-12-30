#pragma once
// Blackwell SM 12.0 PTX intrinsics for Model K (FP16 / FP8 Tensor Core MMA, movmatrix, SFU exp2, texmode_independent).
#include <cuda_fp16.h>
#include <cstdint>

namespace bpk {

// SM 12.0 texmode_independent 2-handle (TIC, TSC) 2D texture fetch matching NvAPI_D3D12_GetCudaTextureObject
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

// SM 12.0 texmode_independent 2D uint2 texture fetch (R32G32_UINT, POINT+CLAMP -> 2D Morton + DCC, zero F2FP!)
__device__ __forceinline__ uint2 d3d_tex2d_u32x2(uint32_t h_nvapi, float u, float v) {
    uint64_t tic = uint64_t(h_nvapi & 0xFFFFFu);
    uint64_t tsc = uint64_t(h_nvapi >> 20);
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "tex.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, %5, {%6, %7}];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "l"(tic), "l"(tsc), "f"(u), "f"(v));
    (void)r2; (void)r3;
    return make_uint2(r0, r1);
}

// SM 12.0 texmode_independent 2D Gather4 Red (tld4.r.2d): returns (0,1), (1,1), (1,0), (0,0) in (x,y,z,w)!
__device__ __forceinline__ float4 d3d_tld4_r(uint32_t h_nvapi, float u, float v) {
    uint64_t tic = uint64_t(h_nvapi & 0xFFFFFu);
    uint64_t tsc = uint64_t(h_nvapi >> 20);
    float r, g, b, a;
    asm volatile(
        "tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, %5, {%6, %7}];\n"
        : "=f"(r), "=f"(g), "=f"(b), "=f"(a)
        : "l"(tic), "l"(tsc), "f"(u), "f"(v));
    return make_float4(r, g, b, a);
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

// SM 12.0 FP8 E4M3 x FP8 E4M3 -> FP16 accumulate (m16n8k32, 4x FP16-f32 rate!)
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

// Single-instruction SM 12.0 hardware 8x8 FP16 warp register transpose
__device__ __forceinline__ uint32_t movmatrix_m8n8_trans_b16(uint32_t a) {
    uint32_t d;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
    return d;
}

// Single-instruction SM 12.0 hardware warp-wide 16x16 FP16 SMEM -> MMA A-fragment load (replaces 4x LDS.32!)
__device__ __forceinline__ uint4 ldmatrix_x4_b16(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint4 r;
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "r"(addr));
    return r;
}

// Single-instruction SM 12.0 hardware SFU FP16x2 exp2
__device__ __forceinline__ uint32_t ex2_approx_f16x2_u32(uint32_t xi) {
    uint32_t yi;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(yi) : "r"(xi));
    return yi;
}

__device__ __forceinline__ __half2 ex2_approx_f16x2(__half2 x) {
    uint32_t xi = *reinterpret_cast<uint32_t*>(&x);
    uint32_t yi = ex2_approx_f16x2_u32(xi);
    return *reinterpret_cast<__half2*>(&yi);
}

// Fast packed HFMA2 exp2(E) for E <= 0 (ZERO MUFU.EX2 SFU stalls! <0.2% rel error on [-15, 0])
// Caller guarantees E <= 0.0h (e.g. E - Emax).
__device__ __forceinline__ __half2 fast_exp2_neg_f16x2(__half2 E) {
    const uint32_t cM15  = 0xCB80CB80u; // -15.0h
    const uint32_t c1040 = 0x64106410u; // 1040.0h (exp=25, ULP=1.0 -> 1040 + [-15..0] in [1025..1040])
    __half2 e = __hmax2(E, *reinterpret_cast<const __half2*>(&cM15));
    __half2 m = __hadd2(e, *reinterpret_cast<const __half2*>(&c1040));
    __half2 f = __hsub2(e, __hsub2(m, *reinterpret_cast<const __half2*>(&c1040)));
    uint32_t p2n_u = (*reinterpret_cast<uint32_t*>(&m) - 0x64016401u) << 10;
    __half2 p = __hfma2(f, __hfma2(f, __float2half2_rn(0.2402f), __float2half2_rn(0.69315f)), __float2half2_rn(1.0f));
    return __hmul2(*reinterpret_cast<__half2*>(&p2n_u), p);
}

// Fast packed HFMA2 exp2(E) for E in [-15, +14] (e.g. shifted softmax logits g(S)-4.0h in [-18.4, +10.4]!)
__device__ __forceinline__ uint32_t fast_exp2_f16x2_u32(uint32_t e_u32) {
    __half2 E = *reinterpret_cast<__half2*>(&e_u32);
    __half2 r = fast_exp2_neg_f16x2(E); // c1040 + [-15..+14] = [1025..1054] -> (m - 0x6401) in [0..29] -> <<10 exact!
    return *reinterpret_cast<uint32_t*>(&r);
}

// Single-instruction e4m3x2 -> f16x2
__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e2) {
    uint32_t res;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(e2));
    return res;
}

// Single-instruction f16x2 -> e4m3x2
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

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t add_h2(uint32_t a, uint32_t b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hb = *reinterpret_cast<__half2*>(&b);
    __half2 hr = __hadd2(ha, hb);
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t mul_h2(uint32_t a, uint32_t b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hb = *reinterpret_cast<__half2*>(&b);
    __half2 hr = __hmul2(ha, hb);
    return *reinterpret_cast<uint32_t*>(&hr);
}

__device__ __forceinline__ uint32_t max_h2(uint32_t a, uint32_t b) {
    __half2 ha = *reinterpret_cast<__half2*>(&a);
    __half2 hb = *reinterpret_cast<__half2*>(&b);
    __half2 hr = __hmax2(ha, hb);
    return *reinterpret_cast<uint32_t*>(&hr);
}

// Exact Model K activation (spec 40):
//   t = clamp(x, -2, 2); p = 0x3698 - 0x2D30 * |t|; q = 0.5 + t * p; act = x * q
__device__ __forceinline__ uint32_t act_k_h2(uint32_t h_u32) {
    __half2 h = *reinterpret_cast<__half2*>(&h_u32);
    const uint32_t cM2 = 0xC000C000u; // -2.0
    const uint32_t cP2 = 0x40004000u; // +2.0
    const uint32_t cA  = 0x36983698u; // +0.412109375
    const uint32_t cNB = 0xAD30AD30u; // -0.0810546875
    const uint32_t cH  = 0x38003800u; // +0.5
    __half2 y  = __hmin2(__hmax2(h, *reinterpret_cast<const __half2*>(&cM2)),
                                    *reinterpret_cast<const __half2*>(&cP2));
    __half2 ay = __habs2(y);
    __half2 p  = __hfma2(*reinterpret_cast<const __half2*>(&cNB), ay, *reinterpret_cast<const __half2*>(&cA));
    __half2 q  = __hfma2(y, p, *reinterpret_cast<const __half2*>(&cH));
    __half2 g  = __hmul2(h, q);
    return *reinterpret_cast<uint32_t*>(&g);
}

// Model K softmax polynomial g(S) in FP16x2 (spec 41):
//   u = clamp(S, -21.640625, +21.640625)
//   g = u * (1 - 0.0007119178771972656 * u * u)
__device__ __forceinline__ uint32_t softmax_g_k_h2(uint32_t s_u32) {
    __half2 s = *reinterpret_cast<__half2*>(&s_u32);
    const uint32_t cNC = 0xCD69CD69u; // -21.640625 (0x4D69 = +21.640625)
    const uint32_t cPC = 0x4D694D69u; // +21.640625
    const uint32_t cNK = 0x91D591D5u; // -0.0007119178771972656 (0x11D5 = +0.0007119178771972656)
    const uint32_t c1  = 0x3C003C00u; // +1.0
    __half2 u  = __hmin2(__hmax2(s, *reinterpret_cast<const __half2*>(&cNC)),
                                    *reinterpret_cast<const __half2*>(&cPC));
    __half2 u2 = __hmul2(u, u);
    __half2 o  = __hfma2(*reinterpret_cast<const __half2*>(&cNK), u2, *reinterpret_cast<const __half2*>(&c1));
    __half2 g  = __hmul2(u, o);
    return *reinterpret_cast<uint32_t*>(&g);
}

} // namespace bpk
