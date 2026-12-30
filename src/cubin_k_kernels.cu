// Blackwell SM 12.0 Pure-CUDA Preset K CUBIN Kernels (NVAPI Native D3D12 / D3D11 Path).
// Compiled to PTX -> patched with `.target sm_120, texmode_independent` -> ptxas -arch=sm_120.
// Supports both BPK_F16_ACC=0 (exact FP32-accumulating Tensor Core MMA) and BPK_F16_ACC=1 (2x rate FP16-acc MMA).

#include "k_cubin_args.h"
#include "k_ptx_sm120.cuh"

#include <cuda_fp16.h>
#include <cstdint>

#ifndef BPK_F16_ACC
#define BPK_F16_ACC 0
#endif
#ifndef BPK_FP8
#define BPK_FP8 0
#endif
#ifndef BPK_L_CATMULL8
#define BPK_L_CATMULL8 0
#endif
#ifndef BPK_FAST_IN_1TAP
#define BPK_FAST_IN_1TAP 0
#endif
#ifndef BPK_FAST_OUT_2X2
#define BPK_FAST_OUT_2X2 0
#endif
#ifndef BPK_USE_SM_T
#define BPK_USE_SM_T 1
#endif
#ifndef BPK_SHAPED_EXP_MODE
#define BPK_SHAPED_EXP_MODE 2
#endif
#ifndef BPK_L_QUAD_TEX
#define BPK_L_QUAD_TEX 0
#endif
#ifndef BPK_OUT_MIN_CTA
#define BPK_OUT_MIN_CTA 8
#endif
#ifndef BPK_FAST_OUT_MODE
#define BPK_FAST_OUT_MODE 16
#endif
#ifndef BPK_CR5_LAM
#define BPK_CR5_LAM 1.62f
#endif
#ifndef BPK_CTAP_LAM
#define BPK_CTAP_LAM 1.68f
#endif
#ifndef BPK_SHAPED_WIDEN
#define BPK_SHAPED_WIDEN 0.55f
#endif

namespace bpk_dev {

using namespace bpk;

// =============================================================================
// 1. Common Math, Rounding & D3D12 Texture/Surface Helpers
// =============================================================================
__device__ __forceinline__ float bits_to_f32(uint32_t u) { return __uint_as_float(u); }

// Round half away from zero (spec 42 R)
__device__ __forceinline__ float round_half_away(float x) {
    return copysignf(truncf(fabsf(x) + 0.5f), x);
}

__device__ __forceinline__ int k_tap(int i, int d, int base, int n) {
    int t = i + d;
    return (t > 0) ? (base + min(t, n - 1)) : base;
}

__device__ __forceinline__ int k_mtap(int i, int d, int base, int n) {
    int t = i + d;
    return (t > 0) ? (base + min(t, n - 1)) : base;
}

__device__ __forceinline__ int k_clampi(int i, int n) {
    return max(0, min(i, n - 1));
}

__device__ __forceinline__ int k_mirror(int p, int n) {
    if (n <= 1) return 0;
    if (p < 0) p = -p;
    if (p >= n) p = 2 * (n - 1) - p;
    if (p < 0) p = -p;
    if (p >= n) p = 2 * (n - 1) - p;
    return max(0, min(p, n - 1));
}

__device__ __forceinline__ int k_floor2(int a) {
    return (a >= 0) ? (a >> 1) : -((1 - a) >> 1);
}

__device__ __forceinline__ float4 read_tex_pt(uint32_t h_tex, int gx, int gy, float inv_w, float inv_h) {
    return d3d_tex2d(h_tex, (float(gx) + 0.5f) * inv_w, (float(gy) + 0.5f) * inv_h);
}

__device__ __forceinline__ void k_ycocg(float R, float G, float B, float& Y, float& Co, float& Cg) {
    Y  = (0.25f * R + 0.5f * G) + 0.25f * B;
    Co = 0.5f * R - 0.5f * B;
    Cg = (0.5f * G - 0.25f * R) - 0.25f * B;
}

__device__ __forceinline__ float k_luma_fma(float R, float G, float B) {
    return fmaf(B, 0.25f, fmaf(R, 0.25f, 0.5f * G));
}

__device__ __forceinline__ float rcp_fast_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __noinline__ float k_decode_slow(float t) {
    const float dec_c = bits_to_f32(0x3C4FAE29u); // 0.012676
    const float log2e = bits_to_f32(0x3FB8AA3Bu);
    float e = ((t + dec_c) * 9.0f) * log2e;
    return (exp2f(e) - 1.0f) * rcp_fast_f32(9.0f * t);
}

__device__ __forceinline__ float k_decode(float t) {
    const float dec_t = bits_to_f32(0x3F7FBE88u); // 0.999
    if (t < dec_t) return rcp_fast_f32(1.0f - t);
    return k_decode_slow(t);
}

__device__ __noinline__ float k_encode_slow(float Y) {
    const float dec_c = bits_to_f32(0x3C4FAE29u);
    return (logf(fmaf(Y, 9.0f, 1.0f)) * (1.0f / 9.0f) - dec_c) * rcp_fast_f32(Y);
}

__device__ __forceinline__ float k_encode(float Y) {
    if (Y < 1000.0f) return rcp_fast_f32(Y + 1.0f);
    return k_encode_slow(Y);
}

__device__ __noinline__ float k_reexpose_slow(float e, float rho) {
    float lin = rho * (e * k_decode(e));
    return lin * k_encode(lin);
}

__device__ __forceinline__ float k_phi(float Y, bool hdr) {
    if (hdr) {
        float Yp = fmaxf(Y, 0.0f);
        return (__log2f(fmaf(Yp, 12.0f, 1.0f)) * bits_to_f32(0x3F317218u)) * rcp_fast_f32(Yp + bits_to_f32(0x358637BDu));
    }
    return fmaf(Y, 3.0f, 1.0f);
}

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float k_S(float z) {
    float zp = isnan(z) ? 0.0f : fminf(fmaxf(z, 0.0f), 1.0f);
    if (!(zp > bits_to_f32(0x3B4D2E1Cu))) return bits_to_f32(0x414EB852u) * zp;
    float p = ex2_approx_f32(__log2f(zp) * bits_to_f32(0x3ED55555u));
    return fmaf(p, bits_to_f32(0x3F870A3Du), bits_to_f32(0xBD6147AEu));
}

__device__ __forceinline__ float k_T(float z) {
    return z * fmaxf(rcp_fast_f32(z + 1.0f), bits_to_f32(0x38D1B717u));
}

__device__ __forceinline__ float k_L(float Y, bool hdr) {
    return hdr ? Y : (Y / fmaxf(1.0f - Y, bits_to_f32(0x3E4CCCCDu)));
}

__device__ __forceinline__ float lin_to_srgb(float c) {
    c = fmaxf(c, 0.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * __powf(c, 1.0f / 2.4f) - 0.055f);
}

__device__ __forceinline__ uint32_t pack_f11(float v) {
    v = (v > 0.0f) ? fminf(v, 65024.0f) : 0.0f;
    uint32_t u = __float_as_uint(v);
    int e = int((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        int sh = 18 - e;
        return (e < -6) ? 0u : (((m | 0x800000u) + (1u << (sh - 1))) >> sh);
    }
    uint32_t r = (uint32_t(e) << 6) + ((m + 0x10000u) >> 17);
    return min(r, 0x7BFu);
}

__device__ __forceinline__ uint32_t pack_f10(float v) {
    v = (v > 0.0f) ? fminf(v, 64512.0f) : 0.0f;
    uint32_t u = __float_as_uint(v);
    int e = int((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        int sh = 19 - e;
        return (e < -5) ? 0u : (((m | 0x800000u) + (1u << (sh - 1))) >> sh);
    }
    uint32_t r = (uint32_t(e) << 5) + ((m + 0x20000u) >> 18);
    return min(r, 0x3DFu);
}

__device__ __forceinline__ void k_nearest_depth(
    uint32_t h_dep, int zbx, int zby, int rw, int rh, float inv_dw, float inv_dh,
    bool inv_depth, int ix, int iy, int& odx, int& ody)
{
    auto rd_z = [&](int dx, int dy) -> float {
        return read_tex_pt(h_dep, k_tap(ix, dx, zbx, rw), k_tap(iy, dy, zby, rh), inv_dw, inv_dh).x;
    };
    float c = rd_z(0, 0), a = rd_z(-1, -1), b = rd_z(1, -1), d = rd_z(-1, 1), e = rd_z(1, 1);
    const float k = bits_to_f32(0x3A83126Fu);
    bool edge;
    if (inv_depth) edge = (c < 0.5f * (a + e) - k * c) || (c < 0.5f * (b + d) - k * c);
    else           edge = (c > fmaf(c, k, 0.5f * (a + e))) || (c > fmaf(c, k, 0.5f * (b + d)));
    int bx = 0, by = 0;
    if (edge) {
        float best = c;
        const float v[4] = {a, b, d, e};
        const int ox[4] = {-1, 1, -1, 1}, oy[4] = {-1, -1, 1, 1};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            bool nearer = inv_depth ? (v[q] > best) : (v[q] < best);
            if (nearer) { best = v[q]; bx = ox[q]; by = oy[q]; }
        }
    }
    odx = bx; ody = by;
}

__device__ __forceinline__ float sanitize_hdr_ch(float c) {
    return isfinite(c) ? fminf(fmaxf(c, 0.0f), 65504.0f) : 0.0f;
}

__device__ __forceinline__ void store_ctap_raw(
    float4 c, float kappa, bool hdr, int rx, int ry, int rw, uint2* ctap, __half* ctapT, uint32_t s_ctap)
{
    float R = sanitize_hdr_ch(c.x);
    float G = sanitize_hdr_ch(c.y);
    float B = sanitize_hdr_ch(c.z);
    float Y, Co, Cg;
    k_ycocg(R, G, B, Y, Co, Cg);
    uint32_t p0, p1;
    if (hdr) {
        float kY = kappa * Y;
        float e = k_encode(kY);
        p0 = pack_f32x2_to_f16x2(kY * e, (kappa * Co) * e);
        p1 = pack_f32x2_to_f16x2((kappa * Cg) * e, c.w);
    } else {
        p0 = pack_f32x2_to_f16x2(kappa * Y, kappa * Co);
        p1 = pack_f32x2_to_f16x2(kappa * Cg, c.w);
    }
    int id = ry * rw + rx;
    if (s_ctap) {
        ushort4 u{ uint16_t(p0 & 0xFFFFu), uint16_t(p0 >> 16), uint16_t(p1 & 0xFFFFu), uint16_t(p1 >> 16) };
        surf2Dwrite(u, (cudaSurfaceObject_t)s_ctap, rx * 8, ry);
    } else {
        ctap[id] = make_uint2(p0, p1);
    }
    ctapT[id] = __ushort_as_half(uint16_t(p0 & 0xFFFFu));
}

// =============================================================================
// 2. Tensor Core Accumulator Abstraction (FP32 exact vs FP16 2x rate)
// =============================================================================
template <bool F16>
struct TileAcc;

template <>
struct TileAcc<false> {
    float r0, r1, r2, r3, r4, r5, r6, r7; // 2 adjacent N=8 tiles (16x16 total)

    __device__ __forceinline__ void zero() {
        r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 0.0f;
    }
    __device__ __forceinline__ void load_bias(uint32_t b_lo, uint32_t b_hi) {
        float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&b_lo));
        float2 fh = __half22float2(*reinterpret_cast<const __half2*>(&b_hi));
        r0 = fl.x; r1 = fl.y; r2 = fl.x; r3 = fl.y;
        r4 = fh.x; r5 = fh.y; r6 = fh.x; r7 = fh.y;
    }
    __device__ __forceinline__ void load_mat(uint4 m) {
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&m.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&m.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&m.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&m.w));
        r0 = f0.x; r1 = f0.y; r2 = f1.x; r3 = f1.y;
        r4 = f2.x; r5 = f2.y; r6 = f3.x; r7 = f3.y;
    }
    __device__ __forceinline__ void mma(uint4 a, uint4 b) {
        mma_m16n8k16_f32_f16(r0, r1, r2, r3, a.x, a.y, a.z, a.w, b.x, b.y, r0, r1, r2, r3);
        mma_m16n8k16_f32_f16(r4, r5, r6, r7, a.x, a.y, a.z, a.w, b.z, b.w, r4, r5, r6, r7);
    }
    __device__ __forceinline__ void mma_half(uint4 a, uint2 b0, uint2 b1) {
        mma_m16n8k16_f32_f16(r0, r1, r2, r3, a.x, a.y, a.z, a.w, b0.x, b0.y, r0, r1, r2, r3);
        mma_m16n8k16_f32_f16(r4, r5, r6, r7, a.x, a.y, a.z, a.w, b1.x, b1.y, r4, r5, r6, r7);
    }
    __device__ __forceinline__ uint4 to_h2() const {
        return make_uint4(
            pack_f32x2_to_f16x2(r0, r1),
            pack_f32x2_to_f16x2(r2, r3),
            pack_f32x2_to_f16x2(r4, r5),
            pack_f32x2_to_f16x2(r6, r7));
    }
};

template <>
struct TileAcc<true> {
    uint32_t d0, d1, d2, d3; // 4 packed half2 regs = 8 FP16 values!

    __device__ __forceinline__ void zero() { d0 = d1 = d2 = d3 = 0u; }
    __device__ __forceinline__ void load_bias(uint32_t b_lo, uint32_t b_hi) {
        d0 = b_lo; d1 = b_lo; d2 = b_hi; d3 = b_hi;
    }
    __device__ __forceinline__ void load_mat(uint4 m) {
        d0 = m.x; d1 = m.y; d2 = m.z; d3 = m.w;
    }
    __device__ __forceinline__ void mma(uint4 a, uint4 b) {
        mma_m16n8k16_f16_f16(d0, d1, a.x, a.y, a.z, a.w, b.x, b.y, d0, d1);
        mma_m16n8k16_f16_f16(d2, d3, a.x, a.y, a.z, a.w, b.z, b.w, d2, d3);
    }
    __device__ __forceinline__ void mma_half(uint4 a, uint2 b0, uint2 b1) {
        mma_m16n8k16_f16_f16(d0, d1, a.x, a.y, a.z, a.w, b0.x, b0.y, d0, d1);
        mma_m16n8k16_f16_f16(d2, d3, a.x, a.y, a.z, a.w, b1.x, b1.y, d2, d3);
    }
    __device__ __forceinline__ void mma_fp8(uint4 a, uint4 b) {
        mma_m16n8k32_f16_e4m3(d0, d1, a.x, a.y, a.z, a.w, b.x, b.y, d0, d1);
        mma_m16n8k32_f16_e4m3(d2, d3, a.x, a.y, a.z, a.w, b.z, b.w, d2, d3);
    }
    __device__ __forceinline__ uint4 to_h2() const {
        return make_uint4(d0, d1, d2, d3);
    }
};

__device__ __forceinline__ uint4 pack_2tiles_to_fp8(uint4 t0, uint4 t1) {
    return make_uint4(
        cvt_f16x4_to_e4m3x4(t0.x, t0.z),
        cvt_f16x4_to_e4m3x4(t0.y, t0.w),
        cvt_f16x4_to_e4m3x4(t1.x, t1.z),
        cvt_f16x4_to_e4m3x4(t1.y, t1.w));
}

// Store 16x16 FP16 V tile (nc in {0,1}) into sm_V[w][32][4] in perm16 token order for FP8 mma_m16n8k32!
__device__ __forceinline__ void store_v_tile_fp8(uint32_t (&sm_V)[4][32][4], int w, int nc, uint4 vv, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int pair = g >> 1, odd = g & 1;
    uint32_t e0 = cvt_f16x4_to_e4m3x4(vv.x, vv.z);
    uint32_t e1 = cvt_f16x4_to_e4m3x4(vv.y, vv.w);
    uint32_t e0p = __shfl_xor_sync(0xFFFFFFFFu, e0, 4);
    uint32_t e1p = __shfl_xor_sync(0xFFFFFFFFu, e1, 4);
    uint32_t a0 = odd ? e0p : e0;
    uint32_t a1 = odd ? e0  : e0p;
    uint32_t a2 = odd ? e1p : e1;
    uint32_t a3 = odd ? e1  : e1p;
    uint32_t selA = uint32_t(odd) | (uint32_t(odd + 4) << 4);
    uint32_t selB = uint32_t(odd + 2) | (uint32_t(odd + 6) << 4);
    uint32_t loA = __byte_perm(a0, a1, selA), hiA = __byte_perm(a2, a3, selA);
    uint32_t loB = __byte_perm(a0, a1, selB), hiB = __byte_perm(a2, a3, selB);
    sm_V[w][16 * nc + 2 * t + odd][pair]     = __byte_perm(loA, hiA, 0x5410u);
    sm_V[w][16 * nc + 2 * t + 8 + odd][pair] = __byte_perm(loB, hiB, 0x5410u);
}

__device__ __forceinline__ uint4 load_v_b_fp8(const uint32_t (&sm_V)[4][32][4], int kb, int nc, int g, int t) {
    return make_uint4(
        sm_V[2 * kb + 0][16 * nc + g][t],
        sm_V[2 * kb + 1][16 * nc + g][t],
        sm_V[2 * kb + 0][16 * nc + g + 8][t],
        sm_V[2 * kb + 1][16 * nc + g + 8][t]);
}

__device__ __forceinline__ uint4 scale_tile_h2(uint4 a, uint32_t s_h2) {
    return make_uint4(mul_h2(a.x, s_h2), mul_h2(a.y, s_h2), mul_h2(a.z, s_h2), mul_h2(a.w, s_h2));
}

__device__ __forceinline__ uint4 add_tile_h2(uint4 a, uint4 b) {
    return make_uint4(add_h2(a.x, b.x), add_h2(a.y, b.y), add_h2(a.z, b.z), add_h2(a.w, b.w));
}

__device__ __forceinline__ uint4 act_tile_h2(uint4 a) {
    return make_uint4(act_k_h2(a.x), act_k_h2(a.y), act_k_h2(a.z), act_k_h2(a.w));
}

__device__ __forceinline__ uint4 relu_tile_h2(uint4 a) {
    return make_uint4(max_h2(a.x, 0u), max_h2(a.y, 0u), max_h2(a.z, 0u), max_h2(a.w, 0u));
}

// =============================================================================
// 3. Fused SM 12.0 Model K Stage Template (128 threads = 4 warps = 1 8x8 window)
// =============================================================================
enum { KIN_MAP = 0, KIN_EMBED = 1, KIN_EXPAND = 2 };

template <int C, int HEADS, bool FIXED, int IN_MODE, int CIN, int CNEXT, bool HEAD, bool F16_ACC, bool USE_FP8>
__device__ __forceinline__ void bpk_stage_impl(const KStageArgs& a) {
    constexpr int KT  = C / 16;
    constexpr int KB  = C / 32;
    constexpr int HT  = 4 * KT;
    constexpr int HB  = 4 * KB; // = 2 * KT
    constexpr int K_STRIDE = C / 2; // uint32_t (half2) per token

    constexpr int SM_X_U32 = (HEAD ? 1280 : ((IN_MODE != KIN_MAP || CNEXT > 0) ? (64 * K_STRIDE) : 1));
    __shared__ alignas(16) uint2    smem_V_f16[USE_FP8 ? 1 : 4][USE_FP8 ? 1 : 4][USE_FP8 ? 1 : 32];
    __shared__ alignas(16) uint32_t smem_V_fp8[USE_FP8 ? 4 : 1][USE_FP8 ? 32 : 1][USE_FP8 ? 4 : 1];
    __shared__ alignas(16) uint2    smem_K_f16[(FIXED || USE_FP8) ? 1 : 8][(FIXED || USE_FP8) ? 1 : 2][(FIXED || USE_FP8) ? 1 : 32];
    __shared__ alignas(16) uint4    smem_K_fp8[(FIXED || !USE_FP8) ? 1 : 4][(FIXED || !USE_FP8) ? 1 : 32];
    __shared__ alignas(16) uint32_t smem_X[SM_X_U32];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;   // warp 0..3
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    const int wa = blockIdx.x;
    const int wb = blockIdx.y;
    if (wa >= a.nwx || wb >= a.nwy) return;
    const int wx0 = 8 * wa - a.ox;
    const int wy0 = 8 * wb - a.oy;

    // This warp's 16 window-local tokens: tok0 = 16*w + g, tok1 = 16*w + g + 8
    const int tok0 = 16 * w + g;
    const int tok1 = tok0 + 8;
    const int tx0  = wx0 + (tok0 & 7), ty0 = wy0 + (tok0 >> 3);
    const int tx1  = wx0 + (tok1 & 7), ty1 = wy0 + (tok1 >> 3);
    const bool in0 = (tx0 >= 0 && tx0 < a.W && ty0 >= 0 && ty0 < a.H);
    const bool in1 = (tx1 >= 0 && tx1 < a.W && ty1 >= 0 && ty1 < a.H);
    const int mx0  = k_mirror(tx0, a.W), my0 = k_mirror(ty0, a.H);
    const int mx1  = k_mirror(tx1, a.W), my1 = k_mirror(ty1, a.H);

    uint4 n_reg[KT]; // holds x initially, then normalized n

    // --- Step 1: Load / Embed / Expand+Skip into n_reg (and smem_X if needed) ---
    constexpr int FP8_STRIDE = C / 4; // uint32_t (4x E4M3) per token when USE_FP8
    if constexpr (IN_MODE == KIN_MAP) {
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        if constexpr (USE_FP8) {
            const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * FP8_STRIDE;
            const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * FP8_STRIDE;
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint32_t v0a = __ldg(&p0[8 * kb + t]),     v0b = __ldg(&p0[8 * kb + 4 + t]);
                uint32_t v1a = __ldg(&p1[8 * kb + t]),     v1b = __ldg(&p1[8 * kb + 4 + t]);
                n_reg[2 * kb + 0] = make_uint4(
                    cvt_e4m3x2_to_f16x2(uint16_t(v0a & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1a & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2(uint16_t(v0a >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1a >> 16)));
                n_reg[2 * kb + 1] = make_uint4(
                    cvt_e4m3x2_to_f16x2(uint16_t(v0b & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1b & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2(uint16_t(v0b >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1b >> 16)));
            }
        } else if constexpr (CNEXT > 0) {
            // Coalesced LDG.128 into smem_X ONCE (reused in Step 4 Residual 1 -> kills 64 strided LDG.32!)
            constexpr int U4_TOK = C / 8;
            const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
            #pragma unroll
            for (int q = tid; q < 64 * U4_TOK; q += 128) {
                int ltok = q / U4_TOK, u4i = q % U4_TOK;
                int smy = k_mirror(wy0 + (ltok >> 3), a.H);
                int smx = k_mirror(wx0 + (ltok & 7), a.W);
                *reinterpret_cast<uint4*>(&smem_X[ltok * K_STRIDE + 4 * u4i]) =
                    __ldg(&xin4[size_t(smy * a.W + smx) * U4_TOK + u4i]);
            }
            __syncthreads();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                n_reg[kt] = ldmatrix_x4_b16(&smem_X[lm_tok * K_STRIDE + 8 * kt + lm_col]);
            }
        } else {
            const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * K_STRIDE;
            const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * K_STRIDE;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                n_reg[kt] = make_uint4(
                    __ldg(&p0[8 * kt + t]),
                    __ldg(&p1[8 * kt + t]),
                    __ldg(&p0[8 * kt + 4 + t]),
                    __ldg(&p1[8 * kt + 4 + t]));
            }
        }
    } else if constexpr (IN_MODE == KIN_EMBED) {
        // e0: CIN = 16 -> C = 32 + ReLU
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * 8;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * 8;
        uint4 x0 = make_uint4(__ldg(&p0[t]), __ldg(&p1[t]), __ldg(&p0[4 + t]), __ldg(&p1[4 + t]));
        const uint4* We = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* be = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            TileAcc<F16_ACC> acc;
            acc.load_bias(__ldg(&be[8 * nt + t]), __ldg(&be[8 * nt + 4 + t]));
            acc.mma(x0, __ldg(&We[nt * 32 + lane]));
            uint4 v = relu_tile_h2(acc.to_h2());
            n_reg[nt] = v;
            smem_X[tok0 * K_STRIDE + 8 * nt + t]     = v.x;
            smem_X[tok1 * K_STRIDE + 8 * nt + t]     = v.y;
            smem_X[tok0 * K_STRIDE + 8 * nt + 4 + t] = v.z;
            smem_X[tok1 * K_STRIDE + 8 * nt + 4 + t] = v.w;
        }
    } else {
        // KIN_EXPAND (d4..d0): 4x4 coarse tokens -> 4 sub-positions (1 warp per sub-position s=0..3!)
        constexpr int CIN_KT = CIN / 16;
        constexpr int CIN_KB = CIN / 32;
        constexpr int CIN_STRIDE = USE_FP8 ? (CIN / 4) : (CIN / 2);
        const int cx0 = k_floor2(wx0);
        const int cy0 = k_floor2(wy0);
        const int c_tok0 = g;      // coarse token 0..7 (my = g>>2, mx = g&3)
        const int c_tok1 = g + 8;  // coarse token 8..15
        const int cmx0 = k_mirror(cx0 + (c_tok0 & 3), a.cw);
        const int cmy0 = k_mirror(cy0 + (c_tok0 >> 2), a.ch);
        const int cmx1 = k_mirror(cx0 + (c_tok1 & 3), a.cw);
        const int cmy1 = k_mirror(cy0 + (c_tok1 >> 2), a.ch);
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* cp0 = x_in + size_t(cmy0 * a.cw + cmx0) * CIN_STRIDE;
        const uint32_t* cp1 = x_in + size_t(cmy1 * a.cw + cmx1) * CIN_STRIDE;

        uint4 c_reg[USE_FP8 ? CIN_KB : CIN_KT];
        if constexpr (USE_FP8) {
            // x_in is ALREADY stored in perm16 FP8 -> zero conversions, direct into mma_fp8!
            #pragma unroll
            for (int kb = 0; kb < CIN_KB; ++kb) {
                c_reg[kb] = make_uint4(
                    __ldg(&cp0[8 * kb + t]),
                    __ldg(&cp1[8 * kb + t]),
                    __ldg(&cp0[8 * kb + 4 + t]),
                    __ldg(&cp1[8 * kb + 4 + t]));
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < CIN_KT; ++kt) {
                c_reg[kt] = make_uint4(
                    __ldg(&cp0[8 * kt + t]),
                    __ldg(&cp1[8 * kt + t]),
                    __ldg(&cp0[8 * kt + 4 + t]),
                    __ldg(&cp1[8 * kt + 4 + t]));
            }
        }

        // Warp w computes sub-position s = w (dy = w >> 1, dx = w & 1) for all 16 coarse tokens!
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0;
        const int ftok1 = wrow1 * 8 + wcol1;
        const int smx0 = k_mirror(wx0 + wcol0, a.W), smy0 = k_mirror(wy0 + wrow0, a.H);
        const int smx1 = k_mirror(wx0 + wcol1, a.W), smy1 = k_mirror(wy0 + wrow1, a.H);
        const uint32_t* skip_ptr = reinterpret_cast<const uint32_t*>(a.x_skip);
        constexpr int SKIP_STRIDE = USE_FP8 ? FP8_STRIDE : K_STRIDE;
        const uint32_t* sp0 = skip_ptr + size_t(smy0 * a.W + smx0) * SKIP_STRIDE;
        const uint32_t* sp1 = skip_ptr + size_t(smy1 * a.W + smx1) * SKIP_STRIDE;

        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = 0; ct < KT; ++ct) {
            const int nt = w * KT + ct;
            TileAcc<F16_ACC> acc;
            acc.load_bias(__ldg(&bx[8 * nt + t]), __ldg(&bx[8 * nt + 4 + t]));
            if constexpr (USE_FP8) {
                #pragma unroll
                for (int kb = 0; kb < CIN_KB; ++kb) {
                    acc.mma_fp8(c_reg[kb], __ldg(&Wx[(nt * CIN_KB + kb) * 32 + lane]));
                }
            } else {
                #pragma unroll
                for (int kt = 0; kt < CIN_KT; ++kt) {
                    acc.mma(c_reg[kt], __ldg(&Wx[(nt * CIN_KT + kt) * 32 + lane]));
                }
            }
            uint4 ev = acc.to_h2();
            uint4 sv;
            if constexpr (USE_FP8) {
                uint32_t v0 = __ldg(&sp0[4 * ct + t]);
                uint32_t v1 = __ldg(&sp1[4 * ct + t]);
                sv = make_uint4(
                    cvt_e4m3x2_to_f16x2(uint16_t(v0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1 & 0xFFFFu)),
                    cvt_e4m3x2_to_f16x2(uint16_t(v0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1 >> 16)));
            } else {
                sv = make_uint4(
                    __ldg(&sp0[8 * ct + t]),
                    __ldg(&sp1[8 * ct + t]),
                    __ldg(&sp0[8 * ct + 4 + t]),
                    __ldg(&sp1[8 * ct + 4 + t]));
            }
            uint4 xv = add_tile_h2(ev, sv);
            smem_X[ftok0 * K_STRIDE + 8 * ct + t]     = xv.x;
            smem_X[ftok1 * K_STRIDE + 8 * ct + t]     = xv.y;
            smem_X[ftok0 * K_STRIDE + 8 * ct + 4 + t] = xv.z;
            smem_X[ftok1 * K_STRIDE + 8 * ct + 4 + t] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            n_reg[kt] = ldmatrix_x4_b16(&smem_X[lm_tok * K_STRIDE + 8 * kt + lm_col]);
        }
    }

    // --- Step 2: RMSNorm (spec 41 step 1) ---
    {
        float s0, s1;
        if constexpr (F16_ACC) {
            __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                __half2 h0 = *reinterpret_cast<__half2*>(&n_reg[kt].x), h1 = *reinterpret_cast<__half2*>(&n_reg[kt].y);
                __half2 h2 = *reinterpret_cast<__half2*>(&n_reg[kt].z), h3 = *reinterpret_cast<__half2*>(&n_reg[kt].w);
                acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
                acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
            }
            float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
            s0 = f0.x + f0.y; s1 = f1.x + f1.y;
        } else {
            s0 = 0.0f; s1 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                __half2 h0 = *reinterpret_cast<__half2*>(&n_reg[kt].x);
                __half2 h1 = *reinterpret_cast<__half2*>(&n_reg[kt].y);
                __half2 h2 = *reinterpret_cast<__half2*>(&n_reg[kt].z);
                __half2 h3 = *reinterpret_cast<__half2*>(&n_reg[kt].w);
                __half2 q0 = __hmul2(h0, h0), q1 = __hmul2(h1, h1);
                __half2 q2 = __hmul2(h2, h2), q3 = __hmul2(h3, h3);
                s0 += __low2float(q0) + __high2float(q0) + __low2float(q2) + __high2float(q2);
                s1 += __low2float(q1) + __high2float(q1) + __low2float(q3) + __high2float(q3);
            }
        }
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        float s0h = __half2float(__float2half_rn(s0));
        float s1h = __half2float(__float2half_rn(s1));
        __half2 r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
        __half2 r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t gl = __ldg(&g1[8 * kt + t]);
            uint32_t gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl);
            __half2 g_hi = *reinterpret_cast<__half2*>(&gh);
            __half2 rg0l = __hmul2(r0, g_lo), rg0h = __hmul2(r0, g_hi);
            __half2 rg1l = __hmul2(r1, g_lo), rg1h = __hmul2(r1, g_hi);
            __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].x), rg0l);
            __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].y), rg1l);
            __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].z), rg0h);
            __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].w), rg1h);
            n_reg[kt] = make_uint4(
                *reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
        }
    }

    // Pack normalized n_reg into FP8 (KB uint4 regs -> HALF the register footprint!)
    uint4 n_fp8[USE_FP8 ? KB : 1];
    if constexpr (USE_FP8) {
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            n_fp8[kb] = pack_2tiles_to_fp8(n_reg[2 * kb + 0], n_reg[2 * kb + 1]);
        }
    }

    // --- Step 3: Multi-Head Token Mixing (Fixed or Softmax) + Streaming Wo ---
    TileAcc<F16_ACC> wo_acc[KT];
    {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            wo_acc[kt].load_bias(__ldg(&bo[8 * kt + t]), __ldg(&bo[8 * kt + 4 + t]));
        }
    }

    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int QKV_K = USE_FP8 ? KB : KT;
    constexpr int HEAD_QKV_TILES = (FIXED ? 1 : 3) * 2 * QKV_K;

    for (int h = 0; h < HEADS; ++h) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 q_reg[2];

        if constexpr (!FIXED) {
            if constexpr (USE_FP8) {
                #pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    TileAcc<F16_ACC> acc; acc.zero();
                    #pragma unroll
                    for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&w_h[(ct * KB + kb) * 32 + lane]));
                    q_reg[ct] = acc.to_h2();
                }
                const uint4* wk = w_h + (2 * QKV_K) * 32;
                uint4 kv[2];
                #pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    TileAcc<true> acc; acc.zero();
                    #pragma unroll
                    for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wk[(ct * KB + kb) * 32 + lane]));
                    kv[ct] = acc.to_h2();
                }
                uint4 kf = pack_2tiles_to_fp8(kv[0], kv[1]);
                smem_K_fp8[w][lane] = make_uint4(kf.x, kf.z, kf.y, kf.w);
            } else {
                // Parallel ct=0,1 Q and K projections: 2x HMMA ILP + 1x n_reg read!
                TileAcc<F16_ACC> qa0, qa1; qa0.zero(); qa1.zero();
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint4 nv = n_reg[kt];
                    qa0.mma(nv, __ldg(&w_h[(0 * KT + kt) * 32 + lane]));
                    qa1.mma(nv, __ldg(&w_h[(1 * KT + kt) * 32 + lane]));
                }
                q_reg[0] = qa0.to_h2(); q_reg[1] = qa1.to_h2();

                const uint4* wk = w_h + (2 * QKV_K) * 32;
                TileAcc<F16_ACC> ka0, ka1; ka0.zero(); ka1.zero();
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint4 nv = n_reg[kt];
                    ka0.mma(nv, __ldg(&wk[(0 * KT + kt) * 32 + lane]));
                    ka1.mma(nv, __ldg(&wk[(1 * KT + kt) * 32 + lane]));
                }
                uint4 kv0 = ka0.to_h2(), kv1 = ka1.to_h2();
                smem_K_f16[2 * w + 0][0][lane] = make_uint2(kv0.x, kv0.z);
                smem_K_f16[2 * w + 1][0][lane] = make_uint2(kv0.y, kv0.w);
                smem_K_f16[2 * w + 0][1][lane] = make_uint2(kv1.x, kv1.z);
                smem_K_f16[2 * w + 1][1][lane] = make_uint2(kv1.y, kv1.w);
            }
        }

        // V_h [16, 32] -> smem_V
        const uint4* wv = FIXED ? w_h : (w_h + (4 * QKV_K) * 32);
        if constexpr (USE_FP8) {
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<F16_ACC> acc; acc.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wv[(ct * KB + kb) * 32 + lane]));
                store_v_tile_fp8(smem_V_fp8, w, ct, acc.to_h2(), lane);
            }
        } else {
            TileAcc<F16_ACC> va0, va1; va0.zero(); va1.zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 nv = n_reg[kt];
                va0.mma(nv, __ldg(&wv[(0 * KT + kt) * 32 + lane]));
                va1.mma(nv, __ldg(&wv[(1 * KT + kt) * 32 + lane]));
            }
            uint4 vv0 = va0.to_h2(), vv1 = va1.to_h2();
            smem_V_f16[w][0][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv0.x), movmatrix_m8n8_trans_b16(vv0.y));
            smem_V_f16[w][1][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv0.z), movmatrix_m8n8_trans_b16(vv0.w));
            smem_V_f16[w][2][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv1.x), movmatrix_m8n8_trans_b16(vv1.y));
            smem_V_f16[w][3][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv1.z), movmatrix_m8n8_trans_b16(vv1.w));
        }

        __syncthreads();

        // Compute Z_h = A_h * V_h
        TileAcc<F16_ACC> z_acc[2];
        z_acc[0].zero(); z_acc[1].zero();

        if constexpr (FIXED) {
            if constexpr (USE_FP8) {
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 A = __ldg(&w_mix[((h * 8 + w * 2 + kb) * 32) + lane]);
                    z_acc[0].mma_fp8(A, load_v_b_fp8(smem_V_fp8, kb, 0, g, t));
                    z_acc[1].mma_fp8(A, load_v_b_fp8(smem_V_fp8, kb, 1, g, t));
                }
            } else {
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    uint4 A = __ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]);
                    z_acc[0].mma_half(A, smem_V_f16[st][0][lane], smem_V_f16[st][1][lane]);
                    z_acc[1].mma_half(A, smem_V_f16[st][2][lane], smem_V_f16[st][3][lane]);
                }
            }
        } else {
            // Softmax attention: S = Q * K^T + B, then g(S), exp2, normalize
            if constexpr (USE_FP8) {
                uint4 q_fp8 = pack_2tiles_to_fp8(q_reg[0], q_reg[1]);
                uint4 wh[4];
                __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
                const uint32_t cM4 = 0xC400C400u; // -4.0h shift -> zero FP16 overflow!
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    TileAcc<true> sc;
                    sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
                    sc.mma_fp8(q_fp8, smem_K_fp8[st][lane]);
                    uint4 s = sc.to_h2();
                    uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
                    uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
                    uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
                    uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
                    wh[st] = make_uint4(w0, w1, w2, w3);
                    sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
                    sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
                }
                float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
                sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
                __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
                const __half2 h64 = __float2half2_rn(64.0f);
                uint4 At[4];
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    __half2 a0 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].x), sc0), h64);
                    __half2 a1 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].y), sc1), h64);
                    __half2 a2 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].z), sc0), h64);
                    __half2 a3 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].w), sc1), h64);
                    At[st] = make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                        *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
                }
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 P_fp8 = pack_2tiles_to_fp8(At[2 * kb], At[2 * kb + 1]);
                    z_acc[0].mma_fp8(P_fp8, load_v_b_fp8(smem_V_fp8, kb, 0, g, t));
                    z_acc[1].mma_fp8(P_fp8, load_v_b_fp8(smem_V_fp8, kb, 1, g, t));
                }
            } else {
                uint4 A_tile[4];
                if constexpr (F16_ACC) {
                    uint4 wh[4];
                    __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
                    const uint32_t cM4 = 0xC400C400u; // -4.0h shift -> zero FP16 overflow!
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        TileAcc<true> sc;
                        sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
                        sc.mma_half(q_reg[0], smem_K_f16[2 * st + 0][0][lane], smem_K_f16[2 * st + 1][0][lane]);
                        sc.mma_half(q_reg[1], smem_K_f16[2 * st + 0][1][lane], smem_K_f16[2 * st + 1][1][lane]);
                        uint4 s = sc.to_h2();
                        uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
                        uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
                        uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
                        uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
                        wh[st] = make_uint4(w0, w1, w2, w3);
                        sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
                        sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
                    }
                    float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                    float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
                    sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                    sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                    __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
                    __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        __half2 a0 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].x), sc0);
                        __half2 a1 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].y), sc1);
                        __half2 a2 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].z), sc0);
                        __half2 a3 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].w), sc1);
                        A_tile[st] = make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                                *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
                    }
                } else {
                    float wf[4][8];
                    float sum0 = 0.0f, sum1 = 0.0f;
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        TileAcc<false> sc;
                        sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
                        sc.mma_half(q_reg[0], smem_K_f16[2 * st + 0][0][lane], smem_K_f16[2 * st + 1][0][lane]);
                        sc.mma_half(q_reg[1], smem_K_f16[2 * st + 0][1][lane], smem_K_f16[2 * st + 1][1][lane]);
                        uint4 s = sc.to_h2();
                        uint32_t g0 = softmax_g_k_h2(s.x), g1 = softmax_g_k_h2(s.y);
                        uint32_t g2 = softmax_g_k_h2(s.z), g3 = softmax_g_k_h2(s.w);
                        float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&g0));
                        float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&g1));
                        float2 f2 = __half22float2(*reinterpret_cast<__half2*>(&g2));
                        float2 f3 = __half22float2(*reinterpret_cast<__half2*>(&g3));
                        wf[st][0] = exp2f(f0.x); wf[st][1] = exp2f(f0.y);
                        wf[st][2] = exp2f(f1.x); wf[st][3] = exp2f(f1.y);
                        wf[st][4] = exp2f(f2.x); wf[st][5] = exp2f(f2.y);
                        wf[st][6] = exp2f(f3.x); wf[st][7] = exp2f(f3.y);
                        sum0 += wf[st][0] + wf[st][1] + wf[st][4] + wf[st][5];
                        sum1 += wf[st][2] + wf[st][3] + wf[st][6] + wf[st][7];
                    }
                    sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                    sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                    float inv0 = 1.0f / sum0, inv1 = 1.0f / sum1;
                    #pragma unroll
                    for (int st = 0; st < 4; ++st) {
                        A_tile[st] = make_uint4(
                            pack_f32x2_to_f16x2(wf[st][0] * inv0, wf[st][1] * inv0),
                            pack_f32x2_to_f16x2(wf[st][2] * inv1, wf[st][3] * inv1),
                            pack_f32x2_to_f16x2(wf[st][4] * inv0, wf[st][5] * inv0),
                            pack_f32x2_to_f16x2(wf[st][6] * inv1, wf[st][7] * inv1));
                    }
                }
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    z_acc[0].mma_half(A_tile[st], smem_V_f16[st][0][lane], smem_V_f16[st][1][lane]);
                    z_acc[1].mma_half(A_tile[st], smem_V_f16[st][2][lane], smem_V_f16[st][3][lane]);
                }
            }
        }

        uint4 z0 = z_acc[0].to_h2();
        uint4 z1 = z_acc[1].to_h2();
        if constexpr (USE_FP8) {
            // Unscale Z: BOTH FIXED M and Softmax P were scaled by 64x (0.015625f = 0x24002400 -> zero E4M3 subnormals!)
            const uint32_t inv_sc = 0x24002400u;
            uint4 z_fp8 = pack_2tiles_to_fp8(scale_tile_h2(z0, inv_sc), scale_tile_h2(z1, inv_sc));
            #pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                wo_acc[nt].mma_fp8(z_fp8, __ldg(&w_wo[(h * KT + nt) * 32 + lane]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                wo_acc[nt].mma(z0, __ldg(&w_wo[((2 * h + 0) * KT + nt) * 32 + lane]));
                wo_acc[nt].mma(z1, __ldg(&w_wo[((2 * h + 1) * KT + nt) * 32 + lane]));
            }
        }

        if (h + 1 < HEADS) __syncthreads();
    }

    // --- Step 4: Residual 1 (x1 = x + Wo*Z + bo) + Scale (a = x1 * g2) ---
    uint4 x1_reg[KT];
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        constexpr int IN_STRIDE = USE_FP8 ? FP8_STRIDE : K_STRIDE;
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * IN_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * IN_STRIDE;
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 x_orig;
            if constexpr (IN_MODE == KIN_MAP && !(!USE_FP8 && CNEXT > 0)) {
                if constexpr (USE_FP8) {
                    uint32_t v0 = __ldg(&p0[4 * kt + t]);
                    uint32_t v1 = __ldg(&p1[4 * kt + t]);
                    x_orig = make_uint4(
                        cvt_e4m3x2_to_f16x2(uint16_t(v0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1 & 0xFFFFu)),
                        cvt_e4m3x2_to_f16x2(uint16_t(v0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1 >> 16)));
                } else {
                    x_orig = make_uint4(
                        __ldg(&p0[8 * kt + t]), __ldg(&p1[8 * kt + t]),
                        __ldg(&p0[8 * kt + 4 + t]), __ldg(&p1[8 * kt + 4 + t]));
                }
            } else {
                x_orig = ldmatrix_x4_b16(&smem_X[lm_tok * K_STRIDE + 8 * kt + lm_col]);
            }
            uint4 x1 = add_tile_h2(x_orig, wo_acc[kt].to_h2());
            x1_reg[kt] = x1;
            uint32_t gl = __ldg(&g2[8 * kt + t]);
            uint32_t gh = __ldg(&g2[8 * kt + 4 + t]);
            n_reg[kt] = make_uint4(mul_h2(x1.x, gl), mul_h2(x1.y, gl), mul_h2(x1.z, gh), mul_h2(x1.w, gh));
        }
        if constexpr (USE_FP8) {
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                n_fp8[kb] = pack_2tiles_to_fp8(n_reg[2 * kb + 0], n_reg[2 * kb + 1]);
            }
        }
    }

    // --- Step 5: MLP (W1 -> act_k_h2 -> W2 + b2, x2 = x1 + mlp_out) ---
    TileAcc<F16_ACC> w2_acc[KT];
    {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            w2_acc[kt].load_bias(__ldg(&b2[8 * kt + t]), __ldg(&b2[8 * kt + 4 + t]));
        }
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    if constexpr (USE_FP8) {
        #pragma unroll 1
        for (int hb = 0; hb < HB; ++hb) {
            const int ht0 = 2 * hb;
            const int ht1 = 2 * hb + 1;
            TileAcc<true> h0, h1;
            h0.load_bias(__ldg(&w_b1[8 * ht0 + t]), __ldg(&w_b1[8 * ht0 + 4 + t]));
            h1.load_bias(__ldg(&w_b1[8 * ht1 + t]), __ldg(&w_b1[8 * ht1 + 4 + t]));
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 nf = n_fp8[kb];
                h0.mma_fp8(nf, __ldg(&w_w1[(ht0 * KB + kb) * 32 + lane]));
                h1.mma_fp8(nf, __ldg(&w_w1[(ht1 * KB + kb) * 32 + lane]));
            }
            uint4 ha0 = act_tile_h2(h0.to_h2());
            uint4 ha1 = act_tile_h2(h1.to_h2());
            uint4 h_fp8 = pack_2tiles_to_fp8(ha0, ha1);
            #pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                w2_acc[nt].mma_fp8(h_fp8, __ldg(&w_w2[(hb * KT + nt) * 32 + lane]));
            }
        }
    } else {
        // 2x Dual-Accumulator MLP: 2 independent HMMA chains in flight per n_reg[kt] -> eliminates 14-cycle HMMA stalls!
        #pragma unroll 1
        for (int hb = 0; hb < HT / 2; ++hb) {
            const int ht0 = 2 * hb;
            const int ht1 = 2 * hb + 1;
            TileAcc<F16_ACC> h0, h1;
            h0.load_bias(__ldg(&w_b1[8 * ht0 + t]), __ldg(&w_b1[8 * ht0 + 4 + t]));
            h1.load_bias(__ldg(&w_b1[8 * ht1 + t]), __ldg(&w_b1[8 * ht1 + 4 + t]));
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 nv = n_reg[kt];
                h0.mma(nv, __ldg(&w_w1[(ht0 * KT + kt) * 32 + lane]));
                h1.mma(nv, __ldg(&w_w1[(ht1 * KT + kt) * 32 + lane]));
            }
            uint4 ha0 = act_tile_h2(h0.to_h2());
            uint4 ha1 = act_tile_h2(h1.to_h2());
            #pragma unroll
            for (int nt = 0; nt < KT; ++nt) {
                w2_acc[nt].mma(ha0, __ldg(&w_w2[(ht0 * KT + nt) * 32 + lane]));
                w2_acc[nt].mma(ha1, __ldg(&w_w2[(ht1 * KT + nt) * 32 + lane]));
            }
        }
    }

    // x2 = x1 + w2_acc
    uint4 x2_reg[KT];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        x2_reg[kt] = add_tile_h2(x1_reg[kt], w2_acc[kt].to_h2());
    }

    // --- Step 6: Store Block Output (Coalesced STG.128 via smem_X for Pure FP16 when smem_X exists!) ---
    if constexpr (!HEAD) {
        if constexpr (USE_FP8) {
            uint32_t* x_blk = reinterpret_cast<uint32_t*>(a.x_block);
            if (in0) {
                uint32_t* dst0 = x_blk + size_t(ty0 * a.W + tx0) * FP8_STRIDE;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) dst0[4 * kt + t] = cvt_f16x4_to_e4m3x4(x2_reg[kt].x, x2_reg[kt].z);
            }
            if (in1) {
                uint32_t* dst1 = x_blk + size_t(ty1 * a.W + tx1) * FP8_STRIDE;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) dst1[4 * kt + t] = cvt_f16x4_to_e4m3x4(x2_reg[kt].y, x2_reg[kt].w);
            }
        } else if constexpr (IN_MODE != KIN_MAP || CNEXT > 0) {
            __syncthreads(); // ensure Step 4 smem_X reads complete
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                smem_X[tok0 * K_STRIDE + 8 * kt + t]     = in0 ? x2_reg[kt].x : 0u;
                smem_X[tok1 * K_STRIDE + 8 * kt + t]     = in1 ? x2_reg[kt].y : 0u;
                smem_X[tok0 * K_STRIDE + 8 * kt + 4 + t] = in0 ? x2_reg[kt].z : 0u;
                smem_X[tok1 * K_STRIDE + 8 * kt + 4 + t] = in1 ? x2_reg[kt].w : 0u;
            }
            __syncthreads();
            constexpr int U4_TOK = C / 8;
            uint4* x_blk4 = reinterpret_cast<uint4*>(a.x_block);
            #pragma unroll
            for (int q = tid; q < 64 * U4_TOK; q += 128) {
                int ltok = q / U4_TOK, u4i = q % U4_TOK;
                int gy = wy0 + (ltok >> 3), gx = wx0 + (ltok & 7);
                if (gy >= 0 && gy < a.H && gx >= 0 && gx < a.W) {
                    x_blk4[size_t(gy * a.W + gx) * U4_TOK + u4i] =
                        *reinterpret_cast<const uint4*>(&smem_X[ltok * K_STRIDE + 4 * u4i]);
                }
            }
        } else {
            uint32_t* x_blk = reinterpret_cast<uint32_t*>(a.x_block);
            if (in0) {
                uint32_t* dst0 = x_blk + size_t(ty0 * a.W + tx0) * K_STRIDE;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    dst0[8 * kt + t]     = x2_reg[kt].x;
                    dst0[8 * kt + 4 + t] = x2_reg[kt].z;
                }
            }
            if (in1) {
                uint32_t* dst1 = x_blk + size_t(ty1 * a.W + tx1) * K_STRIDE;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    dst1[8 * kt + t]     = x2_reg[kt].y;
                    dst1[8 * kt + 4 + t] = x2_reg[kt].w;
                }
            }
        }
    }

    // --- Step 7a: Encoder 2x2 Merge Epilogue (e0..e4) ---
    if constexpr (CNEXT > 0) {
        if constexpr (USE_FP8) {
            if constexpr (IN_MODE != KIN_MAP) __syncthreads();
            // Store directly to smem_X in FP8 (HALF the SMEM reads, ZERO cvt inside merge loop!)
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                smem_X[tok0 * FP8_STRIDE + 4 * kt + t] = in0 ? cvt_f16x4_to_e4m3x4(x2_reg[kt].x, x2_reg[kt].z) : 0u;
                smem_X[tok1 * FP8_STRIDE + 4 * kt + t] = in1 ? cvt_f16x4_to_e4m3x4(x2_reg[kt].y, x2_reg[kt].w) : 0u;
            }
            __syncthreads();
        }
        // Note: when !USE_FP8, Step 6 ALREADY wrote masked x2_reg into smem_X and synced!

        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KT = 4 * KT;
        constexpr int M_STRIDE = USE_FP8 ? (CNEXT / 4) : (CNEXT / 2);
        const int cx0 = k_floor2(wx0);
        const int cy0 = k_floor2(wy0);
        const int my0_m = g >> 2, mx0_m = g & 3;
        const int my1_m = (g + 8) >> 2, mx1_m = (g + 8) & 3;
        const int gx0_m = cx0 + mx0_m, gy0_m = cy0 + my0_m;
        const int gx1_m = cx0 + mx1_m, gy1_m = cy0 + my1_m;
        const bool min0 = (gx0_m >= 0 && gx0_m < a.cw && gy0_m >= 0 && gy0_m < a.ch);
        const bool min1 = (gx1_m >= 0 && gx1_m < a.cw && gy1_m >= 0 && gy1_m < a.ch);

        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* x_mrg = reinterpret_cast<uint32_t*>(a.x_merged);

        for (int nt = w; nt < M_NT; nt += 4) {
            if constexpr (USE_FP8) {
                constexpr int M_KB = 4 * KB;
                TileAcc<true> acc;
                acc.load_bias(__ldg(&bm[8 * nt + t]), __ldg(&bm[8 * nt + 4 + t]));
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int dy = s >> 1, dx = s & 1;
                    const int lm_ctok = lane & 15;
                    const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                    #pragma unroll
                    for (int kb = 0; kb < KB; ++kb) {
                        uint4 x_fp8 = ldmatrix_x4_b16(&smem_X[lm_wtok * FP8_STRIDE + 8 * kb + lm_col]);
                        acc.mma_fp8(x_fp8, __ldg(&Wm[(nt * M_KB + s * KB + kb) * 32 + lane]));
                    }
                }
                uint4 mv = acc.to_h2();
                if (min0) {
                    uint32_t* d0 = x_mrg + size_t(gy0_m * a.cw + gx0_m) * M_STRIDE;
                    d0[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.x, mv.z);
                }
                if (min1) {
                    uint32_t* d1 = x_mrg + size_t(gy1_m * a.cw + gx1_m) * M_STRIDE;
                    d1[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.y, mv.w);
                }
            } else {
                TileAcc<F16_ACC> acc;
                acc.load_bias(__ldg(&bm[8 * nt + t]), __ldg(&bm[8 * nt + 4 + t]));
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int dy = s >> 1, dx = s & 1;
                    const int lm_ctok = lane & 15;
                    const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                    #pragma unroll
                    for (int ct = 0; ct < KT; ++ct) {
                        uint4 xv = ldmatrix_x4_b16(&smem_X[lm_wtok * K_STRIDE + 8 * ct + lm_col]);
                        acc.mma(xv, __ldg(&Wm[(nt * M_KT + s * KT + ct) * 32 + lane]));
                    }
                }
                uint4 mv = acc.to_h2();
                if (min0) {
                    uint32_t* d0 = x_mrg + size_t(gy0_m * a.cw + gx0_m) * M_STRIDE;
                    d0[8 * nt + t]     = mv.x;
                    d0[8 * nt + 4 + t] = mv.z;
                }
                if (min1) {
                    uint32_t* d1 = x_mrg + size_t(gy1_m * a.cw + gx1_m) * M_STRIDE;
                    d1[8 * nt + t]     = mv.y;
                    d1[8 * nt + 4 + t] = mv.w;
                }
            }
        }
    }

    // --- Step 7b: d0 Output Head (32 -> 40) + Fused Hh + Compact Pixel Head ---
    if constexpr (HEAD) {
        const uint4* Wh = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bh = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint4 h_out[3];
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            TileAcc<F16_ACC> acc;
            acc.load_bias(__ldg(&bh[8 * nt + t]), __ldg(&bh[8 * nt + 4 + t]));
            acc.mma(x2_reg[0], __ldg(&Wh[(nt * 2 + 0) * 32 + lane]));
            acc.mma(x2_reg[1], __ldg(&Wh[(nt * 2 + 1) * 32 + lane]));
            h_out[nt] = acc.to_h2();
        }
        __syncthreads(); // safe to reuse smem_X as [64][20] uint32_t (40 FP16 per token)
        uint32_t* sh_row0 = smem_X + tok0 * 20;
        uint32_t* sh_row1 = smem_X + tok1 * 20;
        // Write 40 channels (20 half2): nt=0 -> 0..7, nt=1 -> 8..15, nt=2 -> 16..19 (t=0..3)
        sh_row0[t]      = h_out[0].x; sh_row0[4 + t]  = h_out[0].z;
        sh_row1[t]      = h_out[0].y; sh_row1[4 + t]  = h_out[0].w;
        sh_row0[8 + t]  = h_out[1].x; sh_row0[12 + t] = h_out[1].z;
        sh_row1[8 + t]  = h_out[1].y; sh_row1[12 + t] = h_out[1].w;
        sh_row0[16 + t] = h_out[2].x;
        sh_row1[16 + t] = h_out[2].y;
        __syncwarp();

        // Lanes 0..15 of each warp process the 16 tokens owned by this warp
        if (lane < 16) {
            const int ltok = 16 * w + lane;
            const int bx = wx0 + (ltok & 7);
            const int by = wy0 + (ltok >> 3);
            if (bx >= 0 && bx < a.W && by >= 0 && by < a.H) {
                const __half* ch = reinterpret_cast<const __half*>(smem_X + ltok * 20);
                uint32_t* head_pix = reinterpret_cast<uint32_t*>(a.x_head);
                const int w2 = a.W * 2;
                auto zq_head = [](__half nv) -> uint32_t {
                    float nf = __half2float(nv);
                    float z = __half2float(__float2half_rn(nf * rcp_fast_f32(1.0f + fabsf(nf))));
                    int q = int(rintf(__half2float(__float2half_rn(z * 8.0008f)))) + 8;
                    return uint32_t(max(0, min(q, 15)));
                };
                float hk[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half* s = ch + 10 * k;
                    // Pre-packed 4-byte compact pixel head: low16 = alpha (FP16), high16 = (q0 << 4) | q1
                    uint32_t q01 = (zq_head(s[0]) << 4) | zq_head(s[1]);
                    float t_b = 0.5f * __half2float(s[9]);
                    float t2 = t_b * t_b;
                    float g_b = (t_b * (t2 + 27.0f)) * rcp_fast_f32(fmaf(t2, 9.0f, 27.0f));
                    float alpha = (t_b < -3.0f) ? 0.0f : ((t_b > 3.0f) ? 1.0f : fmaf(g_b, 0.5f, 0.5f));
                    uint32_t packed = uint32_t(__half_as_ushort(__float2half_rn(alpha))) | (q01 << 16);
                    int px = 2 * bx + (k & 1);
                    int py = 2 * by + (k >> 1);
                    head_pix[size_t(py) * w2 + px] = packed;
                    // Hidden history spec 43 sec 6.8: 0.2 * sum(s[3..7])
                    hk[k] = 0.2f * ((((__half2float(s[3]) + __half2float(s[4])) + __half2float(s[5])) + __half2float(s[6])) + __half2float(s[7]));
                }
                float ss = hk[1] * hk[1];
                ss = fmaf(hk[0], hk[0], ss);
                ss = fmaf(hk[2], hk[2], ss);
                ss = fmaf(hk[3], hk[3], ss);
                float nu = rsqrtf(ss + 1.0f);
                ushort4 hh_out;
                hh_out.x = __half_as_ushort(__float2half_rn(hk[0] * nu));
                hh_out.y = __half_as_ushort(__float2half_rn(hk[1] * nu));
                hh_out.z = __half_as_ushort(__float2half_rn(hk[2] * nu));
                hh_out.w = __half_as_ushort(__float2half_rn(hk[3] * nu));
                surf2Dwrite(hh_out, (cudaSurfaceObject_t)a.s_Hh_out, bx * 8, by);
            }
        }
    }
}

// =============================================================================
// 3c. High-Reuse Pure-FP16 G=2 (2 Horizontally-Adjacent Windows / CTA) SM 12.0 Template
// =============================================================================
template <int C, int HEADS, bool FIXED, int IN_MODE, int CIN, int CNEXT, bool HEAD>
__device__ __forceinline__ void bpk_stage_g2_f16_impl(const KStageArgs& a) {
    constexpr int KT = C / 16;
    constexpr int HT = 4 * KT;
    constexpr int K_STRIDE = C / 2;
    // +4 uint32 (16B-aligned) SMEM row padding kills bank conflicts while keeping SMEM <= 32KB!
    constexpr bool PAD_SM = (FIXED || CNEXT == 0 && C == 32);
    constexpr int SM_STRIDE = PAD_SM ? (K_STRIDE + 4) : K_STRIDE;
    constexpr int SM_X_U32 = (HEAD ? 1280 : (64 * SM_STRIDE));
    constexpr bool PARK_X1 = (C >= 64);

    __shared__ alignas(16) uint2    smem_V[2][4][4][32];
    __shared__ alignas(16) uint2    smem_K[FIXED ? 1 : 2][FIXED ? 1 : 8][FIXED ? 1 : 2][FIXED ? 1 : 32];
    __shared__ alignas(16) uint32_t smem_X[2][SM_X_U32];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    // 2D Grid: ((nwx+1)/2, nwy, 1) -> winA & winB are horizontally adjacent (SAME Y row!)
    const int waA = 2 * int(blockIdx.x);
    const int wb  = int(blockIdx.y);
    if (waA >= a.nwx || wb >= a.nwy) return;
    const bool hasB = (waA + 1 < a.nwx);
    const int waB = hasB ? (waA + 1) : waA;

    const int wxA = 8 * waA - a.ox;
    const int wxB = 8 * waB - a.ox;
    const int wy  = 8 * wb  - a.oy;

    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int ty0 = wy + (tok0 >> 3), ty1 = wy + (tok1 >> 3);
    const bool inY0 = (ty0 >= 0 && ty0 < a.H);
    const bool inY1 = (ty1 >= 0 && ty1 < a.H);
    const int my0 = k_mirror(ty0, a.H), my1 = k_mirror(ty1, a.H);

    const int txA0 = wxA + (tok0 & 7), txA1 = wxA + (tok1 & 7);
    const bool inA0 = inY0 && (txA0 >= 0 && txA0 < a.W);
    const bool inA1 = inY1 && (txA1 >= 0 && txA1 < a.W);
    const int mxA0 = k_mirror(txA0, a.W), mxA1 = k_mirror(txA1, a.W);

    const int txB0 = wxB + (tok0 & 7), txB1 = wxB + (tok1 & 7);
    const bool inB0 = hasB && inY0 && (txB0 >= 0 && txB0 < a.W);
    const bool inB1 = hasB && inY1 && (txB1 >= 0 && txB1 < a.W);
    const int mxB0 = k_mirror(txB0, a.W), mxB1 = k_mirror(txB1, a.W);

    uint4 nA[KT], nB[KT];

    // --- Step 1: Load / Embed / Expand+Skip for winA & winB ---
    if constexpr (IN_MODE == KIN_MAP) {
        // 100% Coalesced 128-bit LDG.128 into smem_X ONCE (reused by Step 4 Residual 1 -> kills 64 strided LDG.32!)
        constexpr int U4_TOK = C / 8;
        const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
        #pragma unroll
        for (int q = tid; q < 64 * U4_TOK; q += 128) {
            int ltok = q / U4_TOK, u4i = q % U4_TOK;
            int smy = k_mirror(wy + (ltok >> 3), a.H);
            int smxA = k_mirror(wxA + (ltok & 7), a.W);
            *reinterpret_cast<uint4*>(&smem_X[0][ltok * SM_STRIDE + 4 * u4i]) =
                __ldg(&xin4[size_t(smy * a.W + smxA) * U4_TOK + u4i]);
            int smxB = k_mirror(wxB + (ltok & 7), a.W);
            *reinterpret_cast<uint4*>(&smem_X[1][ltok * SM_STRIDE + 4 * u4i]) =
                __ldg(&xin4[size_t(smy * a.W + smxB) * U4_TOK + u4i]);
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            nA[kt] = ldmatrix_x4_b16(&smem_X[0][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
            nB[kt] = ldmatrix_x4_b16(&smem_X[1][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
        }
    } else if constexpr (IN_MODE == KIN_EMBED) {
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* pA0 = x_in + size_t(my0 * a.W + mxA0) * 8;
        const uint32_t* pA1 = x_in + size_t(my1 * a.W + mxA1) * 8;
        const uint32_t* pB0 = x_in + size_t(my0 * a.W + mxB0) * 8;
        const uint32_t* pB1 = x_in + size_t(my1 * a.W + mxB1) * 8;
        uint4 xA = make_uint4(__ldg(&pA0[t]), __ldg(&pA1[t]), __ldg(&pA0[4 + t]), __ldg(&pA1[4 + t]));
        uint4 xB = make_uint4(__ldg(&pB0[t]), __ldg(&pB1[t]), __ldg(&pB0[4 + t]), __ldg(&pB1[4 + t]));
        const uint4* We = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* be = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint32_t bl = __ldg(&be[8 * nt + t]), bh = __ldg(&be[8 * nt + 4 + t]);
            uint4 wt = __ldg(&We[nt * 32 + lane]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            aA.mma(xA, wt); aB.mma(xB, wt);
            uint4 vA = relu_tile_h2(aA.to_h2()), vB = relu_tile_h2(aB.to_h2());
            nA[nt] = vA; nB[nt] = vB;
            smem_X[0][tok0 * SM_STRIDE + 8 * nt + t]     = vA.x;
            smem_X[0][tok1 * SM_STRIDE + 8 * nt + t]     = vA.y;
            smem_X[0][tok0 * SM_STRIDE + 8 * nt + 4 + t] = vA.z;
            smem_X[0][tok1 * SM_STRIDE + 8 * nt + 4 + t] = vA.w;
            smem_X[1][tok0 * SM_STRIDE + 8 * nt + t]     = vB.x;
            smem_X[1][tok1 * SM_STRIDE + 8 * nt + t]     = vB.y;
            smem_X[1][tok0 * SM_STRIDE + 8 * nt + 4 + t] = vB.z;
            smem_X[1][tok1 * SM_STRIDE + 8 * nt + 4 + t] = vB.w;
        }
    } else {
        // 100% Coalesced 128-bit LDG.128 for BOTH x_skip (-> smem_X) AND coarse x_in (-> free smem_V)!
        // Eliminates 4x redundant warp loads of x_in AND frees 32 regs in d0_g2 (0 B spills, ZERO extra barriers!)
        constexpr int CIN_KT = CIN / 16;
        constexpr int CIN_U4 = CIN / 8;
        constexpr int CIN_SM_STRIDE = CIN / 2 + 4; // +4 pad -> 0 bank conflicts (2*16*36*4 = 4608B <= 8192B smem_V)
        uint32_t* sm_c = reinterpret_cast<uint32_t*>(smem_V);
        {
            constexpr int U4_TOK = C / 8;
            const uint4* skip4 = reinterpret_cast<const uint4*>(a.x_skip);
            #pragma unroll
            for (int q = tid; q < 64 * U4_TOK; q += 128) {
                int ltok = q / U4_TOK, u4i = q % U4_TOK;
                int smy = k_mirror(wy + (ltok >> 3), a.H);
                int smxA = k_mirror(wxA + (ltok & 7), a.W);
                *reinterpret_cast<uint4*>(&smem_X[0][ltok * SM_STRIDE + 4 * u4i]) =
                    __ldg(&skip4[size_t(smy * a.W + smxA) * U4_TOK + u4i]);
                int smxB = k_mirror(wxB + (ltok & 7), a.W);
                *reinterpret_cast<uint4*>(&smem_X[1][ltok * SM_STRIDE + 4 * u4i]) =
                    __ldg(&skip4[size_t(smy * a.W + smxB) * U4_TOK + u4i]);
            }
            const int cy0 = k_floor2(wy);
            const int cxA0 = k_floor2(wxA), cxB0 = k_floor2(wxB);
            const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
            #pragma unroll
            for (int q = tid; q < 16 * CIN_U4; q += 128) {
                int ctok = q / CIN_U4, u4i = q % CIN_U4;
                int cmy = k_mirror(cy0 + (ctok >> 2), a.ch);
                int cmxA = k_mirror(cxA0 + (ctok & 3), a.cw);
                *reinterpret_cast<uint4*>(&sm_c[(0 * 16 + ctok) * CIN_SM_STRIDE + 4 * u4i]) =
                    __ldg(&xin4[size_t(cmy * a.cw + cmxA) * CIN_U4 + u4i]);
                int cmxB = k_mirror(cxB0 + (ctok & 3), a.cw);
                *reinterpret_cast<uint4*>(&sm_c[(1 * 16 + ctok) * CIN_SM_STRIDE + 4 * u4i]) =
                    __ldg(&xin4[size_t(cmy * a.cw + cmxB) * CIN_U4 + u4i]);
            }
        }
        __syncthreads();

        const int c_tok0 = g, c_tok1 = g + 8;
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0, ftok1 = wrow1 * 8 + wcol1;
        const int lm_ctok = lane & 15;
        const int lm_ftok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);

        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = 0; ct < KT; ++ct) {
            const int nt = w * KT + ct;
            uint32_t bl = __ldg(&bx[8 * nt + t]), bh = __ldg(&bx[8 * nt + 4 + t]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            #pragma unroll
            for (int kt = 0; kt < CIN_KT; ++kt) {
                uint4 wt = __ldg(&Wx[(nt * CIN_KT + kt) * 32 + lane]);
                uint4 cA_k = ldmatrix_x4_b16(&sm_c[(0 * 16 + lm_ctok) * CIN_SM_STRIDE + 8 * kt + lm_col]);
                uint4 cB_k = ldmatrix_x4_b16(&sm_c[(1 * 16 + lm_ctok) * CIN_SM_STRIDE + 8 * kt + lm_col]);
                aA.mma(cA_k, wt);
                aB.mma(cB_k, wt);
            }
            uint4 svA = ldmatrix_x4_b16(&smem_X[0][lm_ftok * SM_STRIDE + 8 * ct + lm_col]);
            uint4 svB = ldmatrix_x4_b16(&smem_X[1][lm_ftok * SM_STRIDE + 8 * ct + lm_col]);
            uint4 xvA = add_tile_h2(aA.to_h2(), svA);
            uint4 xvB = add_tile_h2(aB.to_h2(), svB);
            smem_X[0][ftok0 * SM_STRIDE + 8 * ct + t]     = xvA.x;
            smem_X[0][ftok1 * SM_STRIDE + 8 * ct + t]     = xvA.y;
            smem_X[0][ftok0 * SM_STRIDE + 8 * ct + 4 + t] = xvA.z;
            smem_X[0][ftok1 * SM_STRIDE + 8 * ct + 4 + t] = xvA.w;
            smem_X[1][ftok0 * SM_STRIDE + 8 * ct + t]     = xvB.x;
            smem_X[1][ftok1 * SM_STRIDE + 8 * ct + t]     = xvB.y;
            smem_X[1][ftok0 * SM_STRIDE + 8 * ct + 4 + t] = xvB.z;
            smem_X[1][ftok1 * SM_STRIDE + 8 * ct + 4 + t] = xvB.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            nA[kt] = ldmatrix_x4_b16(&smem_X[0][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
            nB[kt] = ldmatrix_x4_b16(&smem_X[1][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
        }
    }

    // --- Step 2: RMSNorm for winA & winB (FP16x2 sum-of-squares -> kills 40+ HADD2.F32/FADD!) ---
    {
        auto calc_r = [&](const uint4 nr[KT], __half2& r0, __half2& r1) {
            __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                __half2 h0 = *reinterpret_cast<const __half2*>(&nr[kt].x), h1 = *reinterpret_cast<const __half2*>(&nr[kt].y);
                __half2 h2 = *reinterpret_cast<const __half2*>(&nr[kt].z), h3 = *reinterpret_cast<const __half2*>(&nr[kt].w);
                acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
                acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
            }
            float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
            float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
            r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
            r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        };
        __half2 rA0, rA1, rB0, rB1;
        calc_r(nA, rA0, rA1);
        calc_r(nB, rB0, rB1);
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t gl = __ldg(&g1[8 * kt + t]), gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl), g_hi = *reinterpret_cast<__half2*>(&gh);
            auto apply_g = [&](uint4& nr, __half2 r0, __half2 r1) {
                __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&nr.x), __hmul2(r0, g_lo));
                __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&nr.y), __hmul2(r1, g_lo));
                __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&nr.z), __hmul2(r0, g_hi));
                __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&nr.w), __hmul2(r1, g_hi));
                nr = make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                                *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
            };
            apply_g(nA[kt], rA0, rA1);
            apply_g(nB[kt], rB0, rB1);
        }
    }

    // --- Step 3: Multi-Head Token Mixing + Streaming Wo (2x Weight & M Reuse!) ---
    TileAcc<true> woA[KT], woB[KT];
    {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&bo[8 * kt + t]), bh = __ldg(&bo[8 * kt + 4 + t]);
            woA[kt].load_bias(bl, bh);
            woB[kt].load_bias(bl, bh);
        }
    }
    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = (FIXED ? 1 : 3) * 2 * KT;

    for (int h = 0; h < HEADS; ++h) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 qA[2], qB[2];

        if constexpr (!FIXED) {
            {
                TileAcc<true> aA0, aA1, aB0, aB1;
                aA0.zero(); aA1.zero(); aB0.zero(); aB1.zero();
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint4 w0 = __ldg(&w_h[(0 * KT + kt) * 32 + lane]);
                    uint4 w1 = __ldg(&w_h[(1 * KT + kt) * 32 + lane]);
                    aA0.mma(nA[kt], w0); aB0.mma(nB[kt], w0);
                    aA1.mma(nA[kt], w1); aB1.mma(nB[kt], w1);
                }
                qA[0] = aA0.to_h2(); qA[1] = aA1.to_h2();
                qB[0] = aB0.to_h2(); qB[1] = aB1.to_h2();
            }
            const uint4* wk = w_h + (2 * KT) * 32;
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> aA, aB; aA.zero(); aB.zero();
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint4 wt = __ldg(&wk[(ct * KT + kt) * 32 + lane]);
                    aA.mma(nA[kt], wt); aB.mma(nB[kt], wt);
                }
                uint4 kvA = aA.to_h2(), kvB = aB.to_h2();
                smem_K[0][2 * w + 0][ct][lane] = make_uint2(kvA.x, kvA.z);
                smem_K[0][2 * w + 1][ct][lane] = make_uint2(kvA.y, kvA.w);
                smem_K[1][2 * w + 0][ct][lane] = make_uint2(kvB.x, kvB.z);
                smem_K[1][2 * w + 1][ct][lane] = make_uint2(kvB.y, kvB.w);
            }
        }

        const uint4* wv = FIXED ? w_h : (w_h + (4 * KT) * 32);
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            TileAcc<true> aA, aB; aA.zero(); aB.zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 wt = __ldg(&wv[(ct * KT + kt) * 32 + lane]);
                aA.mma(nA[kt], wt); aB.mma(nB[kt], wt);
            }
            uint4 vvA = aA.to_h2(), vvB = aB.to_h2();
            smem_V[0][w][2 * ct + 0][lane] = make_uint2(movmatrix_m8n8_trans_b16(vvA.x), movmatrix_m8n8_trans_b16(vvA.y));
            smem_V[0][w][2 * ct + 1][lane] = make_uint2(movmatrix_m8n8_trans_b16(vvA.z), movmatrix_m8n8_trans_b16(vvA.w));
            smem_V[1][w][2 * ct + 0][lane] = make_uint2(movmatrix_m8n8_trans_b16(vvB.x), movmatrix_m8n8_trans_b16(vvB.y));
            smem_V[1][w][2 * ct + 1][lane] = make_uint2(movmatrix_m8n8_trans_b16(vvB.z), movmatrix_m8n8_trans_b16(vvB.w));
        }
        __syncthreads();

        TileAcc<true> zA[2], zB[2];
        zA[0].zero(); zA[1].zero(); zB[0].zero(); zB[1].zero();
        if constexpr (FIXED) {
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                uint4 A = __ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]);
                zA[0].mma_half(A, smem_V[0][st][0][lane], smem_V[0][st][1][lane]);
                zA[1].mma_half(A, smem_V[0][st][2][lane], smem_V[0][st][3][lane]);
                zB[0].mma_half(A, smem_V[1][st][0][lane], smem_V[1][st][1][lane]);
                zB[1].mma_half(A, smem_V[1][st][2][lane], smem_V[1][st][3][lane]);
            }
        } else {
            // FP16x2 Softmax with -4.0h shift, sequential A then B -> halves wh[] regs (-16 regs -> 0 B spills on d1_g2!)
            const uint32_t cM4 = 0xC400C400u; // -4.0h
            auto run_smx = [&](int wi, const uint4 q_in[2], TileAcc<true> z_out[2]) {
                uint4 wh[4];
                __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    TileAcc<true> sc;
                    sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
                    sc.mma_half(q_in[0], smem_K[wi][2 * st + 0][0][lane], smem_K[wi][2 * st + 1][0][lane]);
                    sc.mma_half(q_in[1], smem_K[wi][2 * st + 0][1][lane], smem_K[wi][2 * st + 1][1][lane]);
                    uint4 s = sc.to_h2();
                    uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
                    uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
                    uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
                    uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
                    wh[st] = make_uint4(w0, w1, w2, w3);
                    sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
                    sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
                }
                float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
                sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0)), sc1 = __float2half2_rn(rcp_fast_f32(sum1));
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    __half2 a0 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].x), sc0);
                    __half2 a1 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].y), sc1);
                    __half2 a2 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].z), sc0);
                    __half2 a3 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].w), sc1);
                    uint4 At = make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                          *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
                    z_out[0].mma_half(At, smem_V[wi][st][0][lane], smem_V[wi][st][1][lane]);
                    z_out[1].mma_half(At, smem_V[wi][st][2][lane], smem_V[wi][st][3][lane]);
                }
            };
            run_smx(0, qA, zA);
            run_smx(1, qB, zB);
        }

        uint4 zA0 = zA[0].to_h2(), zA1 = zA[1].to_h2();
        uint4 zB0 = zB[0].to_h2(), zB1 = zB[1].to_h2();
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 w0 = __ldg(&w_wo[((2 * h + 0) * KT + nt) * 32 + lane]);
            uint4 w1 = __ldg(&w_wo[((2 * h + 1) * KT + nt) * 32 + lane]);
            woA[nt].mma(zA0, w0); woB[nt].mma(zB0, w0);
            woA[nt].mma(zA1, w1); woB[nt].mma(zB1, w1);
        }
        if (h + 1 < HEADS) __syncthreads();
    }

    // --- Step 4: Residual 1 + Scale (g2) (smem_X ALWAYS holds x_orig for ALL IN_MODEs!) ---
    uint4 x1A[PARK_X1 ? 1 : KT], x1B[PARK_X1 ? 1 : KT];
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 xoA = ldmatrix_x4_b16(&smem_X[0][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
            uint4 xoB = ldmatrix_x4_b16(&smem_X[1][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
            uint4 v1A = add_tile_h2(xoA, woA[kt].to_h2());
            uint4 v1B = add_tile_h2(xoB, woB[kt].to_h2());
            if constexpr (PARK_X1) {
                smem_X[0][tok0 * SM_STRIDE + 8 * kt + t]     = v1A.x;
                smem_X[0][tok1 * SM_STRIDE + 8 * kt + t]     = v1A.y;
                smem_X[0][tok0 * SM_STRIDE + 8 * kt + 4 + t] = v1A.z;
                smem_X[0][tok1 * SM_STRIDE + 8 * kt + 4 + t] = v1A.w;
                smem_X[1][tok0 * SM_STRIDE + 8 * kt + t]     = v1B.x;
                smem_X[1][tok1 * SM_STRIDE + 8 * kt + t]     = v1B.y;
                smem_X[1][tok0 * SM_STRIDE + 8 * kt + 4 + t] = v1B.z;
                smem_X[1][tok1 * SM_STRIDE + 8 * kt + 4 + t] = v1B.w;
            } else {
                x1A[kt] = v1A; x1B[kt] = v1B;
            }
            uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
            nA[kt] = make_uint4(mul_h2(v1A.x, gl), mul_h2(v1A.y, gl), mul_h2(v1A.z, gh), mul_h2(v1A.w, gh));
            nB[kt] = make_uint4(mul_h2(v1B.x, gl), mul_h2(v1B.y, gl), mul_h2(v1B.z, gh), mul_h2(v1B.w, gh));
        }
    }

    // --- Step 5: MLP (W1 -> act_k -> W2) with 2x Weight Reuse x 2x Dual-Acc = 4x HMMA ILP! ---
    TileAcc<true> w2A[KT], w2B[KT];
    {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&b2[8 * kt + t]), bh = __ldg(&b2[8 * kt + 4 + t]);
            w2A[kt].load_bias(bl, bh); w2B[kt].load_bias(bl, bh);
        }
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    // Full unroll for C=32 (4 iters) lets ptxas software-pipeline W1/W2 LDG.128 across iterations!
    auto run_mlp_pair = [&](int hb) {
        const int ht0 = 2 * hb, ht1 = 2 * hb + 1;
        uint32_t b0l = __ldg(&w_b1[8 * ht0 + t]), b0h = __ldg(&w_b1[8 * ht0 + 4 + t]);
        uint32_t b1l = __ldg(&w_b1[8 * ht1 + t]), b1h = __ldg(&w_b1[8 * ht1 + 4 + t]);
        TileAcc<true> hA0, hB0, hA1, hB1;
        hA0.load_bias(b0l, b0h); hB0.load_bias(b0l, b0h);
        hA1.load_bias(b1l, b1h); hB1.load_bias(b1l, b1h);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 wt0 = __ldg(&w_w1[(ht0 * KT + kt) * 32 + lane]);
            uint4 wt1 = __ldg(&w_w1[(ht1 * KT + kt) * 32 + lane]);
            hA0.mma(nA[kt], wt0); hB0.mma(nB[kt], wt0);
            hA1.mma(nA[kt], wt1); hB1.mma(nB[kt], wt1);
        }
        uint4 haA0 = act_tile_h2(hA0.to_h2()), haB0 = act_tile_h2(hB0.to_h2());
        uint4 haA1 = act_tile_h2(hA1.to_h2()), haB1 = act_tile_h2(hB1.to_h2());
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 wt0 = __ldg(&w_w2[(ht0 * KT + nt) * 32 + lane]);
            uint4 wt1 = __ldg(&w_w2[(ht1 * KT + nt) * 32 + lane]);
            w2A[nt].mma(haA0, wt0); w2B[nt].mma(haB0, wt0);
            w2A[nt].mma(haA1, wt1); w2B[nt].mma(haB1, wt1);
        }
    };
    #pragma unroll 1
    for (int hb = 0; hb < HT / 2; ++hb) run_mlp_pair(hb);

    uint4 x2A[KT], x2B[KT];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint4 v1A, v1B;
        if constexpr (PARK_X1) {
            v1A = ldmatrix_x4_b16(&smem_X[0][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
            v1B = ldmatrix_x4_b16(&smem_X[1][lm_tok * SM_STRIDE + 8 * kt + lm_col]);
        } else {
            v1A = x1A[kt]; v1B = x1B[kt];
        }
        x2A[kt] = add_tile_h2(v1A, w2A[kt].to_h2());
        x2B[kt] = add_tile_h2(v1B, w2B[kt].to_h2());
    }

    // --- Step 6 + 7a: Encoder stages (CNEXT > 0) write smem_X once, then 100% coalesced STG.128 for S + Wm! ---
    if constexpr (CNEXT > 0) {
        if constexpr (IN_MODE != KIN_MAP || PARK_X1) __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            smem_X[0][tok0 * SM_STRIDE + 8 * kt + t]     = inA0 ? x2A[kt].x : 0u;
            smem_X[0][tok1 * SM_STRIDE + 8 * kt + t]     = inA1 ? x2A[kt].y : 0u;
            smem_X[0][tok0 * SM_STRIDE + 8 * kt + 4 + t] = inA0 ? x2A[kt].z : 0u;
            smem_X[0][tok1 * SM_STRIDE + 8 * kt + 4 + t] = inA1 ? x2A[kt].w : 0u;
            smem_X[1][tok0 * SM_STRIDE + 8 * kt + t]     = inB0 ? x2B[kt].x : 0u;
            smem_X[1][tok1 * SM_STRIDE + 8 * kt + t]     = inB1 ? x2B[kt].y : 0u;
            smem_X[1][tok0 * SM_STRIDE + 8 * kt + 4 + t] = inB0 ? x2B[kt].z : 0u;
            smem_X[1][tok1 * SM_STRIDE + 8 * kt + 4 + t] = inB1 ? x2B[kt].w : 0u;
        }
        __syncthreads();

        // 100% Coalesced 128-bit STG.128 for x_block (S0/S1/S2): 4 STG.128 instead of 24 strided STG.32!
        {
            constexpr int U4_TOK = C / 8; // 4 for C=32, 8 for C=64
            uint4* x_blk4 = reinterpret_cast<uint4*>(a.x_block);
            #pragma unroll
            for (int q = tid; q < 64 * U4_TOK; q += 128) {
                int ltok = q / U4_TOK, u4i = q % U4_TOK;
                int gy = wy + (ltok >> 3);
                if (gy >= 0 && gy < a.H) {
                    int gxA = wxA + (ltok & 7);
                    if (gxA >= 0 && gxA < a.W) {
                        x_blk4[size_t(gy * a.W + gxA) * U4_TOK + u4i] =
                            *reinterpret_cast<const uint4*>(&smem_X[0][ltok * SM_STRIDE + 4 * u4i]);
                    }
                    if (hasB) {
                        int gxB = wxB + (ltok & 7);
                        if (gxB >= 0 && gxB < a.W) {
                            x_blk4[size_t(gy * a.W + gxB) * U4_TOK + u4i] =
                                *reinterpret_cast<const uint4*>(&smem_X[1][ltok * SM_STRIDE + 4 * u4i]);
                        }
                    }
                }
            }
        }

        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KT = 4 * KT;
        constexpr int M_STRIDE = CNEXT / 2;
        const int my0_m = g >> 2, mx0_m = g & 3;
        const int my1_m = (g + 8) >> 2, mx1_m = (g + 8) & 3;
        const int cy0 = k_floor2(wy);
        const int gy0 = cy0 + my0_m, gy1 = cy0 + my1_m;
        const bool minY0 = (gy0 >= 0 && gy0 < a.ch), minY1 = (gy1 >= 0 && gy1 < a.ch);
        const int gxA0 = k_floor2(wxA) + mx0_m, gxA1 = k_floor2(wxA) + mx1_m;
        const bool minA0 = minY0 && (gxA0 >= 0 && gxA0 < a.cw);
        const bool minA1 = minY1 && (gxA1 >= 0 && gxA1 < a.cw);
        const int gxB0 = k_floor2(wxB) + mx0_m, gxB1 = k_floor2(wxB) + mx1_m;
        const bool minB0 = hasB && minY0 && (gxB0 >= 0 && gxB0 < a.cw);
        const bool minB1 = hasB && minY1 && (gxB1 >= 0 && gxB1 < a.cw);

        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);

        // Reuse smem_V (8 KB, completely free here!) for 100% coalesced 128-bit STG.128 of x_merged!
        uint32_t* sm_mrg = reinterpret_cast<uint32_t*>(smem_V);
        const int ctok0 = g, ctok1 = g + 8;
        for (int nt = w; nt < M_NT; nt += 4) {
            uint32_t bl = __ldg(&bm[8 * nt + t]), bh = __ldg(&bm[8 * nt + 4 + t]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_ctok = lane & 15;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int ct = 0; ct < KT; ++ct) {
                    uint4 wt = __ldg(&Wm[(nt * M_KT + s * KT + ct) * 32 + lane]);
                    uint4 xA = ldmatrix_x4_b16(&smem_X[0][lm_wtok * SM_STRIDE + 8 * ct + lm_col]);
                    uint4 xB = ldmatrix_x4_b16(&smem_X[1][lm_wtok * SM_STRIDE + 8 * ct + lm_col]);
                    aA.mma(xA, wt); aB.mma(xB, wt);
                }
            }
            uint4 mvA = aA.to_h2(), mvB = aB.to_h2();
            sm_mrg[(0 * 16 + ctok0) * M_STRIDE + 8 * nt + t]     = mvA.x;
            sm_mrg[(0 * 16 + ctok1) * M_STRIDE + 8 * nt + t]     = mvA.y;
            sm_mrg[(0 * 16 + ctok0) * M_STRIDE + 8 * nt + 4 + t] = mvA.z;
            sm_mrg[(0 * 16 + ctok1) * M_STRIDE + 8 * nt + 4 + t] = mvA.w;
            sm_mrg[(1 * 16 + ctok0) * M_STRIDE + 8 * nt + t]     = mvB.x;
            sm_mrg[(1 * 16 + ctok1) * M_STRIDE + 8 * nt + t]     = mvB.y;
            sm_mrg[(1 * 16 + ctok0) * M_STRIDE + 8 * nt + 4 + t] = mvB.z;
            sm_mrg[(1 * 16 + ctok1) * M_STRIDE + 8 * nt + 4 + t] = mvB.w;
        }
        __syncthreads();
        constexpr int M_U4 = CNEXT / 8;
        uint4* x_mrg4 = reinterpret_cast<uint4*>(a.x_merged);
        const int cxA = k_floor2(wxA), cxB = k_floor2(wxB);
        #pragma unroll
        for (int q = tid; q < 16 * M_U4; q += 128) {
            int ltok = q / M_U4, u4i = q % M_U4;
            int gy = cy0 + (ltok >> 2);
            if (gy >= 0 && gy < a.ch) {
                int gxA = cxA + (ltok & 3);
                if (gxA >= 0 && gxA < a.cw) {
                    x_mrg4[size_t(gy * a.cw + gxA) * M_U4 + u4i] =
                        *reinterpret_cast<const uint4*>(&sm_mrg[(0 * 16 + ltok) * M_STRIDE + 4 * u4i]);
                }
                if (hasB) {
                    int gxB = cxB + (ltok & 3);
                    if (gxB >= 0 && gxB < a.cw) {
                        x_mrg4[size_t(gy * a.cw + gxB) * M_U4 + u4i] =
                            *reinterpret_cast<const uint4*>(&sm_mrg[(1 * 16 + ltok) * M_STRIDE + 4 * u4i]);
                    }
                }
            }
        }
    } else if constexpr (!HEAD) {
        // Decoder stages (d2, d1): coalesced 128-bit STG.128 via smem_X!
        if constexpr (IN_MODE != KIN_MAP || PARK_X1) __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            smem_X[0][tok0 * SM_STRIDE + 8 * kt + t]     = x2A[kt].x;
            smem_X[0][tok1 * SM_STRIDE + 8 * kt + t]     = x2A[kt].y;
            smem_X[0][tok0 * SM_STRIDE + 8 * kt + 4 + t] = x2A[kt].z;
            smem_X[0][tok1 * SM_STRIDE + 8 * kt + 4 + t] = x2A[kt].w;
            smem_X[1][tok0 * SM_STRIDE + 8 * kt + t]     = x2B[kt].x;
            smem_X[1][tok1 * SM_STRIDE + 8 * kt + t]     = x2B[kt].y;
            smem_X[1][tok0 * SM_STRIDE + 8 * kt + 4 + t] = x2B[kt].z;
            smem_X[1][tok1 * SM_STRIDE + 8 * kt + 4 + t] = x2B[kt].w;
        }
        __syncthreads();
        constexpr int U4_TOK = C / 8;
        uint4* x_blk4 = reinterpret_cast<uint4*>(a.x_block);
        #pragma unroll
        for (int q = tid; q < 64 * U4_TOK; q += 128) {
            int ltok = q / U4_TOK, u4i = q % U4_TOK;
            int gy = wy + (ltok >> 3);
            if (gy >= 0 && gy < a.H) {
                int gxA = wxA + (ltok & 7);
                if (gxA >= 0 && gxA < a.W) {
                    x_blk4[size_t(gy * a.W + gxA) * U4_TOK + u4i] =
                        *reinterpret_cast<const uint4*>(&smem_X[0][ltok * SM_STRIDE + 4 * u4i]);
                }
                if (hasB) {
                    int gxB = wxB + (ltok & 7);
                    if (gxB >= 0 && gxB < a.W) {
                        x_blk4[size_t(gy * a.W + gxB) * U4_TOK + u4i] =
                            *reinterpret_cast<const uint4*>(&smem_X[1][ltok * SM_STRIDE + 4 * u4i]);
                    }
                }
            }
        }
    }

    // --- Step 7b: d0 Output Head (32 -> 40) Streaming directly into smem_X (frees 24 regs -> 0 B spills on d0_g2!) ---
    if constexpr (HEAD) {
        __syncthreads();
        const uint4* Wh = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bh = reinterpret_cast<const uint32_t*>(a.w_bz);
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            uint32_t bl = __ldg(&bh[8 * nt + t]), bhh = __ldg(&bh[8 * nt + 4 + t]);
            uint4 w0 = __ldg(&Wh[(nt * 2 + 0) * 32 + lane]);
            uint4 w1 = __ldg(&Wh[(nt * 2 + 1) * 32 + lane]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bhh); aB.load_bias(bl, bhh);
            aA.mma(x2A[0], w0); aB.mma(x2B[0], w0);
            aA.mma(x2A[1], w1); aB.mma(x2B[1], w1);
            uint4 hA = aA.to_h2(), hB = aB.to_h2();
            uint32_t* shA0 = smem_X[0] + tok0 * 21; uint32_t* shA1 = smem_X[0] + tok1 * 21;
            uint32_t* shB0 = smem_X[1] + tok0 * 21; uint32_t* shB1 = smem_X[1] + tok1 * 21;
            shA0[8 * nt + t] = hA.x; shA1[8 * nt + t] = hA.y;
            shB0[8 * nt + t] = hB.x; shB1[8 * nt + t] = hB.y;
            if (nt < 2) {
                shA0[8 * nt + 4 + t] = hA.z; shA1[8 * nt + 4 + t] = hA.w;
                shB0[8 * nt + 4 + t] = hB.z; shB1[8 * nt + 4 + t] = hB.w;
            }
        }
        __syncwarp();

        const int wi = lane >> 4;
        const int ltok = 16 * w + (lane & 15);
        const int bx = (wi == 0 ? wxA : wxB) + (ltok & 7);
        const int by = wy + (ltok >> 3);
        const bool ok = (wi == 0 || hasB) && (bx >= 0 && bx < a.W && by >= 0 && by < a.H);
        if (ok) {
            // Bank-conflict-free stride-21 SMEM loads + FP16x2 hidden sum!
            const uint32_t* ch32 = smem_X[wi] + ltok * 21;
            uint2* head_pix2 = reinterpret_cast<uint2*>(a.x_head);
            auto zq_head = [](float nf) -> uint32_t {
                float z = nf * rcp_fast_f32(1.0f + fabsf(nf));
                int q = __float2int_rn(z * 8.0008f) + 8;
                return uint32_t(max(0, min(q, 15)));
            };
            float hk[4];
            uint32_t hp[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t* p = ch32 + 5 * k;
                uint32_t u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
                uint32_t q01 = (zq_head(s01.x) << 4) | zq_head(s01.y);
                float t_b = 0.5f * __half2float(__high2half(*reinterpret_cast<const __half2*>(&u4)));
                float t2 = t_b * t_b;
                float g_b = (t_b * (t2 + 27.0f)) * rcp_fast_f32(fmaf(t2, 9.0f, 27.0f));
                float alpha = (t_b < -3.0f) ? 0.0f : ((t_b > 3.0f) ? 1.0f : fmaf(g_b, 0.5f, 0.5f));
                hp[k] = uint32_t(__half_as_ushort(__float2half_rn(alpha))) | (q01 << 16);
                // s[3] = hi(u1), s[4..5] = u2, s[6..7] = u3 -> packed HADD2!
                __half2 s4567 = __hadd2(*reinterpret_cast<const __half2*>(&u2), *reinterpret_cast<const __half2*>(&u3));
                float2 f4567 = __half22float2(s4567);
                float s3 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&u1)));
                hk[k] = 0.2f * ((s3 + f4567.x) + f4567.y);
            }
            head_pix2[size_t(2 * by + 0) * a.W + bx] = make_uint2(hp[0], hp[1]);
            head_pix2[size_t(2 * by + 1) * a.W + bx] = make_uint2(hp[2], hp[3]);
            float ss = fmaf(hk[3], hk[3], fmaf(hk[2], hk[2], fmaf(hk[0], hk[0], hk[1] * hk[1])));
            float nu = rsqrtf(ss + 1.0f);
            ushort4 hh_out;
            hh_out.x = __half_as_ushort(__float2half_rn(hk[0] * nu));
            hh_out.y = __half_as_ushort(__float2half_rn(hk[1] * nu));
            hh_out.z = __half_as_ushort(__float2half_rn(hk[2] * nu));
            hh_out.w = __half_as_ushort(__float2half_rn(hk[3] * nu));
            surf2Dwrite(hh_out, (cudaSurfaceObject_t)a.s_Hh_out, bx * 8, by);
        }
    }
}

// =============================================================================
// 3c2. Ultra-Reuse Pure-FP16 G=4 (4 Horizontally-Adjacent Windows / CTA, C=32, FIXED)
// 32 KB SMEM exact -> 3 CTAs/SM = 12 windows/SM, 0 spills, 4x weight & M reuse!
// =============================================================================
template <int IN_MODE, int CIN, int CNEXT, bool HEAD>
__device__ __forceinline__ void bpk_stage_g4_c32_f16_impl(const KStageArgs& a) {
    constexpr int C = 32;
    constexpr int HEADS = 2;
    constexpr int KT = 2;
    constexpr int HT = 8;
    constexpr int SM_STRIDE = 16; // 64 B/row with 2-bit XOR chunk swizzle -> 32 KB exact!

    union G4Smem {
        struct {
            alignas(16) uint2    V[4][4][4][32];      // 16384 B
            alignas(16) uint32_t X[4][64 * SM_STRIDE]; // 16384 B
        } main;
        alignas(16) uint32_t H[HEAD ? 4 : 1][HEAD ? (64 * 20) : 4]; // 20480 B <= 32768 B
    };
    __shared__ alignas(16) G4Smem sm;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_half = lane >> 4;
    const int lm_col = lm_half * 4;

    // 2D Grid: ((nwx+3)/4, nwy, 1) -> 4 horizontally-adjacent windows on the SAME Y row!
    const int wa0 = 4 * int(blockIdx.x);
    const int wb  = int(blockIdx.y);
    if (wa0 >= a.nwx || wb >= a.nwy) return;
    const int valid_n = min(4, a.nwx - wa0);

    int wx[4];
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) wx[wi] = 8 * (wa0 + (wi < valid_n ? wi : 0)) - a.ox;
    const int wy = 8 * wb - a.oy;

    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int ty0 = wy + (tok0 >> 3), ty1 = wy + (tok1 >> 3);
    const bool inY0 = (ty0 >= 0 && ty0 < a.H);
    const bool inY1 = (ty1 >= 0 && ty1 < a.H);

    auto swiz_x_off = [](int row, int c) -> int {
        return row * SM_STRIDE + 4 * (c ^ (row & 3));
    };
    auto store_x_tile = [&](int wi, int kt, uint4 v) {
        const int c0 = 2 * kt, c1 = 2 * kt + 1;
        sm.main.X[wi][swiz_x_off(tok0, c0) + t] = v.x;
        sm.main.X[wi][swiz_x_off(tok1, c0) + t] = v.y;
        sm.main.X[wi][swiz_x_off(tok0, c1) + t] = v.z;
        sm.main.X[wi][swiz_x_off(tok1, c1) + t] = v.w;
    };
    auto load_x_tile = [&](int wi, int kt) -> uint4 {
        return ldmatrix_x4_b16(&sm.main.X[wi][swiz_x_off(lm_tok, 2 * kt + lm_half)]);
    };

    uint4 n[4][KT];

    // --- Step 1: KIN_EMBED (e0) or KIN_EXPAND (d0) ---
    if constexpr (IN_MODE == KIN_EMBED) {
        // 100% Coalesced LDG.128 into free sm.main.V (8 KB <= 16 KB) -> 1x ldmatrix per window!
        uint32_t* sm_in = reinterpret_cast<uint32_t*>(sm.main.V);
        const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
        const int ltok = tid >> 1, u4i = tid & 1; // 128 threads = 64 tokens x 2 uint4 exact!
        const int smy = k_mirror(wy + (ltok >> 3), a.H);
        const int lx = ltok & 7;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            int smx = k_mirror(wx[wi] + lx, a.W);
            *reinterpret_cast<uint4*>(&sm_in[(wi * 64 + ltok) * 8 + 4 * u4i]) =
                __ldg(&xin4[size_t(smy * a.W + smx) * 2 + u4i]);
        }
        __syncthreads();

        uint4 x_in[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            x_in[wi] = ldmatrix_x4_b16(&sm_in[(wi * 64 + lm_tok) * 8 + lm_col]);
        }
        const uint4* We = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* be = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint32_t bl = __ldg(&be[8 * nt + t]), bh = __ldg(&be[8 * nt + 4 + t]);
            uint4 wt = __ldg(&We[nt * 32 + lane]);
            TileAcc<true> acc[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) { acc[wi].load_bias(bl, bh); acc[wi].mma(x_in[wi], wt); }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 v = relu_tile_h2(acc[wi].to_h2());
                n[wi][nt] = v;
                store_x_tile(wi, nt, v);
            }
        }
        __syncthreads(); // ensure sm_in reads complete before Step 3 writes sm.main.V
    } else {
        // KIN_EXPAND (d0): Coalesced LDG.128 for x_skip (-> sm.main.X) & coarse x_in (-> sm.main.V)!
        constexpr int CIN_KT = CIN / 16;          // 4
        constexpr int CIN_U4 = CIN / 8;           // 8
        constexpr int CIN_SM_STRIDE = CIN / 2 + 4; // 36 -> 4*16*36*4 = 9216 B <= 16384 B!
        uint32_t* sm_c = reinterpret_cast<uint32_t*>(sm.main.V);
        {
            const uint4* skip4 = reinterpret_cast<const uint4*>(a.x_skip);
            #pragma unroll
            for (int q = tid; q < 64 * 4; q += 128) {
                int ltok = q >> 2, u4i = q & 3;
                int smy = k_mirror(wy + (ltok >> 3), a.H);
                int lx = ltok & 7;
                int dst_off = swiz_x_off(ltok, u4i);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    int smx = k_mirror(wx[wi] + lx, a.W);
                    *reinterpret_cast<uint4*>(&sm.main.X[wi][dst_off]) =
                        __ldg(&skip4[size_t(smy * a.W + smx) * 4 + u4i]);
                }
            }
            const int cy0 = k_floor2(wy);
            const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
            const int ctok = tid >> 3, u4i = tid & 7; // 128 threads = 16 coarse tokens x 8 uint4 exact!
            const int cmy = k_mirror(cy0 + (ctok >> 2), a.ch);
            const int clx = ctok & 3;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                int cmx = k_mirror(k_floor2(wx[wi]) + clx, a.cw);
                *reinterpret_cast<uint4*>(&sm_c[(wi * 16 + ctok) * CIN_SM_STRIDE + 4 * u4i]) =
                    __ldg(&xin4[size_t(cmy * a.cw + cmx) * CIN_U4 + u4i]);
            }
        }
        __syncthreads();

        const int c_tok0 = g, c_tok1 = g + 8;
        const int dy = w >> 1, dx = w & 1;
        const int ftok0 = (2 * (c_tok0 >> 2) + dy) * 8 + (2 * (c_tok0 & 3) + dx);
        const int ftok1 = (2 * (c_tok1 >> 2) + dy) * 8 + (2 * (c_tok1 & 3) + dx);
        const int lm_ctok = lane & 15;
        const int lm_ftok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);

        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = 0; ct < KT; ++ct) {
            const int nt = w * KT + ct;
            uint32_t bl = __ldg(&bx[8 * nt + t]), bh = __ldg(&bx[8 * nt + 4 + t]);
            TileAcc<true> acc[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) acc[wi].load_bias(bl, bh);
            #pragma unroll
            for (int kt = 0; kt < CIN_KT; ++kt) {
                uint4 wt = __ldg(&Wx[(nt * CIN_KT + kt) * 32 + lane]);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    uint4 ck = ldmatrix_x4_b16(&sm_c[(wi * 16 + lm_ctok) * CIN_SM_STRIDE + 8 * kt + lm_col]);
                    acc[wi].mma(ck, wt);
                }
            }
            const int c0 = 2 * ct, c1 = 2 * ct + 1;
            const int foff0_0 = swiz_x_off(ftok0, c0) + t, foff1_0 = swiz_x_off(ftok1, c0) + t;
            const int foff0_1 = swiz_x_off(ftok0, c1) + t, foff1_1 = swiz_x_off(ftok1, c1) + t;
            const int lm_foff = swiz_x_off(lm_ftok, 2 * ct + lm_half);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 sv = ldmatrix_x4_b16(&sm.main.X[wi][lm_foff]);
                uint4 xv = add_tile_h2(acc[wi].to_h2(), sv);
                sm.main.X[wi][foff0_0] = xv.x;
                sm.main.X[wi][foff1_0] = xv.y;
                sm.main.X[wi][foff0_1] = xv.z;
                sm.main.X[wi][foff1_1] = xv.w;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) n[wi][kt] = load_x_tile(wi, kt);
        }
    }

    // --- Step 2: RMSNorm for all 4 windows (single g1 load!) ---
    {
        __half2 r0[4], r1[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                __half2 h0 = *reinterpret_cast<__half2*>(&n[wi][kt].x), h1 = *reinterpret_cast<__half2*>(&n[wi][kt].y);
                __half2 h2 = *reinterpret_cast<__half2*>(&n[wi][kt].z), h3 = *reinterpret_cast<__half2*>(&n[wi][kt].w);
                acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
                acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
            }
            float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
            float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
            r0[wi] = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
            r1[wi] = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        }
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t gl = __ldg(&g1[8 * kt + t]), gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl), g_hi = *reinterpret_cast<__half2*>(&gh);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&n[wi][kt].x), __hmul2(r0[wi], g_lo));
                __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&n[wi][kt].y), __hmul2(r1[wi], g_lo));
                __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&n[wi][kt].z), __hmul2(r0[wi], g_hi));
                __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&n[wi][kt].w), __hmul2(r1[wi], g_hi));
                n[wi][kt] = make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                                       *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
            }
        }
    }

    // --- Step 3: FIXED 2-Head Token Mixing + Streaming Wo (4x Weight & M Reuse!) ---
    TileAcc<true> wo[4][KT];
    {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&bo[8 * kt + t]), bh = __ldg(&bo[8 * kt + 4 + t]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) wo[wi][kt].load_bias(bl, bh);
        }
    }
    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = 2 * KT;

    #pragma unroll 1
    for (int h = 0; h < HEADS; ++h) {
        const uint4* wv = w_qkv + (h * HEAD_QKV_TILES) * 32;
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            TileAcc<true> va[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) va[wi].zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 wt = __ldg(&wv[(ct * KT + kt) * 32 + lane]);
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) va[wi].mma(n[wi][kt], wt);
            }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 vv = va[wi].to_h2();
                sm.main.V[wi][w][2 * ct + 0][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv.x), movmatrix_m8n8_trans_b16(vv.y));
                sm.main.V[wi][w][2 * ct + 1][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv.z), movmatrix_m8n8_trans_b16(vv.w));
            }
        }
        __syncthreads();

        TileAcc<true> z0[4], z1[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) { z0[wi].zero(); z1[wi].zero(); }
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            uint4 A = __ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                z0[wi].mma_half(A, sm.main.V[wi][st][0][lane], sm.main.V[wi][st][1][lane]);
                z1[wi].mma_half(A, sm.main.V[wi][st][2][lane], sm.main.V[wi][st][3][lane]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 w0 = __ldg(&w_wo[((2 * h + 0) * KT + nt) * 32 + lane]);
            uint4 w1 = __ldg(&w_wo[((2 * h + 1) * KT + nt) * 32 + lane]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                wo[wi][nt].mma(z0[wi].to_h2(), w0);
                wo[wi][nt].mma(z1[wi].to_h2(), w1);
            }
        }
        if (h + 1 < HEADS) __syncthreads();
    }

    // --- Step 4: Residual 1 (park x1 in sm.main.X -> saves 32 regs!) + Scale g2 ---
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 xo = load_x_tile(wi, kt);
                uint4 v1 = add_tile_h2(xo, wo[wi][kt].to_h2());
                store_x_tile(wi, kt, v1);
                n[wi][kt] = make_uint4(mul_h2(v1.x, gl), mul_h2(v1.y, gl), mul_h2(v1.z, gh), mul_h2(v1.w, gh));
            }
        }
        __syncwarp();
    }

    // --- Step 5: MLP (W1 -> act_k -> W2, 4x Weight Reuse & 4x HMMA ILP per LDG.128!) ---
    TileAcc<true> w2[4][KT];
    {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&b2[8 * kt + t]), bh = __ldg(&b2[8 * kt + 4 + t]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) w2[wi][kt].load_bias(bl, bh);
        }
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    #pragma unroll 1
    for (int ht = 0; ht < HT; ++ht) {
        uint32_t bl = __ldg(&w_b1[8 * ht + t]), bh = __ldg(&w_b1[8 * ht + 4 + t]);
        TileAcc<true> ha[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) ha[wi].load_bias(bl, bh);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 wt = __ldg(&w_w1[(ht * KT + kt) * 32 + lane]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) ha[wi].mma(n[wi][kt], wt);
        }
        uint4 hv[4];
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) hv[wi] = act_tile_h2(ha[wi].to_h2());
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 wt = __ldg(&w_w2[(ht * KT + nt) * 32 + lane]);
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) w2[wi][nt].mma(hv[wi], wt);
        }
    }

    uint4 x2[4][KT];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            x2[wi][kt] = add_tile_h2(load_x_tile(wi, kt), w2[wi][kt].to_h2());
        }
    }

    // --- Step 6 + 7a: e0 Coalesced STG.128 for S0 + Wm Merge (4x Reuse!) + Coalesced STG.128 for M0 ---
    if constexpr (CNEXT > 0) {
        __syncwarp();
        const int lx0 = tok0 & 7, lx1 = tok1 & 7;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const bool v0 = (wi < valid_n) && inY0 && (wx[wi] + lx0 >= 0 && wx[wi] + lx0 < a.W);
            const bool v1 = (wi < valid_n) && inY1 && (wx[wi] + lx1 >= 0 && wx[wi] + lx1 < a.W);
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 xv = make_uint4(v0 ? x2[wi][kt].x : 0u, v1 ? x2[wi][kt].y : 0u,
                                      v0 ? x2[wi][kt].z : 0u, v1 ? x2[wi][kt].w : 0u);
                store_x_tile(wi, kt, xv);
            }
        }
        __syncthreads();

        // Coalesced STG.128 for x_block (S0)
        {
            uint4* x_blk4 = reinterpret_cast<uint4*>(a.x_block);
            #pragma unroll
            for (int q = tid; q < 64 * 4; q += 128) {
                int ltok = q >> 2, u4i = q & 3;
                int gy = wy + (ltok >> 3);
                if (gy >= 0 && gy < a.H) {
                    int lx = ltok & 7;
                    int src_off = swiz_x_off(ltok, u4i);
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        if (wi < valid_n) {
                            int gx = wx[wi] + lx;
                            if (gx >= 0 && gx < a.W) {
                                x_blk4[size_t(gy * a.W + gx) * 4 + u4i] =
                                    *reinterpret_cast<const uint4*>(&sm.main.X[wi][src_off]);
                            }
                        }
                    }
                }
            }
        }

        // Wm Merge (CNEXT=64 -> M_NT=4 -> 1 warp per nt!) using sm.main.V (16 KB) as sm_mrg (8 KB)!
        constexpr int M_KT = 4 * KT;
        constexpr int M_STRIDE = CNEXT / 2; // 32
        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* sm_mrg = reinterpret_cast<uint32_t*>(sm.main.V);
        const int nt = w;
        const int ctok0 = g, ctok1 = g + 8;
        const int lm_ctok = lane & 15;
        {
            uint32_t bl = __ldg(&bm[8 * nt + t]), bh = __ldg(&bm[8 * nt + 4 + t]);
            TileAcc<true> acc[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) acc[wi].load_bias(bl, bh);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int ct = 0; ct < KT; ++ct) {
                    uint4 wt = __ldg(&Wm[(nt * M_KT + s * KT + ct) * 32 + lane]);
                    const int woff = swiz_x_off(lm_wtok, 2 * ct + lm_half);
                    #pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        acc[wi].mma(ldmatrix_x4_b16(&sm.main.X[wi][woff]), wt);
                    }
                }
            }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 mv = acc[wi].to_h2();
                sm_mrg[(wi * 16 + ctok0) * M_STRIDE + 8 * nt + t]     = mv.x;
                sm_mrg[(wi * 16 + ctok1) * M_STRIDE + 8 * nt + t]     = mv.y;
                sm_mrg[(wi * 16 + ctok0) * M_STRIDE + 8 * nt + 4 + t] = mv.z;
                sm_mrg[(wi * 16 + ctok1) * M_STRIDE + 8 * nt + 4 + t] = mv.w;
            }
        }
        __syncthreads();
        uint4* x_mrg4 = reinterpret_cast<uint4*>(a.x_merged);
        const int cy0 = k_floor2(wy);
        const int ltok = tid >> 3, u4i = tid & 7; // 128 threads = 16 coarse tokens x 8 uint4 exact!
        const int gy = cy0 + (ltok >> 2);
        if (gy >= 0 && gy < a.ch) {
            const int clx = ltok & 3;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                if (wi < valid_n) {
                    int gx = k_floor2(wx[wi]) + clx;
                    if (gx >= 0 && gx < a.cw) {
                        x_mrg4[size_t(gy * a.cw + gx) * 8 + u4i] =
                            *reinterpret_cast<const uint4*>(&sm_mrg[(wi * 16 + ltok) * M_STRIDE + 4 * u4i]);
                    }
                }
            }
        }
    }

    // --- Step 7b: d0 Output Head (32 -> 40) Streaming into sm.H (4x Wh Reuse!) ---
    if constexpr (HEAD) {
        __syncthreads(); // all warps finished reading sm.main.X -> sm.H union safe!
        const uint4* Wh = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bh = reinterpret_cast<const uint32_t*>(a.w_bz);
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            uint32_t bl = __ldg(&bh[8 * nt + t]), bhh = __ldg(&bh[8 * nt + 4 + t]);
            uint4 w0 = __ldg(&Wh[(nt * 2 + 0) * 32 + lane]);
            uint4 w1 = __ldg(&Wh[(nt * 2 + 1) * 32 + lane]);
            TileAcc<true> acc[4];
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                acc[wi].load_bias(bl, bhh);
                acc[wi].mma(x2[wi][0], w0);
                acc[wi].mma(x2[wi][1], w1);
            }
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                uint4 ho = acc[wi].to_h2();
                uint32_t* sh0 = sm.H[wi] + tok0 * 20;
                uint32_t* sh1 = sm.H[wi] + tok1 * 20;
                if constexpr (true) {
                    sh0[8 * nt + t] = ho.x;
                    sh1[8 * nt + t] = ho.y;
                    if (nt < 2) {
                        sh0[8 * nt + 4 + t] = ho.z;
                        sh1[8 * nt + 4 + t] = ho.w;
                    }
                }
            }
        }
        __syncwarp();

        const int ltok = 16 * w + (lane & 15);
        const int lx = ltok & 7;
        const int by = wy + (ltok >> 3);
        if (by >= 0 && by < a.H) {
            uint2* head_pix2 = reinterpret_cast<uint2*>(a.x_head);
            auto zq_head = [](__half nv) -> uint32_t {
                float nf = __half2float(nv);
                float z = __half2float(__float2half_rn(nf * rcp_fast_f32(1.0f + fabsf(nf))));
                int q = int(rintf(__half2float(__float2half_rn(z * 8.0008f)))) + 8;
                return uint32_t(max(0, min(q, 15)));
            };
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int wi = 2 * pass + (lane >> 4);
                const int bx = wx[wi] + lx;
                if (wi < valid_n && bx >= 0 && bx < a.W) {
                    const __half* ch = reinterpret_cast<const __half*>(sm.H[wi] + ltok * 20);
                    float hk[4];
                    uint32_t hp[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half* s = ch + 10 * k;
                        uint32_t q01 = (zq_head(s[0]) << 4) | zq_head(s[1]);
                        float t_b = 0.5f * __half2float(s[9]);
                        float t2 = t_b * t_b;
                        float g_b = (t_b * (t2 + 27.0f)) * rcp_fast_f32(fmaf(t2, 9.0f, 27.0f));
                        float alpha = (t_b < -3.0f) ? 0.0f : ((t_b > 3.0f) ? 1.0f : fmaf(g_b, 0.5f, 0.5f));
                        hp[k] = uint32_t(__half_as_ushort(__float2half_rn(alpha))) | (q01 << 16);
                        hk[k] = 0.2f * ((((__half2float(s[3]) + __half2float(s[4])) + __half2float(s[5])) + __half2float(s[6])) + __half2float(s[7]));
                    }
                    head_pix2[size_t(2 * by + 0) * a.W + bx] = make_uint2(hp[0], hp[1]);
                    head_pix2[size_t(2 * by + 1) * a.W + bx] = make_uint2(hp[2], hp[3]);
                    float ss = fmaf(hk[3], hk[3], fmaf(hk[2], hk[2], fmaf(hk[0], hk[0], hk[1] * hk[1])));
                    float nu = rsqrtf(ss + 1.0f);
                    ushort4 hh_out;
                    hh_out.x = __half_as_ushort(__float2half_rn(hk[0] * nu));
                    hh_out.y = __half_as_ushort(__float2half_rn(hk[1] * nu));
                    hh_out.z = __half_as_ushort(__float2half_rn(hk[2] * nu));
                    hh_out.w = __half_as_ushort(__float2half_rn(hk[3] * nu));
                    surf2Dwrite(hh_out, (cudaSurfaceObject_t)a.s_Hh_out, bx * 8, by);
                }
            }
        }
    }
}

// =============================================================================
// 3d. Zero-Spill Pure-FP16 Wide Cooperative CTA (NG=2, 256 threads) for e4, m, d4!
// Uses 2-chunk bulk reduction (ONLY 2 barriers instead of 20!) and 0 B spills!
// =============================================================================
template <int C, int HEADS, int IN_MODE, int CIN, int CNEXT>
__device__ __forceinline__ void bpk_stage_wide2_f16_impl(const KStageArgs& a) {
    constexpr int NG = 2;
    constexpr int KT = C / 16;          // 8 (C=128) or 10 (C=160)
    constexpr int KT_HALF = KT / 2;     // 4 (C=128) or 5 (C=160) -> reduces HALF of all channels in 1 barrier!
    constexpr int HT = 4 * KT;
    constexpr int K_STRIDE = C / 2;
    constexpr int RED_STRIDE = 8 * KT_HALF; // 32 (C=128) or 40 (C=160)

    // Total static SMEM:
    //   e4 (C=128, KIN_MAP):    max(16 KB attn, 16 KB x1 + 16 KB red) = 32 KB!
    //   m  (C=160, KIN_MAP):    max(16 KB attn, 20 KB x1 + 20 KB red) = 40 KB!
    //   d4 (C=128, KIN_EXPAND): 16 KB sm_exp + max(16 KB attn, 16 KB red) = 32 KB!
    union Wide2Smem {
        struct {
            uint2 V[NG][4][4][32];
            uint2 K[NG][8][2][32];
        } attn;
        struct {
            alignas(16) uint32_t x1[IN_MODE == KIN_EXPAND ? 4 : (64 * K_STRIDE)];
            alignas(16) uint32_t red[NG][64 * RED_STRIDE];
        } post;
    };
    __shared__ alignas(16) Wide2Smem sm;
    __shared__ alignas(16) uint32_t sm_exp[IN_MODE == KIN_EXPAND ? (64 * K_STRIDE) : 4];

    const int tid  = threadIdx.x;
    const int grp  = tid >> 7;        // 0 or 1
    const int w    = (tid >> 5) & 3;  // 0 .. 3
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int bar_id = grp + 1;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    const int wa = int(blockIdx.x), wb = int(blockIdx.y);
    if (wa >= a.nwx || wb >= a.nwy) return;
    const int wx0 = 8 * wa - a.ox;
    const int wy0 = 8 * wb - a.oy;

    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int tx0 = wx0 + (tok0 & 7), ty0 = wy0 + (tok0 >> 3);
    const int tx1 = wx0 + (tok1 & 7), ty1 = wy0 + (tok1 >> 3);
    const bool in0 = (tx0 >= 0 && tx0 < a.W && ty0 >= 0 && ty0 < a.H);
    const bool in1 = (tx1 >= 0 && tx1 < a.W && ty1 >= 0 && ty1 < a.H);
    const int mx0 = k_mirror(tx0, a.W), my0 = k_mirror(ty0, a.H);
    const int mx1 = k_mirror(tx1, a.W), my1 = k_mirror(ty1, a.H);

    uint4 n_reg[KT];

    // --- Step 1: Load or Cooperative Expand+Skip ---
    if constexpr (IN_MODE == KIN_MAP) {
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * K_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * K_STRIDE;
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            n_reg[kt] = make_uint4(__ldg(&p0[8 * kt + t]), __ldg(&p1[8 * kt + t]),
                                   __ldg(&p0[8 * kt + 4 + t]), __ldg(&p1[8 * kt + 4 + t]));
        }
    } else {
        constexpr int CIN_KT = CIN / 16;
        constexpr int CIN_STRIDE = CIN / 2;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int c_tok0 = g, c_tok1 = g + 8;
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* cp0 = x_in + size_t(k_mirror(cy0 + (c_tok0 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok0 & 3), a.cw)) * CIN_STRIDE;
        const uint32_t* cp1 = x_in + size_t(k_mirror(cy0 + (c_tok1 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok1 & 3), a.cw)) * CIN_STRIDE;
        uint4 c_reg[CIN_KT];
        #pragma unroll
        for (int kt = 0; kt < CIN_KT; ++kt) {
            c_reg[kt] = make_uint4(__ldg(&cp0[8 * kt + t]), __ldg(&cp1[8 * kt + t]),
                                   __ldg(&cp0[8 * kt + 4 + t]), __ldg(&cp1[8 * kt + 4 + t]));
        }
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0, ftok1 = wrow1 * 8 + wcol1;
        const uint32_t* skip_ptr = reinterpret_cast<const uint32_t*>(a.x_skip);
        const uint32_t* sp0 = skip_ptr + size_t(k_mirror(wy0 + wrow0, a.H) * a.W + k_mirror(wx0 + wcol0, a.W)) * K_STRIDE;
        const uint32_t* sp1 = skip_ptr + size_t(k_mirror(wy0 + wrow1, a.H) * a.W + k_mirror(wx0 + wcol1, a.W)) * K_STRIDE;
        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = grp; ct < KT; ct += NG) {
            const int nt = w * KT + ct;
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bx[8 * nt + t]), __ldg(&bx[8 * nt + 4 + t]));
            #pragma unroll
            for (int kt = 0; kt < CIN_KT; ++kt) acc.mma(c_reg[kt], __ldg(&Wx[(nt * CIN_KT + kt) * 32 + lane]));
            uint4 sv = make_uint4(__ldg(&sp0[8 * ct + t]), __ldg(&sp1[8 * ct + t]),
                                  __ldg(&sp0[8 * ct + 4 + t]), __ldg(&sp1[8 * ct + 4 + t]));
            uint4 xv = add_tile_h2(acc.to_h2(), sv);
            sm_exp[ftok0 * K_STRIDE + 8 * ct + t]     = xv.x;
            sm_exp[ftok1 * K_STRIDE + 8 * ct + t]     = xv.y;
            sm_exp[ftok0 * K_STRIDE + 8 * ct + 4 + t] = xv.z;
            sm_exp[ftok1 * K_STRIDE + 8 * ct + 4 + t] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            n_reg[kt] = ldmatrix_x4_b16(&sm_exp[lm_tok * K_STRIDE + 8 * kt + lm_col]);
        }
    }

    // --- Step 2: RMSNorm (FP16x2 sum-of-squares) ---
    {
        __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            __half2 h0 = *reinterpret_cast<__half2*>(&n_reg[kt].x), h1 = *reinterpret_cast<__half2*>(&n_reg[kt].y);
            __half2 h2 = *reinterpret_cast<__half2*>(&n_reg[kt].z), h3 = *reinterpret_cast<__half2*>(&n_reg[kt].w);
            acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
            acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
        }
        float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
        float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
        __half2 r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
        __half2 r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t gl = __ldg(&g1[8 * kt + t]), gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl), g_hi = *reinterpret_cast<__half2*>(&gh);
            __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].x), __hmul2(r0, g_lo));
            __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].y), __hmul2(r1, g_lo));
            __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].z), __hmul2(r0, g_hi));
            __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].w), __hmul2(r1, g_hi));
            n_reg[kt] = make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                                   *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
        }
    }

    // --- Step 3: Split-Head Softmax Attention + Partial Wo (2 groups in parallel!) ---
    TileAcc<true> wo_acc[KT];
    if (grp == 0) {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) wo_acc[kt].load_bias(__ldg(&bo[8 * kt + t]), __ldg(&bo[8 * kt + 4 + t]));
    } else {
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) wo_acc[kt].zero();
    }

    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = 3 * 2 * KT;

    for (int h = grp; h < HEADS; h += NG) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 q_reg[2];
        {
            TileAcc<true> qa0, qa1; qa0.zero(); qa1.zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 nv = n_reg[kt];
                qa0.mma(nv, __ldg(&w_h[(0 * KT + kt) * 32 + lane]));
                qa1.mma(nv, __ldg(&w_h[(1 * KT + kt) * 32 + lane]));
            }
            q_reg[0] = qa0.to_h2(); q_reg[1] = qa1.to_h2();
        }
        {
            const uint4* wk = w_h + (2 * KT) * 32;
            TileAcc<true> ka0, ka1; ka0.zero(); ka1.zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 nv = n_reg[kt];
                ka0.mma(nv, __ldg(&wk[(0 * KT + kt) * 32 + lane]));
                ka1.mma(nv, __ldg(&wk[(1 * KT + kt) * 32 + lane]));
            }
            uint4 kv0 = ka0.to_h2(), kv1 = ka1.to_h2();
            sm.attn.K[grp][2 * w + 0][0][lane] = make_uint2(kv0.x, kv0.z);
            sm.attn.K[grp][2 * w + 1][0][lane] = make_uint2(kv0.y, kv0.w);
            sm.attn.K[grp][2 * w + 0][1][lane] = make_uint2(kv1.x, kv1.z);
            sm.attn.K[grp][2 * w + 1][1][lane] = make_uint2(kv1.y, kv1.w);
        }
        {
            const uint4* wv = w_h + (4 * KT) * 32;
            TileAcc<true> va0, va1; va0.zero(); va1.zero();
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 nv = n_reg[kt];
                va0.mma(nv, __ldg(&wv[(0 * KT + kt) * 32 + lane]));
                va1.mma(nv, __ldg(&wv[(1 * KT + kt) * 32 + lane]));
            }
            uint4 vv0 = va0.to_h2(), vv1 = va1.to_h2();
            sm.attn.V[grp][w][0][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv0.x), movmatrix_m8n8_trans_b16(vv0.y));
            sm.attn.V[grp][w][1][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv0.z), movmatrix_m8n8_trans_b16(vv0.w));
            sm.attn.V[grp][w][2][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv1.x), movmatrix_m8n8_trans_b16(vv1.y));
            sm.attn.V[grp][w][3][lane] = make_uint2(movmatrix_m8n8_trans_b16(vv1.z), movmatrix_m8n8_trans_b16(vv1.w));
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");

        uint4 wh[4];
        __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
        const uint32_t cM4 = 0xC400C400u; // -4.0h shift -> zero FP16 overflow!
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            TileAcc<true> sc;
            sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
            sc.mma_half(q_reg[0], sm.attn.K[grp][2 * st + 0][0][lane], sm.attn.K[grp][2 * st + 1][0][lane]);
            sc.mma_half(q_reg[1], sm.attn.K[grp][2 * st + 0][1][lane], sm.attn.K[grp][2 * st + 1][1][lane]);
            uint4 s = sc.to_h2();
            uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
            uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
            uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
            uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
            wh[st] = make_uint4(w0, w1, w2, w3);
            sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
            sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
        }
        float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
        float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
        __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
        __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
        TileAcc<true> z_acc[2];
        z_acc[0].zero(); z_acc[1].zero();
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            __half2 a0 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].x), sc0);
            __half2 a1 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].y), sc1);
            __half2 a2 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].z), sc0);
            __half2 a3 = __hmul2(*reinterpret_cast<__half2*>(&wh[st].w), sc1);
            uint4 At = make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                  *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
            z_acc[0].mma_half(At, sm.attn.V[grp][st][0][lane], sm.attn.V[grp][st][1][lane]);
            z_acc[1].mma_half(At, sm.attn.V[grp][st][2][lane], sm.attn.V[grp][st][3][lane]);
        }
        uint4 z0 = z_acc[0].to_h2(), z1 = z_acc[1].to_h2();
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            wo_acc[nt].mma(z0, __ldg(&w_wo[((2 * h + 0) * KT + nt) * 32 + lane]));
            wo_acc[nt].mma(z1, __ldg(&w_wo[((2 * h + 1) * KT + nt) * 32 + lane]));
        }
        if (h + NG < HEADS) asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
    }

    // --- Step 4: Bulk 2-Chunk Cross-Group Reduction of Wo (ONLY 2 BARRIERS!) + Scale g2 ---
    uint32_t* x1_sm = (IN_MODE == KIN_EXPAND) ? sm_exp : sm.post.x1;
    __syncthreads();
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * K_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * K_STRIDE;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k_base = half * KT_HALF;
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                uint4 wv = wo_acc[k_base + i].to_h2();
                sm.post.red[grp][tok0 * RED_STRIDE + 8 * i + t]     = wv.x;
                sm.post.red[grp][tok1 * RED_STRIDE + 8 * i + t]     = wv.y;
                sm.post.red[grp][tok0 * RED_STRIDE + 8 * i + 4 + t] = wv.z;
                sm.post.red[grp][tok1 * RED_STRIDE + 8 * i + 4 + t] = wv.w;
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                const int kt = k_base + i;
                uint4 v0 = ldmatrix_x4_b16(&sm.post.red[0][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 v1 = ldmatrix_x4_b16(&sm.post.red[1][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 sum = add_tile_h2(v0, v1);
                uint4 xo;
                if constexpr (IN_MODE == KIN_MAP) {
                    xo = make_uint4(__ldg(&p0[8 * kt + t]), __ldg(&p1[8 * kt + t]),
                                    __ldg(&p0[8 * kt + 4 + t]), __ldg(&p1[8 * kt + 4 + t]));
                } else {
                    xo = ldmatrix_x4_b16(&sm_exp[lm_tok * K_STRIDE + 8 * kt + lm_col]);
                }
                uint4 x1 = add_tile_h2(xo, sum);
                if constexpr (IN_MODE == KIN_EXPAND) __syncthreads();
                if (grp == 0) {
                    x1_sm[tok0 * K_STRIDE + 8 * kt + t]     = x1.x;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + t]     = x1.y;
                    x1_sm[tok0 * K_STRIDE + 8 * kt + 4 + t] = x1.z;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + 4 + t] = x1.w;
                }
                uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
                n_reg[kt] = make_uint4(mul_h2(x1.x, gl), mul_h2(x1.y, gl), mul_h2(x1.z, gh), mul_h2(x1.w, gh));
            }
            if (half == 0) __syncthreads();
        }
    }

    // --- Step 5: Split-MLP (2 groups x 2x Dual-Acc -> 4x shorter serial loop, 0 spills!) ---
    TileAcc<true> w2_acc[KT];
    if (grp == 0) {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) w2_acc[kt].load_bias(__ldg(&b2[8 * kt + t]), __ldg(&b2[8 * kt + 4 + t]));
    } else {
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) w2_acc[kt].zero();
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    #pragma unroll 1
    for (int hb = grp; hb < HT / 2; hb += NG) {
        const int ht0 = 2 * hb, ht1 = 2 * hb + 1;
        TileAcc<true> h0, h1;
        h0.load_bias(__ldg(&w_b1[8 * ht0 + t]), __ldg(&w_b1[8 * ht0 + 4 + t]));
        h1.load_bias(__ldg(&w_b1[8 * ht1 + t]), __ldg(&w_b1[8 * ht1 + 4 + t]));
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 nv = n_reg[kt];
            h0.mma(nv, __ldg(&w_w1[(ht0 * KT + kt) * 32 + lane]));
            h1.mma(nv, __ldg(&w_w1[(ht1 * KT + kt) * 32 + lane]));
        }
        uint4 ha0 = act_tile_h2(h0.to_h2());
        uint4 ha1 = act_tile_h2(h1.to_h2());
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            w2_acc[nt].mma(ha0, __ldg(&w_w2[(ht0 * KT + nt) * 32 + lane]));
            w2_acc[nt].mma(ha1, __ldg(&w_w2[(ht1 * KT + nt) * 32 + lane]));
        }
    }

    // --- Step 6: Bulk 2-Chunk Reduction of W2 (ONLY 2 BARRIERS!) + Store x_block ---
    __syncthreads();
    uint32_t* x_blk = reinterpret_cast<uint32_t*>(a.x_block);
    uint32_t* d0 = x_blk + size_t(ty0 * a.W + tx0) * K_STRIDE;
    uint32_t* d1 = x_blk + size_t(ty1 * a.W + tx1) * K_STRIDE;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k_base = half * KT_HALF;
        #pragma unroll
        for (int i = 0; i < KT_HALF; ++i) {
            uint4 wv = w2_acc[k_base + i].to_h2();
            sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + t]     = wv.x;
            sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + t]     = wv.y;
            sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + 4 + t] = wv.z;
            sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + 4 + t] = wv.w;
        }
        __syncthreads();
        if (grp == 0) {
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                const int kt = k_base + i;
                uint4 v0 = ldmatrix_x4_b16(&sm.u.red[0][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 v1 = ldmatrix_x4_b16(&sm.u.red[1][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 sum = add_tile_h2(v0, v1);
                uint4 x1 = ldmatrix_x4_b16(&x1_sm[lm_tok * K_STRIDE + 8 * kt + lm_col]);
                uint4 x2 = add_tile_h2(x1, sum);
                if (in0) { d0[8 * kt + t] = x2.x; d0[8 * kt + 4 + t] = x2.z; }
                if (in1) { d1[8 * kt + t] = x2.y; d1[8 * kt + 4 + t] = x2.w; }
                if constexpr (CNEXT > 0) {
                    x1_sm[tok0 * K_STRIDE + 8 * kt + t]     = in0 ? x2.x : 0u;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + t]     = in1 ? x2.y : 0u;
                    x1_sm[tok0 * K_STRIDE + 8 * kt + 4 + t] = in0 ? x2.z : 0u;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + 4 + t] = in1 ? x2.w : 0u;
                }
            }
        }
        __syncthreads();
    }

    // --- Step 7: Cooperative Encoder 2x2 Merge across all 8 warps! ---
    if constexpr (CNEXT > 0) {
        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KT = 4 * KT;
        constexpr int M_STRIDE = CNEXT / 2;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int my0_m = g >> 2, mx0_m = g & 3;
        const int my1_m = (g + 8) >> 2, mx1_m = (g + 8) & 3;
        const int gx0_m = cx0 + mx0_m, gy0_m = cy0 + my0_m;
        const int gx1_m = cx0 + mx1_m, gy1_m = cy0 + my1_m;
        const bool min0 = (gx0_m >= 0 && gx0_m < a.cw && gy0_m >= 0 && gy0_m < a.ch);
        const bool min1 = (gx1_m >= 0 && gx1_m < a.cw && gy1_m >= 0 && gy1_m < a.ch);
        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* x_mrg = reinterpret_cast<uint32_t*>(a.x_merged);
        const int warp_id = grp * 4 + w;
        for (int nt = warp_id; nt < M_NT; nt += 8) {
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bm[8 * nt + t]), __ldg(&bm[8 * nt + 4 + t]));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_ctok = lane & 15;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int ct = 0; ct < KT; ++ct) {
                    uint4 xv = ldmatrix_x4_b16(&x1_sm[lm_wtok * K_STRIDE + 8 * ct + lm_col]);
                    acc.mma(xv, __ldg(&Wm[(nt * M_KT + s * KT + ct) * 32 + lane]));
                }
            }
            uint4 mv = acc.to_h2();
            if (min0) { uint32_t* dm0 = x_mrg + size_t(gy0_m * a.cw + gx0_m) * M_STRIDE; dm0[8 * nt + t] = mv.x; dm0[8 * nt + 4 + t] = mv.z; }
            if (min1) { uint32_t* dm1 = x_mrg + size_t(gy1_m * a.cw + gx1_m) * M_STRIDE; dm1[8 * nt + t] = mv.y; dm1[8 * nt + 4 + t] = mv.w; }
        }
    }
}

// =============================================================================
// 3b. High-Reuse G=2 (2 Horizontally-Adjacent Windows / CTA) SM 12.0 FP8 Stage Template
// Coalesced LDG.128/STG.128, ldmatrix_x4_b16, FP16x2 RMSNorm & -4.0h Softmax, 64x M/P scale!
// =============================================================================
template <int C, int HEADS, bool FIXED, int IN_MODE, int CIN, int CNEXT, bool HEAD>
__device__ __forceinline__ void bpk_stage_g2_fp8_impl(const KStageArgs& a) {
    constexpr int KT = C / 16;
    constexpr int KB = C / 32;
    constexpr int HB = 4 * KB;
    constexpr int K_STRIDE = C / 2;
    constexpr int FP8_STRIDE = C / 4;
    constexpr int FP8_U4 = C / 16; // = KT
    constexpr int SM_X_U32 = (HEAD ? (64 * 21) : ((IN_MODE != KIN_MAP) ? (64 * K_STRIDE) : (64 * FP8_STRIDE)));

    __shared__ alignas(16) uint32_t smem_V[2][4][32][4];                      // 4096 B
    __shared__ alignas(16) uint4    smem_K[FIXED ? 1 : 2][FIXED ? 1 : 4][32]; // 4096 B
    __shared__ alignas(16) uint32_t smem_X[2][SM_X_U32];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    // 2D Grid: ((nwx+1)/2, nwy, 1) -> winA & winB horizontally adjacent on SAME Y row!
    const int waA = 2 * int(blockIdx.x);
    const int wb  = int(blockIdx.y);
    if (waA >= a.nwx || wb >= a.nwy) return;
    const bool hasB = (waA + 1 < a.nwx);
    const int waB = hasB ? (waA + 1) : waA;

    const int wxA = 8 * waA - a.ox;
    const int wxB = 8 * waB - a.ox;
    const int wy  = 8 * wb  - a.oy;

    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int ty0 = wy + (tok0 >> 3), ty1 = wy + (tok1 >> 3);
    const bool inY0 = (ty0 >= 0 && ty0 < a.H);
    const bool inY1 = (ty1 >= 0 && ty1 < a.H);

    const int txA0 = wxA + (tok0 & 7), txA1 = wxA + (tok1 & 7);
    const bool inA0 = inY0 && (txA0 >= 0 && txA0 < a.W);
    const bool inA1 = inY1 && (txA1 >= 0 && txA1 < a.W);

    const int txB0 = wxB + (tok0 & 7), txB1 = wxB + (tok1 & 7);
    const bool inB0 = hasB && inY0 && (txB0 >= 0 && txB0 < a.W);
    const bool inB1 = hasB && inY1 && (txB1 >= 0 && txB1 < a.W);

    uint4 nA[KT], nB[KT];

    // --- Step 1: Coalesced LDG.128 Load / Embed / Expand+Skip for winA & winB ---
    if constexpr (IN_MODE == KIN_MAP) {
        // Coalesced LDG.128 of FP8 x_in into smem_X ONCE (reused in Step 4 Residual 1!)
        const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
        #pragma unroll
        for (int q = tid; q < 64 * FP8_U4; q += 128) {
            int ltok = q / FP8_U4, u4i = q % FP8_U4;
            int smy = k_mirror(wy + (ltok >> 3), a.H);
            int smxA = k_mirror(wxA + (ltok & 7), a.W);
            *reinterpret_cast<uint4*>(&smem_X[0][ltok * FP8_STRIDE + 4 * u4i]) =
                __ldg(&xin4[size_t(smy * a.W + smxA) * FP8_U4 + u4i]);
            int smxB = k_mirror(wxB + (ltok & 7), a.W);
            *reinterpret_cast<uint4*>(&smem_X[1][ltok * FP8_STRIDE + 4 * u4i]) =
                __ldg(&xin4[size_t(smy * a.W + smxB) * FP8_U4 + u4i]);
        }
        __syncthreads();
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 fA = ldmatrix_x4_b16(&smem_X[0][lm_tok * FP8_STRIDE + 8 * kb + lm_col]);
            uint4 fB = ldmatrix_x4_b16(&smem_X[1][lm_tok * FP8_STRIDE + 8 * kb + lm_col]);
            nA[2 * kb + 0] = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fA.x & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fA.y & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fA.x >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fA.y >> 16)));
            nA[2 * kb + 1] = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fA.z & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fA.w & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fA.z >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fA.w >> 16)));
            nB[2 * kb + 0] = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fB.x & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fB.y & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fB.x >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fB.y >> 16)));
            nB[2 * kb + 1] = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fB.z & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fB.w & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fB.z >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fB.w >> 16)));
        }
    } else if constexpr (IN_MODE == KIN_EMBED) {
        // Coalesced LDG.128 of FP16 x_in (CIN=16 -> 2 uint4/tok) into free smem_V (4096 B exact!) -> ldmatrix!
        uint32_t* sm_in = reinterpret_cast<uint32_t*>(smem_V);
        const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
        const int ltok = tid >> 1, u4i = tid & 1; // 128 threads = 64 tokens x 2 uint4 exact!
        const int smy = k_mirror(wy + (ltok >> 3), a.H);
        const int smxA = k_mirror(wxA + (ltok & 7), a.W);
        const int smxB = k_mirror(wxB + (ltok & 7), a.W);
        *reinterpret_cast<uint4*>(&sm_in[(0 * 64 + ltok) * 8 + 4 * u4i]) = __ldg(&xin4[size_t(smy * a.W + smxA) * 2 + u4i]);
        *reinterpret_cast<uint4*>(&sm_in[(1 * 64 + ltok) * 8 + 4 * u4i]) = __ldg(&xin4[size_t(smy * a.W + smxB) * 2 + u4i]);
        __syncthreads();

        uint4 xA = ldmatrix_x4_b16(&sm_in[(0 * 64 + lm_tok) * 8 + lm_col]);
        uint4 xB = ldmatrix_x4_b16(&sm_in[(1 * 64 + lm_tok) * 8 + lm_col]);
        const uint4* We = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* be = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint32_t bl = __ldg(&be[8 * nt + t]), bh = __ldg(&be[8 * nt + 4 + t]);
            uint4 wt = __ldg(&We[nt * 32 + lane]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            aA.mma(xA, wt); aB.mma(xB, wt);
            uint4 vA = relu_tile_h2(aA.to_h2()), vB = relu_tile_h2(aB.to_h2());
            nA[nt] = vA; nB[nt] = vB;
            smem_X[0][tok0 * K_STRIDE + 8 * nt + t]     = vA.x;
            smem_X[0][tok1 * K_STRIDE + 8 * nt + t]     = vA.y;
            smem_X[0][tok0 * K_STRIDE + 8 * nt + 4 + t] = vA.z;
            smem_X[0][tok1 * K_STRIDE + 8 * nt + 4 + t] = vA.w;
            smem_X[1][tok0 * K_STRIDE + 8 * nt + t]     = vB.x;
            smem_X[1][tok1 * K_STRIDE + 8 * nt + t]     = vB.y;
            smem_X[1][tok0 * K_STRIDE + 8 * nt + 4 + t] = vB.z;
            smem_X[1][tok1 * K_STRIDE + 8 * nt + 4 + t] = vB.w;
        }
        __syncthreads(); // ensure sm_in reads complete before Step 3 writes smem_V
    } else {
        // KIN_EXPAND: Coalesced LDG.128 for coarse x_in (-> free smem_V, eliminates 4x redundant warp loads!)
        // + direct inline FP8 x_skip load (ZERO extra SMEM write!)
        constexpr int CIN_KB = CIN / 32;
        constexpr int CIN_STRIDE = CIN / 4; // 16 for CIN=64 (16B-aligned!)
        constexpr int CIN_U4 = CIN / 16;    // 4 for CIN=64
        uint32_t* sm_c = reinterpret_cast<uint32_t*>(smem_V);
        {
            const int cy0 = k_floor2(wy);
            const int cxA0 = k_floor2(wxA), cxB0 = k_floor2(wxB);
            const uint4* xin4 = reinterpret_cast<const uint4*>(a.x_in);
            // Lanes 0..63 load winA, lanes 64..127 load winB (supports CIN=64 and CIN=96!)
            const int wi_c = tid >> 6;
            #pragma unroll
            for (int q = (tid & 63); q < 16 * CIN_U4; q += 64) {
                const int ctok = q / CIN_U4, u4i = q % CIN_U4;
                const int cmy = k_mirror(cy0 + (ctok >> 2), a.ch);
                const int cmx = k_mirror((wi_c == 0 ? cxA0 : cxB0) + (ctok & 3), a.cw);
                *reinterpret_cast<uint4*>(&sm_c[(wi_c * 16 + ctok) * CIN_STRIDE + 4 * u4i]) =
                    __ldg(&xin4[size_t(cmy * a.cw + cmx) * CIN_U4 + u4i]);
            }
        }
        __syncthreads();

        const int c_tok0 = g, c_tok1 = g + 8;
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0, ftok1 = wrow1 * 8 + wcol1;
        const int lm_ctok = lane & 15;

        const uint32_t* skip_ptr = reinterpret_cast<const uint32_t*>(a.x_skip);
        const int smy0 = k_mirror(wy + wrow0, a.H), smy1 = k_mirror(wy + wrow1, a.H);
        const uint32_t* spA0 = skip_ptr + size_t(smy0 * a.W + k_mirror(wxA + wcol0, a.W)) * FP8_STRIDE;
        const uint32_t* spA1 = skip_ptr + size_t(smy1 * a.W + k_mirror(wxA + wcol1, a.W)) * FP8_STRIDE;
        const uint32_t* spB0 = skip_ptr + size_t(smy0 * a.W + k_mirror(wxB + wcol0, a.W)) * FP8_STRIDE;
        const uint32_t* spB1 = skip_ptr + size_t(smy1 * a.W + k_mirror(wxB + wcol1, a.W)) * FP8_STRIDE;

        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = 0; ct < KT; ++ct) {
            const int nt = w * KT + ct;
            uint32_t bl = __ldg(&bx[8 * nt + t]), bh = __ldg(&bx[8 * nt + 4 + t]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            #pragma unroll
            for (int kb = 0; kb < CIN_KB; ++kb) {
                uint4 wt = __ldg(&Wx[(nt * CIN_KB + kb) * 32 + lane]);
                uint4 cA_k = ldmatrix_x4_b16(&sm_c[(0 * 16 + lm_ctok) * CIN_STRIDE + 8 * kb + lm_col]);
                uint4 cB_k = ldmatrix_x4_b16(&sm_c[(1 * 16 + lm_ctok) * CIN_STRIDE + 8 * kb + lm_col]);
                aA.mma_fp8(cA_k, wt);
                aB.mma_fp8(cB_k, wt);
            }
            uint32_t sA0 = __ldg(&spA0[4 * ct + t]), sA1 = __ldg(&spA1[4 * ct + t]);
            uint32_t sB0 = __ldg(&spB0[4 * ct + t]), sB1 = __ldg(&spB1[4 * ct + t]);
            uint4 svA = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(sA0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(sA1 & 0xFFFFu)),
                                   cvt_e4m3x2_to_f16x2(uint16_t(sA0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(sA1 >> 16)));
            uint4 svB = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(sB0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(sB1 & 0xFFFFu)),
                                   cvt_e4m3x2_to_f16x2(uint16_t(sB0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(sB1 >> 16)));
            uint4 xvA = add_tile_h2(aA.to_h2(), svA);
            uint4 xvB = add_tile_h2(aB.to_h2(), svB);
            smem_X[0][ftok0 * K_STRIDE + 8 * ct + t]     = xvA.x;
            smem_X[0][ftok1 * K_STRIDE + 8 * ct + t]     = xvA.y;
            smem_X[0][ftok0 * K_STRIDE + 8 * ct + 4 + t] = xvA.z;
            smem_X[0][ftok1 * K_STRIDE + 8 * ct + 4 + t] = xvA.w;
            smem_X[1][ftok0 * K_STRIDE + 8 * ct + t]     = xvB.x;
            smem_X[1][ftok1 * K_STRIDE + 8 * ct + t]     = xvB.y;
            smem_X[1][ftok0 * K_STRIDE + 8 * ct + 4 + t] = xvB.z;
            smem_X[1][ftok1 * K_STRIDE + 8 * ct + 4 + t] = xvB.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            nA[kt] = ldmatrix_x4_b16(&smem_X[0][lm_tok * K_STRIDE + 8 * kt + lm_col]);
            nB[kt] = ldmatrix_x4_b16(&smem_X[1][lm_tok * K_STRIDE + 8 * kt + lm_col]);
        }
    }

    // --- Step 2: FP16x2 RMSNorm + FP8 Pack (single g1 load shared across winA & winB!) ---
    uint4 nA_fp8[KB], nB_fp8[KB];
    {
        auto calc_r = [&](const uint4 nr[KT], __half2& r0, __half2& r1) {
            __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                __half2 h0 = *reinterpret_cast<const __half2*>(&nr[kt].x), h1 = *reinterpret_cast<const __half2*>(&nr[kt].y);
                __half2 h2 = *reinterpret_cast<const __half2*>(&nr[kt].z), h3 = *reinterpret_cast<const __half2*>(&nr[kt].w);
                acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
                acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
            }
            float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
            float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
            float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
            r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
            r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        };
        __half2 rA0, rA1, rB0, rB1;
        calc_r(nA, rA0, rA1);
        calc_r(nB, rB0, rB1);
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        auto sc_pair = [&](const uint4& nr, __half2 r0, __half2 r1, __half2 g_lo, __half2 g_hi) -> uint4 {
            __half2 n0 = __hmul2(*reinterpret_cast<const __half2*>(&nr.x), __hmul2(r0, g_lo));
            __half2 n1 = __hmul2(*reinterpret_cast<const __half2*>(&nr.y), __hmul2(r1, g_lo));
            __half2 n2 = __hmul2(*reinterpret_cast<const __half2*>(&nr.z), __hmul2(r0, g_hi));
            __half2 n3 = __hmul2(*reinterpret_cast<const __half2*>(&nr.w), __hmul2(r1, g_hi));
            return make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                              *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
        };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t gl0 = __ldg(&g1[16 * kb + t]),     gh0 = __ldg(&g1[16 * kb + 4 + t]);
            uint32_t gl1 = __ldg(&g1[16 * kb + 8 + t]), gh1 = __ldg(&g1[16 * kb + 12 + t]);
            __half2 g0l = *reinterpret_cast<__half2*>(&gl0), g0h = *reinterpret_cast<__half2*>(&gh0);
            __half2 g1l = *reinterpret_cast<__half2*>(&gl1), g1h = *reinterpret_cast<__half2*>(&gh1);
            nA_fp8[kb] = pack_2tiles_to_fp8(sc_pair(nA[2 * kb], rA0, rA1, g0l, g0h), sc_pair(nA[2 * kb + 1], rA0, rA1, g1l, g1h));
            nB_fp8[kb] = pack_2tiles_to_fp8(sc_pair(nB[2 * kb], rB0, rB1, g0l, g0h), sc_pair(nB[2 * kb + 1], rB0, rB1, g1l, g1h));
        }
    }

    // --- Step 3: Multi-Head Token Mixing + Streaming Wo (2x Weight & M Reuse, 64x M/P scale!) ---
    TileAcc<true> woA[KT], woB[KT];
    {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&bo[8 * kt + t]), bh = __ldg(&bo[8 * kt + 4 + t]);
            woA[kt].load_bias(bl, bh);
            woB[kt].load_bias(bl, bh);
        }
    }
    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = (FIXED ? 1 : 3) * 2 * KB;

    for (int h = 0; h < HEADS; ++h) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 qA_fp8 = make_uint4(0, 0, 0, 0), qB_fp8 = make_uint4(0, 0, 0, 0);

        if constexpr (!FIXED) {
            uint4 qA[2], qB[2];
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> aA, aB; aA.zero(); aB.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 wt = __ldg(&w_h[(ct * KB + kb) * 32 + lane]);
                    aA.mma_fp8(nA_fp8[kb], wt); aB.mma_fp8(nB_fp8[kb], wt);
                }
                qA[ct] = aA.to_h2(); qB[ct] = aB.to_h2();
            }
            qA_fp8 = pack_2tiles_to_fp8(qA[0], qA[1]);
            qB_fp8 = pack_2tiles_to_fp8(qB[0], qB[1]);

            const uint4* wk = w_h + (2 * KB) * 32;
            uint4 kA[2], kB[2];
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> aA, aB; aA.zero(); aB.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 wt = __ldg(&wk[(ct * KB + kb) * 32 + lane]);
                    aA.mma_fp8(nA_fp8[kb], wt); aB.mma_fp8(nB_fp8[kb], wt);
                }
                kA[ct] = aA.to_h2(); kB[ct] = aB.to_h2();
            }
            uint4 kfA = pack_2tiles_to_fp8(kA[0], kA[1]);
            uint4 kfB = pack_2tiles_to_fp8(kB[0], kB[1]);
            smem_K[0][w][lane] = make_uint4(kfA.x, kfA.z, kfA.y, kfA.w);
            smem_K[1][w][lane] = make_uint4(kfB.x, kfB.z, kfB.y, kfB.w);
        }

        const uint4* wv = FIXED ? w_h : (w_h + (4 * KB) * 32);
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            TileAcc<true> aA, aB; aA.zero(); aB.zero();
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 wt = __ldg(&wv[(ct * KB + kb) * 32 + lane]);
                aA.mma_fp8(nA_fp8[kb], wt); aB.mma_fp8(nB_fp8[kb], wt);
            }
            store_v_tile_fp8(smem_V[0], w, ct, aA.to_h2(), lane);
            store_v_tile_fp8(smem_V[1], w, ct, aB.to_h2(), lane);
        }
        __syncthreads();

        TileAcc<true> zA[2], zB[2];
        zA[0].zero(); zA[1].zero(); zB[0].zero(); zB[1].zero();
        if constexpr (FIXED) {
            #pragma unroll
            for (int kb = 0; kb < 2; ++kb) {
                uint4 A = __ldg(&w_mix[((h * 8 + w * 2 + kb) * 32) + lane]);
                zA[0].mma_fp8(A, load_v_b_fp8(smem_V[0], kb, 0, g, t));
                zA[1].mma_fp8(A, load_v_b_fp8(smem_V[0], kb, 1, g, t));
                zB[0].mma_fp8(A, load_v_b_fp8(smem_V[1], kb, 0, g, t));
                zB[1].mma_fp8(A, load_v_b_fp8(smem_V[1], kb, 1, g, t));
            }
        } else {
            const uint32_t cM4 = 0xC400C400u; // -4.0h shift -> FP16x2 Softmax!
            auto run_smx = [&](int wi, uint4 q_fp8, TileAcc<true> z_out[2]) {
                uint4 wh[4];
                __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
                #pragma unroll
                for (int st = 0; st < 4; ++st) {
                    TileAcc<true> sc;
                    sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
                    sc.mma_fp8(q_fp8, smem_K[wi][st][lane]);
                    uint4 s = sc.to_h2();
                    uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
                    uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
                    uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
                    uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
                    wh[st] = make_uint4(w0, w1, w2, w3);
                    sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
                    sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
                }
                float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
                float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
                sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
                __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
                __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
                const __half2 h64 = __float2half2_rn(64.0f);
                auto sc_wh = [&](uint4 wv) -> uint4 {
                    __half2 a0 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.x), sc0), h64);
                    __half2 a1 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.y), sc1), h64);
                    __half2 a2 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.z), sc0), h64);
                    __half2 a3 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.w), sc1), h64);
                    return make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                      *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
                };
                #pragma unroll
                for (int kb = 0; kb < 2; ++kb) {
                    uint4 P_fp8 = pack_2tiles_to_fp8(sc_wh(wh[2 * kb]), sc_wh(wh[2 * kb + 1]));
                    z_out[0].mma_fp8(P_fp8, load_v_b_fp8(smem_V[wi], kb, 0, g, t));
                    z_out[1].mma_fp8(P_fp8, load_v_b_fp8(smem_V[wi], kb, 1, g, t));
                }
            };
            run_smx(0, qA_fp8, zA);
            run_smx(1, qB_fp8, zB);
        }

        const uint32_t inv_sc = 0x24002400u; // 1/64 for BOTH FIXED M*64 and Softmax P*64!
        uint4 zA_fp8 = pack_2tiles_to_fp8(scale_tile_h2(zA[0].to_h2(), inv_sc), scale_tile_h2(zA[1].to_h2(), inv_sc));
        uint4 zB_fp8 = pack_2tiles_to_fp8(scale_tile_h2(zB[0].to_h2(), inv_sc), scale_tile_h2(zB[1].to_h2(), inv_sc));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 wt = __ldg(&w_wo[(h * KT + nt) * 32 + lane]);
            woA[nt].mma_fp8(zA_fp8, wt);
            woB[nt].mma_fp8(zB_fp8, wt);
        }
        if (h + 1 < HEADS) __syncthreads();
    }

    // --- Step 4: Residual 1 (from smem_X via ldmatrix!) + Scale (g2) -> FP8 Pack ---
    uint4 x1A[KT], x1B[KT];
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        if constexpr (IN_MODE == KIN_MAP) {
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                uint4 fA = ldmatrix_x4_b16(&smem_X[0][lm_tok * FP8_STRIDE + 8 * kb + lm_col]);
                uint4 fB = ldmatrix_x4_b16(&smem_X[1][lm_tok * FP8_STRIDE + 8 * kb + lm_col]);
                uint4 xoA0 = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fA.x & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fA.y & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fA.x >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fA.y >> 16)));
                uint4 xoA1 = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fA.z & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fA.w & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fA.z >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fA.w >> 16)));
                uint4 xoB0 = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fB.x & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fB.y & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fB.x >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fB.y >> 16)));
                uint4 xoB1 = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(fB.z & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(fB.w & 0xFFFFu)),
                                        cvt_e4m3x2_to_f16x2(uint16_t(fB.z >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(fB.w >> 16)));
                const int k0 = 2 * kb, k1 = 2 * kb + 1;
                x1A[k0] = add_tile_h2(xoA0, woA[k0].to_h2()); x1A[k1] = add_tile_h2(xoA1, woA[k1].to_h2());
                x1B[k0] = add_tile_h2(xoB0, woB[k0].to_h2()); x1B[k1] = add_tile_h2(xoB1, woB[k1].to_h2());
                uint32_t gl0 = __ldg(&g2[8 * k0 + t]), gh0 = __ldg(&g2[8 * k0 + 4 + t]);
                uint32_t gl1 = __ldg(&g2[8 * k1 + t]), gh1 = __ldg(&g2[8 * k1 + 4 + t]);
                uint4 sA0 = make_uint4(mul_h2(x1A[k0].x, gl0), mul_h2(x1A[k0].y, gl0), mul_h2(x1A[k0].z, gh0), mul_h2(x1A[k0].w, gh0));
                uint4 sA1 = make_uint4(mul_h2(x1A[k1].x, gl1), mul_h2(x1A[k1].y, gl1), mul_h2(x1A[k1].z, gh1), mul_h2(x1A[k1].w, gh1));
                uint4 sB0 = make_uint4(mul_h2(x1B[k0].x, gl0), mul_h2(x1B[k0].y, gl0), mul_h2(x1B[k0].z, gh0), mul_h2(x1B[k0].w, gh0));
                uint4 sB1 = make_uint4(mul_h2(x1B[k1].x, gl1), mul_h2(x1B[k1].y, gl1), mul_h2(x1B[k1].z, gh1), mul_h2(x1B[k1].w, gh1));
                nA_fp8[kb] = pack_2tiles_to_fp8(sA0, sA1);
                nB_fp8[kb] = pack_2tiles_to_fp8(sB0, sB1);
            }
        } else {
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint4 xoA = ldmatrix_x4_b16(&smem_X[0][lm_tok * K_STRIDE + 8 * kt + lm_col]);
                uint4 xoB = ldmatrix_x4_b16(&smem_X[1][lm_tok * K_STRIDE + 8 * kt + lm_col]);
                x1A[kt] = add_tile_h2(xoA, woA[kt].to_h2());
                x1B[kt] = add_tile_h2(xoB, woB[kt].to_h2());
                uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
                nA[kt] = make_uint4(mul_h2(x1A[kt].x, gl), mul_h2(x1A[kt].y, gl), mul_h2(x1A[kt].z, gh), mul_h2(x1A[kt].w, gh));
                nB[kt] = make_uint4(mul_h2(x1B[kt].x, gl), mul_h2(x1B[kt].y, gl), mul_h2(x1B[kt].z, gh), mul_h2(x1B[kt].w, gh));
            }
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) {
                nA_fp8[kb] = pack_2tiles_to_fp8(nA[2 * kb], nA[2 * kb + 1]);
                nB_fp8[kb] = pack_2tiles_to_fp8(nB[2 * kb], nB[2 * kb + 1]);
            }
        }
    }

    // --- Step 5: MLP (W1 -> act_k -> W2) with 2x Weight Reuse! ---
    TileAcc<true> w2A[KT], w2B[KT];
    {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint32_t bl = __ldg(&b2[8 * kt + t]), bh = __ldg(&b2[8 * kt + 4 + t]);
            w2A[kt].load_bias(bl, bh); w2B[kt].load_bias(bl, bh);
        }
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    #pragma unroll 1
    for (int hb = 0; hb < HB; ++hb) {
        const int ht0 = 2 * hb, ht1 = 2 * hb + 1;
        uint32_t b0l = __ldg(&w_b1[8 * ht0 + t]), b0h = __ldg(&w_b1[8 * ht0 + 4 + t]);
        uint32_t b1l = __ldg(&w_b1[8 * ht1 + t]), b1h = __ldg(&w_b1[8 * ht1 + 4 + t]);
        TileAcc<true> hA0, hA1, hB0, hB1;
        hA0.load_bias(b0l, b0h); hB0.load_bias(b0l, b0h);
        hA1.load_bias(b1l, b1h); hB1.load_bias(b1l, b1h);
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 wt0 = __ldg(&w_w1[(ht0 * KB + kb) * 32 + lane]);
            uint4 wt1 = __ldg(&w_w1[(ht1 * KB + kb) * 32 + lane]);
            hA0.mma_fp8(nA_fp8[kb], wt0); hB0.mma_fp8(nB_fp8[kb], wt0);
            hA1.mma_fp8(nA_fp8[kb], wt1); hB1.mma_fp8(nB_fp8[kb], wt1);
        }
        uint4 hA_fp8 = pack_2tiles_to_fp8(act_tile_h2(hA0.to_h2()), act_tile_h2(hA1.to_h2()));
        uint4 hB_fp8 = pack_2tiles_to_fp8(act_tile_h2(hB0.to_h2()), act_tile_h2(hB1.to_h2()));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            uint4 wt = __ldg(&w_w2[(hb * KT + nt) * 32 + lane]);
            w2A[nt].mma_fp8(hA_fp8, wt);
            w2B[nt].mma_fp8(hB_fp8, wt);
        }
    }

    uint4 x2A[KT], x2B[KT];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        x2A[kt] = add_tile_h2(x1A[kt], w2A[kt].to_h2());
        x2B[kt] = add_tile_h2(x1B[kt], w2B[kt].to_h2());
    }

    // --- Step 6 + 7a: Coalesced STG.128 for x_block (FP8) + Encoder 2x2 Merge & Coalesced STG.128 x_merged! ---
    if constexpr (!HEAD) {
        __syncthreads(); // ensure Step 4 smem_X reads complete
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            smem_X[0][tok0 * FP8_STRIDE + 4 * kt + t] = inA0 ? cvt_f16x4_to_e4m3x4(x2A[kt].x, x2A[kt].z) : 0u;
            smem_X[0][tok1 * FP8_STRIDE + 4 * kt + t] = inA1 ? cvt_f16x4_to_e4m3x4(x2A[kt].y, x2A[kt].w) : 0u;
            smem_X[1][tok0 * FP8_STRIDE + 4 * kt + t] = inB0 ? cvt_f16x4_to_e4m3x4(x2B[kt].x, x2B[kt].z) : 0u;
            smem_X[1][tok1 * FP8_STRIDE + 4 * kt + t] = inB1 ? cvt_f16x4_to_e4m3x4(x2B[kt].y, x2B[kt].w) : 0u;
        }
        __syncthreads();
        uint4* x_blk4 = reinterpret_cast<uint4*>(a.x_block);
        #pragma unroll
        for (int q = tid; q < 64 * FP8_U4; q += 128) {
            int ltok = q / FP8_U4, u4i = q % FP8_U4;
            int gy = wy + (ltok >> 3);
            if (gy >= 0 && gy < a.H) {
                int gxA = wxA + (ltok & 7);
                if (gxA >= 0 && gxA < a.W) {
                    x_blk4[size_t(gy * a.W + gxA) * FP8_U4 + u4i] =
                        *reinterpret_cast<const uint4*>(&smem_X[0][ltok * FP8_STRIDE + 4 * u4i]);
                }
                if (hasB) {
                    int gxB = wxB + (ltok & 7);
                    if (gxB >= 0 && gxB < a.W) {
                        x_blk4[size_t(gy * a.W + gxB) * FP8_U4 + u4i] =
                            *reinterpret_cast<const uint4*>(&smem_X[1][ltok * FP8_STRIDE + 4 * u4i]);
                    }
                }
            }
        }
    }

    if constexpr (CNEXT > 0) {
        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KB = 4 * KB;
        constexpr int M_STRIDE = CNEXT / 4; // 16 for CNEXT=64
        constexpr int M_U4 = CNEXT / 16;    // 4 for CNEXT=64
        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* sm_mrg = reinterpret_cast<uint32_t*>(smem_V); // 2*16*16*4 = 2048 B <= 4096 B!
        const int ctok0 = g, ctok1 = g + 8;
        const int lm_ctok = lane & 15;

        for (int nt = w; nt < M_NT; nt += 4) {
            uint32_t bl = __ldg(&bm[8 * nt + t]), bh = __ldg(&bm[8 * nt + 4 + t]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bh); aB.load_bias(bl, bh);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 wt = __ldg(&Wm[(nt * M_KB + s * KB + kb) * 32 + lane]);
                    uint4 fA = ldmatrix_x4_b16(&smem_X[0][lm_wtok * FP8_STRIDE + 8 * kb + lm_col]);
                    uint4 fB = ldmatrix_x4_b16(&smem_X[1][lm_wtok * FP8_STRIDE + 8 * kb + lm_col]);
                    aA.mma_fp8(fA, wt); aB.mma_fp8(fB, wt);
                }
            }
            uint4 mvA = aA.to_h2(), mvB = aB.to_h2();
            sm_mrg[(0 * 16 + ctok0) * M_STRIDE + 4 * nt + t] = cvt_f16x4_to_e4m3x4(mvA.x, mvA.z);
            sm_mrg[(0 * 16 + ctok1) * M_STRIDE + 4 * nt + t] = cvt_f16x4_to_e4m3x4(mvA.y, mvA.w);
            sm_mrg[(1 * 16 + ctok0) * M_STRIDE + 4 * nt + t] = cvt_f16x4_to_e4m3x4(mvB.x, mvB.z);
            sm_mrg[(1 * 16 + ctok1) * M_STRIDE + 4 * nt + t] = cvt_f16x4_to_e4m3x4(mvB.y, mvB.w);
        }
        __syncthreads();
        uint4* x_mrg4 = reinterpret_cast<uint4*>(a.x_merged);
        const int cy0 = k_floor2(wy), cxA = k_floor2(wxA), cxB = k_floor2(wxB);
        if (tid < 16 * M_U4) {
            int ltok = tid / M_U4, u4i = tid % M_U4;
            int gy = cy0 + (ltok >> 2);
            if (gy >= 0 && gy < a.ch) {
                int gxA = cxA + (ltok & 3);
                if (gxA >= 0 && gxA < a.cw) {
                    x_mrg4[size_t(gy * a.cw + gxA) * M_U4 + u4i] =
                        *reinterpret_cast<const uint4*>(&sm_mrg[(0 * 16 + ltok) * M_STRIDE + 4 * u4i]);
                }
                if (hasB) {
                    int gxB = cxB + (ltok & 3);
                    if (gxB >= 0 && gxB < a.cw) {
                        x_mrg4[size_t(gy * a.cw + gxB) * M_U4 + u4i] =
                            *reinterpret_cast<const uint4*>(&sm_mrg[(1 * 16 + ltok) * M_STRIDE + 4 * u4i]);
                    }
                }
            }
        }
    }

    // --- Step 7b: d0 Output Head (32 -> 40) Streaming directly into smem_X ---
    if constexpr (HEAD) {
        __syncthreads();
        const uint4* Wh = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bh = reinterpret_cast<const uint32_t*>(a.w_bz);
        #pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            uint32_t bl = __ldg(&bh[8 * nt + t]), bhh = __ldg(&bh[8 * nt + 4 + t]);
            uint4 w0 = __ldg(&Wh[(nt * 2 + 0) * 32 + lane]);
            uint4 w1 = __ldg(&Wh[(nt * 2 + 1) * 32 + lane]);
            TileAcc<true> aA, aB;
            aA.load_bias(bl, bhh); aB.load_bias(bl, bhh);
            aA.mma(x2A[0], w0); aB.mma(x2B[0], w0);
            aA.mma(x2A[1], w1); aB.mma(x2B[1], w1);
            uint4 hA = aA.to_h2(), hB = aB.to_h2();
            uint32_t* shA0 = smem_X[0] + tok0 * 21; uint32_t* shA1 = smem_X[0] + tok1 * 21;
            uint32_t* shB0 = smem_X[1] + tok0 * 21; uint32_t* shB1 = smem_X[1] + tok1 * 21;
            shA0[8 * nt + t] = hA.x; shA1[8 * nt + t] = hA.y;
            shB0[8 * nt + t] = hB.x; shB1[8 * nt + t] = hB.y;
            if (nt < 2) {
                shA0[8 * nt + 4 + t] = hA.z; shA1[8 * nt + 4 + t] = hA.w;
                shB0[8 * nt + 4 + t] = hB.z; shB1[8 * nt + 4 + t] = hB.w;
            }
        }
        __syncwarp();

        const int wi = lane >> 4;
        const int ltok = 16 * w + (lane & 15);
        const int bx = (wi == 0 ? wxA : wxB) + (ltok & 7);
        const int by = wy + (ltok >> 3);
        const bool ok = (wi == 0 || hasB) && (bx >= 0 && bx < a.W && by >= 0 && by < a.H);
        if (ok) {
            // Bank-conflict-free stride-21 SMEM loads + FP16x2 hidden sum!
            const uint32_t* ch32 = smem_X[wi] + ltok * 21;
            uint2* head_pix2 = reinterpret_cast<uint2*>(a.x_head);
            auto zq_head = [](float nf) -> uint32_t {
                float z = nf * rcp_fast_f32(1.0f + fabsf(nf));
                int q = __float2int_rn(z * 8.0008f) + 8;
                return uint32_t(max(0, min(q, 15)));
            };
            float hk[4];
            uint32_t hp[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t* p = ch32 + 5 * k;
                uint32_t u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3], u4 = p[4];
                float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&u0));
                uint32_t q01 = (zq_head(s01.x) << 4) | zq_head(s01.y);
                float t_b = 0.5f * __half2float(__high2half(*reinterpret_cast<const __half2*>(&u4)));
                float t2 = t_b * t_b;
                float g_b = (t_b * (t2 + 27.0f)) * rcp_fast_f32(fmaf(t2, 9.0f, 27.0f));
                float alpha = (t_b < -3.0f) ? 0.0f : ((t_b > 3.0f) ? 1.0f : fmaf(g_b, 0.5f, 0.5f));
                hp[k] = uint32_t(__half_as_ushort(__float2half_rn(alpha))) | (q01 << 16);
                // s[3] = hi(u1), s[4..5] = u2, s[6..7] = u3 -> packed HADD2!
                __half2 s4567 = __hadd2(*reinterpret_cast<const __half2*>(&u2), *reinterpret_cast<const __half2*>(&u3));
                float2 f4567 = __half22float2(s4567);
                float s3 = __half2float(__high2half(*reinterpret_cast<const __half2*>(&u1)));
                hk[k] = 0.2f * ((s3 + f4567.x) + f4567.y);
            }
            head_pix2[size_t(2 * by + 0) * a.W + bx] = make_uint2(hp[0], hp[1]);
            head_pix2[size_t(2 * by + 1) * a.W + bx] = make_uint2(hp[2], hp[3]);
            float ss = fmaf(hk[3], hk[3], fmaf(hk[2], hk[2], fmaf(hk[0], hk[0], hk[1] * hk[1])));
            float nu = rsqrtf(ss + 1.0f);
            ushort4 hh_out;
            hh_out.x = __half_as_ushort(__float2half_rn(hk[0] * nu));
            hh_out.y = __half_as_ushort(__float2half_rn(hk[1] * nu));
            hh_out.z = __half_as_ushort(__float2half_rn(hk[2] * nu));
            hh_out.w = __half_as_ushort(__float2half_rn(hk[3] * nu));
            surf2Dwrite(hh_out, (cudaSurfaceObject_t)a.s_Hh_out, bx * 8, by);
        }
    }
}

// =============================================================================
// 3e. Zero-Spill FP8 Wide Cooperative CTA (NG=2, 256 threads) for e4, m, d4!
// =============================================================================
struct Wide2Fp8SharedBuf {
    alignas(16) uint32_t x1[64 * 80]; // 20480 B (holds sm_exp for d4, or x1 for e4/m!)
    union {
        struct {
            alignas(16) uint32_t V[2][4][32][4]; // 4096 B
            alignas(16) uint4    K[2][4][32];    // 4096 B
        } attn;
        alignas(16) uint32_t red[2][64 * 40];    // 20480 B
    } u;
};

template <int C, int HEADS, int IN_MODE, int CIN, int CNEXT, bool kCoherentIn = false>
__device__ __forceinline__ void bpk_stage_wide2_fp8_win(
    const KStageArgs& a, Wide2Fp8SharedBuf& sm, int wa, int wb)
{
    auto ld_in = [](const uint32_t* ptr) -> uint32_t {
        if constexpr (kCoherentIn) return __ldcg(ptr);
        else                       return __ldg(ptr);
    };
    constexpr int NG = 2;
    constexpr int KT = C / 16;          // 8 (C=128) or 10 (C=160)
    constexpr int KB = C / 32;          // 4 (C=128) or 5 (C=160)
    constexpr int KT_HALF = KT / 2;     // 4 or 5
    constexpr int HB = 4 * KB;          // 16 or 20
    constexpr int K_STRIDE = C / 2;
    constexpr int FP8_STRIDE = C / 4;
    constexpr int RED_STRIDE = 8 * KT_HALF;
    uint32_t* const sm_exp = sm.x1;

    const int tid  = threadIdx.x;
    const int grp  = tid >> 7;
    const int w    = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int bar_id = grp + 1;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    const int wx0 = 8 * wa - a.ox, wy0 = 8 * wb - a.oy;

    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int tx0 = wx0 + (tok0 & 7), ty0 = wy0 + (tok0 >> 3);
    const int tx1 = wx0 + (tok1 & 7), ty1 = wy0 + (tok1 >> 3);
    const bool in0 = (tx0 >= 0 && tx0 < a.W && ty0 >= 0 && ty0 < a.H);
    const bool in1 = (tx1 >= 0 && tx1 < a.W && ty1 >= 0 && ty1 < a.H);
    const int mx0 = k_mirror(tx0, a.W), my0 = k_mirror(ty0, a.H);
    const int mx1 = k_mirror(tx1, a.W), my1 = k_mirror(ty1, a.H);

    uint4 n_reg[KT];
    if constexpr (IN_MODE == KIN_MAP) {
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * FP8_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * FP8_STRIDE;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t v0a = ld_in(&p0[8 * kb + t]),     v0b = ld_in(&p0[8 * kb + 4 + t]);
            uint32_t v1a = ld_in(&p1[8 * kb + t]),     v1b = ld_in(&p1[8 * kb + 4 + t]);
            n_reg[2 * kb + 0] = make_uint4(
                cvt_e4m3x2_to_f16x2(uint16_t(v0a & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1a & 0xFFFFu)),
                cvt_e4m3x2_to_f16x2(uint16_t(v0a >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1a >> 16)));
            n_reg[2 * kb + 1] = make_uint4(
                cvt_e4m3x2_to_f16x2(uint16_t(v0b & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1b & 0xFFFFu)),
                cvt_e4m3x2_to_f16x2(uint16_t(v0b >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1b >> 16)));
        }
    } else {
        constexpr int CIN_KB = CIN / 32;
        constexpr int CIN_STRIDE = CIN / 4;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int c_tok0 = g, c_tok1 = g + 8;
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* cp0 = x_in + size_t(k_mirror(cy0 + (c_tok0 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok0 & 3), a.cw)) * CIN_STRIDE;
        const uint32_t* cp1 = x_in + size_t(k_mirror(cy0 + (c_tok1 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok1 & 3), a.cw)) * CIN_STRIDE;
        uint4 c_reg[CIN_KB];
        #pragma unroll
        for (int kb = 0; kb < CIN_KB; ++kb) {
            c_reg[kb] = make_uint4(ld_in(&cp0[8 * kb + t]), ld_in(&cp1[8 * kb + t]),
                                   ld_in(&cp0[8 * kb + 4 + t]), ld_in(&cp1[8 * kb + 4 + t]));
        }
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0, ftok1 = wrow1 * 8 + wcol1;
        const uint32_t* skip_ptr = reinterpret_cast<const uint32_t*>(a.x_skip);
        const uint32_t* sp0 = skip_ptr + size_t(k_mirror(wy0 + wrow0, a.H) * a.W + k_mirror(wx0 + wcol0, a.W)) * FP8_STRIDE;
        const uint32_t* sp1 = skip_ptr + size_t(k_mirror(wy0 + wrow1, a.H) * a.W + k_mirror(wx0 + wcol1, a.W)) * FP8_STRIDE;
        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = grp; ct < KT; ct += NG) {
            const int nt = w * KT + ct;
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bx[8 * nt + t]), __ldg(&bx[8 * nt + 4 + t]));
            #pragma unroll
            for (int kb = 0; kb < CIN_KB; ++kb) acc.mma_fp8(c_reg[kb], __ldg(&Wx[(nt * CIN_KB + kb) * 32 + lane]));
            uint32_t v0 = ld_in(&sp0[4 * ct + t]), v1 = ld_in(&sp1[4 * ct + t]);
            uint4 sv = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(v0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1 & 0xFFFFu)),
                                  cvt_e4m3x2_to_f16x2(uint16_t(v0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1 >> 16)));
            uint4 xv = add_tile_h2(acc.to_h2(), sv);
            sm_exp[ftok0 * K_STRIDE + 8 * ct + t]     = xv.x;
            sm_exp[ftok1 * K_STRIDE + 8 * ct + t]     = xv.y;
            sm_exp[ftok0 * K_STRIDE + 8 * ct + 4 + t] = xv.z;
            sm_exp[ftok1 * K_STRIDE + 8 * ct + 4 + t] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            n_reg[kt] = ldmatrix_x4_b16(&sm_exp[lm_tok * K_STRIDE + 8 * kt + lm_col]);
        }
    }

    // --- Step 2: FP16x2 RMSNorm + FP8 Pack ---
    uint4 n_fp8[KB];
    {
        __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            __half2 h0 = *reinterpret_cast<__half2*>(&n_reg[kt].x), h1 = *reinterpret_cast<__half2*>(&n_reg[kt].y);
            __half2 h2 = *reinterpret_cast<__half2*>(&n_reg[kt].z), h3 = *reinterpret_cast<__half2*>(&n_reg[kt].w);
            acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
            acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
        }
        float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
        float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
        __half2 r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
        __half2 r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        auto sc_tile = [&](int kt) -> uint4 {
            uint32_t gl = __ldg(&g1[8 * kt + t]), gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl), g_hi = *reinterpret_cast<__half2*>(&gh);
            __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].x), __hmul2(r0, g_lo));
            __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].y), __hmul2(r1, g_lo));
            __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].z), __hmul2(r0, g_hi));
            __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].w), __hmul2(r1, g_hi));
            return make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                              *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
        };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            n_fp8[kb] = pack_2tiles_to_fp8(sc_tile(2 * kb), sc_tile(2 * kb + 1));
        }
    }

    // --- Step 3: Split-Head FP8 Softmax Attention + Partial Wo (2 groups in parallel!) ---
    TileAcc<true> wo_acc[KT];
    if (grp == 0) {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) wo_acc[kt].load_bias(__ldg(&bo[8 * kt + t]), __ldg(&bo[8 * kt + 4 + t]));
    } else {
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) wo_acc[kt].zero();
    }
    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = 3 * 2 * KB;

    for (int h = grp; h < HEADS; h += NG) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 q_reg[2];
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            TileAcc<true> acc; acc.zero();
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&w_h[(ct * KB + kb) * 32 + lane]));
            q_reg[ct] = acc.to_h2();
        }
        uint4 q_fp8 = pack_2tiles_to_fp8(q_reg[0], q_reg[1]);
        {
            const uint4* wk = w_h + (2 * KB) * 32;
            uint4 kv[2];
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> acc; acc.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wk[(ct * KB + kb) * 32 + lane]));
                kv[ct] = acc.to_h2();
            }
            uint4 kf = pack_2tiles_to_fp8(kv[0], kv[1]);
            sm.u.attn.K[grp][w][lane] = make_uint4(kf.x, kf.z, kf.y, kf.w);
        }
        {
            const uint4* wv = w_h + (4 * KB) * 32;
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> acc; acc.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wv[(ct * KB + kb) * 32 + lane]));
                store_v_tile_fp8(sm.u.attn.V[grp], w, ct, acc.to_h2(), lane);
            }
        }
        asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");

        uint4 wh[4];
        __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
        const uint32_t cM4 = 0xC400C400u;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            TileAcc<true> sc;
            sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
            sc.mma_fp8(q_fp8, sm.u.attn.K[grp][st][lane]);
            uint4 s = sc.to_h2();
            uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
            uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
            uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
            uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
            wh[st] = make_uint4(w0, w1, w2, w3);
            sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
            sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
        }
        float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
        float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
        __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
        __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
        const __half2 h64 = __float2half2_rn(64.0f);
        auto sc_wh = [&](uint4 wv) -> uint4 {
            __half2 a0 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.x), sc0), h64);
            __half2 a1 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.y), sc1), h64);
            __half2 a2 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.z), sc0), h64);
            __half2 a3 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wv.w), sc1), h64);
            return make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                              *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
        };
        TileAcc<true> z_acc[2]; z_acc[0].zero(); z_acc[1].zero();
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint4 P_fp8 = pack_2tiles_to_fp8(sc_wh(wh[2 * kb]), sc_wh(wh[2 * kb + 1]));
            z_acc[0].mma_fp8(P_fp8, load_v_b_fp8(sm.u.attn.V[grp], kb, 0, g, t));
            z_acc[1].mma_fp8(P_fp8, load_v_b_fp8(sm.u.attn.V[grp], kb, 1, g, t));
        }
        const uint32_t inv_sc = 0x24002400u;
        uint4 z_fp8 = pack_2tiles_to_fp8(scale_tile_h2(z_acc[0].to_h2(), inv_sc), scale_tile_h2(z_acc[1].to_h2(), inv_sc));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            wo_acc[nt].mma_fp8(z_fp8, __ldg(&w_wo[(h * KT + nt) * 32 + lane]));
        }
        if (h + NG < HEADS) asm volatile("bar.sync %0, 128;\n" :: "r"(bar_id) : "memory");
    }

    // --- Step 4: Bulk 2-Chunk Cross-Group Reduction of Wo + Scale g2 -> FP8 Pack ---
    uint32_t* x1_sm = sm.x1;
    __syncthreads();
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * FP8_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * FP8_STRIDE;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int k_base = half * KT_HALF;
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                uint4 wv = wo_acc[k_base + i].to_h2();
                sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + t]     = wv.x;
                sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + t]     = wv.y;
                sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + 4 + t] = wv.z;
                sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + 4 + t] = wv.w;
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                const int kt = k_base + i;
                uint4 v0 = ldmatrix_x4_b16(&sm.u.red[0][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 v1 = ldmatrix_x4_b16(&sm.u.red[1][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 sum = add_tile_h2(v0, v1);
                uint4 xo;
                if constexpr (IN_MODE == KIN_MAP) {
                    uint32_t a0 = ld_in(&p0[4 * kt + t]), a1 = ld_in(&p1[4 * kt + t]);
                    xo = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(a0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(a1 & 0xFFFFu)),
                                    cvt_e4m3x2_to_f16x2(uint16_t(a0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(a1 >> 16)));
                } else {
                    xo = ldmatrix_x4_b16(&sm_exp[lm_tok * K_STRIDE + 8 * kt + lm_col]);
                }
                uint4 x1 = add_tile_h2(xo, sum);
                if constexpr (IN_MODE == KIN_EXPAND) __syncthreads();
                if (grp == 0) {
                    x1_sm[tok0 * K_STRIDE + 8 * kt + t]     = x1.x;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + t]     = x1.y;
                    x1_sm[tok0 * K_STRIDE + 8 * kt + 4 + t] = x1.z;
                    x1_sm[tok1 * K_STRIDE + 8 * kt + 4 + t] = x1.w;
                }
                uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
                n_reg[kt] = make_uint4(mul_h2(x1.x, gl), mul_h2(x1.y, gl), mul_h2(x1.z, gh), mul_h2(x1.w, gh));
            }
            if (half == 0) __syncthreads();
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) n_fp8[kb] = pack_2tiles_to_fp8(n_reg[2 * kb], n_reg[2 * kb + 1]);
    }

    // --- Step 5: Split-MLP (FP8 m16n8k32 across 2 groups!) ---
    TileAcc<true> w2_acc[KT];
    if (grp == 0) {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) w2_acc[kt].load_bias(__ldg(&b2[8 * kt + t]), __ldg(&b2[8 * kt + 4 + t]));
    } else {
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) w2_acc[kt].zero();
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);

    #pragma unroll 1
    for (int hb = grp; hb < HB; hb += NG) {
        const int ht0 = 2 * hb, ht1 = 2 * hb + 1;
        TileAcc<true> h0, h1;
        h0.load_bias(__ldg(&w_b1[8 * ht0 + t]), __ldg(&w_b1[8 * ht0 + 4 + t]));
        h1.load_bias(__ldg(&w_b1[8 * ht1 + t]), __ldg(&w_b1[8 * ht1 + 4 + t]));
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 nf = n_fp8[kb];
            h0.mma_fp8(nf, __ldg(&w_w1[(ht0 * KB + kb) * 32 + lane]));
            h1.mma_fp8(nf, __ldg(&w_w1[(ht1 * KB + kb) * 32 + lane]));
        }
        uint4 h_fp8 = pack_2tiles_to_fp8(act_tile_h2(h0.to_h2()), act_tile_h2(h1.to_h2()));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) {
            w2_acc[nt].mma_fp8(h_fp8, __ldg(&w_w2[(hb * KT + nt) * 32 + lane]));
        }
    }

    // --- Step 6: Bulk 2-Chunk Reduction of W2 + Store FP8 x_block ---
    __syncthreads();
    uint32_t* x_blk = reinterpret_cast<uint32_t*>(a.x_block);
    uint32_t* d0 = x_blk + size_t(ty0 * a.W + tx0) * FP8_STRIDE;
    uint32_t* d1 = x_blk + size_t(ty1 * a.W + tx1) * FP8_STRIDE;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int k_base = half * KT_HALF;
        #pragma unroll
        for (int i = 0; i < KT_HALF; ++i) {
            uint4 wv = w2_acc[k_base + i].to_h2();
            sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + t]     = wv.x;
            sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + t]     = wv.y;
            sm.u.red[grp][tok0 * RED_STRIDE + 8 * i + 4 + t] = wv.z;
            sm.u.red[grp][tok1 * RED_STRIDE + 8 * i + 4 + t] = wv.w;
        }
        __syncthreads();
        if (grp == 0) {
            #pragma unroll
            for (int i = 0; i < KT_HALF; ++i) {
                const int kt = k_base + i;
                uint4 v0 = ldmatrix_x4_b16(&sm.u.red[0][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 v1 = ldmatrix_x4_b16(&sm.u.red[1][lm_tok * RED_STRIDE + 8 * i + lm_col]);
                uint4 x1 = ldmatrix_x4_b16(&x1_sm[lm_tok * K_STRIDE + 8 * kt + lm_col]);
                uint4 x2 = add_tile_h2(x1, add_tile_h2(v0, v1));
                uint32_t f0 = cvt_f16x4_to_e4m3x4(x2.x, x2.z);
                uint32_t f1 = cvt_f16x4_to_e4m3x4(x2.y, x2.w);
                if (in0) d0[4 * kt + t] = f0;
                if (in1) d1[4 * kt + t] = f1;
                if constexpr (CNEXT > 0) {
                    x1_sm[tok0 * K_STRIDE + 4 * kt + t] = in0 ? f0 : 0u;
                    x1_sm[tok1 * K_STRIDE + 4 * kt + t] = in1 ? f1 : 0u;
                }
            }
        }
        __syncthreads();
    }

    // --- Step 7: Cooperative FP8 Encoder 2x2 Merge across all 8 warps! ---
    if constexpr (CNEXT > 0) {
        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KB = 4 * KB;
        constexpr int M_STRIDE = CNEXT / 4;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int my0_m = g >> 2, mx0_m = g & 3;
        const int my1_m = (g + 8) >> 2, mx1_m = (g + 8) & 3;
        const int gx0_m = cx0 + mx0_m, gy0_m = cy0 + my0_m;
        const int gx1_m = cx0 + mx1_m, gy1_m = cy0 + my1_m;
        const bool min0 = (gx0_m >= 0 && gx0_m < a.cw && gy0_m >= 0 && gy0_m < a.ch);
        const bool min1 = (gx1_m >= 0 && gx1_m < a.cw && gy1_m >= 0 && gy1_m < a.ch);
        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* x_mrg = reinterpret_cast<uint32_t*>(a.x_merged);
        const int warp_id = grp * 4 + w;
        const int lm_ctok = lane & 15;
        for (int nt = warp_id; nt < M_NT; nt += 8) {
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bm[8 * nt + t]), __ldg(&bm[8 * nt + 4 + t]));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 xv = ldmatrix_x4_b16(&x1_sm[lm_wtok * K_STRIDE + 8 * kb + lm_col]);
                    acc.mma_fp8(xv, __ldg(&Wm[(nt * M_KB + s * KB + kb) * 32 + lane]));
                }
            }
            uint4 mv = acc.to_h2();
            if (min0) (x_mrg + size_t(gy0_m * a.cw + gx0_m) * M_STRIDE)[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.x, mv.z);
            if (min1) (x_mrg + size_t(gy1_m * a.cw + gx1_m) * M_STRIDE)[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.y, mv.w);
        }
    }
    __syncthreads();
}

template <int C, int HEADS, int IN_MODE, int CIN, int CNEXT>
__device__ __forceinline__ void bpk_stage_wide2_fp8_impl(const KStageArgs& a) {
    __shared__ alignas(16) Wide2Fp8SharedBuf sm;
    const int wa = int(blockIdx.x), wb = int(blockIdx.y);
    if (wa >= a.nwx || wb >= a.nwy) return;
    bpk_stage_wide2_fp8_win<C, HEADS, IN_MODE, CIN, CNEXT>(a, sm, wa, wb);
}

// =============================================================================
// 3f. Persistent Grid-Synced FP8 Middle U-Net (e2 -> e3 -> e4 -> m -> d4 -> d3 -> d2)
// Eliminates 4..6 D3D12 UAV barriers & kernel launch bubbles with 100% bit-exact FP8 math!
// =============================================================================
struct PersistMidSmem {
    alignas(16) uint32_t V[4][32][4]; // 2048 B
    alignas(16) uint4    K[4][32];    // 2048 B
    alignas(16) uint32_t X[64 * 64];  // 16384 B (max C=128 K_STRIDE=64)
};

__device__ __forceinline__ void grid_barrier_monotonic(uint32_t* sync_ptr, uint32_t target) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        uint32_t arr = atomicAdd(sync_ptr, 1u) + 1u;
        if (arr == target) {
            asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(sync_ptr + 1), "r"(target) : "memory");
        } else {
            uint32_t cur = 0u;
            do {
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(sync_ptr + 1) : "memory");
            } while (int32_t(cur - target) < 0);
        }
    }
    __syncthreads();
}

template <int C, int HEADS, int IN_MODE, int CIN, int CNEXT>
__device__ __forceinline__ void bpk_stage_win_fp8_impl(const KStageArgs& a, PersistMidSmem& sm, int wa, int wb) {
    constexpr int KT = C / 16;
    constexpr int KB = C / 32;
    constexpr int HB = 4 * KB;
    constexpr int K_STRIDE = C / 2;
    constexpr int FP8_STRIDE = C / 4;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lm_tok = 16 * w + (lane & 15);
    const int lm_col = (lane >> 4) * 4;

    const int wx0 = 8 * wa - a.ox;
    const int wy0 = 8 * wb - a.oy;
    const int tok0 = 16 * w + g, tok1 = tok0 + 8;
    const int tx0 = wx0 + (tok0 & 7), ty0 = wy0 + (tok0 >> 3);
    const int tx1 = wx0 + (tok1 & 7), ty1 = wy0 + (tok1 >> 3);
    const bool in0 = (tx0 >= 0 && tx0 < a.W && ty0 >= 0 && ty0 < a.H);
    const bool in1 = (tx1 >= 0 && tx1 < a.W && ty1 >= 0 && ty1 < a.H);
    const int mx0 = k_mirror(tx0, a.W), my0 = k_mirror(ty0, a.H);
    const int mx1 = k_mirror(tx1, a.W), my1 = k_mirror(ty1, a.H);

    uint4 n_reg[KT];
    if constexpr (IN_MODE == KIN_MAP) {
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * FP8_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * FP8_STRIDE;
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t v0a = __ldg(&p0[8 * kb + t]), v0b = __ldg(&p0[8 * kb + 4 + t]);
            uint32_t v1a = __ldg(&p1[8 * kb + t]), v1b = __ldg(&p1[8 * kb + 4 + t]);
            n_reg[2 * kb + 0] = make_uint4(
                cvt_e4m3x2_to_f16x2(uint16_t(v0a & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1a & 0xFFFFu)),
                cvt_e4m3x2_to_f16x2(uint16_t(v0a >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1a >> 16)));
            n_reg[2 * kb + 1] = make_uint4(
                cvt_e4m3x2_to_f16x2(uint16_t(v0b & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1b & 0xFFFFu)),
                cvt_e4m3x2_to_f16x2(uint16_t(v0b >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1b >> 16)));
        }
    } else {
        constexpr int CIN_KB = CIN / 32;
        constexpr int CIN_STRIDE = CIN / 4;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int c_tok0 = g, c_tok1 = g + 8;
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* cp0 = x_in + size_t(k_mirror(cy0 + (c_tok0 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok0 & 3), a.cw)) * CIN_STRIDE;
        const uint32_t* cp1 = x_in + size_t(k_mirror(cy0 + (c_tok1 >> 2), a.ch) * a.cw + k_mirror(cx0 + (c_tok1 & 3), a.cw)) * CIN_STRIDE;
        uint4 c_reg[CIN_KB];
        #pragma unroll
        for (int kb = 0; kb < CIN_KB; ++kb) {
            c_reg[kb] = make_uint4(ld_in(&cp0[8 * kb + t]), ld_in(&cp1[8 * kb + t]),
                                   ld_in(&cp0[8 * kb + 4 + t]), ld_in(&cp1[8 * kb + 4 + t]));
        }
        const int dy = w >> 1, dx = w & 1;
        const int wrow0 = 2 * (c_tok0 >> 2) + dy, wcol0 = 2 * (c_tok0 & 3) + dx;
        const int wrow1 = 2 * (c_tok1 >> 2) + dy, wcol1 = 2 * (c_tok1 & 3) + dx;
        const int ftok0 = wrow0 * 8 + wcol0, ftok1 = wrow1 * 8 + wcol1;
        const uint32_t* skip_ptr = reinterpret_cast<const uint32_t*>(a.x_skip);
        const uint32_t* sp0 = skip_ptr + size_t(k_mirror(wy0 + wrow0, a.H) * a.W + k_mirror(wx0 + wcol0, a.W)) * FP8_STRIDE;
        const uint32_t* sp1 = skip_ptr + size_t(k_mirror(wy0 + wrow1, a.H) * a.W + k_mirror(wx0 + wcol1, a.W)) * FP8_STRIDE;
        const uint4* Wx = reinterpret_cast<const uint4*>(a.w_wa);
        const uint32_t* bx = reinterpret_cast<const uint32_t*>(a.w_ba);
        #pragma unroll
        for (int ct = 0; ct < KT; ++ct) {
            const int nt = w * KT + ct;
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bx[8 * nt + t]), __ldg(&bx[8 * nt + 4 + t]));
            #pragma unroll
            for (int kb = 0; kb < CIN_KB; ++kb) acc.mma_fp8(c_reg[kb], __ldg(&Wx[(nt * CIN_KB + kb) * 32 + lane]));
            uint32_t v0 = ld_in(&sp0[4 * ct + t]), v1 = ld_in(&sp1[4 * ct + t]);
            uint4 sv = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(v0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1 & 0xFFFFu)),
                                  cvt_e4m3x2_to_f16x2(uint16_t(v0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1 >> 16)));
            uint4 xv = add_tile_h2(acc.to_h2(), sv);
            sm.X[ftok0 * K_STRIDE + 8 * ct + t]     = xv.x;
            sm.X[ftok1 * K_STRIDE + 8 * ct + t]     = xv.y;
            sm.X[ftok0 * K_STRIDE + 8 * ct + 4 + t] = xv.z;
            sm.X[ftok1 * K_STRIDE + 8 * ct + 4 + t] = xv.w;
        }
        __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            n_reg[kt] = ldmatrix_x4_b16(&sm.X[lm_tok * K_STRIDE + 8 * kt + lm_col]);
        }
    }

    // Step 2: FP16x2 RMSNorm + FP8 pack
    uint4 n_fp8[KB];
    {
        __half2 acc0 = __float2half2_rn(0.0f), acc1 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            __half2 h0 = *reinterpret_cast<__half2*>(&n_reg[kt].x), h1 = *reinterpret_cast<__half2*>(&n_reg[kt].y);
            __half2 h2 = *reinterpret_cast<__half2*>(&n_reg[kt].z), h3 = *reinterpret_cast<__half2*>(&n_reg[kt].w);
            acc0 = __hfma2(h2, h2, __hfma2(h0, h0, acc0));
            acc1 = __hfma2(h3, h3, __hfma2(h1, h1, acc1));
        }
        float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
        float s0 = f0.x + f0.y, s1 = f1.x + f1.y;
        s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1); s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 2);
        s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1); s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 2);
        float s0h = __half2float(__float2half_rn(s0)), s1h = __half2float(__float2half_rn(s1));
        __half2 r0 = __float2half2_rn((s0h == 0.0f || !isfinite(s0h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s0h))));
        __half2 r1 = __float2half2_rn((s1h == 0.0f || !isfinite(s1h)) ? 0.0f : __half2float(__float2half_rn(rsqrtf(s1h))));
        const uint32_t* g1 = reinterpret_cast<const uint32_t*>(a.w_g1);
        auto sc_t = [&](int kt) -> uint4 {
            uint32_t gl = __ldg(&g1[8 * kt + t]), gh = __ldg(&g1[8 * kt + 4 + t]);
            __half2 g_lo = *reinterpret_cast<__half2*>(&gl), g_hi = *reinterpret_cast<__half2*>(&gh);
            __half2 n0 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].x), __hmul2(r0, g_lo));
            __half2 n1 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].y), __hmul2(r1, g_lo));
            __half2 n2 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].z), __hmul2(r0, g_hi));
            __half2 n3 = __hmul2(*reinterpret_cast<__half2*>(&n_reg[kt].w), __hmul2(r1, g_hi));
            return make_uint4(*reinterpret_cast<uint32_t*>(&n0), *reinterpret_cast<uint32_t*>(&n1),
                              *reinterpret_cast<uint32_t*>(&n2), *reinterpret_cast<uint32_t*>(&n3));
        };
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) n_fp8[kb] = pack_2tiles_to_fp8(sc_t(2 * kb), sc_t(2 * kb + 1));
    }

    // Step 3: Multi-Head Softmax Attention + Streaming Wo
    TileAcc<true> wo_acc[KT];
    {
        const uint32_t* bo = reinterpret_cast<const uint32_t*>(a.w_bo);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) wo_acc[kt].load_bias(__ldg(&bo[8 * kt + t]), __ldg(&bo[8 * kt + 4 + t]));
    }
    const uint4* w_qkv = reinterpret_cast<const uint4*>(a.w_qkv);
    const uint4* w_mix = reinterpret_cast<const uint4*>(a.w_mix);
    const uint4* w_wo  = reinterpret_cast<const uint4*>(a.w_wo);
    constexpr int HEAD_QKV_TILES = 3 * 2 * KB;

    for (int h = 0; h < HEADS; ++h) {
        const uint4* w_h = w_qkv + (h * HEAD_QKV_TILES) * 32;
        uint4 q_reg[2];
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            TileAcc<true> acc; acc.zero();
            #pragma unroll
            for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&w_h[(ct * KB + kb) * 32 + lane]));
            q_reg[ct] = acc.to_h2();
        }
        uint4 q_fp8 = pack_2tiles_to_fp8(q_reg[0], q_reg[1]);
        {
            const uint4* wk = w_h + (2 * KB) * 32;
            uint4 kv[2];
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> acc; acc.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wk[(ct * KB + kb) * 32 + lane]));
                kv[ct] = acc.to_h2();
            }
            uint4 kf = pack_2tiles_to_fp8(kv[0], kv[1]);
            sm.K[w][lane] = make_uint4(kf.x, kf.z, kf.y, kf.w);
        }
        {
            const uint4* wv = w_h + (4 * KB) * 32;
            #pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                TileAcc<true> acc; acc.zero();
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) acc.mma_fp8(n_fp8[kb], __ldg(&wv[(ct * KB + kb) * 32 + lane]));
                store_v_tile_fp8(sm.V, w, ct, acc.to_h2(), lane);
            }
        }
        __syncthreads();

        uint4 wh[4];
        __half2 sh0 = __float2half2_rn(0.0f), sh1 = __float2half2_rn(0.0f);
        const uint32_t cM4 = 0xC400C400u;
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            TileAcc<true> sc;
            sc.load_mat(__ldg(&w_mix[((h * 16 + w * 4 + st) * 32) + lane]));
            sc.mma_fp8(q_fp8, sm.K[st][lane]);
            uint4 s = sc.to_h2();
            uint32_t w0 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.x), cM4));
            uint32_t w1 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.y), cM4));
            uint32_t w2 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.z), cM4));
            uint32_t w3 = ex2_approx_f16x2_u32(add_h2(softmax_g_k_h2(s.w), cM4));
            wh[st] = make_uint4(w0, w1, w2, w3);
            sh0 = __hadd2(sh0, __hadd2(*reinterpret_cast<__half2*>(&w0), *reinterpret_cast<__half2*>(&w2)));
            sh1 = __hadd2(sh1, __hadd2(*reinterpret_cast<__half2*>(&w1), *reinterpret_cast<__half2*>(&w3)));
        }
        float2 f0 = __half22float2(sh0), f1 = __half22float2(sh1);
        float sum0 = f0.x + f0.y, sum1 = f1.x + f1.y;
        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1); sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1); sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);
        __half2 sc0 = __float2half2_rn(rcp_fast_f32(sum0));
        __half2 sc1 = __float2half2_rn(rcp_fast_f32(sum1));
        const __half2 h64 = __float2half2_rn(64.0f);
        uint4 At[4];
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            __half2 a0 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].x), sc0), h64);
            __half2 a1 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].y), sc1), h64);
            __half2 a2 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].z), sc0), h64);
            __half2 a3 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&wh[st].w), sc1), h64);
            At[st] = make_uint4(*reinterpret_cast<uint32_t*>(&a0), *reinterpret_cast<uint32_t*>(&a1),
                                *reinterpret_cast<uint32_t*>(&a2), *reinterpret_cast<uint32_t*>(&a3));
        }
        TileAcc<true> z_acc[2]; z_acc[0].zero(); z_acc[1].zero();
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint4 P_fp8 = pack_2tiles_to_fp8(At[2 * kb], At[2 * kb + 1]);
            z_acc[0].mma_fp8(P_fp8, load_v_b_fp8(sm.V, kb, 0, g, t));
            z_acc[1].mma_fp8(P_fp8, load_v_b_fp8(sm.V, kb, 1, g, t));
        }
        const uint32_t inv_sc = 0x24002400u;
        uint4 z_fp8 = pack_2tiles_to_fp8(scale_tile_h2(z_acc[0].to_h2(), inv_sc), scale_tile_h2(z_acc[1].to_h2(), inv_sc));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) wo_acc[nt].mma_fp8(z_fp8, __ldg(&w_wo[(h * KT + nt) * 32 + lane]));
        if (h + 1 < HEADS) __syncthreads();
    }

    // Step 4: Residual 1 + Scale g2 -> FP8 Pack
    uint4 x1_reg[KT];
    {
        const uint32_t* g2 = reinterpret_cast<const uint32_t*>(a.w_g2);
        const uint32_t* x_in = reinterpret_cast<const uint32_t*>(a.x_in);
        const uint32_t* p0 = x_in + size_t(my0 * a.W + mx0) * FP8_STRIDE;
        const uint32_t* p1 = x_in + size_t(my1 * a.W + mx1) * FP8_STRIDE;
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            uint4 x_orig;
            if constexpr (IN_MODE == KIN_MAP) {
                uint32_t v0 = __ldg(&p0[4 * kt + t]), v1 = __ldg(&p1[4 * kt + t]);
                x_orig = make_uint4(cvt_e4m3x2_to_f16x2(uint16_t(v0 & 0xFFFFu)), cvt_e4m3x2_to_f16x2(uint16_t(v1 & 0xFFFFu)),
                                    cvt_e4m3x2_to_f16x2(uint16_t(v0 >> 16)),     cvt_e4m3x2_to_f16x2(uint16_t(v1 >> 16)));
            } else {
                x_orig = ldmatrix_x4_b16(&sm.X[lm_tok * K_STRIDE + 8 * kt + lm_col]);
            }
            uint4 x1 = add_tile_h2(x_orig, wo_acc[kt].to_h2());
            x1_reg[kt] = x1;
            uint32_t gl = __ldg(&g2[8 * kt + t]), gh = __ldg(&g2[8 * kt + 4 + t]);
            n_reg[kt] = make_uint4(mul_h2(x1.x, gl), mul_h2(x1.y, gl), mul_h2(x1.z, gh), mul_h2(x1.w, gh));
        }
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) n_fp8[kb] = pack_2tiles_to_fp8(n_reg[2 * kb], n_reg[2 * kb + 1]);
    }

    // Step 5: FP8 MLP
    TileAcc<true> w2_acc[KT];
    {
        const uint32_t* b2 = reinterpret_cast<const uint32_t*>(a.w_b2);
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) w2_acc[kt].load_bias(__ldg(&b2[8 * kt + t]), __ldg(&b2[8 * kt + 4 + t]));
    }
    const uint4* w_w1 = reinterpret_cast<const uint4*>(a.w_w1);
    const uint32_t* w_b1 = reinterpret_cast<const uint32_t*>(a.w_b1);
    const uint4* w_w2 = reinterpret_cast<const uint4*>(a.w_w2);
    #pragma unroll 1
    for (int hb = 0; hb < HB; ++hb) {
        const int ht0 = 2 * hb, ht1 = 2 * hb + 1;
        TileAcc<true> h0, h1;
        h0.load_bias(__ldg(&w_b1[8 * ht0 + t]), __ldg(&w_b1[8 * ht0 + 4 + t]));
        h1.load_bias(__ldg(&w_b1[8 * ht1 + t]), __ldg(&w_b1[8 * ht1 + 4 + t]));
        #pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint4 nf = n_fp8[kb];
            h0.mma_fp8(nf, __ldg(&w_w1[(ht0 * KB + kb) * 32 + lane]));
            h1.mma_fp8(nf, __ldg(&w_w1[(ht1 * KB + kb) * 32 + lane]));
        }
        uint4 h_fp8 = pack_2tiles_to_fp8(act_tile_h2(h0.to_h2()), act_tile_h2(h1.to_h2()));
        #pragma unroll
        for (int nt = 0; nt < KT; ++nt) w2_acc[nt].mma_fp8(h_fp8, __ldg(&w_w2[(hb * KT + nt) * 32 + lane]));
    }

    // Step 6: Store FP8 x_block
    uint4 x2_reg[KT];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) x2_reg[kt] = add_tile_h2(x1_reg[kt], w2_acc[kt].to_h2());
    {
        uint32_t* x_blk = reinterpret_cast<uint32_t*>(a.x_block);
        if (in0) {
            uint32_t* dst0 = x_blk + size_t(ty0 * a.W + tx0) * FP8_STRIDE;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) dst0[4 * kt + t] = cvt_f16x4_to_e4m3x4(x2_reg[kt].x, x2_reg[kt].z);
        }
        if (in1) {
            uint32_t* dst1 = x_blk + size_t(ty1 * a.W + tx1) * FP8_STRIDE;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) dst1[4 * kt + t] = cvt_f16x4_to_e4m3x4(x2_reg[kt].y, x2_reg[kt].w);
        }
    }

    // Step 7: Encoder 2x2 Merge Epilogue
    if constexpr (CNEXT > 0) {
        if constexpr (IN_MODE != KIN_MAP) __syncthreads();
        #pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            sm.X[tok0 * FP8_STRIDE + 4 * kt + t] = in0 ? cvt_f16x4_to_e4m3x4(x2_reg[kt].x, x2_reg[kt].z) : 0u;
            sm.X[tok1 * FP8_STRIDE + 4 * kt + t] = in1 ? cvt_f16x4_to_e4m3x4(x2_reg[kt].y, x2_reg[kt].w) : 0u;
        }
        __syncthreads();
        constexpr int M_NT = CNEXT / 16;
        constexpr int M_KB = 4 * KB;
        constexpr int M_STRIDE = CNEXT / 4;
        const int cx0 = k_floor2(wx0), cy0 = k_floor2(wy0);
        const int gx0_m = cx0 + (g & 3), gy0_m = cy0 + (g >> 2);
        const int gx1_m = cx0 + ((g + 8) & 3), gy1_m = cy0 + ((g + 8) >> 2);
        const bool min0 = (gx0_m >= 0 && gx0_m < a.cw && gy0_m >= 0 && gy0_m < a.ch);
        const bool min1 = (gx1_m >= 0 && gx1_m < a.cw && gy1_m >= 0 && gy1_m < a.ch);
        const uint4* Wm = reinterpret_cast<const uint4*>(a.w_wz);
        const uint32_t* bm = reinterpret_cast<const uint32_t*>(a.w_bz);
        uint32_t* x_mrg = reinterpret_cast<uint32_t*>(a.x_merged);
        const int lm_ctok = lane & 15;
        for (int nt = w; nt < M_NT; nt += 4) {
            TileAcc<true> acc;
            acc.load_bias(__ldg(&bm[8 * nt + t]), __ldg(&bm[8 * nt + 4 + t]));
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int dy = s >> 1, dx = s & 1;
                const int lm_wtok = (2 * (lm_ctok >> 2) + dy) * 8 + (2 * (lm_ctok & 3) + dx);
                #pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    uint4 x_fp8 = ldmatrix_x4_b16(&sm.X[lm_wtok * FP8_STRIDE + 8 * kb + lm_col]);
                    acc.mma_fp8(x_fp8, __ldg(&Wm[(nt * M_KB + s * KB + kb) * 32 + lane]));
                }
            }
            uint4 mv = acc.to_h2();
            if (min0) (x_mrg + size_t(gy0_m * a.cw + gx0_m) * M_STRIDE)[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.x, mv.z);
            if (min1) (x_mrg + size_t(gy1_m * a.cw + gx1_m) * M_STRIDE)[4 * nt + t] = cvt_f16x4_to_e4m3x4(mv.y, mv.w);
        }
    }
    __syncthreads();
}

} // namespace bpk_dev

using namespace bpk;
using namespace bpk_dev;

// =============================================================================
// 4. Clear Temporal State
// =============================================================================
extern "C" __global__ void bpk_clear_temporal(const __grid_constant__ KClearArgs a) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x == 0 && y == 0) {
        float* st = reinterpret_cast<float*>(a.d_exp_state);
        float* xs = reinterpret_cast<float*>(a.d_xs);
        st[0] = st[1] = st[2] = st[3] = 1.0f;
        xs[0] = xs[1] = xs[2] = xs[3] = 1.0f;
        *reinterpret_cast<float*>(a.d_exp_sum) = 0.0f;
        *reinterpret_cast<uint32_t*>(a.d_exp_cnt) = 0u;
        if (a.d_grid_sync) {
            uint32_t* gs = reinterpret_cast<uint32_t*>(a.d_grid_sync);
            gs[0] = gs[1] = gs[2] = gs[3] = 0u;
        }
    }
    if (x < a.W16 && y < a.H16) {
        ushort4 z{0, 0, 0, 0};
        surf2Dwrite(z, (cudaSurfaceObject_t)a.s_Hc0, x * 8, y);
        surf2Dwrite(z, (cudaSurfaceObject_t)a.s_Hc1, x * 8, y);
        if (a.s_L0) {
#if BPK_L_CATMULL8
            uint16_t z16 = 0u;
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L0, (2 * x + 0) * 2, 2 * y + 0);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L0, (2 * x + 1) * 2, 2 * y + 0);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L0, (2 * x + 0) * 2, 2 * y + 1);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L0, (2 * x + 1) * 2, 2 * y + 1);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L1, (2 * x + 0) * 2, 2 * y + 0);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L1, (2 * x + 1) * 2, 2 * y + 0);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L1, (2 * x + 0) * 2, 2 * y + 1);
            surf2Dwrite(z16, (cudaSurfaceObject_t)a.s_L1, (2 * x + 1) * 2, 2 * y + 1);
#else
            uint2 z64 = make_uint2(0u, 0u);
            surf2Dwrite(z64, (cudaSurfaceObject_t)a.s_L0, x * 8, y);
            surf2Dwrite(z64, (cudaSurfaceObject_t)a.s_L1, x * 8, y);
#endif
        } else if (a.d_L0 && a.d_L1) {
            uint2* L0 = reinterpret_cast<uint2*>(a.d_L0);
            uint2* L1 = reinterpret_cast<uint2*>(a.d_L1);
            size_t qi = size_t(y) * a.W16 + x;
            L0[qi] = make_uint2(0u, 0u);
            L1[qi] = make_uint2(0u, 0u);
        }
    }
    if (x < a.Bw && y < a.Bh) {
        ushort4 z{0, 0, 0, 0};
        surf2Dwrite(z, (cudaSurfaceObject_t)a.s_Hh0, x * 8, y);
        surf2Dwrite(z, (cudaSurfaceObject_t)a.s_Hh1, x * 8, y);
    }
}

// =============================================================================
// 5. Single-Pass Fused Auto-Exposure + Spec 42 Exposure Scalars
// =============================================================================
extern "C" __global__ __launch_bounds__(256)
void bpk_exposure_fused(const __grid_constant__ KExpoFusedArgs a) {
    float* exp_sum = reinterpret_cast<float*>(a.d_exp_sum);
    uint32_t* exp_cnt = reinterpret_cast<uint32_t*>(a.d_exp_cnt);
    float* st = reinterpret_cast<float*>(a.d_exp_state);
    float* xs = reinterpret_cast<float*>(a.d_xs);

    auto finalize_scalars = [&](float measured) {
        float Ecr = 1.0f, Epr = 1.0f, Ear = 1.0f;
        if (a.is_hdr) {
            Ecr = a.has_ext_exp ? d3d_tex2d(a.h_ext_exp, 0.5f, 0.5f).x : (a.use_auto_exp ? measured : 1.0f);
            Ear = a.use_auto_exp ? measured : Ecr;
            Epr = (a.first_frame || a.reset) ? Ecr : st[3];
        }
        st[0] = Ecr; st[1] = Epr; st[2] = Ear; st[3] = Ecr;
        auto ev = [](float e) -> float {
            float h = __half2float(__float2half_rn(e));
            return (h == 0.0f) ? 1.0f : h;
        };
        float e1 = a.is_hdr ? a.exp_scale : 1.0f;
        float e2 = e1;
        float Ec = ev(Ecr), Ep = ev(Epr), Ea = ev(Ear);
        float ce = e1 * Ec;
        float kappa = 1.0f, rho = 1.0f;
        if (a.is_hdr) {
            kappa = a.inv_pre_exp * ce;
            if (kappa == 0.0f) kappa = 1.0f;
            rho = ce / (e1 * Ep);
        }
        float lam = (e2 * Ea) / ce;
        xs[0] = kappa;
        xs[1] = rho;
        xs[2] = lam;
        xs[3] = 1.0f / kappa;
    };

    if (!a.use_auto_exp || !a.is_hdr) {
        if (blockIdx.x == 0 && threadIdx.x == 0) finalize_scalars(1.0f);
        return;
    }

    constexpr int nx = 64, ny = 64, total = nx * ny;
    const int tid = threadIdx.x;
    const int idx0 = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;

    float local_sum = 0.0f;
    for (int idx = idx0; idx < total; idx += stride) {
        int j = idx / nx;
        int i = idx - j * nx;
        int x = (2 * i * (a.rw - 1) + (nx - 1)) / (2 * (nx - 1));
        int y = (2 * j * (a.rh - 1) + (ny - 1)) / (2 * (ny - 1));
        float4 c = read_tex_pt(a.h_col, a.col_bx + x, a.col_by + y, a.inv_col_w, a.inv_col_h);
        float L = (0.25f * c.x + 0.5f * c.y + 0.25f * c.z) * a.inv_pre_exp;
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
        for (int i = 0; i < 8; ++i) tot += smem[i];
        atomicAdd(exp_sum, tot);
        __threadfence();
        uint32_t done = atomicAdd(exp_cnt, 1u) + 1u;
        if (done == gridDim.x) {
            float sum = *exp_sum;
            *exp_sum = 0.0f;
            *exp_cnt = 0u;
            float mean = sum / float(total);
            constexpr float K = 0.18f / 0.82f;
            float e = K * expf(-mean);
            float measured = fminf(__half2float(__float2half_rn(e)), 65504.0f);
            finalize_scalars(measured);
        }
    }
}

// =============================================================================
// 6. Output Color Prep (Reset / Fallback Only) & Fused Tiled Input + Color Prep
// =============================================================================
extern "C" __global__ __launch_bounds__(256)
void bpk_out_color(const __grid_constant__ KInStageArgs a) {
    int id = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (id >= a.rw * a.rh) return;
    int rx = id % a.rw, ry = id / a.rw;
    float kappa = reinterpret_cast<const float*>(a.d_xs)[0];
    float4 c = read_tex_pt(a.h_col, a.col_bx + rx, a.col_by + ry, a.inv_col_w, a.inv_col_h);
    store_ctap_raw(c, kappa, a.is_hdr != 0, rx, ry, a.rw,
                   reinterpret_cast<uint2*>(a.d_ctap), reinterpret_cast<__half*>(a.d_ctapT), a.s_ctap);
    if (a.d_mv_dil && a.mv_lowres) {
        int dx = 0, dy = 0;
        k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h,
                        a.depth_inverted != 0, rx, ry, dx, dy);
        float4 mv = read_tex_pt(a.h_mv, k_mtap(rx, dx, a.mv_bx, a.rw), k_mtap(ry, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
        reinterpret_cast<uint32_t*>(a.d_mv_dil)[id] = pack_f32x2_to_f16x2(mv.x, mv.y);
    }
}

// Fused 256-thread Tiled Input Stage + ctap/ctapT Color Prep (1 launch per steady frame!)
extern "C" __global__ __launch_bounds__(256, 4)
void bpk_in_tiled_color(const __grid_constant__ KInStageArgs a) {
    const float* xs = reinterpret_cast<const float*>(a.d_xs);
    const float kappa = xs[0], rho = xs[1], lam = xs[2];
    const bool hdr = (a.is_hdr != 0);
    const bool mvlo = (a.mv_lowres != 0);
    const bool inv_d = (a.depth_inverted != 0);

    const int lane = threadIdx.x;
    const int bx0 = int(blockIdx.x) * 8;
    const int by0 = int(blockIdx.y) * 8;
    const int k = lane & 3;
    const int local = lane >> 2;
    const int bx = bx0 + (local & 7);
    const int by = by0 + (local >> 3);
    const bool active = (bx < a.Bw && by < a.Bh);
    const int id = by * a.Bw + bx;

    if (a.reset) {
        if (active) {
            const int u = 2 * bx + (k & 1), v = 2 * by + (k >> 1);
            const int ofx = 2 * u + 1 - (v & 1), ofy = 2 * v + (u & 1);
            const int rx = int(round_half_away(a.jx + fmaf(float(ofx) + 0.5f, a.a_x, -0.5f)));
            const int ry = int(round_half_away(a.jy + fmaf(float(ofy) + 0.5f, a.a_y, -0.5f)));
            float4 c = read_tex_pt(a.h_col, k_tap(rx, 0, a.col_bx, a.rw), k_tap(ry, 0, a.col_by, a.rh), a.inv_col_w, a.inv_col_h);
            float Yc = k_luma_fma(kappa * fmaxf(c.x, 0.0f), kappa * fmaxf(c.y, 0.0f), kappa * fmaxf(c.z, 0.0f));
            uint16_t h = __half_as_ushort(__float2half_rn(k_S(k_T(lam * k_L(Yc, hdr)))));
            uint2* x0 = reinterpret_cast<uint2*>(a.d_x0);
            x0[size_t(id) * 4 + k] = make_uint2(uint32_t(h) | (uint32_t(h) << 16), 0u);
        }
        return;
    }

    __shared__ float4 sm_cv[24 * 24];
    __shared__ float  sm_om[24 * 24];
    __shared__ float  sm_dep[24 * 24];
    __shared__ float2 sm_mv[24 * 24];

    const int tx0 = k_clampi(int(round_half_away(a.jx + fmaf(float(4 * bx0 + 1), a.a_x, -0.5f))) - 1, a.rw);
    const int ty0 = k_clampi(int(round_half_away(a.jy + fmaf(float(4 * by0 + 1), a.a_y, -0.5f))) - 1, a.rh);
    const int own_x1 = (bx0 + 8 < a.Bw) ? k_clampi(int(round_half_away(a.jx + fmaf(float(4 * (bx0 + 8) + 1), a.a_x, -0.5f))) - 1, a.rw) : a.rw;
    const int own_y1 = (by0 + 8 < a.Bh) ? k_clampi(int(round_half_away(a.jy + fmaf(float(4 * (by0 + 8) + 1), a.a_y, -0.5f))) - 1, a.rh) : a.rh;

    uint2* ctap = reinterpret_cast<uint2*>(a.d_ctap);
    __half* ctapT = reinterpret_cast<__half*>(a.d_ctapT);
    const bool use_sm_mv = mvlo && (a.mv_bx == 0) && (a.mv_by == 0);

    for (int q = lane; q < 24 * 24; q += 256) {
        int raw_x = tx0 + (q % 24), raw_y = ty0 + (q / 24);
        int rx = min(raw_x, a.rw - 1), ry = min(raw_y, a.rh - 1);
        float4 col = read_tex_pt(a.h_col, a.col_bx + rx, a.col_by + ry, a.inv_col_w, a.inv_col_h);
        float R = kappa * sanitize_hdr_ch(col.x), G = kappa * sanitize_hdr_ch(col.y), B = kappa * sanitize_hdr_ch(col.z);
        float Y, Co, Cg;
        k_ycocg(R, G, B, Y, Co, Cg);
        sm_cv[q] = make_float4(Y, Co, Cg, k_phi(Y, hdr));
        sm_om[q] = hdr ? fmaxf(rcp_fast_f32(Y + 1.0f), bits_to_f32(0x38D1B717u)) : 0.0f;
        if (mvlo) {
            sm_dep[q] = read_tex_pt(a.h_dep, a.dep_bx + rx, a.dep_by + ry, a.inv_dep_w, a.inv_dep_h).x;
            if (use_sm_mv) {
                float4 mv = read_tex_pt(a.h_mv, rx, ry, a.inv_mv_w, a.inv_mv_h);
                sm_mv[q] = make_float2(mv.x, mv.y);
            }
        }
        if ((ctap || a.s_ctap) && raw_x < own_x1 && raw_y < own_y1) {
            store_ctap_raw(col, kappa, hdr, raw_x, raw_y, a.rw, ctap, ctapT, a.s_ctap);
        }
    }
    __syncthreads();

    // Precompute dilated low-res MV once per low-res pixel (eliminates 5x depth TEX.2D per output pixel in out_pixel_c!)
    if (a.d_mv_dil && mvlo) {
        uint32_t* mv_dil = reinterpret_cast<uint32_t*>(a.d_mv_dil);
        const int own_w = own_x1 - tx0;
        const int own_h = own_y1 - ty0;
        const int n_own = (own_w > 0 && own_h > 0) ? (own_w * own_h) : 0;
        for (int q = lane; q < n_own; q += 256) {
            int ly = q / own_w, lx = q - ly * own_w;
            int rx = tx0 + lx, ry = ty0 + ly;
            float mvx, mvy;
            if (lx >= 1 && lx <= 22 && ly >= 1 && ly <= 22 && rx > 0 && rx < a.rw - 1 && ry > 0 && ry < a.rh - 1) {
                int idx_c = ly * 24 + lx;
                float c = sm_dep[idx_c];
                float da = sm_dep[idx_c - 25], db = sm_dep[idx_c - 23];
                float dd = sm_dep[idx_c + 23], de = sm_dep[idx_c + 25];
                const float kd = bits_to_f32(0x3A83126Fu);
                bool edge = inv_d ? ((c < 0.5f * (da + de) - kd * c) || (c < 0.5f * (db + dd) - kd * c))
                                  : ((c > fmaf(c, kd, 0.5f * (da + de))) || (c > fmaf(c, kd, 0.5f * (db + dd))));
                int dx = 0, dy = 0;
                if (edge) {
                    float best = c;
                    const float vv[4] = {da, db, dd, de};
                    const int ox[4] = {-1, 1, -1, 1}, oy[4] = {-1, -1, 1, 1};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (inv_d ? (vv[j] > best) : (vv[j] < best)) { best = vv[j]; dx = ox[j]; dy = oy[j]; }
                    }
                }
                if (use_sm_mv) {
                    float2 mv = sm_mv[(ly + dy) * 24 + (lx + dx)];
                    mvx = mv.x; mvy = mv.y;
                } else {
                    float4 mv = read_tex_pt(a.h_mv, k_mtap(rx, dx, a.mv_bx, a.rw), k_mtap(ry, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
                    mvx = mv.x; mvy = mv.y;
                }
            } else {
                int dx = 0, dy = 0;
                k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, rx, ry, dx, dy);
                float4 mv = read_tex_pt(a.h_mv, k_mtap(rx, dx, a.mv_bx, a.rw), k_mtap(ry, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
                mvx = mv.x; mvy = mv.y;
            }
            mv_dil[size_t(ry) * a.rw + rx] = pack_f32x2_to_f16x2(mvx, mvy);
        }
    }

    float ch0 = 0.0f, ch1 = 0.0f, ch3 = 0.0f;
    float hid[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (active) {
        const int u = 2 * bx + (k & 1), v = 2 * by + (k >> 1);

        // 1) Compute 3x3 colour neighbourhood FIRST from SMEM tile (eliminates FineRes fp[4] array!)
        const int cx = int(round_half_away(a.jx + fmaf(float(2 * u + 1), a.a_x, -0.5f)));
        const int cy = int(round_half_away(a.jy + fmaf(float(2 * v + 1), a.a_y, -0.5f)));
        float A[3] = {0.0f, 0.0f, 0.0f}, lo[3], hi[3];
        #pragma unroll
        for (int ddy = -1; ddy <= 1; ++ddy) {
            #pragma unroll
            for (int ddx = -1; ddx <= 1; ++ddx) {
                int rx = k_clampi(cx + ddx, a.rw), ry = k_clampi(cy + ddy, a.rh);
                int lx = rx - tx0, ly = ry - ty0;
                float4 cv; float om;
                if ((unsigned)lx < 24u && (unsigned)ly < 24u) {
                    cv = sm_cv[ly * 24 + lx];
                    om = sm_om[ly * 24 + lx];
                } else {
                    float4 col = read_tex_pt(a.h_col, a.col_bx + rx, a.col_by + ry, a.inv_col_w, a.inv_col_h);
                    float R = kappa * fmaxf(col.x, 0.0f), G = kappa * fmaxf(col.y, 0.0f), B = kappa * fmaxf(col.z, 0.0f);
                    float Y, Co, Cg; k_ycocg(R, G, B, Y, Co, Cg);
                    cv = make_float4(Y, Co, Cg, k_phi(Y, hdr));
                    om = hdr ? fmaxf(rcp_fast_f32(Y + 1.0f), bits_to_f32(0x38D1B717u)) : 0.0f;
                }
                float vv[3] = {cv.x, cv.y, cv.z};
                if (hdr) {
                    A[0] = fmaf(om, vv[0], A[0]); A[1] = fmaf(om, vv[1], A[1]); A[2] = fmaf(om, vv[2], A[2]);
                } else {
                    A[0] += vv[0]; A[1] += vv[1]; A[2] += vv[2];
                }
                bool first = (ddx == -1 && ddy == -1);
                #pragma unroll
                for (int c2 = 0; c2 < 3; ++c2) {
                    float val = vv[c2] * cv.w;
                    lo[c2] = first ? val : fminf(lo[c2], val);
                    hi[c2] = first ? val : fmaxf(hi[c2], val);
                }
            }
        }
        float mu[3] = { A[0] * bits_to_f32(0x3DE38E39u), A[1] * bits_to_f32(0x3DE38E39u), A[2] * bits_to_f32(0x3DE38E39u) };
        if (hdr) {
            float inv_den = rcp_fast_f32(fmaxf(1.0f - mu[0], bits_to_f32(0x38D1B717u)));
            mu[0] *= inv_den; mu[1] *= inv_den; mu[2] *= inv_den;
        }
        float pm = k_phi(mu[0], hdr);
        float mup0 = mu[0] * pm, mup1 = mu[1] * pm, mup2 = mu[2] * pm;
        float eta0 = 0.5f * (hi[0] - lo[0]), inu0 = rcp_fast_f32(fmaf(hi[0] - lo[0], 8.0f, 1.0f));
        float eta1 = 0.5f * (hi[1] - lo[1]), inu1 = rcp_fast_f32(fmaf(hi[1] - lo[1], 8.0f, 1.0f));
        float eta2 = 0.5f * (hi[2] - lo[2]), inu2 = rcp_fast_f32(fmaf(hi[2] - lo[2], 8.0f, 1.0f));

        // 2) Stream 4 fine samples directly using SMEM depth/MV -> accumulate D in place!
        const int oq = (1 - (v & 1)) + 2 * (u & 1);
        float D = 0.0f, own_h0 = 0.0f, own_nx = 0.0f, own_ny = 0.0f;
        bool valid = true;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int fx = 2 * u + (q & 1), fy = 2 * v + (q >> 1);
            float px = float(fx) + 0.5f, py = float(fy) + 0.5f;
            float mvx, mvy;
            if (mvlo) {
                int ix = int(round_half_away(a.jx + fmaf(px, a.a_x, -0.5f)));
                int iy = int(round_half_away(a.jy + fmaf(py, a.a_y, -0.5f)));
                int ldx = ix - tx0, ldy = iy - ty0;
                int dx = 0, dy = 0;
                if ((unsigned)(ldx - 1) < 22u && (unsigned)(ldy - 1) < 22u && ix > 0 && ix < a.rw - 1 && iy > 0 && iy < a.rh - 1) {
                    int idx_c = ldy * 24 + ldx;
                    float c = sm_dep[idx_c];
                    float da = sm_dep[idx_c - 25], db = sm_dep[idx_c - 23];
                    float dd = sm_dep[idx_c + 23], de = sm_dep[idx_c + 25];
                    const float kd = bits_to_f32(0x3A83126Fu);
                    bool edge = inv_d ? ((c < 0.5f * (da + de) - kd * c) || (c < 0.5f * (db + dd) - kd * c))
                                      : ((c > fmaf(c, kd, 0.5f * (da + de))) || (c > fmaf(c, kd, 0.5f * (db + dd))));
                    if (edge) {
                        float best = c;
                        const float vv[4] = {da, db, dd, de};
                        const int ox[4] = {-1, 1, -1, 1}, oy[4] = {-1, -1, 1, 1};
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (inv_d ? (vv[j] > best) : (vv[j] < best)) { best = vv[j]; dx = ox[j]; dy = oy[j]; }
                        }
                    }
                    if (use_sm_mv) {
                        float2 mv = sm_mv[(ldy + dy) * 24 + (ldx + dx)];
                        mvx = mv.x; mvy = mv.y;
                    } else {
                        float4 mv = read_tex_pt(a.h_mv, k_mtap(ix, dx, a.mv_bx, a.rw), k_mtap(iy, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
                        mvx = mv.x; mvy = mv.y;
                    }
                } else {
                    k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, ix, iy, dx, dy);
                    float4 mv = read_tex_pt(a.h_mv, k_mtap(ix, dx, a.mv_bx, a.rw), k_mtap(iy, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
                    mvx = mv.x; mvy = mv.y;
                }
            } else {
                int mx_i = int(round_half_away(fmaf(px, a.mp_x, -0.5f)));
                int my_i = int(round_half_away(fmaf(py, a.mp_y, -0.5f)));
                float4 mv = read_tex_pt(a.h_mv, k_tap(mx_i, 0, a.mv_bx, a.W), k_tap(my_i, 0, a.mv_by, a.H), a.inv_mv_w, a.inv_mv_h);
                mvx = mv.x; mvy = mv.y;
            }
            float mxv = a.sp_x * (mvx + a.mox), myv = a.sp_y * (mvy + a.moy);
            float wx = px + mxv, wy = py + myv;
            valid = valid && (wx * a.xi_x >= 0.0f && wx * a.xi_x <= 1.0f && wy * a.xi_y >= 0.0f && wy * a.xi_y <= 1.0f);
            float4 s = d3d_tex2d(a.h_Hc, wx * a.h_x, wy * a.h_y);
            float h0, h1, h2;
            if (hdr) {
                float f = (s.x < bits_to_f32(0x3F7FBE88u)) ? rcp_fast_f32(1.0f - s.x) : k_decode(s.x);
                float rf = rho * f;
                h0 = s.x * rf; h1 = s.y * rf; h2 = s.z * rf;
            } else {
                h0 = s.x; h1 = s.y; h2 = s.z;
            }
            float ph = k_phi(h0, hdr);
            float dl0 = fmaxf(fabsf(mup0 - h0 * ph) - eta0, 0.0f) * inu0;
            float dl1 = fmaxf(fabsf(mup1 - h1 * ph) - eta1, 0.0f) * inu1;
            float dl2 = fmaxf(fabsf(mup2 - h2 * ph) - eta2, 0.0f) * inu2;
            D += fminf(fmaf(dl2, 0.5f, fmaf(dl0, 2.0f, 0.5f * dl1)), 1.0f);
            if (q == oq) {
                own_h0 = h0;
                own_nx = (float(4 * (fx >> 2) + 2) + mxv) * a.g_x;
                own_ny = (float(4 * (fy >> 2) + 2) + myv) * a.g_y;
            }
        }
        D *= 0.25f;

        // 3) Own sample luma straight from sm_cv (ZERO extra color TEX.2D!)
        int ofx = 2 * u + 1 - (v & 1), ofy = 2 * v + (u & 1);
        int rx = k_clampi(int(round_half_away(a.jx + fmaf(float(ofx) + 0.5f, a.a_x, -0.5f))), a.rw);
        int ry = k_clampi(int(round_half_away(a.jy + fmaf(float(ofy) + 0.5f, a.a_y, -0.5f))), a.rh);
        int lox = rx - tx0, loy = ry - ty0;
        float Yc;
        if ((unsigned)lox < 24u && (unsigned)loy < 24u) {
            Yc = sm_cv[loy * 24 + lox].x;
        } else {
            float4 col = read_tex_pt(a.h_col, a.col_bx + rx, a.col_by + ry, a.inv_col_w, a.inv_col_h);
            Yc = k_luma_fma(kappa * fmaxf(col.x, 0.0f), kappa * fmaxf(col.y, 0.0f), kappa * fmaxf(col.z, 0.0f));
        }
        ch0 = k_S(k_T(lam * k_L(Yc, hdr)));

        float4 hs = d3d_tex2d(a.h_Hh, own_nx, own_ny);
        hid[0] = valid ? hs.x : 0.0f; hid[1] = valid ? hs.y : 0.0f;
        hid[2] = valid ? hs.z : 0.0f; hid[3] = valid ? hs.w : 0.0f;
        ch1 = valid ? k_S(k_T(lam * k_L(own_h0, hdr))) : ch0;
        float d3 = valid ? D : 0.0f;
        ch3 = isfinite(d3) ? d3 : 0.0f;
    }

    // 4-lane warp shuffle transpose for hidden history (zero SMEM!)
    bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0;
    float x_s = __shfl_xor_sync(0xFFFFFFFFu, b0 ? hid[0] : hid[1], 1);
    float y_s = __shfl_xor_sync(0xFFFFFFFFu, b0 ? hid[2] : hid[3], 1);
    float a0 = b0 ? x_s : hid[0], a1 = b0 ? hid[1] : x_s, a2 = b0 ? y_s : hid[2], a3 = b0 ? hid[3] : y_s;
    float z_s = __shfl_xor_sync(0xFFFFFFFFu, b1 ? a0 : a2, 2);
    float w_s = __shfl_xor_sync(0xFFFFFFFFu, b1 ? a1 : a3, 2);
    float s0 = b1 ? z_s : a0, s1 = b1 ? w_s : a1, s2 = b1 ? a2 : z_s, s3 = b1 ? a3 : w_s;

    if (!active) return;
    float hsum = 0.25f * ((s0 + s3) + (s1 + s2));
    uint2* x0_out = reinterpret_cast<uint2*>(a.d_x0);
    x0_out[size_t(id) * 4 + k] = make_uint2(
        pack_f32x2_to_f16x2(ch0, ch1),
        pack_f32x2_to_f16x2(isfinite(hsum) ? hsum : 0.0f, ch3));
}

// Specialized Fast-Path HDR + Low-Res MV + Fused Color Prep + Pre-Dilated SMEM MV Input Kernel!
// Eliminates: (1) duplicate 5-tap depth dilation in q=0..3 via sm_mvd[24*24],
//             (2) duplicate YCoCg/k_encode in store_ctap_raw,
//             (3) 9x per-tap branches/TEX fallbacks in 3x3 color loop,
//             (4) all SDR/reset/full-res-MV branches.
template <bool kFastIn>
__device__ __forceinline__ void bpk_in_tiled_color_hdr_impl(const KInStageArgs& a) {
    const float* xs = reinterpret_cast<const float*>(a.d_xs);
    const float kappa = xs[0], rho = xs[1], lam = xs[2];
    const bool inv_d = (a.depth_inverted != 0);

    const int lane = threadIdx.x;
    const int bx0 = int(blockIdx.x) * 8;
    const int by0 = int(blockIdx.y) * 8;
    const int k = lane & 3;
    const int local = lane >> 2;
    const int bx = bx0 + (local & 7);
    const int by = by0 + (local >> 3);
    const bool active = (bx < a.Bw && by < a.Bh);
    const int id = by * a.Bw + bx;

    // 16128 B exact -> 6 CTAs/SM = 1536 threads/SM (100% max Blackwell occupancy! ch0 packed in sm_vp.w!)
    __shared__ uint2    sm_w[24 * 24];   // half4(om*Y, om*Co, om*Cg, 0)
    __shared__ uint2    sm_vp[24 * 24];  // half4(phi*Y, phi*Co, phi*Cg, ch0=k_S(k_T(lam*Y)))
    __shared__ float    sm_dep[24 * 24];
    __shared__ uint32_t sm_mv[24 * 24];
    __shared__ uint32_t sm_mvd[24 * 24];

    const int tx0 = k_clampi(int(round_half_away(a.jx + fmaf(float(4 * bx0 + 1), a.a_x, -0.5f))) - 1, a.rw);
    const int ty0 = k_clampi(int(round_half_away(a.jy + fmaf(float(4 * by0 + 1), a.a_y, -0.5f))) - 1, a.rh);
    const int own_x1 = (bx0 + 8 < a.Bw) ? k_clampi(int(round_half_away(a.jx + fmaf(float(4 * (bx0 + 8) + 1), a.a_x, -0.5f))) - 1, a.rw) : a.rw;
    const int own_y1 = (by0 + 8 < a.Bh) ? k_clampi(int(round_half_away(a.jy + fmaf(float(4 * (by0 + 8) + 1), a.a_y, -0.5f))) - 1, a.rh) : a.rh;

    uint2* ctap = reinterpret_cast<uint2*>(a.d_ctap);
    __half* ctapT = reinterpret_cast<__half*>(a.d_ctapT);

    // Pass 1: Dense packed concurrent 3-texture (col + dep + mv) load (100% lane utilization, zero dead ctap branch!)
    const int need_x = min(24, (own_x1 - tx0) + 1);
    const int need_y = min(24, (own_y1 - ty0) + 1);
    const int need_cx = min(24, (own_x1 - tx0) + 2);
    const int need_cy = min(24, (own_y1 - ty0) + 2);
    const int n_load = need_cx * need_cy;
    const float inv_ncx = rcp_fast_f32(float(need_cx)) + 1.0e-5f;
    for (int idx = lane; idx < n_load; idx += 256) {
        int ly = int(float(idx) * inv_ncx);
        int lx = idx - ly * need_cx;
        int q = ly * 24 + lx;
        int raw_x = tx0 + lx, raw_y = ty0 + ly;
        int rx = min(raw_x, a.rw - 1), ry = min(raw_y, a.rh - 1);
        float4 col = read_tex_pt(a.h_col, a.col_bx + rx, a.col_by + ry, a.inv_col_w, a.inv_col_h);
        float dep_v = read_tex_pt(a.h_dep, a.dep_bx + rx, a.dep_by + ry, a.inv_dep_w, a.inv_dep_h).x;
        float4 mv = read_tex_pt(a.h_mv, rx, ry, a.inv_mv_w, a.inv_mv_h);
        float R = kappa * sanitize_hdr_ch(col.x), G = kappa * sanitize_hdr_ch(col.y), B = kappa * sanitize_hdr_ch(col.z);
        float Y, Co, Cg;
        k_ycocg(R, G, B, Y, Co, Cg);
        float rcpYp1 = rcp_fast_f32(Y + 1.0f);
        float om = fmaxf(rcpYp1, bits_to_f32(0x38D1B717u));
        float ph = k_phi(Y, true);
        float ch0_v = k_S(k_T(lam * Y));
        sm_w[q]  = make_uint2(pack_f32x2_to_f16x2(om * Y, om * Co), pack_f32x2_to_f16x2(om * Cg, 0.0f));
        sm_vp[q] = make_uint2(pack_f32x2_to_f16x2(ph * Y, ph * Co), pack_f32x2_to_f16x2(ph * Cg, ch0_v));
        sm_dep[q] = dep_v;
        sm_mv[q] = pack_f32x2_to_f16x2(mv.x, mv.y);
        if (raw_x < own_x1 && raw_y < own_y1) {
            float e = (Y < 1000.0f) ? rcpYp1 : k_encode_slow(Y);
            uint32_t p0 = pack_f32x2_to_f16x2(Y * e, Co * e);
            uint32_t p1 = pack_f32x2_to_f16x2(Cg * e, col.w);
            ushort4 u{ uint16_t(p0 & 0xFFFFu), uint16_t(p0 >> 16), uint16_t(p1 & 0xFFFFu), uint16_t(p1 >> 16) };
            surf2Dwrite(u, (cudaSurfaceObject_t)a.s_ctap, raw_x * 8, raw_y);
            if (a.d_ctapT) ctapT[raw_y * a.rw + raw_x] = __ushort_as_half(uint16_t(p0 & 0xFFFFu));
        }
    }
    __syncthreads();

    // Pass 2: Dense packed 5-tap depth-dilated MV ONCE per low-res pixel (zero stack array!)
    uint32_t* mv_dil = reinterpret_cast<uint32_t*>(a.d_mv_dil);
    const int n_mvd = need_x * need_y;
    const float inv_nx = rcp_fast_f32(float(need_x)) + 1.0e-5f;
    for (int idx = lane; idx < n_mvd; idx += 256) {
        int ly = int(float(idx) * inv_nx);
        int lx = idx - ly * need_x;
        int q = ly * 24 + lx;
        int rx = tx0 + lx, ry = ty0 + ly;
        uint32_t mvu = 0u;
        if (lx >= 1 && lx < need_cx - 1 && ly >= 1 && ly < need_cy - 1 && rx > 0 && rx < a.rw - 1 && ry > 0 && ry < a.rh - 1) {
            float c = sm_dep[q];
            float da = sm_dep[q - 25], db = sm_dep[q - 23];
            float dd = sm_dep[q + 23], de = sm_dep[q + 25];
            const float kd = bits_to_f32(0x3A83126Fu);
            bool edge = inv_d ? ((c < 0.5f * (da + de) - kd * c) || (c < 0.5f * (db + dd) - kd * c))
                              : ((c > fmaf(c, kd, 0.5f * (da + de))) || (c > fmaf(c, kd, 0.5f * (db + dd))));
            int dx = 0, dy = 0;
            if (edge) {
                float best = c;
                if (inv_d ? (da > best) : (da < best)) { best = da; dx = -1; dy = -1; }
                if (inv_d ? (db > best) : (db < best)) { best = db; dx =  1; dy = -1; }
                if (inv_d ? (dd > best) : (dd < best)) { best = dd; dx = -1; dy =  1; }
                if (inv_d ? (de > best) : (de < best)) { best = de; dx =  1; dy =  1; }
            }
            mvu = sm_mv[(ly + dy) * 24 + (lx + dx)];
        } else if (rx < a.rw && ry < a.rh) {
            int dx = 0, dy = 0;
            k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, rx, ry, dx, dy);
            float4 mv = read_tex_pt(a.h_mv, k_mtap(rx, dx, 0, a.rw), k_mtap(ry, dy, 0, a.rh), a.inv_mv_w, a.inv_mv_h);
            mvu = pack_f32x2_to_f16x2(mv.x, mv.y);
        }
        sm_mvd[q] = mvu;
        if (rx < own_x1 && ry < own_y1) {
            mv_dil[size_t(ry) * a.rw + rx] = mvu;
        }
    }
    __syncthreads();

    float ch0 = 0.0f, ch1 = 0.0f, ch3 = 0.0f;
    float hid[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (active) {
        const int u = 2 * bx + (k & 1), v = 2 * by + (k >> 1);

        // 1) Packed half4 3x3 colour neighbourhood: 9x (LDS.64 + HADD2 + HMNMX2) instead of 336 FP32 insns!
        const int cx = int(round_half_away(a.jx + fmaf(float(2 * u + 1), a.a_x, -0.5f)));
        const int cy = int(round_half_away(a.jy + fmaf(float(2 * v + 1), a.a_y, -0.5f)));
        const int lcx = cx - tx0, lcy = cy - ty0;
        __half2 A01 = __float2half2_rn(0.0f), A20 = __float2half2_rn(0.0f);
        __half2 lo01, hi01, lo20, hi20;

        if ((unsigned)(lcx - 1) < (unsigned)(need_cx - 2) && (unsigned)(lcy - 1) < (unsigned)(need_cy - 2)) {
            const int base_q = (lcy - 1) * 24 + (lcx - 1);
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c2 = 0; c2 < 3; ++c2) {
                    int idx = base_q + r * 24 + c2;
                    uint2 wv = sm_w[idx];
                    uint2 pv = sm_vp[idx];
                    __half2 w01 = *reinterpret_cast<__half2*>(&wv.x), w20 = *reinterpret_cast<__half2*>(&wv.y);
                    __half2 p01 = *reinterpret_cast<__half2*>(&pv.x), p20 = *reinterpret_cast<__half2*>(&pv.y);
                    if (r == 0 && c2 == 0) {
                        A01 = w01; A20 = w20;
                        lo01 = hi01 = p01; lo20 = hi20 = p20;
                    } else {
                        A01 = __hadd2(A01, w01); A20 = __hadd2(A20, w20);
                        lo01 = __hmin2(lo01, p01); hi01 = __hmax2(hi01, p01);
                        lo20 = __hmin2(lo20, p20); hi20 = __hmax2(hi20, p20);
                    }
                }
            }
        } else {
            #pragma unroll 1
            for (int ddy = -1; ddy <= 1; ++ddy) {
                int ly = min(max(lcy + ddy, 0), need_cy - 1) * 24;
                #pragma unroll 1
                for (int ddx = -1; ddx <= 1; ++ddx) {
                    int idx = ly + min(max(lcx + ddx, 0), need_cx - 1);
                    uint2 wv = sm_w[idx];
                    uint2 pv = sm_vp[idx];
                    __half2 w01 = *reinterpret_cast<__half2*>(&wv.x), w20 = *reinterpret_cast<__half2*>(&wv.y);
                    __half2 p01 = *reinterpret_cast<__half2*>(&pv.x), p20 = *reinterpret_cast<__half2*>(&pv.y);
                    if (ddx == -1 && ddy == -1) {
                        A01 = w01; A20 = w20;
                        lo01 = hi01 = p01; lo20 = hi20 = p20;
                    } else {
                        A01 = __hadd2(A01, w01); A20 = __hadd2(A20, w20);
                        lo01 = __hmin2(lo01, p01); hi01 = __hmax2(hi01, p01);
                        lo20 = __hmin2(lo20, p20); hi20 = __hmax2(hi20, p20);
                    }
                }
            }
        }

        float2 af01 = __half22float2(A01), af20 = __half22float2(A20);
        float2 rng01 = __half22float2(__hsub2(hi01, lo01)), rng20 = __half22float2(__hsub2(hi20, lo20));
        float mu0 = af01.x * bits_to_f32(0x3DE38E39u), mu1 = af01.y * bits_to_f32(0x3DE38E39u), mu2 = af20.x * bits_to_f32(0x3DE38E39u);
        float inv_den = rcp_fast_f32(fmaxf(1.0f - mu0, bits_to_f32(0x38D1B717u)));
        mu0 *= inv_den; mu1 *= inv_den; mu2 *= inv_den;
        float pm = k_phi(mu0, true);
        float mup0 = mu0 * pm, mup1 = mu1 * pm, mup2 = mu2 * pm;
        float eta0 = 0.5f * rng01.x, inu0 = rcp_fast_f32(fmaf(rng01.x, 8.0f, 1.0f));
        float eta1 = 0.5f * rng01.y, inu1 = rcp_fast_f32(fmaf(rng01.y, 8.0f, 1.0f));
        float eta2 = 0.5f * rng20.x, inu2 = rcp_fast_f32(fmaf(rng20.x, 8.0f, 1.0f));

        // 2) Zero-stack scalar ix/iy + batch-issue TEX.2D (1x h_Hh + 1x or 4x h_Hc) concurrently!
        const int oqx = 1 - (v & 1), oqy = (u & 1);
        float4 hs;
        float D = 0.0f, own_h0 = 0.0f;
        bool valid = false;
        int ix_own = 0, iy_own = 0;

        if constexpr (kFastIn || BPK_FAST_IN_1TAP != 0) {
            const int fx_own = 2 * u + oqx;
            const int fy_own = 2 * v + oqy;
            ix_own = k_clampi(int(round_half_away(a.jx + fmaf(float(fx_own) + 0.5f, a.a_x, -0.5f))), a.rw);
            iy_own = k_clampi(int(round_half_away(a.jy + fmaf(float(fy_own) + 0.5f, a.a_y, -0.5f))), a.rh);
            int ldx = min(max(ix_own - tx0, 0), need_x - 1);
            int ldy = min(max(iy_own - ty0, 0), need_y - 1);
            uint32_t mvu = sm_mvd[ldy * 24 + ldx];
            float2 mv_own = __half22float2(*reinterpret_cast<const __half2*>(&mvu));
            float mvx_s = a.sp_x * (mv_own.x + a.mox);
            float mvy_s = a.sp_y * (mv_own.y + a.moy);
            float own_nx = (float(4 * (fx_own >> 2) + 2) + mvx_s) * a.g_x;
            float own_ny = (float(4 * (fy_own >> 2) + 2) + mvy_s) * a.g_y;
            float wox = (float(fx_own) + 0.5f) + mvx_s;
            float woy = (float(fy_own) + 0.5f) + mvy_s;

            hs = d3d_tex2d(a.h_Hh, own_nx, own_ny);
            float4 s0 = d3d_tex2d(a.h_Hc, wox * a.h_x, woy * a.h_y);
            float u_v = wox * a.xi_x, v_v = woy * a.xi_y;
            valid = (u_v >= 0.0f && u_v <= 1.0f && v_v >= 0.0f && v_v <= 1.0f);
            float f = (s0.x < bits_to_f32(0x3F7FBE88u)) ? rcp_fast_f32(1.0f - s0.x) : k_decode_slow(s0.x);
            float rf = rho * f;
            float h0 = s0.x * rf, h1 = s0.y * rf, h2 = s0.z * rf;
            own_h0 = h0;
            float ph = k_phi(h0, true);
            float dl0 = fmaxf(fabsf(mup0 - h0 * ph) - eta0, 0.0f) * inu0;
            float dl1 = fmaxf(fabsf(mup1 - h1 * ph) - eta1, 0.0f) * inu1;
            float dl2 = fmaxf(fabsf(mup2 - h2 * ph) - eta2, 0.0f) * inu2;
            D = fminf(fmaf(dl2, 0.5f, fmaf(dl0, 2.0f, 0.5f * dl1)), 1.0f);
        } else {
            int ix0 = k_clampi(int(round_half_away(a.jx + fmaf(float(2 * u + 0) + 0.5f, a.a_x, -0.5f))), a.rw);
            int ix1 = k_clampi(int(round_half_away(a.jx + fmaf(float(2 * u + 1) + 0.5f, a.a_x, -0.5f))), a.rw);
            int iy0 = k_clampi(int(round_half_away(a.jy + fmaf(float(2 * v + 0) + 0.5f, a.a_y, -0.5f))), a.rh);
            int iy1 = k_clampi(int(round_half_away(a.jy + fmaf(float(2 * v + 1) + 0.5f, a.a_y, -0.5f))), a.rh);
            ix_own = oqx ? ix1 : ix0;
            iy_own = oqy ? iy1 : iy0;
            int ldx0 = min(max(ix0 - tx0, 0), need_x - 1), ldx1 = min(max(ix1 - tx0, 0), need_x - 1);
            int ldy0 = min(max(iy0 - ty0, 0), need_y - 1), ldy1 = min(max(iy1 - ty0, 0), need_y - 1);

            // Fetch all 4 MVs from sm_mvd (scalars -> ZERO stack frame!)
            uint32_t mvu0 = sm_mvd[ldy0 * 24 + ldx0];
            uint32_t mvu1 = sm_mvd[ldy0 * 24 + ldx1];
            uint32_t mvu2 = sm_mvd[ldy1 * 24 + ldx0];
            uint32_t mvu3 = sm_mvd[ldy1 * 24 + ldx1];
            float2 mv0 = __half22float2(*reinterpret_cast<const __half2*>(&mvu0));
            float2 mv1 = __half22float2(*reinterpret_cast<const __half2*>(&mvu1));
            float2 mv2 = __half22float2(*reinterpret_cast<const __half2*>(&mvu2));
            float2 mv3 = __half22float2(*reinterpret_cast<const __half2*>(&mvu3));

            float2 mv_own = oqy ? (oqx ? mv3 : mv2) : (oqx ? mv1 : mv0);
            float own_nx = (float(4 * ((2 * u + oqx) >> 2) + 2) + a.sp_x * (mv_own.x + a.mox)) * a.g_x;
            float own_ny = (float(4 * ((2 * v + oqy) >> 2) + 2) + a.sp_y * (mv_own.y + a.moy)) * a.g_y;

            const float px0 = float(2 * u) + 0.5f, py0 = float(2 * v) + 0.5f;
            float wx0 = px0        + a.sp_x * (mv0.x + a.mox), wy0 = py0        + a.sp_y * (mv0.y + a.moy);
            float wx1 = (px0+1.0f) + a.sp_x * (mv1.x + a.mox), wy1 = py0        + a.sp_y * (mv1.y + a.moy);
            float wx2 = px0        + a.sp_x * (mv2.x + a.mox), wy2 = (py0+1.0f) + a.sp_y * (mv2.y + a.moy);
            float wx3 = (px0+1.0f) + a.sp_x * (mv3.x + a.mox), wy3 = (py0+1.0f) + a.sp_y * (mv3.y + a.moy);

            // Issue ALL 5 TEX.2D back-to-back so all 5 latencies overlap!
            hs = d3d_tex2d(a.h_Hh, own_nx, own_ny);
            float4 s0 = d3d_tex2d(a.h_Hc, wx0 * a.h_x, wy0 * a.h_y);
            float4 s1 = d3d_tex2d(a.h_Hc, wx1 * a.h_x, wy1 * a.h_y);
            float4 s2 = d3d_tex2d(a.h_Hc, wx2 * a.h_x, wy2 * a.h_y);
            float4 s3 = d3d_tex2d(a.h_Hc, wx3 * a.h_x, wy3 * a.h_y);

            auto in_uv = [&](float wx, float wy) -> bool {
                float u_v = wx * a.xi_x, v_v = wy * a.xi_y;
                return (u_v >= 0.0f && u_v <= 1.0f && v_v >= 0.0f && v_v <= 1.0f);
            };
            valid = in_uv(wx0, wy0) && in_uv(wx1, wy1) && in_uv(wx2, wy2) && in_uv(wx3, wy3);

            auto eval_hc = [&](float4 s, float& out_h0) -> float {
                float f = (s.x < bits_to_f32(0x3F7FBE88u)) ? rcp_fast_f32(1.0f - s.x) : k_decode_slow(s.x);
                float rf = rho * f;
                float h0 = s.x * rf, h1 = s.y * rf, h2 = s.z * rf;
                out_h0 = h0;
                float ph = k_phi(h0, true);
                float dl0 = fmaxf(fabsf(mup0 - h0 * ph) - eta0, 0.0f) * inu0;
                float dl1 = fmaxf(fabsf(mup1 - h1 * ph) - eta1, 0.0f) * inu1;
                float dl2 = fmaxf(fabsf(mup2 - h2 * ph) - eta2, 0.0f) * inu2;
                return fminf(fmaf(dl2, 0.5f, fmaf(dl0, 2.0f, 0.5f * dl1)), 1.0f);
            };
            float h0_0, h0_1, h0_2, h0_3;
            D = 0.25f * ((eval_hc(s0, h0_0) + eval_hc(s1, h0_1)) + (eval_hc(s2, h0_2) + eval_hc(s3, h0_3)));
            own_h0 = oqy ? (oqx ? h0_3 : h0_2) : (oqx ? h0_1 : h0_0);
        }

        // 3) Own sample precomputed ch0 straight from sm_vp.w (ZERO sm_Y, ZERO redundant k_S/k_T!)
        int lox = min(max(ix_own - tx0, 0), need_cx - 1);
        int loy = min(max(iy_own - ty0, 0), need_cy - 1);
        ch0 = __half2float(__ushort_as_half(uint16_t(sm_vp[loy * 24 + lox].y >> 16)));

        hid[0] = valid ? hs.x : 0.0f; hid[1] = valid ? hs.y : 0.0f;
        hid[2] = valid ? hs.z : 0.0f; hid[3] = valid ? hs.w : 0.0f;
        ch1 = valid ? k_S(k_T(lam * own_h0)) : ch0;
        float d3 = valid ? D : 0.0f;
        ch3 = isfinite(d3) ? d3 : 0.0f;
    }

    bool b0 = (lane & 1) != 0, b1 = (lane & 2) != 0;
    float x_s = __shfl_xor_sync(0xFFFFFFFFu, b0 ? hid[0] : hid[1], 1);
    float y_s = __shfl_xor_sync(0xFFFFFFFFu, b0 ? hid[2] : hid[3], 1);
    float a0 = b0 ? x_s : hid[0], a1 = b0 ? hid[1] : x_s, a2 = b0 ? y_s : hid[2], a3 = b0 ? hid[3] : y_s;
    float z_s = __shfl_xor_sync(0xFFFFFFFFu, b1 ? a0 : a2, 2);
    float w_s = __shfl_xor_sync(0xFFFFFFFFu, b1 ? a1 : a3, 2);
    float s0 = b1 ? z_s : a0, s1 = b1 ? w_s : a1, s2 = b1 ? a2 : z_s, s3 = b1 ? a3 : w_s;

    if (!active) return;
    float hsum = 0.25f * ((s0 + s3) + (s1 + s2));
    uint2* x0_out = reinterpret_cast<uint2*>(a.d_x0);
    x0_out[size_t(id) * 4 + k] = make_uint2(
        pack_f32x2_to_f16x2(ch0, ch1),
        pack_f32x2_to_f16x2(isfinite(hsum) ? hsum : 0.0f, ch3));
}

extern "C" __global__ __launch_bounds__(256, 6)
void bpk_in_tiled_color_hdr(const __grid_constant__ KInStageArgs a) {
    bpk_in_tiled_color_hdr_impl<false>(a);
}

extern "C" __global__ __launch_bounds__(256, 6)
void bpk_in_tiled_color_hdr_fast(const __grid_constant__ KInStageArgs a) {
    bpk_in_tiled_color_hdr_impl<true>(a);
}

// =============================================================================
// 7. All 11 Fused SM 12.0 Tensor Core Stage Kernels
// =============================================================================
constexpr bool kF16Acc = (BPK_F16_ACC != 0);
constexpr bool kUseFp8 = (BPK_FP8 != 0);

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 6 : 4)
void bpk_stage_e0(const __grid_constant__ KStageArgs a) {
#if BPK_FP8
    bpk_stage_g2_fp8_impl<32, 2, true, KIN_EMBED, 16, 64, false>(a);
#else
    bpk_stage_impl<32, 2, true, KIN_EMBED, 16, 64, false, kF16Acc, kUseFp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 4 : 3)
void bpk_stage_e1(const __grid_constant__ KStageArgs a) {
#if BPK_FP8
    bpk_stage_g2_fp8_impl<64, 2, true, KIN_MAP, 64, 64, false>(a);
#else
    bpk_stage_impl<64, 2, true, KIN_MAP, 64, 64, false, kF16Acc, kUseFp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 4 : 3)
void bpk_stage_e2(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<64, 2, false, KIN_MAP, 64, 96, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 3 : 2)
void bpk_stage_e3(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<96, 4, false, KIN_MAP, 96, 128, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void bpk_stage_e4(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<128, 4, false, KIN_MAP, 128, 160, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void bpk_stage_m(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<160, 8, false, KIN_MAP, 160, 0, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void bpk_stage_d4(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<128, 4, false, KIN_EXPAND, 160, 0, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 3 : 2)
void bpk_stage_d3(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<96, 4, false, KIN_EXPAND, 128, 0, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 4 : 3)
void bpk_stage_d2(const __grid_constant__ KStageArgs a) {
    bpk_stage_impl<64, 2, false, KIN_EXPAND, 96, 0, false, kF16Acc, kUseFp8>(a);
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 4 : 3)
void bpk_stage_d1(const __grid_constant__ KStageArgs a) {
#if BPK_FP8
    bpk_stage_g2_fp8_impl<64, 2, false, KIN_EXPAND, 64, 0, false>(a);
#else
    bpk_stage_impl<64, 2, false, KIN_EXPAND, 64, 0, false, kF16Acc, kUseFp8>(a);
#endif
}

extern "C" __global__ __launch_bounds__(128, BPK_FP8 ? 5 : 4)
void bpk_stage_d0(const __grid_constant__ KStageArgs a) {
#if BPK_FP8
    bpk_stage_g2_fp8_impl<32, 2, true, KIN_EXPAND, 64, 0, true>(a);
#else
    bpk_stage_impl<32, 2, true, KIN_EXPAND, 64, 0, true, kF16Acc, kUseFp8>(a);
#endif
}

#if BPK_FP8
extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_e4_w2_fp8(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_fp8_impl<128, 4, KIN_MAP, 128, 160>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_m_w2_fp8(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_fp8_impl<160, 8, KIN_MAP, 160, 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_d4_w2_fp8(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_fp8_impl<128, 4, KIN_EXPAND, 160, 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_persist_e4md4_w2_fp8(const __grid_constant__ KPersistMidArgs a) {
    __shared__ alignas(16) Wide2Fp8SharedBuf sm; // 40960 B <= 48 KB static SMEM!
    uint32_t* sync_ptr = reinterpret_cast<uint32_t*>(a.d_grid_sync);
    const int bid = int(blockIdx.x);
    const int ncta = int(gridDim.x);
    uint32_t target = a.sync_base;

    {
        const KStageArgs& sa = a.st[2]; // e4
        const int nwin = sa.nwx * sa.nwy;
        for (int wi = bid; wi < nwin; wi += ncta) {
            int wb = wi / sa.nwx;
            bpk_stage_wide2_fp8_win<128, 4, KIN_MAP, 128, 160>(sa, sm, wi - wb * sa.nwx, wb);
        }
        target += uint32_t(ncta);
        grid_barrier_monotonic(sync_ptr, target);
    }
    {
        const KStageArgs& sa = a.st[3]; // m
        const int nwin = sa.nwx * sa.nwy;
        for (int wi = bid; wi < nwin; wi += ncta) {
            int wb = wi / sa.nwx;
            bpk_stage_wide2_fp8_win<160, 8, KIN_MAP, 160, 0, true>(sa, sm, wi - wb * sa.nwx, wb);
        }
        target += uint32_t(ncta);
        grid_barrier_monotonic(sync_ptr, target);
    }
    {
        const KStageArgs& sa = a.st[4]; // d4
        const int nwin = sa.nwx * sa.nwy;
        for (int wi = bid; wi < nwin; wi += ncta) {
            int wb = wi / sa.nwx;
            bpk_stage_wide2_fp8_win<128, 4, KIN_EXPAND, 160, 0, true>(sa, sm, wi - wb * sa.nwx, wb);
        }
    }
}
#endif

#if BPK_F16_ACC && !BPK_FP8
// Pure-FP16 SM 12.0 Specialized G=2 (2-Windows/CTA) & Zero-Spill Wide2 (256t) Kernels!
extern "C" __global__ __launch_bounds__(128, 3)
void bpk_stage_e0_g4(const __grid_constant__ KStageArgs a) {
    bpk_stage_g4_c32_f16_impl<KIN_EMBED, 16, 64, false>(a);
}

extern "C" __global__ __launch_bounds__(128, 3)
void bpk_stage_d0_g4(const __grid_constant__ KStageArgs a) {
    bpk_stage_g4_c32_f16_impl<KIN_EXPAND, 64, 0, true>(a);
}

extern "C" __global__ __launch_bounds__(128, 5)
void bpk_stage_e0_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<32, 2, true, KIN_EMBED, 16, 64, false>(a);
}

extern "C" __global__ __launch_bounds__(128, 3)
void bpk_stage_e1_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<64, 2, true, KIN_MAP, 64, 64, false>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void bpk_stage_e2_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<64, 2, false, KIN_MAP, 64, 96, false>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_e4_w2(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_f16_impl<128, 4, KIN_MAP, 128, 160>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_m_w2(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_f16_impl<160, 8, KIN_MAP, 160, 0>(a);
}

extern "C" __global__ __launch_bounds__(256, 1)
void bpk_stage_d4_w2(const __grid_constant__ KStageArgs a) {
    bpk_stage_wide2_f16_impl<128, 4, KIN_EXPAND, 160, 0>(a);
}

extern "C" __global__ __launch_bounds__(128, 2)
void bpk_stage_d2_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<64, 2, false, KIN_EXPAND, 96, 0, false>(a);
}

extern "C" __global__ __launch_bounds__(128, 3)
void bpk_stage_d1_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<64, 2, false, KIN_EXPAND, 64, 0, false>(a);
}

extern "C" __global__ __launch_bounds__(128, 5)
void bpk_stage_d0_g2(const __grid_constant__ KStageArgs a) {
    bpk_stage_g2_f16_impl<32, 2, true, KIN_EXPAND, 64, 0, true>(a);
}
#endif

// =============================================================================
// 8. Output Reconstruction Stage (Zero-SMEM, Packed uint2 L_in, Specialized HDR)
// =============================================================================
struct AxisC {
    int n;
    float c0, c1, c2, c3, beta, betap;
};

__device__ __forceinline__ AxisC calc_axis(float w) {
    AxisC a;
    float q = fmaf(w - 0.5f, 2.0f, 0.5f);
    float t = floorf(q - 0.5f) + 0.5f;
    float f = __saturatef(q - t);
    float f2 = f * f, f3 = f2 * f;
    a.c0 = f2 - 0.5f * (f + f3);
    a.c1 = (1.5f * f3 - 2.5f * f2) + 1.0f;
    a.c3 = 0.5f * (f3 - f2);
    a.c2 = ((1.0f - a.c0) - a.c1) - a.c3;
    a.beta = a.c1 * rcp_fast_f32(a.c1 + a.c2);
    a.betap = 1.0f - a.beta;
    float nn = t - 0.5f;
    a.n = isnan(nn) ? -1000000000 : int(fmaxf(fminf(nn, 1.0e9f), -1.0e9f));
    return a;
}

__device__ __forceinline__ float k_cubic(float Am1, float A0, float A1, float A2, const AxisC& a) {
    constexpr float lam = 1.37f;
    float r = fmaf(a.beta, A0, a.betap * A1);
    r = fmaf(lam * a.c0, __saturatef(Am1), r);
    r = fmaf(lam * (a.c1 - a.beta), __saturatef(A0), r);
    r = fmaf(lam * (a.c2 - a.betap), __saturatef(A1), r);
    return fmaf(lam * a.c3, __saturatef(A2), r);
}

__device__ __noinline__ float4 k_eval_L_fallback(
    const uint2* L_quad, uint32_t h_L_in, float invW16, float invH16, int W16, int LW, int LH, AxisC axx, AxisC axy)
{
    const float c99 = bits_to_f32(0x3F7D70A4u);
    constexpr float lam = 1.37f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    float lo0 = 0.0f, hi0 = 0.0f, lo1 = 0.0f, hi1 = 0.0f, lo2 = 0.0f, hi2 = 0.0f, lo3 = 0.0f, hi3 = 0.0f;
    #pragma unroll 1
    for (int r = 0; r < 5; ++r) {
        int cy = k_clampi(axy.n - 1 + r, LH);
        auto rd_fb = [&](int dc) -> float {
            int cx = k_clampi(axx.n - 1 + dc, LW);
            uint2 q = h_L_in
                ? d3d_tex2d_u32x2(h_L_in, (float(cx >> 1) + 0.5f) * invW16, (float(cy >> 1) + 0.5f) * invH16)
                : __ldg(&L_quad[size_t(cy >> 1) * W16 + (cx >> 1)]);
            uint32_t pair = (cy & 1) ? q.y : q.x;
            uint16_t bits = uint16_t((cx & 1) ? (pair >> 16) : (pair & 0xFFFFu));
            float vl = __half2float(__ushort_as_half(bits));
            return (vl < c99) ? vl : fmaf(vl - c99, 0.001f, c99);
        };
        float v0 = rd_fb(0), v1 = rd_fb(1), v2 = rd_fb(2), v3 = rd_fb(3), v4 = rd_fb(4);
        float r0 = k_cubic(v0, v1, v2, v3, axx), s0 = __saturatef(r0);
        float r1 = k_cubic(v1, v2, v3, v4, axx), s1 = __saturatef(r1);
        if (r == 0) {
            e0 = lam * axy.c0 * s0; e1 = lam * axy.c0 * s1;
        } else if (r == 1) {
            e0 = fmaf(lam * (axy.c1 - axy.beta), s0, fmaf(axy.beta, r0, e0));
            e1 = fmaf(lam * (axy.c1 - axy.beta), s1, fmaf(axy.beta, r1, e1));
            e2 = lam * axy.c0 * s0; e3 = lam * axy.c0 * s1;
            lo0 = fminf(v1, v2); hi0 = fmaxf(v1, v2);
            lo1 = fminf(v2, v3); hi1 = fmaxf(v2, v3);
        } else if (r == 2) {
            e0 = fmaf(lam * (axy.c2 - axy.betap), s0, fmaf(axy.betap, r0, e0));
            e1 = fmaf(lam * (axy.c2 - axy.betap), s1, fmaf(axy.betap, r1, e1));
            e2 = fmaf(lam * (axy.c1 - axy.beta), s0, fmaf(axy.beta, r0, e2));
            e3 = fmaf(lam * (axy.c1 - axy.beta), s1, fmaf(axy.beta, r1, e3));
            lo2 = fminf(v1, v2); hi2 = fmaxf(v1, v2);
            lo3 = fminf(v2, v3); hi3 = fmaxf(v2, v3);
            lo0 = fminf(lo0, lo2); hi0 = fmaxf(hi0, hi2);
            lo1 = fminf(lo1, lo3); hi1 = fmaxf(hi1, hi3);
        } else if (r == 3) {
            e0 = fmaf(lam * axy.c3, s0, e0); e1 = fmaf(lam * axy.c3, s1, e1);
            e2 = fmaf(lam * (axy.c2 - axy.betap), s0, fmaf(axy.betap, r0, e2));
            e3 = fmaf(lam * (axy.c2 - axy.betap), s1, fmaf(axy.betap, r1, e3));
            lo2 = fminf(lo2, fminf(v1, v2)); hi2 = fmaxf(hi2, fmaxf(v1, v2));
            lo3 = fminf(lo3, fminf(v2, v3)); hi3 = fmaxf(hi3, fmaxf(v2, v3));
        } else {
            e2 = fmaf(lam * axy.c3, s0, e2); e3 = fmaf(lam * axy.c3, s1, e3);
        }
    }
    return make_float4(
        fminf(fmaxf(e0, lo0), hi0),
        fminf(fmaxf(e1, lo1), hi1),
        fminf(fmaxf(e2, lo2), hi2),
        fminf(fmaxf(e3, lo3), hi3));
}

// Block: 128 threads = 4 warps = 16x8 pixels (each warp = 16x2 -> F2 via 2 warp shuffles).
// kFastHdrMode: 0=generic, 1=HDR RGBA16F, 2=HDR R11G11B10_FLOAT (Alan Wake 2 / Northlight!)
template <int kFastHdrMode>
__device__ __forceinline__ void bpk_out_pixel_impl(const KOutStageArgs& a) {
    constexpr bool kFastHdr = (kFastHdrMode != 0);
    const float* xs = reinterpret_cast<const float*>(a.d_xs);
    const float rho = xs[1], kinv = xs[3];
    const bool hdr = kFastHdr ? true : (a.is_hdr != 0);
    const bool mvlo = kFastHdr ? true : (a.mv_lowres != 0);
    const bool inv_d = (a.depth_inverted != 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lx = lane & 15;                 // 0..15
    const int ly = (warp << 1) | (lane >> 4); // 0..7
    const int tiles_x = a.W16 >> 4;
    const int tiles_y = a.H16 >> 3;
    const int tile = blockIdx.x;
    // 8x8 super-tile swizzle (128x64 px bands) for optimal L2 locality on Hc_in, L_in, ctap, ctapT
    const int sg_h = 8;
    const int n_full_rows = tiles_y / sg_h;
    const int full_tiles = n_full_rows * sg_h * tiles_x;
    int tx, ty;
    if (tile < full_tiles) {
        int band = tile / (sg_h * tiles_x);
        int rem  = tile - band * (sg_h * tiles_x);
        tx = rem / sg_h;
        ty = band * sg_h + (rem - tx * sg_h);
    } else {
        int rem = tile - full_tiles;
        int rem_h = tiles_y - n_full_rows * sg_h;
        tx = rem / rem_h;
        ty = n_full_rows * sg_h + (rem - tx * rem_h);
    }
    const int bx0_out = tx * 16;
    const int by0_out = ty * 8;
    const uint32_t xy_packed = uint32_t(bx0_out + lx) | (uint32_t(by0_out + ly) << 16);
    #define x_cur int(xy_packed & 0xFFFFu)
    #define y_cur int(xy_packed >> 16)
    const int x = x_cur;
    const int y = y_cur;
    const float px = float(x) + 0.5f, py = float(y) + 0.5f;

    // 3.1 Pre-packed 4-byte compact pixel head: low16=alpha (FP16), high16=(q0<<4)|q1
    int hu, hv;
    if constexpr (kFastHdr) {
        int u = x >> 1, v = y >> 1;
        hu = (x < 4 * a.Bw) ? u : (2 * a.Bw - 2 + (u & 1));
        hv = (y < 4 * a.Bh) ? v : (2 * a.Bh - 2 + (v & 1));
    } else {
        int u = int(truncf(a.s_factor * float(x)));
        int v = int(truncf(a.s_factor * float(y)));
        hu = 2 * min(u >> 1, a.Bw - 1) + (u & 1);
        hv = 2 * min(v >> 1, a.Bh - 1) + (v & 1);
    }
    const uint32_t* head_pix = reinterpret_cast<const uint32_t*>(a.d_head_pix);
    uint32_t hp_raw = __ldg(&head_pix[size_t(hv) * (2 * a.Bw) + hu]);
    const float alpha = __half2float(__ushort_as_half(uint16_t(hp_raw & 0xFFFFu)));
    const int q01 = int(hp_raw >> 16);

    // 3.3 Motion (ZERO k_nearest_depth / ZERO h_dep fetches -> 1 coalesced LDG.32 from half2 mv_dil!)
    float mvx, mvy;
    if (mvlo) {
        int ix = k_clampi(int(round_half_away(fmaf(px, a.rhox, a.jmx))), a.rw);
        int iy = k_clampi(int(round_half_away(fmaf(py, a.rhoy, a.jmy))), a.rh);
        if constexpr (kFastHdr) {
            uint32_t mvu = __ldg(&reinterpret_cast<const uint32_t*>(a.d_mv_dil)[size_t(iy) * a.rw + ix]);
            float2 mv = __half22float2(*reinterpret_cast<const __half2*>(&mvu));
            mvx = mv.x; mvy = mv.y;
        } else if (a.d_mv_dil) {
            uint32_t mvu = __ldg(&reinterpret_cast<const uint32_t*>(a.d_mv_dil)[size_t(iy) * a.rw + ix]);
            float2 mv = __half22float2(*reinterpret_cast<const __half2*>(&mvu));
            mvx = mv.x; mvy = mv.y;
        } else {
            int dx, dy;
            k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, ix, iy, dx, dy);
            float4 mv = read_tex_pt(a.h_mv, k_mtap(ix, dx, a.mv_bx, a.rw), k_mtap(iy, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
            mvx = mv.x; mvy = mv.y;
        }
    } else {
        int mx_i = int(round_half_away(px - 0.5f)), my_i = int(round_half_away(py - 0.5f));
        float4 mv = read_tex_pt(a.h_mv, a.mv_bx + k_clampi(mx_i, a.W), a.mv_by + k_clampi(my_i, a.H), a.inv_mv_w, a.inv_mv_h);
        mvx = mv.x; mvy = mv.y;
    }
    float wx = fmaf(a.spx, mvx + a.mox, px);
    float wy = fmaf(a.spy, mvy + a.moy, py);

    // 3.4 Validity + 3.5 Colour history + 4.1 Hoisted ctap bilinear (+ optional hoisted sm_T TLD4.R)
    bool valid = (!a.reset) && (wx * a.invW >= 0.0f) && (wx * a.invW <= 1.0f) &&
                 (wy * a.invH >= 0.0f) && (wy * a.invH <= 1.0f);
    float4 Hh = d3d_tex2d(a.h_Hc, wx * a.invW16, wy * a.invH16);
    const float ux_f = fmaf(px, a.rhox, a.jmx);
    const float uy_f = fmaf(py, a.rhoy, a.jmy);
    __half2 cb_yc, cb_ga;
#if BPK_USE_SM_T
    __shared__ __half sm_T[kFastHdr ? 16 : 1][kFastHdr ? 28 : 1];
#endif
    if constexpr (kFastHdr) {
        float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
        cb_yc = __floats2half2_rn(cb.x, cb.y);
        cb_ga = __floats2half2_rn(cb.z, cb.w);
#if BPK_USE_SM_T
        if (tid < 112) {
            int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - 3;
            int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - 3;
            int qy = tid / 14;
            int qx = tid - qy * 14;
            float uq = (float(t0x_sm + 2 * qx) + 1.0f) * a.inv_rw;
            float vq = (float(t0y_sm + 2 * qy) + 1.0f) * a.inv_rh;
            float4 g4 = d3d_tld4_r(a.h_ctap, uq, vq);
            *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 0][2 * qx]) = pack_f32x2_to_f16x2(g4.w, g4.z);
            *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 1][2 * qx]) = pack_f32x2_to_f16x2(g4.x, g4.y);
        }
#endif
    }

    // 3.6 Luma History: 8-tap Sharpened Hardware Bilinear Catmull-Rom on 2D Morton R16F tex_L (BPK_L_CATMULL8) vs Linear Buffer
    const float c99 = bits_to_f32(0x3F7D70A4u);
    float ellv[4];
#if BPK_L_CATMULL8
    {
        AxisC axx = calc_axis(wx), axy = calc_axis(wy);
        constexpr float lam = 1.37f;
        const float wx0 = lam * axx.c0, wx3 = lam * axx.c3;
        const float wx1 = fmaf(lam, axx.c1 - axx.beta, axx.beta);
        const float wx2 = fmaf(lam, axx.c2 - axx.betap, axx.betap);
        const float wx12 = wx1 + wx2;
        const float tx12 = wx2 * rcp_fast_f32(wx12);

        const float wy0 = lam * axy.c0, wy3 = lam * axy.c3;
        const float wy1 = fmaf(lam, axy.c1 - axy.beta, axy.beta);
        const float wy2 = fmaf(lam, axy.c2 - axy.betap, axy.betap);
        const float wy12 = wy1 + wy2;
        const float ty12 = wy2 * rcp_fast_f32(wy12);

        const float invLW = 0.5f * a.invW16, invLH = 0.5f * a.invH16;
        const float u0 = (float(axx.n) + tx12 + 0.5f) * invLW;
        const float u1 = u0 + invLW;
        const float v0 = (float(axy.n) + ty12 + 0.5f) * invLH;
        const float v1 = v0 + invLH;
        const float uL = (float(axx.n - 1) + 0.5f) * invLW;
        const float uR = (float(axx.n + 3) + 0.5f) * invLW;
        const float vT = (float(axy.n - 1) + 0.5f) * invLH;
        const float vB = (float(axy.n + 3) + 0.5f) * invLH;

        auto rdL = [&](float u, float v) -> float {
            float val = d3d_tex2d(a.h_L_in, u, v).x;
            return fmaf(-0.999f, fmaxf(val - c99, 0.0f), val);
        };

        // 4 center bilinear taps + 4 outer-edge midpoint taps = ONLY 8 R16F TEX.2D fetches!
        float C00 = rdL(u0, v0);
        float C10 = rdL(u1, v0);
        float C01 = rdL(u0, v1);
        float C11 = rdL(u1, v1);
        float Lm  = rdL(uL, v0 + 0.5f * invLH);
        float Rm  = rdL(uR, v0 + 0.5f * invLH);
        float Tm  = rdL(u0 + 0.5f * invLW, vT);
        float Bm  = rdL(u0 + 0.5f * invLW, vB);

        const float wC = wx12 * wy12;
        const float wL = wx0 * wy12, wR = wx3 * wy12;
        const float wT = wx12 * wy0, wB = wx12 * wy3;
        const float inv_s = rcp_fast_f32(wC + wL + wR + wT + wB);

        auto eval_cr = [&](float c, float l, float r, float t, float b) -> float {
            float v = fmaf(wC, c, fmaf(wL, l, fmaf(wR, r, fmaf(wT, t, wB * b)))) * inv_s;
            float lo = fminf(c, fminf(fminf(l, r), fminf(t, b)));
            float hi = fmaxf(c, fmaxf(fmaxf(l, r), fmaxf(t, b)));
            return fminf(fmaxf(v, lo), hi);
        };
        ellv[0] = eval_cr(C00, Lm,  C10, Tm,  C01);
        ellv[1] = eval_cr(C10, C00, Rm,  Tm,  C11);
        ellv[2] = eval_cr(C01, Lm,  C11, C00, Bm);
        ellv[3] = eval_cr(C11, C01, Rm,  C10, Bm);
    }
#else
    {
        // Software-pipelined 9x LDG.64 across 3 quad-rows (0 spills, 0 barriers!)
        AxisC axx = calc_axis(wx), axy = calc_axis(wy);
        const int LW = 2 * a.W16, LH = 2 * a.H16;
        const uint2* L_quad = reinterpret_cast<const uint2*>(a.d_L_in);
        const int ax0 = axx.n - 1, ay0 = axy.n - 1;
        bool need_fb = !((unsigned)ax0 <= (unsigned)(LW - 6) && (unsigned)ay0 <= (unsigned)(LH - 6));
        if (!need_fb) {
            constexpr float lam = 1.37f;
            const __half2 k0 = __float2half2_rn(lam * axx.c0);
            const __half2 k1 = __float2half2_rn(fmaf(lam, axx.c1 - axx.beta, axx.beta));
            const __half2 k2 = __float2half2_rn(fmaf(lam, axx.c2 - axx.betap, axx.betap));
            const __half2 k3 = __float2half2_rn(lam * axx.c3);
            const __half2 yb = __float2half2_rn(axy.beta), ybp = __float2half2_rn(axy.betap);
            const __half2 y0 = __float2half2_rn(lam * axy.c0);
            const __half2 y1 = __float2half2_rn(lam * (axy.c1 - axy.beta));
            const __half2 y2 = __float2half2_rn(lam * (axy.c2 - axy.betap));
            const __half2 y3 = __float2half2_rn(lam * axy.c3);
            const __half2 h0_2 = __float2half2_rn(0.0f), h1_2 = __float2half2_rn(1.0f);

            __half2 acc0 = h0_2, acc1 = h0_2;
            __half2 lo0, hi0, lo1, hi1;
            __half2 m2 = h0_2;
            const uint2* base_Lq = L_quad + size_t(ay0 >> 1) * a.W16 + (ax0 >> 1);
            const bool oy = (ay0 & 1) != 0;
            const uint32_t perm0 = (ax0 & 1) ? 0x5432u : 0x3210u;
            const uint32_t perm1 = (ax0 & 1) ? 0x7654u : 0x5432u;

            auto proc_row = [&](uint32_t w0, uint32_t w1, uint32_t w2, int r) {
                uint32_t u0 = __byte_perm(w0, w1, perm0);
                uint32_t u1 = __byte_perm(w0, w1, perm1);
                uint32_t u2 = __byte_perm(w1, w2, perm0);
                uint32_t u3 = __byte_perm(w1, w2, perm1);
                __half2 p0 = *reinterpret_cast<__half2*>(&u0);
                __half2 p1 = *reinterpret_cast<__half2*>(&u1);
                __half2 p2 = *reinterpret_cast<__half2*>(&u2);
                __half2 p3 = *reinterpret_cast<__half2*>(&u3);
                m2 = __hmax2_nan(m2, __hmax2_nan(p0, __hmax2_nan(p2, p3)));
                __half2 Rr = __hfma2(k3, p3, __hfma2(k2, p2, __hfma2(k1, p1, __hmul2(k0, p0))));
                __half2 Rs = __hmin2(__hmax2(Rr, h0_2), h1_2);
                if (r == 0) {
                    acc0 = __hmul2(y0, Rs);
                } else if (r == 1) {
                    acc0 = __hfma2(y1, Rs, __hfma2(yb, Rr, acc0));
                    acc1 = __hmul2(y0, Rs);
                    lo0 = __hmin2(p1, p2); hi0 = __hmax2(p1, p2);
                } else if (r == 2) {
                    acc0 = __hfma2(y2, Rs, __hfma2(ybp, Rr, acc0));
                    acc1 = __hfma2(y1, Rs, __hfma2(yb, Rr, acc1));
                    lo1 = __hmin2(p1, p2); hi1 = __hmax2(p1, p2);
                    lo0 = __hmin2(lo0, lo1); hi0 = __hmax2(hi0, hi1);
                } else if (r == 3) {
                    acc0 = __hfma2(y3, Rs, acc0);
                    acc1 = __hfma2(y2, Rs, __hfma2(ybp, Rr, acc1));
                    lo1 = __hmin2(lo1, __hmin2(p1, p2)); hi1 = __hmax2(hi1, __hmax2(p1, p2));
                } else {
                    acc1 = __hfma2(y3, Rs, acc1);
                }
            };
#if BPK_L_QUAD_TEX
            const float qu0 = (float(ax0 >> 1) + 0.5f) * a.invW16;
            const float qv0 = (float(ay0 >> 1) + 0.5f) * a.invH16;
            uint2 a0 = d3d_tex2d_u32x2(a.h_L_in, qu0, qv0);
            uint2 a1 = d3d_tex2d_u32x2(a.h_L_in, qu0 + a.invW16, qv0);
            uint2 a2 = d3d_tex2d_u32x2(a.h_L_in, qu0 + 2.0f * a.invW16, qv0);
            uint2 b0 = d3d_tex2d_u32x2(a.h_L_in, qu0, qv0 + a.invH16);
            uint2 b1 = d3d_tex2d_u32x2(a.h_L_in, qu0 + a.invW16, qv0 + a.invH16);
            uint2 b2 = d3d_tex2d_u32x2(a.h_L_in, qu0 + 2.0f * a.invW16, qv0 + a.invH16);
            proc_row(oy ? a0.y : a0.x, oy ? a1.y : a1.x, oy ? a2.y : a2.x, 0);
            uint2 c0 = d3d_tex2d_u32x2(a.h_L_in, qu0, qv0 + 2.0f * a.invH16);
            uint2 c1 = d3d_tex2d_u32x2(a.h_L_in, qu0 + a.invW16, qv0 + 2.0f * a.invH16);
            uint2 c2 = d3d_tex2d_u32x2(a.h_L_in, qu0 + 2.0f * a.invW16, qv0 + 2.0f * a.invH16);
#else
            const uint2* qr0 = base_Lq;
            const uint2* qr1 = base_Lq + a.W16;
            const uint2* qr2 = base_Lq + 2 * a.W16;
            uint2 a0 = __ldg(qr0 + 0), a1 = __ldg(qr0 + 1), a2 = __ldg(qr0 + 2);
            uint2 b0 = __ldg(qr1 + 0), b1 = __ldg(qr1 + 1), b2 = __ldg(qr1 + 2);
            proc_row(oy ? a0.y : a0.x, oy ? a1.y : a1.x, oy ? a2.y : a2.x, 0);
            uint2 c0 = __ldg(qr2 + 0), c1 = __ldg(qr2 + 1), c2 = __ldg(qr2 + 2);
#endif
            proc_row(oy ? b0.x : a0.y, oy ? b1.x : a1.y, oy ? b2.x : a2.y, 1);
            proc_row(oy ? b0.y : b0.x, oy ? b1.y : b1.x, oy ? b2.y : b2.x, 2);
            proc_row(oy ? c0.x : b0.y, oy ? c1.x : b1.y, oy ? c2.x : b2.y, 3);
            proc_row(oy ? c0.y : c0.x, oy ? c1.y : c1.x, oy ? c2.y : c2.x, 4);

            const __half h_c99 = __ushort_as_half(0x3BEDu);
            if (__hlt(__low2half(m2), h_c99) && __hlt(__high2half(m2), h_c99)) {
                float2 e0 = __half22float2(__hmin2(__hmax2(acc0, lo0), hi0));
                float2 e1 = __half22float2(__hmin2(__hmax2(acc1, lo1), hi1));
                ellv[0] = e0.x; ellv[1] = e0.y; ellv[2] = e1.x; ellv[3] = e1.y;
            } else {
                need_fb = true;
            }
        }
        if (need_fb) {
            float4 fb = k_eval_L_fallback(L_quad, BPK_L_QUAD_TEX ? a.h_L_in : 0u, a.invW16, a.invH16, a.W16, LW, LH, axx, axy);
            ellv[0] = fb.x; ellv[1] = fb.y; ellv[2] = fb.z; ellv[3] = fb.w;
        }
    }
#endif

    // 3.8 / 3.9 History luma (zero speculative MUFU.LG2/EX2!)
    float Hl[4];
    if (hdr) {
        if (rho == 1.0f) {
            Hl[0] = ellv[0]; Hl[1] = ellv[1]; Hl[2] = ellv[2]; Hl[3] = ellv[3];
        } else {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            const float rm1 = rho - 1.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float ev = ellv[s];
                float re = rho * ev;
                if (ev >= 0.0f && ev < dec_t && re < 1000.0f * (1.0f - ev)) {
                    Hl[s] = re * rcp_fast_f32(fmaf(rm1, ev, 1.0f));
                } else {
                    Hl[s] = k_reexpose_slow(ev, rho);
                }
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) Hl[s] = rho * ellv[s];
    }

    // 3.10 Confidence + pack live history state into half2 (saves 6 regs across 4x3 loop -> <= 48 regs 0 spills!)
    float chk = fmaf(alpha, Hh.z, fmaf(Hh.x, Hh.y, fmaf(Hl[0], Hl[1], Hl[2] * Hl[3])));
    valid = valid && isfinite(chk);
    float alphap = valid ? alpha : 1.0f;
    float bp = valid ? Hh.w : 1.0f;
    if (!valid) {
        Hl[0] = Hl[1] = Hl[2] = Hl[3] = 0.0f;
        Hh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = fmaf(alphap, 1.0f - bp, bp);
    float m1 = fmaf(bp, 1.0f - alphap * alphap, alphap * alphap);
    const float age_out = __saturatef(fmaxf(m1 * rcp_fast_f32(m1 + 1.0f), 0.01f));
    const __half2 Hl_01 = __floats2half2_rn(Hl[0], Hl[1]);
    const __half2 Hl_23 = __floats2half2_rn(Hl[2], Hl[3]);
    const __half2 Hh_xy = __floats2half2_rn(Hh.x, Hh.y);
    const __half2 Hh_z0 = __floats2half2_rn(Hh.z, age_out);

    // 4.1 + 4.3 Current colour bilinear from ctap (kFastHdrF16 already hoisted above L_in!)
    const float o_x = round_half_away(fmaf(float(x & ~15) + 0.5f, a.rhox, a.jmx)) - 4.0f;
    const float o_y = round_half_away(fmaf(float(y & ~15) + 0.5f, a.rhoy, a.jmy)) - 4.0f;
    const __half Ux = __float2half_rn(ux_f - o_x);
    const __half Uy = __float2half_rn(uy_f - o_y);
    const __half h_zero = __float2half_rn(0.0f);
    const __half one_h  = __float2half_rn(1.0f);
    if constexpr (!kFastHdr) {
        if (a.h_ctap) {
            float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
            cb_yc = __floats2half2_rn(cb.x, cb.y);
            cb_ga = __floats2half2_rn(cb.z, cb.w);
        } else {
            __half flx = hfloor(Ux), fly = hfloor(Uy);
            __half fx = __hmin(__hmax(__hsub(Ux, flx), h_zero), one_h);
            __half fy = __hmin(__hmax(__hsub(Uy, fly), h_zero), one_h);
            __half omfx = __hsub(one_h, fx), omfy = __hsub(one_h, fy);
            __half cw0 = __hmul(omfx, omfy), cw1 = __hmul(fx, omfy);
            __half cw2 = __hmul(omfx, fy),   cw3 = __hmul(fx, fy);

            int bx0 = int(o_x + __half2float(flx)), by0 = int(o_y + __half2float(fly));
            const uint2* ctap = reinterpret_cast<const uint2*>(a.d_ctap);
            uint2 tap0, tap1, tap2, tap3;
            if ((unsigned)bx0 < (unsigned)(a.rw - 1) && (unsigned)by0 < (unsigned)(a.rh - 1)) {
                const uint2* r0 = ctap + size_t(by0) * a.rw + bx0;
                tap0 = __ldg(r0);        tap1 = __ldg(r0 + 1);
                tap2 = __ldg(r0 + a.rw); tap3 = __ldg(r0 + a.rw + 1);
            } else {
                int xa = k_clampi(bx0, a.rw), xb = k_clampi(bx0 + 1, a.rw);
                int ya = k_clampi(by0, a.rh), yb = k_clampi(by0 + 1, a.rh);
                tap0 = __ldg(&ctap[size_t(ya) * a.rw + xa]); tap1 = __ldg(&ctap[size_t(ya) * a.rw + xb]);
                tap2 = __ldg(&ctap[size_t(yb) * a.rw + xa]); tap3 = __ldg(&ctap[size_t(yb) * a.rw + xb]);
            }
            cb_yc = __hfma2(*reinterpret_cast<__half2*>(&tap3.x), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.x), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.x), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.x), __half2half2(cw0)))));
            cb_ga = __hfma2(*reinterpret_cast<__half2*>(&tap3.y), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.y), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.y), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.y), __half2half2(cw0)))));
        }
    }

    // Zero-SMEM, zero-barrier F2 across aligned 2x2 pixel group
    uint32_t f2_b = __hgt(__low2half(cb_yc), __float2half_rn(0.8f)) ? 1u : 0u;
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 1);
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 16);
    const bool F2 = (f2_b != 0u);

    // 5.1 Filter-shape table lookup (pack tK/tk6 into 1 u32 -> frees 3 regs across 4x3 loop -> 56 regs, 0 spills!)
    bool F0 = (0.01998901367f > m0);
    bool F1 = (m0 < 0.25f && alpha < 0.25f);
    int tix = q01 + 256 * (int(F0) + 2 * int(F1) + 4 * int(F2));
    const uint4 ent_u = __ldg(&reinterpret_cast<const uint4*>(a.d_table)[tix]);
    const __half tA = __ushort_as_half(uint16_t(ent_u.x & 0xFFFFu));
    const __half tC = __ushort_as_half(uint16_t(ent_u.x >> 16));
    const __half tB = __ushort_as_half(uint16_t(ent_u.y & 0xFFFFu));
    const __half tS = __ushort_as_half(uint16_t(ent_u.y >> 16));
    const bool O = ((ent_u.z & 0xFFFFu) != 0u);
    const uint32_t tk_pack = (ent_u.z >> 16) | (ent_u.w << 16);

    // 5.2 - 5.6 Single-Pass Shaped Filter reading dense ctapT (ZERO T[12]/lines/cols arrays!)
    __half xs0 = __float2half_rn(fmaf(float(2 * x + 0) + 0.5f, a.rho2x, a.jmx) - o_x);
    __half xs1 = __float2half_rn(fmaf(float(2 * x + 1) + 0.5f, a.rho2x, a.jmx) - o_x);
    __half ys0 = __float2half_rn(fmaf(float(2 * y + 0) + 0.5f, a.rho2y, a.jmy) - o_y);
    __half ys1 = __float2half_rn(fmaf(float(2 * y + 1) + 0.5f, a.rho2y, a.jmy) - o_y);
    __half uP = O ? Uy : Ux, vP = O ? Ux : Uy;
    __half v0 = __hsub(hfloor(vP), one_h);
    __half cl0 = __hadd(uP, __hmul(__hsub(v0, vP), tS));

    const __half2 one2 = __half2half2(one_h);
    const __half2 tA2 = __half2half2(tA), tB2 = __half2half2(tB), tC2 = __half2half2(tC);
    const __half2 h0 = __float2half2_rn(0.0f);
    const __half2 us0 = O ? __half2half2(ys0) : __halves2half2(xs0, xs1);
    const __half2 us1 = O ? __half2half2(ys1) : __halves2half2(xs0, xs1);

    const __half* ctapT = reinterpret_cast<const __half*>(a.d_ctapT);
    const float o_ln = O ? o_x : o_y, o_cl = O ? o_y : o_x;
#if BPK_FAST_OUT_2X2
    const __half v_start = hfloor(vP);
    __half cl = __hadd(cl0, tS);
    constexpr int kNumLines = 2;
    __half2 sgT0 = h0, sg0 = h0, sgT1 = h0, sg1 = h0;
    const int al0 = int(o_ln + __half2float(v_start));
    const int st_t = O ? a.rw : 1;
    const int st_l = O ? 1 : a.rw;
    __half2 dv0 = __hsub2(__half2half2(v_start), O ? __halves2half2(xs0, xs1) : __half2half2(ys0));
    __half2 dv1 = __hsub2(__half2half2(v_start), O ? __halves2half2(xs0, xs1) : __half2half2(ys1));
    #pragma unroll
    for (int l = 0; l < kNumLines; ++l) {
        if (l > 0) {
            cl = __hadd(cl, tS);
            dv0 = __hadd2(dv0, one2);
            dv1 = __hadd2(dv1, one2);
        }
        __half ln_h = __hadd(v_start, __float2half_rn(float(l)));
        __half col_h = hfloor(cl);
        const int n_ln = O ? a.rw : a.rh, n_cl = O ? a.rh : a.rw;
        int al = k_clampi(int(o_ln + __half2float(ln_h)), n_ln);
        int c0 = int(o_cl + __half2float(col_h));
        __half2 T0, T1;
        if ((unsigned)c0 <= (unsigned)(n_cl - 2)) {
            const __half* base_t = ctapT + size_t(al) * st_l + size_t(c0) * st_t;
            T0 = __half2half2(__ldg(base_t));
            T1 = __half2half2(__ldg(base_t + st_t));
        } else {
            int ac0 = k_clampi(c0, n_cl), ac1 = k_clampi(c0 + 1, n_cl);
            T0 = __half2half2(__ldg(&ctapT[size_t(al) * st_l + size_t(ac0) * st_t]));
            T1 = __half2half2(__ldg(&ctapT[size_t(al) * st_l + size_t(ac1) * st_t]));
        }
        {
            __half2 t2v = __hmul2(__hmul2(dv0, dv0), tA2);
            __half2 t3v = __hmul2(dv0, tB2);
            __half2 du = __hsub2(__half2half2(col_h), us0);
            __half2 mm = __hfma2(du, t3v, t2v);
            __half2 g0 = ex2_approx_f16x2(__hfma2(__hmul2(du, du), tC2, mm));
            du = __hadd2(du, one2); mm = __hadd2(mm, t3v);
            __half2 g1 = ex2_approx_f16x2(__hfma2(__hmul2(du, du), tC2, mm));
            if (l == 0) {
                sgT0 = __hfma2(g1, T1, __hmul2(g0, T0));
                sg0  = __hadd2(g1, g0);
            } else {
                sgT0 = __hfma2(g1, T1, __hfma2(g0, T0, sgT0));
                sg0  = __hadd2(g1, __hadd2(g0, sg0));
            }
        }
        {
            __half2 t2v = __hmul2(__hmul2(dv1, dv1), tA2);
            __half2 t3v = __hmul2(dv1, tB2);
            __half2 du = __hsub2(__half2half2(col_h), us1);
            __half2 mm = __hfma2(du, t3v, t2v);
            __half2 g0 = ex2_approx_f16x2(__hfma2(__hmul2(du, du), tC2, mm));
            du = __hadd2(du, one2); mm = __hadd2(mm, t3v);
            __half2 g1 = ex2_approx_f16x2(__hfma2(__hmul2(du, du), tC2, mm));
            if (l == 0) {
                sgT1 = __hfma2(g1, T1, __hmul2(g0, T0));
                sg1  = __hadd2(g1, g0);
            } else {
                sgT1 = __hfma2(g1, T1, __hfma2(g0, T0, sgT1));
                sg1  = __hadd2(g1, __hadd2(g0, sg1));
            }
        }
    }
    float2 num0 = __half22float2(sgT0), den0 = __half22float2(sg0);
    float2 num1 = __half22float2(sgT1), den1 = __half22float2(sg1);
    float Ff[4] = {
        num0.x * rcp_fast_f32(den0.x),
        num0.y * rcp_fast_f32(den0.y),
        num1.x * rcp_fast_f32(den1.x),
        num1.y * rcp_fast_f32(den1.y)
    };
#else
    // 100% Lossless Peak-Shifted FP16x2 4x3 Shaped Filter + 896B SMEM ctapT tile via 1x TLD4.R(h_ctap) per thread!
    const __half v_start = v0;
    constexpr int kNumLines = 4;
    const int al0 = int(o_ln + __half2float(v_start));
    const __half2 dv0_init = __hsub2(__half2half2(v_start), O ? __halves2half2(xs0, xs1) : __half2half2(ys0));
    const __half2 dv1_init = __hsub2(__half2half2(v_start), O ? __halves2half2(xs0, xs1) : __half2half2(ys1));
    const __half2 two_tC2 = __hadd2(tC2, tC2);

    // 1) Precompute 4 column origins and load 12 ctapT taps (from cooperative SMEM tile in kFastHdr!)
    __half col_h_arr[4];
    __half tap_h[4][3];
#if BPK_USE_SM_T
    if constexpr (kFastHdr) {
        __syncthreads();
        const int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - 3;
        const int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - 3;
        __half cl = cl0;
        const int al0_rel = al0 - (O ? t0x_sm : t0y_sm);
        const int c_off   = O ? t0y_sm : t0x_sm;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (l > 0) cl = __hadd(cl, tS);
            col_h_arr[l] = __hsub(hrint(cl), one_h);
            int c0_rel = int(o_cl + __half2float(col_h_arr[l])) - c_off;
            if (O) {
                int rx = min(max(al0_rel + l, 0), 27);
                tap_h[l][0] = sm_T[min(max(c0_rel + 0, 0), 15)][rx];
                tap_h[l][1] = sm_T[min(max(c0_rel + 1, 0), 15)][rx];
                tap_h[l][2] = sm_T[min(max(c0_rel + 2, 0), 15)][rx];
            } else {
                int ry = min(max(al0_rel + l, 0), 15);
                tap_h[l][0] = sm_T[ry][min(max(c0_rel + 0, 0), 27)];
                tap_h[l][1] = sm_T[ry][min(max(c0_rel + 1, 0), 27)];
                tap_h[l][2] = sm_T[ry][min(max(c0_rel + 2, 0), 27)];
            }
        }
    } else
#endif
    {
        const int st_t = O ? a.rw : 1;
        const int st_l = O ? 1 : a.rw;
        const int n_ln = O ? a.rw : a.rh, n_cl = O ? a.rh : a.rw;
        const bool lines_in_bounds = (al0 >= 0 && al0 + 3 < n_ln);
        __half cl = cl0;
        const __half* row_ptr = ctapT + size_t(al0) * st_l;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (l > 0) { cl = __hadd(cl, tS); row_ptr += st_l; }
            col_h_arr[l] = __hsub(hrint(cl), one_h);
            int c0 = int(o_cl + __half2float(col_h_arr[l]));
            if (lines_in_bounds && c0 >= 0 && c0 + 2 < n_cl) {
                const __half* base_t = row_ptr + size_t(c0) * st_t;
                tap_h[l][0] = __ldg(base_t);
                tap_h[l][1] = __ldg(base_t + st_t);
                tap_h[l][2] = __ldg(base_t + 2 * st_t);
            } else {
                int alc = k_clampi(al0 + l, n_ln);
                int ac0 = k_clampi(c0 + 0, n_cl), ac1 = k_clampi(c0 + 1, n_cl), ac2 = k_clampi(c0 + 2, n_cl);
                tap_h[l][0] = __ldg(&ctapT[size_t(alc) * st_l + size_t(ac0) * st_t]);
                tap_h[l][1] = __ldg(&ctapT[size_t(alc) * st_l + size_t(ac1) * st_t]);
                tap_h[l][2] = __ldg(&ctapT[size_t(alc) * st_l + size_t(ac2) * st_t]);
            }
        }
    }

    auto eval_pair = [&](__half2 dv_base, __half2 us, __half2& sgT_out, __half2& sg_out) {
        __half2 E[4][3];
        __half2 Emax;
        __half2 dv = dv_base;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            if (l > 0) dv = __hadd2(dv, one2);
            __half2 t2v = __hmul2(__hmul2(dv, dv), tA2);
            __half2 t3v = __hmul2(dv, tB2);
            __half2 du  = __hsub2(__half2half2(col_h_arr[l]), us);
            __half2 e0  = __hfma2(du, __hfma2(du, tC2, t3v), t2v);
            __half2 dE  = __hfma2(du, two_tC2, __hadd2(t3v, tC2));
            __half2 e1  = __hadd2(e0, dE);
            __half2 e2  = __hadd2(e1, __hadd2(dE, two_tC2));
            E[l][0] = e0; E[l][1] = e1; E[l][2] = e2;
            __half2 lm = __hmax2(__hmax2(e0, e1), e2);
            Emax = (l == 0) ? lm : __hmax2(Emax, lm);
        }
        __half2 sT = h0, sW = h0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
#if BPK_SHAPED_EXP_MODE == 0
            __half2 g0 = fast_exp2_neg_f16x2(__hsub2(E[l][0], Emax));
            __half2 g1 = fast_exp2_neg_f16x2(__hsub2(E[l][1], Emax));
            __half2 g2 = fast_exp2_neg_f16x2(__hsub2(E[l][2], Emax));
#elif BPK_SHAPED_EXP_MODE == 1
            __half2 g0 = (l < 2) ? ex2_approx_f16x2(__hsub2(E[l][0], Emax)) : fast_exp2_neg_f16x2(__hsub2(E[l][0], Emax));
            __half2 g1 = (l < 2) ? ex2_approx_f16x2(__hsub2(E[l][1], Emax)) : fast_exp2_neg_f16x2(__hsub2(E[l][1], Emax));
            __half2 g2 = (l < 2) ? ex2_approx_f16x2(__hsub2(E[l][2], Emax)) : fast_exp2_neg_f16x2(__hsub2(E[l][2], Emax));
#else
            __half2 g0 = ex2_approx_f16x2(__hsub2(E[l][0], Emax));
            __half2 g1 = ex2_approx_f16x2(__hsub2(E[l][1], Emax));
            __half2 g2 = ex2_approx_f16x2(__hsub2(E[l][2], Emax));
#endif
            __half2 t0 = __half2half2(tap_h[l][0]);
            __half2 t1 = __half2half2(tap_h[l][1]);
            __half2 t2 = __half2half2(tap_h[l][2]);
            if (l == 0) {
                sT = __hfma2(g2, t2, __hfma2(g1, t1, __hmul2(g0, t0)));
                sW = __hadd2(__hadd2(g0, g1), g2);
            } else {
                sT = __hfma2(g2, t2, __hfma2(g1, t1, __hfma2(g0, t0, sT)));
                sW = __hadd2(sW, __hadd2(__hadd2(g0, g1), g2));
            }
        }
        sgT_out = sT; sg_out = sW;
    };

    __half2 sgT0, sg0, sgT1, sg1;
    eval_pair(dv0_init, us0, sgT0, sg0);
    eval_pair(dv1_init, us1, sgT1, sg1);
    const __half2 dv0 = __hadd2(dv0_init, __float2half2_rn(3.0f));
    const __half2 dv1 = __hadd2(dv1_init, __float2half2_rn(3.0f));

    float2 num0 = __half22float2(sgT0), den0 = __half22float2(sg0);
    float2 num1 = __half22float2(sgT1), den1 = __half22float2(sg1);
    float Ff[4] = {
        num0.x * rcp_fast_f32(den0.x),
        num0.y * rcp_fast_f32(den0.y),
        num1.x * rcp_fast_f32(den1.x),
        num1.y * rcp_fast_f32(den1.y)
    };
#endif

    // Sub-sample weights gamma (unpack tk_pack & reconstruct vs0/vs1 from dv0/dv1 AFTER 4x3 loop -> -5 regs!)
    const __half2 v_end2 = __half2half2(__hadd(v_start, __float2half_rn(float(kNumLines - 1))));
    const __half2 vs0 = __hsub2(v_end2, dv0);
    const __half2 vs1 = __hsub2(v_end2, dv1);
    const __half tK  = __ushort_as_half(uint16_t(tk_pack & 0xFFFFu));
    const __half tk6 = __ushort_as_half(uint16_t(tk_pack >> 16));
    __half kux = __ushort_as_half(uint16_t(a.kux_kvy & 0xFFFFu));
    __half kvy = __ushort_as_half(uint16_t(a.kux_kvy >> 16));
    const __half2 tS2 = __half2half2(tS), ku2 = __half2half2(O ? kvy : kux), kv2 = __half2half2(O ? kux : kvy);
    const __half2 tK2 = __half2half2(tK), tk62 = __half2half2(tk6), h4p5 = __float2half2_rn(4.5f);
    auto calc_gam = [&](__half2 us, __half2 vs) -> __half2 {
        __half2 dvf = __hsub2(h2rint(vs), vs);
        __half2 up  = __hfma2(dvf, tS2, us);
        __half2 duf = __hsub2(h2rint(up), up);
        __half2 wu  = __hmin2(__hmax2(__hfma2(__habs2(duf), ku2, h4p5), h0), one2);
        __half2 wv  = __hmin2(__hmax2(__hfma2(__habs2(dvf), kv2, h4p5), h0), one2);
        return __hmul2(__hfma2(wv, tK2, tk62), wu);
    };
    __half2 gam2_0 = calc_gam(us0, vs0);
    __half2 gam2_1 = calc_gam(us1, vs1);
    __half2 gsum = __hadd2(gam2_0, gam2_1);
    __half gbar = __hmul(__float2half_rn(0.25f), __hadd(__low2half(gsum), __high2half(gsum)));

    __half mh = __float2half_rn(m0);
    __half MU = __float2half_rn(0.03f), NU = __float2half_rn(1.0f / 0.97f);
    __half rr = __hadd(__float2half_rn(0.1f), __hmul(__float2half_rn(0.9f), mh));
    __half d0 = __hmul(__hsub(mh, MU), NU);
    __half d1 = __hmul(__hsub(rr, MU), NU);
    __half beta_c = __hmin(__hmax(__hfma(gbar, __hsub(rr, d1), d1), h_zero), one_h);

    // 6.2 Guard + unpack packed half2 history state
    float2 cb0_f = __half22float2(cb_yc), cb1_f = __half22float2(cb_ga);
    float Ybar_f = cb0_f.x, Cobar_f = cb0_f.y, Cgbar_f = cb1_f.x, Abar_f = cb1_f.y;
    float guard = (((Ybar_f * Ff[0]) * Ff[1]) * Ff[2]) * Ff[3];
    if (!isfinite(guard)) {
        Ff[0] = Ff[1] = Ff[2] = Ff[3] = 0.0f;
        Ybar_f = Cobar_f = Cgbar_f = 0.0f;
    }

    // 6.3 / 6.4 New luma + L_out (unpack Hl_01/Hl_23)
    __half2 md2 = __half2half2(__hsub(mh, d0)), d02 = __half2half2(d0);
    __half2 b2_0 = __hmin2(__hmax2(__hfma2(gam2_0, md2, d02), h0), one2);
    __half2 b2_1 = __hmin2(__hmax2(__hfma2(gam2_1, md2, d02), h0), one2);
    float2 bf0 = __half22float2(b2_0), bf1 = __half22float2(b2_1);
    float2 hl0 = __half22float2(Hl_01), hl1 = __half22float2(Hl_23);
    const float b_arr[4] = { bf0.x, bf0.y, bf1.x, bf1.y };
    const float hl_arr[4] = { hl0.x, hl0.y, hl1.x, hl1.y };
    float Nn[4];
    float lv[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        Nn[s] = fmaf(b_arr[s], Ff[s] - hl_arr[s], hl_arr[s]);
        lv[s] = fmaf(999.0f, fmaxf(Nn[s] - c99, 0.0f), Nn[s]);
    }
#if BPK_L_CATMULL8
    {
        cudaSurfaceObject_t s_L = (cudaSurfaceObject_t)a.s_L_out;
        surf2Dwrite(__half_as_ushort(__float2half_rn(lv[0])), s_L, (2 * x + 0) * 2, 2 * y + 0);
        surf2Dwrite(__half_as_ushort(__float2half_rn(lv[1])), s_L, (2 * x + 1) * 2, 2 * y + 0);
        surf2Dwrite(__half_as_ushort(__float2half_rn(lv[2])), s_L, (2 * x + 0) * 2, 2 * y + 1);
        surf2Dwrite(__half_as_ushort(__float2half_rn(lv[3])), s_L, (2 * x + 1) * 2, 2 * y + 1);
    }
#else
    {
        uint2 l_pack = make_uint2(
            pack_f32x2_to_f16x2(lv[0], lv[1]),
            pack_f32x2_to_f16x2(lv[2], lv[3]));
        if (a.s_L_out) {
            surf2Dwrite(l_pack, (cudaSurfaceObject_t)a.s_L_out, x * 8, y);
        } else {
            uint2* L_out = reinterpret_cast<uint2*>(a.d_L_out);
            L_out[size_t(y) * a.W16 + x] = l_pack;
        }
    }
#endif

    // 6.5 Colour
    float2 hh0 = __half22float2(Hh_xy), hh1 = __half22float2(Hh_z0);
    float bc = __half2float(beta_c);
    float Yc  = fmaf(hh0.x, 1.0f - bc, bc * Ybar_f);
    float Coc = fmaf(hh0.y, 1.0f - bc, bc * Cobar_f);
    float Cgc = fmaf(hh1.x, 1.0f - bc, bc * Cgbar_f);
    const float eps = bits_to_f32(0x3727C5ACu);
    float q_r = rcp_fast_f32(fmaxf(Yc, eps));
    float Yo = 0.25f * (Nn[3] + (Nn[2] + (Nn[0] + Nn[1])));
    float Coo = (Coc * q_r) * Yo, Cgo = (Cgc * q_r) * Yo;

    // 6.6 Colour history out
    float Yp = fmaxf(Yo, 0.0f);
    float s1 = (Cgo - eps < -Yp) ? (eps - Cgo) : Yp;
    float s2 = ((Coo - Cgo) - eps < -s1) ? ((Cgo - Coo) + eps) : s1;
    float s3 = ((-Coo - Cgo) - eps < -s2) ? ((Coo + Cgo) + eps) : s2;
    float kk = (s3 <= Yp) ? 1.0f : (Yp * rcp_fast_f32(s3));

    ushort4 hc_out;
    hc_out.x = __half_as_ushort(__float2half_rn(Yp));
    hc_out.y = __half_as_ushort(__float2half_rn(Coo * kk));
    hc_out.z = __half_as_ushort(__float2half_rn(Cgo * kk));
    hc_out.w = __half_as_ushort(__high2half(Hh_z0));
    surf2Dwrite(hc_out, (cudaSurfaceObject_t)a.s_Hc_out, x * 8, y);

    // 6.7 Game output UAV
    const int xo = int(xy_packed & 0xFFFFu), yo = int(xy_packed >> 16);
    #undef x_cur
    #undef y_cur
    if (xo < a.W && yo < a.H) {
        float Yg = Yo, Cog = Coo, Cgg = Cgo;
        if (hdr) {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            float d = (Yo < dec_t) ? rcp_fast_f32(1.0f - Yo) : k_decode(Yo);
            float kd = kinv * d;
            Yg = Yo * kd;
            Cog = Coo * kd;
            Cgg = Cgo * kd;
        }
        float R = (Yg + Cog) - Cgg;
        float G = Cgg + Yg;
        float B = (Yg - Cog) - Cgg;
        int gx = a.out_bx + xo, gy = a.out_by + yo;
        cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;
        if constexpr (kFastHdrMode == 1) {
            ushort4 o;
            o.x = __half_as_ushort(__float2half_rn(R));
            o.y = __half_as_ushort(__float2half_rn(G));
            o.z = __half_as_ushort(__float2half_rn(B));
            o.w = __half_as_ushort(__float2half_rn(Abar_f));
            surf2Dwrite(o, s_out, gx * 8, gy);
        } else if constexpr (kFastHdrMode == 2) {
            uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
            surf2Dwrite(v, s_out, gx * 4, gy);
        } else {
            if (a.encode_srgb) {
                R = lin_to_srgb(fminf(R, 1.0f));
                G = lin_to_srgb(fminf(G, 1.0f));
                B = lin_to_srgb(fminf(B, 1.0f));
            }
            switch (a.out_fmt_kind) {
                case 0: {
                    ushort4 o;
                    o.x = __half_as_ushort(__float2half_rn(R));
                    o.y = __half_as_ushort(__float2half_rn(G));
                    o.z = __half_as_ushort(__float2half_rn(B));
                    o.w = __half_as_ushort(__float2half_rn(Abar_f));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
                case 1: {
                    uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
                    surf2Dwrite(v, s_out, gx * 4, gy);
                    break;
                }
                case 2: {
                    uint32_t ir = uint32_t(__float2uint_rn(__saturatef(R) * 1023.0f));
                    uint32_t ig = uint32_t(__float2uint_rn(__saturatef(G) * 1023.0f));
                    uint32_t ib = uint32_t(__float2uint_rn(__saturatef(B) * 1023.0f));
                    uint32_t ia = uint32_t(__float2uint_rn(__saturatef(Abar_f) * 3.0f));
                    surf2Dwrite(ir | (ig << 10) | (ib << 20) | (ia << 30), s_out, gx * 4, gy);
                    break;
                }
                case 3: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 4: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 5: {
                    float4 o = make_float4(R, G, B, Abar_f);
                    surf2Dwrite(o, s_out, gx * 16, gy);
                    break;
                }
                case 6: {
                    ushort4 o = make_ushort4(
                        uint16_t(__float2uint_rn(__saturatef(R) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(G) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(B) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(Abar_f) * 65535.0f)));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, BPK_OUT_MIN_CTA)
void bpk_out_pixel_c_hdr_f16(const __grid_constant__ KOutStageArgs a) {
    bpk_out_pixel_impl<1>(a);
}

extern "C" __global__ __launch_bounds__(128, BPK_OUT_MIN_CTA)
void bpk_out_pixel_c_hdr_r11g11b10(const __grid_constant__ KOutStageArgs a) {
    bpk_out_pixel_impl<2>(a);
}

extern "C" __global__ __launch_bounds__(128, 8)
void bpk_out_pixel_c(const __grid_constant__ KOutStageArgs a) {
    bpk_out_pixel_impl<0>(a);
}

// =============================================================================
// 8b. Option B (Preset A) Turbo Output Reconstruction:
//     Eliminates 2x2 L_in/L_out (-133 MB/frame @ 4K!) via 1x1 history luma from h_Hc.x
//     BPK_FAST_OUT_MODE:
//       1 = 5-tap Sharpened Catmull-Rom on h_Hc.x + 1x center 4x3 anisotropic shaped filter
//       2 = 1-tap Bilinear h_Hc.x                 + 1x center 4x3 anisotropic shaped filter
//       3 = 5-tap Sharpened Catmull-Rom on h_Hc.x + 1x center 2x2 anisotropic shaped filter
//       4 = 5-tap Sharpened Catmull-Rom on h_Hc.x + Ff = Ybar_f (no shaped filter / no sm_T)
//       5 = 1-tap Bilinear h_Hc.x                 + Ff = Ybar_f (no shaped filter / no sm_T)
//       6 = EXACT 16-tap 4x4 Sharpened CR (4x TLD4.R) on h_Hc.x + EXACT 16-tap 4x4 CR (4x TLD4.R) on h_ctap.x!
//       7 = EXACT 16-tap 4x4 Sharpened CR (4x TLD4.R) on h_Hc.x + Widened 1x center 4x3 anisotropic shaped filter!
//       8 = EXACT 16-tap 4x4 Sharpened CR (4x TLD4.R) on h_Hc.x + 5-tap RCAS/CR sharpen on h_ctap.x!
//       9 = TRUE 2x2 4xUNORM8 L (4 B/px, 4x LDG.32 subpixel bilinear!) + 2x2 anisotropic shaped filter on sm_T!
//      10 = TRUE 2x2 4xUNORM8 L (4 B/px, 4x LDG.32 subpixel bilinear!) + 4x h_ctap subpixel bilinear (0 SMEM, 0 bar)!
//      11 = TRUE 2x2 4xUNORM8 L (4 B/px, 4x LDG.32 in-reg 4x4 Catmull-Rom!) + 2x2 anisotropic shaped filter (22x14 sm_T)!
//      12 = TRUE 2x2 4xUNORM8 L (4 B/px, 9x LDG.32 exact Catmull-Rom!) + 2x2 anisotropic shaped filter (22x14 sm_T)!
//      13 = TRUE 2x2 4xUNORM8 L (4 B/px, 4x LDG.32 fast in-reg 4x4 CR, lam=1.37, even-refl!) + 1x TLD4.R 2x2 Shaped (0 SMEM, 0 bar)!
//      14 = TRUE 2x2 4xUNORM8 L (4 B/px, 4x LDG.32 fast bilinear!)                           + 1x TLD4.R 2x2 Shaped (0 SMEM, 0 bar)!
//      15 = TRUE 2x2 4xFP16   L (EXACT FP16, 4x LDG.64 in-reg 4x4 CR, lam=1.37!)             + 1x TLD4.R 2x2 Shaped (0 SMEM, 0 bar)!
//      16 = TRUE 2x2 4xUNORM8 L (4 B/px, 9x LDG.32 EXACT Preset K lam=1.37 CR, hoisted!)     + 1x TLD4.R 2x2 Shaped (0 SMEM, 0 bar)!
// =============================================================================
__device__ __forceinline__ uint32_t pack_l4_u8(float l0, float l1, float l2, float l3) {
    uint32_t b0 = uint32_t(__float2uint_rn(sqrtf(__saturatef(l0)) * 255.0f));
    uint32_t b1 = uint32_t(__float2uint_rn(sqrtf(__saturatef(l1)) * 255.0f));
    uint32_t b2 = uint32_t(__float2uint_rn(sqrtf(__saturatef(l2)) * 255.0f));
    uint32_t b3 = uint32_t(__float2uint_rn(sqrtf(__saturatef(l3)) * 255.0f));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ float unpack_l_u8(uint32_t packed, int idx) {
    float s = float((packed >> (idx * 8)) & 0xFFu) * (1.0f / 255.0f);
    return fminf(s * s, 0.9985f);
}

__device__ __forceinline__ float unpack_l_u8_rawsq(uint32_t packed, int idx) {
    float s = float((packed >> (idx * 8)) & 0xFFu);
    return s * s; // scale 1/65025 hoisted out of linear filter!
}

template <int kFastHdrMode, int kOutMode>
__device__ __forceinline__ void bpk_out_pixel_sub2x2_fast_impl(const KOutStageArgs& a) {
    constexpr bool kFastHdr = (kFastHdrMode != 0);
    constexpr bool kUseTld4Shaped = (kOutMode == 13 || kOutMode == 14 || kOutMode == 15 || kOutMode == 16);
    constexpr bool kUseFp16L = (kOutMode == 15);
    constexpr bool kUse2x2Shaped = (kOutMode == 9 || kOutMode == 11 || kOutMode == 12);
    constexpr bool kUseSmT = (kFastHdr && kUse2x2Shaped && BPK_USE_SM_T != 0);
    constexpr int  kSmW = (kOutMode >= 11) ? 22 : 28;
    constexpr int  kSmH = (kOutMode >= 11) ? 14 : 16;
    constexpr int  kSmHalo = (kOutMode >= 11) ? 2 : 3;
    constexpr int  kSmQuads = (kSmW / 2) * (kSmH / 2);

    const float* xs = reinterpret_cast<const float*>(a.d_xs);
    const float rho = xs[1], kinv = xs[3];
    const bool hdr = kFastHdr ? true : (a.is_hdr != 0);
    const bool mvlo = kFastHdr ? true : (a.mv_lowres != 0);
    const bool inv_d = (a.depth_inverted != 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lx = lane & 15;
    const int ly = (warp << 1) | (lane >> 4);
    const int tiles_x = a.W16 >> 4;
    const int tiles_y = a.H16 >> 3;
    const int tile = blockIdx.x;
    const int sg_h = 8;
    const int n_full_rows = tiles_y / sg_h;
    const int full_tiles = n_full_rows * sg_h * tiles_x;
    int tx, ty;
    if (tile < full_tiles) {
        int band = tile / (sg_h * tiles_x);
        int rem  = tile - band * (sg_h * tiles_x);
        tx = rem / sg_h;
        ty = band * sg_h + (rem - tx * sg_h);
    } else {
        int rem = tile - full_tiles;
        int rem_h = tiles_y - n_full_rows * sg_h;
        tx = rem / rem_h;
        ty = n_full_rows * sg_h + (rem - tx * rem_h);
    }
    const int bx0_out = tx * 16;
    const int by0_out = ty * 8;
    const int x = bx0_out + lx;
    const int y = by0_out + ly;
    const float px = float(x) + 0.5f, py = float(y) + 0.5f;

    // 1. Compact pixel head (alpha + q01)
    int hu, hv;
    if constexpr (kFastHdr) {
        int u = x >> 1, v = y >> 1;
        hu = (x < 4 * a.Bw) ? u : (2 * a.Bw - 2 + (u & 1));
        hv = (y < 4 * a.Bh) ? v : (2 * a.Bh - 2 + (v & 1));
    } else {
        int u = int(truncf(a.s_factor * float(x)));
        int v = int(truncf(a.s_factor * float(y)));
        hu = 2 * min(u >> 1, a.Bw - 1) + (u & 1);
        hv = 2 * min(v >> 1, a.Bh - 1) + (v & 1);
    }
    uint32_t hp_raw = __ldg(&reinterpret_cast<const uint32_t*>(a.d_head_pix)[size_t(hv) * (2 * a.Bw) + hu]);
    const float alpha = __half2float(__ushort_as_half(uint16_t(hp_raw & 0xFFFFu)));
    const int q01 = int(hp_raw >> 16);

    // 2. Dilated Motion Vector
    float mvx, mvy;
    if (mvlo) {
        int ix = k_clampi(int(round_half_away(fmaf(px, a.rhox, a.jmx))), a.rw);
        int iy = k_clampi(int(round_half_away(fmaf(py, a.rhoy, a.jmy))), a.rh);
        if (kFastHdr || a.d_mv_dil) {
            uint32_t mvu = __ldg(&reinterpret_cast<const uint32_t*>(a.d_mv_dil)[size_t(iy) * a.rw + ix]);
            float2 mv = __half22float2(*reinterpret_cast<const __half2*>(&mvu));
            mvx = mv.x; mvy = mv.y;
        } else {
            int dx, dy;
            k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, ix, iy, dx, dy);
            float4 mv = read_tex_pt(a.h_mv, k_mtap(ix, dx, a.mv_bx, a.rw), k_mtap(iy, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
            mvx = mv.x; mvy = mv.y;
        }
    } else {
        int mx_i = int(round_half_away(px - 0.5f)), my_i = int(round_half_away(py - 0.5f));
        float4 mv = read_tex_pt(a.h_mv, a.mv_bx + k_clampi(mx_i, a.W), a.mv_by + k_clampi(my_i, a.H), a.inv_mv_w, a.inv_mv_h);
        mvx = mv.x; mvy = mv.y;
    }
    const float wx = fmaf(a.spx, mvx + a.mox, px);
    const float wy = fmaf(a.spy, mvy + a.moy, py);
    bool valid = (!a.reset) && (wx * a.invW >= 0.0f) && (wx * a.invW <= 1.0f) &&
                 (wy * a.invH >= 0.0f) && (wy * a.invH <= 1.0f);

    float4 Hh = d3d_tex2d(a.h_Hc, wx * a.invW16, wy * a.invH16);
    const float ux_f = fmaf(px, a.rhox, a.jmx);
    const float uy_f = fmaf(py, a.rhoy, a.jmy);
    __half2 cb_yc, cb_ga;
    __shared__ __half sm_T[kUseSmT ? kSmH : 1][kUseSmT ? kSmW : 1];

    if constexpr (kFastHdr) {
        float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
        cb_yc = __floats2half2_rn(cb.x, cb.y);
        cb_ga = __floats2half2_rn(cb.z, cb.w);
        if constexpr (kUseSmT) {
            if (tid < kSmQuads) {
                int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - kSmHalo;
                int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - kSmHalo;
                constexpr int kSmQX = kSmW / 2;
                int qy = tid / kSmQX;
                int qx = tid - qy * kSmQX;
                float uq = (float(t0x_sm + 2 * qx) + 1.0f) * a.inv_rw;
                float vq = (float(t0y_sm + 2 * qy) + 1.0f) * a.inv_rh;
                float4 g4 = d3d_tld4_r(a.h_ctap, uq, vq);
                *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 0][2 * qx]) = pack_f32x2_to_f16x2(g4.w, g4.z);
                *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 1][2 * qx]) = pack_f32x2_to_f16x2(g4.x, g4.y);
            }
        }
    }

    // 3. TRUE 2x2 Subpixel History Luma from 4xUNORM8 L_in (HALF the DRAM bandwidth of Preset O!)
    float ellv[4];
    {
        const float qx0 = fmaf(wx - 0.5f, 2.0f, 0.0f); // continuous index where integer = subpixel center
        const float qy0 = fmaf(wy - 0.5f, 2.0f, 0.0f);
        const float flx = floorf(qx0), fly = floorf(qy0);
        const float fx  = __saturatef(qx0 - flx), fy = __saturatef(qy0 - fly);
        const int LW = 2 * a.W16, LH = 2 * a.H16;
        const int nx = int(fmaxf(fminf(flx, float(LW - 1)), 0.0f));
        const int ny = int(fmaxf(fminf(fly, float(LH - 1)), 0.0f));
        const uint32_t* L_u32 = reinterpret_cast<const uint32_t*>(a.d_L_in);

        if constexpr (kUseFp16L) {
            // EXACT 4xFP16 2x2 L via ONLY 4x LDG.64 (32 B vs 72 B in Preset O!) + In-Reg 4x4 Linear-Extrapolated CR!
            // ZERO quantization dead-zone in dark textures (10-bit mantissa down to 1e-4!), ZERO sqrtf, ZERO I2F!
            const int qx_a = nx >> 1, qx_b = min(qx_a + 1, a.W16 - 1);
            const int qy_a = ny >> 1, qy_b = min(qy_a + 1, a.H16 - 1);
            const uint2* L_u64 = reinterpret_cast<const uint2*>(a.d_L_in);
            const uint2 p00 = __ldg(&L_u64[size_t(qy_a) * a.W16 + qx_a]);
            const uint2 p10 = __ldg(&L_u64[size_t(qy_a) * a.W16 + qx_b]);
            const uint2 p01 = __ldg(&L_u64[size_t(qy_b) * a.W16 + qx_a]);
            const uint2 p11 = __ldg(&L_u64[size_t(qy_b) * a.W16 + qx_b]);
            const int ox = nx & 1, oy = ny & 1;

            // Exact Preset K lam=1.37f sharpened Catmull-Rom weights on 2x2 subpixel L!
            constexpr float lam = 1.37f;
            const float fx2 = fx * fx, fx3 = fx2 * fx;
            const float fy2 = fy * fy, fy3 = fy2 * fy;
            const float c0x = fmaf(fx, -0.5f, fmaf(fx2, 1.0f, -0.5f * fx3));
            const float c1x = fmaf(fx2, -2.5f, fmaf(fx3, 1.5f, 1.0f));
            const float c3x = fmaf(fx2, -0.5f, 0.5f * fx3);
            const float c2x = ((1.0f - c0x) - c1x) - c3x;
            const float wx0 = lam * c0x;
            const float wx1 = fmaf(lam, c1x - (1.0f - fx), 1.0f - fx);
            const float wx2 = fmaf(lam, c2x - fx, fx);
            const float wx3 = lam * c3x;

            const float c0y = fmaf(fy, -0.5f, fmaf(fy2, 1.0f, -0.5f * fy3));
            const float c1y = fmaf(fy2, -2.5f, fmaf(fy3, 1.5f, 1.0f));
            const float c3y = fmaf(fy2, -0.5f, 0.5f * fy3);
            const float c2y = ((1.0f - c0y) - c1y) - c3y;
            const float wy0 = lam * c0y;
            const float wy1 = fmaf(lam, c1y - (1.0f - fy), 1.0f - fy);
            const float wy2 = fmaf(lam, c2y - fy, fy);
            const float wy3 = lam * c3y;

            float r0[4], r1[4];
            float lo0 = 1e9f, hi0 = -1e9f, lo1 = 1e9f, hi1 = -1e9f;
            float lo2 = 1e9f, hi2 = -1e9f, lo3 = 1e9f, hi3 = -1e9f;
            auto eval_row_f16 = [&](uint32_t wL, uint32_t wR, int r) {
                float2 fL = __half22float2(*reinterpret_cast<const __half2*>(&wL));
                float2 fR = __half22float2(*reinterpret_cast<const __half2*>(&wR));
                float s0 = fL.x, s1 = fL.y, s2 = fR.x, s3 = fR.y;
                float c0, c1, c2;
                if (ox == 0) {
                    r0[r] = fmaf(wx3, s2, fmaf(wx2 - wx0, s1, fmaf(2.0f, wx0, wx1) * s0));
                    r1[r] = fmaf(wx3, s3, fmaf(wx2, s2, fmaf(wx1, s1, wx0 * s0)));
                    c0 = s0; c1 = s1; c2 = s2;
                } else {
                    r0[r] = fmaf(wx3, s3, fmaf(wx2, s2, fmaf(wx1, s1, wx0 * s0)));
                    r1[r] = fmaf(fmaf(2.0f, wx3, wx2), s3, fmaf(wx1 - wx3, s2, wx0 * s1));
                    c0 = s1; c1 = s2; c2 = s3;
                }
                float mnL = fminf(c0, c1), mxL = fmaxf(c0, c1);
                float mnR = fminf(c1, c2), mxR = fmaxf(c1, c2);
                if (r == oy || r == oy + 1) {
                    lo0 = fminf(lo0, mnL); hi0 = fmaxf(hi0, mxL);
                    lo1 = fminf(lo1, mnR); hi1 = fmaxf(hi1, mxR);
                }
                if (r == oy + 1 || r == oy + 2) {
                    lo2 = fminf(lo2, mnL); hi2 = fmaxf(hi2, mxL);
                    lo3 = fminf(lo3, mnR); hi3 = fmaxf(hi3, mxR);
                }
            };
            eval_row_f16(p00.x, p10.x, 0);
            eval_row_f16(p00.y, p10.y, 1);
            eval_row_f16(p01.x, p11.x, 2);
            eval_row_f16(p01.y, p11.y, 3);

            float v0, v1, v2, v3;
            if (oy == 0) {
                const float wy01 = fmaf(2.0f, wy0, wy1), wy2m = wy2 - wy0;
                v0 = fmaf(wy3, r0[2], fmaf(wy2m, r0[1], wy01 * r0[0]));
                v1 = fmaf(wy3, r1[2], fmaf(wy2m, r1[1], wy01 * r1[0]));
                v2 = fmaf(wy3, r0[3], fmaf(wy2, r0[2], fmaf(wy1, r0[1], wy0 * r0[0])));
                v3 = fmaf(wy3, r1[3], fmaf(wy2, r1[2], fmaf(wy1, r1[1], wy0 * r1[0])));
            } else {
                const float wy23 = fmaf(2.0f, wy3, wy2), wy1m = wy1 - wy3;
                v0 = fmaf(wy3, r0[3], fmaf(wy2, r0[2], fmaf(wy1, r0[1], wy0 * r0[0])));
                v1 = fmaf(wy3, r1[3], fmaf(wy2, r1[2], fmaf(wy1, r1[1], wy0 * r1[0])));
                v2 = fmaf(wy23, r0[3], fmaf(wy1m, r0[2], wy0 * r0[1]));
                v3 = fmaf(wy23, r1[3], fmaf(wy1m, r1[2], wy0 * r1[1]));
            }
            const float c99 = bits_to_f32(0x3F7D70A4u);
            auto dec_l = [&](float v, float lo, float hi) -> float {
                float e = fminf(fmaxf(v, lo), hi);
                return (e > c99) ? fmaf(e - c99, 0.001f, c99) : e;
            };
            ellv[0] = dec_l(v0, lo0, hi0);
            ellv[1] = dec_l(v1, lo1, hi1);
            ellv[2] = dec_l(v2, lo2, hi2);
            ellv[3] = dec_l(v3, lo3, hi3);
        } else if constexpr (kOutMode == 12 || kOutMode == 16) {
            // Exact 9x LDG.32 (36 B vs Preset O's 72 B!) Preset K lam=1.37f Catmull-Rom on 4xUNORM8 2x2 L with hoisted 1/65025!
            constexpr float lam = 1.37f;
            const float fx2 = fx * fx, fx3 = fx2 * fx;
            const float fy2 = fy * fy, fy3 = fy2 * fy;
            const float c0x = fmaf(fx, -0.5f, fmaf(fx2, 1.0f, -0.5f * fx3));
            const float c1x = fmaf(fx2, -2.5f, fmaf(fx3, 1.5f, 1.0f));
            const float c3x = fmaf(fx2, -0.5f, 0.5f * fx3);
            const float c2x = ((1.0f - c0x) - c1x) - c3x;
            const float wx0 = lam * c0x;
            const float wx1 = fmaf(lam, c1x - (1.0f - fx), 1.0f - fx);
            const float wx2 = fmaf(lam, c2x - fx, fx);
            const float wx3 = lam * c3x;

            const float c0y = fmaf(fy, -0.5f, fmaf(fy2, 1.0f, -0.5f * fy3));
            const float c1y = fmaf(fy2, -2.5f, fmaf(fy3, 1.5f, 1.0f));
            const float c3y = fmaf(fy2, -0.5f, 0.5f * fy3);
            const float c2y = ((1.0f - c0y) - c1y) - c3y;
            const float wy0 = lam * c0y;
            const float wy1 = fmaf(lam, c1y - (1.0f - fy), 1.0f - fy);
            const float wy2 = fmaf(lam, c2y - fy, fy);
            const float wy3 = lam * c3y;

            const int qx_c = nx >> 1, qy_c = ny >> 1;
            const int ox = nx & 1, oy = ny & 1;
            const int qx_m = max(qx_c - 1, 0), qx_p = min(qx_c + 1, a.W16 - 1);
            const int qy_m = max(qy_c - 1, 0), qy_p = min(qy_c + 1, a.H16 - 1);
            const int qx_0 = ox ? qx_c : qx_m;
            const int qx_1 = ox ? qx_p : qx_c;
            const int qx_2 = ox ? min(qx_c + 2, a.W16 - 1) : qx_p;
            const int qy_0 = oy ? qy_c : qy_m;
            const int qy_1 = oy ? qy_p : qy_c;
            const int qy_2 = oy ? min(qy_c + 2, a.H16 - 1) : qy_p;

            // Stream 3 quad-rows (ONLY 9x LDG.32 = 36 B!) directly into accumulators -> 0 spills at 40 regs / 12 CTAs/SM!
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float lo0 = 1e9f, hi0 = -1e9f, lo1 = 1e9f, hi1 = -1e9f;
            float lo2 = 1e9f, hi2 = -1e9f, lo3 = 1e9f, hi3 = -1e9f;
            auto acc_row_5 = [&](uint32_t q0, uint32_t q1, uint32_t q2, int sub_y, int r) {
                int sb0 = sub_y << 1, sb1 = sb0 | 1;
                float s0, s1, s2, s3, s4;
                if (ox == 0) {
                    s0 = unpack_l_u8_rawsq(q0, sb1);
                    s1 = unpack_l_u8_rawsq(q1, sb0);
                    s2 = unpack_l_u8_rawsq(q1, sb1);
                    s3 = unpack_l_u8_rawsq(q2, sb0);
                    s4 = unpack_l_u8_rawsq(q2, sb1);
                } else {
                    s0 = unpack_l_u8_rawsq(q0, sb0);
                    s1 = unpack_l_u8_rawsq(q0, sb1);
                    s2 = unpack_l_u8_rawsq(q1, sb0);
                    s3 = unpack_l_u8_rawsq(q1, sb1);
                    s4 = unpack_l_u8_rawsq(q2, sb0);
                }
                float o0 = fmaf(wx3, s3, fmaf(wx2, s2, fmaf(wx1, s1, wx0 * s0)));
                float o1 = fmaf(wx3, s4, fmaf(wx2, s3, fmaf(wx1, s2, wx0 * s1)));
                if (r == 0) {
                    v0 = wy0 * o0; v1 = wy0 * o1;
                } else if (r == 1) {
                    v0 = fmaf(wy1, o0, v0); v1 = fmaf(wy1, o1, v1);
                    v2 = wy0 * o0;          v3 = wy0 * o1;
                    lo0 = fminf(s1, s2); hi0 = fmaxf(s1, s2);
                    lo1 = fminf(s2, s3); hi1 = fmaxf(s2, s3);
                } else if (r == 2) {
                    v0 = fmaf(wy2, o0, v0); v1 = fmaf(wy2, o1, v1);
                    v2 = fmaf(wy1, o0, v2); v3 = fmaf(wy1, o1, v3);
                    float mnL = fminf(s1, s2), mxL = fmaxf(s1, s2);
                    float mnR = fminf(s2, s3), mxR = fmaxf(s2, s3);
                    lo0 = fminf(lo0, mnL); hi0 = fmaxf(hi0, mxL);
                    lo1 = fminf(lo1, mnR); hi1 = fmaxf(hi1, mxR);
                    lo2 = mnL; hi2 = mxL;
                    lo3 = mnR; hi3 = mxR;
                } else if (r == 3) {
                    v0 = fmaf(wy3, o0, v0); v1 = fmaf(wy3, o1, v1);
                    v2 = fmaf(wy2, o0, v2); v3 = fmaf(wy2, o1, v3);
                    lo2 = fminf(lo2, fminf(s1, s2)); hi2 = fmaxf(hi2, fmaxf(s1, s2));
                    lo3 = fminf(lo3, fminf(s2, s3)); hi3 = fmaxf(hi3, fmaxf(s2, s3));
                } else {
                    v2 = fmaf(wy3, o0, v2); v3 = fmaf(wy3, o1, v3);
                }
            };

            const uint32_t* row0 = L_u32 + size_t(qy_0) * a.W16;
            const uint32_t* row1 = L_u32 + size_t(qy_1) * a.W16;
            const uint32_t* row2 = L_u32 + size_t(qy_2) * a.W16;
            uint32_t q0 = __ldg(&row0[qx_0]), q1 = __ldg(&row0[qx_1]), q2 = __ldg(&row0[qx_2]);
            if (oy == 0) {
                acc_row_5(q0, q1, q2, 1, 0);
                q0 = __ldg(&row1[qx_0]); q1 = __ldg(&row1[qx_1]); q2 = __ldg(&row1[qx_2]);
                acc_row_5(q0, q1, q2, 0, 1);
                acc_row_5(q0, q1, q2, 1, 2);
                q0 = __ldg(&row2[qx_0]); q1 = __ldg(&row2[qx_1]); q2 = __ldg(&row2[qx_2]);
                acc_row_5(q0, q1, q2, 0, 3);
                acc_row_5(q0, q1, q2, 1, 4);
            } else {
                acc_row_5(q0, q1, q2, 0, 0);
                acc_row_5(q0, q1, q2, 1, 1);
                q0 = __ldg(&row1[qx_0]); q1 = __ldg(&row1[qx_1]); q2 = __ldg(&row1[qx_2]);
                acc_row_5(q0, q1, q2, 0, 2);
                acc_row_5(q0, q1, q2, 1, 3);
                q0 = __ldg(&row2[qx_0]); q1 = __ldg(&row2[qx_1]); q2 = __ldg(&row2[qx_2]);
                acc_row_5(q0, q1, q2, 0, 4);
            }
            constexpr float kInvSq = 1.0f / 65025.0f;
            ellv[0] = fminf(fminf(fmaxf(v0, lo0), hi0) * kInvSq, 0.9985f);
            ellv[1] = fminf(fminf(fmaxf(v1, lo1), hi1) * kInvSq, 0.9985f);
            ellv[2] = fminf(fminf(fmaxf(v2, lo2), hi2) * kInvSq, 0.9985f);
            ellv[3] = fminf(fminf(fmaxf(v3, lo3), hi3) * kInvSq, 0.9985f);
        } else {
            // ONLY 4x LDG.32 (16 bytes vs 72 bytes in Preset O!) -> full 4x4 subpixel patch S[0..3][0..3]!
            const int qx_a = nx >> 1, qx_b = min(qx_a + 1, a.W16 - 1);
            const int qy_a = ny >> 1, qy_b = min(qy_a + 1, a.H16 - 1);
            const uint32_t p00 = __ldg(&L_u32[size_t(qy_a) * a.W16 + qx_a]);
            const uint32_t p10 = __ldg(&L_u32[size_t(qy_a) * a.W16 + qx_b]);
            const uint32_t p01 = __ldg(&L_u32[size_t(qy_b) * a.W16 + qx_a]);
            const uint32_t p11 = __ldg(&L_u32[size_t(qy_b) * a.W16 + qx_b]);
            const int ox = nx & 1, oy = ny & 1;

            if constexpr (kOutMode == 11 || kOutMode == 13) {
                // ZERO-extra-LDG In-Register 4x4 Linear-Extrapolated Sharpened (lam=1.37f) Catmull-Rom on S[0..3][0..3]
                constexpr float lam = 1.37f;
                const float fx2 = fx * fx, fx3 = fx2 * fx;
                const float fy2 = fy * fy, fy3 = fy2 * fy;
                const float c0x = fmaf(fx, -0.5f, fmaf(fx2, 1.0f, -0.5f * fx3));
                const float c1x = fmaf(fx2, -2.5f, fmaf(fx3, 1.5f, 1.0f));
                const float c3x = fmaf(fx2, -0.5f, 0.5f * fx3);
                const float c2x = ((1.0f - c0x) - c1x) - c3x;
                const float wx0 = lam * c0x;
                const float wx1 = fmaf(lam, c1x - (1.0f - fx), 1.0f - fx);
                const float wx2 = fmaf(lam, c2x - fx, fx);
                const float wx3 = lam * c3x;

                const float c0y = fmaf(fy, -0.5f, fmaf(fy2, 1.0f, -0.5f * fy3));
                const float c1y = fmaf(fy2, -2.5f, fmaf(fy3, 1.5f, 1.0f));
                const float c3y = fmaf(fy2, -0.5f, 0.5f * fy3);
                const float c2y = ((1.0f - c0y) - c1y) - c3y;
                const float wy0 = lam * c0y;
                const float wy1 = fmaf(lam, c1y - (1.0f - fy), 1.0f - fy);
                const float wy2 = fmaf(lam, c2y - fy, fy);
                const float wy3 = lam * c3y;

                float r0[4], r1[4];
                float lo0 = 1e9f, hi0 = -1e9f, lo1 = 1e9f, hi1 = -1e9f;
                float lo2 = 1e9f, hi2 = -1e9f, lo3 = 1e9f, hi3 = -1e9f;
                auto eval_row_4 = [&](uint32_t qL, uint32_t qR, int sub_y, int r) {
                    int sb0 = sub_y << 1, sb1 = sb0 | 1;
                    float s0 = unpack_l_u8_rawsq(qL, sb0), s1 = unpack_l_u8_rawsq(qL, sb1);
                    float s2 = unpack_l_u8_rawsq(qR, sb0), s3 = unpack_l_u8_rawsq(qR, sb1);
                    float c0, c1, c2;
                    if (ox == 0) {
                        r0[r] = fmaf(wx3, s2, fmaf(wx2 + wx0, s1, wx1 * s0));
                        r1[r] = fmaf(wx3, s3, fmaf(wx2, s2, fmaf(wx1, s1, wx0 * s0)));
                        c0 = s0; c1 = s1; c2 = s2;
                    } else {
                        r0[r] = fmaf(wx3, s3, fmaf(wx2, s2, fmaf(wx1, s1, wx0 * s0)));
                        r1[r] = fmaf(wx2, s3, fmaf(wx1 + wx3, s2, wx0 * s1));
                        c0 = s1; c1 = s2; c2 = s3;
                    }
                    float mnL = fminf(c0, c1), mxL = fmaxf(c0, c1);
                    float mnR = fminf(c1, c2), mxR = fmaxf(c1, c2);
                    if (r == oy || r == oy + 1) {
                        lo0 = fminf(lo0, mnL); hi0 = fmaxf(hi0, mxL);
                        lo1 = fminf(lo1, mnR); hi1 = fmaxf(hi1, mxR);
                    }
                    if (r == oy + 1 || r == oy + 2) {
                        lo2 = fminf(lo2, mnL); hi2 = fmaxf(hi2, mxL);
                        lo3 = fminf(lo3, mnR); hi3 = fmaxf(hi3, mxR);
                    }
                };
                eval_row_4(p00, p10, 0, 0);
                eval_row_4(p00, p10, 1, 1);
                eval_row_4(p01, p11, 0, 2);
                eval_row_4(p01, p11, 1, 3);

                float v0, v1, v2, v3;
                if (oy == 0) {
                    const float wy2p = wy2 + wy0;
                    v0 = fmaf(wy3, r0[2], fmaf(wy2p, r0[1], wy1 * r0[0]));
                    v1 = fmaf(wy3, r1[2], fmaf(wy2p, r1[1], wy1 * r1[0]));
                    v2 = fmaf(wy3, r0[3], fmaf(wy2, r0[2], fmaf(wy1, r0[1], wy0 * r0[0])));
                    v3 = fmaf(wy3, r1[3], fmaf(wy2, r1[2], fmaf(wy1, r1[1], wy0 * r1[0])));
                } else {
                    const float wy1p = wy1 + wy3;
                    v0 = fmaf(wy3, r0[3], fmaf(wy2, r0[2], fmaf(wy1, r0[1], wy0 * r0[0])));
                    v1 = fmaf(wy3, r1[3], fmaf(wy2, r1[2], fmaf(wy1, r1[1], wy0 * r1[0])));
                    v2 = fmaf(wy2, r0[3], fmaf(wy1p, r0[2], wy0 * r0[1]));
                    v3 = fmaf(wy2, r1[3], fmaf(wy1p, r1[2], wy0 * r1[1]));
                }
                constexpr float kInvSq = 1.0f / 65025.0f;
                ellv[0] = fminf(fminf(fmaxf(v0, lo0), hi0) * kInvSq, 0.9985f);
                ellv[1] = fminf(fminf(fmaxf(v1, lo1), hi1) * kInvSq, 0.9985f);
                ellv[2] = fminf(fminf(fmaxf(v2, lo2), hi2) * kInvSq, 0.9985f);
                ellv[3] = fminf(fminf(fmaxf(v3, lo3), hi3) * kInvSq, 0.9985f);
            } else {
                auto rd3 = [&](int dx, int dy) -> float {
                    int cx = ox + dx, cy = oy + dy;
                    uint32_t q = (cy < 2) ? ((cx < 2) ? p00 : p10) : ((cx < 2) ? p01 : p11);
                    return unpack_l_u8_rawsq(q, ((cy & 1) << 1) | (cx & 1));
                };
                float r00 = fmaf(fx, rd3(1, 0) - rd3(0, 0), rd3(0, 0));
                float r01 = fmaf(fx, rd3(2, 0) - rd3(1, 0), rd3(1, 0));
                float r10 = fmaf(fx, rd3(1, 1) - rd3(0, 1), rd3(0, 1));
                float r11 = fmaf(fx, rd3(2, 1) - rd3(1, 1), rd3(1, 1));
                float r20 = fmaf(fx, rd3(1, 2) - rd3(0, 2), rd3(0, 2));
                float r21 = fmaf(fx, rd3(2, 2) - rd3(1, 2), rd3(1, 2));
                constexpr float kInvSq = 1.0f / 65025.0f;
                ellv[0] = fminf(fmaf(fy, r10 - r00, r00) * kInvSq, 0.9985f);
                ellv[1] = fminf(fmaf(fy, r11 - r01, r01) * kInvSq, 0.9985f);
                ellv[2] = fminf(fmaf(fy, r20 - r10, r10) * kInvSq, 0.9985f);
                ellv[3] = fminf(fmaf(fy, r21 - r11, r11) * kInvSq, 0.9985f);
            }
        }
    }

    // 4. Re-expose history luma + temporal confidence
    float Hl[4];
    if (hdr) {
        if (rho == 1.0f) {
            Hl[0] = ellv[0]; Hl[1] = ellv[1]; Hl[2] = ellv[2]; Hl[3] = ellv[3];
        } else {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            const float rm1 = rho - 1.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float ev = ellv[s];
                float re = rho * ev;
                if (ev >= 0.0f && ev < dec_t && re < 1000.0f * (1.0f - ev)) {
                    Hl[s] = re * rcp_fast_f32(fmaf(rm1, ev, 1.0f));
                } else {
                    Hl[s] = k_reexpose_slow(ev, rho);
                }
            }
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) Hl[s] = rho * ellv[s];
    }

    float chk = fmaf(alpha, Hh.z, fmaf(Hh.x, Hh.y, fmaf(Hl[0], Hl[1], Hl[2] * Hl[3])));
    valid = valid && isfinite(chk);
    float alphap = valid ? alpha : 1.0f;
    float bp = valid ? Hh.w : 1.0f;
    if (!valid) {
        Hl[0] = Hl[1] = Hl[2] = Hl[3] = 0.0f;
        Hh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = fmaf(alphap, 1.0f - bp, bp);
    float m1 = fmaf(bp, 1.0f - alphap * alphap, alphap * alphap);
    const float age_out = __saturatef(fmaxf(m1 * rcp_fast_f32(m1 + 1.0f), 0.01f));
    const __half2 Hl_01 = __floats2half2_rn(Hl[0], Hl[1]);
    const __half2 Hl_23 = __floats2half2_rn(Hl[2], Hl[3]);

    // 5. Generic ctap bilinear (if !kFastHdr)
    const float o_x = round_half_away(fmaf(float(x & ~15) + 0.5f, a.rhox, a.jmx)) - 4.0f;
    const float o_y = round_half_away(fmaf(float(y & ~15) + 0.5f, a.rhoy, a.jmy)) - 4.0f;
    const __half Ux = __float2half_rn(ux_f - o_x);
    const __half Uy = __float2half_rn(uy_f - o_y);
    const __half h_zero = __float2half_rn(0.0f);
    const __half one_h  = __float2half_rn(1.0f);
    if constexpr (!kFastHdr) {
        if (a.h_ctap) {
            float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
            cb_yc = __floats2half2_rn(cb.x, cb.y);
            cb_ga = __floats2half2_rn(cb.z, cb.w);
        } else {
            __half flx = hfloor(Ux), fly = hfloor(Uy);
            __half fx = __hmin(__hmax(__hsub(Ux, flx), h_zero), one_h);
            __half fy = __hmin(__hmax(__hsub(Uy, fly), h_zero), one_h);
            __half omfx = __hsub(one_h, fx), omfy = __hsub(one_h, fy);
            __half cw0 = __hmul(omfx, omfy), cw1 = __hmul(fx, omfy);
            __half cw2 = __hmul(omfx, fy),   cw3 = __hmul(fx, fy);
            int bx0 = int(o_x + __half2float(flx)), by0 = int(o_y + __half2float(fly));
            const uint2* ctap = reinterpret_cast<const uint2*>(a.d_ctap);
            int xa = k_clampi(bx0, a.rw), xb = k_clampi(bx0 + 1, a.rw);
            int ya = k_clampi(by0, a.rh), yb = k_clampi(by0 + 1, a.rh);
            uint2 tap0 = __ldg(&ctap[size_t(ya) * a.rw + xa]), tap1 = __ldg(&ctap[size_t(ya) * a.rw + xb]);
            uint2 tap2 = __ldg(&ctap[size_t(yb) * a.rw + xa]), tap3 = __ldg(&ctap[size_t(yb) * a.rw + xb]);
            cb_yc = __hfma2(*reinterpret_cast<__half2*>(&tap3.x), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.x), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.x), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.x), __half2half2(cw0)))));
            cb_ga = __hfma2(*reinterpret_cast<__half2*>(&tap3.y), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.y), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.y), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.y), __half2half2(cw0)))));
        }
    }

    // 6. Filter-shape table lookup
    uint32_t f2_b = __hgt(__low2half(cb_yc), __float2half_rn(0.8f)) ? 1u : 0u;
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 1);
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 16);
    const bool F2 = (f2_b != 0u);
    const bool F0 = (0.01998901367f > m0);
    const bool F1 = (m0 < 0.25f && alpha < 0.25f);
    const int tix = q01 + 256 * (int(F0) + 2 * int(F1) + 4 * int(F2));
    const uint4 ent_u = __ldg(&reinterpret_cast<const uint4*>(a.d_table)[tix]);
    const __half tA = __ushort_as_half(uint16_t(ent_u.x & 0xFFFFu));
    const __half tC = __ushort_as_half(uint16_t(ent_u.x >> 16));
    const __half tB = __ushort_as_half(uint16_t(ent_u.y & 0xFFFFu));
    const __half tS = __ushort_as_half(uint16_t(ent_u.y >> 16));
    const bool O = ((ent_u.z & 0xFFFFu) != 0u);
    const __half tK  = __ushort_as_half(uint16_t(ent_u.z >> 16));
    const __half tk6 = __ushort_as_half(uint16_t(ent_u.w & 0xFFFFu));

    const __half2 one2 = __half2half2(one_h);
    const __half2 h0 = __float2half2_rn(0.0f);
    const float xs0_f = fmaf(float(2 * x + 0) + 0.5f, a.rho2x, a.jmx);
    const float xs1_f = fmaf(float(2 * x + 1) + 0.5f, a.rho2x, a.jmx);
    const float ys0_f = fmaf(float(2 * y + 0) + 0.5f, a.rho2y, a.jmy);
    const float ys1_f = fmaf(float(2 * y + 1) + 0.5f, a.rho2y, a.jmy);
    __half xs0 = __float2half_rn(xs0_f - o_x), xs1 = __float2half_rn(xs1_f - o_x);
    __half ys0 = __float2half_rn(ys0_f - o_y), ys1 = __float2half_rn(ys1_f - o_y);
    const __half2 us0 = O ? __half2half2(ys0) : __halves2half2(xs0, xs1);
    const __half2 us1 = O ? __half2half2(ys1) : __halves2half2(xs0, xs1);
    const __half2 vs0 = O ? __halves2half2(xs0, xs1) : __half2half2(ys0);
    const __half2 vs1 = O ? __halves2half2(xs0, xs1) : __half2half2(ys1);

    // 7. 4-Subpixel Current-Frame Reconstruction Ff[0..3]
    float Ff[4];
    if constexpr (kUseTld4Shaped) {
        // ZERO-SMEM, ZERO-barrier 1x TLD4.R 2x2 Anisotropic Shaped Filter on ALL 4 subpixels (12 CTAs/SM!)
        const float ix_f = floorf(ux_f), iy_f = floorf(uy_f);
        __half t00, t01, t10, t11;
        if (a.h_ctap) {
            float4 g4 = d3d_tld4_r(a.h_ctap, (ix_f + 1.0f) * a.inv_rw, (iy_f + 1.0f) * a.inv_rh);
            t00 = __float2half_rn(g4.w); t01 = __float2half_rn(g4.z);
            t10 = __float2half_rn(g4.x); t11 = __float2half_rn(g4.y);
        } else {
            const __half* ctapT = reinterpret_cast<const __half*>(a.d_ctapT);
            int xa = k_clampi(int(ix_f), a.rw), xb = k_clampi(int(ix_f) + 1, a.rw);
            int ya = k_clampi(int(iy_f), a.rh), yb = k_clampi(int(iy_f) + 1, a.rh);
            t00 = __ldg(&ctapT[size_t(ya) * a.rw + xa]); t01 = __ldg(&ctapT[size_t(ya) * a.rw + xb]);
            t10 = __ldg(&ctapT[size_t(yb) * a.rw + xa]); t11 = __ldg(&ctapT[size_t(yb) * a.rw + xb]);
        }
        // Quadratic form in (dx, dy): O=false -> tC*dx^2 + tB*dx*dy + tA*dy^2; O=true -> tA*dx^2 + tB*dx*dy + tC*dy^2
        const __half2 tX2 = __half2half2(O ? tA : tC);
        const __half2 tY2 = __half2half2(O ? tC : tA);
        const __half2 tB2 = __half2half2(tB);
        const __half2 two_tX2 = __hadd2(tX2, tX2);
        const __half2 two_tY2 = __hadd2(tY2, tY2);
        const __half2 dx2 = __floats2half2_rn(ix_f - xs0_f, ix_f - xs1_f);
        const __half2 dx_step = __hfma2(dx2, two_tX2, tX2); // tX*(2*dx + 1)
        const __half2 x_term = __hmul2(__hmul2(dx2, dx2), tX2); // tX*dx^2
        const __half2 b_dx = __hmul2(dx2, tB2);
        const __half2 b_dx1 = __hadd2(b_dx, tB2);
        auto eval_tld4_row = [&](float ys_f) -> float2 {
            __half2 dy = __float2half2_rn(iy_f - ys_f);
            __half2 y_term = __hmul2(__hmul2(dy, dy), tY2);
            __half2 b_dy = __hmul2(dy, tB2);
            __half2 dy_step = __hfma2(dy, two_tY2, tY2); // tY*(2*dy + 1)
            __half2 e00 = __hfma2(dy, b_dx, __hadd2(x_term, y_term));
            __half2 e01 = __hadd2(e00, __hadd2(dx_step, b_dy));
            __half2 e10 = __hadd2(e00, __hadd2(dy_step, b_dx));
            __half2 e11 = __hadd2(e01, __hadd2(dy_step, b_dx1));
            __half2 emax = __hmax2(__hmax2(e00, e01), __hmax2(e10, e11));
            __half2 g00 = ex2_approx_f16x2(__hsub2(e00, emax));
            __half2 g01 = ex2_approx_f16x2(__hsub2(e01, emax));
            __half2 g10 = ex2_approx_f16x2(__hsub2(e10, emax));
            __half2 g11 = ex2_approx_f16x2(__hsub2(e11, emax));
            __half2 sT = __hfma2(g11, __half2half2(t11),
                         __hfma2(g10, __half2half2(t10),
                         __hfma2(g01, __half2half2(t01),
                         __hmul2(g00, __half2half2(t00)))));
            __half2 sW = __hadd2(__hadd2(g00, g01), __hadd2(g10, g11));
            float2 nf = __half22float2(sT), df = __half22float2(sW);
            return make_float2(nf.x * rcp_fast_f32(df.x), nf.y * rcp_fast_f32(df.y));
        };
        float2 f01 = eval_tld4_row(ys0_f);
        float2 f23 = eval_tld4_row(ys1_f);
        Ff[0] = f01.x; Ff[1] = f01.y; Ff[2] = f23.x; Ff[3] = f23.y;
    } else if constexpr (kUse2x2Shaped) {
        // Fast 2x2 Anisotropic Shaped Filter on ALL 4 subpixels (8 MUFU.EX2 vs 24 in Preset O!)
        const __half uP = O ? Uy : Ux, vP = O ? Ux : Uy;
        const __half v_start = hfloor(vP);
        const __half cl0 = __hadd(uP, __hmul(__hsub(v_start, vP), tS));
        const __half cl1 = __hadd(cl0, tS);
        const __half col0 = hfloor(cl0), col1 = hfloor(cl1);
        const float o_ln = O ? o_x : o_y, o_cl = O ? o_y : o_x;
        const int al0 = int(o_ln + __half2float(v_start));
        __half tap[2][2];
        if constexpr (kUseSmT) {
            __syncthreads();
            const int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - kSmHalo;
            const int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - kSmHalo;
            const int al0_rel = al0 - (O ? t0x_sm : t0y_sm);
            const int c_off = O ? t0y_sm : t0x_sm;
            int c0r = int(o_cl + __half2float(col0)) - c_off;
            int c1r = int(o_cl + __half2float(col1)) - c_off;
            constexpr int kMaxX = kSmW - 1, kMaxY = kSmH - 1;
            if (O) {
                int rx0 = min(max(al0_rel, 0), kMaxX), rx1 = min(max(al0_rel + 1, 0), kMaxX);
                tap[0][0] = sm_T[min(max(c0r, 0), kMaxY)][rx0]; tap[0][1] = sm_T[min(max(c0r + 1, 0), kMaxY)][rx0];
                tap[1][0] = sm_T[min(max(c1r, 0), kMaxY)][rx1]; tap[1][1] = sm_T[min(max(c1r + 1, 0), kMaxY)][rx1];
            } else {
                int ry0 = min(max(al0_rel, 0), kMaxY), ry1 = min(max(al0_rel + 1, 0), kMaxY);
                tap[0][0] = sm_T[ry0][min(max(c0r, 0), kMaxX)]; tap[0][1] = sm_T[ry0][min(max(c0r + 1, 0), kMaxX)];
                tap[1][0] = sm_T[ry1][min(max(c1r, 0), kMaxX)]; tap[1][1] = sm_T[ry1][min(max(c1r + 1, 0), kMaxX)];
            }
        } else {
            const __half* ctapT = reinterpret_cast<const __half*>(a.d_ctapT);
            const int st_t = O ? a.rw : 1, st_l = O ? 1 : a.rw;
            const int n_ln = O ? a.rw : a.rh, n_cl = O ? a.rh : a.rw;
            int a0 = k_clampi(al0, n_ln), a1 = k_clampi(al0 + 1, n_ln);
            int c0 = int(o_cl + __half2float(col0)), c1 = int(o_cl + __half2float(col1));
            tap[0][0] = __ldg(&ctapT[size_t(a0) * st_l + size_t(k_clampi(c0, n_cl)) * st_t]);
            tap[0][1] = __ldg(&ctapT[size_t(a0) * st_l + size_t(k_clampi(c0 + 1, n_cl)) * st_t]);
            tap[1][0] = __ldg(&ctapT[size_t(a1) * st_l + size_t(k_clampi(c1, n_cl)) * st_t]);
            tap[1][1] = __ldg(&ctapT[size_t(a1) * st_l + size_t(k_clampi(c1 + 1, n_cl)) * st_t]);
        }
        const __half2 tA2 = __half2half2(tA), tB2 = __half2half2(tB), tC2 = __half2half2(tC);
        const __half2 two_tC2 = __hadd2(tC2, tC2);
        auto eval_2x2 = [&](__half2 vs, __half2 us) -> float2 {
            __half2 dv0 = __hsub2(__half2half2(v_start), vs);
            __half2 dv1 = __hadd2(dv0, one2);
            __half2 du0 = __hsub2(__half2half2(col0), us);
            __half2 du1 = __hsub2(__half2half2(col1), us);
            __half2 t2_0 = __hmul2(__hmul2(dv0, dv0), tA2), t3_0 = __hmul2(dv0, tB2);
            __half2 e00 = __hfma2(du0, __hfma2(du0, tC2, t3_0), t2_0);
            __half2 e01 = __hadd2(e00, __hfma2(du0, two_tC2, __hadd2(t3_0, tC2)));
            __half2 t2_1 = __hmul2(__hmul2(dv1, dv1), tA2), t3_1 = __hmul2(dv1, tB2);
            __half2 e10 = __hfma2(du1, __hfma2(du1, tC2, t3_1), t2_1);
            __half2 e11 = __hadd2(e10, __hfma2(du1, two_tC2, __hadd2(t3_1, tC2)));
            __half2 emax = __hmax2(__hmax2(e00, e01), __hmax2(e10, e11));
            __half2 g00 = ex2_approx_f16x2(__hsub2(e00, emax));
            __half2 g01 = ex2_approx_f16x2(__hsub2(e01, emax));
            __half2 g10 = ex2_approx_f16x2(__hsub2(e10, emax));
            __half2 g11 = ex2_approx_f16x2(__hsub2(e11, emax));
            __half2 sT = __hfma2(g11, __half2half2(tap[1][1]),
                         __hfma2(g10, __half2half2(tap[1][0]),
                         __hfma2(g01, __half2half2(tap[0][1]),
                         __hmul2(g00, __half2half2(tap[0][0])))));
            __half2 sW = __hadd2(__hadd2(g00, g01), __hadd2(g10, g11));
            float2 nf = __half22float2(sT), df = __half22float2(sW);
            return make_float2(nf.x * rcp_fast_f32(df.x), nf.y * rcp_fast_f32(df.y));
        };
        float2 f01 = eval_2x2(vs0, us0);
        float2 f23 = eval_2x2(vs1, us1);
        Ff[0] = f01.x; Ff[1] = f01.y; Ff[2] = f23.x; Ff[3] = f23.y;
    } else {
        // 4x hardware bilinear subpixel samples from L2-resident h_ctap (ZERO SMEM, ZERO barriers!)
        if (a.h_ctap) {
            const float u0 = (xs0_f + 0.5f) * a.inv_rw, u1 = (xs1_f + 0.5f) * a.inv_rw;
            const float v0 = (ys0_f + 0.5f) * a.inv_rh, v1 = (ys1_f + 0.5f) * a.inv_rh;
            Ff[0] = d3d_tex2d(a.h_ctap, u0, v0).x;
            Ff[1] = d3d_tex2d(a.h_ctap, u1, v0).x;
            Ff[2] = d3d_tex2d(a.h_ctap, u0, v1).x;
            Ff[3] = d3d_tex2d(a.h_ctap, u1, v1).x;
        } else {
            float y0 = __half2float(__low2half(cb_yc));
            Ff[0] = Ff[1] = Ff[2] = Ff[3] = y0;
        }
    }

    // 8. Exact 4-Subpixel Gamma Weights (each jittered sample updates ONLY the subpixel it hit!)
    __half kux = __ushort_as_half(uint16_t(a.kux_kvy & 0xFFFFu));
    __half kvy = __ushort_as_half(uint16_t(a.kux_kvy >> 16));
    const __half2 tS2 = __half2half2(tS), ku2 = __half2half2(O ? kvy : kux), kv2 = __half2half2(O ? kux : kvy);
    const __half2 tK2 = __half2half2(tK), tk62 = __half2half2(tk6), h4p5 = __float2half2_rn(4.5f);
    auto calc_gam = [&](__half2 us, __half2 vs) -> __half2 {
        __half2 dvf = __hsub2(h2rint(vs), vs);
        __half2 up  = __hfma2(dvf, tS2, us);
        __half2 duf = __hsub2(h2rint(up), up);
        __half2 wu  = __hmin2(__hmax2(__hfma2(__habs2(duf), ku2, h4p5), h0), one2);
        __half2 wv  = __hmin2(__hmax2(__hfma2(__habs2(dvf), kv2, h4p5), h0), one2);
        return __hmul2(__hfma2(wv, tK2, tk62), wu);
    };
    __half2 gam2_0 = calc_gam(us0, vs0);
    __half2 gam2_1 = calc_gam(us1, vs1);
    __half2 gsum = __hadd2(gam2_0, gam2_1);
    __half gbar = __hmul(__float2half_rn(0.25f), __hadd(__low2half(gsum), __high2half(gsum)));

    __half mh = __float2half_rn(m0);
    __half MU = __float2half_rn(0.03f), NU = __float2half_rn(1.0f / 0.97f);
    __half rr = __hadd(__float2half_rn(0.1f), __hmul(__float2half_rn(0.9f), mh));
    __half d0 = __hmul(__hsub(mh, MU), NU);
    __half d1 = __hmul(__hsub(rr, MU), NU);
    float bc = __half2float(__hmin(__hmax(__hfma(gbar, __hsub(rr, d1), d1), h_zero), one_h));

    float2 cb0_f = __half22float2(cb_yc), cb1_f = __half22float2(cb_ga);
    float Ybar_f = cb0_f.x, Cobar_f = cb0_f.y, Cgbar_f = cb1_f.x, Abar_f = cb1_f.y;
    float guard = (((Ybar_f * Ff[0]) * Ff[1]) * Ff[2]) * Ff[3];
    if (!isfinite(guard)) {
        Ff[0] = Ff[1] = Ff[2] = Ff[3] = 0.0f;
        Ybar_f = Cobar_f = Cgbar_f = 0.0f;
    }

    // 9. Per-Subpixel Temporal Blend + L_out Write (4xFP16 or 4xUNORM8)
    __half2 md2 = __half2half2(__hsub(mh, d0)), d02 = __half2half2(d0);
    float2 bf0 = __half22float2(__hmin2(__hmax2(__hfma2(gam2_0, md2, d02), h0), one2));
    float2 bf1 = __half22float2(__hmin2(__hmax2(__hfma2(gam2_1, md2, d02), h0), one2));
    float2 hl0 = __half22float2(Hl_01), hl1 = __half22float2(Hl_23);
    float Nn0 = fmaf(bf0.x, Ff[0] - hl0.x, hl0.x);
    float Nn1 = fmaf(bf0.y, Ff[1] - hl0.y, hl0.y);
    float Nn2 = fmaf(bf1.x, Ff[2] - hl1.x, hl1.x);
    float Nn3 = fmaf(bf1.y, Ff[3] - hl1.y, hl1.y);
    if constexpr (kUseFp16L) {
        const float c99 = bits_to_f32(0x3F7D70A4u);
        float lv0 = fmaf(999.0f, fmaxf(Nn0 - c99, 0.0f), Nn0);
        float lv1 = fmaf(999.0f, fmaxf(Nn1 - c99, 0.0f), Nn1);
        float lv2 = fmaf(999.0f, fmaxf(Nn2 - c99, 0.0f), Nn2);
        float lv3 = fmaf(999.0f, fmaxf(Nn3 - c99, 0.0f), Nn3);
        uint2 lo;
        lo.x = pack_f32x2_to_f16x2(lv0, lv1);
        lo.y = pack_f32x2_to_f16x2(lv2, lv3);
        reinterpret_cast<uint2*>(a.d_L_out)[size_t(y) * a.W16 + x] = lo;
    } else {
        reinterpret_cast<uint32_t*>(a.d_L_out)[size_t(y) * a.W16 + x] = pack_l4_u8(Nn0, Nn1, Nn2, Nn3);
    }

    // 10. Colour + History Out + Game Output UAV
    float Yc  = fmaf(Hh.x, 1.0f - bc, bc * Ybar_f);
    float Coc = fmaf(Hh.y, 1.0f - bc, bc * Cobar_f);
    float Cgc = fmaf(Hh.z, 1.0f - bc, bc * Cgbar_f);
    const float eps = bits_to_f32(0x3727C5ACu);
    float q_r = rcp_fast_f32(fmaxf(Yc, eps));
    float Yo  = 0.25f * (Nn3 + (Nn2 + (Nn0 + Nn1)));
    float Coo = (Coc * q_r) * Yo, Cgo = (Cgc * q_r) * Yo;

    float Yp = fmaxf(Yo, 0.0f);
    float s1 = (Cgo - eps < -Yp) ? (eps - Cgo) : Yp;
    float s2 = ((Coo - Cgo) - eps < -s1) ? ((Cgo - Coo) + eps) : s1;
    float s3 = ((-Coo - Cgo) - eps < -s2) ? ((Coo + Cgo) + eps) : s2;
    float kk = (s3 <= Yp) ? 1.0f : (Yp * rcp_fast_f32(s3));

    ushort4 hc_out;
    hc_out.x = __half_as_ushort(__float2half_rn(Yp));
    hc_out.y = __half_as_ushort(__float2half_rn(Coo * kk));
    hc_out.z = __half_as_ushort(__float2half_rn(Cgo * kk));
    hc_out.w = __half_as_ushort(__float2half_rn(age_out));
    surf2Dwrite(hc_out, (cudaSurfaceObject_t)a.s_Hc_out, x * 8, y);

    if (x < a.W && y < a.H) {
        float Yg = Yo, Cog = Coo, Cgg = Cgo;
        if (hdr) {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            float d = (Yo < dec_t) ? rcp_fast_f32(1.0f - Yo) : k_decode(Yo);
            float kd = kinv * d;
            Yg = Yo * kd; Cog = Coo * kd; Cgg = Cgo * kd;
        }
        float R = (Yg + Cog) - Cgg;
        float G = Cgg + Yg;
        float B = (Yg - Cog) - Cgg;
        int gx = a.out_bx + x, gy = a.out_by + y;
        cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;
        if constexpr (kFastHdrMode == 1) {
            ushort4 o;
            o.x = __half_as_ushort(__float2half_rn(R));
            o.y = __half_as_ushort(__float2half_rn(G));
            o.z = __half_as_ushort(__float2half_rn(B));
            o.w = __half_as_ushort(__float2half_rn(Abar_f));
            surf2Dwrite(o, s_out, gx * 8, gy);
        } else if constexpr (kFastHdrMode == 2) {
            uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
            surf2Dwrite(v, s_out, gx * 4, gy);
        } else {
            if (a.encode_srgb) {
                R = lin_to_srgb(fminf(R, 1.0f));
                G = lin_to_srgb(fminf(G, 1.0f));
                B = lin_to_srgb(fminf(B, 1.0f));
            }
            switch (a.out_fmt_kind) {
                case 0: {
                    ushort4 o;
                    o.x = __half_as_ushort(__float2half_rn(R));
                    o.y = __half_as_ushort(__float2half_rn(G));
                    o.z = __half_as_ushort(__float2half_rn(B));
                    o.w = __half_as_ushort(__float2half_rn(Abar_f));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
                case 1: {
                    uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
                    surf2Dwrite(v, s_out, gx * 4, gy);
                    break;
                }
                case 2: {
                    uint32_t ir = uint32_t(__float2uint_rn(__saturatef(R) * 1023.0f));
                    uint32_t ig = uint32_t(__float2uint_rn(__saturatef(G) * 1023.0f));
                    uint32_t ib = uint32_t(__float2uint_rn(__saturatef(B) * 1023.0f));
                    uint32_t ia = uint32_t(__float2uint_rn(__saturatef(Abar_f) * 3.0f));
                    surf2Dwrite(ir | (ig << 10) | (ib << 20) | (ia << 30), s_out, gx * 4, gy);
                    break;
                }
                case 3: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 4: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 5: {
                    float4 o = make_float4(R, G, B, Abar_f);
                    surf2Dwrite(o, s_out, gx * 16, gy);
                    break;
                }
                case 6: {
                    ushort4 o = make_ushort4(
                        uint16_t(__float2uint_rn(__saturatef(R) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(G) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(B) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(Abar_f) * 65535.0f)));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
            }
        }
    }
}

__device__ __forceinline__ float bpk_bicubic16_tld4_r(
    uint32_t h_tex, float wx, float wy, float invW, float invH, float max_u, float max_v, float lam)
{
    const float tx_f = wx - 0.5f, ty_f = wy - 0.5f;
    const float tc1x = floorf(tx_f), tc1y = floorf(ty_f);
    const float fx = __saturatef(tx_f - tc1x), fy = __saturatef(ty_f - tc1y);
    const float fx2 = fx * fx, fx3 = fx2 * fx;
    const float fy2 = fy * fy, fy3 = fy2 * fy;

    const float c0x = fx2 - 0.5f * (fx + fx3);
    const float c1x = (1.5f * fx3 - 2.5f * fx2) + 1.0f;
    const float c3x = 0.5f * (fx3 - fx2);
    const float c2x = ((1.0f - c0x) - c1x) - c3x;
    const float bx  = c1x * rcp_fast_f32(c1x + c2x), bxp = 1.0f - bx;
    const float kx0 = lam * c0x;
    const float kx1 = fmaf(lam, c1x - bx, bx);
    const float kx2 = fmaf(lam, c2x - bxp, bxp);
    const float kx3 = lam * c3x;

    const float c0y = fy2 - 0.5f * (fy + fy3);
    const float c1y = (1.5f * fy3 - 2.5f * fy2) + 1.0f;
    const float c3y = 0.5f * (fy3 - fy2);
    const float c2y = ((1.0f - c0y) - c1y) - c3y;
    const float by  = c1y * rcp_fast_f32(c1y + c2y), byp = 1.0f - by;
    const float ky0 = lam * c0y;
    const float ky1 = fmaf(lam, c1y - by, by);
    const float ky2 = fmaf(lam, c2y - byp, byp);
    const float ky3 = lam * c3y;

    // 4x TLD4.R fetches ALL 16 exact unblurred texels [tc1-1..tc1+2] x [tc1-1..tc1+2]!
    // d3d_tld4_r(u, v) at (ix+1)*invW, (iy+1)*invH returns:
    //   .w = (ix, iy), .z = (ix+1, iy), .x = (ix, iy+1), .y = (ix+1, iy+1)
    const float min_u = invW, min_v = invH;
    const float uA = fminf(fmaxf(tc1x * invW, min_u), max_u);
    const float uB = fminf(fmaxf((tc1x + 2.0f) * invW, min_u), max_u);
    const float vA = fminf(fmaxf(tc1y * invH, min_v), max_v);
    const float vB = fminf(fmaxf((tc1y + 2.0f) * invH, min_v), max_v);

    float4 q00 = d3d_tld4_r(h_tex, uA, vA); // rows 0,1 cols 0,1
    float4 q10 = d3d_tld4_r(h_tex, uB, vA); // rows 0,1 cols 2,3
    float4 q01 = d3d_tld4_r(h_tex, uA, vB); // rows 2,3 cols 0,1
    float4 q11 = d3d_tld4_r(h_tex, uB, vB); // rows 2,3 cols 2,3

    float r0 = fmaf(kx3, q10.z, fmaf(kx2, q10.w, fmaf(kx1, q00.z, kx0 * q00.w)));
    float r1 = fmaf(kx3, q10.y, fmaf(kx2, q10.x, fmaf(kx1, q00.y, kx0 * q00.x)));
    float r2 = fmaf(kx3, q11.z, fmaf(kx2, q11.w, fmaf(kx1, q01.z, kx0 * q01.w)));
    float r3 = fmaf(kx3, q11.y, fmaf(kx2, q11.x, fmaf(kx1, q01.y, kx0 * q01.x)));
    float val = fmaf(ky3, r3, fmaf(ky2, r2, fmaf(ky1, r1, ky0 * r0)));

    // Exact unblurred 2x2 center texel anti-ringing box (q00.y, q10.x, q01.z, q11.w)!
    float lo = fminf(fminf(q00.y, q10.x), fminf(q01.z, q11.w));
    float hi = fmaxf(fmaxf(q00.y, q10.x), fmaxf(q01.z, q11.w));
    return fminf(fmaxf(val, lo), hi);
}

template <int kFastHdrMode, int kOutMode>
__device__ __forceinline__ void bpk_out_pixel_fast_impl(const KOutStageArgs& a) {
    constexpr bool kFastHdr   = (kFastHdrMode != 0);
    constexpr bool kUseCR5    = (kOutMode == 1 || kOutMode == 3 || kOutMode == 4);
    constexpr bool kUseCR16   = (kOutMode == 6 || kOutMode == 7 || kOutMode == 8);
    constexpr bool kUseShaped = (kOutMode == 1 || kOutMode == 2 || kOutMode == 3 || kOutMode == 7);
    constexpr bool kUseSmT    = (kFastHdr && kUseShaped && BPK_USE_SM_T != 0);

    const float* xs = reinterpret_cast<const float*>(a.d_xs);
    const float rho = xs[1], kinv = xs[3];
    const bool hdr = kFastHdr ? true : (a.is_hdr != 0);
    const bool mvlo = kFastHdr ? true : (a.mv_lowres != 0);
    const bool inv_d = (a.depth_inverted != 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lx = lane & 15;
    const int ly = (warp << 1) | (lane >> 4);
    const int tiles_x = a.W16 >> 4;
    const int tiles_y = a.H16 >> 3;
    const int tile = blockIdx.x;
    const int sg_h = 8;
    const int n_full_rows = tiles_y / sg_h;
    const int full_tiles = n_full_rows * sg_h * tiles_x;
    int tx, ty;
    if (tile < full_tiles) {
        int band = tile / (sg_h * tiles_x);
        int rem  = tile - band * (sg_h * tiles_x);
        tx = rem / sg_h;
        ty = band * sg_h + (rem - tx * sg_h);
    } else {
        int rem = tile - full_tiles;
        int rem_h = tiles_y - n_full_rows * sg_h;
        tx = rem / rem_h;
        ty = n_full_rows * sg_h + (rem - tx * rem_h);
    }
    const int bx0_out = tx * 16;
    const int by0_out = ty * 8;
    const int x = bx0_out + lx;
    const int y = by0_out + ly;
    const float px = float(x) + 0.5f, py = float(y) + 0.5f;

    // 1. Compact pixel head (alpha + q01)
    int hu, hv;
    if constexpr (kFastHdr) {
        int u = x >> 1, v = y >> 1;
        hu = (x < 4 * a.Bw) ? u : (2 * a.Bw - 2 + (u & 1));
        hv = (y < 4 * a.Bh) ? v : (2 * a.Bh - 2 + (v & 1));
    } else {
        int u = int(truncf(a.s_factor * float(x)));
        int v = int(truncf(a.s_factor * float(y)));
        hu = 2 * min(u >> 1, a.Bw - 1) + (u & 1);
        hv = 2 * min(v >> 1, a.Bh - 1) + (v & 1);
    }
    uint32_t hp_raw = __ldg(&reinterpret_cast<const uint32_t*>(a.d_head_pix)[size_t(hv) * (2 * a.Bw) + hu]);
    const float alpha = __half2float(__ushort_as_half(uint16_t(hp_raw & 0xFFFFu)));
    const int q01 = int(hp_raw >> 16);

    // 2. Dilated Motion Vector
    float mvx, mvy;
    if (mvlo) {
        int ix = k_clampi(int(round_half_away(fmaf(px, a.rhox, a.jmx))), a.rw);
        int iy = k_clampi(int(round_half_away(fmaf(py, a.rhoy, a.jmy))), a.rh);
        if (kFastHdr || a.d_mv_dil) {
            uint32_t mvu = __ldg(&reinterpret_cast<const uint32_t*>(a.d_mv_dil)[size_t(iy) * a.rw + ix]);
            float2 mv = __half22float2(*reinterpret_cast<const __half2*>(&mvu));
            mvx = mv.x; mvy = mv.y;
        } else {
            int dx, dy;
            k_nearest_depth(a.h_dep, a.dep_bx, a.dep_by, a.rw, a.rh, a.inv_dep_w, a.inv_dep_h, inv_d, ix, iy, dx, dy);
            float4 mv = read_tex_pt(a.h_mv, k_mtap(ix, dx, a.mv_bx, a.rw), k_mtap(iy, dy, a.mv_by, a.rh), a.inv_mv_w, a.inv_mv_h);
            mvx = mv.x; mvy = mv.y;
        }
    } else {
        int mx_i = int(round_half_away(px - 0.5f)), my_i = int(round_half_away(py - 0.5f));
        float4 mv = read_tex_pt(a.h_mv, a.mv_bx + k_clampi(mx_i, a.W), a.mv_by + k_clampi(my_i, a.H), a.inv_mv_w, a.inv_mv_h);
        mvx = mv.x; mvy = mv.y;
    }
    const float wx = fmaf(a.spx, mvx + a.mox, px);
    const float wy = fmaf(a.spy, mvy + a.moy, py);
    bool valid = (!a.reset) && (wx * a.invW >= 0.0f) && (wx * a.invW <= 1.0f) &&
                 (wy * a.invH >= 0.0f) && (wy * a.invH <= 1.0f);

    // 3. History Color + Luma directly from h_Hc (ZERO L_in / L_out!) + hoisted ctap & optional sm_T
    const float ux_f = fmaf(px, a.rhox, a.jmx);
    const float uy_f = fmaf(py, a.rhoy, a.jmy);
    __half2 cb_yc, cb_ga;
    __shared__ __half sm_T[kUseSmT ? 16 : 1][kUseSmT ? 28 : 1];

    if constexpr (kFastHdr) {
        float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
        cb_yc = __floats2half2_rn(cb.x, cb.y);
        cb_ga = __floats2half2_rn(cb.z, cb.w);
        if constexpr (kUseSmT) {
            if (tid < 112) {
                int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - 3;
                int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - 3;
                int qy = tid / 14;
                int qx = tid - qy * 14;
                float uq = (float(t0x_sm + 2 * qx) + 1.0f) * a.inv_rw;
                float vq = (float(t0y_sm + 2 * qy) + 1.0f) * a.inv_rh;
                float4 g4 = d3d_tld4_r(a.h_ctap, uq, vq);
                *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 0][2 * qx]) = pack_f32x2_to_f16x2(g4.w, g4.z);
                *reinterpret_cast<uint32_t*>(&sm_T[2 * qy + 1][2 * qx]) = pack_f32x2_to_f16x2(g4.x, g4.y);
            }
        }
    }

    float4 Hh;
    float ell;
    if constexpr (kUseCR16) {
        Hh = d3d_tex2d(a.h_Hc, wx * a.invW16, wy * a.invH16);
        ell = bpk_bicubic16_tld4_r(a.h_Hc, wx, wy, a.invW16, a.invH16,
                                   (float(a.W) - 1.0f) * a.invW16, (float(a.H) - 1.0f) * a.invH16, BPK_CR5_LAM);
    } else if constexpr (kUseCR5) {
        // 5-tap Jimenez / Filmic Sharpened Catmull-Rom on h_Hc (clamped to valid W x H)
        const float tx_f = wx - 0.5f, ty_f = wy - 0.5f;
        const float tc1x = floorf(tx_f), tc1y = floorf(ty_f);
        const float fx = tx_f - tc1x, fy = ty_f - tc1y;
        const float fx2 = fx * fx, fx3 = fx2 * fx;
        const float fy2 = fy * fy, fy3 = fy2 * fy;

        const float w0x = fx2 - 0.5f * (fx + fx3);
        const float w1x = (1.5f * fx3 - 2.5f * fx2) + 1.0f;
        const float w2x = (2.0f * fx2 - 1.5f * fx3) + 0.5f * fx;
        const float w3x = 0.5f * (fx3 - fx2);
        const float w12x = w1x + w2x;
        const float offx = w2x * rcp_fast_f32(w12x);

        const float w0y = fy2 - 0.5f * (fy + fy3);
        const float w1y = (1.5f * fy3 - 2.5f * fy2) + 1.0f;
        const float w2y = (2.0f * fy2 - 1.5f * fy3) + 0.5f * fy;
        const float w3y = 0.5f * (fy3 - fy2);
        const float w12y = w1y + w2y;
        const float offy = w2y * rcp_fast_f32(w12y);

        const float max_u = (float(a.W) - 0.5f) * a.invW16;
        const float max_v = (float(a.H) - 0.5f) * a.invH16;
        const float min_u = 0.5f * a.invW16, min_v = 0.5f * a.invH16;
        const float u0  = fmaxf((tc1x - 0.5f) * a.invW16, min_u);
        const float u12 = fminf(fmaxf((tc1x + 0.5f + offx) * a.invW16, min_u), max_u);
        const float u3  = fminf((tc1x + 2.5f) * a.invW16, max_u);
        const float v0  = fmaxf((tc1y - 0.5f) * a.invH16, min_v);
        const float v12 = fminf(fmaxf((tc1y + 0.5f + offy) * a.invH16, min_v), max_v);
        const float v3  = fminf((tc1y + 2.5f) * a.invH16, max_v);

        Hh = d3d_tex2d(a.h_Hc, u12, v12);
        float cL = d3d_tex2d(a.h_Hc, u0,  v12).x;
        float cR = d3d_tex2d(a.h_Hc, u3,  v12).x;
        float cT = d3d_tex2d(a.h_Hc, u12, v0).x;
        float cB = d3d_tex2d(a.h_Hc, u12, v3).x;

        const float wC = w12x * w12y;
        const float wL = (BPK_CR5_LAM * w0x) * w12y, wR = (BPK_CR5_LAM * w3x) * w12y;
        const float wT = w12x * (BPK_CR5_LAM * w0y), wB = w12x * (BPK_CR5_LAM * w3y);
        const float v_cr = fmaf(wC, Hh.x, fmaf(wL, cL, fmaf(wR, cR, fmaf(wT, cT, wB * cB)))) *
                           rcp_fast_f32(wC + wL + wR + wT + wB);
        const float lo = fminf(Hh.x, fminf(fminf(cL, cR), fminf(cT, cB)));
        const float hi = fmaxf(Hh.x, fmaxf(fmaxf(cL, cR), fmaxf(cT, cB)));
        ell = fminf(fmaxf(v_cr, lo), hi);
    } else {
        Hh = d3d_tex2d(a.h_Hc, wx * a.invW16, wy * a.invH16);
        ell = Hh.x;
    }

    // 4. Re-expose history luma + temporal confidence
    float Hl;
    if (hdr) {
        if (rho == 1.0f) {
            Hl = ell;
        } else {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            float re = rho * ell;
            if (ell >= 0.0f && ell < dec_t && re < 1000.0f * (1.0f - ell)) {
                Hl = re * rcp_fast_f32(fmaf(rho - 1.0f, ell, 1.0f));
            } else {
                Hl = k_reexpose_slow(ell, rho);
            }
        }
    } else {
        Hl = rho * ell;
    }

    float chk = fmaf(alpha, Hh.z, fmaf(Hh.x, Hh.y, Hl));
    valid = valid && isfinite(chk);
    float alphap = valid ? alpha : 1.0f;
    float bp = valid ? Hh.w : 1.0f;
    if (!valid) {
        Hl = 0.0f;
        Hh = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float m0 = fmaf(alphap, 1.0f - bp, bp);
    float m1 = fmaf(bp, 1.0f - alphap * alphap, alphap * alphap);
    const float age_out = __saturatef(fmaxf(m1 * rcp_fast_f32(m1 + 1.0f), 0.01f));

    // 5. Generic ctap bilinear (if !kFastHdr)
    const float o_x = round_half_away(fmaf(float(x & ~15) + 0.5f, a.rhox, a.jmx)) - 4.0f;
    const float o_y = round_half_away(fmaf(float(y & ~15) + 0.5f, a.rhoy, a.jmy)) - 4.0f;
    const __half Ux = __float2half_rn(ux_f - o_x);
    const __half Uy = __float2half_rn(uy_f - o_y);
    const __half h_zero = __float2half_rn(0.0f);
    const __half one_h  = __float2half_rn(1.0f);
    if constexpr (!kFastHdr) {
        if (a.h_ctap) {
            float4 cb = d3d_tex2d(a.h_ctap, (ux_f + 0.5f) * a.inv_rw, (uy_f + 0.5f) * a.inv_rh);
            cb_yc = __floats2half2_rn(cb.x, cb.y);
            cb_ga = __floats2half2_rn(cb.z, cb.w);
        } else {
            __half flx = hfloor(Ux), fly = hfloor(Uy);
            __half fx = __hmin(__hmax(__hsub(Ux, flx), h_zero), one_h);
            __half fy = __hmin(__hmax(__hsub(Uy, fly), h_zero), one_h);
            __half omfx = __hsub(one_h, fx), omfy = __hsub(one_h, fy);
            __half cw0 = __hmul(omfx, omfy), cw1 = __hmul(fx, omfy);
            __half cw2 = __hmul(omfx, fy),   cw3 = __hmul(fx, fy);
            int bx0 = int(o_x + __half2float(flx)), by0 = int(o_y + __half2float(fly));
            const uint2* ctap = reinterpret_cast<const uint2*>(a.d_ctap);
            int xa = k_clampi(bx0, a.rw), xb = k_clampi(bx0 + 1, a.rw);
            int ya = k_clampi(by0, a.rh), yb = k_clampi(by0 + 1, a.rh);
            uint2 tap0 = __ldg(&ctap[size_t(ya) * a.rw + xa]), tap1 = __ldg(&ctap[size_t(ya) * a.rw + xb]);
            uint2 tap2 = __ldg(&ctap[size_t(yb) * a.rw + xa]), tap3 = __ldg(&ctap[size_t(yb) * a.rw + xb]);
            cb_yc = __hfma2(*reinterpret_cast<__half2*>(&tap3.x), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.x), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.x), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.x), __half2half2(cw0)))));
            cb_ga = __hfma2(*reinterpret_cast<__half2*>(&tap3.y), __half2half2(cw3),
                    __hfma2(*reinterpret_cast<__half2*>(&tap2.y), __half2half2(cw2),
                    __hfma2(*reinterpret_cast<__half2*>(&tap1.y), __half2half2(cw1),
                            __hmul2(*reinterpret_cast<__half2*>(&tap0.y), __half2half2(cw0)))));
        }
    }

    // 6. Filter-shape table lookup (L1-resident 32 KB)
    uint32_t f2_b = __hgt(__low2half(cb_yc), __float2half_rn(0.8f)) ? 1u : 0u;
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 1);
    f2_b |= __shfl_xor_sync(0xFFFFFFFFu, f2_b, 16);
    const bool F2 = (f2_b != 0u);
    const bool F0 = (0.01998901367f > m0);
    const bool F1 = (m0 < 0.25f && alpha < 0.25f);
    const int tix = q01 + 256 * (int(F0) + 2 * int(F1) + 4 * int(F2));
    const uint4 ent_u = __ldg(&reinterpret_cast<const uint4*>(a.d_table)[tix]);
    const __half tA = __ushort_as_half(uint16_t(ent_u.x & 0xFFFFu));
    const __half tC = __ushort_as_half(uint16_t(ent_u.x >> 16));
    const __half tB = __ushort_as_half(uint16_t(ent_u.y & 0xFFFFu));
    const __half tS = __ushort_as_half(uint16_t(ent_u.y >> 16));
    const bool O = ((ent_u.z & 0xFFFFu) != 0u);
    const __half tK  = __ushort_as_half(uint16_t(ent_u.z >> 16));
    const __half tk6 = __ushort_as_half(uint16_t(ent_u.w & 0xFFFFu));

    const __half2 one2 = __half2half2(one_h);
    const __half2 h0 = __float2half2_rn(0.0f);
    float2 cb0_f = __half22float2(cb_yc), cb1_f = __half22float2(cb_ga);
    float Ybar_f = cb0_f.x, Cobar_f = cb0_f.y, Cgbar_f = cb1_f.x, Abar_f = cb1_f.y;

    // 7. Single-Center Crisp Reconstruction (Anisotropic Shaped Filter OR 16-tap Bicubic / RCAS on h_ctap!)
    float Ff = Ybar_f;
    if constexpr (kOutMode == 6) {
        if (a.h_ctap) {
            Ff = bpk_bicubic16_tld4_r(a.h_ctap, ux_f + 0.5f, uy_f + 0.5f, a.inv_rw, a.inv_rh,
                                      (float(a.rw) - 1.0f) * a.inv_rw, (float(a.rh) - 1.0f) * a.inv_rh, BPK_CTAP_LAM);
        }
    } else if constexpr (kOutMode == 8) {
        if (a.h_ctap) {
            // Fast 5-tap sharpened Catmull-Rom on h_ctap.x (4 extra TEX.2D on L2-resident render-res ctap, unblurred 2x2 clamp via 1x TLD4.R!)
            const float tx_f = ux_f, ty_f = uy_f;
            const float tc1x = floorf(tx_f), tc1y = floorf(ty_f);
            const float fx = __saturatef(tx_f - tc1x), fy = __saturatef(ty_f - tc1y);
            const float fx2 = fx * fx, fx3 = fx2 * fx, fy2 = fy * fy, fy3 = fy2 * fy;
            const float w0x = fx2 - 0.5f * (fx + fx3), w1x = (1.5f * fx3 - 2.5f * fx2) + 1.0f;
            const float w2x = (2.0f * fx2 - 1.5f * fx3) + 0.5f * fx, w3x = 0.5f * (fx3 - fx2);
            const float w12x = w1x + w2x, offx = w2x * rcp_fast_f32(w12x);
            const float w0y = fy2 - 0.5f * (fy + fy3), w1y = (1.5f * fy3 - 2.5f * fy2) + 1.0f;
            const float w2y = (2.0f * fy2 - 1.5f * fy3) + 0.5f * fy, w3y = 0.5f * (fy3 - fy2);
            const float w12y = w1y + w2y, offy = w2y * rcp_fast_f32(w12y);
            const float u0  = (tc1x - 0.5f) * a.inv_rw, u12 = (tc1x + 0.5f + offx) * a.inv_rw, u3 = (tc1x + 2.5f) * a.inv_rw;
            const float v0  = (tc1y - 0.5f) * a.inv_rh, v12 = (tc1y + 0.5f + offy) * a.inv_rh, v3 = (tc1y + 2.5f) * a.inv_rh;
            float cL = d3d_tex2d(a.h_ctap, u0, v12).x, cR = d3d_tex2d(a.h_ctap, u3, v12).x;
            float cT = d3d_tex2d(a.h_ctap, u12, v0).x, cB = d3d_tex2d(a.h_ctap, u12, v3).x;
            float4 g4 = d3d_tld4_r(a.h_ctap, (tc1x + 1.0f) * a.inv_rw, (tc1y + 1.0f) * a.inv_rh);
            const float wC = w12x * w12y;
            const float wL = (BPK_CTAP_LAM * w0x) * w12y, wR = (BPK_CTAP_LAM * w3x) * w12y;
            const float wT = w12x * (BPK_CTAP_LAM * w0y), wB = w12x * (BPK_CTAP_LAM * w3y);
            float v_cr = fmaf(wC, Ybar_f, fmaf(wL, cL, fmaf(wR, cR, fmaf(wT, cT, wB * cB)))) *
                         rcp_fast_f32(wC + wL + wR + wT + wB);
            float lo = fminf(fminf(g4.x, g4.y), fminf(g4.z, g4.w));
            float hi = fmaxf(fmaxf(g4.x, g4.y), fmaxf(g4.z, g4.w));
            Ff = fminf(fmaxf(v_cr, lo), hi);
        }
    } else if constexpr (kUseShaped) {
        const __half uP = O ? Uy : Ux, vP = O ? Ux : Uy;
        const float o_ln = O ? o_x : o_y, o_cl = O ? o_y : o_x;
        const __half2 sc_w = (kOutMode == 7) ? __float2half2_rn(BPK_SHAPED_WIDEN) : one2;
        const __half2 tA2 = __hmul2(__half2half2(tA), sc_w);
        const __half2 tB2 = __hmul2(__half2half2(tB), sc_w);
        const __half2 tC2 = __hmul2(__half2half2(tC), sc_w);
        const __half2 two_tC2 = __hadd2(tC2, tC2);
        const __half2 uP2 = __half2half2(uP);
        if constexpr (kUseSmT) __syncthreads();
        const int t0x_sm = int(floorf(fmaf(float(bx0_out) + 0.5f, a.rhox, a.jmx))) - 3;
        const int t0y_sm = int(floorf(fmaf(float(by0_out) + 0.5f, a.rhoy, a.jmy))) - 3;
        const __half* ctapT = reinterpret_cast<const __half*>(a.d_ctapT);

        if constexpr (kOutMode == 3) {
            // 2x2 center anisotropic shaped filter (ONLY 2 MUFU.EX2.F16x2!)
            const __half v_start = hfloor(vP);
            const __half cl0 = __hadd(uP, __hmul(__hsub(v_start, vP), tS));
            const __half cl1 = __hadd(cl0, tS);
            const __half col0 = hfloor(cl0), col1 = hfloor(cl1);
            __half t00, t01, t10, t11;
            const int al0 = int(o_ln + __half2float(v_start));
            if constexpr (kUseSmT) {
                const int al0_rel = al0 - (O ? t0x_sm : t0y_sm);
                const int c_off = O ? t0y_sm : t0x_sm;
                int c0r = int(o_cl + __half2float(col0)) - c_off;
                int c1r = int(o_cl + __half2float(col1)) - c_off;
                if (O) {
                    int rx0 = min(max(al0_rel, 0), 27), rx1 = min(max(al0_rel + 1, 0), 27);
                    t00 = sm_T[min(max(c0r, 0), 15)][rx0]; t01 = sm_T[min(max(c0r + 1, 0), 15)][rx0];
                    t10 = sm_T[min(max(c1r, 0), 15)][rx1]; t11 = sm_T[min(max(c1r + 1, 0), 15)][rx1];
                } else {
                    int ry0 = min(max(al0_rel, 0), 15), ry1 = min(max(al0_rel + 1, 0), 15);
                    t00 = sm_T[ry0][min(max(c0r, 0), 27)]; t01 = sm_T[ry0][min(max(c0r + 1, 0), 27)];
                    t10 = sm_T[ry1][min(max(c1r, 0), 27)]; t11 = sm_T[ry1][min(max(c1r + 1, 0), 27)];
                }
            } else {
                const int st_t = O ? a.rw : 1, st_l = O ? 1 : a.rw;
                const int n_ln = O ? a.rw : a.rh, n_cl = O ? a.rh : a.rw;
                int a0 = k_clampi(al0, n_ln), a1 = k_clampi(al0 + 1, n_ln);
                int c0 = int(o_cl + __half2float(col0)), c1 = int(o_cl + __half2float(col1));
                t00 = __ldg(&ctapT[size_t(a0) * st_l + size_t(k_clampi(c0, n_cl)) * st_t]);
                t01 = __ldg(&ctapT[size_t(a0) * st_l + size_t(k_clampi(c0 + 1, n_cl)) * st_t]);
                t10 = __ldg(&ctapT[size_t(a1) * st_l + size_t(k_clampi(c1, n_cl)) * st_t]);
                t11 = __ldg(&ctapT[size_t(a1) * st_l + size_t(k_clampi(c1 + 1, n_cl)) * st_t]);
            }
            __half2 dv = __halves2half2(__hsub(v_start, vP), __hadd(__hsub(v_start, vP), one_h));
            __half2 du0 = __hsub2(__halves2half2(col0, col1), uP2);
            __half2 t2v = __hmul2(__hmul2(dv, dv), tA2);
            __half2 t3v = __hmul2(dv, tB2);
            __half2 e0 = __hfma2(du0, __hfma2(du0, tC2, t3v), t2v);
            __half2 e1 = __hadd2(e0, __hfma2(du0, two_tC2, __hadd2(t3v, tC2)));
            __half2 em = __hmax2(e0, e1);
            __half2 emax = __half2half2(__hmax(__low2half(em), __high2half(em)));
            __half2 g0 = ex2_approx_f16x2(__hsub2(e0, emax));
            __half2 g1 = ex2_approx_f16x2(__hsub2(e1, emax));
            __half2 sT = __hfma2(g1, __halves2half2(t01, t11), __hmul2(g0, __halves2half2(t00, t10)));
            __half2 sW = __hadd2(g0, g1);
            float2 nf = __half22float2(sT), df = __half22float2(sW);
            Ff = (nf.x + nf.y) * rcp_fast_f32(df.x + df.y);
        } else {
            // Exact 4x3 center anisotropic shaped filter packed 2 lines per half2 (ONLY 6 MUFU.EX2.F16x2!)
            const __half v_start = __hsub(hfloor(vP), one_h);
            __half cl = __hadd(uP, __hmul(__hsub(v_start, vP), tS));
            const int al0 = int(o_ln + __half2float(v_start));
            __half col_h[4];
            __half tap_h[4][3];
            if constexpr (kUseSmT) {
                const int al0_rel = al0 - (O ? t0x_sm : t0y_sm);
                const int c_off = O ? t0y_sm : t0x_sm;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    if (l > 0) cl = __hadd(cl, tS);
                    col_h[l] = __hsub(hrint(cl), one_h);
                    int c0_rel = int(o_cl + __half2float(col_h[l])) - c_off;
                    if (O) {
                        int rx = min(max(al0_rel + l, 0), 27);
                        tap_h[l][0] = sm_T[min(max(c0_rel + 0, 0), 15)][rx];
                        tap_h[l][1] = sm_T[min(max(c0_rel + 1, 0), 15)][rx];
                        tap_h[l][2] = sm_T[min(max(c0_rel + 2, 0), 15)][rx];
                    } else {
                        int ry = min(max(al0_rel + l, 0), 15);
                        tap_h[l][0] = sm_T[ry][min(max(c0_rel + 0, 0), 27)];
                        tap_h[l][1] = sm_T[ry][min(max(c0_rel + 1, 0), 27)];
                        tap_h[l][2] = sm_T[ry][min(max(c0_rel + 2, 0), 27)];
                    }
                }
            } else {
                const int st_t = O ? a.rw : 1, st_l = O ? 1 : a.rw;
                const int n_ln = O ? a.rw : a.rh, n_cl = O ? a.rh : a.rw;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    if (l > 0) cl = __hadd(cl, tS);
                    col_h[l] = __hsub(hrint(cl), one_h);
                    int alc = k_clampi(al0 + l, n_ln);
                    int c0 = int(o_cl + __half2float(col_h[l]));
                    tap_h[l][0] = __ldg(&ctapT[size_t(alc) * st_l + size_t(k_clampi(c0 + 0, n_cl)) * st_t]);
                    tap_h[l][1] = __ldg(&ctapT[size_t(alc) * st_l + size_t(k_clampi(c0 + 1, n_cl)) * st_t]);
                    tap_h[l][2] = __ldg(&ctapT[size_t(alc) * st_l + size_t(k_clampi(c0 + 2, n_cl)) * st_t]);
                }
            }
            const __half dv_b = __hsub(v_start, vP);
            const __half2 dv01 = __halves2half2(dv_b, __hadd(dv_b, one_h));
            const __half2 dv23 = __hadd2(dv01, __float2half2_rn(2.0f));
            const __half2 du01 = __hsub2(__halves2half2(col_h[0], col_h[1]), uP2);
            const __half2 du23 = __hsub2(__halves2half2(col_h[2], col_h[3]), uP2);

            __half2 t2_01 = __hmul2(__hmul2(dv01, dv01), tA2), t3_01 = __hmul2(dv01, tB2);
            __half2 e01_0 = __hfma2(du01, __hfma2(du01, tC2, t3_01), t2_01);
            __half2 dE_01 = __hfma2(du01, two_tC2, __hadd2(t3_01, tC2));
            __half2 e01_1 = __hadd2(e01_0, dE_01);
            __half2 e01_2 = __hadd2(e01_1, __hadd2(dE_01, two_tC2));

            __half2 t2_23 = __hmul2(__hmul2(dv23, dv23), tA2), t3_23 = __hmul2(dv23, tB2);
            __half2 e23_0 = __hfma2(du23, __hfma2(du23, tC2, t3_23), t2_23);
            __half2 dE_23 = __hfma2(du23, two_tC2, __hadd2(t3_23, tC2));
            __half2 e23_1 = __hadd2(e23_0, dE_23);
            __half2 e23_2 = __hadd2(e23_1, __hadd2(dE_23, two_tC2));

            __half2 em = __hmax2(__hmax2(__hmax2(e01_0, e01_1), e01_2),
                                 __hmax2(__hmax2(e23_0, e23_1), e23_2));
            __half2 emax = __half2half2(__hmax(__low2half(em), __high2half(em)));

            __half2 g01_0 = ex2_approx_f16x2(__hsub2(e01_0, emax));
            __half2 g01_1 = ex2_approx_f16x2(__hsub2(e01_1, emax));
            __half2 g01_2 = ex2_approx_f16x2(__hsub2(e01_2, emax));
            __half2 g23_0 = ex2_approx_f16x2(__hsub2(e23_0, emax));
            __half2 g23_1 = ex2_approx_f16x2(__hsub2(e23_1, emax));
            __half2 g23_2 = ex2_approx_f16x2(__hsub2(e23_2, emax));

            __half2 sT = __hfma2(g01_2, __halves2half2(tap_h[0][2], tap_h[1][2]),
                         __hfma2(g01_1, __halves2half2(tap_h[0][1], tap_h[1][1]),
                         __hmul2(g01_0, __halves2half2(tap_h[0][0], tap_h[1][0]))));
            sT = __hfma2(g23_2, __halves2half2(tap_h[2][2], tap_h[3][2]),
                 __hfma2(g23_1, __halves2half2(tap_h[2][1], tap_h[3][1]),
                 __hfma2(g23_0, __halves2half2(tap_h[2][0], tap_h[3][0]), sT)));
            __half2 sW = __hadd2(__hadd2(__hadd2(g01_0, g01_1), g01_2),
                                 __hadd2(__hadd2(g23_0, g23_1), g23_2));
            float2 nf = __half22float2(sT), df = __half22float2(sW);
            Ff = (nf.x + nf.y) * rcp_fast_f32(df.x + df.y);
        }
    }

    // 8. Sub-sample gamma weight (exact 4-subpixel average gbar -> preserves temporal stability!)
    __half xs0 = __float2half_rn(fmaf(float(2 * x + 0) + 0.5f, a.rho2x, a.jmx) - o_x);
    __half xs1 = __float2half_rn(fmaf(float(2 * x + 1) + 0.5f, a.rho2x, a.jmx) - o_x);
    __half ys0 = __float2half_rn(fmaf(float(2 * y + 0) + 0.5f, a.rho2y, a.jmy) - o_y);
    __half ys1 = __float2half_rn(fmaf(float(2 * y + 1) + 0.5f, a.rho2y, a.jmy) - o_y);
    const __half2 us0 = O ? __half2half2(ys0) : __halves2half2(xs0, xs1);
    const __half2 us1 = O ? __half2half2(ys1) : __halves2half2(xs0, xs1);
    const __half2 vs0 = O ? __halves2half2(xs0, xs1) : __half2half2(ys0);
    const __half2 vs1 = O ? __halves2half2(xs0, xs1) : __half2half2(ys1);
    __half kux = __ushort_as_half(uint16_t(a.kux_kvy & 0xFFFFu));
    __half kvy = __ushort_as_half(uint16_t(a.kux_kvy >> 16));
    const __half2 tS2 = __half2half2(tS), ku2 = __half2half2(O ? kvy : kux), kv2 = __half2half2(O ? kux : kvy);
    const __half2 tK2 = __half2half2(tK), tk62 = __half2half2(tk6), h4p5 = __float2half2_rn(4.5f);
    auto calc_gam = [&](__half2 us, __half2 vs) -> __half2 {
        __half2 dvf = __hsub2(h2rint(vs), vs);
        __half2 up  = __hfma2(dvf, tS2, us);
        __half2 duf = __hsub2(h2rint(up), up);
        __half2 wu  = __hmin2(__hmax2(__hfma2(__habs2(duf), ku2, h4p5), h0), one2);
        __half2 wv  = __hmin2(__hmax2(__hfma2(__habs2(dvf), kv2, h4p5), h0), one2);
        return __hmul2(__hfma2(wv, tK2, tk62), wu);
    };
    __half2 gsum = __hadd2(calc_gam(us0, vs0), calc_gam(us1, vs1));
    __half gbar = __hmul(__float2half_rn(0.25f), __hadd(__low2half(gsum), __high2half(gsum)));

    __half mh = __float2half_rn(m0);
    __half MU = __float2half_rn(0.03f), NU = __float2half_rn(1.0f / 0.97f);
    __half rr = __hadd(__float2half_rn(0.1f), __hmul(__float2half_rn(0.9f), mh));
    __half d0 = __hmul(__hsub(mh, MU), NU);
    __half d1 = __hmul(__hsub(rr, MU), NU);
    float bc = __half2float(__hmin(__hmax(__hfma(gbar, __hsub(rr, d1), d1), h_zero), one_h));
    float bl = __half2float(__hmin(__hmax(__hfma(gbar, __hsub(mh, d0), d0), h_zero), one_h));

    if (!isfinite(Ybar_f * Ff)) {
        Ff = 0.0f;
        Ybar_f = Cobar_f = Cgbar_f = 0.0f;
    }

    // 9. Temporal Blend (1x1 Luma + Chroma) & Colour History Out (ZERO L_out write!)
    float Yo  = fmaf(bl, Ff - Hl, Hl);
    float Yc  = fmaf(Hh.x, 1.0f - bc, bc * Ybar_f);
    float Coc = fmaf(Hh.y, 1.0f - bc, bc * Cobar_f);
    float Cgc = fmaf(Hh.z, 1.0f - bc, bc * Cgbar_f);
    const float eps = bits_to_f32(0x3727C5ACu);
    float q_r = rcp_fast_f32(fmaxf(Yc, eps));
    float Coo = (Coc * q_r) * Yo, Cgo = (Cgc * q_r) * Yo;

    float Yp = fmaxf(Yo, 0.0f);
    float s1 = (Cgo - eps < -Yp) ? (eps - Cgo) : Yp;
    float s2 = ((Coo - Cgo) - eps < -s1) ? ((Cgo - Coo) + eps) : s1;
    float s3 = ((-Coo - Cgo) - eps < -s2) ? ((Coo + Cgo) + eps) : s2;
    float kk = (s3 <= Yp) ? 1.0f : (Yp * rcp_fast_f32(s3));

    ushort4 hc_out;
    hc_out.x = __half_as_ushort(__float2half_rn(Yp));
    hc_out.y = __half_as_ushort(__float2half_rn(Coo * kk));
    hc_out.z = __half_as_ushort(__float2half_rn(Cgo * kk));
    hc_out.w = __half_as_ushort(__float2half_rn(age_out));
    surf2Dwrite(hc_out, (cudaSurfaceObject_t)a.s_Hc_out, x * 8, y);

    // 10. Game Output UAV
    if (x < a.W && y < a.H) {
        float Yg = Yo, Cog = Coo, Cgg = Cgo;
        if (hdr) {
            const float dec_t = bits_to_f32(0x3F7FBE88u);
            float d = (Yo < dec_t) ? rcp_fast_f32(1.0f - Yo) : k_decode(Yo);
            float kd = kinv * d;
            Yg = Yo * kd; Cog = Coo * kd; Cgg = Cgo * kd;
        }
        float R = (Yg + Cog) - Cgg;
        float G = Cgg + Yg;
        float B = (Yg - Cog) - Cgg;
        int gx = a.out_bx + x, gy = a.out_by + y;
        cudaSurfaceObject_t s_out = (cudaSurfaceObject_t)a.s_out;
        if constexpr (kFastHdrMode == 1) {
            ushort4 o;
            o.x = __half_as_ushort(__float2half_rn(R));
            o.y = __half_as_ushort(__float2half_rn(G));
            o.z = __half_as_ushort(__float2half_rn(B));
            o.w = __half_as_ushort(__float2half_rn(Abar_f));
            surf2Dwrite(o, s_out, gx * 8, gy);
        } else if constexpr (kFastHdrMode == 2) {
            uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
            surf2Dwrite(v, s_out, gx * 4, gy);
        } else {
            if (a.encode_srgb) {
                R = lin_to_srgb(fminf(R, 1.0f));
                G = lin_to_srgb(fminf(G, 1.0f));
                B = lin_to_srgb(fminf(B, 1.0f));
            }
            switch (a.out_fmt_kind) {
                case 0: {
                    ushort4 o;
                    o.x = __half_as_ushort(__float2half_rn(R));
                    o.y = __half_as_ushort(__float2half_rn(G));
                    o.z = __half_as_ushort(__float2half_rn(B));
                    o.w = __half_as_ushort(__float2half_rn(Abar_f));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
                case 1: {
                    uint32_t v = pack_f11(R) | (pack_f11(G) << 11) | (pack_f10(B) << 22);
                    surf2Dwrite(v, s_out, gx * 4, gy);
                    break;
                }
                case 2: {
                    uint32_t ir = uint32_t(__float2uint_rn(__saturatef(R) * 1023.0f));
                    uint32_t ig = uint32_t(__float2uint_rn(__saturatef(G) * 1023.0f));
                    uint32_t ib = uint32_t(__float2uint_rn(__saturatef(B) * 1023.0f));
                    uint32_t ia = uint32_t(__float2uint_rn(__saturatef(Abar_f) * 3.0f));
                    surf2Dwrite(ir | (ig << 10) | (ib << 20) | (ia << 30), s_out, gx * 4, gy);
                    break;
                }
                case 3: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 4: {
                    uchar4 o = make_uchar4(
                        uint8_t(__float2uint_rn(__saturatef(B) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(G) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(R) * 255.0f)),
                        uint8_t(__float2uint_rn(__saturatef(Abar_f) * 255.0f)));
                    surf2Dwrite(o, s_out, gx * 4, gy);
                    break;
                }
                case 5: {
                    float4 o = make_float4(R, G, B, Abar_f);
                    surf2Dwrite(o, s_out, gx * 16, gy);
                    break;
                }
                case 6: {
                    ushort4 o = make_ushort4(
                        uint16_t(__float2uint_rn(__saturatef(R) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(G) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(B) * 65535.0f)),
                        uint16_t(__float2uint_rn(__saturatef(Abar_f) * 65535.0f)));
                    surf2Dwrite(o, s_out, gx * 8, gy);
                    break;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, (BPK_FAST_OUT_MODE == 9 || BPK_FAST_OUT_MODE == 11 || BPK_FAST_OUT_MODE == 12) ? 10 : 12)
void bpk_out_pixel_c_hdr_f16_fast(const __grid_constant__ KOutStageArgs a) {
    if constexpr (BPK_FAST_OUT_MODE >= 9) bpk_out_pixel_sub2x2_fast_impl<1, BPK_FAST_OUT_MODE>(a);
    else                                   bpk_out_pixel_fast_impl<1, BPK_FAST_OUT_MODE>(a);
}

extern "C" __global__ __launch_bounds__(128, (BPK_FAST_OUT_MODE == 9 || BPK_FAST_OUT_MODE == 11 || BPK_FAST_OUT_MODE == 12) ? 10 : 12)
void bpk_out_pixel_c_hdr_r11g11b10_fast(const __grid_constant__ KOutStageArgs a) {
    if constexpr (BPK_FAST_OUT_MODE >= 9) bpk_out_pixel_sub2x2_fast_impl<2, BPK_FAST_OUT_MODE>(a);
    else                                   bpk_out_pixel_fast_impl<2, BPK_FAST_OUT_MODE>(a);
}

extern "C" __global__ __launch_bounds__(128, 8)
void bpk_out_pixel_c_fast(const __grid_constant__ KOutStageArgs a) {
    if constexpr (BPK_FAST_OUT_MODE >= 9) bpk_out_pixel_sub2x2_fast_impl<0, BPK_FAST_OUT_MODE>(a);
    else                                   bpk_out_pixel_fast_impl<0, BPK_FAST_OUT_MODE>(a);
}
