#pragma once
// Offline weight packer for Blackwell SM 12.0 mma.sync.aligned.m16n8k32 kernels.
#include "fp8_cpu.h"
#include "model_loader.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace bpm {

// Bijection between MMA m16n8k32 D-output index (0..31 across 4 N=8 tiles) and A-input k-index (0..31).
// Given out_col in 0..31 (n = out_col>>3, t = (out_col>>1)&3, j = out_col&1), returns A-slot k in 0..31.
inline int d_col_to_a_k(int out_col) {
    int n = out_col >> 3;
    int t = (out_col >> 1) & 3;
    int j = out_col & 1;
    return ((n & 2) << 3) + (t << 2) + ((n & 1) << 1) + j;
}

// Inverse: given A-slot k in 0..31, returns D-output out_col in 0..31.
inline int a_k_to_d_col(int k) {
    int hi16 = (k >> 4) & 1;
    int t = (k >> 2) & 3;
    int lo4 = k & 3;
    int n = (hi16 << 1) | (lo4 >> 1);
    int j = lo4 & 1;
    return (n << 3) | (t << 1) | j;
}

// Pack a row-major weight matrix W[M, K] (M % 8 == 0, K % 32 == 0) into SM 12.0 m16n8k32 B-tiles.
// Output layout: [M/8][K/32][32 lanes] of uint2 (each tile is 256 bytes, 100% coalesced load per warp).
// row_perm_d2a: if true, row (32*rb + r) reads logical row (32*rb + d_col_to_a_k(r)).
// col_perm_a2d: if true, col (32*kb + k) reads logical col (32*kb + a_k_to_d_col(k)).
inline std::vector<uint2> pack_b_matrix(
    const float* W, int M, int K,
    bool row_perm_d2a, bool col_perm_a2d,
    int logical_M = -1, int logical_K = -1)
{
    if (logical_M < 0) logical_M = M;
    if (logical_K < 0) logical_K = K;
    const int NT = M / 8;
    const int KT = K / 32;
    std::vector<uint2> out(size_t(NT) * KT * 32);

    auto fetch = [&](int r, int c) -> uint8_t {
        int lr = row_perm_d2a ? ((r & ~31) + d_col_to_a_k(r & 31)) : r;
        int lc = col_perm_a2d ? ((c & ~31) + a_k_to_d_col(c & 31)) : c;
        if (lr >= logical_M || lc >= logical_K) return 0;
        return e4m3_encode(double(W[size_t(lr) * logical_K + lc]));
    };

    for (int nt = 0; nt < NT; ++nt) {
        for (int kt = 0; kt < KT; ++kt) {
            uint2* dst = &out[(size_t(nt) * KT + kt) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int r = 8 * nt + g;
                int k0 = 32 * kt + 4 * t;
                int k1 = k0 + 16;
                uint32_t b0 = uint32_t(fetch(r, k0 + 0))
                            | (uint32_t(fetch(r, k0 + 1)) << 8)
                            | (uint32_t(fetch(r, k0 + 2)) << 16)
                            | (uint32_t(fetch(r, k0 + 3)) << 24);
                uint32_t b1 = uint32_t(fetch(r, k1 + 0))
                            | (uint32_t(fetch(r, k1 + 1)) << 8)
                            | (uint32_t(fetch(r, k1 + 2)) << 16)
                            | (uint32_t(fetch(r, k1 + 3)) << 24);
                dst[lane] = make_uint2(b0, b1);
            }
        }
    }
    return out;
}

// Pack bias vector b[M] into float[M] and uint32_t(f16x2)[M/2] matching row permutation.
inline void pack_bias(
    const float* b, int M, bool row_perm_d2a,
    std::vector<float>& out_f32, std::vector<uint32_t>& out_h2,
    int logical_M = -1)
{
    if (logical_M < 0) logical_M = M;
    out_f32.resize(M);
    out_h2.resize(M / 2);
    for (int r = 0; r < M; ++r) {
        int lr = row_perm_d2a ? ((r & ~31) + d_col_to_a_k(r & 31)) : r;
        out_f32[r] = (lr < logical_M) ? b[lr] : 0.0f;
    }
    for (int i = 0; i < M / 2; ++i) {
        uint16_t lo = f32_to_f16_bits(out_f32[2 * i]);
        uint16_t hi = f32_to_f16_bits(out_f32[2 * i + 1]);
        out_h2[i] = uint32_t(lo) | (uint32_t(hi) << 16);
    }
}

// Pack attention bias B[heads, 16, 16] into [heads][2 tiles][32 lanes] float4.
inline std::vector<float4> pack_attn_bias(const float* B, int heads) {
    std::vector<float4> out(size_t(heads) * 2 * 32);
    for (int hd = 0; hd < heads; ++hd) {
        const float* bh = &B[hd * 256];
        for (int tile = 0; tile < 2; ++tile) {
            float4* dst = &out[(size_t(hd) * 2 + tile) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int c0 = tile * 8 + 2 * t;
                dst[lane] = make_float4(
                    bh[g * 16 + c0],
                    bh[g * 16 + c0 + 1],
                    bh[(g + 8) * 16 + c0],
                    bh[(g + 8) * 16 + c0 + 1]);
            }
        }
    }
    return out;
}

// Pack attention bias B[heads, 16, 16] into [heads][2 tiles][32 lanes] uint2 (2x f16x2 for FP16-acc MMA!).
inline std::vector<uint2> pack_attn_bias_h2(const float* B, int heads) {
    std::vector<uint2> out(size_t(heads) * 2 * 32);
    for (int hd = 0; hd < heads; ++hd) {
        const float* bh = &B[hd * 256];
        for (int tile = 0; tile < 2; ++tile) {
            uint2* dst = &out[(size_t(hd) * 2 + tile) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int c0 = tile * 8 + 2 * t;
                uint32_t r0 = uint32_t(f32_to_f16_bits(bh[g * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[g * 16 + c0 + 1])) << 16);
                uint32_t r1 = uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0 + 1])) << 16);
                dst[lane] = make_uint2(r0, r1);
            }
        }
    }
    return out;
}

struct PackedSwinStageGPU {
    int C = 0, heads = 0, mlp = 0, C_out = 0, C_low = 0;
    char kind = 0;

    float* d_gamma1 = nullptr;
    float* d_gamma2 = nullptr;
    uint32_t* d_gamma1_h2 = nullptr;
    uint32_t* d_gamma2_h2 = nullptr;
    uint2* d_Wqk = nullptr;   // [heads][4][C/32][32]
    uint2* d_Wv = nullptr;    // [heads][4][C/32][32]
    float4* d_B = nullptr;    // [heads][2][32]
    uint2* d_B_h2 = nullptr;  // [heads][2][32] packed f16x2
    uint2* d_Wp = nullptr;    // [heads][C/8][1][32] (head-major for streaming!)
    float* d_bp = nullptr;
    uint32_t* d_bp_h2 = nullptr;
    uint2* d_W1 = nullptr;    // [mlp/32][4][C/32][32]
    float* d_b1 = nullptr;
    uint32_t* d_b1_h2 = nullptr;
    uint2* d_W2 = nullptr;    // [mlp/32][C/8][1][32] (chunk-major for streaming!)
    float* d_b2 = nullptr;
    uint32_t* d_b2_h2 = nullptr;

    // Optional patch merge (enc) or expand (dec)
    uint2* d_Wm = nullptr;    // [C_out/8][4*C/32][32]
    float* d_bm = nullptr;
    uint32_t* d_bm_h2 = nullptr;
    uint2* d_We = nullptr;    // [4][C/8][C_low/32][32] (subpixel-major!)
    float* d_be = nullptr;
    uint32_t* d_be_h2 = nullptr;

    // Contiguous uint4 (LDG.128) repacked weights for C=128 bottleneck
    uint4* d_Wqk_u4 = nullptr;
    uint4* d_Wv_u4 = nullptr;
    uint4* d_Wp_u4 = nullptr;
    uint4* d_W1_u4 = nullptr;
    uint4* d_W2_u4 = nullptr;

    void free_all() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_gamma1); cf(d_gamma2); cf(d_gamma1_h2); cf(d_gamma2_h2); cf(d_Wqk); cf(d_Wv); cf(d_B); cf(d_B_h2); cf(d_Wp);
        cf(d_bp); cf(d_bp_h2); cf(d_W1); cf(d_b1); cf(d_b1_h2); cf(d_W2); cf(d_b2); cf(d_b2_h2);
        cf(d_Wm); cf(d_bm); cf(d_bm_h2); cf(d_We); cf(d_be); cf(d_be_h2);
        cf(d_Wqk_u4); cf(d_Wv_u4); cf(d_Wp_u4); cf(d_W1_u4); cf(d_W2_u4);
    }
};

inline std::vector<uint4> pack_n_kb_to_kb_n2_u4(const std::vector<uint2>& src, int groups, int N_tiles, int KB) {
    std::vector<uint4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const uint2* sg = src.data() + size_t(g) * N_tiles * KB * 32;
        uint4* dg = dst.data() + size_t(g) * KB * (N_tiles / 2) * 32;
        for (int kb = 0; kb < KB; ++kb) {
            for (int np = 0; np < N_tiles / 2; ++np) {
                for (int l = 0; l < 32; ++l) {
                    uint2 a = sg[((2 * np + 0) * KB + kb) * 32 + l];
                    uint2 b = sg[((2 * np + 1) * KB + kb) * 32 + l];
                    dg[(kb * (N_tiles / 2) + np) * 32 + l] = make_uint4(a.x, a.y, b.x, b.y);
                }
            }
        }
    }
    return dst;
}

inline std::vector<uint4> pack_nt_to_nt2_u4(const std::vector<uint2>& src, int groups, int NT) {
    std::vector<uint4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const uint2* sg = src.data() + size_t(g) * NT * 32;
        uint4* dg = dst.data() + size_t(g) * (NT / 2) * 32;
        for (int np = 0; np < NT / 2; ++np) {
            for (int l = 0; l < 32; ++l) {
                uint2 a = sg[(2 * np + 0) * 32 + l];
                uint2 b = sg[(2 * np + 1) * 32 + l];
                dg[np * 32 + l] = make_uint4(a.x, a.y, b.x, b.y);
            }
        }
    }
    return dst;
}

template <typename T>
inline T* upload_vec(const std::vector<T>& v) {
    T* d = nullptr;
    if (v.empty()) return nullptr;
    cudaError_t err = cudaMalloc(&d, v.size() * sizeof(T));
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    err = cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return d;
}

inline PackedSwinStageGPU pack_swin_stage_gpu(const SwinStageDesc& desc, const std::map<std::string, Tensor>& st) {
    PackedSwinStageGPU g;
    g.C = desc.C; g.heads = desc.heads; g.mlp = desc.mlp;
    g.C_out = desc.C_out; g.C_low = desc.C_low; g.kind = desc.kind;
    const int C = desc.C, H = desc.heads, M = desc.mlp, D = H * 32;

    g.d_gamma1 = upload_vec(st.at("gamma1").f);
    g.d_gamma2 = upload_vec(st.at("gamma2").f);
    {
        auto pack_g_h2 = [&](const std::vector<float>& fv) {
            std::vector<uint32_t> h2(fv.size() / 2);
            for (size_t i = 0; i < h2.size(); ++i)
                h2[i] = uint32_t(f32_to_f16_bits(fv[2 * i])) | (uint32_t(f32_to_f16_bits(fv[2 * i + 1])) << 16);
            return upload_vec(h2);
        };
        g.d_gamma1_h2 = pack_g_h2(st.at("gamma1").f);
        g.d_gamma2_h2 = pack_g_h2(st.at("gamma2").f);
    }

    // Wqk [H, 32, C] -> head-major [H][4][C/32][32]
    std::vector<uint2> all_wq, all_wv;
    {
        for (int hd = 0; hd < H; ++hd) {
            auto wq = pack_b_matrix(st.at("Wqk").f.data() + size_t(hd) * 32 * C, 32, C, false, false);
            auto wv = pack_b_matrix(st.at("Wv").f.data() + size_t(hd) * 32 * C, 32, C, false, false);
            all_wq.insert(all_wq.end(), wq.begin(), wq.end());
            all_wv.insert(all_wv.end(), wv.begin(), wv.end());
        }
        g.d_Wqk = upload_vec(all_wq);
        g.d_Wv = upload_vec(all_wv);
    }
    g.d_B = upload_vec(pack_attn_bias(st.at("B").f.data(), H));
    g.d_B_h2 = upload_vec(pack_attn_bias_h2(st.at("B").f.data(), H));

    // Wp [C, D]: pack head-major [H][C/8][32 lanes], row_perm_d2a=true, col_perm_a2d=true
    std::vector<uint2> all_wp;
    {
        const float* Wp = st.at("Wp").f.data();
        std::vector<float> slice(size_t(C) * 32);
        for (int hd = 0; hd < H; ++hd) {
            for (int r = 0; r < C; ++r)
                std::memcpy(&slice[r * 32], &Wp[r * D + hd * 32], 32 * sizeof(float));
            auto wp_h = pack_b_matrix(slice.data(), C, 32, true, true);
            all_wp.insert(all_wp.end(), wp_h.begin(), wp_h.end());
        }
        g.d_Wp = upload_vec(all_wp);
    }

    std::vector<float> bf;
    std::vector<uint32_t> bh;
    pack_bias(st.at("bp").f.data(), C, true, bf, bh);
    g.d_bp = upload_vec(bf); g.d_bp_h2 = upload_vec(bh);

    // W1 [M, C]: natural rows, natural cols
    auto all_w1 = pack_b_matrix(st.at("W1").f.data(), M, C, false, false);
    g.d_W1 = upload_vec(all_w1);
    pack_bias(st.at("b1").f.data(), M, false, bf, bh);
    g.d_b1 = upload_vec(bf); g.d_b1_h2 = upload_vec(bh);

    // W2 [C, M]: pack chunk-major [M/32][C/8][32 lanes], row_perm_d2a=true, col_perm_a2d=true
    std::vector<uint2> all_w2;
    {
        const float* W2 = st.at("W2").f.data();
        std::vector<float> slice(size_t(C) * 32);
        for (int mb = 0; mb < M / 32; ++mb) {
            for (int r = 0; r < C; ++r)
                std::memcpy(&slice[r * 32], &W2[r * M + mb * 32], 32 * sizeof(float));
            auto w2_c = pack_b_matrix(slice.data(), C, 32, true, true);
            all_w2.insert(all_w2.end(), w2_c.begin(), w2_c.end());
        }
        g.d_W2 = upload_vec(all_w2);
    }
    pack_bias(st.at("b2").f.data(), C, true, bf, bh);
    g.d_b2 = upload_vec(bf); g.d_b2_h2 = upload_vec(bh);

    if (C == 128) {
        g.d_Wqk_u4 = upload_vec(pack_n_kb_to_kb_n2_u4(all_wq, H, 4, C / 32));
        g.d_Wv_u4  = upload_vec(pack_n_kb_to_kb_n2_u4(all_wv, H, 4, C / 32));
        g.d_Wp_u4  = upload_vec(pack_nt_to_nt2_u4(all_wp, H, C / 8));
        g.d_W1_u4  = upload_vec(pack_n_kb_to_kb_n2_u4(all_w1, M / 32, 4, C / 32));
        g.d_W2_u4  = upload_vec(pack_nt_to_nt2_u4(all_w2, M / 32, C / 8));
    }

    if (desc.kind == 'e') {
        g.d_Wm = upload_vec(pack_b_matrix(st.at("Wm").f.data(), desc.C_out, 4 * C, true, false));
        pack_bias(st.at("bm").f.data(), desc.C_out, true, bf, bh);
        g.d_bm = upload_vec(bf); g.d_bm_h2 = upload_vec(bh);
    } else if (desc.kind == 'd') {
        // We [4*C, C_low]: pack subpixel-major [4][C/8][C_low/32][32], each subpixel uses row_perm_d2a=true
        const float* We = st.at("We").f.data();
        const float* be = st.at("be").f.data();
        std::vector<uint2> all_we;
        std::vector<float> all_bef;
        std::vector<uint32_t> all_beh;
        for (int k = 0; k < 4; ++k) {
            auto we_k = pack_b_matrix(We + size_t(k) * C * desc.C_low, C, desc.C_low, true, false);
            all_we.insert(all_we.end(), we_k.begin(), we_k.end());
            pack_bias(be + size_t(k) * C, C, true, bf, bh);
            all_bef.insert(all_bef.end(), bf.begin(), bf.end());
            all_beh.insert(all_beh.end(), bh.begin(), bh.end());
        }
        g.d_We = upload_vec(all_we);
        g.d_be = upload_vec(all_bef);
        g.d_be_h2 = upload_vec(all_beh);
    }
    return g;
}

} // namespace bpm
