#pragma once
// Offline weight packer for Blackwell SM 12.0 Model K (mma.sync.aligned.m16n8k16 FP16).
// Packs all 11 stages + 8 filter-shape tables into a single 256-byte-aligned GPU blob.

#include "k_model_loader.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace bpk {

struct KStageWeightOffsets {
    uint64_t g1 = 0, g2 = 0;
    uint64_t qkv = 0, mix = 0;
    uint64_t wo = 0, bo = 0;
    uint64_t w1 = 0, b1 = 0;
    uint64_t w2 = 0, b2 = 0;
    uint64_t wa = 0, ba = 0;
    uint64_t wz = 0, bz = 0;
};

struct KPackedWeightLayout {
    KStageWeightOffsets st[11];
    uint64_t filter_tables[8] = {};
    int window_offsets[8][2] = {};
};

// Pack row-major W[N_logical, K_logical] into [N_pad/16][K_pad/16][32 lanes] of uint4
// for SM 12.0 mma.sync.aligned.m16n8k16.row.col (2 adjacent N=8 sub-tiles per uint4!).
// Order: kn_order=false -> [nt][kt][lane]; kn_order=true -> [kt][nt][lane].
inline std::vector<uint32_t> pack_mat_f16_u4(
    const float* W, int N_logical, int K_logical,
    bool kn_order = false, int N_pad = -1, int K_pad = -1)
{
    if (N_pad < 0) N_pad = ((N_logical + 15) / 16) * 16;
    if (K_pad < 0) K_pad = ((K_logical + 15) / 16) * 16;
    const int NT = N_pad / 16;
    const int KT = K_pad / 16;
    std::vector<uint32_t> out(size_t(NT) * KT * 32 * 4, 0u);

    auto fetch16 = [&](int r, int c) -> uint16_t {
        if (r >= N_logical || c >= K_logical) return 0u;
        return f32_to_f16_rn(W[size_t(r) * K_logical + c]);
    };

    for (int nt = 0; nt < NT; ++nt) {
        for (int kt = 0; kt < KT; ++kt) {
            size_t tile_idx = kn_order ? (size_t(kt) * NT + nt) : (size_t(nt) * KT + kt);
            uint32_t* dst = out.data() + tile_idx * 32 * 4;
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int r0 = 16 * nt + g;
                int r1 = 16 * nt + 8 + g;
                int k0 = 16 * kt + 2 * t;
                int k1 = k0 + 8;
                uint32_t b00 = uint32_t(fetch16(r0, k0)) | (uint32_t(fetch16(r0, k0 + 1)) << 16);
                uint32_t b01 = uint32_t(fetch16(r0, k1)) | (uint32_t(fetch16(r0, k1 + 1)) << 16);
                uint32_t b10 = uint32_t(fetch16(r1, k0)) | (uint32_t(fetch16(r1, k0 + 1)) << 16);
                uint32_t b11 = uint32_t(fetch16(r1, k1)) | (uint32_t(fetch16(r1, k1 + 1)) << 16);
                dst[lane * 4 + 0] = b00;
                dst[lane * 4 + 1] = b01;
                dst[lane * 4 + 2] = b10;
                dst[lane * 4 + 3] = b11;
            }
        }
    }
    return out;
}

// Round FP32 to FP8 E4M3FN (saturate finite to +-448.0, RNE)
inline uint8_t f32_to_e4m3_rn(float x) {
    if (std::isnan(x)) return 0u;
    uint8_t sign = (x < 0.0f) ? 0x80u : 0u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return sign | 0x7Eu; // +-448.0 (max finite E4M3FN)
    if (ax == 0.0f) return sign;
    uint32_t u = 0;
    std::memcpy(&u, &ax, 4);
    int exp = int((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x7FFFFFu;
    int e4 = exp + 7;
    if (e4 <= 0) {
        // Subnormal: value = m3 * 2^-9, shift full 24-bit significand right by (21 - e4)
        int shift = 21 - e4;
        if (shift >= 25) return sign;
        uint32_t sig = mant | 0x800000u;
        uint32_t m3 = sig >> shift;
        uint32_t rem = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m3 & 1u))) m3++;
        if (m3 >= 8u) return sign | 0x08u; // promoted to smallest normal (e4=1, m3=0)
        return uint8_t(sign | m3);
    }
    // Normal: keep top 3 mantissa bits (shift right by 20 with RNE)
    uint32_t m3 = mant >> 20;
    uint32_t rem = mant & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        m3++;
        if (m3 == 8u) { m3 = 0u; e4++; }
    }
    if (e4 >= 15 && m3 >= 7u) return sign | 0x7Eu; // saturate before NaN (0x7F)
    return uint8_t(sign | (uint32_t(e4) << 3) | m3);
}

// Pack row-major W[N_logical, K_logical] into [N_pad/16][K_pad/32][32 lanes] of uint4
// for SM 12.0 mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 with zero-shuffle perm16 K-order!
inline std::vector<uint32_t> pack_mat_e4m3_u4(
    const float* W, int N_logical, int K_logical,
    bool kn_order = false, int N_pad = -1, int K_pad = -1)
{
    if (N_pad < 0) N_pad = ((N_logical + 15) / 16) * 16;
    if (K_pad < 0) K_pad = ((K_logical + 31) / 32) * 32;
    const int NT = N_pad / 16;
    const int KB = K_pad / 32;
    std::vector<uint32_t> out(size_t(NT) * KB * 32 * 4, 0u);

    auto fetch8 = [&](int r, int c) -> uint8_t {
        if (r >= N_logical || c >= K_logical) return 0u;
        return f32_to_e4m3_rn(W[size_t(r) * K_logical + c]);
    };
    auto pack4 = [&](int r, int kbase, int t) -> uint32_t {
        uint8_t b0 = fetch8(r, kbase + 2 * t + 0);
        uint8_t b1 = fetch8(r, kbase + 2 * t + 1);
        uint8_t b2 = fetch8(r, kbase + 8 + 2 * t + 0);
        uint8_t b3 = fetch8(r, kbase + 8 + 2 * t + 1);
        return uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
    };

    for (int nt = 0; nt < NT; ++nt) {
        for (int kb = 0; kb < KB; ++kb) {
            size_t tile_idx = kn_order ? (size_t(kb) * NT + nt) : (size_t(nt) * KB + kb);
            uint32_t* dst = out.data() + tile_idx * 32 * 4;
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int r0 = 16 * nt + g;
                int r1 = 16 * nt + 8 + g;
                int k0 = 32 * kb;
                dst[lane * 4 + 0] = pack4(r0, k0,      t);
                dst[lane * 4 + 1] = pack4(r0, k0 + 16, t);
                dst[lane * 4 + 2] = pack4(r1, k0,      t);
                dst[lane * 4 + 3] = pack4(r1, k0 + 16, t);
            }
        }
    }
    return out;
}

// Pack bias/gamma vector v[N_logical] into uint32_t (half2) [N_pad/2]
inline std::vector<uint32_t> pack_vec_f16_h2(const float* v, int N_logical, int N_pad = -1) {
    if (N_pad < 0) N_pad = ((N_logical + 15) / 16) * 16;
    std::vector<uint32_t> out(size_t(N_pad / 2), 0u);
    auto fetch16 = [&](int i) -> uint16_t {
        return (i < N_logical) ? f32_to_f16_rn(v[i]) : 0u;
    };
    for (int i = 0; i < N_pad / 2; ++i) {
        out[i] = uint32_t(fetch16(2 * i)) | (uint32_t(fetch16(2 * i + 1)) << 16);
    }
    return out;
}

// Pack attention matrix B or M [heads, 64, 64] into [heads][4 warps][4 key_tiles][32 lanes] of uint4:
// (d0, d1, d2, d3) = exact A-operand / D-accumulator layout for 16x16 tile!
inline std::vector<uint32_t> pack_mix64_f16_u4(const float* M, int heads) {
    std::vector<uint32_t> out(size_t(heads) * 4 * 4 * 32 * 4, 0u);
    for (int h = 0; h < heads; ++h) {
        const float* mh = M + size_t(h) * 64 * 64;
        for (int w = 0; w < 4; ++w) {
            for (int st = 0; st < 4; ++st) {
                uint32_t* dst = out.data() + ((size_t(h) * 16 + size_t(w) * 4 + st) * 32) * 4;
                for (int lane = 0; lane < 32; ++lane) {
                    int g = lane >> 2;
                    int t = lane & 3;
                    int q0 = 16 * w + g;
                    int q1 = 16 * w + g + 8;
                    int k0 = 16 * st + 2 * t;
                    int k1 = k0 + 8;
                    auto f16 = [&](int q, int k) { return f32_to_f16_rn(mh[q * 64 + k]); };
                    dst[lane * 4 + 0] = uint32_t(f16(q0, k0)) | (uint32_t(f16(q0, k0 + 1)) << 16);
                    dst[lane * 4 + 1] = uint32_t(f16(q1, k0)) | (uint32_t(f16(q1, k0 + 1)) << 16);
                    dst[lane * 4 + 2] = uint32_t(f16(q0, k1)) | (uint32_t(f16(q0, k1 + 1)) << 16);
                    dst[lane * 4 + 3] = uint32_t(f16(q1, k1)) | (uint32_t(f16(q1, k1 + 1)) << 16);
                }
            }
        }
    }
    return out;
}

// Pack [H, 64, 64] fixed mixing matrix M into perm16 FP8 E4M3 uint4 tiles [H][4 warps][2 kb][32 lanes]
// Scaled by 8.0f to preserve tiny weights in E4M3 normal range (kernel multiplies Z by 0.125f).
inline std::vector<uint32_t> pack_mix64_e4m3_u4(const float* M, int H, float scale = 8.0f) {
    std::vector<uint32_t> out(size_t(H) * 4 * 2 * 32 * 4, 0u);
    auto pack4 = [](uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) -> uint32_t {
        return uint32_t(b0) | (uint32_t(b1) << 8) | (uint32_t(b2) << 16) | (uint32_t(b3) << 24);
    };
    for (int h = 0; h < H; ++h) {
        const float* mh = M + size_t(h) * 64 * 64;
        for (int w = 0; w < 4; ++w) {
            for (int kb = 0; kb < 2; ++kb) {
                uint32_t* dst = out.data() + ((size_t(h) * 8 + size_t(w) * 2 + kb) * 32) * 4;
                int k_base = 32 * kb;
                for (int lane = 0; lane < 32; ++lane) {
                    int g = lane >> 2;
                    int t = lane & 3;
                    int q0 = 16 * w + g;
                    int q1 = 16 * w + g + 8;
                    auto e8 = [&](int q, int k) -> uint8_t { return f32_to_e4m3_rn(mh[q * 64 + k] * scale); };
                    int ka = k_base + 2 * t;
                    int kc = k_base + 16 + 2 * t;
                    dst[lane * 4 + 0] = pack4(e8(q0, ka), e8(q0, ka + 1), e8(q0, ka + 8), e8(q0, ka + 9));
                    dst[lane * 4 + 1] = pack4(e8(q1, ka), e8(q1, ka + 1), e8(q1, ka + 8), e8(q1, ka + 9));
                    dst[lane * 4 + 2] = pack4(e8(q0, kc), e8(q0, kc + 1), e8(q0, kc + 8), e8(q0, kc + 9));
                    dst[lane * 4 + 3] = pack4(e8(q1, kc), e8(q1, kc + 1), e8(q1, kc + 8), e8(q1, kc + 9));
                }
            }
        }
    }
    return out;
}

inline void pack_model_k_blob(const ModelK& m, std::vector<uint8_t>& blob, KPackedWeightLayout& layout,
                              bool use_fp8 = false, bool apply_fp8_heuristics = true) {
    blob.clear();
    blob.reserve(6 * 1024 * 1024);
    std::memcpy(layout.window_offsets, m.window_offsets, sizeof(layout.window_offsets));

    auto append = [&](const void* data, size_t bytes) -> uint64_t {
        size_t off = (blob.size() + 255u) & ~size_t(255u);
        blob.resize(off + bytes, 0);
        if (bytes > 0) std::memcpy(blob.data() + off, data, bytes);
        return uint64_t(off);
    };
    auto append_u32 = [&](const std::vector<uint32_t>& v) -> uint64_t {
        return append(v.data(), v.size() * sizeof(uint32_t));
    };
    auto pack_w = [&](const float* W, int N, int K, bool kn_order = false) -> std::vector<uint32_t> {
        return use_fp8 ? pack_mat_e4m3_u4(W, N, K, kn_order) : pack_mat_f16_u4(W, N, K, kn_order);
    };

    const auto& descs = k_stage_descs();
    for (int i = 0; i < 11; ++i) {
        const auto& d = descs[i];
        auto& o = layout.st[i];
        const int C = d.C, H = d.heads, D = 32 * H, HID = 4 * C;

        o.g1 = append_u32(pack_vec_f16_h2(m.at(d.name, "g1").f.data(), C));

        // Exact zero-cost per-channel SmoothQuant folding for (g2, W1) when use_fp8:
        // lifts tiny g2 activations (0.05..0.24) out of FP8 E4M3 subnormals with 0 runtime cost!
        std::vector<float> g2_adj = m.at(d.name, "g2").f;
        std::vector<float> W1_adj = m.at(d.name, "W1").f;
        if (use_fp8 && apply_fp8_heuristics) {
            for (int c = 0; c < C; ++c) {
                float ag = std::fabs(g2_adj[c]);
                if (ag > 1e-6f && ag < 0.75f) {
                    float wmax = 0.0f;
                    for (int r = 0; r < HID; ++r) wmax = std::max(wmax, std::fabs(W1_adj[size_t(r) * C + c]));
                    float sc = std::min(0.75f / ag, 8.0f);
                    if (wmax > 0.15f) sc = std::min(sc, wmax / 0.15f);
                    else sc = 1.0f;
                    if (sc > 1.0f) {
                        g2_adj[c] *= sc;
                        float inv_sc = 1.0f / sc;
                        for (int r = 0; r < HID; ++r) W1_adj[size_t(r) * C + c] *= inv_sc;
                    }
                }
            }
        }
        o.g2 = append_u32(pack_vec_f16_h2(g2_adj.data(), C));

        // QKV packed per head: softmax -> [Wq_h, Wk_h, Wv_h], fixed -> [Wv_h]
        // Exact zero-cost Q/K scale balancing when use_fp8: lifts tiny Wq out of FP8 subnormals!
        {
            std::vector<uint32_t> qkv_all;
            const auto& Wv = m.at(d.name, "Wv").f;
            const auto* Wq = d.fixed ? nullptr : &m.at(d.name, "Wq").f;
            const auto* Wk = d.fixed ? nullptr : &m.at(d.name, "Wk").f;
            for (int h = 0; h < H; ++h) {
                if (!d.fixed) {
                    if (use_fp8 && apply_fp8_heuristics) {
                        const float* wq_h = Wq->data() + size_t(h) * 32 * C;
                        const float* wk_h = Wk->data() + size_t(h) * 32 * C;
                        float mq = 0.0f, mk = 0.0f;
                        for (size_t k = 0; k < size_t(32) * C; ++k) {
                            mq = std::max(mq, std::fabs(wq_h[k]));
                            mk = std::max(mk, std::fabs(wk_h[k]));
                        }
                        float sqk = (mq > 1e-6f && mk > mq) ? std::min(std::sqrt(mk / mq), 2.5f) : 1.0f;
                        std::vector<float> wq_s(size_t(32) * C), wk_s(size_t(32) * C);
                        float isqk = 1.0f / sqk;
                        for (size_t k = 0; k < size_t(32) * C; ++k) {
                            wq_s[k] = wq_h[k] * sqk;
                            wk_s[k] = wk_h[k] * isqk;
                        }
                        auto pq = pack_w(wq_s.data(), 32, C);
                        auto pk = pack_w(wk_s.data(), 32, C);
                        qkv_all.insert(qkv_all.end(), pq.begin(), pq.end());
                        qkv_all.insert(qkv_all.end(), pk.begin(), pk.end());
                    } else {
                        auto pq = pack_w(Wq->data() + size_t(h) * 32 * C, 32, C);
                        auto pk = pack_w(Wk->data() + size_t(h) * 32 * C, 32, C);
                        qkv_all.insert(qkv_all.end(), pq.begin(), pq.end());
                        qkv_all.insert(qkv_all.end(), pk.begin(), pk.end());
                    }
                }
                auto pv = pack_w(Wv.data() + size_t(h) * 32 * C, 32, C);
                qkv_all.insert(qkv_all.end(), pv.begin(), pv.end());
            }
            o.qkv = append_u32(qkv_all);
        }

        o.mix = append_u32((use_fp8 && d.fixed) ? pack_mix64_e4m3_u4(m.at(d.name, "M").f.data(), H, 64.0f)
                                                : pack_mix64_f16_u4(m.at(d.name, d.fixed ? "M" : "B").f.data(), H));

        // Wo packed head-major (kn_order=true)
        o.wo = append_u32(pack_w(m.at(d.name, "Wo").f.data(), C, D, /*kn_order=*/true));
        o.bo = append_u32(pack_vec_f16_h2(m.at(d.name, "bo").f.data(), C));

        // W1 [HID, C] in nk order, W2 [C, HID] in kn order
        o.w1 = append_u32(pack_w(W1_adj.data(), HID, C, /*kn_order=*/false));
        o.b1 = append_u32(pack_vec_f16_h2(m.at(d.name, "b1").f.data(), HID));
        o.w2 = append_u32(pack_w(m.at(d.name, "W2").f.data(), C, HID, /*kn_order=*/true));
        o.b2 = append_u32(pack_vec_f16_h2(m.at(d.name, "b2").f.data(), C));

        if (d.embed) {
            o.wa = append_u32(pack_mat_f16_u4(m.at(d.name, "We").f.data(), 32, 16));
            o.ba = append_u32(pack_vec_f16_h2(m.at(d.name, "be").f.data(), 32));
        }
        if (d.kind == 'e') {
            o.wz = append_u32(pack_w(m.at(d.name, "Wm").f.data(), d.C_next, 4 * C));
            o.bz = append_u32(pack_vec_f16_h2(m.at(d.name, "bm").f.data(), d.C_next));
        }
        if (d.kind == 'd') {
            o.wa = append_u32(pack_w(m.at(d.name, "Wx").f.data(), 4 * C, d.C_prev));
            o.ba = append_u32(pack_vec_f16_h2(m.at(d.name, "bx").f.data(), 4 * C));
        }
        if (d.head) {
            o.wz = append_u32(pack_mat_f16_u4(m.at(d.name, "Wh").f.data(), 40, 32, false, 48, 32));
            o.bz = append_u32(pack_vec_f16_h2(m.at(d.name, "bh").f.data(), 40, 48));
        }
    }

    // Build and append all 8 levels of spec 43 filter-shape tables ([2048][8] FP16 = 32 KB each)
    std::vector<uint16_t> tbl(2048 * 8);
    for (int lv = 0; lv < 8; ++lv) {
        k_build_filter_table(lv, tbl.data(), 1);
        layout.filter_tables[lv] = append(tbl.data(), tbl.size() * sizeof(uint16_t));
    }
}

} // namespace bpk
