#pragma once
// Pure-CPU C++20 weight packing helper for Blackwell SM 12.0 Preset M (D3D12 & D3D11 CUBIN).
// Zero CUDA runtime / CUDA header dependencies.

#include "fp8_cpu.h"
#include "model_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpm {

struct alignas(8)  PackU2 { uint32_t x, y; };
struct alignas(16) PackU4 { uint32_t x, y, z, w; };

// Precomputed 2-phase 5-tap output filter weights
struct FastFilterWeights {
    float w_even[5];
    float w_odd[5];
};

inline FastFilterWeights make_fast_filter_weights(bool has_taps, const float taps[5]) {
    FastFilterWeights fw{};
    if (has_taps) {
        float t[5];
        for (int i = 0; i < 5; ++i) t[i] = taps[i];
        float s0 = t[0] + t[1] + t[2] + t[3] + t[4];
        float s1 = t[4] + t[3] + t[2] + t[1] + t[0];
        for (int i = 0; i < 5; ++i) {
            fw.w_even[i] = t[i] / s0;
            fw.w_odd[i]  = t[4 - i] / s1;
        }
    } else {
        auto lanczos = [](double x) -> double {
            double ax = std::fabs(x);
            if (ax < 1e-8) return 1.0;
            if (ax >= 2.0) return 0.0;
            constexpr double PI = 3.14159265358979323846;
            return (std::sin(PI * x) / (PI * x)) * (std::sin(PI * x * 0.5) / (PI * x * 0.5));
        };
        double se = 0.0, so = 0.0;
        for (int k = -2; k <= 2; ++k) {
            double we = lanczos((double(k) - 0.25) / 1.5);
            double wo = lanczos((double(k) + 0.25) / 1.5);
            fw.w_even[k + 2] = float(we); se += we;
            fw.w_odd[k + 2]  = float(wo); so += wo;
        }
        for (int i = 0; i < 5; ++i) {
            fw.w_even[i] /= float(se);
            fw.w_odd[i]  /= float(so);
        }
    }
    return fw;
}

// Bijection between MMA m16n8k32 D-output index (0..31) and A-input k-index (0..31).
inline int d_col_to_a_k(int out_col) {
    int n = out_col >> 3;
    int t = (out_col >> 1) & 3;
    int j = out_col & 1;
    return ((n & 2) << 3) + (t << 2) + ((n & 1) << 1) + j;
}

inline int a_k_to_d_col(int k) {
    int hi16 = (k >> 4) & 1;
    int t = (k >> 2) & 3;
    int lo4 = k & 3;
    int n = (hi16 << 1) | (lo4 >> 1);
    int j = lo4 & 1;
    return (n << 3) | (t << 1) | j;
}

inline std::vector<PackU2> pack_b_matrix(
    const float* W, int M, int K,
    bool row_perm_d2a, bool col_perm_a2d,
    int logical_M = -1, int logical_K = -1)
{
    if (logical_M < 0) logical_M = M;
    if (logical_K < 0) logical_K = K;
    const int NT = M / 8;
    const int KT = K / 32;
    std::vector<PackU2> out(size_t(NT) * KT * 32);

    auto fetch = [&](int r, int c) -> uint8_t {
        int lr = row_perm_d2a ? ((r & ~31) + d_col_to_a_k(r & 31)) : r;
        int lc = col_perm_a2d ? ((c & ~31) + a_k_to_d_col(c & 31)) : c;
        if (lr >= logical_M || lc >= logical_K) return 0;
        return e4m3_encode(double(W[size_t(lr) * logical_K + lc]));
    };

    for (int nt = 0; nt < NT; ++nt) {
        for (int kt = 0; kt < KT; ++kt) {
            PackU2* dst = &out[(size_t(nt) * KT + kt) * 32];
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
                dst[lane] = PackU2{b0, b1};
            }
        }
    }
    return out;
}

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

inline std::vector<PackU2> pack_attn_bias_h2(const float* B, int heads) {
    std::vector<PackU2> out(size_t(heads) * 2 * 32);
    for (int hd = 0; hd < heads; ++hd) {
        const float* bh = &B[hd * 256];
        for (int tile = 0; tile < 2; ++tile) {
            PackU2* dst = &out[(size_t(hd) * 2 + tile) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int c0 = tile * 8 + 2 * t;
                uint32_t r0 = uint32_t(f32_to_f16_bits(bh[g * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[g * 16 + c0 + 1])) << 16);
                uint32_t r1 = uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0 + 1])) << 16);
                dst[lane] = PackU2{r0, r1};
            }
        }
    }
    return out;
}

inline std::vector<PackU4> pack_n_kb_to_kb_n2_u4(const std::vector<PackU2>& src, int groups, int N_tiles, int KB) {
    std::vector<PackU4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const PackU2* sg = src.data() + size_t(g) * N_tiles * KB * 32;
        PackU4* dg = dst.data() + size_t(g) * KB * (N_tiles / 2) * 32;
        for (int kb = 0; kb < KB; ++kb) {
            for (int np = 0; np < N_tiles / 2; ++np) {
                for (int l = 0; l < 32; ++l) {
                    PackU2 a = sg[((2 * np + 0) * KB + kb) * 32 + l];
                    PackU2 b = sg[((2 * np + 1) * KB + kb) * 32 + l];
                    dg[(kb * (N_tiles / 2) + np) * 32 + l] = PackU4{a.x, a.y, b.x, b.y};
                }
            }
        }
    }
    return dst;
}

inline std::vector<PackU4> pack_nt_to_nt2_u4(const std::vector<PackU2>& src, int groups, int NT) {
    std::vector<PackU4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const PackU2* sg = src.data() + size_t(g) * NT * 32;
        PackU4* dg = dst.data() + size_t(g) * (NT / 2) * 32;
        for (int np = 0; np < NT / 2; ++np) {
            for (int l = 0; l < 32; ++l) {
                PackU2 a = sg[(2 * np + 0) * 32 + l];
                PackU2 b = sg[(2 * np + 1) * 32 + l];
                dg[np * 32 + l] = PackU4{a.x, a.y, b.x, b.y};
            }
        }
    }
    return dst;
}

struct PackedSwinOffsets {
    uint64_t gamma1_h2 = 0, gamma2_h2 = 0, B_h2 = 0, bp_h2 = 0, b1_h2 = 0, b2_h2 = 0;
    uint64_t Wm = 0, bm_h2 = 0, We = 0, be_h2 = 0;
    uint64_t Wqk_u4 = 0, Wv_u4 = 0, Wp_u4 = 0, W1_u4 = 0, W2_u4 = 0;
};

struct PackedWeightLayout {
    uint64_t w_enc0_W = 0, w_enc0_b_h2 = 0, w_enc0_T = 0;
    uint64_t w_dec0_W = 0, w_dec0_b_h2 = 0, w_dec0_tab = 0;
    PackedSwinOffsets swin[10]{};
    float sigma1 = 1.0f, sigma2 = 1.0f, post_s = 0.5f;
    FastFilterWeights fwt{};
};

inline void pack_model_weights_blob(const ModelM& m, std::vector<uint8_t>& blob, PackedWeightLayout& out) {
    blob.clear();
    blob.reserve(4 * 1024 * 1024);
    auto append_raw = [&](const void* ptr, size_t bytes) -> uint64_t {
        size_t off = (blob.size() + 255u) & ~size_t(255u);
        blob.resize(off + bytes);
        if (bytes > 0) std::memcpy(blob.data() + off, ptr, bytes);
        return uint64_t(off);
    };
    auto append_vec = [&](const auto& v) -> uint64_t {
        return append_raw(v.data(), v.size() * sizeof(v[0]));
    };
    auto pack_g_h2_u4 = [&](const std::vector<float>& fv) {
        const size_t KB = fv.size() / 32;
        std::vector<PackU4> g_out(KB * 4);
        auto h2 = [&](size_t i) -> uint32_t {
            return uint32_t(f32_to_f16_bits(fv[i])) | (uint32_t(f32_to_f16_bits(fv[i + 1])) << 16);
        };
        for (size_t kb = 0; kb < KB; ++kb) {
            for (size_t t = 0; t < 4; ++t) {
                size_t c0 = kb * 32 + t * 4, c1 = c0 + 16;
                g_out[kb * 4 + t] = PackU4{h2(c0), h2(c0 + 2), h2(c1), h2(c1 + 2)};
            }
        }
        return append_vec(g_out);
    };
    auto pack_bias_h2_u4 = [](const std::vector<uint32_t>& bh) {
        const size_t G = bh.size() / 16;
        std::vector<PackU4> b_out(G * 4);
        for (size_t g = 0; g < G; ++g) {
            for (size_t t = 0; t < 4; ++t) {
                b_out[g * 4 + t] = PackU4{
                    bh[(4 * g + 0) * 4 + t], bh[(4 * g + 1) * 4 + t],
                    bh[(4 * g + 2) * 4 + t], bh[(4 * g + 3) * 4 + t]};
            }
        }
        return b_out;
    };

    // enc0
    {
        const auto& st = m.stages.at("enc0");
        auto enc0_w2 = pack_b_matrix(st.at("W").f.data(), 64, 96, true, false, 64, 80);
        out.w_enc0_W = append_vec(pack_n_kb_to_kb_n2_u4(enc0_w2, 1, 8, 3));
        std::vector<float> bf; std::vector<uint32_t> bh;
        pack_bias(st.at("b").f.data(), 64, true, bf, bh, 64);
        out.w_enc0_b_h2 = append_vec(pack_bias_h2_u4(bh));
        out.w_enc0_T    = append_vec(st.at("T").u);
        out.sigma1 = st.at("sigma1").f[0];
        out.sigma2 = st.at("sigma2").f[0];
    }
    // dec0
    {
        const auto& st = m.stages.at("dec0");
        auto dec0_w2 = pack_b_matrix(st.at("W").f.data(), 72, 64, false, false, 68, 64);
        std::vector<PackU4> dec0_w4(9 * 32);
        for (int nt = 0; nt < 9; ++nt) {
            for (int l = 0; l < 32; ++l) {
                PackU2 a = dec0_w2[(nt * 2 + 0) * 32 + l];
                PackU2 b = dec0_w2[(nt * 2 + 1) * 32 + l];
                dec0_w4[nt * 32 + l] = PackU4{a.x, a.y, b.x, b.y};
            }
        }
        out.w_dec0_W = append_vec(dec0_w4);
        std::vector<float> bf; std::vector<uint32_t> bh;
        pack_bias(st.at("b").f.data(), 72, false, bf, bh, 68);
        out.w_dec0_b_h2 = append_vec(bh);
        const float dec0_S = st.at("S").f[0];
        const float dec0_T = st.at("T").f[0];
        std::vector<uint32_t> tab(8 * 256);
        constexpr float M_HALF_LOG2E = -0.7213475204444817f;
        auto f32_bits = [](float x) -> uint32_t { uint32_t u; std::memcpy(&u, &x, 4); return u; };
        for (int c = 0; c < 256; ++c) {
            double av = e4m3_decode(uint8_t(c));
            float a = std::isnan(av) ? 0.0f : float(av);
            float sg = f16_round_f32(1.0f / (1.0f + std::exp(-a)));
            float sx = dec0_S * sg;
            float sx2 = sx * sx;
            float acode = std::nearbyint(std::fmin(std::fmax(sg, 0.0f), 1.0f) * 255.0f);
            tab[0 * 256 + c] = uint32_t(acode) | (uint32_t(f32_to_f16_bits(sx2)) << 16);
            tab[1 * 256 + c] = f32_bits(sx);
            tab[2 * 256 + c] = f32_bits(float(std::tanh(double(dec0_T * a))));
            float th_half = f16_round_f32(float(std::tanh(double(a * 0.5f))));
            float z = f16_round_f32(0.5f + 0.5f * th_half);
            float th = f16_round_f32(float(std::tanh(double(a))));
            tab[3 * 256 + c] = uint32_t(f32_to_f16_bits(z)) | (uint32_t(f32_to_f16_bits(th)) << 16);
            int k = int(int8_t(uint8_t(c)));
            tab[4 * 256 + c] = f32_bits(float(std::max(double(k) / 127.0, -1.0)));
            tab[5 * 256 + c] = uint32_t(f32_to_f16_bits(sg)) | (uint32_t(f32_to_f16_bits(M_HALF_LOG2E * sx2)) << 16);
            tab[6 * 256 + 2 * c + 0] = tab[1 * 256 + c];
            tab[6 * 256 + 2 * c + 1] = tab[5 * 256 + c];
        }
        out.w_dec0_tab = append_vec(tab);
    }
    // post + filter
    out.post_s = m.stages.at("post").at("s").f[0];
    out.fwt = make_fast_filter_weights(m.has_filter_taps, m.filter_taps);

    // 10 Swin stages
    const auto& descs = swin_stage_descs();
    for (size_t idx = 0; idx < descs.size(); ++idx) {
        const auto& desc = descs[idx];
        const auto& st = m.stages.at(desc.name);
        PackedSwinOffsets& o = out.swin[idx];
        const int C = desc.C, H = desc.heads, M = desc.mlp, D = H * 32;

        o.gamma1_h2 = pack_g_h2_u4(st.at("gamma1").f);
        o.gamma2_h2 = pack_g_h2_u4(st.at("gamma2").f);
        std::vector<PackU2> all_wq, all_wv;
        for (int hd = 0; hd < H; ++hd) {
            auto wq = pack_b_matrix(st.at("Wqk").f.data() + size_t(hd) * 32 * C, 32, C, false, false);
            auto wv = pack_b_matrix(st.at("Wv").f.data()  + size_t(hd) * 32 * C, 32, C, false, false);
            all_wq.insert(all_wq.end(), wq.begin(), wq.end());
            all_wv.insert(all_wv.end(), wv.begin(), wv.end());
        }
        o.B_h2 = append_vec(pack_attn_bias_h2(st.at("B").f.data(), H));

        std::vector<PackU2> all_wp;
        {
            const float* Wp = st.at("Wp").f.data();
            std::vector<float> slice(size_t(C) * 32);
            for (int hd = 0; hd < H; ++hd) {
                for (int r = 0; r < C; ++r)
                    std::memcpy(&slice[r * 32], &Wp[r * D + hd * 32], 32 * sizeof(float));
                auto wp_h = pack_b_matrix(slice.data(), C, 32, true, true);
                all_wp.insert(all_wp.end(), wp_h.begin(), wp_h.end());
            }
        }
        std::vector<float> bf; std::vector<uint32_t> bh;
        pack_bias(st.at("bp").f.data(), C, true, bf, bh);
        o.bp_h2 = append_vec(pack_bias_h2_u4(bh));

        auto all_w1 = pack_b_matrix(st.at("W1").f.data(), M, C, false, false);
        pack_bias(st.at("b1").f.data(), M, false, bf, bh);
        o.b1_h2 = append_vec(pack_bias_h2_u4(bh));

        std::vector<PackU2> all_w2;
        {
            const float* W2 = st.at("W2").f.data();
            std::vector<float> slice(size_t(C) * 32);
            for (int mb = 0; mb < M / 32; ++mb) {
                for (int r = 0; r < C; ++r)
                    std::memcpy(&slice[r * 32], &W2[r * M + mb * 32], 32 * sizeof(float));
                auto w2_c = pack_b_matrix(slice.data(), C, 32, true, true);
                all_w2.insert(all_w2.end(), w2_c.begin(), w2_c.end());
            }
        }
        pack_bias(st.at("b2").f.data(), C, true, bf, bh);
        o.b2_h2 = append_vec(pack_bias_h2_u4(bh));

        if (C == 64 || C == 96 || C == 128) {
            o.Wqk_u4 = append_vec(pack_n_kb_to_kb_n2_u4(all_wq, H, 4, C / 32));
            o.Wv_u4  = append_vec(pack_n_kb_to_kb_n2_u4(all_wv, H, 4, C / 32));
            o.Wp_u4  = append_vec(pack_nt_to_nt2_u4(all_wp, H, C / 8));
            o.W1_u4  = append_vec(pack_n_kb_to_kb_n2_u4(all_w1, M / 32, 4, C / 32));
            o.W2_u4  = append_vec(pack_nt_to_nt2_u4(all_w2, M / 32, C / 8));
        }

        if (desc.kind == 'e') {
            auto wm_w2 = pack_b_matrix(st.at("Wm").f.data(), desc.C_out, 4 * C, true, false);
            o.Wm = append_vec(pack_n_kb_to_kb_n2_u4(wm_w2, 1, desc.C_out / 8, (4 * C) / 32));
            pack_bias(st.at("bm").f.data(), desc.C_out, true, bf, bh);
            o.bm_h2 = append_vec(pack_bias_h2_u4(bh));
        } else if (desc.kind == 'd') {
            const float* We = st.at("We").f.data();
            const float* be = st.at("be").f.data();
            std::vector<PackU2> all_we;
            std::vector<PackU4> all_beh;
            for (int k = 0; k < 4; ++k) {
                auto we_k = pack_b_matrix(We + size_t(k) * C * desc.C_low, C, desc.C_low, true, false);
                all_we.insert(all_we.end(), we_k.begin(), we_k.end());
                pack_bias(be + size_t(k) * C, C, true, bf, bh);
                auto beh_u4 = pack_bias_h2_u4(bh);
                all_beh.insert(all_beh.end(), beh_u4.begin(), beh_u4.end());
            }
            o.We = append_vec(pack_n_kb_to_kb_n2_u4(all_we, 4, C / 8, desc.C_low / 32));
            o.be_h2 = append_vec(all_beh);
        }
    }

    size_t blob_sz = (blob.size() + 255u) & ~size_t(255u);
    blob.resize(blob_sz);
}

} // namespace bpm
