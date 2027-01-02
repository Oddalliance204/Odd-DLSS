#pragma once
// Pure-C++17 (zero CUDA dependency) offline weight packer for Blackwell SM 12.0
// DLSS 4.5 Preset L NVAPI D3D12 & D3D11 CUBIN pipelines.
#include "fp8_cpu.h"
#include "model_loader_l.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpl {

struct CpuU2 { uint32_t x, y; };
struct CpuU4 { uint32_t x, y, z, w; };

struct FastFilterWeightsL {
    float w_even[5];
    float w_odd[5];
};

inline FastFilterWeightsL make_fast_filter_weights_l(bool has_taps, const float taps[5]) {
    static constexpr float kAnalyticEven[5] = {
        -0.06808949f, 0.12925824f, 0.63051963f, 0.39109358f, -0.08278196f
    };
    const float* src = has_taps ? taps : kAnalyticEven;
    FastFilterWeightsL f{};
    for (int i = 0; i < 5; ++i) {
        f.w_even[i] = src[i];
        f.w_odd[i]  = src[4 - i];
    }
    return f;
}

struct PackedSwinOffsetsL {
    uint64_t gamma1_h2 = 0, gamma2_h2 = 0, B_h2 = 0, bp_h2 = 0, b1_h2 = 0, b2_h2 = 0;
    uint64_t Wm = 0, bm_h2 = 0, We = 0, be_h2 = 0;
    uint64_t Wqk_u4 = 0, Wv_u4 = 0, Wp_u4 = 0, W1_u4 = 0, W2_u4 = 0;
};

struct PackedWeightLayoutL {
    // enc0 stem + T_tab + enc0_swin(C=32) + merge0(32->64)
    uint64_t stem1_W_u4 = 0, stem1_b_u4 = 0;
    uint64_t stem2_W_u4 = 0, stem2_b_u4 = 0;
    uint64_t enc0_T = 0;
    PackedSwinOffsetsL swin_enc0{};

    // 10 middle Swin stages: enc1, enc2, b0..b5, dec2, dec1
    PackedSwinOffsetsL swin_mid[10]{};

    // dec0: expand0(64->32) + dec0_swin(C=32)
    PackedSwinOffsetsL swin_dec0{};

    float sigma1 = 5.13770294f, sigma2 = 0.08225896f;
    float dec0_S = 8.0f, dec0_T = 0.097860f;
    float post_s = 2.979623f;
    FastFilterWeightsL fwt{};
};

namespace detail_pack_l {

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

inline std::vector<CpuU2> pack_b_matrix(
    const float* W, int M, int K,
    bool row_perm_d2a, bool col_perm_a2d,
    int logical_M = -1, int logical_K = -1)
{
    if (logical_M < 0) logical_M = M;
    if (logical_K < 0) logical_K = K;
    const int NT = M / 8;
    const int KT = K / 32;
    std::vector<CpuU2> out(size_t(NT) * KT * 32);

    auto fetch = [&](int r, int c) -> uint8_t {
        int lr = row_perm_d2a ? ((r & ~31) + d_col_to_a_k(r & 31)) : r;
        int lc = col_perm_a2d ? ((c & ~31) + a_k_to_d_col(c & 31)) : c;
        if (lr >= logical_M || lc >= logical_K) return 0;
        return e4m3_encode(double(W[size_t(lr) * logical_K + lc]));
    };

    for (int nt = 0; nt < NT; ++nt) {
        for (int kt = 0; kt < KT; ++kt) {
            CpuU2* dst = &out[(size_t(nt) * KT + kt) * 32];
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
                dst[lane] = CpuU2{b0, b1};
            }
        }
    }
    return out;
}

inline std::vector<uint32_t> pack_bias_h2(const float* b, int M, bool row_perm_d2a, int logical_M = -1) {
    if (logical_M < 0) logical_M = M;
    std::vector<float> f32(M);
    for (int r = 0; r < M; ++r) {
        int lr = row_perm_d2a ? ((r & ~31) + d_col_to_a_k(r & 31)) : r;
        f32[r] = (lr < logical_M) ? b[lr] : 0.0f;
    }
    std::vector<uint32_t> h2(M / 2);
    for (int i = 0; i < M / 2; ++i) {
        h2[i] = uint32_t(f32_to_f16_bits(f32[2 * i])) | (uint32_t(f32_to_f16_bits(f32[2 * i + 1])) << 16);
    }
    return h2;
}

inline std::vector<CpuU2> pack_attn_bias_h2(const float* B, int heads) {
    std::vector<CpuU2> out(size_t(heads) * 2 * 32);
    for (int hd = 0; hd < heads; ++hd) {
        const float* bh = &B[hd * 256];
        for (int tile = 0; tile < 2; ++tile) {
            CpuU2* dst = &out[(size_t(hd) * 2 + tile) * 32];
            for (int lane = 0; lane < 32; ++lane) {
                int g = lane >> 2;
                int t = lane & 3;
                int c0 = tile * 8 + 2 * t;
                uint32_t r0 = uint32_t(f32_to_f16_bits(bh[g * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[g * 16 + c0 + 1])) << 16);
                uint32_t r1 = uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0]))
                            | (uint32_t(f32_to_f16_bits(bh[(g + 8) * 16 + c0 + 1])) << 16);
                dst[lane] = CpuU2{r0, r1};
            }
        }
    }
    return out;
}

inline std::vector<CpuU4> pack_n_kb_to_kb_n2_u4(const std::vector<CpuU2>& src, int groups, int N_tiles, int KB) {
    std::vector<CpuU4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const CpuU2* sg = src.data() + size_t(g) * N_tiles * KB * 32;
        CpuU4* dg = dst.data() + size_t(g) * KB * (N_tiles / 2) * 32;
        for (int kb = 0; kb < KB; ++kb) {
            for (int np = 0; np < N_tiles / 2; ++np) {
                for (int l = 0; l < 32; ++l) {
                    CpuU2 a = sg[((2 * np + 0) * KB + kb) * 32 + l];
                    CpuU2 b = sg[((2 * np + 1) * KB + kb) * 32 + l];
                    dg[(kb * (N_tiles / 2) + np) * 32 + l] = CpuU4{a.x, a.y, b.x, b.y};
                }
            }
        }
    }
    return dst;
}

inline std::vector<CpuU4> pack_nt_to_nt2_u4(const std::vector<CpuU2>& src, int groups, int NT) {
    std::vector<CpuU4> dst(src.size() / 2);
    for (int g = 0; g < groups; ++g) {
        const CpuU2* sg = src.data() + size_t(g) * NT * 32;
        CpuU4* dg = dst.data() + size_t(g) * (NT / 2) * 32;
        for (int np = 0; np < NT / 2; ++np) {
            for (int l = 0; l < 32; ++l) {
                CpuU2 a = sg[(2 * np + 0) * 32 + l];
                CpuU2 b = sg[(2 * np + 1) * 32 + l];
                dg[np * 32 + l] = CpuU4{a.x, a.y, b.x, b.y};
            }
        }
    }
    return dst;
}

inline std::vector<CpuU4> pack_bias_h2_u4(const std::vector<uint32_t>& bh) {
    const size_t G = bh.size() / 16;
    std::vector<CpuU4> out(G * 4);
    for (size_t g = 0; g < G; ++g) {
        for (size_t t = 0; t < 4; ++t) {
            out[g * 4 + t] = CpuU4{
                bh[(4 * g + 0) * 4 + t], bh[(4 * g + 1) * 4 + t],
                bh[(4 * g + 2) * 4 + t], bh[(4 * g + 3) * 4 + t]};
        }
    }
    return out;
}

} // namespace detail_pack_l

inline void pack_model_l_weights_blob(const ModelL& m, std::vector<uint8_t>& blob, PackedWeightLayoutL& out) {
    using namespace detail_pack_l;
    blob.clear();
    blob.reserve(6 * 1024 * 1024);

    auto append_raw = [&](const void* ptr, size_t bytes) -> uint64_t {
        size_t off = (blob.size() + 255u) & ~size_t(255u);
        blob.resize(off + bytes);
        if (bytes > 0) std::memcpy(blob.data() + off, ptr, bytes);
        return uint64_t(off);
    };
    auto append_vec = [&](const auto& v) -> uint64_t {
        return append_raw(v.data(), v.size() * sizeof(v[0]));
    };
    auto pack_g_h2_u4 = [&](const std::vector<float>& fv) -> uint64_t {
        const size_t KB = fv.size() / 32;
        std::vector<CpuU4> u4(KB * 4);
        auto h2 = [&](size_t i) -> uint32_t {
            return uint32_t(f32_to_f16_bits(fv[i])) | (uint32_t(f32_to_f16_bits(fv[i + 1])) << 16);
        };
        for (size_t kb = 0; kb < KB; ++kb) {
            for (size_t t = 0; t < 4; ++t) {
                size_t c0 = kb * 32 + t * 4, c1 = c0 + 16;
                u4[kb * 4 + t] = CpuU4{h2(c0), h2(c0 + 2), h2(c1), h2(c1 + 2)};
            }
        }
        return append_vec(u4);
    };

    auto pack_swin_stage = [&](const SwinStageDesc& desc, const std::map<std::string, Tensor>& st, PackedSwinOffsetsL& o) {
        const int C = desc.C, H = desc.heads, M = desc.mlp, D = H * 32;

        const auto& g1 = st.at("gamma1").f;
        const auto& g2 = st.at("gamma2").f;
        o.gamma1_h2 = pack_g_h2_u4(g1);
        o.gamma2_h2 = pack_g_h2_u4(g2);

        // Pack raw FP8 Wqk & Wv (runtime FP16 gamma1 applied in Swin RMSNorm1 for temporal stability!)
        std::vector<CpuU2> all_wq, all_wv;
        for (int hd = 0; hd < H; ++hd) {
            const float* wq_src = st.at("Wqk").f.data() + size_t(hd) * 32 * C;
            const float* wv_src = st.at("Wv").f.data()  + size_t(hd) * 32 * C;
            auto wq = pack_b_matrix(wq_src, 32, C, false, false);
            auto wv = pack_b_matrix(wv_src, 32, C, false, false);
            all_wq.insert(all_wq.end(), wq.begin(), wq.end());
            all_wv.insert(all_wv.end(), wv.begin(), wv.end());
        }
        o.B_h2 = append_vec(pack_attn_bias_h2(st.at("B").f.data(), H));

        std::vector<CpuU2> all_wp;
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
        o.bp_h2 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("bp").f.data(), C, true)));

        // Pack raw FP8 W1 (runtime FP16 gamma2 applied in Swin RMSNorm2 for temporal stability!)
        auto all_w1 = pack_b_matrix(st.at("W1").f.data(), M, C, false, false);
        o.b1_h2 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("b1").f.data(), M, false)));

        std::vector<CpuU2> all_w2;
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
        o.b2_h2 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("b2").f.data(), C, true)));

        o.Wqk_u4 = append_vec(pack_n_kb_to_kb_n2_u4(all_wq, H, 4, C / 32));
        o.Wv_u4  = append_vec(pack_n_kb_to_kb_n2_u4(all_wv, H, 4, C / 32));
        o.Wp_u4  = append_vec(pack_nt_to_nt2_u4(all_wp, H, C / 8));
        o.W1_u4  = append_vec(pack_n_kb_to_kb_n2_u4(all_w1, M / 32, 4, C / 32));
        o.W2_u4  = append_vec(pack_nt_to_nt2_u4(all_w2, M / 32, C / 8));

        if (desc.kind == 'e') {
            auto wm_w2 = pack_b_matrix(st.at("Wm").f.data(), desc.C_out, 4 * C, true, false);
            o.Wm = append_vec(pack_n_kb_to_kb_n2_u4(wm_w2, 1, desc.C_out / 8, (4 * C) / 32));
            o.bm_h2 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("bm").f.data(), desc.C_out, true)));
        } else if (desc.kind == 'd') {
            const float* We = st.at("We").f.data();
            const float* be = st.at("be").f.data();
            std::vector<CpuU2> all_we;
            std::vector<CpuU4> all_beh;
            for (int k = 0; k < 4; ++k) {
                auto we_k = pack_b_matrix(We + size_t(k) * C * desc.C_low, C, desc.C_low, true, false);
                all_we.insert(all_we.end(), we_k.begin(), we_k.end());
                auto beh_u4 = pack_bias_h2_u4(pack_bias_h2(be + size_t(k) * C, C, true));
                all_beh.insert(all_beh.end(), beh_u4.begin(), beh_u4.end());
            }
            o.We = append_vec(pack_n_kb_to_kb_n2_u4(all_we, 4, C / 8, desc.C_low / 32));
            o.be_h2 = append_vec(all_beh);
        }
    };

    // 1. enc0 stem1 (20->32), stem2 (32->32), T_tab, and enc0_swin(C=32) + merge0(32->64)
    {
        const auto& st = m.stages.at("enc0");
        auto s1_w2 = pack_b_matrix(st.at("stem1_W").f.data(), 32, 32, false, false, 32, 20);
        out.stem1_W_u4 = append_vec(pack_n_kb_to_kb_n2_u4(s1_w2, 1, 4, 1));
        out.stem1_b_u4 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("stem1_b").f.data(), 32, false, 32)));

        auto s2_w2 = pack_b_matrix(st.at("stem2_W").f.data(), 32, 32, true, true, 32, 32);
        out.stem2_W_u4 = append_vec(pack_n_kb_to_kb_n2_u4(s2_w2, 1, 4, 1));
        out.stem2_b_u4 = append_vec(pack_bias_h2_u4(pack_bias_h2(st.at("stem2_b").f.data(), 32, true, 32)));

        out.enc0_T = append_vec(st.at("T").u);
        out.sigma1 = st.at("sigma1").f[0];
        out.sigma2 = st.at("sigma2").f[0];

        pack_swin_stage(swin_enc0_desc(), st, out.swin_enc0);
    }

    // 2. 10 middle Swin stages
    {
        const auto& descs = swin_mid_descs();
        for (size_t i = 0; i < descs.size(); ++i) {
            pack_swin_stage(descs[i], m.stages.at(descs[i].name), out.swin_mid[i]);
        }
    }

    // 3. dec0 (expand0 64->32 + dec0_swin C=32 + S, T)
    {
        const auto& st = m.stages.at("dec0");
        out.dec0_S = st.at("S").f[0];
        out.dec0_T = st.at("T").f[0];
        pack_swin_stage(swin_dec0_desc(), st, out.swin_dec0);
    }

    // 4. post + filter
    out.post_s = m.stages.at("post").at("s").f[0];
    out.fwt = make_fast_filter_weights_l(m.has_filter_taps, m.filter_taps);

    size_t blob_sz = (blob.size() + 255u) & ~size_t(255u);
    blob.resize(blob_sz);
}

} // namespace bpl
