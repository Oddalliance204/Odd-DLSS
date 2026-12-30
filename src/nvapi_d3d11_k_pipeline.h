#pragma once
// Native D3D11 + NVAPI CUBIN Execution Pipeline for Blackwell SM 12.0 Preset K.
// Reuses the exact same SM 12.0 CUBIN shaders and packed weights as D3D12.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include "k_cubin_args.h"
#include "k_pack_sm120.h"
#include "nvapi_k_pipeline.h" // to_srv_format, to_uav_format_and_kind, is_srgb_dxgi

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpk {

// =============================================================================
// 1. Dynamic nvapi64.dll Loader for D3D11 CUBIN + CUDA Texture/Surface Interop
// =============================================================================
class NvapiD3D11CubinApi {
public:
    using NvU32 = uint32_t;
    using NvU64 = uint64_t;
    using NvAPI_Status = int32_t;
    using NVDX_ObjectHandle = void*;

    using PFN_QueryInterface = void* (__cdecl*)(NvU32);
    using PFN_Initialize = NvAPI_Status (__cdecl*)(void);
    using PFN_CreateCubinWithName = NvAPI_Status (__cdecl*)(
        ID3D11Device*, const void*, NvU32, NvU32, NvU32, NvU32, const char*, NVDX_ObjectHandle*);
    using PFN_LaunchCubin = NvAPI_Status (__cdecl*)(
        ID3D11DeviceContext*, NVDX_ObjectHandle, NvU32, NvU32, NvU32,
        const void*, NvU32,
        const NVDX_ObjectHandle*, NvU32,
        const NVDX_ObjectHandle*, NvU32);
    using PFN_DestroyCubin = NvAPI_Status (__cdecl*)(ID3D11Device*, NVDX_ObjectHandle);
    using PFN_GetResHandle = NvAPI_Status (__cdecl*)(ID3D11Device*, ID3D11Resource*, NVDX_ObjectHandle*);
    using PFN_GetResGpuVA  = NvAPI_Status (__cdecl*)(ID3D11Device*, const NVDX_ObjectHandle, NvU64*);
    using PFN_CreateSRV    = NvAPI_Status (__cdecl*)(
        ID3D11Device*, ID3D11Resource*, const D3D11_SHADER_RESOURCE_VIEW_DESC*, ID3D11ShaderResourceView**, NvU32*);
    using PFN_CreateUAV    = NvAPI_Status (__cdecl*)(
        ID3D11Device*, ID3D11Resource*, const D3D11_UNORDERED_ACCESS_VIEW_DESC*, ID3D11UnorderedAccessView**, NvU32*);
    using PFN_CreateSampler = NvAPI_Status (__cdecl*)(
        ID3D11Device*, const D3D11_SAMPLER_DESC*, ID3D11SamplerState**, NvU32*);
    using PFN_GetCudaTex   = NvAPI_Status (__cdecl*)(
        ID3D11Device*, NvU32 srvDriverHandle, NvU32 samplerDriverHandle, NvU32* pCudaTextureHandle);

    PFN_CreateCubinWithName CreateWithName = nullptr;
    PFN_LaunchCubin         Launch         = nullptr;
    PFN_DestroyCubin        Destroy        = nullptr;
    PFN_GetResHandle        GetResHandle   = nullptr;
    PFN_GetResGpuVA         GetResGpuVA    = nullptr;
    PFN_CreateSRV           CreateSRV      = nullptr;
    PFN_CreateUAV           CreateUAV      = nullptr;
    PFN_CreateSampler       CreateSampler  = nullptr;
    PFN_GetCudaTex          GetTex         = nullptr;

    static NvapiD3D11CubinApi& get() {
        static NvapiD3D11CubinApi inst;
        return inst;
    }

    bool available() const { return ready_; }

private:
    bool ready_ = false;

    NvapiD3D11CubinApi() {
        HMODULE nv = GetModuleHandleW(L"nvapi64.dll");
        if (!nv) nv = LoadLibraryW(L"nvapi64.dll");
        if (!nv) return;
        auto qi = reinterpret_cast<PFN_QueryInterface>(GetProcAddress(nv, "nvapi_QueryInterface"));
        if (!qi) return;
        auto NvInit    = reinterpret_cast<PFN_Initialize>(qi(0x0150E828u));
        CreateWithName = reinterpret_cast<PFN_CreateCubinWithName>(qi(0xB672BE19u));
        Launch         = reinterpret_cast<PFN_LaunchCubin>(qi(0x427E236Du));
        Destroy        = reinterpret_cast<PFN_DestroyCubin>(qi(0x01682C86u));
        GetResHandle   = reinterpret_cast<PFN_GetResHandle>(qi(0x09D52986u));
        GetResGpuVA    = reinterpret_cast<PFN_GetResGpuVA>(qi(0x1819B423u));
        CreateSRV      = reinterpret_cast<PFN_CreateSRV>(qi(0x65CB431Eu));
        CreateUAV      = reinterpret_cast<PFN_CreateUAV>(qi(0x74A497A1u));
        CreateSampler  = reinterpret_cast<PFN_CreateSampler>(qi(0x89ECA416u));
        GetTex         = reinterpret_cast<PFN_GetCudaTex>(qi(0x9006FA68u));
        if (!NvInit || !CreateWithName || !Launch || !Destroy || !GetResHandle ||
            !GetResGpuVA || !CreateSRV || !CreateUAV || !CreateSampler || !GetTex) {
            return;
        }
        if (NvInit() != 0) return;
        ready_ = true;
    }
};

// =============================================================================
// 2. Native D3D11 NVAPI CUBIN Pipeline for Model K
// =============================================================================
class NvapiD3D11KPipeline {
public:
    template <typename T> using ComPtr = Microsoft::WRL::ComPtr<T>;
    using NVDX_ObjectHandle = NvapiD3D11CubinApi::NVDX_ObjectHandle;
    using NvU32 = NvapiD3D11CubinApi::NvU32;
    using NvU64 = NvapiD3D11CubinApi::NvU64;

    ~NvapiD3D11KPipeline() { destroy(); }

    bool init(ID3D11Device* dev, const ModelK& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size, bool use_fp8 = false,
              bool use_fast_l_tex = false, bool apply_fp8_heuristics = true, bool fast_mode = false)
    {
        destroy();
        auto& api = NvapiD3D11CubinApi::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;
        use_fp8_ = use_fp8;
        fast_mode_ = fast_mode;
        use_ctap_tex_ = true;
        use_fast_l_tex_ = (!fast_mode && use_fast_l_tex);
        apply_fp8_heuristics_ = apply_fp8_heuristics;

        struct ShaderSpec {
            NVDX_ObjectHandle* dst;
            const char* name;
            uint32_t bx, by, bz;
        };
        const ShaderSpec specs[] = {
            { &sh_clear_,           "bpk_clear_temporal",      16, 16, 1 },
            { &sh_expo_,            "bpk_exposure_fused",     256,  1, 1 },
            { &sh_out_color_,       "bpk_out_color",          256,  1, 1 },
            { &sh_in_tiled_,        "bpk_in_tiled_color",     256,  1, 1 },
            { &sh_in_tiled_hdr_,    "bpk_in_tiled_color_hdr", 256,  1, 1 },
            { &sh_stage_[0],        "bpk_stage_e0",           128,  1, 1 },
            { &sh_stage_[1],        "bpk_stage_e1",           128,  1, 1 },
            { &sh_stage_[2],        "bpk_stage_e2",           128,  1, 1 },
            { &sh_stage_[3],        "bpk_stage_e3",           128,  1, 1 },
            { &sh_stage_[4],        "bpk_stage_e4",           128,  1, 1 },
            { &sh_stage_[5],        "bpk_stage_m",            128,  1, 1 },
            { &sh_stage_[6],        "bpk_stage_d4",           128,  1, 1 },
            { &sh_stage_[7],        "bpk_stage_d3",           128,  1, 1 },
            { &sh_stage_[8],        "bpk_stage_d2",           128,  1, 1 },
            { &sh_stage_[9],        "bpk_stage_d1",           128,  1, 1 },
            { &sh_stage_[10],       "bpk_stage_d0",           128,  1, 1 },
            { &sh_out_pix_,         "bpk_out_pixel_c",        128,  1, 1 },
            { &sh_out_pix_hdr_f16_, "bpk_out_pixel_c_hdr_f16",128,  1, 1 },
        };
        for (const auto& sp : specs) {
            if (api.CreateWithName(dev_, cubin_data, cubin_size, sp.bx, sp.by, sp.bz, sp.name, sp.dst) != 0 || !*sp.dst) {
                destroy();
                return false;
            }
        }
        {
            NVDX_ObjectHandle h_r11 = nullptr;
            if (api.CreateWithName(dev_, cubin_data, cubin_size, 128, 1, 1, "bpk_out_pixel_c_hdr_r11g11b10", &h_r11) == 0 && h_r11) {
                sh_out_pix_hdr_r11_ = h_r11;
            }
        }
        if (fast_mode_) {
            auto load_opt = [&](NVDX_ObjectHandle& dst, const char* nm, uint32_t bx) {
                NVDX_ObjectHandle h = nullptr;
                if (api.CreateWithName(dev_, cubin_data, cubin_size, bx, 1, 1, nm, &h) == 0 && h) dst = h;
            };
            load_opt(sh_in_tiled_hdr_fast_,    "bpk_in_tiled_color_hdr_fast",        256);
            load_opt(sh_out_pix_fast_,         "bpk_out_pixel_c_fast",               128);
            load_opt(sh_out_pix_hdr_f16_fast_, "bpk_out_pixel_c_hdr_f16_fast",       128);
            load_opt(sh_out_pix_hdr_r11_fast_, "bpk_out_pixel_c_hdr_r11g11b10_fast", 128);
            if (!sh_out_pix_hdr_f16_fast_) fast_mode_ = false;
        }

        int sm_cnt = NvapiCubinApi::get().sm_count;
        persist_ctas_ = (sm_cnt >= 12) ? std::min(32, std::max(12, sm_cnt - 2)) : 16;
        for (int i = 0; i < 11; ++i) { stage_g_[i] = 1; sh_stage_w2_[i] = nullptr; }
        if (use_fp8) {
            stage_g_[0] = 2; stage_g_[1] = 2; stage_g_[9] = 2; stage_g_[10] = 2;
            {
                NVDX_ObjectHandle h_pm = nullptr;
                if (api.CreateWithName(dev_, cubin_data, cubin_size, 256, 1, 1, "bpk_stage_persist_e4md4_w2_fp8", &h_pm) == 0 && h_pm) {
                    sh_persist_mid_ = h_pm;
                }
            }
            struct OptSpec { int idx; const char* name; bool always; };
            const OptSpec fp8_opts[] = {
                { 4, "bpk_stage_e4_w2_fp8", false },
                { 5, "bpk_stage_m_w2_fp8",  true  },
                { 6, "bpk_stage_d4_w2_fp8", false },
            };
            for (const auto& op : fp8_opts) {
                NVDX_ObjectHandle h_opt = nullptr;
                if (api.CreateWithName(dev_, cubin_data, cubin_size, 256, 1, 1, op.name, &h_opt) == 0 && h_opt) {
                    if (op.always) {
                        if (sh_stage_[op.idx]) api.Destroy(dev_, sh_stage_[op.idx]);
                        sh_stage_[op.idx] = h_opt;
                    } else {
                        sh_stage_w2_[op.idx] = h_opt;
                    }
                }
            }
        } else {
            struct OptSpec { int idx; const char* name; uint32_t bx; int g; };
            const OptSpec opts[] = {
                { 0,  "bpk_stage_e0_g2", 128, 2 },
                { 1,  "bpk_stage_e1_g2", 128, 2 },
                { 4,  "bpk_stage_e4_w2", 256, 1 },
                { 5,  "bpk_stage_m_w2",  256, 1 },
                { 6,  "bpk_stage_d4_w2", 256, 1 },
                { 9,  "bpk_stage_d1_g2", 128, 2 },
                { 10, "bpk_stage_d0_g2", 128, 2 },
            };
            for (const auto& op : opts) {
                NVDX_ObjectHandle h_opt = nullptr;
                if (api.CreateWithName(dev_, cubin_data, cubin_size, op.bx, 1, 1, op.name, &h_opt) == 0 && h_opt) {
                    if (sh_stage_[op.idx]) api.Destroy(dev_, sh_stage_[op.idx]);
                    sh_stage_[op.idx] = h_opt;
                    stage_g_[op.idx] = op.g;
                }
            }
        }

        if (!pack_and_upload_weights(model, use_fp8)) { destroy(); return false; }

        {
            D3D11_SAMPLER_DESC sd{};
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
            sd.MaxAnisotropy = 1;
            sd.ComparisonFunc = D3D11_COMPARISON_NEVER;
            sd.MinLOD = 0.0f;
            sd.MaxLOD = D3D11_FLOAT32_MAX;
            if (api.CreateSampler(dev_, &sd, &smp_linear_, &smp_linear_drv_) != 0) {
                destroy(); return false;
            }
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
            sd.MaxLOD = 0.0f;
            if (api.CreateSampler(dev_, &sd, &smp_point_, &smp_point_drv_) != 0) {
                destroy(); return false;
            }
        }

        if (!ensure_resolution(rw, rh, ow, oh)) { destroy(); return false; }
        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw_ == rw && rh_ == rh && ow_ == ow && oh_ == oh && act_buf_) return true;
        auto& api = NvapiD3D11CubinApi::get();

        bool need_act_realloc  = (ow_ != ow || oh_ != oh || rw > max_rw_ || rh > max_rh_ || !act_buf_);
        bool need_hist_realloc = (ow_ != ow || oh_ != oh || !tex_Hc_[0].tex || need_act_realloc);
        bool need_ctap_realloc = use_ctap_tex_ && (rw_ != rw || rh_ != rh || !tex_ctap_.tex);
        rw_ = rw; rh_ = rh; ow_ = ow; oh_ = oh;
        if (rw > max_rw_) max_rw_ = rw;
        if (rh > max_rh_) max_rh_ = rh;
        W16_ = ceil16(ow_);
        H16_ = ceil16(oh_);
        k_base_size(ow_, oh_, Bw_, Bh_, 0.5f);

        if (need_act_realloc) {
            auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
            size_t cur = 0;
            auto alloc_off = [&](uint64_t& off, size_t bytes) { off = cur; cur += align256(bytes); };

            auto lv_tok = [&](int lv) -> size_t {
                int w, h; k_level_size(Bw_, Bh_, lv, w, h); return size_t(w) * h;
            };
            const size_t max_rpx = size_t(max_rw_) * max_rh_;
            const size_t l_bytes = size_t(2 * H16_) * (2 * W16_) * 2;

            alloc_off(off_exp_state_, 16);
            alloc_off(off_xs_,        16);
            alloc_off(off_exp_sum_,   16);
            alloc_off(off_exp_cnt_,   16);
            alloc_off(off_ctap_,      max_rpx * 8);
            alloc_off(off_ctapT_,     max_rpx * 2);
            alloc_off(off_mv_dil_,    max_rpx * 4);
            alloc_off(off_L_[0],      l_bytes);
            alloc_off(off_L_[1],      l_bytes);
            alloc_off(off_X0_,        lv_tok(0) * 16 * 2);
            alloc_off(off_S_[0],      lv_tok(0) * 32 * 2);
            alloc_off(off_S_[1],      lv_tok(1) * 64 * 2);
            alloc_off(off_S_[2],      lv_tok(2) * 64 * 2);
            alloc_off(off_S_[3],      lv_tok(3) * 96 * 2);
            alloc_off(off_S_[4],      lv_tok(4) * 128 * 2);
            size_t scratch_sz = std::max(lv_tok(1) * 64 * 2, lv_tok(2) * 96 * 2);
            alloc_off(off_A_,         scratch_sz);
            alloc_off(off_B_,         scratch_sz);
            alloc_off(off_head_pix_,  size_t(2 * Bh_) * (2 * Bw_) * 4);

            act_buf_.Reset();
            h_act_buf_ = nullptr;
            act_base_va_ = 0;
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = UINT(cur);
            bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            if (FAILED(dev_->CreateBuffer(&bd, nullptr, &act_buf_))) return false;
            if (api.GetResHandle(dev_, act_buf_.Get(), &h_act_buf_) != 0 || !h_act_buf_) return false;
            NvU64 va = 0;
            if (api.GetResGpuVA(dev_, h_act_buf_, &va) != 0 || va == 0) return false;
            act_base_va_ = va;
        }

        if (!sync_buf_) {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = 256;
            bd.Usage = D3D11_USAGE_DEFAULT;
            bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
            if (FAILED(dev_->CreateBuffer(&bd, nullptr, &sync_buf_))) return false;
            if (api.GetResHandle(dev_, sync_buf_.Get(), &h_sync_buf_) != 0 || !h_sync_buf_) return false;
            NvU64 va = 0;
            if (api.GetResGpuVA(dev_, h_sync_buf_, &va) != 0 || va == 0) return false;
            sync_va_ = va;
        }

        auto make_uav_tex = [&](TempTex& t, int w, int h, DXGI_FORMAT fmt) -> bool {
            t = TempTex{};
            D3D11_TEXTURE2D_DESC td{};
            td.Width = UINT(w);
            td.Height = UINT(h);
            td.MipLevels = 1;
            td.ArraySize = 1;
            td.Format = fmt;
            td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.tex))) return false;
            if (api.GetResHandle(dev_, t.tex.Get(), &t.h_res) != 0 || !t.h_res) return false;

            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = fmt;
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            NvU32 srv_drv = 0;
            if (api.CreateSRV(dev_, t.tex.Get(), &sd, &t.srv, &srv_drv) != 0) return false;
            if (api.GetTex(dev_, srv_drv, smp_linear_drv_, &t.h_tex) != 0) return false;

            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = fmt;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            if (api.CreateUAV(dev_, t.tex.Get(), &ud, &t.uav, &t.s_uav) != 0) return false;
            return true;
        };

        if (need_ctap_realloc) {
            if (!make_uav_tex(tex_ctap_, rw_, rh_, DXGI_FORMAT_R16G16B16A16_FLOAT)) return false;
        }

        if (need_hist_realloc) {
            if (!make_uav_tex(tex_Hc_[0], W16_, H16_, DXGI_FORMAT_R16G16B16A16_FLOAT)) return false;
            if (!make_uav_tex(tex_Hc_[1], W16_, H16_, DXGI_FORMAT_R16G16B16A16_FLOAT)) return false;
            if (!make_uav_tex(tex_Hh_[0], Bw_,  Bh_,  DXGI_FORMAT_R16G16B16A16_FLOAT)) return false;
            if (!make_uav_tex(tex_Hh_[1], Bw_,  Bh_,  DXGI_FORMAT_R16G16B16A16_FLOAT)) return false;
            if (use_fast_l_tex_) {
                if (!make_uav_tex(tex_L_[0], 2 * W16_, 2 * H16_, DXGI_FORMAT_R16_FLOAT)) return false;
                if (!make_uav_tex(tex_L_[1], 2 * W16_, 2 * H16_, DXGI_FORMAT_R16_FLOAT)) return false;
            }
            uav_out_fallback_.Reset();
            fallback_fmt_ = DXGI_FORMAT_UNKNOWN;
            fallback_w_ = fallback_h_ = 0;

            ping_ = 0;
            needs_clear_ = true;
            first_frame_ = true;
            frame_idx_ = 0;
            persist_sync_gen_ = 0;
            prev_jx_ = 0.0f;
            prev_jy_ = 0.0f;
        }
        return true;
    }

    bool evaluate(
        ID3D11DeviceContext* ctx,
        ID3D11Resource* r_col, ID3D11Resource* r_dep, ID3D11Resource* r_mv, ID3D11Resource* r_out, ID3D11Resource* r_exp,
        UINT col_bx, UINT col_by, UINT dep_bx, UINT dep_by, UINT mv_bx, UINT mv_by, UINT out_bx, UINT out_by,
        int rw, int rh, int ow, int oh, int mv_w, int mv_h,
        float jx, float jy, float mv_sx, float mv_sy, float pre_exp, float exp_scale,
        bool is_hdr, bool mv_low_res, bool mv_jittered, bool depth_inverted, bool auto_exposure, bool reset)
    {
        auto& api = NvapiD3D11CubinApi::get();
        if (!ctx || !r_col || !r_dep || !r_mv || !r_out) return false;

        ComPtr<ID3D11Texture2D> t_col, t_dep, t_mv, t_out, t_exp;
        if (FAILED(r_col->QueryInterface(IID_PPV_ARGS(&t_col)))) return false;
        if (FAILED(r_dep->QueryInterface(IID_PPV_ARGS(&t_dep)))) return false;
        if (FAILED(r_mv->QueryInterface(IID_PPV_ARGS(&t_mv))))   return false;
        if (FAILED(r_out->QueryInterface(IID_PPV_ARGS(&t_out)))) return false;

        D3D11_TEXTURE2D_DESC dc{}, dd{}, dm{}, dout{};
        t_col->GetDesc(&dc);
        t_dep->GetDesc(&dd);
        t_mv->GetDesc(&dm);
        t_out->GetDesc(&dout);

        DXGI_FORMAT out_uav_fmt = DXGI_FORMAT_UNKNOWN;
        int out_fmt_kind = 0;
        bool out_is_srgb = false;
        if (!to_uav_format_and_kind(dout.Format, out_uav_fmt, out_fmt_kind, out_is_srgb)) return false;

        if (!ensure_resolution(rw, rh, ow, oh)) return false;

        FrameViews& fv = view_ring_[view_ring_idx_];
        view_ring_idx_ = (view_ring_idx_ + 1) & 15;
        fv.srv_col.Reset(); fv.srv_dep.Reset(); fv.srv_mv.Reset(); fv.srv_exp.Reset(); fv.uav_out.Reset();
        auto& srv_col = fv.srv_col;
        auto& srv_dep = fv.srv_dep;
        auto& srv_mv  = fv.srv_mv;
        auto& srv_exp = fv.srv_exp;
        auto& uav_out = fv.uav_out;
        NvU32 h_col = 0, h_dep = 0, h_mv = 0, h_exp = 0, s_out = 0;
        NVDX_ObjectHandle hr_col = nullptr, hr_dep = nullptr, hr_mv = nullptr, hr_exp = nullptr, hr_out = nullptr;

        auto make_srv = [&](ID3D11Resource* res, DXGI_FORMAT raw_fmt, ComPtr<ID3D11ShaderResourceView>& out_srv,
                            NvU32& h_tex, NVDX_ObjectHandle& h_res) -> bool {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = to_srv_format(raw_fmt);
            sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            NvU32 srv_drv = 0;
            if (api.CreateSRV(dev_, res, &sd, &out_srv, &srv_drv) != 0) return false;
            if (api.GetTex(dev_, srv_drv, smp_point_drv_, &h_tex) != 0) return false;
            if (api.GetResHandle(dev_, res, &h_res) != 0 || !h_res) return false;
            return true;
        };

        if (!make_srv(r_col, dc.Format, srv_col, h_col, hr_col)) return false;
        if (!make_srv(r_dep, dd.Format, srv_dep, h_dep, hr_dep)) return false;
        if (!make_srv(r_mv,  dm.Format, srv_mv,  h_mv,  hr_mv))  return false;

        bool has_ext_exp = (!auto_exposure && r_exp != nullptr);
        if (has_ext_exp) {
            if (SUCCEEDED(r_exp->QueryInterface(IID_PPV_ARGS(&t_exp)))) {
                D3D11_TEXTURE2D_DESC de{};
                t_exp->GetDesc(&de);
                if (!make_srv(r_exp, de.Format, srv_exp, h_exp, hr_exp)) has_ext_exp = false;
            } else {
                has_ext_exp = false;
            }
        }

        const bool use_fallback_out = (dout.BindFlags & D3D11_BIND_UNORDERED_ACCESS) == 0;
        last_used_fallback_out_ = use_fallback_out;
        last_h_col_ = h_col;
        last_s_out_ = 0;
        UINT eff_out_bx = out_bx, eff_out_by = out_by;
        ID3D11Resource* dst_uav_res = r_out;
        if (use_fallback_out) {
            if (!uav_out_fallback_ || fallback_fmt_ != out_uav_fmt || fallback_w_ != ow_ || fallback_h_ != oh_) {
                uav_out_fallback_.Reset();
                D3D11_TEXTURE2D_DESC fd{};
                fd.Width = UINT(ow_);
                fd.Height = UINT(oh_);
                fd.MipLevels = 1;
                fd.ArraySize = 1;
                fd.Format = out_uav_fmt;
                fd.SampleDesc.Count = 1;
                fd.Usage = D3D11_USAGE_DEFAULT;
                fd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
                if (FAILED(dev_->CreateTexture2D(&fd, nullptr, &uav_out_fallback_))) return false;
                fallback_fmt_ = out_uav_fmt;
                fallback_w_ = ow_;
                fallback_h_ = oh_;
            }
            dst_uav_res = uav_out_fallback_.Get();
            eff_out_bx = 0;
            eff_out_by = 0;
        }
        {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = out_uav_fmt;
            ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            if (api.CreateUAV(dev_, dst_uav_res, &ud, &uav_out, &s_out) != 0) return false;
            if (api.GetResHandle(dev_, dst_uav_res, &hr_out) != 0 || !hr_out) return false;
            last_s_out_ = s_out;
        }

        const int cur_p = ping_;
        const int nxt_p = ping_ ^ 1;

        ComPtr<ID3D11DeviceContext> imm_ctx;
        ID3D11DeviceContext* launch_ctx = ctx;
        last_launch_status_ = 0;
        used_imm_ctx_ = false;
        auto do_launch = [&](NVDX_ObjectHandle sh, UINT gx, UINT gy, UINT gz,
                             const void* params, NvU32 psize,
                             const NVDX_ObjectHandle* rd, NvU32 nrd,
                             const NVDX_ObjectHandle* wr, NvU32 nwr) -> bool {
            int32_t st = api.Launch(launch_ctx, sh, gx, gy, gz, params, psize, rd, nrd, wr, nwr);
            if (st != 0 && !used_imm_ctx_ && ctx->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE) {
                dev_->GetImmediateContext(&imm_ctx);
                if (imm_ctx && imm_ctx.Get() != launch_ctx) {
                    int32_t st2 = api.Launch(imm_ctx.Get(), sh, gx, gy, gz, params, psize, rd, nrd, wr, nwr);
                    if (st2 == 0) {
                        launch_ctx = imm_ctx.Get();
                        used_imm_ctx_ = true;
                        return true;
                    }
                    st = st2;
                }
            }
            if (st != 0) {
                last_launch_status_ = st;
                return false;
            }
            return true;
        };

        if (needs_clear_) {
            KClearArgs ca{};
            ca.d_exp_state = act_va(off_exp_state_);
            ca.d_xs        = act_va(off_xs_);
            ca.d_exp_sum   = act_va(off_exp_sum_);
            ca.d_exp_cnt   = act_va(off_exp_cnt_);
            ca.d_L0        = act_va(off_L_[0]);
            ca.d_L1        = act_va(off_L_[1]);
            ca.d_grid_sync = sync_va_;
            ca.s_Hc0 = tex_Hc_[0].s_uav; ca.s_Hc1 = tex_Hc_[1].s_uav;
            ca.s_Hh0 = tex_Hh_[0].s_uav; ca.s_Hh1 = tex_Hh_[1].s_uav;
            ca.s_L0  = use_fast_l_tex_ ? tex_L_[0].s_uav : 0u;
            ca.s_L1  = use_fast_l_tex_ ? tex_L_[1].s_uav : 0u;
            ca.W16 = W16_; ca.H16 = H16_; ca.Bw = Bw_; ca.Bh = Bh_;
            NVDX_ObjectHandle wr[8] = {
                h_act_buf_, h_sync_buf_,
                tex_Hc_[0].h_res, tex_Hc_[1].h_res,
                tex_Hh_[0].h_res, tex_Hh_[1].h_res,
                use_fast_l_tex_ ? tex_L_[0].h_res : nullptr,
                use_fast_l_tex_ ? tex_L_[1].h_res : nullptr
            };
            NvU32 nwr = use_fast_l_tex_ ? 8u : 6u;
            int mw = std::max(W16_, Bw_), mh = std::max(H16_, Bh_);
            if (!do_launch(sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca),
                           nullptr, 0, wr, nwr)) return false;
            needs_clear_ = false;
        }

        if (reset) frame_idx_ = 0;

        const float eff_pre_exp   = (std::isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
        const float eff_exp_scale = (std::isfinite(exp_scale) && exp_scale > 0.0f) ? exp_scale : 1.0f;
        const float inv_col_w = 1.0f / float(dc.Width), inv_col_h = 1.0f / float(dc.Height);
        const float inv_dep_w = 1.0f / float(dd.Width), inv_dep_h = 1.0f / float(dd.Height);
        const float inv_mv_w  = 1.0f / float(dm.Width), inv_mv_h  = 1.0f / float(dm.Height);
        const float mox = (mv_jittered && !reset) ? (jx - prev_jx_) : 0.0f;
        const float moy = (mv_jittered && !reset) ? (jy - prev_jy_) : 0.0f;
        const float s_fac = 0.5f;

        // 0. Exposure fused
        {
            KExpoFusedArgs ea{};
            ea.d_exp_sum   = act_va(off_exp_sum_);
            ea.d_exp_cnt   = act_va(off_exp_cnt_);
            ea.d_exp_state = act_va(off_exp_state_);
            ea.d_xs        = act_va(off_xs_);
            ea.h_col       = h_col;
            ea.h_ext_exp   = h_exp;
            ea.col_bx = int(col_bx); ea.col_by = int(col_by);
            ea.rw = rw_; ea.rh = rh_;
            ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_pre_exp = 1.0f / eff_pre_exp;
            ea.exp_scale = eff_exp_scale;
            ea.is_hdr = is_hdr ? 1 : 0;
            ea.use_auto_exp = (auto_exposure && is_hdr) ? 1 : 0;
            ea.has_ext_exp = has_ext_exp ? 1 : 0;
            ea.reset = reset ? 1 : 0;
            ea.first_frame = first_frame_ ? 1 : 0;
            UINT gx = (ea.use_auto_exp) ? 16u : 1u;
            NVDX_ObjectHandle rd[2] = { hr_col, hr_exp };
            NVDX_ObjectHandle wr[1] = { h_act_buf_ };
            if (!do_launch(sh_expo_, gx, 1, 1, &ea, sizeof(ea), rd, has_ext_exp ? 2u : 1u, wr, 1u)) return false;
        }

        const bool use_mv_dil = mv_low_res && (dm.Format == DXGI_FORMAT_R16G16_FLOAT || dm.Format == DXGI_FORMAT_R16G16_TYPELESS);

        // 1. Input stage + ctap/ctapT prep
        {
            KInStageArgs ia{};
            ia.d_xs = act_va(off_xs_);
            ia.d_x0 = act_va(off_X0_);
            ia.d_ctap = act_va(off_ctap_);
            ia.d_ctapT = act_va(off_ctapT_);
            ia.d_mv_dil = use_mv_dil ? act_va(off_mv_dil_) : 0ull;
            ia.h_col = h_col; ia.h_dep = h_dep; ia.h_mv = h_mv;
            ia.h_Hc = tex_Hc_[cur_p].h_tex; ia.h_Hh = tex_Hh_[cur_p].h_tex;
            ia.s_ctap = use_ctap_tex_ ? tex_ctap_.s_uav : 0u;
            ia.col_bx = int(col_bx); ia.col_by = int(col_by);
            ia.dep_bx = int(dep_bx); ia.dep_by = int(dep_by);
            ia.mv_bx  = int(mv_bx);  ia.mv_by  = int(mv_by);
            ia.W = ow_; ia.H = oh_; ia.W16 = W16_; ia.H16 = H16_;
            ia.rw = rw_; ia.rh = rh_; ia.Bw = Bw_; ia.Bh = Bh_;
            ia.inv_col_w = inv_col_w; ia.inv_col_h = inv_col_h;
            ia.inv_dep_w = inv_dep_w; ia.inv_dep_h = inv_dep_h;
            ia.inv_mv_w  = inv_mv_w;  ia.inv_mv_h  = inv_mv_h;
            ia.jx = jx; ia.jy = jy; ia.sx = mv_sx; ia.sy = mv_sy; ia.mox = mox; ia.moy = moy;
            ia.xi_x = (1.0f / (float(ow_) * s_fac)) * 0.5f;
            ia.xi_y = (1.0f / (float(oh_) * s_fac)) * 0.5f;
            ia.a_x  = float(rw_) * ia.xi_x;
            ia.a_y  = float(rh_) * ia.xi_y;
            ia.h_x  = (float(ow_) / float(W16_)) * ia.xi_x;
            ia.h_y  = (float(oh_) / float(H16_)) * ia.xi_y;
            ia.g_x  = 0.25f / float(Bw_);
            ia.g_y  = 0.25f / float(Bh_);
            float invW = 1.0f / float(ow_), invH = 1.0f / float(oh_);
            ia.sp_x = mv_sx / (invW * float(mv_low_res ? rw_ : ow_));
            ia.sp_y = mv_sy / (invH * float(mv_low_res ? rh_ : oh_));
            ia.mp_x = ia.xi_x * float(ow_);
            ia.mp_y = ia.xi_y * float(oh_);
            ia.is_hdr = is_hdr ? 1 : 0;
            ia.mv_lowres = mv_low_res ? 1 : 0;
            ia.depth_inverted = depth_inverted ? 1 : 0;
            ia.reset = reset ? 1 : 0;

            bool fused_color_ok = (!reset && float(rw_) <= 0.68f * float(ow_) && float(rh_) <= 0.68f * float(oh_) &&
                                   fabsf(jx) <= 0.5f && fabsf(jy) <= 0.5f && 4 * Bw_ >= ow_ && 4 * Bh_ >= oh_);
            if (!fused_color_ok) {
                NVDX_ObjectHandle rd_c[4] = { hr_col, hr_dep, hr_mv, h_act_buf_ };
                NVDX_ObjectHandle wr_c[2] = { h_act_buf_, use_ctap_tex_ ? tex_ctap_.h_res : nullptr };
                if (!do_launch(sh_out_color_, UINT((rw_ * rh_ + 255) / 256), 1, 1, &ia, sizeof(ia),
                               rd_c, 4u, wr_c, use_ctap_tex_ ? 2u : 1u)) return false;
                ia.d_ctap = 0;
                ia.s_ctap = 0;
                ia.d_mv_dil = 0;
            }
            UINT ntx = UINT((Bw_ + 7) / 8), nty = UINT((Bh_ + 7) / 8);
            bool use_in_hdr = (fused_color_ok && is_hdr && use_mv_dil && mv_bx == 0 && mv_by == 0);
            bool sm_t_fits = fast_mode_ || (float(rw_) <= 0.75f * float(ow_) && float(rh_) <= 0.75f * float(oh_));
            bool will_use_out_hdr_fast = (is_hdr && use_mv_dil && sm_t_fits &&
                                          (out_fmt_kind == 0 || (out_fmt_kind == 1 && (fast_mode_ ? sh_out_pix_hdr_r11_fast_ : sh_out_pix_hdr_r11_) != nullptr)));
            if (use_in_hdr && will_use_out_hdr_fast && use_ctap_tex_) {
                ia.d_ctapT = 0ull;
            }
            NVDX_ObjectHandle rd_i[6] = { hr_col, hr_dep, hr_mv, tex_Hc_[cur_p].h_res, tex_Hh_[cur_p].h_res, h_act_buf_ };
            NVDX_ObjectHandle wr_i[2] = { h_act_buf_, (fused_color_ok && use_ctap_tex_) ? tex_ctap_.h_res : nullptr };
            NVDX_ObjectHandle sh_in = use_in_hdr
                ? ((fast_mode_ && sh_in_tiled_hdr_fast_) ? sh_in_tiled_hdr_fast_ : sh_in_tiled_hdr_)
                : sh_in_tiled_;
            if (!do_launch(sh_in, ntx, nty, 1, &ia, sizeof(ia),
                           rd_i, 6u, wr_i, (fused_color_ok && use_ctap_tex_) ? 2u : 1u)) return false;
        }

        // 2..12. Eleven Fused SM 12.0 Tensor Core Stages (e0..e4, m, d4..d0)
        int offs[11][2];
        k_stage_offsets(frame_idx_, wl_.window_offsets, offs);
        const auto& descs = k_stage_descs();

        uint64_t buf_in[11] = {
            act_va(off_X0_), act_va(off_A_), act_va(off_B_), act_va(off_A_), act_va(off_B_),
            act_va(off_A_),
            act_va(off_B_), act_va(off_A_), act_va(off_B_), act_va(off_A_), act_va(off_B_)
        };
        uint64_t buf_out[11] = {
            act_va(off_A_), act_va(off_B_), act_va(off_A_), act_va(off_B_), act_va(off_A_),
            act_va(off_B_),
            act_va(off_A_), act_va(off_B_), act_va(off_A_), act_va(off_B_), 0ull
        };

        NVDX_ObjectHandle sw_rd[2] = { h_weights_buf_, h_act_buf_ };
        NVDX_ObjectHandle sw_wr[1] = { h_act_buf_ };
        NVDX_ObjectHandle d0_wr[2] = { h_act_buf_, tex_Hh_[nxt_p].h_res };
        NVDX_ObjectHandle pm_rd[3] = { h_weights_buf_, h_act_buf_, h_sync_buf_ };
        NVDX_ObjectHandle pm_wr[2] = { h_act_buf_, h_sync_buf_ };

        auto fill_stage_args = [&](int i) -> KStageArgs {
            const auto& d = descs[i];
            const auto& wo = wl_.st[i];
            int W, H, cw = 0, ch = 0;
            k_level_size(Bw_, Bh_, d.level, W, H);
            if (d.kind == 'e' || d.kind == 'd') k_level_size(Bw_, Bh_, d.level + 1, cw, ch);

            KStageArgs sa{};
            sa.x_in = buf_in[i];
            if (d.kind == 'e') {
                sa.x_block  = act_va(off_S_[d.level]);
                sa.x_merged = buf_out[i];
            } else if (d.kind == 'm') {
                sa.x_block  = buf_out[i];
            } else {
                sa.x_skip   = act_va(off_S_[d.level]);
                if (d.head) {
                    sa.x_head   = act_va(off_head_pix_);
                    sa.s_Hh_out = tex_Hh_[nxt_p].s_uav;
                } else {
                    sa.x_block  = buf_out[i];
                }
            }
            sa.w_g1  = wva(wo.g1);  sa.w_g2  = wva(wo.g2);
            sa.w_qkv = wva(wo.qkv); sa.w_mix = wva(wo.mix);
            sa.w_wo  = wva(wo.wo);  sa.w_bo  = wva(wo.bo);
            sa.w_w1  = wva(wo.w1);  sa.w_b1  = wva(wo.b1);
            sa.w_w2  = wva(wo.w2);  sa.w_b2  = wva(wo.b2);
            sa.w_wa  = wva(wo.wa);  sa.w_ba  = wva(wo.ba);
            sa.w_wz  = wva(wo.wz);  sa.w_bz  = wva(wo.bz);
            sa.W = W; sa.H = H; sa.cw = cw; sa.ch = ch;
            sa.ox = offs[i][0]; sa.oy = offs[i][1];
            sa.nwx = cdiv(W + sa.ox, 8);
            sa.nwy = cdiv(H + sa.oy, 8);
            return sa;
        };

        auto launch_single_stage = [&](int i) {
            const auto& d = descs[i];
            KStageArgs sa = fill_stage_args(i);
            NVDX_ObjectHandle sh_run = sh_stage_[i];
            UINT gx = UINT(sa.nwx), gy = UINT(sa.nwy);
            if (stage_g_[i] > 1) {
                gx = UINT((sa.nwx + stage_g_[i] - 1) / stage_g_[i]);
            } else if (sh_stage_w2_[i] && sa.nwx * sa.nwy <= 52) {
                sh_run = sh_stage_w2_[i];
            }
            if (d.head) {
                return do_launch(sh_run, gx, gy, 1, &sa, sizeof(sa), sw_rd, 2u, d0_wr, 2u);
            } else {
                return do_launch(sh_run, gx, gy, 1, &sa, sizeof(sa), sw_rd, 2u, sw_wr, 1u);
            }
        };

        if (sh_persist_mid_) {
            if (!launch_single_stage(0)) return false;
            if (!launch_single_stage(1)) return false;
            if (!launch_single_stage(2)) return false;
            if (!launch_single_stage(3)) return false;

            KPersistMidArgs pma{};
            pma.st[2] = fill_stage_args(4);
            pma.st[3] = fill_stage_args(5);
            pma.st[4] = fill_stage_args(6);
            const int max_nwin = std::max(pma.st[2].nwx * pma.st[2].nwy, pma.st[4].nwx * pma.st[4].nwy);
            if (max_nwin <= persist_ctas_) {
                const UINT ncta = UINT(std::max(1, max_nwin));
                pma.d_grid_sync = sync_va_;
                pma.sync_base   = persist_sync_gen_;
                pma.run_e2_d2   = 0;
                persist_sync_gen_ += 2u * ncta;
                if (!do_launch(sh_persist_mid_, ncta, 1, 1, &pma, sizeof(pma), pm_rd, 3u, pm_wr, 2u)) return false;
            } else {
                if (!launch_single_stage(4)) return false;
                if (!launch_single_stage(5)) return false;
                if (!launch_single_stage(6)) return false;
            }

            if (!launch_single_stage(7)) return false;
            if (!launch_single_stage(8)) return false;
            if (!launch_single_stage(9)) return false;
            if (!launch_single_stage(10)) return false;
        } else {
            for (int i = 0; i < 11; ++i) if (!launch_single_stage(i)) return false;
        }

        // 13. Output Reconstruction Stage -> Game Output UAV (or staging fallback -> CopySubresourceRegion)
        {
            KOutStageArgs oa{};
            oa.d_xs       = act_va(off_xs_);
            oa.d_head_pix = act_va(off_head_pix_);
            oa.d_ctap     = act_va(off_ctap_);
            oa.d_ctapT    = act_va(off_ctapT_);
            oa.d_mv_dil   = use_mv_dil ? act_va(off_mv_dil_) : 0ull;
            oa.d_L_in     = act_va(off_L_[cur_p]);
            oa.d_L_out    = act_va(off_L_[nxt_p]);
            int flv       = k_filter_level(rw_, rh_, ow_, oh_);
            oa.d_table    = wva(wl_.filter_tables[flv]);
            oa.h_dep = h_dep; oa.h_mv = h_mv;
            oa.h_Hc = tex_Hc_[cur_p].h_tex; oa.s_Hc_out = tex_Hc_[nxt_p].s_uav;
            oa.h_L_in  = use_fast_l_tex_ ? tex_L_[cur_p].h_tex : 0u;
            oa.s_L_out = use_fast_l_tex_ ? tex_L_[nxt_p].s_uav : 0u;
            oa.h_ctap  = use_ctap_tex_   ? tex_ctap_.h_tex     : 0u;
            oa.s_out = s_out;
            oa.out_fmt_kind = out_fmt_kind;
            oa.dep_bx = int(dep_bx); oa.dep_by = int(dep_by);
            oa.mv_bx  = int(mv_bx);  oa.mv_by  = int(mv_by);
            oa.out_bx = int(eff_out_bx); oa.out_by = int(eff_out_by);
            oa.W = ow_; oa.H = oh_; oa.W16 = W16_; oa.H16 = H16_;
            oa.rw = rw_; oa.rh = rh_; oa.Bw = Bw_; oa.Bh = Bh_;
            oa.inv_dep_w = inv_dep_w; oa.inv_dep_h = inv_dep_h;
            oa.inv_mv_w  = inv_mv_w;  oa.inv_mv_h  = inv_mv_h;
            oa.invW = 1.0f / float(ow_); oa.invH = 1.0f / float(oh_);
            oa.rhox = float(rw_) * oa.invW; oa.rhoy = float(rh_) * oa.invH;
            oa.rho2x = 0.5f * oa.rhox; oa.rho2y = 0.5f * oa.rhoy;
            oa.jmx = jx - 0.5f; oa.jmy = jy - 0.5f;
            oa.spx = mv_low_res ? (mv_sx / oa.rhox) : mv_sx;
            oa.spy = mv_low_res ? (mv_sy / oa.rhoy) : mv_sy;
            oa.mox = mox; oa.moy = moy;
            oa.invW16 = 1.0f / float(W16_); oa.invH16 = 1.0f / float(H16_);
            oa.inv_rw = 1.0f / float(rw_);  oa.inv_rh = 1.0f / float(rh_);
            oa.s_factor = s_fac;
            uint16_t kux = f32_to_f16_rn(-8.0f / oa.rho2x);
            uint16_t kvy = f32_to_f16_rn(-8.0f / oa.rho2y);
            oa.kux_kvy = uint32_t(kux) | (uint32_t(kvy) << 16);
            oa.is_hdr = is_hdr ? 1 : 0;
            oa.mv_lowres = mv_low_res ? 1 : 0;
            oa.depth_inverted = depth_inverted ? 1 : 0;
            oa.reset = reset ? 1 : 0;
            oa.encode_srgb = (!is_hdr && out_is_srgb) ? 1 : 0;

            NVDX_ObjectHandle rd_o[7]{};
            NvU32 nrd_o = 0;
            rd_o[nrd_o++] = h_weights_buf_;
            rd_o[nrd_o++] = h_act_buf_;
            rd_o[nrd_o++] = hr_dep;
            rd_o[nrd_o++] = hr_mv;
            rd_o[nrd_o++] = tex_Hc_[cur_p].h_res;
            if (use_ctap_tex_)   rd_o[nrd_o++] = tex_ctap_.h_res;
            if (use_fast_l_tex_) rd_o[nrd_o++] = tex_L_[cur_p].h_res;

            NVDX_ObjectHandle wr_o[4]{};
            NvU32 nwr_o = 0;
            wr_o[nwr_o++] = h_act_buf_;
            wr_o[nwr_o++] = hr_out;
            wr_o[nwr_o++] = tex_Hc_[nxt_p].h_res;
            if (use_fast_l_tex_) wr_o[nwr_o++] = tex_L_[nxt_p].h_res;

            UINT gx = UINT((W16_ / 16) * (H16_ / 8));
            bool sm_t_fits = fast_mode_ || (float(rw_) <= 0.75f * float(ow_) && float(rh_) <= 0.75f * float(oh_));
            NVDX_ObjectHandle sh_out = (fast_mode_ && sh_out_pix_fast_) ? sh_out_pix_fast_ : sh_out_pix_;
            if (is_hdr && use_mv_dil && !oa.encode_srgb && sm_t_fits) {
                if (out_fmt_kind == 0) sh_out = (fast_mode_ && sh_out_pix_hdr_f16_fast_) ? sh_out_pix_hdr_f16_fast_ : sh_out_pix_hdr_f16_;
                else if (out_fmt_kind == 1) {
                    if (fast_mode_ && sh_out_pix_hdr_r11_fast_) sh_out = sh_out_pix_hdr_r11_fast_;
                    else if (!fast_mode_ && sh_out_pix_hdr_r11_) sh_out = sh_out_pix_hdr_r11_;
                }
            }
            if (!do_launch(sh_out, gx, 1, 1, &oa, sizeof(oa), rd_o, nrd_o, wr_o, nwr_o)) return false;
        }

        if (use_fallback_out) {
            D3D11_BOX box{ 0, 0, 0, UINT(ow_), UINT(oh_), 1 };
            launch_ctx->CopySubresourceRegion(r_out, 0, out_bx, out_by, 0, uav_out_fallback_.Get(), 0, &box);
        }

        ping_ = nxt_p;
        first_frame_ = false;
        frame_idx_++;
        prev_jx_ = jx;
        prev_jy_ = jy;
        return true;
    }

    void destroy() {
        auto& api = NvapiD3D11CubinApi::get();
        if (dev_ && api.available() && api.Destroy) {
            auto kill = [&](NVDX_ObjectHandle& h) { if (h) { api.Destroy(dev_, h); h = nullptr; } };
            kill(sh_clear_); kill(sh_expo_); kill(sh_out_color_); kill(sh_in_tiled_); kill(sh_in_tiled_hdr_); kill(sh_in_tiled_hdr_fast_);
            kill(sh_out_pix_); kill(sh_out_pix_hdr_f16_); kill(sh_out_pix_hdr_r11_); kill(sh_persist_mid_);
            kill(sh_out_pix_fast_); kill(sh_out_pix_hdr_f16_fast_); kill(sh_out_pix_hdr_r11_fast_);
            for (int i = 0; i < 11; ++i) { kill(sh_stage_[i]); kill(sh_stage_w2_[i]); }
        }
        auto clr_tex = [](TempTex& t) {
            t.uav.Reset(); t.srv.Reset(); t.tex.Reset();
            t.h_res = nullptr; t.h_tex = 0; t.s_uav = 0;
        };
        clr_tex(tex_Hc_[0]); clr_tex(tex_Hc_[1]);
        clr_tex(tex_Hh_[0]); clr_tex(tex_Hh_[1]);
        clr_tex(tex_L_[0]);  clr_tex(tex_L_[1]);
        clr_tex(tex_ctap_);
        uav_out_fallback_.Reset();
        act_buf_.Reset();     h_act_buf_ = nullptr;     act_base_va_ = 0;
        sync_buf_.Reset();    h_sync_buf_ = nullptr;    sync_va_ = 0;
        weights_buf_.Reset(); h_weights_buf_ = nullptr; w_base_va_ = 0;
        for (auto& fv : view_ring_) {
            fv.srv_col.Reset(); fv.srv_dep.Reset(); fv.srv_mv.Reset(); fv.srv_exp.Reset(); fv.uav_out.Reset();
        }
        view_ring_idx_ = 0;
        smp_linear_.Reset(); smp_point_.Reset();
        smp_linear_drv_ = smp_point_drv_ = 0;
        dev_ = nullptr;
        rw_ = rh_ = max_rw_ = max_rh_ = ow_ = oh_ = 0;
    }

    int rw() const { return rw_; }
    int rh() const { return rh_; }
    int ow() const { return ow_; }
    int oh() const { return oh_; }
    int frame_idx() const { return frame_idx_; }
    int32_t last_launch_status() const { return last_launch_status_; }
    bool used_imm_ctx() const { return used_imm_ctx_; }
    bool used_fallback_out() const { return last_used_fallback_out_; }
    uint32_t last_h_col() const { return last_h_col_; }
    uint32_t last_s_out() const { return last_s_out_; }

private:
    struct TempTex {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        ComPtr<ID3D11UnorderedAccessView> uav;
        NVDX_ObjectHandle h_res = nullptr;
        NvU32 h_tex = 0;
        NvU32 s_uav = 0;
    };

    ID3D11Device* dev_ = nullptr;
    int rw_ = 0, rh_ = 0, max_rw_ = 0, max_rh_ = 0, ow_ = 0, oh_ = 0, W16_ = 0, H16_ = 0, Bw_ = 0, Bh_ = 0;
    int ping_ = 0, frame_idx_ = 0;
    int32_t last_launch_status_ = 0;
    bool used_imm_ctx_ = false;
    bool last_used_fallback_out_ = false;
    uint32_t last_h_col_ = 0, last_s_out_ = 0;
    uint32_t persist_sync_gen_ = 0;
    int persist_ctas_ = 24;
    bool needs_clear_ = true, first_frame_ = true, use_fp8_ = false, fast_mode_ = false, use_ctap_tex_ = false, use_fast_l_tex_ = false, apply_fp8_heuristics_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    NVDX_ObjectHandle sh_clear_ = nullptr, sh_expo_ = nullptr, sh_out_color_ = nullptr;
    NVDX_ObjectHandle sh_in_tiled_ = nullptr, sh_in_tiled_hdr_ = nullptr, sh_in_tiled_hdr_fast_ = nullptr;
    NVDX_ObjectHandle sh_out_pix_ = nullptr, sh_out_pix_hdr_f16_ = nullptr, sh_out_pix_hdr_r11_ = nullptr, sh_persist_mid_ = nullptr;
    NVDX_ObjectHandle sh_out_pix_fast_ = nullptr, sh_out_pix_hdr_f16_fast_ = nullptr, sh_out_pix_hdr_r11_fast_ = nullptr;
    NVDX_ObjectHandle sh_stage_[11]{};
    NVDX_ObjectHandle sh_stage_w2_[11]{};
    int stage_g_[11]{};

    ComPtr<ID3D11Buffer> weights_buf_;
    NVDX_ObjectHandle h_weights_buf_ = nullptr;
    uint64_t w_base_va_ = 0;
    KPackedWeightLayout wl_{};

    ComPtr<ID3D11Buffer> act_buf_, sync_buf_;
    NVDX_ObjectHandle h_act_buf_ = nullptr, h_sync_buf_ = nullptr;
    uint64_t act_base_va_ = 0, sync_va_ = 0;
    uint64_t off_exp_state_ = 0, off_xs_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0;
    uint64_t off_ctap_ = 0, off_ctapT_ = 0, off_mv_dil_ = 0, off_L_[2]{}, off_X0_ = 0;
    uint64_t off_S_[5]{}, off_A_ = 0, off_B_ = 0, off_head_pix_ = 0;

    TempTex tex_Hc_[2], tex_Hh_[2], tex_L_[2], tex_ctap_;
    ComPtr<ID3D11Texture2D> uav_out_fallback_;
    DXGI_FORMAT fallback_fmt_ = DXGI_FORMAT_UNKNOWN;
    int fallback_w_ = 0, fallback_h_ = 0;

    struct FrameViews {
        ComPtr<ID3D11ShaderResourceView> srv_col, srv_dep, srv_mv, srv_exp;
        ComPtr<ID3D11UnorderedAccessView> uav_out;
    };
    FrameViews view_ring_[16]{};
    int view_ring_idx_ = 0;

    ComPtr<ID3D11SamplerState> smp_linear_, smp_point_;
    NvU32 smp_linear_drv_ = 0, smp_point_drv_ = 0;

    uint64_t wva(uint64_t off)    const { return w_base_va_ + off; }
    uint64_t act_va(uint64_t off) const { return act_base_va_ + off; }

    bool pack_and_upload_weights(const ModelK& m, bool use_fp8) {
        auto& api = NvapiD3D11CubinApi::get();
        std::vector<uint8_t> blob;
        pack_model_k_blob(m, blob, wl_, use_fp8, apply_fp8_heuristics_);

        D3D11_BUFFER_DESC bd{};
        bd.ByteWidth = UINT(blob.size());
        bd.Usage = D3D11_USAGE_DEFAULT;
        bd.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        bd.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
        D3D11_SUBRESOURCE_DATA init_data{};
        init_data.pSysMem = blob.data();
        if (FAILED(dev_->CreateBuffer(&bd, &init_data, &weights_buf_))) return false;
        if (api.GetResHandle(dev_, weights_buf_.Get(), &h_weights_buf_) != 0 || !h_weights_buf_) return false;
        NvU64 va = 0;
        if (api.GetResGpuVA(dev_, h_weights_buf_, &va) != 0 || va == 0) return false;
        w_base_va_ = va;
        return true;
    }
};

} // namespace bpk
