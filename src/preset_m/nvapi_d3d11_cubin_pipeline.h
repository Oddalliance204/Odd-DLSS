#pragma once
// Native D3D11 + NVAPI CUBIN Execution Pipeline for Blackwell SM 12.0 Preset M/N/O.
// Reuses the exact same preset_m_sm120.cubin shaders and packed weights as D3D12.

#include <d3d11.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include "cubin_args.h"
#include "nvapi_weights_pack.h"
#include "nvapi_cubin_pipeline.h" // to_srv_format, to_uav_format_and_kind, is_srgb_dxgi

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpm {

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
// 2. Native D3D11 NVAPI CUBIN Pipeline
// =============================================================================
class NvapiD3D11CubinPipeline {
public:
    template <typename T> using ComPtr = Microsoft::WRL::ComPtr<T>;
    using NVDX_ObjectHandle = NvapiD3D11CubinApi::NVDX_ObjectHandle;
    using NvU32 = NvapiD3D11CubinApi::NvU32;
    using NvU64 = NvapiD3D11CubinApi::NvU64;

    ~NvapiD3D11CubinPipeline() { destroy(); }

    bool init(ID3D11Device* dev, const ModelM& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size)
    {
        destroy();
        auto& api = NvapiD3D11CubinApi::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;

        // 1. Create SM 12.0 CUBIN compute shaders (exact same binary as D3D12!)
        struct ShaderSpec {
            NVDX_ObjectHandle* dst;
            const char* name;
            uint32_t bx, by, bz;
        };
        const ShaderSpec specs[] = {
            { &sh_clear_,                 "bpm_clear_temporal",        16, 16, 1 },
            { &sh_exp_fused_hdr_,         "bpm_exposure_fused_hdr",    256, 1, 1 },
            { &sh_exp_fused_sdr_,         "bpm_exposure_fused_sdr",    256, 1, 1 },
            { &sh_exp_finish_,            "bpm_exposure_finish",         1, 1, 1 },
            { &sh_enc0_hdr_,              "bpm_enc0_fused_hdr",        128, 1, 1 },
            { &sh_enc0_sdr_,              "bpm_enc0_fused",            128, 1, 1 },
            { &sh_swin_c64_,              "bpm_swin_c64",               32, 1, 1 },
            { &sh_merge1_enc2_u4_,        "bpm_merge1_enc2_u4",         32, 1, 1 },
            { &sh_merge2_b0_u4_,          "bpm_merge2_b0_u4",           32, 1, 1 },
            { &sh_merge2_b0_wpw1_u4_,     "bpm_merge2_b0_wpw1_u4",      32, 1, 1 },
            { &sh_swin_c128_u4_,          "bpm_swin_c128_u4",           32, 1, 1 },
            { &sh_swin_c128_wpw1_u4_,     "bpm_swin_c128_wpw1_u4",      32, 1, 1 },
            { &sh_exp_128_96_u4_,         "bpm_swin_expand_128_96_u4",  32, 1, 1 },
            { &sh_exp_128_96_wpw1_u4_,    "bpm_swin_expand_128_96_wpw1_u4", 32, 1, 1 },
            { &sh_exp_96_64_u4_,          "bpm_swin_expand_96_64_u4",   32, 1, 1 },
            { &sh_dec1_dec0_hdr_,         "bpm_dec1_dec0_hdr",          32, 1, 1 },
            { &sh_dec1_dec0_sdr_,         "bpm_dec1_dec0_fused",        32, 1, 1 },
            { &sh_post_recon_hdr_,        "bpm_post_recon_hdr",         32, 8, 1 },
            { &sh_post_recon_sdr_,        "bpm_post_recon",             32, 8, 1 },
            { &sh_output_filter_hdr_f16_, "bpm_output_filter_hdr_f16",  32, 8, 1 },
            { &sh_output_filter_hdr_r11_, "bpm_output_filter_hdr_r11",  32, 8, 1 },
            { &sh_output_filter_gen_,     "bpm_output_filter",          32, 8, 1 },
        };
        for (const auto& sp : specs) {
            if (api.CreateWithName(dev_, cubin_data, cubin_size, sp.bx, sp.by, sp.bz, sp.name, sp.dst) != 0 || !*sp.dst) {
                destroy();
                return false;
            }
        }

        // 2. Pack & upload weights into a single DEFAULT raw buffer
        if (!pack_and_upload_weights(model)) {
            destroy();
            return false;
        }

        // 3. Create linear & point samplers with NVAPI driver handles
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

        // 4. Allocate resolution-dependent activation buffer & 7 temporal textures
        if (!ensure_resolution(rw, rh, ow, oh)) {
            destroy();
            return false;
        }
        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw_ == rw && rh_ == rh && ow_ == ow && oh_ == oh && act_buf_) return true;
        auto& api = NvapiD3D11CubinApi::get();

        rw_ = rw; rh_ = rh; ow_ = ow; oh_ = oh;
        fw_ = ((rw_ + 31) / 32) * 32;
        fh_ = ((rh_ + 31) / 32) * 32;
        dw_ = (3 * ow_ + 1) / 2;
        dh_ = (3 * oh_ + 1) / 2;

        const int H = fh_ / 2, W = fw_ / 2;
        const int H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
        const size_t rpx = size_t(rw_) * rh_;

        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        size_t cur = 0;
        auto alloc_off = [&](uint64_t& va_off, size_t bytes) {
            va_off = cur;
            cur += align256(bytes);
        };
        alloc_off(off_motion_col_, rpx * 16);
        alloc_off(off_rf0_,      rpx * 16);
        alloc_off(off_disp_4b_,  size_t(dw_) * dh_ * 4);
        alloc_off(off_exp_,      8);
        alloc_off(off_exp_sum_,  4);
        alloc_off(off_exp_cnt_,  4);
        alloc_off(off_bsync_,    256);
        alloc_off(off_enc0_,     size_t(H)  * W  * 64);
        alloc_off(off_skip1_,    size_t(H)  * W  * 64);
        alloc_off(off_skip2_,    size_t(H2) * W2 * 96);
        alloc_off(off_b0_,       size_t(H4) * W4 * 128);
        alloc_off(off_b1_,       size_t(H4) * W4 * 128);
        alloc_off(off_e2_,       size_t(H2) * W2 * 96);
        alloc_off(off_e1_,       size_t(H)  * W  * 64);

        act_buf_.Reset();
        h_act_buf_ = nullptr;
        act_base_va_ = 0;
        {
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

        if (!make_uav_tex(tex_hist_[0],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM)) return false;
        if (!make_uav_tex(tex_hist_[1],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM)) return false;
        if (!make_uav_tex(tex_reduced_,   dw_ >> 1, dh_ >> 1, DXGI_FORMAT_R10G10B10A2_UNORM)) return false;
        if (!make_uav_tex(tex_mhist_[0],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT))      return false;
        if (!make_uav_tex(tex_mhist_[1],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT))      return false;
        if (!make_uav_tex(tex_latent_[0], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM))    return false;
        if (!make_uav_tex(tex_latent_[1], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM))    return false;

        uav_out_fallback_.Reset();
        fallback_fmt_ = DXGI_FORMAT_UNKNOWN;
        fallback_w_ = fallback_h_ = 0;

        ping_ = 0;
        needs_clear_ = true;
        frame_idx_ = 0;
        prev_jx_ = 0.0f;
        prev_jy_ = 0.0f;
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

        // Ring-buffered per-frame views (kept alive for 16 frames so in-flight GPU CUBINs never read freed descriptors)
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
            CubinClearTemporalArgs ca{};
            ca.d_exp     = act_va(off_exp_);
            ca.d_exp_sum = act_va(off_exp_sum_);
            ca.d_exp_cnt = act_va(off_exp_cnt_);
            ca.d_bsync   = act_va(off_bsync_);
            ca.s_hist0   = tex_hist_[0].s_uav;
            ca.s_hist1   = tex_hist_[1].s_uav;
            ca.s_reduced = tex_reduced_.s_uav;
            ca.s_mhist0  = tex_mhist_[0].s_uav;
            ca.s_mhist1  = tex_mhist_[1].s_uav;
            ca.s_latent0 = tex_latent_[0].s_uav;
            ca.s_latent1 = tex_latent_[1].s_uav;
            ca.dw = dw_; ca.dh = dh_; ca.rw = rw_; ca.rh = rh_;
            NVDX_ObjectHandle wr[] = {
                h_act_buf_,
                tex_hist_[0].h_res, tex_hist_[1].h_res, tex_reduced_.h_res,
                tex_mhist_[0].h_res, tex_mhist_[1].h_res, tex_latent_[0].h_res, tex_latent_[1].h_res
            };
            int mw = std::max(dw_, rw_), mh = std::max(dh_, rh_);
            if (!do_launch(sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca),
                           nullptr, 0, wr, 8)) return false;
            needs_clear_ = false;
        }

        const int decode_srgb = (!is_hdr && !is_srgb_dxgi(dc.Format)) ? 1 : 0;
        const int encode_srgb = (!is_hdr || out_is_srgb) ? 1 : 0;
        const float inv_pre_exp = 1.0f / pre_exp;
        const float inv_col_w = 1.0f / float(dc.Width), inv_col_h = 1.0f / float(dc.Height);
        const float inv_dep_w = 1.0f / float(dd.Width), inv_dep_h = 1.0f / float(dd.Height);
        const float inv_mv_w  = 1.0f / float(dm.Width), inv_mv_h  = 1.0f / float(dm.Height);
        const float inv_dw = 1.0f / float(dw_), inv_dh = 1.0f / float(dh_);
        const float inv_rw = 1.0f / float(rw_), inv_rh = 1.0f / float(rh_);

        const float eff_mv_sx = mv_sx * (mv_low_res ? 1.0f : (float(rw_) / float(mv_w)));
        const float eff_mv_sy = mv_sy * (mv_low_res ? 1.0f : (float(rh_) / float(mv_h)));
        const float jpx = reset ? 0.0f : prev_jx_;
        const float jpy = reset ? 0.0f : prev_jy_;
        const float jit_dx = (mv_jittered && !reset) ? (jx - prev_jx_) : 0.0f;
        const float jit_dy = (mv_jittered && !reset) ? (jy - prev_jy_) : 0.0f;

        // 0. Exposure
        if (auto_exposure) {
            CubinExpFusedArgs ea{};
            ea.d_exp_sum = act_va(off_exp_sum_); ea.d_exp_cnt = act_va(off_exp_cnt_); ea.d_exp = act_va(off_exp_);
            ea.h_col = h_col; ea.col_bx = col_bx; ea.col_by = col_by;
            ea.rw = rw_; ea.rh = rh_; ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_pre_exp = inv_pre_exp; ea.alpha = 0.18f; ea.reset = reset ? 1 : 0;
            NVDX_ObjectHandle rd[] = { hr_col };
            NVDX_ObjectHandle wr[] = { h_act_buf_ };
            if (!do_launch(decode_srgb ? sh_exp_fused_sdr_ : sh_exp_fused_hdr_, 16, 1, 1, &ea, sizeof(ea), rd, 1, wr, 1)) return false;
        } else {
            CubinExpFinishArgs fa{};
            fa.d_exp_sum = act_va(off_exp_sum_); fa.d_exp = act_va(off_exp_);
            fa.h_ext_exp = h_exp; fa.use_auto_exp = 0; fa.has_ext_exp = has_ext_exp ? 1 : 0;
            fa.rw = rw_; fa.rh = rh_; fa.alpha = 0.18f; fa.exp_scale = exp_scale; fa.reset = reset ? 1 : 0;
            NVDX_ObjectHandle rd[] = { hr_exp };
            NVDX_ObjectHandle wr[] = { h_act_buf_ };
            if (!do_launch(sh_exp_finish_, 1, 1, 1, &fa, sizeof(fa), rd, has_ext_exp ? 1 : 0, wr, 1)) return false;
        }

        const int H = fh_ / 2, W = fw_ / 2;
        const int H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
        const int parity = frame_idx_ & 1;

        // 1. enc0_fused
        {
            CubinEnc0Args ea{};
            ea.d_motion_col = act_va(off_motion_col_);
            ea.d_exp = act_va(off_exp_); ea.d_enc0 = act_va(off_enc0_);
            ea.d_W = wva(wl_.w_enc0_W); ea.d_b_h2 = wva(wl_.w_enc0_b_h2); ea.d_T_tab = wva(wl_.w_enc0_T);
            ea.h_col = h_col; ea.h_dep = h_dep; ea.h_mv = h_mv;
            ea.h_reduced = tex_reduced_.h_tex; ea.h_mhist_prev = tex_mhist_[cur_p].h_tex; ea.h_latent_prev = tex_latent_[cur_p].h_tex;
            ea.s_mhist_out = tex_mhist_[nxt_p].s_uav;
            ea.rw = rw_; ea.rh = rh_; ea.fw = fw_; ea.fh = fh_; ea.dw = dw_; ea.dh = dh_; ea.mv_w = mv_w; ea.mv_h = mv_h;
            ea.col_bx = col_bx; ea.col_by = col_by; ea.dep_bx = dep_bx; ea.dep_by = dep_by; ea.mv_bx = mv_bx; ea.mv_by = mv_by;
            ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_dep_w = inv_dep_w; ea.inv_dep_h = inv_dep_h;
            ea.inv_mv_w  = inv_mv_w;  ea.inv_mv_h  = inv_mv_h;
            ea.inv_dw = inv_dw; ea.inv_dh = inv_dh; ea.inv_rw = inv_rw; ea.inv_rh = inv_rh;
            ea.jx = jx; ea.jy = jy; ea.jpx = jpx; ea.jpy = jpy;
            ea.sigma1 = wl_.sigma1; ea.sigma2 = wl_.sigma2;
            ea.kx = float(dw_) / float(rw_); ea.ky = float(dh_) / float(rh_);
            ea.inv_kx = float(rw_) / float(dw_); ea.inv_ky = float(rh_) / float(dh_);
            ea.sc_mv = wl_.sigma1 * (540.0f / float(rh_));
            ea.mv_sx = eff_mv_sx; ea.mv_sy = eff_mv_sy; ea.mv_jit_dx = jit_dx; ea.mv_jit_dy = jit_dy;
            ea.inv_pre_exp = inv_pre_exp;
            ea.reset = reset ? 1 : 0; ea.frame = frame_idx_ & 7;
            ea.depth_inverted = depth_inverted ? 1 : 0; ea.decode_srgb = decode_srgb;
            UINT ntx = UINT((W + 3) / 4), nty = UINT((H + 3) / 4);
            NVDX_ObjectHandle rd[] = { h_weights_buf_, hr_col, hr_dep, hr_mv, tex_reduced_.h_res, tex_mhist_[cur_p].h_res, tex_latent_[cur_p].h_res };
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_mhist_[nxt_p].h_res };
            if (!do_launch(decode_srgb ? sh_enc0_sdr_ : sh_enc0_hdr_, UINT((ntx * nty + 3u) / 4u), 1, 1, &ea, sizeof(ea), rd, 7, wr, 2)) return false;
        }

        // 2. 10-Stage Swin U-Net
        auto o = [&](const char* nm) { return window_offset_m(nm, parity); };
        auto fill_swin = [&](auto& dst, const PackedSwinOffsets& s) {
            dst.gamma1_h2 = wva(s.gamma1_h2); dst.gamma2_h2 = wva(s.gamma2_h2);
            dst.B_h2      = wva(s.B_h2);      dst.bp_h2     = wva(s.bp_h2);
            dst.b1_h2     = wva(s.b1_h2);     dst.b2_h2     = wva(s.b2_h2);
        };
        NVDX_ObjectHandle sw_rd[] = { h_weights_buf_ };
        NVDX_ObjectHandle sw_wr[] = { h_act_buf_ };

        // enc1 -> merge1+enc2
        {
            auto [ox, oy] = o("enc1");
            CubinSwinBlockArgs sa{};
            sa.x_in = act_va(off_enc0_); sa.skip_in = 0; sa.x_out = act_va(off_skip1_);
            sa.H = H; sa.W = W; sa.ox = ox; sa.oy = oy;
            sa.nwx = (W + ox + 3) / 4; sa.nwy = (H + oy + 3) / 4;
            fill_swin(sa, wl_.swin[0]);
            sa.Wqk_u4 = wva(wl_.swin[0].Wqk_u4); sa.Wv_u4 = wva(wl_.swin[0].Wv_u4); sa.Wp_u4 = wva(wl_.swin[0].Wp_u4);
            sa.W1_u4  = wva(wl_.swin[0].W1_u4);  sa.W2_u4 = wva(wl_.swin[0].W2_u4);
            if (!do_launch(sh_swin_c64_, UINT((sa.nwx * sa.nwy + 1) / 2), 1, 1, &sa, sizeof(sa), sw_rd, 1, sw_wr, 1)) return false;

            auto [ox2, oy2] = o("enc2");
            CubinMergeSwinArgs ma{};
            ma.s_in = act_va(off_skip1_); ma.x_out = act_va(off_skip2_);
            ma.H_in = H; ma.W_in = W; ma.H = H2; ma.W = W2; ma.ox = ox2; ma.oy = oy2;
            ma.nwx = (W2 + ox2 + 3) / 4; ma.nwy = (H2 + oy2 + 3) / 4;
            ma.Wm = wva(wl_.swin[0].Wm); ma.bm_h2 = wva(wl_.swin[0].bm_h2);
            fill_swin(ma, wl_.swin[1]);
            ma.Wqk_u4 = wva(wl_.swin[1].Wqk_u4); ma.Wv_u4 = wva(wl_.swin[1].Wv_u4); ma.Wp_u4 = wva(wl_.swin[1].Wp_u4);
            ma.W1_u4  = wva(wl_.swin[1].W1_u4);  ma.W2_u4 = wva(wl_.swin[1].W2_u4);
            if (!do_launch(sh_merge1_enc2_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma), sw_rd, 1, sw_wr, 1)) return false;
        }

        // merge2+b0 -> b1..b4 -> b5+expand2
        {
            auto [ox0, oy0] = o("b0");
            CubinMergeSwinArgs ma{};
            ma.s_in = act_va(off_skip2_); ma.x_out = act_va(off_b1_);
            ma.H_in = H2; ma.W_in = W2; ma.H = H4; ma.W = W4; ma.ox = ox0; ma.oy = oy0;
            ma.nwx = (W4 + ox0 + 3) / 4; ma.nwy = (H4 + oy0 + 3) / 4;
            ma.Wm = wva(wl_.swin[1].Wm); ma.bm_h2 = wva(wl_.swin[1].bm_h2);
            fill_swin(ma, wl_.swin[2]);
            ma.Wqk_u4 = wva(wl_.swin[2].Wqk_u4); ma.Wv_u4 = wva(wl_.swin[2].Wv_u4); ma.Wp_u4 = wva(wl_.swin[2].Wp_u4);
            ma.W1_u4  = wva(wl_.swin[2].W1_u4);  ma.W2_u4 = wva(wl_.swin[2].W2_u4);
            const int b0_wins = ma.nwx * ma.nwy;
            if (b0_wins <= 512) {
                if (!do_launch(sh_merge2_b0_wpw1_u4_, UINT(b0_wins), 1, 1, &ma, sizeof(ma), sw_rd, 1, sw_wr, 1)) return false;
            } else {
                if (!do_launch(sh_merge2_b0_u4_, UINT((b0_wins + 1) / 2), 1, 1, &ma, sizeof(ma), sw_rd, 1, sw_wr, 1)) return false;
            }
        }
        uint64_t cur_va = act_va(off_b1_), nxt_va = act_va(off_b0_);
        const char* bnames[6] = {"b0", "b1", "b2", "b3", "b4", "b5"};
        for (int i = 1; i < 5; ++i) {
            auto [ox, oy] = o(bnames[i]);
            CubinSwinBlockU4Args ba{};
            ba.x_in = cur_va; ba.x_out = nxt_va;
            ba.H = H4; ba.W = W4; ba.ox = ox; ba.oy = oy;
            ba.nwx = (W4 + ox + 3) / 4; ba.nwy = (H4 + oy + 3) / 4;
            fill_swin(ba, wl_.swin[2 + i]);
            ba.Wqk_u4 = wva(wl_.swin[2 + i].Wqk_u4); ba.Wv_u4 = wva(wl_.swin[2 + i].Wv_u4);
            ba.Wp_u4  = wva(wl_.swin[2 + i].Wp_u4);  ba.W1_u4 = wva(wl_.swin[2 + i].W1_u4);
            ba.W2_u4  = wva(wl_.swin[2 + i].W2_u4);
            const int bi_wins = ba.nwx * ba.nwy;
            if (bi_wins <= 512) {
                if (!do_launch(sh_swin_c128_wpw1_u4_, UINT(bi_wins), 1, 1, &ba, sizeof(ba), sw_rd, 1, sw_wr, 1)) return false;
            } else {
                if (!do_launch(sh_swin_c128_u4_, UINT((bi_wins + 1) / 2), 1, 1, &ba, sizeof(ba), sw_rd, 1, sw_wr, 1)) return false;
            }
            std::swap(cur_va, nxt_va);
        }
        {
            auto [ox5, oy5] = o("b5");
            CubinSwinExpandU4Args ea{};
            ea.x_in = cur_va; ea.e_out = act_va(off_e2_);
            ea.H = H4; ea.W = W4; ea.H_out = H2; ea.W_out = W2; ea.ox = ox5; ea.oy = oy5;
            ea.nwx = (W4 + ox5 + 3) / 4; ea.nwy = (H4 + oy5 + 3) / 4;
            fill_swin(ea, wl_.swin[7]);
            ea.Wqk_u4 = wva(wl_.swin[7].Wqk_u4); ea.Wv_u4 = wva(wl_.swin[7].Wv_u4);
            ea.Wp_u4  = wva(wl_.swin[7].Wp_u4);  ea.W1_u4 = wva(wl_.swin[7].W1_u4);
            ea.W2_u4  = wva(wl_.swin[7].W2_u4);
            ea.We     = wva(wl_.swin[8].We);     ea.be_h2 = wva(wl_.swin[8].be_h2);
            const int b5_wins = ea.nwx * ea.nwy;
            if (b5_wins <= 512) {
                if (!do_launch(sh_exp_128_96_wpw1_u4_, UINT(b5_wins), 1, 1, &ea, sizeof(ea), sw_rd, 1, sw_wr, 1)) return false;
            } else {
                if (!do_launch(sh_exp_128_96_u4_, UINT((b5_wins + 1) / 2), 1, 1, &ea, sizeof(ea), sw_rd, 1, sw_wr, 1)) return false;
            }
        }

        // dec2+expand1
        {
            auto [oxd2, oyd2] = o("dec2");
            CubinSwinExpandArgs ea{};
            ea.x_in = act_va(off_e2_); ea.skip_in = act_va(off_skip2_); ea.e_out = act_va(off_e1_);
            ea.H = H2; ea.W = W2; ea.H_out = H; ea.W_out = W; ea.ox = oxd2; ea.oy = oyd2;
            ea.nwx = (W2 + oxd2 + 3) / 4; ea.nwy = (H2 + oyd2 + 3) / 4;
            fill_swin(ea, wl_.swin[8]);
            ea.Wqk_u4 = wva(wl_.swin[8].Wqk_u4); ea.Wv_u4 = wva(wl_.swin[8].Wv_u4); ea.Wp_u4 = wva(wl_.swin[8].Wp_u4);
            ea.W1_u4  = wva(wl_.swin[8].W1_u4);  ea.W2_u4 = wva(wl_.swin[8].W2_u4);
            ea.We     = wva(wl_.swin[9].We);     ea.be_h2 = wva(wl_.swin[9].be_h2);
            if (!do_launch(sh_exp_96_64_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea), sw_rd, 1, sw_wr, 1)) return false;
        }

        // 3. dec1+dec0
        {
            auto [oxd1, oyd1] = o("dec1");
            CubinDec1Dec0Args da{};
            da.x_in = act_va(off_e1_); da.skip_in = act_va(off_skip1_);
            fill_swin(da, wl_.swin[9]);
            da.Wqk_u4 = wva(wl_.swin[9].Wqk_u4); da.Wv_u4 = wva(wl_.swin[9].Wv_u4); da.Wp_u4 = wva(wl_.swin[9].Wp_u4);
            da.W1_u4  = wva(wl_.swin[9].W1_u4);  da.W2_u4 = wva(wl_.swin[9].W2_u4);
            da.d_motion_col = act_va(off_motion_col_); da.out_rf0 = act_va(off_rf0_);
            da.d_exp = act_va(off_exp_);
            da.dec0_W = wva(wl_.w_dec0_W); da.dec0_b_h2 = wva(wl_.w_dec0_b_h2); da.dec0_tab = wva(wl_.w_dec0_tab);
            da.h_col = h_col; da.h_latent_prev = tex_latent_[cur_p].h_tex; da.s_latent_out = tex_latent_[nxt_p].s_uav;
            da.H = H; da.W = W; da.ox = oxd1; da.oy = oyd1;
            da.nwx = (W + oxd1 + 3) / 4; da.nwy = (H + oyd1 + 3) / 4;
            da.rw = rw_; da.rh = rh_; da.dw = dw_; da.dh = dh_;
            da.col_bx = col_bx; da.col_by = col_by;
            da.inv_col_w = inv_col_w; da.inv_col_h = inv_col_h;
            da.inv_rw = inv_rw; da.inv_rh = inv_rh;
            da.jx = jx; da.jy = jy; da.jpx = jpx; da.jpy = jpy;
            da.inv_pre_exp = inv_pre_exp; da.reset = reset ? 1 : 0; da.decode_srgb = decode_srgb;
            NVDX_ObjectHandle rd[] = { h_weights_buf_, hr_col, tex_latent_[cur_p].h_res };
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_latent_[nxt_p].h_res };
            if (!do_launch(decode_srgb ? sh_dec1_dec0_sdr_ : sh_dec1_dec0_hdr_, UINT((da.nwx * da.nwy + 1) / 2), 1, 1, &da, sizeof(da), rd, 3, wr, 2)) return false;
        }

        // 4. post_recon
        {
            CubinPostReconArgs pa{};
            pa.in_rf0 = act_va(off_rf0_);
            pa.d_motion_col = act_va(off_motion_col_);
            pa.disp_out_4b = act_va(off_disp_4b_); pa.d_exp = act_va(off_exp_);
            pa.h_col = h_col; pa.h_hist_prev = tex_hist_[cur_p].h_tex;
            pa.s_hist_out = tex_hist_[nxt_p].s_uav; pa.s_reduced_out = tex_reduced_.s_uav;
            pa.rw = rw_; pa.rh = rh_; pa.dw = dw_; pa.dh = dh_;
            pa.col_bx = col_bx; pa.col_by = col_by;
            pa.inv_col_w = inv_col_w; pa.inv_col_h = inv_col_h;
            pa.inv_dw = inv_dw; pa.inv_dh = inv_dh;
            pa.rx = float(rw_) / float(dw_); pa.ry = float(rh_) / float(dh_);
            pa.jx = jx; pa.jy = jy; pa.s_param = wl_.post_s; pa.inv_pre_exp = inv_pre_exp;
            pa.reset = reset ? 1 : 0; pa.decode_srgb = decode_srgb;
            NVDX_ObjectHandle rd[] = { hr_col, tex_hist_[cur_p].h_res };
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_hist_[nxt_p].h_res, tex_reduced_.h_res };
            if (!do_launch(decode_srgb ? sh_post_recon_sdr_ : sh_post_recon_hdr_, UINT((dw_ + 31) / 32), UINT((dh_ + 15) / 16), 1, &pa, sizeof(pa), rd, 2, wr, 3)) return false;
        }

        // 5. output_filter -> D3D11 output UAV (or internal fallback -> CopySubresourceRegion)
        {
            CubinOutputFilterArgs oa{};
            oa.disp_4b = act_va(off_disp_4b_); oa.d_exp = act_va(off_exp_);
            oa.s_out = s_out; oa.out_bx = eff_out_bx; oa.out_by = eff_out_by; oa.out_fmt_kind = out_fmt_kind;
            oa.dw = dw_; oa.dh = dh_; oa.ow = ow_; oa.oh = oh_;
            oa.pre_exp = pre_exp; oa.encode_srgb = encode_srgb;
            oa.h_hist_out = tex_hist_[nxt_p].h_tex; oa.pad0 = 0;
            for (int i = 0; i < 5; ++i) {
                oa.w_even[i] = wl_.fwt.w_even[i];
                oa.w_odd[i]  = wl_.fwt.w_odd[i];
            }
            NVDX_ObjectHandle sh_out = sh_output_filter_gen_;
            if (!encode_srgb) {
                if (out_fmt_kind == 0) sh_out = sh_output_filter_hdr_f16_;
                else if (out_fmt_kind == 1) sh_out = sh_output_filter_hdr_r11_;
            }
            NVDX_ObjectHandle rd[] = { h_act_buf_, tex_hist_[nxt_p].h_res };
            NVDX_ObjectHandle wr[] = { hr_out };
            if (!do_launch(sh_out, UINT((ow_ + 31) / 32), UINT((oh_ + 15) / 16), 1, &oa, sizeof(oa), rd, 2, wr, 1)) return false;
        }

        if (use_fallback_out) {
            D3D11_BOX box{ 0, 0, 0, UINT(ow_), UINT(oh_), 1 };
            launch_ctx->CopySubresourceRegion(r_out, 0, out_bx, out_by, 0, uav_out_fallback_.Get(), 0, &box);
        }

        ping_ = nxt_p;
        prev_jx_ = jx;
        prev_jy_ = jy;
        frame_idx_++;
        return true;
    }

    void destroy() {
        auto& api = NvapiD3D11CubinApi::get();
        if (dev_ && api.available() && api.Destroy) {
            NVDX_ObjectHandle* shs[] = {
                &sh_clear_, &sh_exp_fused_hdr_, &sh_exp_fused_sdr_, &sh_exp_finish_,
                &sh_enc0_hdr_, &sh_enc0_sdr_,
                &sh_swin_c64_, &sh_merge1_enc2_u4_, &sh_merge2_b0_u4_, &sh_merge2_b0_wpw1_u4_,
                &sh_swin_c128_u4_, &sh_swin_c128_wpw1_u4_, &sh_exp_128_96_u4_, &sh_exp_128_96_wpw1_u4_, &sh_exp_96_64_u4_,
                &sh_dec1_dec0_hdr_, &sh_dec1_dec0_sdr_,
                &sh_post_recon_hdr_, &sh_post_recon_sdr_,
                &sh_output_filter_hdr_f16_, &sh_output_filter_hdr_r11_, &sh_output_filter_gen_
            };
            for (auto* p : shs) {
                if (*p) { api.Destroy(dev_, *p); *p = nullptr; }
            }
        }
        auto clr_tex = [](TempTex& t) {
            t.uav.Reset(); t.srv.Reset(); t.tex.Reset();
            t.h_res = nullptr; t.h_tex = 0; t.s_uav = 0;
        };
        clr_tex(tex_hist_[0]); clr_tex(tex_hist_[1]); clr_tex(tex_reduced_);
        clr_tex(tex_mhist_[0]); clr_tex(tex_mhist_[1]);
        clr_tex(tex_latent_[0]); clr_tex(tex_latent_[1]);
        uav_out_fallback_.Reset();
        act_buf_.Reset(); h_act_buf_ = nullptr; act_base_va_ = 0;
        for (auto& fv : view_ring_) {
            fv.srv_col.Reset(); fv.srv_dep.Reset(); fv.srv_mv.Reset(); fv.srv_exp.Reset(); fv.uav_out.Reset();
        }
        view_ring_idx_ = 0;
        weights_buf_.Reset(); h_weights_buf_ = nullptr; w_base_va_ = 0;
        smp_linear_.Reset(); smp_point_.Reset();
        smp_linear_drv_ = smp_point_drv_ = 0;
        dev_ = nullptr;
        rw_ = rh_ = ow_ = oh_ = 0;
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
    int rw_ = 0, rh_ = 0, fw_ = 0, fh_ = 0, ow_ = 0, oh_ = 0, dw_ = 0, dh_ = 0;
    int ping_ = 0, frame_idx_ = 0;
    int32_t last_launch_status_ = 0;
    bool used_imm_ctx_ = false;
    bool last_used_fallback_out_ = false;
    uint32_t last_h_col_ = 0, last_s_out_ = 0;
    bool needs_clear_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    PackedWeightLayout wl_{};

    NVDX_ObjectHandle sh_clear_ = nullptr, sh_exp_fused_hdr_ = nullptr, sh_exp_fused_sdr_ = nullptr, sh_exp_finish_ = nullptr;
    NVDX_ObjectHandle sh_enc0_hdr_ = nullptr, sh_enc0_sdr_ = nullptr;
    NVDX_ObjectHandle sh_swin_c64_ = nullptr, sh_merge1_enc2_u4_ = nullptr, sh_merge2_b0_u4_ = nullptr, sh_merge2_b0_wpw1_u4_ = nullptr;
    NVDX_ObjectHandle sh_swin_c128_u4_ = nullptr, sh_swin_c128_wpw1_u4_ = nullptr, sh_exp_128_96_u4_ = nullptr, sh_exp_128_96_wpw1_u4_ = nullptr, sh_exp_96_64_u4_ = nullptr;
    NVDX_ObjectHandle sh_dec1_dec0_hdr_ = nullptr, sh_dec1_dec0_sdr_ = nullptr;
    NVDX_ObjectHandle sh_post_recon_hdr_ = nullptr, sh_post_recon_sdr_ = nullptr;
    NVDX_ObjectHandle sh_output_filter_hdr_f16_ = nullptr, sh_output_filter_hdr_r11_ = nullptr, sh_output_filter_gen_ = nullptr;

    ComPtr<ID3D11Buffer> weights_buf_;
    NVDX_ObjectHandle h_weights_buf_ = nullptr;
    uint64_t w_base_va_ = 0;

    ComPtr<ID3D11Buffer> act_buf_;
    NVDX_ObjectHandle h_act_buf_ = nullptr;
    uint64_t act_base_va_ = 0;
    uint64_t off_motion_col_ = 0, off_rf0_ = 0, off_disp_4b_ = 0;
    uint64_t off_exp_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0, off_bsync_ = 0;
    uint64_t off_enc0_ = 0, off_skip1_ = 0, off_skip2_ = 0, off_b0_ = 0, off_b1_ = 0, off_e2_ = 0, off_e1_ = 0;

    TempTex tex_hist_[2], tex_reduced_, tex_mhist_[2], tex_latent_[2];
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

    bool pack_and_upload_weights(const ModelM& m) {
        auto& api = NvapiD3D11CubinApi::get();
        std::vector<uint8_t> blob;
        pack_model_weights_blob(m, blob, wl_);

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

} // namespace bpm
