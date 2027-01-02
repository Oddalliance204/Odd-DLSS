#pragma once
// Native NVAPI D3D11 CUBIN Execution Pipeline for Blackwell SM 12.0 DLSS 4.5 Preset L.
//   - Reuses the exact same preset_l_sm120.cubin & pack_model_l_weights_blob() as D3D12!
//   - Zero CUDA runtime, zero D3D11-CUDA interop, zero CPU stalls!
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d11.h>
#include <wrl/client.h>

#include "cubin_args_l.h"
#include "nvapi_weights_pack_l.h"
#include "nvapi_cubin_pipeline_l.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bpl {

using Microsoft::WRL::ComPtr;
typedef uint64_t NvU64;

struct NvapiD3D11CubinApiL {
    HMODULE hmod = nullptr;
    PFN_nvapi_QueryInterface qi = nullptr;
    bool ok = false;

    NvAPI_Status (__cdecl* Initialize)() = nullptr;
    NvAPI_Status (__cdecl* CreateCubin)(
        ID3D11Device*, const void*, NvU32, NvU32, NvU32, NvU32, const char*, NVDX_ObjectHandle*) = nullptr;
    NvAPI_Status (__cdecl* Destroy)(ID3D11Device*, NVDX_ObjectHandle) = nullptr;
    NvAPI_Status (__cdecl* GetResHandle)(ID3D11Device*, ID3D11Resource*, NVDX_ObjectHandle*) = nullptr;
    NvAPI_Status (__cdecl* GetResGpuVA)(ID3D11Device*, NVDX_ObjectHandle, NvU64*) = nullptr;
    NvAPI_Status (__cdecl* CreateSRV)(
        ID3D11Device*, ID3D11Resource*, const D3D11_SHADER_RESOURCE_VIEW_DESC*,
        ID3D11ShaderResourceView**, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* CreateUAV)(
        ID3D11Device*, ID3D11Resource*, const D3D11_UNORDERED_ACCESS_VIEW_DESC*,
        ID3D11UnorderedAccessView**, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* CreateSampler)(
        ID3D11Device*, const D3D11_SAMPLER_DESC*, ID3D11SamplerState**, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* GetTex)(ID3D11Device*, NvU32, NvU32, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* Launch)(
        ID3D11DeviceContext*, NVDX_ObjectHandle, NvU32, NvU32, NvU32,
        const void*, NvU32, NVDX_ObjectHandle*, NvU32, NVDX_ObjectHandle*, NvU32) = nullptr;

    static NvapiD3D11CubinApiL& get() {
        static NvapiD3D11CubinApiL inst;
        static bool inited = false;
        if (!inited) { inited = true; inst.load(); }
        return inst;
    }

    bool load() {
        hmod = LoadLibraryA("nvapi64.dll");
        if (!hmod) return false;
        qi = reinterpret_cast<PFN_nvapi_QueryInterface>(GetProcAddress(hmod, "nvapi_QueryInterface"));
        if (!qi) return false;
        Initialize    = reinterpret_cast<decltype(Initialize)>(qi(0x0150E828u));
        CreateCubin   = reinterpret_cast<decltype(CreateCubin)>(qi(0xB672BE19u));
        Destroy       = reinterpret_cast<decltype(Destroy)>(qi(0x01682C86u));
        GetResHandle  = reinterpret_cast<decltype(GetResHandle)>(qi(0x09D52986u));
        GetResGpuVA   = reinterpret_cast<decltype(GetResGpuVA)>(qi(0x1819B423u));
        CreateSRV     = reinterpret_cast<decltype(CreateSRV)>(qi(0x65CB431Eu));
        CreateUAV     = reinterpret_cast<decltype(CreateUAV)>(qi(0x74A497A1u));
        CreateSampler = reinterpret_cast<decltype(CreateSampler)>(qi(0x89ECA416u));
        GetTex        = reinterpret_cast<decltype(GetTex)>(qi(0x9006FA68u));
        Launch        = reinterpret_cast<decltype(Launch)>(qi(0x427E236Du));
        if (!Initialize || !CreateCubin || !Destroy || !GetResHandle || !GetResGpuVA ||
            !CreateSRV || !CreateUAV || !CreateSampler || !GetTex || !Launch) {
            return false;
        }
        ok = (Initialize() == 0);
        return ok;
    }

    bool available() const { return ok; }
};

class NvapiD3D11CubinPipelineL {
public:
    NvapiD3D11CubinPipelineL() = default;
    ~NvapiD3D11CubinPipelineL() { destroy(); }
    NvapiD3D11CubinPipelineL(const NvapiD3D11CubinPipelineL&) = delete;
    NvapiD3D11CubinPipelineL& operator=(const NvapiD3D11CubinPipelineL&) = delete;

    bool init(ID3D11Device* dev, const ModelL& model,
              const uint8_t* cubin_data, size_t cubin_size)
    {
        auto& api = NvapiD3D11CubinApiL::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;

        // 1. Samplers (LINEAR + POINT)
        {
            D3D11_SAMPLER_DESC sd{};
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
            sd.MaxLOD = D3D11_FLOAT32_MAX;
            if (api.CreateSampler(dev_, &sd, &smp_linear_, &smp_linear_drv_) != 0) return false;
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_POINT;
            if (api.CreateSampler(dev_, &sd, &smp_point_, &smp_point_drv_) != 0) return false;
        }

        // 2. Load all 22 SM 12.0 CUBIN shaders
        auto load_sh = [&](const char* name, NvU32 bx, NvU32 by, NvU32 bz, NVDX_ObjectHandle& out) -> bool {
            return api.CreateCubin(dev_, cubin_data, NvU32(cubin_size), bx, by, bz, name, &out) == 0 && out != nullptr;
        };
        if (!load_sh("bpl_clear_temporal",            16, 16, 1, sh_clear_))                 return false;
        if (!load_sh("bpl_exposure_fused_hdr",       256,  1, 1, sh_exp_fused_hdr_))         return false;
        if (!load_sh("bpl_exposure_fused_sdr",       256,  1, 1, sh_exp_fused_sdr_))         return false;
        if (!load_sh("bpl_exposure_finish",            1,  1, 1, sh_exp_finish_))            return false;
        if (!load_sh("bpl_enc0_stem_swin_hdr",       128,  1, 1, sh_enc0_hdr_))              return false;
        if (!load_sh("bpl_enc0_stem_swin_sdr",       128,  1, 1, sh_enc0_sdr_))              return false;
        if (!load_sh("bpl_merge0_enc1_u4",            32,  1, 1, sh_merge0_enc1_u4_))        return false;
        if (!load_sh("bpl_merge1_enc2_u4",            32,  1, 1, sh_merge1_enc2_u4_))        return false;
        if (!load_sh("bpl_merge2_b0_u4",              32,  1, 1, sh_merge2_b0_u4_))          return false;
        if (!load_sh("bpl_merge2_b0_wpw1_u4",         32,  1, 1, sh_merge2_b0_wpw1_u4_))     return false;
        if (!load_sh("bpl_swin_c128_u4",              32,  1, 1, sh_swin_c128_u4_))          return false;
        if (!load_sh("bpl_swin_c128_wpw1_u4",         32,  1, 1, sh_swin_c128_wpw1_u4_))     return false;
        if (!load_sh("bpl_swin_expand_128_96_u4",     32,  1, 1, sh_exp_128_96_u4_))         return false;
        if (!load_sh("bpl_swin_expand_128_96_wpw1_u4",32,  1, 1, sh_exp_128_96_wpw1_u4_))    return false;
        if (!load_sh("bpl_swin_expand_96_64_u4",      32,  1, 1, sh_exp_96_64_u4_))          return false;
        if (!load_sh("bpl_dec1_c64_u4",               32,  1, 1, sh_exp_64_32_u4_))          return false;
        if (!load_sh("bpl_dec0_swin_decode",         128,  1, 1, sh_dec0_decode_))           return false;
        if (!load_sh("bpl_post_recon_l_hdr",          32,  8, 1, sh_post_recon_hdr_))        return false;
        if (!load_sh("bpl_post_recon_l_sdr",          32,  8, 1, sh_post_recon_sdr_))        return false;
        if (!load_sh("bpl_output_filter_hdr_f16",     32,  8, 1, sh_output_filter_hdr_f16_)) return false;
        if (!load_sh("bpl_output_filter_hdr_r11",     32,  8, 1, sh_output_filter_hdr_r11_)) return false;
        if (!load_sh("bpl_output_filter_gen",         32,  8, 1, sh_output_filter_gen_))     return false;

        // 3. Pack & upload weights directly to DEFAULT D3D11 buffer
        if (!pack_and_upload_weights(model)) return false;

        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw == rw_ && rh == rh_ && ow == ow_ && oh == oh_ && act_buf_) return true;
        auto& api = NvapiD3D11CubinApiL::get();

        rw_ = rw; rh_ = rh; ow_ = ow; oh_ = oh;
        fw_ = (rw + 31) & ~31;
        fh_ = (rh + 31) & ~31;
        dw_ = (3 * ow + 1) / 2;
        dh_ = (3 * oh + 1) / 2;

        const size_t rpx = size_t(rw_) * rh_;
        const size_t fpx = size_t(fw_) * fh_;
        const size_t dpx = size_t(dw_) * dh_;
        const size_t H = fh_ / 2, W = fw_ / 2;
        const size_t H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;

        uint64_t off = 0;
        auto alloc_slice = [&](size_t bytes) -> uint64_t {
            off = (off + 255u) & ~uint64_t(255u);
            uint64_t cur = off;
            off += bytes;
            return cur;
        };
        off_motion_col_ = alloc_slice(rpx * 16);
        off_rf0_        = alloc_slice(rpx * 16);
        off_disp_4b_    = alloc_slice(dpx * 4);
        off_exp_        = alloc_slice(16);
        off_exp_sum_    = alloc_slice(16);
        off_exp_cnt_    = alloc_slice(16);
        off_skip0_      = alloc_slice(fpx * 32);
        off_e0_         = alloc_slice(H * W * 64);
        off_skip1_      = alloc_slice(H * W * 64);
        off_skip2_      = alloc_slice(H2 * W2 * 96);
        off_b0_         = alloc_slice(H4 * W4 * 128);
        off_b1_         = alloc_slice(H4 * W4 * 128);
        off_e2_         = alloc_slice(H2 * W2 * 96);
        off_e1_         = alloc_slice(H * W * 64);
        off = (off + 255u) & ~uint64_t(255u);

        act_buf_.Reset(); h_act_buf_ = nullptr; act_base_va_ = 0;
        {
            D3D11_BUFFER_DESC bd{};
            bd.ByteWidth = UINT(off);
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
            t.uav.Reset(); t.srv.Reset(); t.tex.Reset();
            t.h_res = nullptr; t.h_tex = 0; t.s_uav = 0;
            D3D11_TEXTURE2D_DESC td{};
            td.Width = UINT(w); td.Height = UINT(h);
            td.MipLevels = 1; td.ArraySize = 1;
            td.Format = fmt; td.SampleDesc.Count = 1;
            td.Usage = D3D11_USAGE_DEFAULT;
            td.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
            if (FAILED(dev_->CreateTexture2D(&td, nullptr, &t.tex))) return false;
            if (api.GetResHandle(dev_, t.tex.Get(), &t.h_res) != 0 || !t.h_res) return false;
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = fmt; sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            sd.Texture2D.MipLevels = 1;
            NvU32 srv_drv = 0;
            if (api.CreateSRV(dev_, t.tex.Get(), &sd, &t.srv, &srv_drv) != 0) return false;
            if (api.GetTex(dev_, srv_drv, smp_linear_drv_, &t.h_tex) != 0) return false;
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = fmt; ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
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
        auto& api = NvapiD3D11CubinApiL::get();
        if (!ctx || !r_col || !r_dep || !r_mv || !r_out) return false;

        ComPtr<ID3D11Texture2D> t_col, t_dep, t_mv, t_out, t_exp;
        if (FAILED(r_col->QueryInterface(IID_PPV_ARGS(&t_col)))) return false;
        if (FAILED(r_dep->QueryInterface(IID_PPV_ARGS(&t_dep)))) return false;
        if (FAILED(r_mv->QueryInterface(IID_PPV_ARGS(&t_mv))))   return false;
        if (FAILED(r_out->QueryInterface(IID_PPV_ARGS(&t_out)))) return false;

        D3D11_TEXTURE2D_DESC dc{}, dd{}, dm{}, dout{};
        t_col->GetDesc(&dc); t_dep->GetDesc(&dd); t_mv->GetDesc(&dm); t_out->GetDesc(&dout);

        DXGI_FORMAT out_uav_fmt = DXGI_FORMAT_UNKNOWN;
        int out_fmt_kind = 0;
        bool out_is_srgb = false;
        if (!to_uav_format_and_kind_l(dout.Format, out_uav_fmt, out_fmt_kind, out_is_srgb)) return false;

        if (!ensure_resolution(rw, rh, ow, oh)) return false;

        ComPtr<ID3D11ShaderResourceView> srv_col, srv_dep, srv_mv, srv_exp;
        ComPtr<ID3D11UnorderedAccessView> uav_out;
        NvU32 h_col = 0, h_dep = 0, h_mv = 0, h_exp = 0, s_out = 0;
        NVDX_ObjectHandle hr_col = nullptr, hr_dep = nullptr, hr_mv = nullptr, hr_exp = nullptr, hr_out = nullptr;

        auto make_srv = [&](ID3D11Resource* res, DXGI_FORMAT raw_fmt, ComPtr<ID3D11ShaderResourceView>& out_srv,
                            NvU32& h_tex, NVDX_ObjectHandle& h_res) -> bool {
            D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = to_srv_format_l(raw_fmt);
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
        UINT eff_out_bx = out_bx, eff_out_by = out_by;
        ID3D11Resource* dst_uav_res = r_out;
        if (use_fallback_out) {
            if (!uav_out_fallback_ || fallback_fmt_ != out_uav_fmt || fallback_w_ != ow_ || fallback_h_ != oh_) {
                uav_out_fallback_.Reset();
                D3D11_TEXTURE2D_DESC fd{};
                fd.Width = UINT(ow_); fd.Height = UINT(oh_);
                fd.MipLevels = 1; fd.ArraySize = 1;
                fd.Format = out_uav_fmt; fd.SampleDesc.Count = 1;
                fd.Usage = D3D11_USAGE_DEFAULT;
                fd.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
                if (FAILED(dev_->CreateTexture2D(&fd, nullptr, &uav_out_fallback_))) return false;
                fallback_fmt_ = out_uav_fmt; fallback_w_ = ow_; fallback_h_ = oh_;
            }
            dst_uav_res = uav_out_fallback_.Get();
            eff_out_bx = 0; eff_out_by = 0;
        }
        {
            D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = out_uav_fmt; ud.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D;
            if (api.CreateUAV(dev_, dst_uav_res, &ud, &uav_out, &s_out) != 0) return false;
            if (api.GetResHandle(dev_, dst_uav_res, &hr_out) != 0 || !hr_out) return false;
        }

        const int cur_p = ping_;
        const int nxt_p = ping_ ^ 1;

        if (needs_clear_) {
            CubinClearTemporalArgsL ca{};
            ca.d_exp     = act_va(off_exp_);
            ca.d_exp_sum = act_va(off_exp_sum_);
            ca.d_exp_cnt = act_va(off_exp_cnt_);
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
            api.Launch(ctx, sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca), nullptr, 0, wr, 8);
            needs_clear_ = false;
        }

        const int decode_srgb = (!is_hdr && !is_srgb_dxgi_l(dc.Format)) ? 1 : 0;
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
            CubinExpFusedArgsL ea{};
            ea.d_exp_sum = act_va(off_exp_sum_); ea.d_exp_cnt = act_va(off_exp_cnt_); ea.d_exp = act_va(off_exp_);
            ea.h_col = h_col; ea.col_bx = col_bx; ea.col_by = col_by;
            ea.rw = rw_; ea.rh = rh_; ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_pre_exp = inv_pre_exp; ea.alpha = 0.18f; ea.reset = reset ? 1 : 0;
            NVDX_ObjectHandle rd[] = { hr_col };
            NVDX_ObjectHandle wr[] = { h_act_buf_ };
            api.Launch(ctx, decode_srgb ? sh_exp_fused_sdr_ : sh_exp_fused_hdr_, 16, 1, 1, &ea, sizeof(ea), rd, 1, wr, 1);
        } else {
            CubinExpFinishArgsL fa{};
            fa.d_exp_sum = act_va(off_exp_sum_); fa.d_exp = act_va(off_exp_);
            fa.h_ext_exp = h_exp; fa.use_auto_exp = 0; fa.has_ext_exp = has_ext_exp ? 1 : 0;
            fa.rw = rw_; fa.rh = rh_; fa.alpha = 0.18f; fa.exp_scale = exp_scale; fa.reset = reset ? 1 : 0;
            NVDX_ObjectHandle rd[] = { hr_exp };
            NVDX_ObjectHandle wr[] = { h_act_buf_ };
            api.Launch(ctx, sh_exp_finish_, 1, 1, 1, &fa, sizeof(fa), rd, has_ext_exp ? 1 : 0, wr, 1);
        }

        const int H = fh_ / 2, W = fw_ / 2;
        const int H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
        const int parity = frame_idx_ & 1;

        auto fill_swin = [&](auto& dst, const PackedSwinOffsetsL& s) {
            dst.gamma1_h2 = wva(s.gamma1_h2); dst.gamma2_h2 = wva(s.gamma2_h2);
            dst.Wqk_u4    = wva(s.Wqk_u4);    dst.Wv_u4     = wva(s.Wv_u4);
            dst.B_h2      = wva(s.B_h2);      dst.Wp_u4     = wva(s.Wp_u4);
            dst.bp_h2     = wva(s.bp_h2);     dst.W1_u4     = wva(s.W1_u4);
            dst.b1_h2     = wva(s.b1_h2);     dst.W2_u4     = wva(s.W2_u4);
            dst.b2_h2     = wva(s.b2_h2);
        };
        NVDX_ObjectHandle sw_rd[] = { h_weights_buf_, h_act_buf_ };
        NVDX_ObjectHandle sw_wr[] = { h_act_buf_ };

        // 1. enc0_stem_swin
        {
            auto [ox0, oy0] = window_offset_l("enc0", parity);
            CubinEnc0StemSwinArgsL ea{};
            ea.d_motion_col = act_va(off_motion_col_);
            ea.d_exp        = act_va(off_exp_);
            ea.d_skip0      = act_va(off_skip0_);
            ea.stem1_W_u4   = wva(wl_.stem1_W_u4); ea.stem1_b_u4 = wva(wl_.stem1_b_u4);
            ea.stem2_W_u4   = wva(wl_.stem2_W_u4); ea.stem2_b_u4 = wva(wl_.stem2_b_u4);
            ea.d_T_tab      = wva(wl_.enc0_T);
            fill_swin(ea, wl_.swin_enc0);
            ea.h_col = h_col; ea.h_dep = h_dep; ea.h_mv = h_mv;
            ea.h_reduced = tex_reduced_.h_tex; ea.h_mhist_prev = tex_mhist_[cur_p].h_tex; ea.h_latent_prev = tex_latent_[cur_p].h_tex;
            ea.s_mhist_out = tex_mhist_[nxt_p].s_uav;
            ea.rw = rw_; ea.rh = rh_; ea.fw = fw_; ea.fh = fh_; ea.dw = dw_; ea.dh = dh_; ea.mv_w = mv_w; ea.mv_h = mv_h;
            ea.ox = ox0; ea.oy = oy0;
            ea.nwx = (fw_ + ox0 + 3) / 4; ea.nwy = (fh_ + oy0 + 3) / 4;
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
            NVDX_ObjectHandle rd[] = { h_weights_buf_, h_act_buf_, hr_col, hr_dep, hr_mv, tex_reduced_.h_res, tex_mhist_[cur_p].h_res, tex_latent_[cur_p].h_res };
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_mhist_[nxt_p].h_res };
            api.Launch(ctx, decode_srgb ? sh_enc0_sdr_ : sh_enc0_hdr_, UINT((ea.nwx * ea.nwy + 7) / 8), 1, 1, &ea, sizeof(ea), rd, 8, wr, 2);
        }

        // 2. merge0+enc1
        {
            auto [ox1, oy1] = window_offset_l("enc1", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip0_); ma.x_out = act_va(off_skip1_);
            ma.H_in = fh_; ma.W_in = fw_; ma.H = H; ma.W = W; ma.ox = ox1; ma.oy = oy1;
            ma.nwx = (W + ox1 + 3) / 4; ma.nwy = (H + oy1 + 3) / 4;
            ma.Wm = wva(wl_.swin_enc0.Wm); ma.bm_h2 = wva(wl_.swin_enc0.bm_h2);
            fill_swin(ma, wl_.swin_mid[0]);
            api.Launch(ctx, sh_merge0_enc1_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma), sw_rd, 2, sw_wr, 1);
        }

        // 3. merge1+enc2
        {
            auto [ox2, oy2] = window_offset_l("enc2", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip1_); ma.x_out = act_va(off_skip2_);
            ma.H_in = H; ma.W_in = W; ma.H = H2; ma.W = W2; ma.ox = ox2; ma.oy = oy2;
            ma.nwx = (W2 + ox2 + 3) / 4; ma.nwy = (H2 + oy2 + 3) / 4;
            ma.Wm = wva(wl_.swin_mid[0].Wm); ma.bm_h2 = wva(wl_.swin_mid[0].bm_h2);
            fill_swin(ma, wl_.swin_mid[1]);
            api.Launch(ctx, sh_merge1_enc2_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma), sw_rd, 2, sw_wr, 1);
        }

        // 4. merge2+b0 -> b1..b4 -> b5+expand2
        {
            auto [ox0, oy0] = window_offset_l("b0", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip2_); ma.x_out = act_va(off_b1_);
            ma.H_in = H2; ma.W_in = W2; ma.H = H4; ma.W = W4; ma.ox = ox0; ma.oy = oy0;
            ma.nwx = (W4 + ox0 + 3) / 4; ma.nwy = (H4 + oy0 + 3) / 4;
            ma.Wm = wva(wl_.swin_mid[1].Wm); ma.bm_h2 = wva(wl_.swin_mid[1].bm_h2);
            fill_swin(ma, wl_.swin_mid[2]);
            const int b0_wins = ma.nwx * ma.nwy;
            if (b0_wins <= 512) api.Launch(ctx, sh_merge2_b0_wpw1_u4_, UINT(b0_wins), 1, 1, &ma, sizeof(ma), sw_rd, 2, sw_wr, 1);
            else                api.Launch(ctx, sh_merge2_b0_u4_, UINT((b0_wins + 1) / 2), 1, 1, &ma, sizeof(ma), sw_rd, 2, sw_wr, 1);
        }
        uint64_t cur_va = act_va(off_b1_), nxt_va = act_va(off_b0_);
        const char* bnames[6] = {"b0", "b1", "b2", "b3", "b4", "b5"};
        for (int i = 1; i < 5; ++i) {
            auto [ox, oy] = window_offset_l(bnames[i], parity);
            CubinSwinBlockU4ArgsL ba{};
            ba.x_in = cur_va; ba.x_out = nxt_va;
            ba.H = H4; ba.W = W4; ba.ox = ox; ba.oy = oy;
            ba.nwx = (W4 + ox + 3) / 4; ba.nwy = (H4 + oy + 3) / 4;
            fill_swin(ba, wl_.swin_mid[2 + i]);
            const int bi_wins = ba.nwx * ba.nwy;
            if (bi_wins <= 512) api.Launch(ctx, sh_swin_c128_wpw1_u4_, UINT(bi_wins), 1, 1, &ba, sizeof(ba), sw_rd, 2, sw_wr, 1);
            else                api.Launch(ctx, sh_swin_c128_u4_, UINT((bi_wins + 1) / 2), 1, 1, &ba, sizeof(ba), sw_rd, 2, sw_wr, 1);
            std::swap(cur_va, nxt_va);
        }
        {
            auto [ox5, oy5] = window_offset_l("b5", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = cur_va; ea.skip_in = 0; ea.e_out = act_va(off_e2_);
            ea.H = H4; ea.W = W4; ea.H_out = H2; ea.W_out = W2; ea.ox = ox5; ea.oy = oy5;
            ea.nwx = (W4 + ox5 + 3) / 4; ea.nwy = (H4 + oy5 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[7]);
            ea.We = wva(wl_.swin_mid[8].We); ea.be_h2 = wva(wl_.swin_mid[8].be_h2);
            const int b5_wins = ea.nwx * ea.nwy;
            if (b5_wins <= 512) api.Launch(ctx, sh_exp_128_96_wpw1_u4_, UINT(b5_wins), 1, 1, &ea, sizeof(ea), sw_rd, 2, sw_wr, 1);
            else                api.Launch(ctx, sh_exp_128_96_u4_, UINT((b5_wins + 1) / 2), 1, 1, &ea, sizeof(ea), sw_rd, 2, sw_wr, 1);
        }

        // 5. dec2+expand1 & dec1+expand0
        {
            auto [oxd2, oyd2] = window_offset_l("dec2", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = act_va(off_e2_); ea.skip_in = act_va(off_skip2_); ea.e_out = act_va(off_e1_);
            ea.H = H2; ea.W = W2; ea.H_out = H; ea.W_out = W; ea.ox = oxd2; ea.oy = oyd2;
            ea.nwx = (W2 + oxd2 + 3) / 4; ea.nwy = (H2 + oyd2 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[8]);
            ea.We = wva(wl_.swin_mid[9].We); ea.be_h2 = wva(wl_.swin_mid[9].be_h2);
            api.Launch(ctx, sh_exp_96_64_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea), sw_rd, 2, sw_wr, 1);
        }
        {
            auto [oxd1, oyd1] = window_offset_l("dec1", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = act_va(off_e1_); ea.skip_in = act_va(off_skip1_); ea.e_out = act_va(off_e0_);
            ea.H = H; ea.W = W; ea.H_out = H; ea.W_out = W; ea.ox = oxd1; ea.oy = oyd1;
            ea.nwx = (W + oxd1 + 3) / 4; ea.nwy = (H + oyd1 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[9]);
            api.Launch(ctx, sh_exp_64_32_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea), sw_rd, 2, sw_wr, 1);
        }

        // 6. expand0 + dec0_swin_decode
        {
            auto [oxd0, oyd0] = window_offset_l("dec0", parity);
            CubinDec0DecodeArgsL da{};
            da.x_in = act_va(off_e0_); da.skip_in = act_va(off_skip0_);
            da.We   = wva(wl_.swin_dec0.We); da.be_h2 = wva(wl_.swin_dec0.be_h2);
            da.out_rf0 = act_va(off_rf0_);
            fill_swin(da, wl_.swin_dec0);
            da.s_latent_out = tex_latent_[nxt_p].s_uav;
            da.dec0_S = wl_.dec0_S; da.dec0_T = wl_.dec0_T;
            da.H = fh_; da.W = fw_; da.ox = oxd0; da.oy = oyd0;
            da.nwx = (fw_ + oxd0 + 3) / 4; da.nwy = (fh_ + oyd0 + 3) / 4;
            da.rw = rw_; da.rh = rh_;
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_latent_[nxt_p].h_res };
            api.Launch(ctx, sh_dec0_decode_, UINT((da.nwx * da.nwy + 7) / 8), 1, 1, &da, sizeof(da), sw_rd, 2, wr, 2);
        }

        // 7. post_recon_l
        {
            CubinPostReconArgsL pa{};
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
            NVDX_ObjectHandle rd[] = { h_act_buf_, hr_col, tex_hist_[cur_p].h_res };
            NVDX_ObjectHandle wr[] = { h_act_buf_, tex_hist_[nxt_p].h_res, tex_reduced_.h_res };
            api.Launch(ctx, decode_srgb ? sh_post_recon_sdr_ : sh_post_recon_hdr_,
                       UINT((dw_ + 31) / 32), UINT((dh_ + 15) / 16), 1, &pa, sizeof(pa), rd, 3, wr, 3);
        }

        // 8. output_filter -> D3D11 output UAV
        {
            CubinOutputFilterArgsL oa{};
            oa.disp_4b = act_va(off_disp_4b_); oa.d_exp = act_va(off_exp_);
            oa.s_out = s_out; oa.out_bx = eff_out_bx; oa.out_by = eff_out_by; oa.out_fmt_kind = out_fmt_kind;
            oa.dw = dw_; oa.dh = dh_; oa.ow = ow_; oa.oh = oh_;
            oa.pre_exp = pre_exp; oa.encode_srgb = encode_srgb;
            oa.h_hist_out = tex_hist_[nxt_p].h_tex;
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
            api.Launch(ctx, sh_out, UINT((ow_ + 31) / 32), UINT((oh_ + 15) / 16), 1, &oa, sizeof(oa), rd, 2, wr, 1);
        }

        if (use_fallback_out) {
            D3D11_BOX box{ 0, 0, 0, UINT(ow_), UINT(oh_), 1 };
            ctx->CopySubresourceRegion(r_out, 0, out_bx, out_by, 0, uav_out_fallback_.Get(), 0, &box);
        }

        ping_ = nxt_p;
        prev_jx_ = jx;
        prev_jy_ = jy;
        frame_idx_++;
        return true;
    }

    void destroy() {
        auto& api = NvapiD3D11CubinApiL::get();
        if (dev_ && api.available() && api.Destroy) {
            NVDX_ObjectHandle* shs[] = {
                &sh_clear_, &sh_exp_fused_hdr_, &sh_exp_fused_sdr_, &sh_exp_finish_,
                &sh_enc0_hdr_, &sh_enc0_sdr_,
                &sh_merge0_enc1_u4_, &sh_merge1_enc2_u4_, &sh_merge2_b0_u4_, &sh_merge2_b0_wpw1_u4_,
                &sh_swin_c128_u4_, &sh_swin_c128_wpw1_u4_,
                &sh_exp_128_96_u4_, &sh_exp_128_96_wpw1_u4_, &sh_exp_96_64_u4_, &sh_exp_64_32_u4_,
                &sh_dec0_decode_,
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
    bool needs_clear_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    PackedWeightLayoutL wl_{};

    NVDX_ObjectHandle sh_clear_ = nullptr, sh_exp_fused_hdr_ = nullptr, sh_exp_fused_sdr_ = nullptr, sh_exp_finish_ = nullptr;
    NVDX_ObjectHandle sh_enc0_hdr_ = nullptr, sh_enc0_sdr_ = nullptr;
    NVDX_ObjectHandle sh_merge0_enc1_u4_ = nullptr, sh_merge1_enc2_u4_ = nullptr;
    NVDX_ObjectHandle sh_merge2_b0_u4_ = nullptr, sh_merge2_b0_wpw1_u4_ = nullptr;
    NVDX_ObjectHandle sh_swin_c128_u4_ = nullptr, sh_swin_c128_wpw1_u4_ = nullptr;
    NVDX_ObjectHandle sh_exp_128_96_u4_ = nullptr, sh_exp_128_96_wpw1_u4_ = nullptr;
    NVDX_ObjectHandle sh_exp_96_64_u4_ = nullptr, sh_exp_64_32_u4_ = nullptr;
    NVDX_ObjectHandle sh_dec0_decode_ = nullptr;
    NVDX_ObjectHandle sh_post_recon_hdr_ = nullptr, sh_post_recon_sdr_ = nullptr;
    NVDX_ObjectHandle sh_output_filter_hdr_f16_ = nullptr, sh_output_filter_hdr_r11_ = nullptr, sh_output_filter_gen_ = nullptr;

    ComPtr<ID3D11Buffer> weights_buf_;
    NVDX_ObjectHandle h_weights_buf_ = nullptr;
    uint64_t w_base_va_ = 0;

    ComPtr<ID3D11Buffer> act_buf_;
    NVDX_ObjectHandle h_act_buf_ = nullptr;
    uint64_t act_base_va_ = 0;
    uint64_t off_motion_col_ = 0, off_rf0_ = 0, off_disp_4b_ = 0;
    uint64_t off_exp_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0;
    uint64_t off_skip0_ = 0, off_e0_ = 0, off_skip1_ = 0, off_skip2_ = 0;
    uint64_t off_b0_ = 0, off_b1_ = 0, off_e2_ = 0, off_e1_ = 0;

    TempTex tex_hist_[2], tex_reduced_, tex_mhist_[2], tex_latent_[2];
    ComPtr<ID3D11Texture2D> uav_out_fallback_;
    DXGI_FORMAT fallback_fmt_ = DXGI_FORMAT_UNKNOWN;
    int fallback_w_ = 0, fallback_h_ = 0;

    ComPtr<ID3D11SamplerState> smp_linear_, smp_point_;
    NvU32 smp_linear_drv_ = 0, smp_point_drv_ = 0;

    uint64_t wva(uint64_t off)    const { return w_base_va_ + off; }
    uint64_t act_va(uint64_t off) const { return act_base_va_ + off; }

    bool pack_and_upload_weights(const ModelL& m) {
        auto& api = NvapiD3D11CubinApiL::get();
        std::vector<uint8_t> blob;
        pack_model_l_weights_blob(m, blob, wl_);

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

} // namespace bpl
