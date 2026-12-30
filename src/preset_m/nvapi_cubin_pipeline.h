#pragma once
// Pure D3D12 + NVAPI Native CUBIN Execution Pipeline for Blackwell SM 12.0 Preset M.
// Dispatches all 15 Preset M kernels directly onto the game's ID3D12GraphicsCommandList
// with zero CopyIn, zero CopyOut, zero split_queue, zero shared_fence, and zero SetDescriptorHeaps.

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include "cubin_args.h"
#include "nvapi_weights_pack.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace bpm {

#ifndef BPM_V13B_SKIP_MASK
#define BPM_V13B_SKIP_MASK 0
#endif

// =============================================================================
// 1. Dynamic nvapi64.dll Loader for D3D12 CUBIN + CUDA Texture/Surface Interop
// =============================================================================
class NvapiCubinApi {
public:
    using NvU32 = uint32_t;
    using NvAPI_Status = int32_t;
    using NVDX_ObjectHandle = void*;

    using PFN_QueryInterface = void* (__cdecl*)(NvU32);
    using PFN_Initialize = NvAPI_Status (__cdecl*)(void);
    using PFN_CreateCubinWithName = NvAPI_Status (__cdecl*)(
        ID3D12Device*, const void*, NvU32, NvU32, NvU32, NvU32, const char*, NVDX_ObjectHandle*);
    using PFN_CreateCubinEx = NvAPI_Status (__cdecl*)(
        ID3D12Device*, const void*, NvU32, NvU32, NvU32, NvU32, NvU32, const char*, NVDX_ObjectHandle*);
    using PFN_LaunchCubin = NvAPI_Status (__cdecl*)(
        ID3D12GraphicsCommandList*, NVDX_ObjectHandle, NvU32, NvU32, NvU32, const void*, NvU32);
    using PFN_DestroyCubin = NvAPI_Status (__cdecl*)(ID3D12Device*, NVDX_ObjectHandle);
    using PFN_GetCudaTex = NvAPI_Status (__cdecl*)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*);
    using PFN_GetCudaSurf = NvAPI_Status (__cdecl*)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*);
    using PFN_EnumPhysicalGPUs = NvAPI_Status (__cdecl*)(void* handles[64], NvU32* count);
    using PFN_GetGpuCoreCount = NvAPI_Status (__cdecl*)(void* handle, NvU32* cores);

    PFN_CreateCubinWithName CreateWithName = nullptr;
    PFN_CreateCubinEx       CreateEx       = nullptr;
    PFN_LaunchCubin         Launch         = nullptr;
    PFN_DestroyCubin        Destroy        = nullptr;
    PFN_GetCudaTex          GetTex         = nullptr;
    PFN_GetCudaSurf         GetSurf        = nullptr;
    PFN_EnumPhysicalGPUs    EnumGPUs       = nullptr;
    PFN_GetGpuCoreCount     GetCoreCount   = nullptr;

    static NvapiCubinApi& get() {
        static NvapiCubinApi inst;
        return inst;
    }

    bool available() const { return ready_; }

private:
    bool ready_ = false;

    NvapiCubinApi() {
        HMODULE nv = GetModuleHandleW(L"nvapi64.dll");
        if (!nv) nv = LoadLibraryW(L"nvapi64.dll");
        if (!nv) return;
        auto qi = reinterpret_cast<PFN_QueryInterface>(GetProcAddress(nv, "nvapi_QueryInterface"));
        if (!qi) return;
        auto NvInit    = reinterpret_cast<PFN_Initialize>(qi(0x0150E828u));
        CreateWithName = reinterpret_cast<PFN_CreateCubinWithName>(qi(0x1DC7261Fu));
        CreateEx       = reinterpret_cast<PFN_CreateCubinEx>(qi(0x3151211Bu));
        Launch         = reinterpret_cast<PFN_LaunchCubin>(qi(0x5C52BB86u));
        Destroy        = reinterpret_cast<PFN_DestroyCubin>(qi(0x7FB785BAu));
        GetTex         = reinterpret_cast<PFN_GetCudaTex>(qi(0x80403FC9u));
        GetSurf        = reinterpret_cast<PFN_GetCudaSurf>(qi(0x48F5B2EEu));
        EnumGPUs       = reinterpret_cast<PFN_EnumPhysicalGPUs>(qi(0xE5AC921Fu));
        GetCoreCount   = reinterpret_cast<PFN_GetGpuCoreCount>(qi(0xC7026A87u));
        if (!NvInit || !CreateWithName || !Launch || !Destroy || !GetTex || !GetSurf) return;
        if (NvInit() != 0) return;
        ready_ = true;
    }
};

// =============================================================================
// 2. DXGI Format Mapping for Direct SRV / UAV Views
// =============================================================================
inline DXGI_FORMAT to_srv_format(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R32G32B32A32_TYPELESS: return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case DXGI_FORMAT_R32G32_TYPELESS:       return DXGI_FORMAT_R32G32_FLOAT;
        case DXGI_FORMAT_R16G16_TYPELESS:       return DXGI_FORMAT_R16G16_FLOAT;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:  return DXGI_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:     return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:     return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT:             return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:  return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:     return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_R16_TYPELESS:
        case DXGI_FORMAT_D16_UNORM:             return DXGI_FORMAT_R16_UNORM;
        default:                                return fmt;
    }
}

inline bool is_srgb_dxgi(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
}

inline bool to_uav_format_and_kind(DXGI_FORMAT fmt, DXGI_FORMAT& uav_fmt, int& kind, bool& fmt_is_srgb) {
    fmt_is_srgb = is_srgb_dxgi(fmt);
    switch (fmt) {
        case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: uav_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT; kind = 0; return true;
        case DXGI_FORMAT_R11G11B10_FLOAT:       uav_fmt = DXGI_FORMAT_R11G11B10_FLOAT;    kind = 1; return true;
        case DXGI_FORMAT_R10G10B10A2_UNORM:
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:  uav_fmt = DXGI_FORMAT_R10G10B10A2_UNORM;  kind = 2; return true;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:     uav_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;     kind = 3; return true;
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:     uav_fmt = DXGI_FORMAT_B8G8R8A8_UNORM;     kind = 4; return true;
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_R32G32B32A32_TYPELESS: uav_fmt = DXGI_FORMAT_R32G32B32A32_FLOAT; kind = 5; return true;
        case DXGI_FORMAT_R16G16B16A16_UNORM:    uav_fmt = DXGI_FORMAT_R16G16B16A16_UNORM; kind = 6; return true;
        default:                                return false;
    }
}

// =============================================================================
// 3. Native D3D12 NVAPI CUBIN Pipeline
// =============================================================================
class NvapiCubinPipeline {
public:
    template <typename T> using ComPtr = Microsoft::WRL::ComPtr<T>;
    using NVDX_ObjectHandle = NvapiCubinApi::NVDX_ObjectHandle;
    using NvU32 = NvapiCubinApi::NvU32;

    ~NvapiCubinPipeline() { destroy(); }

    bool init(ID3D12Device* dev, const ModelM& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size) {
        destroy();
        auto& api = NvapiCubinApi::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;

        // 1. Create SM 12.0 CUBIN compute shaders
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
            { &sh_swin_b1_b4_persist_,    "bpm_swin_b1_b4_persist",    256, 1, 1 },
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
            if (api.CreateWithName(dev_, cubin_data, cubin_size,
                                   sp.bx, sp.by, sp.bz, sp.name, sp.dst) != 0 || !*sp.dst) {
                destroy();
                return false;
            }
        }

        // Query SM count for deadlock-free persistent b1..b4 grid
        num_sms_ = 0;
        if (api.EnumGPUs && api.GetCoreCount) {
            void* gpus[64]{};
            NvU32 gcnt = 0, cores = 0;
            if (api.EnumGPUs(gpus, &gcnt) == 0 && gcnt > 0 && api.GetCoreCount(gpus[0], &cores) == 0) {
                if (cores >= 1024 && (cores % 128) == 0) {
                    int sms = int(cores / 128);
                    if (sms >= 8 && sms <= 256) num_sms_ = sms;
                }
            }
        }

        // 2. Pack & upload all ModelM weights into a single D3D12 DEFAULT buffer
        if (!pack_and_upload_weights(model)) {
            destroy();
            return false;
        }

        // 3. Create SHADER_VISIBLE SRV/UAV heap (256 slots: 0..15 internal, 16..255 persistent handle cache) + Sampler heap
        srv_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        smp_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 256;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv_heap_)))) { destroy(); return false; }
        cache_gen_ = next_cache_gen();
        next_cache_slot_ = 16;

        D3D12_DESCRIPTOR_HEAP_DESC sd{};
        sd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        sd.NumDescriptors = 4;
        sd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev_->CreateDescriptorHeap(&sd, IID_PPV_ARGS(&smp_heap_)))) { destroy(); return false; }

        {
            D3D12_SAMPLER_DESC smp{};
            smp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            smp.AddressU = smp.AddressV = smp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            smp.MaxAnisotropy = 1;
            smp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            smp.MinLOD = 0.0f;
            smp.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&smp, smp_cpu(0));

            smp.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            smp.MaxLOD = 0.0f;
            dev_->CreateSampler(&smp, smp_cpu(1));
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
        auto& api = NvapiCubinApi::get();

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
        // Persistent per-frame inputs/scalars
        alloc_off(off_motion_col_, rpx * 16);
        alloc_off(off_exp_,        8);
        alloc_off(off_exp_sum_,    4);
        alloc_off(off_exp_cnt_,    4);
        alloc_off(off_bsync_,      256);

        // Non-overlapping activation lifetimes (cuts VRAM by ~45% at 1440p/4K!):
        //   Phase 1 (Swin U-Net): enc0 (dead after enc1) aliased by e1 (live dec2..dec1),
        //                         skip1 (live enc1..dec1), skip2 (live enc2..dec2),
        //                         b0/b1/e2 (live b0..dec2).
        //   Phase 2 (dec1+dec0 -> post_recon): rf0 written by dec1_dec0 (aliases skip2..e2).
        //   Phase 3 (post_recon -> output_filter): disp_4b written by post_recon (aliases enc0..skip1).
        const size_t swin_base = cur;
        alloc_off(off_enc0_,  size_t(H)  * W  * 64);
        off_e1_ = off_enc0_; // e1 only written in dec2 after enc0 is consumed by enc1
        alloc_off(off_skip1_, size_t(H)  * W  * 64);
        const size_t post_rf0_base = cur;
        alloc_off(off_skip2_, size_t(H2) * W2 * 96);
        alloc_off(off_b0_,    size_t(H4) * W4 * 128);
        alloc_off(off_b1_,    size_t(H4) * W4 * 128);
        alloc_off(off_e2_,    size_t(H2) * W2 * 96);
        const size_t swin_end = cur;

        off_rf0_ = post_rf0_base; // skip2..e2 are dead before dec1_dec0 writes rf0
        const size_t rf0_end = post_rf0_base + align256(rpx * 16);

        // disp_4b is written by post_recon AFTER dec1_dec0 finishes reading e1/skip1;
        // must not overlap rf0! Place at swin_base if disp_4b fits before rf0, else after rf0.
        const size_t disp_sz = align256(size_t(dw_) * dh_ * 4);
        if (swin_base + disp_sz <= post_rf0_base) {
            off_disp_4b_ = swin_base;
            cur = std::max(swin_end, rf0_end);
        } else {
            off_disp_4b_ = rf0_end;
            cur = std::max(swin_end, rf0_end + disp_sz);
        }

        act_buf_.Reset();
        {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, cur, 1, 1, 1,
                                   DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&act_buf_)))) {
                return false;
            }
            act_base_va_ = act_buf_->GetGPUVirtualAddress();
        }

        auto make_uav_tex = [&](ComPtr<ID3D12Resource>& r, int w, int h, DXGI_FORMAT fmt, int srv_slot, int uav_slot,
                                NvU32& h_tex, NvU32& h_surf) -> bool {
            r.Reset();
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, UINT64(w), UINT(h), 1, 1,
                                   fmt, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&r)))) {
                return false;
            }
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = fmt;
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            dev_->CreateShaderResourceView(r.Get(), &sd, srv_cpu(srv_slot));

            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = fmt;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev_->CreateUnorderedAccessView(r.Get(), nullptr, &ud, srv_cpu(uav_slot));

            if (api.GetTex(dev_, srv_cpu(srv_slot), smp_cpu(0), &h_tex) != 0) return false;
            if (api.GetSurf(dev_, srv_cpu(uav_slot), &h_surf) != 0) return false;
            return true;
        };

        if (!make_uav_tex(tex_hist_[0],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM, 0, 7,  h_hist_[0],   s_hist_[0]))   return false;
        if (!make_uav_tex(tex_hist_[1],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM, 1, 8,  h_hist_[1],   s_hist_[1]))   return false;
        if (!make_uav_tex(tex_reduced_,   dw_ >> 1, dh_ >> 1, DXGI_FORMAT_R10G10B10A2_UNORM, 2, 9,  h_reduced_,   s_reduced_))   return false;
        if (!make_uav_tex(tex_mhist_[0],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT,      3, 10, h_mhist_[0],  s_mhist_[0]))  return false;
        if (!make_uav_tex(tex_mhist_[1],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT,      4, 11, h_mhist_[1],  s_mhist_[1]))  return false;
        if (!make_uav_tex(tex_latent_[0], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM,    5, 12, h_latent_[0], s_latent_[0])) return false;
        if (!make_uav_tex(tex_latent_[1], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM,    6, 13, h_latent_[1], s_latent_[1])) return false;

        ping_ = 0;
        needs_clear_ = true;
        frame_idx_ = 0;
        prev_jx_ = 0.0f;
        prev_jy_ = 0.0f;
        return true;
    }

    bool evaluate(
        ID3D12GraphicsCommandList* cmd,
        ID3D12Resource* r_col, ID3D12Resource* r_dep, ID3D12Resource* r_mv, ID3D12Resource* r_out, ID3D12Resource* r_exp,
        UINT col_bx, UINT col_by, UINT dep_bx, UINT dep_by, UINT mv_bx, UINT mv_by, UINT out_bx, UINT out_by,
        int rw, int rh, int ow, int oh, int mv_w, int mv_h,
        float jx, float jy, float mv_sx, float mv_sy, float pre_exp, float exp_scale,
        bool is_hdr, bool mv_low_res, bool mv_jittered, bool depth_inverted, bool auto_exposure, bool reset,
        ID3D12QueryHeap* ts_heap = nullptr, UINT ts_base = 0)
    {
        auto& api = NvapiCubinApi::get();
        if (!cmd || !r_col || !r_dep || !r_mv || !r_out) return false;

        D3D12_RESOURCE_DESC dc   = r_col->GetDesc();
        D3D12_RESOURCE_DESC dd   = r_dep->GetDesc();
        D3D12_RESOURCE_DESC dm   = r_mv->GetDesc();
        D3D12_RESOURCE_DESC dout = r_out->GetDesc();
        if ((dout.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) == 0) return false;

        DXGI_FORMAT out_uav_fmt = DXGI_FORMAT_UNKNOWN;
        int out_fmt_kind = 0;
        bool out_is_srgb = false;
        if (!to_uav_format_and_kind(dout.Format, out_uav_fmt, out_fmt_kind, out_is_srgb)) return false;

        if (!ensure_resolution(rw, rh, ow, oh)) return false;

        // Zero-ref per-resource NVAPI handle cache (avoids 4x CreateSRV/UAV + 4x GetCudaTex/Surf every frame!)
        struct CachedHandle {
            uint64_t gen;
            uint64_t w;
            uint32_t h;
            uint32_t fmt;
            NvU32    handle;
            uint32_t pad;
        };
        static const GUID kSrvCacheGuid = { 0x7A5B0D22u, 0x9E3Cu, 0x4F42u, { 0xA2, 0x8B, 0x4D, 0xC3, 0x66, 0x21, 0x5F, 0x01 } };
        static const GUID kUavCacheGuid = { 0x7A5B0D22u, 0x9E3Cu, 0x4F42u, { 0xA2, 0x8B, 0x4D, 0xC3, 0x66, 0x21, 0x5F, 0x02 } };

        auto alloc_cache_slot = [&]() -> int {
            if (next_cache_slot_ >= 256) {
                cache_gen_ = next_cache_gen();
                next_cache_slot_ = 16;
            }
            return next_cache_slot_++;
        };

        auto get_or_make_srv = [&](ID3D12Resource* res, const D3D12_RESOURCE_DESC& rdesc, NvU32& h_out) -> bool {
            DXGI_FORMAT vfmt = to_srv_format(rdesc.Format);
            CachedHandle ch{};
            UINT sz = sizeof(ch);
            if (SUCCEEDED(res->GetPrivateData(kSrvCacheGuid, &sz, &ch)) && sz == sizeof(ch) &&
                ch.gen == cache_gen_ && ch.w == rdesc.Width && ch.h == rdesc.Height && ch.fmt == uint32_t(vfmt)) {
                h_out = ch.handle;
                return true;
            }
            int slot = alloc_cache_slot();
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = vfmt;
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            dev_->CreateShaderResourceView(res, &sd, srv_cpu(slot));
            if (api.GetTex(dev_, srv_cpu(slot), smp_cpu(1), &h_out) != 0) return false;
            ch = { cache_gen_, rdesc.Width, rdesc.Height, uint32_t(vfmt), h_out, 0u };
            res->SetPrivateData(kSrvCacheGuid, sizeof(ch), &ch);
            return true;
        };

        auto get_or_make_uav = [&](ID3D12Resource* res, const D3D12_RESOURCE_DESC& rdesc, DXGI_FORMAT ufmt, NvU32& s_handle) -> bool {
            CachedHandle ch{};
            UINT sz = sizeof(ch);
            if (SUCCEEDED(res->GetPrivateData(kUavCacheGuid, &sz, &ch)) && sz == sizeof(ch) &&
                ch.gen == cache_gen_ && ch.w == rdesc.Width && ch.h == rdesc.Height && ch.fmt == uint32_t(ufmt)) {
                s_handle = ch.handle;
                return true;
            }
            int slot = alloc_cache_slot();
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = ufmt;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev_->CreateUnorderedAccessView(res, nullptr, &ud, srv_cpu(slot));
            if (api.GetSurf(dev_, srv_cpu(slot), &s_handle) != 0) return false;
            ch = { cache_gen_, rdesc.Width, rdesc.Height, uint32_t(ufmt), s_handle, 0u };
            res->SetPrivateData(kUavCacheGuid, sizeof(ch), &ch);
            return true;
        };

        NvU32 h_col = 0, h_dep = 0, h_mv = 0, h_exp = 0, s_out = 0;
        if (!get_or_make_srv(r_col, dc, h_col)) return false;
        if (!get_or_make_srv(r_dep, dd, h_dep)) return false;
        if (!get_or_make_srv(r_mv,  dm, h_mv))  return false;
        bool has_ext_exp = (!auto_exposure && r_exp != nullptr);
        if (has_ext_exp) {
            D3D12_RESOURCE_DESC de = r_exp->GetDesc();
            if (!get_or_make_srv(r_exp, de, h_exp)) has_ext_exp = false;
        }
        if (!get_or_make_uav(r_out, dout, out_uav_fmt, s_out)) return false;

        const int cur_p = ping_;
        const int nxt_p = ping_ ^ 1;
        auto trans = [](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
            D3D12_RESOURCE_BARRIER rb{};
            rb.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            rb.Transition.pResource = r;
            rb.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            rb.Transition.StateBefore = a;
            rb.Transition.StateAfter = b;
            return rb;
        };
        auto uav_bar = [&](ID3D12Resource* r = nullptr) {
            D3D12_RESOURCE_BARRIER ub{};
            ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            ub.UAV.pResource = r;
            cmd->ResourceBarrier(1, &ub);
        };
        last_launch_status_ = 0;
        last_launch_stage_ = "ok";
        auto launch_ok = [&](NVDX_ObjectHandle sh, UINT gx, UINT gy, UINT gz, const void* p, UINT sz, const char* stg) -> bool {
            auto st = api.Launch(cmd, sh, gx, gy, gz, p, sz);
            if (st != 0) {
                last_launch_status_ = int(st);
                last_launch_stage_ = stg;
                return false;
            }
            return true;
        };

        if (!weights_uploaded_ && weights_upload_buf_) {
            cmd->CopyBufferRegion(weights_buf_.Get(), 0, weights_upload_buf_.Get(), 0, weights_blob_sz_);
            D3D12_RESOURCE_BARRIER wb = trans(weights_buf_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(1, &wb);
            weights_uploaded_ = true;
        } else if (weights_uploaded_ && weights_upload_buf_ && frame_idx_ >= 4) {
            weights_upload_buf_.Reset();
        }

        if (needs_clear_) {
            CubinClearTemporalArgs ca{};
            ca.d_exp     = act_va(off_exp_);
            ca.d_exp_sum = act_va(off_exp_sum_);
            ca.d_exp_cnt = act_va(off_exp_cnt_);
            ca.d_bsync   = act_va(off_bsync_);
            persist_sense_ = 0u;
            ca.s_hist0   = s_hist_[0];
            ca.s_hist1   = s_hist_[1];
            ca.s_reduced = s_reduced_;
            ca.s_mhist0  = s_mhist_[0];
            ca.s_mhist1  = s_mhist_[1];
            ca.s_latent0 = s_latent_[0];
            ca.s_latent1 = s_latent_[1];
            ca.dw = dw_; ca.dh = dh_; ca.rw = rw_; ca.rh = rh_;
            int mw = std::max(dw_, rw_), mh = std::max(dh_, rh_);
            if (!launch_ok(sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca), "bpm_clear")) return false;

            D3D12_RESOURCE_BARRIER b[5]{};
            b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[0].UAV.pResource = nullptr;
            b[1] = trans(tex_hist_[cur_p].Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[2] = trans(tex_reduced_.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[3] = trans(tex_mhist_[cur_p].Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[4] = trans(tex_latent_[cur_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(5, b);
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

        auto mark_ts = [&](UINT slot) {
            if (ts_heap) cmd->EndQuery(ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, ts_base + slot);
        };

        // 0. Exposure (1-pass fused auto-exposure when enabled; finish-only otherwise)
        mark_ts(0);
        if (auto_exposure) {
            CubinExpFusedArgs ea{};
            ea.d_exp_sum   = act_va(off_exp_sum_);
            ea.d_exp_cnt   = act_va(off_exp_cnt_);
            ea.d_exp       = act_va(off_exp_);
            ea.h_col       = h_col;
            ea.col_bx      = col_bx; ea.col_by = col_by;
            ea.rw          = rw_;    ea.rh     = rh_;
            ea.inv_col_w   = inv_col_w;
            ea.inv_col_h   = inv_col_h;
            ea.inv_pre_exp = inv_pre_exp;
            ea.alpha       = 0.18f;
            ea.reset       = reset ? 1 : 0;
            if (!launch_ok(decode_srgb ? sh_exp_fused_sdr_ : sh_exp_fused_hdr_, 16, 1, 1, &ea, sizeof(ea), "bpm_exp_fused")) return false;
            uav_bar(act_buf_.Get());
        } else {
            CubinExpFinishArgs fa{};
            fa.d_exp_sum    = act_va(off_exp_sum_);
            fa.d_exp        = act_va(off_exp_);
            fa.h_ext_exp    = h_exp;
            fa.use_auto_exp = 0;
            fa.has_ext_exp  = has_ext_exp ? 1 : 0;
            fa.rw = rw_; fa.rh = rh_;
            fa.alpha = 0.18f; fa.exp_scale = exp_scale;
            fa.reset = reset ? 1 : 0;
            if (!launch_ok(sh_exp_finish_, 1, 1, 1, &fa, sizeof(fa), "bpm_exp_finish")) return false;
            uav_bar(act_buf_.Get());
        }
        mark_ts(1);

        const int H = fh_ / 2, W = fw_ / 2;
        const int H2 = H / 2, W2 = W / 2, H4 = H / 4, W4 = W / 4;
        const int parity = frame_idx_ & 1;

        // 1. enc0_fused (plus hide tex_reduced_ SRV->UAV transition behind Swin!)
        {
            CubinEnc0Args ea{};
            ea.d_motion_col = act_va(off_motion_col_);
            ea.d_exp = act_va(off_exp_); ea.d_enc0 = act_va(off_enc0_);
            ea.d_W = wva(w_enc0_W_); ea.d_b_h2 = wva(w_enc0_b_h2_); ea.d_T_tab = wva(w_enc0_T_);
            ea.h_col = h_col; ea.h_dep = h_dep; ea.h_mv = h_mv;
            ea.h_reduced = h_reduced_; ea.h_mhist_prev = h_mhist_[cur_p]; ea.h_latent_prev = h_latent_[cur_p];
            ea.s_mhist_out = s_mhist_[nxt_p];
            ea.rw = rw_; ea.rh = rh_; ea.fw = fw_; ea.fh = fh_; ea.dw = dw_; ea.dh = dh_; ea.mv_w = mv_w; ea.mv_h = mv_h;
            ea.col_bx = col_bx; ea.col_by = col_by; ea.dep_bx = dep_bx; ea.dep_by = dep_by; ea.mv_bx = mv_bx; ea.mv_by = mv_by;
            ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_dep_w = inv_dep_w; ea.inv_dep_h = inv_dep_h;
            ea.inv_mv_w  = inv_mv_w;  ea.inv_mv_h  = inv_mv_h;
            ea.inv_dw = inv_dw; ea.inv_dh = inv_dh; ea.inv_rw = inv_rw; ea.inv_rh = inv_rh;
            ea.jx = jx; ea.jy = jy; ea.jpx = jpx; ea.jpy = jpy;
            ea.sigma1 = sigma1_; ea.sigma2 = sigma2_;
            ea.kx = float(dw_) / float(rw_); ea.ky = float(dh_) / float(rh_);
            ea.inv_kx = float(rw_) / float(dw_); ea.inv_ky = float(rh_) / float(dh_);
            ea.sc_mv = sigma1_ * (540.0f / float(rh_));
            ea.mv_sx = eff_mv_sx; ea.mv_sy = eff_mv_sy; ea.mv_jit_dx = jit_dx; ea.mv_jit_dy = jit_dy;
            ea.inv_pre_exp = inv_pre_exp;
            ea.reset = reset ? 1 : 0; ea.frame = frame_idx_ & 7;
            ea.depth_inverted = depth_inverted ? 1 : 0; ea.decode_srgb = decode_srgb;
            UINT ntx = UINT((W + 3) / 4), nty = UINT((H + 3) / 4);
            if (!launch_ok(decode_srgb ? sh_enc0_sdr_ : sh_enc0_hdr_, UINT((ntx * nty + 3u) / 4u), 1, 1, &ea, sizeof(ea), "bpm_enc0")) return false;
            D3D12_RESOURCE_BARRIER eb[2]{};
            eb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; eb[0].UAV.pResource = act_buf_.Get();
            eb[1] = trans(tex_reduced_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd->ResourceBarrier(2, eb);
            mark_ts(2);
        }

        // 2. 10-Stage Swin U-Net
        auto o = [&](const char* nm) { return window_offset_m(nm, parity); };
        auto fill_swin = [&](auto& dst, const SwinOffsets& s) {
            dst.gamma1_h2 = wva(s.gamma1_h2); dst.gamma2_h2 = wva(s.gamma2_h2);
            dst.B_h2      = wva(s.B_h2);      dst.bp_h2     = wva(s.bp_h2);
            dst.b1_h2     = wva(s.b1_h2);     dst.b2_h2     = wva(s.b2_h2);
        };

        // enc1 (C=64, 1 warp @ 20w/SM, u4) -> fused merge1+enc2 (64->96, u4)
        {
            auto [ox, oy] = o("enc1");
            CubinSwinBlockArgs sa{};
            sa.x_in = act_va(off_enc0_); sa.skip_in = 0; sa.x_out = act_va(off_skip1_);
            sa.H = H; sa.W = W; sa.ox = ox; sa.oy = oy;
            sa.nwx = (W + ox + 3) / 4; sa.nwy = (H + oy + 3) / 4;
            fill_swin(sa, swin_[0]);
            sa.Wqk_u4 = wva(swin_[0].Wqk_u4); sa.Wv_u4 = wva(swin_[0].Wv_u4); sa.Wp_u4 = wva(swin_[0].Wp_u4);
            sa.W1_u4  = wva(swin_[0].W1_u4);  sa.W2_u4 = wva(swin_[0].W2_u4);
            if (!launch_ok(sh_swin_c64_, UINT((sa.nwx * sa.nwy + 1) / 2), 1, 1, &sa, sizeof(sa), "bpm_enc1")) return false;
            uav_bar(act_buf_.Get());
            mark_ts(3);
            mark_ts(4); // merge1 fused into enc2

            auto [ox2, oy2] = o("enc2");
            CubinMergeSwinArgs ma{};
            ma.s_in = act_va(off_skip1_); ma.x_out = act_va(off_skip2_);
            ma.H_in = H; ma.W_in = W; ma.H = H2; ma.W = W2; ma.ox = ox2; ma.oy = oy2;
            ma.nwx = (W2 + ox2 + 3) / 4; ma.nwy = (H2 + oy2 + 3) / 4;
            ma.Wm = wva(swin_[0].Wm); ma.bm_h2 = wva(swin_[0].bm_h2);
            fill_swin(ma, swin_[1]);
            ma.Wqk_u4 = wva(swin_[1].Wqk_u4); ma.Wv_u4 = wva(swin_[1].Wv_u4); ma.Wp_u4 = wva(swin_[1].Wp_u4);
            ma.W1_u4  = wva(swin_[1].W1_u4);  ma.W2_u4 = wva(swin_[1].W2_u4);
            if (!launch_ok(sh_merge1_enc2_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma), "bpm_enc2")) return false;
            uav_bar(act_buf_.Get());
            mark_ts(5);
        }

        // Fused merge2+b0 (96->128, u4) -> b1..b4 (C=128, u4) -> Fused b5+expand2
        {
            mark_ts(6); // merge2 fused into b0
            auto [ox0, oy0] = o("b0");
            CubinMergeSwinArgs ma{};
            ma.s_in = act_va(off_skip2_); ma.x_out = act_va(off_b1_);
            ma.H_in = H2; ma.W_in = W2; ma.H = H4; ma.W = W4; ma.ox = ox0; ma.oy = oy0;
            ma.nwx = (W4 + ox0 + 3) / 4; ma.nwy = (H4 + oy0 + 3) / 4;
            ma.Wm = wva(swin_[1].Wm); ma.bm_h2 = wva(swin_[1].bm_h2);
            fill_swin(ma, swin_[2]);
            ma.Wqk_u4 = wva(swin_[2].Wqk_u4); ma.Wv_u4 = wva(swin_[2].Wv_u4); ma.Wp_u4 = wva(swin_[2].Wp_u4);
            ma.W1_u4  = wva(swin_[2].W1_u4);  ma.W2_u4 = wva(swin_[2].W2_u4);
            const int b0_wins = ma.nwx * ma.nwy;
            if (b0_wins <= 512) {
                if (!launch_ok(sh_merge2_b0_wpw1_u4_, UINT(b0_wins), 1, 1, &ma, sizeof(ma), "bpm_b0_wpw1")) return false;
            } else {
                if (!launch_ok(sh_merge2_b0_u4_, UINT((b0_wins + 1) / 2), 1, 1, &ma, sizeof(ma), "bpm_b0")) return false;
            }
            uav_bar(act_buf_.Get());
            mark_ts(7);
        }

        uint64_t cur_va = act_va(off_b1_), nxt_va = act_va(off_b0_);
        const char* bnames[6] = {"b0", "b1", "b2", "b3", "b4", "b5"};
        for (int i = 1; i < 5; ++i) {
            if ((BPM_V13B_SKIP_MASK & (1 << i)) != 0) {
                mark_ts(UINT(7 + i));
                continue;
            }
            auto [ox, oy] = o(bnames[i]);
            CubinSwinBlockU4Args ba{};
            ba.x_in = cur_va; ba.x_out = nxt_va;
            ba.H = H4; ba.W = W4; ba.ox = ox; ba.oy = oy;
            ba.nwx = (W4 + ox + 3) / 4; ba.nwy = (H4 + oy + 3) / 4;
            fill_swin(ba, swin_[2 + i]);
            ba.Wqk_u4 = wva(swin_[2 + i].Wqk_u4); ba.Wv_u4 = wva(swin_[2 + i].Wv_u4);
            ba.Wp_u4  = wva(swin_[2 + i].Wp_u4);  ba.W1_u4 = wva(swin_[2 + i].W1_u4);
            ba.W2_u4  = wva(swin_[2 + i].W2_u4);
            const int bi_wins = ba.nwx * ba.nwy;
            if (bi_wins <= 512) {
                if (!launch_ok(sh_swin_c128_wpw1_u4_, UINT(bi_wins), 1, 1, &ba, sizeof(ba), "bpm_b1_b4_wpw1")) return false;
            } else {
                if (!launch_ok(sh_swin_c128_u4_, UINT((bi_wins + 1) / 2), 1, 1, &ba, sizeof(ba), "bpm_b1_b4")) return false;
            }
            uav_bar(act_buf_.Get());
            mark_ts(UINT(7 + i));
            std::swap(cur_va, nxt_va);
        }
        {
            auto [ox5, oy5] = o("b5");
            CubinSwinExpandU4Args ea{};
            ea.x_in = cur_va; ea.e_out = act_va(off_e2_);
            ea.H = H4; ea.W = W4; ea.H_out = H2; ea.W_out = W2; ea.ox = ox5; ea.oy = oy5;
            ea.nwx = (W4 + ox5 + 3) / 4; ea.nwy = (H4 + oy5 + 3) / 4;
            fill_swin(ea, swin_[7]);
            ea.Wqk_u4 = wva(swin_[7].Wqk_u4); ea.Wv_u4 = wva(swin_[7].Wv_u4);
            ea.Wp_u4  = wva(swin_[7].Wp_u4);  ea.W1_u4 = wva(swin_[7].W1_u4);
            ea.W2_u4  = wva(swin_[7].W2_u4);
            ea.We     = wva(swin_[8].We);     ea.be_h2 = wva(swin_[8].be_h2);
            const int b5_wins = ea.nwx * ea.nwy;
            if (b5_wins <= 512) {
                if (!launch_ok(sh_exp_128_96_wpw1_u4_, UINT(b5_wins), 1, 1, &ea, sizeof(ea), "bpm_b5_wpw1")) return false;
            } else {
                if (!launch_ok(sh_exp_128_96_u4_, UINT((b5_wins + 1) / 2), 1, 1, &ea, sizeof(ea), "bpm_b5")) return false;
            }
            uav_bar(act_buf_.Get());
            mark_ts(12);
        }

        // Fused dec2 + expand1 (96->64, u4, 1 warp)
        {
            auto [oxd2, oyd2] = o("dec2");
            CubinSwinExpandArgs ea{};
            ea.x_in = act_va(off_e2_); ea.skip_in = act_va(off_skip2_); ea.e_out = act_va(off_e1_);
            ea.H = H2; ea.W = W2; ea.H_out = H; ea.W_out = W; ea.ox = oxd2; ea.oy = oyd2;
            ea.nwx = (W2 + oxd2 + 3) / 4; ea.nwy = (H2 + oyd2 + 3) / 4;
            fill_swin(ea, swin_[8]);
            ea.Wqk_u4 = wva(swin_[8].Wqk_u4); ea.Wv_u4 = wva(swin_[8].Wv_u4); ea.Wp_u4 = wva(swin_[8].Wp_u4);
            ea.W1_u4  = wva(swin_[8].W1_u4);  ea.W2_u4 = wva(swin_[8].W2_u4);
            ea.We     = wva(swin_[9].We);     ea.be_h2 = wva(swin_[9].be_h2);
            if (!launch_ok(sh_exp_96_64_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea), "bpm_dec2")) return false;
            uav_bar(act_buf_.Get());
            mark_ts(13);
        }

        // 3. Fused dec1 + dec0 (1 warp, uint4 weights + concurrent TEX -> RenderFeat16B)
        {
            auto [oxd1, oyd1] = o("dec1");
            CubinDec1Dec0Args da{};
            da.x_in = act_va(off_e1_); da.skip_in = act_va(off_skip1_);
            fill_swin(da, swin_[9]);
            da.Wqk_u4 = wva(swin_[9].Wqk_u4); da.Wv_u4 = wva(swin_[9].Wv_u4); da.Wp_u4 = wva(swin_[9].Wp_u4);
            da.W1_u4  = wva(swin_[9].W1_u4);  da.W2_u4 = wva(swin_[9].W2_u4);
            da.d_motion_col = act_va(off_motion_col_); da.out_rf0 = act_va(off_rf0_);
            da.d_exp = act_va(off_exp_);
            da.dec0_W = wva(w_dec0_W_); da.dec0_b_h2 = wva(w_dec0_b_h2_); da.dec0_tab = wva(w_dec0_tab_);
            da.h_col = h_col; da.h_latent_prev = h_latent_[cur_p]; da.s_latent_out = s_latent_[nxt_p];
            da.H = H; da.W = W; da.ox = oxd1; da.oy = oyd1;
            da.nwx = (W + oxd1 + 3) / 4; da.nwy = (H + oyd1 + 3) / 4;
            da.rw = rw_; da.rh = rh_; da.dw = dw_; da.dh = dh_;
            da.col_bx = col_bx; da.col_by = col_by;
            da.inv_col_w = inv_col_w; da.inv_col_h = inv_col_h;
            da.inv_rw = inv_rw; da.inv_rh = inv_rh;
            da.jx = jx; da.jy = jy; da.jpx = jpx; da.jpy = jpy;
            da.inv_pre_exp = inv_pre_exp;
            da.reset = reset ? 1 : 0; da.decode_srgb = decode_srgb;
            if (!launch_ok(decode_srgb ? sh_dec1_dec0_sdr_ : sh_dec1_dec0_hdr_, UINT((da.nwx * da.nwy + 1) / 2), 1, 1, &da, sizeof(da), "bpm_dec1_dec0")) return false;
            uav_bar(act_buf_.Get());
            mark_ts(14);
        }

        // 4. 2-Vertical-Px/Thread Post Reconstruction (32x8 CTA)
        {
            CubinPostReconArgs pa{};
            pa.in_rf0 = act_va(off_rf0_);
            pa.d_motion_col = act_va(off_motion_col_);
            pa.disp_out_4b = act_va(off_disp_4b_); pa.d_exp = act_va(off_exp_);
            pa.h_col = h_col; pa.h_hist_prev = h_hist_[cur_p];
            pa.s_hist_out = s_hist_[nxt_p]; pa.s_reduced_out = s_reduced_;
            pa.rw = rw_; pa.rh = rh_; pa.dw = dw_; pa.dh = dh_;
            pa.col_bx = col_bx; pa.col_by = col_by;
            pa.inv_col_w = inv_col_w; pa.inv_col_h = inv_col_h;
            pa.inv_dw = inv_dw; pa.inv_dh = inv_dh;
            pa.rx = float(rw_) / float(dw_); pa.ry = float(rh_) / float(dh_);
            pa.jx = jx; pa.jy = jy; pa.s_param = post_s_; pa.inv_pre_exp = inv_pre_exp;
            pa.reset = reset ? 1 : 0; pa.decode_srgb = decode_srgb;
            NVDX_ObjectHandle sh_pr = decode_srgb ? sh_post_recon_sdr_ : sh_post_recon_hdr_;
            if (!launch_ok(sh_pr, UINT((dw_ + 31) / 32), UINT((dh_ + 15) / 16), 1, &pa, sizeof(pa), "bpm_post_recon")) return false;
            D3D12_RESOURCE_BARRIER pb[2]{};
            pb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; pb[0].UAV.pResource = act_buf_.Get();
            pb[1] = trans(tex_hist_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(2, pb);
            mark_ts(15);
        }

        // 5. 1-Pass 2D-Tiled Output Filter -> Direct D3D12 Output UAV!
        {
            CubinOutputFilterArgs oa{};
            oa.disp_4b = act_va(off_disp_4b_); oa.d_exp = act_va(off_exp_);
            oa.s_out = s_out; oa.out_bx = out_bx; oa.out_by = out_by; oa.out_fmt_kind = out_fmt_kind;
            oa.dw = dw_; oa.dh = dh_; oa.ow = ow_; oa.oh = oh_;
            oa.pre_exp = pre_exp; oa.encode_srgb = encode_srgb;
            oa.h_hist_out = h_hist_[nxt_p]; oa.pad0 = 0;
            for (int i = 0; i < 5; ++i) {
                oa.w_even[i] = fwt_.w_even[i];
                oa.w_odd[i]  = fwt_.w_odd[i];
            }
            NVDX_ObjectHandle sh_out = sh_output_filter_gen_;
            if (!encode_srgb) {
                if (out_fmt_kind == 0) sh_out = sh_output_filter_hdr_f16_;
                else if (out_fmt_kind == 1) sh_out = sh_output_filter_hdr_r11_;
            }
            if (!launch_ok(sh_out, UINT((ow_ + 31) / 32), UINT((oh_ + 15) / 16), 1, &oa, sizeof(oa), "bpm_output_filter")) return false;
        }

        // Swap temporal texture states for next frame (single batched barrier, including r_out UAV barrier)
        {
            D3D12_RESOURCE_BARRIER sb[7]{};
            sb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; sb[0].UAV.pResource = r_out;
            sb[1] = trans(tex_reduced_.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS,          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            sb[2] = trans(tex_hist_[cur_p].Get(),   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            sb[3] = trans(tex_mhist_[cur_p].Get(),  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            sb[4] = trans(tex_latent_[cur_p].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            sb[5] = trans(tex_mhist_[nxt_p].Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS,          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            sb[6] = trans(tex_latent_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(7, sb);
            mark_ts(16);
        }

        ping_ = nxt_p;
        prev_jx_ = jx;
        prev_jy_ = jy;
        frame_idx_++;
        return true;
    }

    void destroy() {
        auto& api = NvapiCubinApi::get();
        if (dev_ && api.available() && api.Destroy) {
            NVDX_ObjectHandle* shs[] = {
                &sh_clear_, &sh_exp_fused_hdr_, &sh_exp_fused_sdr_, &sh_exp_finish_,
                &sh_enc0_hdr_, &sh_enc0_sdr_,
                &sh_swin_c64_, &sh_merge1_enc2_u4_, &sh_merge2_b0_u4_, &sh_merge2_b0_wpw1_u4_,
                &sh_swin_c128_u4_, &sh_swin_c128_wpw1_u4_, &sh_swin_b1_b4_persist_, &sh_exp_128_96_u4_, &sh_exp_128_96_wpw1_u4_, &sh_exp_96_64_u4_,
                &sh_dec1_dec0_hdr_, &sh_dec1_dec0_sdr_,
                &sh_post_recon_hdr_, &sh_post_recon_sdr_,
                &sh_output_filter_hdr_f16_, &sh_output_filter_hdr_r11_, &sh_output_filter_gen_
            };
            for (auto* p : shs) {
                if (*p) { api.Destroy(dev_, *p); *p = nullptr; }
            }
        }
        tex_hist_[0].Reset(); tex_hist_[1].Reset(); tex_reduced_.Reset();
        tex_mhist_[0].Reset(); tex_mhist_[1].Reset();
        tex_latent_[0].Reset(); tex_latent_[1].Reset();
        act_buf_.Reset();
        weights_buf_.Reset();
        weights_upload_buf_.Reset();
        weights_blob_sz_ = 0;
        weights_uploaded_ = false;
        srv_heap_.Reset();
        smp_heap_.Reset();
        dev_ = nullptr;
        rw_ = rh_ = ow_ = oh_ = 0;
    }

    int rw() const { return rw_; }
    int rh() const { return rh_; }
    int ow() const { return ow_; }
    int oh() const { return oh_; }
    int frame_idx() const { return frame_idx_; }

private:
    struct SwinOffsets {
        uint64_t gamma1_h2, gamma2_h2, Wqk, Wv, B_h2, Wp, bp_h2, W1, b1_h2, W2, b2_h2;
        uint64_t Wm, bm_h2, We, be_h2;
        uint64_t Wqk_u4, Wv_u4, Wp_u4, W1_u4, W2_u4;
    };

    ID3D12Device* dev_ = nullptr;
    int rw_ = 0, rh_ = 0, fw_ = 0, fh_ = 0, ow_ = 0, oh_ = 0, dw_ = 0, dh_ = 0;
    int ping_ = 0, frame_idx_ = 0, next_cache_slot_ = 16, num_sms_ = 0;
    uint64_t cache_gen_ = 0;
    static uint64_t next_cache_gen() {
        static std::atomic<uint64_t> s_gen{1};
        return s_gen.fetch_add(1, std::memory_order_relaxed);
    }
    int last_launch_status_ = 0;
    const char* last_launch_stage_ = "ok";
    uint32_t persist_sense_ = 0u;
    bool needs_clear_ = true;
public:
    int last_launch_status() const { return last_launch_status_; }
    const char* last_launch_stage() const { return last_launch_stage_; }
private:
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    float sigma1_ = 1.0f, sigma2_ = 1.0f, post_s_ = 0.5f;
    FastFilterWeights fwt_{};

    // Shader handles
    NVDX_ObjectHandle sh_clear_ = nullptr, sh_exp_fused_hdr_ = nullptr, sh_exp_fused_sdr_ = nullptr, sh_exp_finish_ = nullptr;
    NVDX_ObjectHandle sh_enc0_hdr_ = nullptr, sh_enc0_sdr_ = nullptr;
    NVDX_ObjectHandle sh_swin_c64_ = nullptr, sh_merge1_enc2_u4_ = nullptr, sh_merge2_b0_u4_ = nullptr, sh_merge2_b0_wpw1_u4_ = nullptr;
    NVDX_ObjectHandle sh_swin_c128_u4_ = nullptr, sh_swin_c128_wpw1_u4_ = nullptr, sh_swin_b1_b4_persist_ = nullptr, sh_exp_128_96_u4_ = nullptr, sh_exp_128_96_wpw1_u4_ = nullptr, sh_exp_96_64_u4_ = nullptr;
    NVDX_ObjectHandle sh_dec1_dec0_hdr_ = nullptr, sh_dec1_dec0_sdr_ = nullptr;
    NVDX_ObjectHandle sh_post_recon_hdr_ = nullptr, sh_post_recon_sdr_ = nullptr;
    NVDX_ObjectHandle sh_output_filter_hdr_f16_ = nullptr, sh_output_filter_hdr_r11_ = nullptr, sh_output_filter_gen_ = nullptr;

    // Weight buffer & offsets
    ComPtr<ID3D12Resource> weights_buf_, weights_upload_buf_;
    size_t weights_blob_sz_ = 0;
    bool weights_uploaded_ = false;
    uint64_t w_base_va_ = 0;
    uint64_t w_enc0_W_ = 0, w_enc0_b_h2_ = 0, w_enc0_T_ = 0;
    uint64_t w_dec0_W_ = 0, w_dec0_b_h2_ = 0, w_dec0_tab_ = 0;
    SwinOffsets swin_[10]{};

    // Activation buffer & offsets
    ComPtr<ID3D12Resource> act_buf_;
    uint64_t act_base_va_ = 0;
    uint64_t off_motion_col_ = 0, off_rf0_ = 0, off_disp_4b_ = 0;
    uint64_t off_exp_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0, off_bsync_ = 0;
    uint64_t off_enc0_ = 0, off_skip1_ = 0, off_skip2_ = 0, off_b0_ = 0, off_b1_ = 0, off_e2_ = 0, off_e1_ = 0;

    // 7 native D3D12 internal temporal textures & static NVAPI handles
    ComPtr<ID3D12Resource> tex_hist_[2], tex_reduced_, tex_mhist_[2], tex_latent_[2];
    NvU32 h_hist_[2]{}, s_hist_[2]{}, h_reduced_ = 0, s_reduced_ = 0;
    NvU32 h_mhist_[2]{}, s_mhist_[2]{}, h_latent_[2]{}, s_latent_[2]{};

    ComPtr<ID3D12DescriptorHeap> srv_heap_, smp_heap_;
    UINT srv_inc_ = 0, smp_inc_ = 0;

    uint64_t wva(uint64_t off)   const { return w_base_va_ + off; }
    uint64_t act_va(uint64_t off) const { return act_base_va_ + off; }

    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu(int i) const {
        return { srv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * srv_inc_ };
    }
    D3D12_CPU_DESCRIPTOR_HANDLE smp_cpu(int i) const {
        return { smp_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * smp_inc_ };
    }

    bool pack_and_upload_weights(const ModelM& m) {
        std::vector<uint8_t> blob;
        PackedWeightLayout wl{};
        pack_model_weights_blob(m, blob, wl);
        w_enc0_W_ = wl.w_enc0_W; w_enc0_b_h2_ = wl.w_enc0_b_h2; w_enc0_T_ = wl.w_enc0_T;
        w_dec0_W_ = wl.w_dec0_W; w_dec0_b_h2_ = wl.w_dec0_b_h2; w_dec0_tab_ = wl.w_dec0_tab;
        sigma1_ = wl.sigma1; sigma2_ = wl.sigma2; post_s_ = wl.post_s; fwt_ = wl.fwt;
        for (int i = 0; i < 10; ++i) {
            swin_[i].gamma1_h2 = wl.swin[i].gamma1_h2; swin_[i].gamma2_h2 = wl.swin[i].gamma2_h2;
            swin_[i].B_h2 = wl.swin[i].B_h2; swin_[i].bp_h2 = wl.swin[i].bp_h2;
            swin_[i].b1_h2 = wl.swin[i].b1_h2; swin_[i].b2_h2 = wl.swin[i].b2_h2;
            swin_[i].Wm = wl.swin[i].Wm; swin_[i].bm_h2 = wl.swin[i].bm_h2;
            swin_[i].We = wl.swin[i].We; swin_[i].be_h2 = wl.swin[i].be_h2;
            swin_[i].Wqk_u4 = wl.swin[i].Wqk_u4; swin_[i].Wv_u4 = wl.swin[i].Wv_u4;
            swin_[i].Wp_u4 = wl.swin[i].Wp_u4; swin_[i].W1_u4 = wl.swin[i].W1_u4;
            swin_[i].W2_u4 = wl.swin[i].W2_u4;
        }
        size_t blob_sz = blob.size();

        D3D12_HEAP_PROPERTIES hp_def{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_HEAP_PROPERTIES hp_up{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, UINT64(blob_sz), 1, 1, 1,
                               DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};

        if (FAILED(dev_->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&weights_buf_)))) {
            return false;
        }
        w_base_va_ = weights_buf_->GetGPUVirtualAddress();

        weights_upload_buf_.Reset();
        if (FAILED(dev_->CreateCommittedResource(&hp_up, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&weights_upload_buf_)))) {
            return false;
        }
        void* p_up = nullptr;
        if (FAILED(weights_upload_buf_->Map(0, nullptr, &p_up))) return false;
        std::memcpy(p_up, blob.data(), blob_sz);
        weights_upload_buf_->Unmap(0, nullptr);
        weights_blob_sz_ = blob_sz;
        weights_uploaded_ = false;
        return true;
    }
};

} // namespace bpm
