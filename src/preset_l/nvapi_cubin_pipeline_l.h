#pragma once
// Native NVAPI D3D12 CUBIN Execution Pipeline for Blackwell SM 12.0 DLSS 4.5 Preset L.
//   - Zero CUDA runtime, zero CUDA-D3D12 interop, zero CopyIn/CopyOut, zero CPU stalls!
//   - Executes directly inside the game's ID3D12GraphicsCommandList via NvAPI_D3D12_LaunchCubinShaderEx.
//   - Pure-FP8 exact Preset L (16-17 launches/frame, 0 register spills across all kernels).
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include "cubin_args_l.h"
#include "nvapi_weights_pack_l.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace bpl {

using Microsoft::WRL::ComPtr;

// =============================================================================
// 1. Dynamic NVAPI Loader (Zero static nvapi64.lib dependency!)
// =============================================================================
typedef int32_t NvAPI_Status;
typedef uint32_t NvU32;
typedef void* NVDX_ObjectHandle;
typedef void* (__cdecl* PFN_nvapi_QueryInterface)(uint32_t id);

struct NvapiCubinApiL {
    HMODULE hmod = nullptr;
    PFN_nvapi_QueryInterface qi = nullptr;
    bool ok = false;

    NvAPI_Status (__cdecl* Initialize)() = nullptr;
    NvAPI_Status (__cdecl* CreateCubinComputeShaderWithName)(
        ID3D12Device*, const void*, NvU32, NvU32, NvU32, NvU32, const char*, NVDX_ObjectHandle*) = nullptr;
    NvAPI_Status (__cdecl* DestroyCubinComputeShader)(ID3D12Device*, NVDX_ObjectHandle) = nullptr;
    NvAPI_Status (__cdecl* GetCudaTextureObject)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* GetCudaSurfaceObject)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*) = nullptr;
    NvAPI_Status (__cdecl* LaunchCubinShader)(
        ID3D12GraphicsCommandList*, NVDX_ObjectHandle, NvU32, NvU32, NvU32,
        const void*, NvU32) = nullptr;

    static NvapiCubinApiL& get() {
        static NvapiCubinApiL inst;
        static bool inited = false;
        if (!inited) {
            inited = true;
            inst.load();
        }
        return inst;
    }

    bool load() {
        hmod = LoadLibraryA("nvapi64.dll");
        if (!hmod) return false;
        qi = reinterpret_cast<PFN_nvapi_QueryInterface>(GetProcAddress(hmod, "nvapi_QueryInterface"));
        if (!qi) return false;
        Initialize = reinterpret_cast<decltype(Initialize)>(qi(0x0150E828u));
        CreateCubinComputeShaderWithName = reinterpret_cast<decltype(CreateCubinComputeShaderWithName)>(qi(0x1DC7261Fu));
        DestroyCubinComputeShader = reinterpret_cast<decltype(DestroyCubinComputeShader)>(qi(0x7FB785BAu));
        GetCudaTextureObject = reinterpret_cast<decltype(GetCudaTextureObject)>(qi(0x80403FC9u));
        GetCudaSurfaceObject = reinterpret_cast<decltype(GetCudaSurfaceObject)>(qi(0x48F5B2EEu));
        LaunchCubinShader = reinterpret_cast<decltype(LaunchCubinShader)>(qi(0x5C52BB86u));
        if (!Initialize || !CreateCubinComputeShaderWithName || !DestroyCubinComputeShader ||
            !GetCudaTextureObject || !GetCudaSurfaceObject || !LaunchCubinShader) {
            return false;
        }
        NvAPI_Status st = Initialize();
        ok = (st == 0);
        return ok;
    }

    bool available() const { return ok; }
};

// =============================================================================
// 2. DXGI Format Helpers
// =============================================================================
inline DXGI_FORMAT to_srv_format_l(DXGI_FORMAT fmt) {
    switch (fmt) {
        case DXGI_FORMAT_R32_TYPELESS:             return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_D32_FLOAT:                return DXGI_FORMAT_R32_FLOAT;
        case DXGI_FORMAT_R32G8X24_TYPELESS:        return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:     return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        case DXGI_FORMAT_R24G8_TYPELESS:           return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_D24_UNORM_S8_UINT:        return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        case DXGI_FORMAT_R16_TYPELESS:             return DXGI_FORMAT_R16_UNORM;
        case DXGI_FORMAT_D16_UNORM:                return DXGI_FORMAT_R16_UNORM;
        case DXGI_FORMAT_R16G16B16A16_TYPELESS:    return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case DXGI_FORMAT_R16G16_TYPELESS:          return DXGI_FORMAT_R16G16_FLOAT;
        case DXGI_FORMAT_R32G32_TYPELESS:          return DXGI_FORMAT_R32G32_FLOAT;
        case DXGI_FORMAT_R32G32B32A32_TYPELESS:    return DXGI_FORMAT_R32G32B32A32_FLOAT;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:     return DXGI_FORMAT_R10G10B10A2_UNORM;
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:        return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:        return DXGI_FORMAT_B8G8R8A8_UNORM;
        default:                                   return fmt;
    }
}

inline bool is_srgb_dxgi_l(DXGI_FORMAT fmt) {
    return fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB;
}

inline bool to_uav_format_and_kind_l(DXGI_FORMAT raw_fmt, DXGI_FORMAT& uav_fmt, int& kind, bool& out_is_srgb) {
    out_is_srgb = false;
    switch (raw_fmt) {
        case DXGI_FORMAT_R16G16B16A16_FLOAT:
        case DXGI_FORMAT_R16G16B16A16_TYPELESS: uav_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT; kind = 0; return true;
        case DXGI_FORMAT_R11G11B10_FLOAT:       uav_fmt = DXGI_FORMAT_R11G11B10_FLOAT;    kind = 1; return true;
        case DXGI_FORMAT_R10G10B10A2_UNORM:
        case DXGI_FORMAT_R10G10B10A2_TYPELESS:  uav_fmt = DXGI_FORMAT_R10G10B10A2_UNORM;  kind = 2; return true;
        case DXGI_FORMAT_R8G8B8A8_UNORM:
        case DXGI_FORMAT_R8G8B8A8_TYPELESS:     uav_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;     kind = 3; return true;
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:   uav_fmt = DXGI_FORMAT_R8G8B8A8_UNORM;     kind = 3; out_is_srgb = true; return true;
        case DXGI_FORMAT_B8G8R8A8_UNORM:
        case DXGI_FORMAT_B8G8R8A8_TYPELESS:     uav_fmt = DXGI_FORMAT_B8G8R8A8_UNORM;     kind = 4; return true;
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:   uav_fmt = DXGI_FORMAT_B8G8R8A8_UNORM;     kind = 4; out_is_srgb = true; return true;
        case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_R32G32B32A32_TYPELESS: uav_fmt = DXGI_FORMAT_R32G32B32A32_FLOAT; kind = 5; return true;
        case DXGI_FORMAT_R16G16B16A16_UNORM:    uav_fmt = DXGI_FORMAT_R16G16B16A16_UNORM; kind = 6; return true;
        default: return false;
    }
}

// =============================================================================
// 3. NvapiCubinPipelineL (Native D3D12 Preset L)
// =============================================================================
class NvapiCubinPipelineL {
public:
    NvapiCubinPipelineL() = default;
    ~NvapiCubinPipelineL() { destroy(); }
    NvapiCubinPipelineL(const NvapiCubinPipelineL&) = delete;
    NvapiCubinPipelineL& operator=(const NvapiCubinPipelineL&) = delete;

    bool init(ID3D12Device* dev, const ModelL& model,
              const uint8_t* cubin_data, size_t cubin_size)
    {
        auto& api = NvapiCubinApiL::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;

        // 1. Create shader-visible descriptor heaps (256 CBV/SRV/UAV + 4 samplers)
        D3D12_DESCRIPTOR_HEAP_DESC hd{};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 256;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&desc_heap_)))) return false;
        desc_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        cache_gen_ = next_cache_gen();
        next_cache_slot_ = 16;

        D3D12_DESCRIPTOR_HEAP_DESC sd{};
        sd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
        sd.NumDescriptors = 4;
        sd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev_->CreateDescriptorHeap(&sd, IID_PPV_ARGS(&samp_heap_)))) return false;
        samp_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

        // Sampler 0: LINEAR + CLAMP, Sampler 1: POINT + CLAMP
        {
            D3D12_SAMPLER_DESC s{};
            s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            s.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&s, samp_cpu(0));
            s.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            dev_->CreateSampler(&s, samp_cpu(1));
        }

        // 2. Load all 22 SM 12.0 CUBIN compute shaders
        auto load_sh = [&](const char* name, NvU32 bx, NvU32 by, NvU32 bz, NVDX_ObjectHandle& out) -> bool {
            return api.CreateCubinComputeShaderWithName(
                dev_, cubin_data, NvU32(cubin_size), bx, by, bz, name, &out) == 0 && out != nullptr;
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

        // 3. Pack Preset L weights into a single upload buffer (copied to DEFAULT on first cmdlist!)
        if (!pack_and_stage_weights(model)) return false;

        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw == rw_ && rh == rh_ && ow == ow_ && oh == oh_ && act_buf_) return true;
        auto& api = NvapiCubinApiL::get();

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
        off_e0_         = alloc_slice(H * W * 64); // dec1_out [fh/2, fw/2, 64] (expand0 fused into dec0!)
        off_skip1_      = alloc_slice(H * W * 64);
        off_skip2_      = alloc_slice(H2 * W2 * 96);
        off_b0_         = alloc_slice(H4 * W4 * 128);
        off_b1_         = alloc_slice(H4 * W4 * 128);
        off_e2_         = alloc_slice(H2 * W2 * 96);
        off_e1_         = alloc_slice(H * W * 64);
        off = (off + 255u) & ~uint64_t(255u);

        if (off > act_buf_bytes_ || !act_buf_) {
            act_buf_.Reset();
            D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd{};
            rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rd.Width = off;
            rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
            rd.SampleDesc.Count = 1;
            rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                     IID_PPV_ARGS(&act_buf_)))) return false;
            act_buf_bytes_ = off;
            act_base_va_ = act_buf_->GetGPUVirtualAddress();
        }

        auto make_uav_tex = [&](ComPtr<ID3D12Resource>& res, int w, int h, DXGI_FORMAT fmt,
                                UINT srv_slot, UINT uav_slot, NvU32& h_tex, NvU32& s_uav) -> bool {
            res.Reset();
            D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_DEFAULT };
            D3D12_RESOURCE_DESC rd{};
            rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            rd.Width = UINT64(w); rd.Height = UINT(h);
            rd.DepthOrArraySize = 1; rd.MipLevels = 1;
            rd.Format = fmt; rd.SampleDesc.Count = 1;
            rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                     IID_PPV_ARGS(&res)))) return false;
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = fmt;
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            dev_->CreateShaderResourceView(res.Get(), &sd, desc_cpu(srv_slot));
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = fmt;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev_->CreateUnorderedAccessView(res.Get(), nullptr, &ud, desc_cpu(uav_slot));
            if (api.GetCudaTextureObject(dev_, desc_cpu(srv_slot), samp_cpu(0), &h_tex) != 0) return false;
            if (api.GetCudaSurfaceObject(dev_, desc_cpu(uav_slot), &s_uav) != 0) return false;
            return true;
        };

        if (!make_uav_tex(tex_hist_[0],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM,  0,  1, h_hist_[0],   s_hist_[0]))   return false;
        if (!make_uav_tex(tex_hist_[1],   dw_,      dh_,      DXGI_FORMAT_R10G10B10A2_UNORM,  2,  3, h_hist_[1],   s_hist_[1]))   return false;
        if (!make_uav_tex(tex_reduced_,   dw_ >> 1, dh_ >> 1, DXGI_FORMAT_R10G10B10A2_UNORM,  4,  5, h_reduced_,   s_reduced_))   return false;
        if (!make_uav_tex(tex_mhist_[0],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT,       6,  7, h_mhist_[0],  s_mhist_[0]))  return false;
        if (!make_uav_tex(tex_mhist_[1],  rw_,      rh_,      DXGI_FORMAT_R16G16_FLOAT,       8,  9, h_mhist_[1],  s_mhist_[1]))  return false;
        if (!make_uav_tex(tex_latent_[0], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM,    10, 11, h_latent_[0], s_latent_[0])) return false;
        if (!make_uav_tex(tex_latent_[1], rw_,      rh_,      DXGI_FORMAT_R8G8B8A8_SNORM,    12, 13, h_latent_[1], s_latent_[1])) return false;

        ping_ = 0;
        needs_clear_ = true;
        frame_idx_ = 0;
        prev_jx_ = 0.0f;
        prev_jy_ = 0.0f;
        return true;
    }

    // Record Preset L onto the game's active D3D12 command list.
    // Optional ts_heap (18 slots) records per-stage GPU timestamps.
    bool evaluate(
        ID3D12GraphicsCommandList* cmd,
        ID3D12Resource* r_col, ID3D12Resource* r_dep, ID3D12Resource* r_mv, ID3D12Resource* r_out, ID3D12Resource* r_exp,
        UINT col_bx, UINT col_by, UINT dep_bx, UINT dep_by, UINT mv_bx, UINT mv_by, UINT out_bx, UINT out_by,
        int rw, int rh, int ow, int oh, int mv_w, int mv_h,
        float jx, float jy, float mv_sx, float mv_sy, float pre_exp, float exp_scale,
        bool is_hdr, bool mv_low_res, bool mv_jittered, bool depth_inverted, bool auto_exposure, bool reset,
        ID3D12QueryHeap* ts_heap = nullptr)
    {
        auto& api = NvapiCubinApiL::get();
        if (!cmd || !r_col || !r_dep || !r_mv || !r_out) return false;

        D3D12_RESOURCE_DESC dc = r_col->GetDesc();
        D3D12_RESOURCE_DESC dd = r_dep->GetDesc();
        D3D12_RESOURCE_DESC dm = r_mv->GetDesc();
        D3D12_RESOURCE_DESC dout = r_out->GetDesc();

        DXGI_FORMAT out_uav_fmt = DXGI_FORMAT_UNKNOWN;
        int out_fmt_kind = 0;
        bool out_is_srgb = false;
        if (!to_uav_format_and_kind_l(dout.Format, out_uav_fmt, out_fmt_kind, out_is_srgb)) return false;

        if (!ensure_resolution(rw, rh, ow, oh)) return false;

        // Upload packed weights to DEFAULT GPU buffer once
        if (!weights_uploaded_) {
            cmd->CopyBufferRegion(weights_buf_.Get(), 0, weights_upload_.Get(), 0, weights_bytes_);
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = weights_buf_.Get();
            b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            b.Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            cmd->ResourceBarrier(1, &b);
            weights_uploaded_ = true;
        }

        // Zero-ref per-resource NVAPI handle cache (240 slots, avoids per-frame CreateSRV/UAV & ring wrap)
        struct CachedHandle {
            uint64_t gen;
            uint64_t w;
            uint32_t h;
            uint32_t fmt;
            NvU32    handle;
            uint32_t pad;
        };
        static const GUID kSrvCacheGuidL = { 0x9C4E1F33u, 0x2B7Au, 0x4D81u, { 0xB5, 0x19, 0x7E, 0x04, 0xC1, 0x88, 0x3A, 0x11 } };
        static const GUID kUavCacheGuidL = { 0x9C4E1F33u, 0x2B7Au, 0x4D81u, { 0xB5, 0x19, 0x7E, 0x04, 0xC1, 0x88, 0x3A, 0x12 } };

        auto alloc_cache_slot = [&]() -> UINT {
            if (next_cache_slot_ >= 256u) {
                cache_gen_ = next_cache_gen();
                next_cache_slot_ = 16u;
            }
            return next_cache_slot_++;
        };

        auto get_or_make_srv = [&](ID3D12Resource* res, const D3D12_RESOURCE_DESC& rdesc, NvU32& h_out) -> bool {
            DXGI_FORMAT vfmt = to_srv_format_l(rdesc.Format);
            CachedHandle ch{};
            UINT sz = sizeof(ch);
            if (SUCCEEDED(res->GetPrivateData(kSrvCacheGuidL, &sz, &ch)) && sz == sizeof(ch) &&
                ch.gen == cache_gen_ && ch.w == rdesc.Width && ch.h == rdesc.Height && ch.fmt == uint32_t(vfmt)) {
                h_out = ch.handle;
                return true;
            }
            UINT slot = alloc_cache_slot();
            D3D12_SHADER_RESOURCE_VIEW_DESC sd{};
            sd.Format = vfmt;
            sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sd.Texture2D.MipLevels = 1;
            dev_->CreateShaderResourceView(res, &sd, desc_cpu(slot));
            if (api.GetCudaTextureObject(dev_, desc_cpu(slot), samp_cpu(1), &h_out) != 0) return false;
            ch = { cache_gen_, rdesc.Width, rdesc.Height, uint32_t(vfmt), h_out, 0u };
            res->SetPrivateData(kSrvCacheGuidL, sizeof(ch), &ch);
            return true;
        };

        auto get_or_make_uav = [&](ID3D12Resource* res, const D3D12_RESOURCE_DESC& rdesc, DXGI_FORMAT ufmt, NvU32& s_handle) -> bool {
            CachedHandle ch{};
            UINT sz = sizeof(ch);
            if (SUCCEEDED(res->GetPrivateData(kUavCacheGuidL, &sz, &ch)) && sz == sizeof(ch) &&
                ch.gen == cache_gen_ && ch.w == rdesc.Width && ch.h == rdesc.Height && ch.fmt == uint32_t(ufmt)) {
                s_handle = ch.handle;
                return true;
            }
            UINT slot = alloc_cache_slot();
            D3D12_UNORDERED_ACCESS_VIEW_DESC ud{};
            ud.Format = ufmt;
            ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev_->CreateUnorderedAccessView(res, nullptr, &ud, desc_cpu(slot));
            if (api.GetCudaSurfaceObject(dev_, desc_cpu(slot), &s_handle) != 0) return false;
            ch = { cache_gen_, rdesc.Width, rdesc.Height, uint32_t(ufmt), s_handle, 0u };
            res->SetPrivateData(kUavCacheGuidL, sizeof(ch), &ch);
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

        auto uav_barrier = [&](ID3D12Resource* res) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
            b.UAV.pResource = res;
            cmd->ResourceBarrier(1, &b);
        };
        auto trans = [](ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
            D3D12_RESOURCE_BARRIER b{};
            b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition.pResource = res;
            b.Transition.StateBefore = before;
            b.Transition.StateAfter = after;
            b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            return b;
        };
        auto ts = [&](UINT idx) {
            if (ts_heap) cmd->EndQuery(ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, idx);
        };

        const int cur_p = ping_;
        const int nxt_p = ping_ ^ 1;

        if (needs_clear_) {
            CubinClearTemporalArgsL ca{};
            ca.d_exp     = act_va(off_exp_);
            ca.d_exp_sum = act_va(off_exp_sum_);
            ca.d_exp_cnt = act_va(off_exp_cnt_);
            ca.s_hist0   = s_hist_[0];
            ca.s_hist1   = s_hist_[1];
            ca.s_reduced = s_reduced_;
            ca.s_mhist0  = s_mhist_[0];
            ca.s_mhist1  = s_mhist_[1];
            ca.s_latent0 = s_latent_[0];
            ca.s_latent1 = s_latent_[1];
            ca.dw = dw_; ca.dh = dh_; ca.rw = rw_; ca.rh = rh_;
            int mw = std::max(dw_, rw_), mh = std::max(dh_, rh_);
            api.LaunchCubinShader(cmd, sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca));
            D3D12_RESOURCE_BARRIER b[5]{};
            b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[0].UAV.pResource = nullptr;
            b[1] = trans(tex_hist_[cur_p].Get(),   D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[2] = trans(tex_reduced_.Get(),       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[3] = trans(tex_mhist_[cur_p].Get(),  D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[4] = trans(tex_latent_[cur_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(5, b);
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

        ts(0);
        // 0. Exposure
        if (auto_exposure) {
            CubinExpFusedArgsL ea{};
            ea.d_exp_sum = act_va(off_exp_sum_); ea.d_exp_cnt = act_va(off_exp_cnt_); ea.d_exp = act_va(off_exp_);
            ea.h_col = h_col; ea.col_bx = col_bx; ea.col_by = col_by;
            ea.rw = rw_; ea.rh = rh_; ea.inv_col_w = inv_col_w; ea.inv_col_h = inv_col_h;
            ea.inv_pre_exp = inv_pre_exp; ea.alpha = 0.18f; ea.reset = reset ? 1 : 0;
            api.LaunchCubinShader(cmd, decode_srgb ? sh_exp_fused_sdr_ : sh_exp_fused_hdr_, 16, 1, 1, &ea, sizeof(ea));
        } else {
            CubinExpFinishArgsL fa{};
            fa.d_exp_sum = act_va(off_exp_sum_); fa.d_exp = act_va(off_exp_);
            fa.h_ext_exp = h_exp; fa.use_auto_exp = 0; fa.has_ext_exp = has_ext_exp ? 1 : 0;
            fa.rw = rw_; fa.rh = rh_; fa.alpha = 0.18f; fa.exp_scale = exp_scale; fa.reset = reset ? 1 : 0;
            api.LaunchCubinShader(cmd, sh_exp_finish_, 1, 1, 1, &fa, sizeof(fa));
        }
        uav_barrier(act_buf_.Get());
        ts(1);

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

        // 1. Fused enc0: motion dilation + 20-ch dither + stem1 + stem2 + enc0_swin(C=32) -> skip0 FP8
        {
            auto [ox0, oy0] = window_offset_l("enc0", parity);
            CubinEnc0StemSwinArgsL ea{};
            ea.d_motion_col = act_va(off_motion_col_);
            ea.d_exp        = act_va(off_exp_);
            ea.d_skip0      = act_va(off_skip0_);
            ea.stem1_W_u4   = wva(wl_.stem1_W_u4);
            ea.stem1_b_u4   = wva(wl_.stem1_b_u4);
            ea.stem2_W_u4   = wva(wl_.stem2_W_u4);
            ea.stem2_b_u4   = wva(wl_.stem2_b_u4);
            ea.d_T_tab      = wva(wl_.enc0_T);
            fill_swin(ea, wl_.swin_enc0);
            ea.h_col = h_col; ea.h_dep = h_dep; ea.h_mv = h_mv;
            ea.h_reduced = h_reduced_; ea.h_mhist_prev = h_mhist_[cur_p]; ea.h_latent_prev = h_latent_[cur_p];
            ea.s_mhist_out = s_mhist_[nxt_p];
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
            UINT grid_x = UINT((ea.nwx * ea.nwy + 7) / 8); // 4 warps * 2 wins/warp = 8 wins/CTA
            api.LaunchCubinShader(cmd, decode_srgb ? sh_enc0_sdr_ : sh_enc0_hdr_, grid_x, 1, 1, &ea, sizeof(ea));
        }
        {
            D3D12_RESOURCE_BARRIER eb[2]{};
            eb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; eb[0].UAV.pResource = act_buf_.Get();
            eb[1] = trans(tex_reduced_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmd->ResourceBarrier(2, eb);
        }
        ts(2);

        // 2. Fused merge0(32->64) + enc1(C=64) -> skip1
        {
            auto [ox1, oy1] = window_offset_l("enc1", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip0_); ma.x_out = act_va(off_skip1_);
            ma.H_in = fh_; ma.W_in = fw_; ma.H = H; ma.W = W; ma.ox = ox1; ma.oy = oy1;
            ma.nwx = (W + ox1 + 3) / 4; ma.nwy = (H + oy1 + 3) / 4;
            ma.Wm = wva(wl_.swin_enc0.Wm); ma.bm_h2 = wva(wl_.swin_enc0.bm_h2);
            fill_swin(ma, wl_.swin_mid[0]);
            api.LaunchCubinShader(cmd, sh_merge0_enc1_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma));
        }
        uav_barrier(act_buf_.Get());
        ts(3);

        // 3. Fused merge1(64->96) + enc2(C=96) -> skip2
        {
            auto [ox2, oy2] = window_offset_l("enc2", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip1_); ma.x_out = act_va(off_skip2_);
            ma.H_in = H; ma.W_in = W; ma.H = H2; ma.W = W2; ma.ox = ox2; ma.oy = oy2;
            ma.nwx = (W2 + ox2 + 3) / 4; ma.nwy = (H2 + oy2 + 3) / 4;
            ma.Wm = wva(wl_.swin_mid[0].Wm); ma.bm_h2 = wva(wl_.swin_mid[0].bm_h2);
            fill_swin(ma, wl_.swin_mid[1]);
            api.LaunchCubinShader(cmd, sh_merge1_enc2_u4_, UINT((ma.nwx * ma.nwy + 1) / 2), 1, 1, &ma, sizeof(ma));
        }
        uav_barrier(act_buf_.Get());
        ts(4);

        // 4. Fused merge2(96->128) + b0(C=128)
        {
            auto [ox0, oy0] = window_offset_l("b0", parity);
            CubinMergeSwinArgsL ma{};
            ma.s_in = act_va(off_skip2_); ma.x_out = act_va(off_b1_);
            ma.H_in = H2; ma.W_in = W2; ma.H = H4; ma.W = W4; ma.ox = ox0; ma.oy = oy0;
            ma.nwx = (W4 + ox0 + 3) / 4; ma.nwy = (H4 + oy0 + 3) / 4;
            ma.Wm = wva(wl_.swin_mid[1].Wm); ma.bm_h2 = wva(wl_.swin_mid[1].bm_h2);
            fill_swin(ma, wl_.swin_mid[2]);
            const int b0_wins = ma.nwx * ma.nwy;
            if (b0_wins <= 512) {
                api.LaunchCubinShader(cmd, sh_merge2_b0_wpw1_u4_, UINT(b0_wins), 1, 1, &ma, sizeof(ma));
            } else {
                api.LaunchCubinShader(cmd, sh_merge2_b0_u4_, UINT((b0_wins + 1) / 2), 1, 1, &ma, sizeof(ma));
            }
        }
        uav_barrier(act_buf_.Get());
        ts(5);

        // 5. Bottleneck b1..b4 (C=128)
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
            if (bi_wins <= 512) {
                api.LaunchCubinShader(cmd, sh_swin_c128_wpw1_u4_, UINT(bi_wins), 1, 1, &ba, sizeof(ba));
            } else {
                api.LaunchCubinShader(cmd, sh_swin_c128_u4_, UINT((bi_wins + 1) / 2), 1, 1, &ba, sizeof(ba));
            }
            uav_barrier(act_buf_.Get());
            std::swap(cur_va, nxt_va);
            ts(5 + i);
        }

        // 6. Fused b5(C=128) + expand2(128->96)
        {
            auto [ox5, oy5] = window_offset_l("b5", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = cur_va; ea.skip_in = 0; ea.e_out = act_va(off_e2_);
            ea.H = H4; ea.W = W4; ea.H_out = H2; ea.W_out = W2; ea.ox = ox5; ea.oy = oy5;
            ea.nwx = (W4 + ox5 + 3) / 4; ea.nwy = (H4 + oy5 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[7]);
            ea.We = wva(wl_.swin_mid[8].We); ea.be_h2 = wva(wl_.swin_mid[8].be_h2);
            const int b5_wins = ea.nwx * ea.nwy;
            if (b5_wins <= 512) {
                api.LaunchCubinShader(cmd, sh_exp_128_96_wpw1_u4_, UINT(b5_wins), 1, 1, &ea, sizeof(ea));
            } else {
                api.LaunchCubinShader(cmd, sh_exp_128_96_u4_, UINT((b5_wins + 1) / 2), 1, 1, &ea, sizeof(ea));
            }
        }
        uav_barrier(act_buf_.Get());
        ts(10);

        // 7. Fused dec2(C=96) + expand1(96->64)
        {
            auto [oxd2, oyd2] = window_offset_l("dec2", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = act_va(off_e2_); ea.skip_in = act_va(off_skip2_); ea.e_out = act_va(off_e1_);
            ea.H = H2; ea.W = W2; ea.H_out = H; ea.W_out = W; ea.ox = oxd2; ea.oy = oyd2;
            ea.nwx = (W2 + oxd2 + 3) / 4; ea.nwy = (H2 + oyd2 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[8]);
            ea.We = wva(wl_.swin_mid[9].We); ea.be_h2 = wva(wl_.swin_mid[9].be_h2);
            api.LaunchCubinShader(cmd, sh_exp_96_64_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea));
        }
        uav_barrier(act_buf_.Get());
        ts(11);

        // 8. dec1(C=64, HAS_SKIP) -> dec1_out [H, W, 64] (16 MB instead of 32 MB!)
        {
            auto [oxd1, oyd1] = window_offset_l("dec1", parity);
            CubinSwinExpandArgsL ea{};
            ea.x_in = act_va(off_e1_); ea.skip_in = act_va(off_skip1_); ea.e_out = act_va(off_e0_);
            ea.H = H; ea.W = W; ea.H_out = H; ea.W_out = W; ea.ox = oxd1; ea.oy = oyd1;
            ea.nwx = (W + oxd1 + 3) / 4; ea.nwy = (H + oyd1 + 3) / 4;
            fill_swin(ea, wl_.swin_mid[9]);
            api.LaunchCubinShader(cmd, sh_exp_64_32_u4_, UINT((ea.nwx * ea.nwy + 1) / 2), 1, 1, &ea, sizeof(ea));
        }
        uav_barrier(act_buf_.Get());
        ts(12);

        // 9. Fused expand0(64->32) + dec0_swin(C=32) + direct 13-ch decode -> RenderFeat16B + s_latent_out
        {
            auto [oxd0, oyd0] = window_offset_l("dec0", parity);
            CubinDec0DecodeArgsL da{};
            da.x_in = act_va(off_e0_); da.skip_in = act_va(off_skip0_);
            da.We   = wva(wl_.swin_dec0.We); da.be_h2 = wva(wl_.swin_dec0.be_h2);
            da.out_rf0 = act_va(off_rf0_);
            fill_swin(da, wl_.swin_dec0);
            da.s_latent_out = s_latent_[nxt_p];
            da.dec0_S = wl_.dec0_S; da.dec0_T = wl_.dec0_T;
            da.H = fh_; da.W = fw_; da.ox = oxd0; da.oy = oyd0;
            da.nwx = (fw_ + oxd0 + 3) / 4; da.nwy = (fh_ + oyd0 + 3) / 4;
            da.rw = rw_; da.rh = rh_;
            UINT grid_x = UINT((da.nwx * da.nwy + 7) / 8); // 4 warps * 2 wins/warp = 8 wins/CTA
            api.LaunchCubinShader(cmd, sh_dec0_decode_, grid_x, 1, 1, &da, sizeof(da));
        }
        uav_barrier(act_buf_.Get());
        ts(13);

        // 10. Post Reconstruction (4x4 anisotropic Gaussian splat + linear-HDR history decode & blend)
        {
            CubinPostReconArgsL pa{};
            pa.in_rf0 = act_va(off_rf0_);
            pa.d_motion_col = act_va(off_motion_col_);
            pa.disp_out_4b = act_va(off_disp_4b_);
            pa.d_exp = act_va(off_exp_);
            pa.h_col = h_col; pa.h_hist_prev = h_hist_[cur_p];
            pa.s_hist_out = s_hist_[nxt_p]; pa.s_reduced_out = s_reduced_;
            pa.rw = rw_; pa.rh = rh_; pa.dw = dw_; pa.dh = dh_;
            pa.col_bx = col_bx; pa.col_by = col_by;
            pa.inv_col_w = inv_col_w; pa.inv_col_h = inv_col_h;
            pa.inv_dw = inv_dw; pa.inv_dh = inv_dh;
            pa.rx = float(rw_) / float(dw_); pa.ry = float(rh_) / float(dh_);
            pa.jx = jx; pa.jy = jy; pa.s_param = wl_.post_s; pa.inv_pre_exp = inv_pre_exp;
            pa.reset = reset ? 1 : 0; pa.decode_srgb = decode_srgb;
            api.LaunchCubinShader(cmd, decode_srgb ? sh_post_recon_sdr_ : sh_post_recon_hdr_,
                                  UINT((dw_ + 31) / 32), UINT((dh_ + 15) / 16), 1, &pa, sizeof(pa));
        }
        {
            D3D12_RESOURCE_BARRIER pb[2]{};
            pb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; pb[0].UAV.pResource = act_buf_.Get();
            pb[1] = trans(tex_hist_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(2, pb);
        }
        ts(14);

        // 11. Separable 5-tap Output Filter -> direct D3D12 output UAV
        {
            CubinOutputFilterArgsL oa{};
            oa.disp_4b = act_va(off_disp_4b_);
            oa.d_exp   = act_va(off_exp_);
            oa.s_out   = s_out; oa.out_bx = out_bx; oa.out_by = out_by; oa.out_fmt_kind = out_fmt_kind;
            oa.dw = dw_; oa.dh = dh_; oa.ow = ow_; oa.oh = oh_;
            oa.pre_exp = pre_exp; oa.encode_srgb = encode_srgb;
            oa.h_hist_out = h_hist_[nxt_p];
            for (int i = 0; i < 5; ++i) {
                oa.w_even[i] = wl_.fwt.w_even[i];
                oa.w_odd[i]  = wl_.fwt.w_odd[i];
            }
            NVDX_ObjectHandle sh_out = sh_output_filter_gen_;
            if (!encode_srgb) {
                if (out_fmt_kind == 0) sh_out = sh_output_filter_hdr_f16_;
                else if (out_fmt_kind == 1) sh_out = sh_output_filter_hdr_r11_;
            }
            api.LaunchCubinShader(cmd, sh_out, UINT((ow_ + 31) / 32), UINT((oh_ + 15) / 16), 1, &oa, sizeof(oa));
        }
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
        }
        ts(15);

        ping_ = nxt_p;
        prev_jx_ = jx;
        prev_jy_ = jy;
        frame_idx_++;
        return true;
    }

    void destroy() {
        auto& api = NvapiCubinApiL::get();
        if (dev_ && api.available() && api.DestroyCubinComputeShader) {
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
                if (*p) { api.DestroyCubinComputeShader(dev_, *p); *p = nullptr; }
            }
        }
        tex_hist_[0].Reset(); tex_hist_[1].Reset(); tex_reduced_.Reset();
        tex_mhist_[0].Reset(); tex_mhist_[1].Reset();
        tex_latent_[0].Reset(); tex_latent_[1].Reset();
        act_buf_.Reset(); act_buf_bytes_ = 0; act_base_va_ = 0;
        weights_buf_.Reset(); weights_upload_.Reset(); weights_uploaded_ = false;
        desc_heap_.Reset(); samp_heap_.Reset();
        dev_ = nullptr;
        rw_ = rh_ = ow_ = oh_ = 0;
    }

    int rw() const { return rw_; }
    int rh() const { return rh_; }
    int ow() const { return ow_; }
    int oh() const { return oh_; }
    int frame_idx() const { return frame_idx_; }

private:
    ID3D12Device* dev_ = nullptr;
    int rw_ = 0, rh_ = 0, fw_ = 0, fh_ = 0, ow_ = 0, oh_ = 0, dw_ = 0, dh_ = 0;
    int ping_ = 0, frame_idx_ = 0;
    bool needs_clear_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;
    UINT next_cache_slot_ = 16u;
    uint64_t cache_gen_ = 0;
    static uint64_t next_cache_gen() {
        static std::atomic<uint64_t> s_gen{1};
        return s_gen.fetch_add(1, std::memory_order_relaxed);
    }

    ComPtr<ID3D12DescriptorHeap> desc_heap_, samp_heap_;
    UINT desc_inc_ = 0, samp_inc_ = 0;

    PackedWeightLayoutL wl_{};
    ComPtr<ID3D12Resource> weights_buf_, weights_upload_;
    uint64_t weights_bytes_ = 0, w_base_va_ = 0;
    bool weights_uploaded_ = false;

    ComPtr<ID3D12Resource> act_buf_;
    uint64_t act_buf_bytes_ = 0, act_base_va_ = 0;
    uint64_t off_motion_col_ = 0, off_rf0_ = 0, off_disp_4b_ = 0;
    uint64_t off_exp_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0;
    uint64_t off_skip0_ = 0, off_e0_ = 0, off_skip1_ = 0, off_skip2_ = 0;
    uint64_t off_b0_ = 0, off_b1_ = 0, off_e2_ = 0, off_e1_ = 0;

    ComPtr<ID3D12Resource> tex_hist_[2], tex_reduced_, tex_mhist_[2], tex_latent_[2];
    NvU32 h_hist_[2]{}, s_hist_[2]{}, h_reduced_ = 0, s_reduced_ = 0;
    NvU32 h_mhist_[2]{}, s_mhist_[2]{}, h_latent_[2]{}, s_latent_[2]{};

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

    D3D12_CPU_DESCRIPTOR_HANDLE desc_cpu(UINT idx) const {
        auto h = desc_heap_->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(idx) * desc_inc_;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE samp_cpu(UINT idx) const {
        auto h = samp_heap_->GetCPUDescriptorHandleForHeapStart();
        h.ptr += SIZE_T(idx) * samp_inc_;
        return h;
    }
    uint64_t wva(uint64_t off)    const { return w_base_va_ + off; }
    uint64_t act_va(uint64_t off) const { return act_base_va_ + off; }

    bool pack_and_stage_weights(const ModelL& m) {
        std::vector<uint8_t> blob;
        pack_model_l_weights_blob(m, blob, wl_);
        weights_bytes_ = blob.size();

        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = weights_bytes_;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

        D3D12_HEAP_PROPERTIES hp_def{ D3D12_HEAP_TYPE_DEFAULT };
        if (FAILED(dev_->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                 IID_PPV_ARGS(&weights_buf_)))) return false;
        w_base_va_ = weights_buf_->GetGPUVirtualAddress();

        D3D12_HEAP_PROPERTIES hp_up{ D3D12_HEAP_TYPE_UPLOAD };
        if (FAILED(dev_->CreateCommittedResource(&hp_up, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                 IID_PPV_ARGS(&weights_upload_)))) return false;
        void* mapped = nullptr;
        if (FAILED(weights_upload_->Map(0, nullptr, &mapped))) return false;
        std::memcpy(mapped, blob.data(), blob.size());
        weights_upload_->Unmap(0, nullptr);
        weights_uploaded_ = false;
        return true;
    }
};

} // namespace bpl
