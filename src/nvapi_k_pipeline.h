#pragma once
// Pure D3D12 + NVAPI Native CUBIN Execution Pipeline for Blackwell SM 12.0 Preset K.
// Dispatches 14 Preset K kernels directly onto the game's ID3D12GraphicsCommandList
// with zero CopyIn, zero CopyOut, zero split_queue, zero shared_fence, and zero SetDescriptorHeaps.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include "k_cubin_args.h"
#include "k_pack_sm120.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace bpk {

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
    using PFN_LaunchCubin = NvAPI_Status (__cdecl*)(
        ID3D12GraphicsCommandList*, NVDX_ObjectHandle, NvU32, NvU32, NvU32, const void*, NvU32);
    using PFN_DestroyCubin = NvAPI_Status (__cdecl*)(ID3D12Device*, NVDX_ObjectHandle);
    using PFN_GetCudaTex = NvAPI_Status (__cdecl*)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*);
    using PFN_GetCudaSurf = NvAPI_Status (__cdecl*)(
        ID3D12Device*, D3D12_CPU_DESCRIPTOR_HANDLE, NvU32*);

    PFN_CreateCubinWithName CreateWithName = nullptr;
    PFN_LaunchCubin         Launch         = nullptr;
    PFN_DestroyCubin        Destroy        = nullptr;
    PFN_GetCudaTex          GetTex         = nullptr;
    PFN_GetCudaSurf         GetSurf        = nullptr;
    int                     sm_count       = 0;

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
        Launch         = reinterpret_cast<PFN_LaunchCubin>(qi(0x5C52BB86u));
        Destroy        = reinterpret_cast<PFN_DestroyCubin>(qi(0x7FB785BAu));
        GetTex         = reinterpret_cast<PFN_GetCudaTex>(qi(0x80403FC9u));
        GetSurf        = reinterpret_cast<PFN_GetCudaSurf>(qi(0x48F5B2EEu));
        if (!NvInit || !CreateWithName || !Launch || !Destroy || !GetTex || !GetSurf) return;
        if (NvInit() != 0) return;

        using PFN_EnumPhys = NvAPI_Status (__cdecl*)(void**, NvU32*);
        using PFN_GetCores = NvAPI_Status (__cdecl*)(void*, NvU32*);
        auto EnumPhys = reinterpret_cast<PFN_EnumPhys>(qi(0xE5AC921Fu));
        auto GetCores = reinterpret_cast<PFN_GetCores>(qi(0xC7026A87u));
        if (EnumPhys && GetCores) {
            void* gpus[64]{};
            NvU32 cnt = 0;
            if (EnumPhys(gpus, &cnt) == 0 && cnt > 0) {
                NvU32 max_cores = 0;
                for (NvU32 i = 0; i < cnt && i < 64; ++i) {
                    NvU32 c = 0;
                    if (GetCores(gpus[i], &c) == 0 && c > max_cores) max_cores = c;
                }
                if (max_cores >= 128) sm_count = int(max_cores / 128);
            }
        }
        ready_ = true;
    }
};

// =============================================================================
// 2. DXGI Format Helpers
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
// 3. Native D3D12 NVAPI CUBIN Pipeline for Model K
// =============================================================================
class NvapiKPipeline {
public:
    template <typename T> using ComPtr = Microsoft::WRL::ComPtr<T>;
    using NVDX_ObjectHandle = NvapiCubinApi::NVDX_ObjectHandle;
    using NvU32 = NvapiCubinApi::NvU32;

    static constexpr int kNumTimestamps = 15; // 14 stages -> 15 marks (0..14)

    ~NvapiKPipeline() { destroy(); }

    bool init(ID3D12Device* dev, const ModelK& model, int rw, int rh, int ow, int oh,
              const uint8_t* cubin_data, uint32_t cubin_size, bool use_fp8 = false, bool use_fast_l_tex = false,
              bool apply_fp8_heuristics = true, bool use_l_quad_tex = false, bool fast_mode = false)
    {
        destroy();
        auto& api = NvapiCubinApi::get();
        if (!dev || !api.available() || !cubin_data || cubin_size == 0) return false;
        dev_ = dev;
        use_fp8_ = use_fp8;
        fast_mode_ = fast_mode;
        use_ctap_tex_ = true;            // Always use lossless 2D Morton RGBA16F tex_ctap_ (1x hardware TEX.2D!)
        use_fast_l_tex_ = (!fast_mode && use_fast_l_tex); // Only true when cubin compiled with BPK_L_CATMULL8=1
        use_l_quad_tex_ = (!fast_mode && !use_fast_l_tex && use_l_quad_tex);
        apply_fp8_heuristics_ = apply_fp8_heuristics;

        struct ShaderSpec {
            NVDX_ObjectHandle* dst;
            const char* name;
            uint32_t bx, by, bz;
        };
        const ShaderSpec specs[] = {
            { &sh_clear_,     "bpk_clear_temporal", 16, 16, 1 },
            { &sh_expo_,      "bpk_exposure_fused", 256, 1, 1 },
            { &sh_out_color_, "bpk_out_color",          256, 1, 1 },
            { &sh_in_tiled_,  "bpk_in_tiled_color",     256, 1, 1 },
            { &sh_in_tiled_hdr_, "bpk_in_tiled_color_hdr", 256, 1, 1 },
            { &sh_stage_[0],  "bpk_stage_e0",       128, 1, 1 },
            { &sh_stage_[1],  "bpk_stage_e1",       128, 1, 1 },
            { &sh_stage_[2],  "bpk_stage_e2",       128, 1, 1 },
            { &sh_stage_[3],  "bpk_stage_e3",       128, 1, 1 },
            { &sh_stage_[4],  "bpk_stage_e4",       128, 1, 1 },
            { &sh_stage_[5],  "bpk_stage_m",        128, 1, 1 },
            { &sh_stage_[6],  "bpk_stage_d4",       128, 1, 1 },
            { &sh_stage_[7],  "bpk_stage_d3",       128, 1, 1 },
            { &sh_stage_[8],  "bpk_stage_d2",       128, 1, 1 },
            { &sh_stage_[9],  "bpk_stage_d1",       128, 1, 1 },
            { &sh_stage_[10], "bpk_stage_d0",       128, 1, 1 },
            { &sh_out_pix_,         "bpk_out_pixel_c",         128, 1, 1 },
            { &sh_out_pix_hdr_f16_, "bpk_out_pixel_c_hdr_f16", 128, 1, 1 },
        };
        for (const auto& sp : specs) {
            if (api.CreateWithName(dev_, cubin_data, cubin_size, sp.bx, sp.by, sp.bz, sp.name, sp.dst) != 0 || !*sp.dst) {
                destroy();
                return false;
            }
        }
        // Optional specialized HDR R11G11B10_FLOAT fast output kernel (Alan Wake 2 / Northlight!)
        {
            NVDX_ObjectHandle h_r11 = nullptr;
            if (api.CreateWithName(dev_, cubin_data, cubin_size, 128, 1, 1, "bpk_out_pixel_c_hdr_r11g11b10", &h_r11) == 0 && h_r11) {
                sh_out_pix_hdr_r11_ = h_r11;
            }
        }
        // Optional Option B (Preset A) Turbo kernels (1-tap Pre + Zero-L 5-tap CR Output)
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

        persist_ctas_ = (api.sm_count >= 12) ? std::min(32, std::max(12, api.sm_count - 2)) : 16;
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

        // Descriptor heaps: 0..15 internal, 16..255 persistent game SRV/UAV handle cache (240 slots)
        srv_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        smp_inc_ = dev_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
        {
            D3D12_DESCRIPTOR_HEAP_DESC hd{};
            hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
            hd.NumDescriptors = 256;
            hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv_heap_)))) { destroy(); return false; }
        }
        cache_gen_ = next_cache_gen();
        next_cache_slot_ = 16;
        {
            D3D12_DESCRIPTOR_HEAP_DESC sd{};
            sd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            sd.NumDescriptors = 4;
            sd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
            if (FAILED(dev_->CreateDescriptorHeap(&sd, IID_PPV_ARGS(&smp_heap_)))) { destroy(); return false; }
            D3D12_SAMPLER_DESC smp{};
            smp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
            smp.AddressU = smp.AddressV = smp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            smp.MaxAnisotropy = 1;
            smp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
            smp.MinLOD = 0.0f; smp.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&smp, smp_cpu(0));
            smp.Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
            smp.MaxLOD = 0.0f;
            dev_->CreateSampler(&smp, smp_cpu(1));
        }

        if (!ensure_resolution(rw, rh, ow, oh)) { destroy(); return false; }
        return true;
    }

    bool ensure_resolution(int rw, int rh, int ow, int oh) {
        if (rw_ == rw && rh_ == rh && ow_ == ow && oh_ == oh && act_buf_) return true;
        auto& api = NvapiCubinApi::get();

        // Model K histories are at output/base resolution; only reallocate if output/base or max render grows
        bool need_act_realloc  = (ow_ != ow || oh_ != oh || rw > max_rw_ || rh > max_rh_ || !act_buf_);
        bool need_hist_realloc = (ow_ != ow || oh_ != oh || !tex_Hc_[0] || need_act_realloc);
        bool need_ctap_realloc = use_ctap_tex_ && (rw_ != rw || rh_ != rh || !tex_ctap_);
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
            alloc_off(off_X0_,        std::max(lv_tok(0) * 16 * 2, size_t(2 * Bh_) * (2 * Bw_) * 4));
            off_head_pix_ = off_X0_; // head_pix is only written by d0 long after X0 is consumed by e0!
            alloc_off(off_S_[0],      lv_tok(0) * 32 * 2);
            alloc_off(off_S_[1],      lv_tok(1) * 64 * 2);
            alloc_off(off_S_[2],      lv_tok(2) * 64 * 2);
            alloc_off(off_S_[3],      lv_tok(3) * 96 * 2);
            alloc_off(off_S_[4],      lv_tok(4) * 128 * 2);
            size_t scratch_sz = std::max(lv_tok(1) * 64 * 2, lv_tok(2) * 96 * 2);
            alloc_off(off_A_,         scratch_sz);
            alloc_off(off_B_,         scratch_sz);

            act_buf_.Reset();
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

        if (!sync_buf_) {
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
            D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256, 1, 1, 1,
                                   DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                   D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                                                     D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&sync_buf_)))) {
                return false;
            }
            sync_va_ = sync_buf_->GetGPUVirtualAddress();
        }

        auto make_uav_tex = [&](ComPtr<ID3D12Resource>& r, int w, int h, DXGI_FORMAT fmt,
                                int srv_slot, int uav_slot, int smp_idx, NvU32& h_tex, NvU32& h_surf) -> bool {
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

            if (api.GetTex(dev_, srv_cpu(srv_slot), smp_cpu(smp_idx), &h_tex) != 0) return false;
            if (api.GetSurf(dev_, srv_cpu(uav_slot), &h_surf) != 0) return false;
            return true;
        };

        if (need_ctap_realloc) {
            if (!make_uav_tex(tex_ctap_, rw_, rh_, DXGI_FORMAT_R16G16B16A16_FLOAT, 12, 13, 0, h_ctap_, s_ctap_)) return false;
        }

        if (need_hist_realloc) {
            if (!make_uav_tex(tex_Hc_[0], W16_, H16_, DXGI_FORMAT_R16G16B16A16_FLOAT, 0, 4, 0, h_Hc_[0], s_Hc_[0])) return false;
            if (!make_uav_tex(tex_Hc_[1], W16_, H16_, DXGI_FORMAT_R16G16B16A16_FLOAT, 1, 5, 0, h_Hc_[1], s_Hc_[1])) return false;
            if (!make_uav_tex(tex_Hh_[0], Bw_,  Bh_,  DXGI_FORMAT_R16G16B16A16_FLOAT, 2, 6, 0, h_Hh_[0], s_Hh_[0])) return false;
            if (!make_uav_tex(tex_Hh_[1], Bw_,  Bh_,  DXGI_FORMAT_R16G16B16A16_FLOAT, 3, 7, 0, h_Hh_[1], s_Hh_[1])) return false;
            if (use_fast_l_tex_) {
                if (!make_uav_tex(tex_L_[0], 2 * W16_, 2 * H16_, DXGI_FORMAT_R16_FLOAT, 8, 10, 0, h_L_[0], s_L_[0])) return false;
                if (!make_uav_tex(tex_L_[1], 2 * W16_, 2 * H16_, DXGI_FORMAT_R16_FLOAT, 9, 11, 0, h_L_[1], s_L_[1])) return false;
            } else if (use_l_quad_tex_) {
                if (!make_uav_tex(tex_L_[0], W16_, H16_, DXGI_FORMAT_R32G32_UINT, 8, 10, 1, h_L_[0], s_L_[0])) return false;
                if (!make_uav_tex(tex_L_[1], W16_, H16_, DXGI_FORMAT_R32G32_UINT, 9, 11, 1, h_L_[1], s_L_[1])) return false;
            }

            ping_ = 0;
            needs_clear_ = true;
            first_frame_ = true;
            frame_idx_ = 0;
            persist_sync_gen_ = 0;
            prev_jx_ = 0.0f; prev_jy_ = 0.0f;
        }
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
        static const GUID kSrvCacheGuid = { 0x6F4A9C11u, 0x8D2Bu, 0x4E31u, { 0x91, 0x7A, 0x3C, 0xB2, 0x55, 0x10, 0x4E, 0x01 } };
        static const GUID kUavCacheGuid = { 0x6F4A9C11u, 0x8D2Bu, 0x4E31u, { 0x91, 0x7A, 0x3C, 0xB2, 0x55, 0x10, 0x4E, 0x02 } };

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
            KClearArgs ca{};
            ca.d_exp_state = act_va(off_exp_state_);
            ca.d_xs        = act_va(off_xs_);
            ca.d_exp_sum   = act_va(off_exp_sum_);
            ca.d_exp_cnt   = act_va(off_exp_cnt_);
            ca.d_L0        = act_va(off_L_[0]);
            ca.d_L1        = act_va(off_L_[1]);
            ca.d_grid_sync = sync_va_;
            ca.s_Hc0 = s_Hc_[0]; ca.s_Hc1 = s_Hc_[1];
            ca.s_Hh0 = s_Hh_[0]; ca.s_Hh1 = s_Hh_[1];
            ca.s_L0  = (use_fast_l_tex_ || use_l_quad_tex_) ? s_L_[0] : 0u;
            ca.s_L1  = (use_fast_l_tex_ || use_l_quad_tex_) ? s_L_[1] : 0u;
            ca.W16 = W16_; ca.H16 = H16_; ca.Bw = Bw_; ca.Bh = Bh_;
            int mw = std::max(W16_, Bw_), mh = std::max(H16_, Bh_);
            if (!launch_ok(sh_clear_, UINT((mw + 15) / 16), UINT((mh + 15) / 16), 1, &ca, sizeof(ca), "bpk_clear")) return false;

            D3D12_RESOURCE_BARRIER b[4]{};
            b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; b[0].UAV.pResource = nullptr;
            b[1] = trans(tex_Hc_[cur_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            b[2] = trans(tex_Hh_[cur_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            UINT nb = 3;
            if (use_fast_l_tex_ || use_l_quad_tex_) {
                b[3] = trans(tex_L_[cur_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                nb = 4;
            }
            cmd->ResourceBarrier(nb, b);
            needs_clear_ = false;
        }

        if (reset) frame_idx_ = 0;

        const float eff_pre_exp = (std::isfinite(pre_exp) && pre_exp > 0.0f) ? pre_exp : 1.0f;
        const float eff_exp_scale = (std::isfinite(exp_scale) && exp_scale > 0.0f) ? exp_scale : 1.0f;
        const float inv_col_w = 1.0f / float(dc.Width), inv_col_h = 1.0f / float(dc.Height);
        const float inv_dep_w = 1.0f / float(dd.Width), inv_dep_h = 1.0f / float(dd.Height);
        const float inv_mv_w  = 1.0f / float(dm.Width), inv_mv_h  = 1.0f / float(dm.Height);
        const float mox = (mv_jittered && !reset) ? (jx - prev_jx_) : 0.0f;
        const float moy = (mv_jittered && !reset) ? (jy - prev_jy_) : 0.0f;
        const float s_fac = 0.5f;

        auto mark_ts = [&](UINT slot) {
            if (ts_heap) cmd->EndQuery(ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, ts_base + slot);
        };

        // 0. Exposure fused
        mark_ts(0);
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
            if (!launch_ok(sh_expo_, gx, 1, 1, &ea, sizeof(ea), "bpk_expo")) return false;
            uav_bar(act_buf_.Get());
        }
        mark_ts(1);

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
            ia.h_Hc = h_Hc_[cur_p]; ia.h_Hh = h_Hh_[cur_p];
            ia.s_ctap = use_ctap_tex_ ? s_ctap_ : 0u;
            ia.col_bx = int(col_bx); ia.col_by = int(col_by);
            ia.dep_bx = int(dep_bx); ia.dep_by = int(dep_by);
            ia.mv_bx  = int(mv_bx);  ia.mv_by  = int(mv_by);
            ia.W = ow_; ia.H = oh_; ia.W16 = W16_; ia.H16 = H16_;
            ia.rw = rw_; ia.rh = rh_; ia.Bw = Bw_; ia.Bh = Bh_;
            ia.inv_col_w = inv_col_w; ia.inv_col_h = inv_col_h;
            ia.inv_dep_w = inv_dep_w; ia.inv_dep_h = inv_dep_h;
            ia.inv_mv_w  = inv_mv_w;  ia.inv_mv_h  = inv_mv_h;
            ia.jx = jx; ia.jy = jy; ia.sx = mv_sx; ia.sy = mv_sy; ia.mox = mox; ia.moy = moy;
            // Spec 42 sec 8 host factors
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
                if (!launch_ok(sh_out_color_, UINT((rw_ * rh_ + 255) / 256), 1, 1, &ia, sizeof(ia), "bpk_out_color")) return false;
                ia.d_ctap = 0; // don't duplicate stores inside tiled kernel
                ia.s_ctap = 0;
                ia.d_mv_dil = 0;
            }
            UINT ntx = UINT((Bw_ + 7) / 8), nty = UINT((Bh_ + 7) / 8);
            bool use_in_hdr = (fused_color_ok && is_hdr && use_mv_dil && mv_bx == 0 && mv_by == 0);
            bool sm_t_fits = fast_mode_ || (float(rw_) <= 0.75f * float(ow_) && float(rh_) <= 0.75f * float(oh_));
            bool will_use_out_hdr_fast = (is_hdr && use_mv_dil && sm_t_fits &&
                                          (out_fmt_kind == 0 || (out_fmt_kind == 1 && (fast_mode_ ? sh_out_pix_hdr_r11_fast_ : sh_out_pix_hdr_r11_) != nullptr)));
            if (use_in_hdr && will_use_out_hdr_fast && use_ctap_tex_) {
                ia.d_ctapT = 0ull; // fast HDR output gathers ctapT directly from tex_ctap via TLD4.R!
            }
            NVDX_ObjectHandle sh_in = use_in_hdr
                ? ((fast_mode_ && sh_in_tiled_hdr_fast_) ? sh_in_tiled_hdr_fast_ : sh_in_tiled_hdr_)
                : sh_in_tiled_;
            if (!launch_ok(sh_in, ntx, nty, 1, &ia, sizeof(ia), "bpk_in_tiled")) return false;
            if (use_ctap_tex_) {
                D3D12_RESOURCE_BARRIER ib[2]{};
                ib[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; ib[0].UAV.pResource = act_buf_.Get();
                ib[1] = trans(tex_ctap_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                cmd->ResourceBarrier(2, ib);
            } else {
                uav_bar(act_buf_.Get());
            }
        }
        mark_ts(2);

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
            } else { // 'd'
                sa.x_skip   = act_va(off_S_[d.level]);
                if (d.head) {
                    sa.x_head   = act_va(off_head_pix_);
                    sa.s_Hh_out = s_Hh_[nxt_p];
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

        auto launch_single_stage = [&](int i) -> bool {
            KStageArgs sa = fill_stage_args(i);
            bool ok = false;
            if (stage_g_[i] > 1) {
                ok = launch_ok(sh_stage_[i], UINT((sa.nwx + stage_g_[i] - 1) / stage_g_[i]), UINT(sa.nwy), 1, &sa, sizeof(sa), "bpk_stage_g2");
            } else if (sh_stage_w2_[i] && sa.nwx * sa.nwy <= 52) {
                ok = launch_ok(sh_stage_w2_[i], UINT(sa.nwx), UINT(sa.nwy), 1, &sa, sizeof(sa), "bpk_stage_w2");
            } else {
                ok = launch_ok(sh_stage_[i], UINT(sa.nwx), UINT(sa.nwy), 1, &sa, sizeof(sa), "bpk_stage");
            }
            if (!ok) return false;
            uav_bar(act_buf_.Get());
            mark_ts(UINT(3 + i));
            return true;
        };

        if (sh_persist_mid_) {
            if (!launch_single_stage(0)) return false; // e0
            if (!launch_single_stage(1)) return false; // e1
            if (!launch_single_stage(2)) return false; // e2
            if (!launch_single_stage(3)) return false; // e3

            KPersistMidArgs pma{};
            pma.st[2] = fill_stage_args(4); // e4
            pma.st[3] = fill_stage_args(5); // m
            pma.st[4] = fill_stage_args(6); // d4
            const int max_nwin = std::max(pma.st[2].nwx * pma.st[2].nwy, pma.st[4].nwx * pma.st[4].nwy);
            if (max_nwin <= persist_ctas_) {
                const UINT ncta = UINT(std::max(1, max_nwin));
                pma.d_grid_sync = sync_va_;
                pma.sync_base   = persist_sync_gen_;
                pma.run_e2_d2   = 0;
                persist_sync_gen_ += 2u * ncta;

                mark_ts(UINT(3 + 4));
                mark_ts(UINT(3 + 5));
                if (!launch_ok(sh_persist_mid_, ncta, 1, 1, &pma, sizeof(pma), "bpk_persist_mid")) return false;
                uav_bar(act_buf_.Get());
                mark_ts(UINT(3 + 6));
            } else {
                if (!launch_single_stage(4)) return false;
                if (!launch_single_stage(5)) return false;
                if (!launch_single_stage(6)) return false;
            }

            if (!launch_single_stage(7))  return false; // d3
            if (!launch_single_stage(8))  return false; // d2
            if (!launch_single_stage(9))  return false; // d1
            if (!launch_single_stage(10)) return false; // d0
        } else {
            for (int i = 0; i < 11; ++i) {
                if (!launch_single_stage(i)) return false;
            }
        }

        // 13. Output Reconstruction Stage (bpk_out_pixel_c -> Game Output UAV + Hc_out + L_out)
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
            oa.h_Hc = h_Hc_[cur_p]; oa.s_Hc_out = s_Hc_[nxt_p];
            oa.h_L_in  = (use_fast_l_tex_ || use_l_quad_tex_) ? h_L_[cur_p] : 0u;
            oa.s_L_out = (use_fast_l_tex_ || use_l_quad_tex_) ? s_L_[nxt_p] : 0u;
            oa.h_ctap  = use_ctap_tex_ ? h_ctap_ : 0u;
            oa.s_out = s_out;
            oa.out_fmt_kind = out_fmt_kind;
            oa.dep_bx = int(dep_bx); oa.dep_by = int(dep_by);
            oa.mv_bx  = int(mv_bx);  oa.mv_by  = int(mv_by);
            oa.out_bx = int(out_bx); oa.out_by = int(out_by);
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
            if (!launch_ok(sh_out, gx, 1, 1, &oa, sizeof(oa), "bpk_out_pixel")) return false;
        }

        // Flip ping-pong temporal textures: cur SRV -> UAV, nxt UAV -> SRV (+ tex_ctap SRV -> UAV)
        {
            D3D12_RESOURCE_BARRIER sb[8]{};
            sb[0].Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; sb[0].UAV.pResource = r_out;
            sb[1] = trans(tex_Hc_[cur_p].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            sb[2] = trans(tex_Hc_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            sb[3] = trans(tex_Hh_[cur_p].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            sb[4] = trans(tex_Hh_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            UINT nsb = 5;
            if (use_ctap_tex_) {
                sb[nsb++] = trans(tex_ctap_.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            }
            if (use_fast_l_tex_ || use_l_quad_tex_) {
                sb[nsb++] = trans(tex_L_[cur_p].Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                sb[nsb++] = trans(tex_L_[nxt_p].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            cmd->ResourceBarrier(nsb, sb);
        }
        mark_ts(14);

        ping_ = nxt_p;
        first_frame_ = false;
        frame_idx_++;
        prev_jx_ = jx; prev_jy_ = jy;
        return true;
    }

    ID3D12Resource* act_buf() const { return act_buf_.Get(); }
    uint64_t off_x0() const { return off_X0_; }
    int Bw() const { return Bw_; }
    int Bh() const { return Bh_; }
    int last_launch_status() const { return last_launch_status_; }
    const char* last_launch_stage() const { return last_launch_stage_; }

    void destroy() {
        auto& api = NvapiCubinApi::get();
        if (dev_ && api.Destroy) {
            auto kill = [&](NVDX_ObjectHandle& h) { if (h) { api.Destroy(dev_, h); h = nullptr; } };
            kill(sh_clear_); kill(sh_expo_); kill(sh_out_color_); kill(sh_in_tiled_); kill(sh_in_tiled_hdr_); kill(sh_in_tiled_hdr_fast_);
            kill(sh_out_pix_); kill(sh_out_pix_hdr_f16_); kill(sh_out_pix_hdr_r11_); kill(sh_persist_mid_);
            kill(sh_out_pix_fast_); kill(sh_out_pix_hdr_f16_fast_); kill(sh_out_pix_hdr_r11_fast_);
            for (int i = 0; i < 11; ++i) { kill(sh_stage_[i]); kill(sh_stage_w2_[i]); }
        }
        tex_Hc_[0].Reset(); tex_Hc_[1].Reset();
        tex_Hh_[0].Reset(); tex_Hh_[1].Reset();
        tex_L_[0].Reset();  tex_L_[1].Reset();
        tex_ctap_.Reset();
        act_buf_.Reset();
        sync_buf_.Reset();
        weights_buf_.Reset();
        weights_upload_buf_.Reset();
        weights_blob_sz_ = 0;
        weights_uploaded_ = false;
        srv_heap_.Reset();
        smp_heap_.Reset();
        dev_ = nullptr;
        rw_ = rh_ = max_rw_ = max_rh_ = ow_ = oh_ = 0;
    }

private:
    ID3D12Device* dev_ = nullptr;
    int rw_ = 0, rh_ = 0, max_rw_ = 0, max_rh_ = 0, ow_ = 0, oh_ = 0, W16_ = 0, H16_ = 0, Bw_ = 0, Bh_ = 0;
    int ping_ = 0, frame_idx_ = 0, next_cache_slot_ = 16;
    uint64_t cache_gen_ = 0;
    static uint64_t next_cache_gen() {
        static std::atomic<uint64_t> s_gen{1};
        return s_gen.fetch_add(1, std::memory_order_relaxed);
    }
    int last_launch_status_ = 0;
    const char* last_launch_stage_ = "ok";
    uint32_t persist_sync_gen_ = 0;
    int persist_ctas_ = 24;
    bool needs_clear_ = true, first_frame_ = true, use_fp8_ = false, fast_mode_ = false, use_ctap_tex_ = false, use_fast_l_tex_ = false, use_l_quad_tex_ = false, apply_fp8_heuristics_ = true;
    float prev_jx_ = 0.0f, prev_jy_ = 0.0f;

    NVDX_ObjectHandle sh_clear_ = nullptr, sh_expo_ = nullptr, sh_out_color_ = nullptr;
    NVDX_ObjectHandle sh_in_tiled_ = nullptr, sh_in_tiled_hdr_ = nullptr, sh_in_tiled_hdr_fast_ = nullptr;
    NVDX_ObjectHandle sh_out_pix_ = nullptr, sh_out_pix_hdr_f16_ = nullptr, sh_out_pix_hdr_r11_ = nullptr, sh_persist_mid_ = nullptr;
    NVDX_ObjectHandle sh_out_pix_fast_ = nullptr, sh_out_pix_hdr_f16_fast_ = nullptr, sh_out_pix_hdr_r11_fast_ = nullptr;
    NVDX_ObjectHandle sh_stage_[11]{};
    NVDX_ObjectHandle sh_stage_w2_[11]{};
    int stage_g_[11]{};

    ComPtr<ID3D12Resource> weights_buf_, weights_upload_buf_;
    size_t weights_blob_sz_ = 0;
    bool weights_uploaded_ = false;
    uint64_t w_base_va_ = 0;
    KPackedWeightLayout wl_{};

    ComPtr<ID3D12Resource> act_buf_, sync_buf_;
    uint64_t act_base_va_ = 0, sync_va_ = 0;
    uint64_t off_exp_state_ = 0, off_xs_ = 0, off_exp_sum_ = 0, off_exp_cnt_ = 0;
    uint64_t off_ctap_ = 0, off_ctapT_ = 0, off_mv_dil_ = 0, off_L_[2]{}, off_X0_ = 0;
    uint64_t off_S_[5]{}, off_A_ = 0, off_B_ = 0, off_head_pix_ = 0;

    ComPtr<ID3D12Resource> tex_Hc_[2], tex_Hh_[2], tex_L_[2], tex_ctap_;
    NvU32 h_Hc_[2]{}, s_Hc_[2]{}, h_Hh_[2]{}, s_Hh_[2]{}, h_L_[2]{}, s_L_[2]{}, h_ctap_ = 0, s_ctap_ = 0;

    ComPtr<ID3D12DescriptorHeap> srv_heap_, smp_heap_;
    UINT srv_inc_ = 0, smp_inc_ = 0;

    uint64_t wva(uint64_t off) const { return w_base_va_ + off; }
    uint64_t act_va(uint64_t off) const { return act_base_va_ + off; }
    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu(int i) const {
        return { srv_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * srv_inc_ };
    }
    D3D12_CPU_DESCRIPTOR_HANDLE smp_cpu(int i) const {
        return { smp_heap_->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(i) * smp_inc_ };
    }

    bool pack_and_upload_weights(const ModelK& m, bool use_fp8) {
        std::vector<uint8_t> blob;
        pack_model_k_blob(m, blob, wl_, use_fp8, apply_fp8_heuristics_);
        size_t blob_sz = blob.size();

        D3D12_HEAP_PROPERTIES hp_def{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_HEAP_PROPERTIES hp_up{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, UINT64(blob_sz), 1, 1, 1,
                               DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};

        if (FAILED(dev_->CreateCommittedResource(&hp_def, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&weights_buf_)))) return false;
        w_base_va_ = weights_buf_->GetGPUVirtualAddress();

        weights_upload_buf_.Reset();
        if (FAILED(dev_->CreateCommittedResource(&hp_up, D3D12_HEAP_FLAG_NONE, &rd,
                                                 D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&weights_upload_buf_)))) return false;
        void* p_up = nullptr;
        if (FAILED(weights_upload_buf_->Map(0, nullptr, &p_up))) return false;
        std::memcpy(p_up, blob.data(), blob_sz);
        weights_upload_buf_->Unmap(0, nullptr);
        weights_blob_sz_ = blob_sz;
        weights_uploaded_ = false;
        return true;
    }
};

} // namespace bpk
